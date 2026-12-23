// Logical combinator evaluators
use crate::constraints::core::{
    track_violations, value_key_prefix, BatchWithCauses, ConstraintEvaluator, ConstraintResult,
    ConstraintViolation, EvaluationRoll,
};
use crate::constraints::diagonal::{self, DiagonalEvaluation};
use crate::constraints::roll_sweep::{self, PreparedRollEvaluator, RollCell};
use crate::utils::parallel::should_parallelize;
use crate::utils::vector_math::unit_vectors_to_radec_batch;
use ndarray::Array2;
use pyo3::PyResult;
use std::collections::HashMap;

/// Share numbering across Cartesian values, attribution, and paired results.
/// Children without named values do not consume a suffix.
fn next_value_prefix(
    counts: &mut HashMap<String, usize>,
    name: &str,
    has_values: bool,
) -> Option<String> {
    if !has_values {
        return None;
    }
    let tag = value_key_prefix(name);
    let count = counts.entry(tag.clone()).or_default();
    *count += 1;
    Some(if *count == 1 {
        tag
    } else {
        format!("{tag}_{count}")
    })
}

/// A child's paired result as its negation reports it.
fn negated_diagonal(mut result: DiagonalEvaluation) -> DiagonalEvaluation {
    for value in &mut result.violated {
        *value = !*value;
    }
    result.named = result
        .named
        .into_iter()
        .map(|(key, values)| (format!("not.{key}"), values))
        .collect();
    result.cause_value_keys = result
        .cause_value_keys
        .into_iter()
        .map(|(key, values)| (format!("not.{key}"), values))
        .collect();
    result
}

/// Merge values and cause namespaces with the same collision rules as the
/// Cartesian API, but obtain every child's data in a single paired traversal.
fn evaluate_children_diagonal(
    children: &[Box<dyn ConstraintEvaluator>],
    ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
    ras: &[f64],
    decs: &[f64],
    indices: Option<&[usize]>,
    accept: impl Fn(usize) -> bool,
) -> PyResult<DiagonalEvaluation> {
    let merged =
        merge_children_diagonal(children, ephemeris, ras, decs, indices, accept, |child| {
            child
                .evaluate_diagonal(ephemeris, ras, decs, indices)
                .map(Some)
        })?;
    Ok(merged.expect("every child was evaluated"))
}

/// `evaluate_children_diagonal` with a spacecraft roll per element. `None`
/// when a child has no paired kernel for rolls: the tree is then evaluated
/// grouped by (time, roll), which keeps a free-roll sweep coordinated.
fn evaluate_children_diagonal_at_rolls(
    children: &[Box<dyn ConstraintEvaluator>],
    ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
    ras: &[f64],
    decs: &[f64],
    indices: Option<&[usize]>,
    rolls: &[Option<f64>],
    accept: impl Fn(usize) -> bool,
) -> PyResult<Option<DiagonalEvaluation>> {
    merge_children_diagonal(children, ephemeris, ras, decs, indices, accept, |child| {
        child.evaluate_diagonal_at_rolls(ephemeris, ras, decs, indices, rolls)
    })
}

/// Merge the paired results `evaluate` gives for each child; `None` as soon as
/// one child has none.
fn merge_children_diagonal(
    children: &[Box<dyn ConstraintEvaluator>],
    ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
    ras: &[f64],
    decs: &[f64],
    indices: Option<&[usize]>,
    accept: impl Fn(usize) -> bool,
    evaluate: impl Fn(&dyn ConstraintEvaluator) -> PyResult<Option<DiagonalEvaluation>>,
) -> PyResult<Option<DiagonalEvaluation>> {
    diagonal::time_indices(ephemeris, ras, decs, indices)?;
    let mut counts = vec![0; ras.len()];
    let mut values = HashMap::new();
    let mut named = HashMap::new();
    let mut cause_value_keys = HashMap::new();
    let mut value_tag_counts: HashMap<String, usize> = HashMap::new();
    for child in children {
        let Some(result) = evaluate(child.as_ref())? else {
            return Ok(None);
        };
        for (count, violated) in counts.iter_mut().zip(result.violated) {
            *count += usize::from(violated);
        }
        let prefix = next_value_prefix(
            &mut value_tag_counts,
            &child.name(),
            !result.values.is_empty(),
        );
        for (key, array) in result.values {
            let key = prefix
                .as_ref()
                .map_or_else(|| key.clone(), |prefix| format!("{prefix}.{key}"));
            values.insert(key, array);
        }
        for (key, array) in sorted_entries(result.named) {
            insert_no_collision(&mut named, key, array);
        }
        for (tag, keys) in sorted_entries(result.cause_value_keys) {
            let keys = keys
                .into_iter()
                .map(|key| {
                    prefix
                        .as_ref()
                        .map_or_else(|| key.clone(), |prefix| format!("{prefix}.{key}"))
                })
                .collect();
            insert_no_collision(&mut cause_value_keys, tag, keys);
        }
    }
    Ok(Some(DiagonalEvaluation {
        violated: counts.into_iter().map(accept).collect(),
        named,
        values,
        cause_value_keys,
    }))
}

/// Cells handed to an expensive child in one paired call when it is given
/// only the cells its cheaper siblings left undecided.
const UNDECIDED_BLOCK_CELLS: usize = 1 << 20;

/// `a || b` for OR, `a && b` for AND.
fn fold_mask(is_and: bool, a: bool, b: bool) -> bool {
    if is_and {
        a && b
    } else {
        a || b
    }
}

/// Cheap children first, in their own order, then the expensive ones.
fn cheapest_first<'a>(
    children: impl IntoIterator<Item = &'a dyn ConstraintEvaluator>,
) -> Vec<&'a dyn ConstraintEvaluator> {
    let (expensive, mut ordered): (Vec<_>, Vec<_>) =
        children.into_iter().partition(|child| child.is_expensive());
    ordered.extend(expensive);
    ordered
}

/// The paired mask of an AND (`is_and`) or OR of `children`.
///
/// A member that is violated decides an OR, and one that is satisfied decides
/// an AND, so an expensive member is evaluated only on the elements the
/// members before it left undecided. `None` when a child has no paired kernel
/// for `rolls`.
fn mask_children_diagonal(
    children: &[Box<dyn ConstraintEvaluator>],
    ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
    ras: &[f64],
    decs: &[f64],
    indices: Option<&[usize]>,
    rolls: Option<&[Option<f64>]>,
    is_and: bool,
) -> PyResult<Option<Vec<bool>>> {
    let indices = diagonal::time_indices(ephemeris, ras, decs, indices)?;
    let mut result = vec![is_and; ras.len()];
    for child in cheapest_first(children.iter().map(|child| &**child)) {
        let pending: Vec<usize> = if child.is_expensive() {
            (0..result.len()).filter(|&i| result[i] == is_and).collect()
        } else {
            Vec::new()
        };
        if !child.is_expensive() || pending.len() == result.len() {
            let Some(mask) = child.mask_diagonal(ephemeris, ras, decs, Some(&indices), rolls)?
            else {
                return Ok(None);
            };
            for (value, violated) in result.iter_mut().zip(mask) {
                *value = fold_mask(is_and, *value, violated);
            }
            continue;
        }
        if pending.is_empty() {
            continue;
        }
        let pick = |values: &[f64]| pending.iter().map(|&i| values[i]).collect::<Vec<_>>();
        let sub_indices: Vec<usize> = pending.iter().map(|&i| indices[i]).collect();
        let sub_rolls: Option<Vec<Option<f64>>> =
            rolls.map(|rolls| pending.iter().map(|&i| rolls[i]).collect());
        let Some(mask) = child.mask_diagonal(
            ephemeris,
            &pick(ras),
            &pick(decs),
            Some(&sub_indices),
            sub_rolls.as_deref(),
        )?
        else {
            return Ok(None);
        };
        for (&i, violated) in pending.iter().zip(mask) {
            result[i] = fold_mask(is_and, result[i], violated);
        }
    }
    Ok(Some(result))
}

/// The members of one AND or OR.
type Members<'a> = Vec<&'a dyn ConstraintEvaluator>;

/// Encode a Boolean expression in one u32, one bit per possible combination
/// of up to five leaf results. A leaf's pattern is the corresponding column
/// of the truth table. Larger trees retain the existing child evaluators.
#[cfg(feature = "cubecl")]
pub(super) fn direction_plan(
    evaluator: &dyn ConstraintEvaluator,
    ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
    indices: Option<&[usize]>,
    ras: &[f64],
    decs: &[f64],
    reduction: bool,
) -> PyResult<Option<crate::constraints::gpu::DirectionGrid>> {
    use crate::constraints::gpu;
    fn encode<'a>(node: &'a dyn ConstraintEvaluator, leaves: &mut Members<'a>) -> Option<u32> {
        let any = node.as_any();
        if let Some(and) = any.downcast_ref::<AndEvaluator>() {
            return and
                .constraints
                .iter()
                .try_fold(u32::MAX, |acc, c| Some(acc & encode(&**c, leaves)?));
        }
        if let Some(or) = any.downcast_ref::<OrEvaluator>() {
            return or
                .constraints
                .iter()
                .try_fold(0, |acc, c| Some(acc | encode(&**c, leaves)?));
        }
        if let Some(not) = any.downcast_ref::<NotEvaluator>() {
            return Some(!encode(&*not.constraint, leaves)?);
        }
        let column = *[
            0xaaaa_aaaa,
            0xcccc_cccc,
            0xf0f0_f0f0,
            0xff00_ff00,
            0xffff_0000,
        ]
        .get(leaves.len())?;
        leaves.push(node);
        Some(column)
    }
    if !gpu::enabled()
        || ephemeris.target_corrections().is_some()
        || gpu::auto_native_directions(false)
    {
        return Ok(None);
    }
    let targets = ras.len();
    // The reduction assigns a whole row to a thread. Narrow grids leave
    // the GPU underoccupied, and long rows often overflow the window record.
    if reduction && targets < 8192 {
        return Ok(None);
    }
    if !reduction
        && !evaluator.as_any().is::<AndEvaluator>()
        && !evaluator.as_any().is::<OrEvaluator>()
        && !evaluator.as_any().is::<NotEvaluator>()
    {
        return Ok(None);
    }
    let times = match indices {
        Some(v) => v.len(),
        None => ephemeris.get_times()?.len(),
    };
    let pairs = targets.saturating_mul(times);
    if pairs < gpu::ANGULAR_MIN_PAIRS
        || (reduction && (pairs < 1 << 23 || !(128..=2048).contains(&times)))
    {
        return Ok(None);
    }
    let mut leaves = Vec::new();
    let Some(truth) = encode(evaluator, &mut leaves) else {
        return Ok(None);
    };
    if leaves.is_empty() || (!reduction && leaves.len() == 1) {
        return Ok(None);
    }
    let mut rules = Vec::new();
    for leaf in leaves {
        let Some(rule) = leaf.direction_bounds(ephemeris, indices)? else {
            return Ok(None);
        };
        if rule.epochs.len() != times {
            return Ok(None);
        }
        rules.push(rule);
    }
    let vectors = crate::utils::vector_math::radec_to_unit_vectors_batch(ras, decs);
    Ok(gpu::DirectionGrid::new(vectors, &rules, truth))
}

/// Children with a nested AND (`is_and`) or OR replaced by that member's own
/// children: `(a | b) | c` is the OR of `a`, `b` and `c`.
fn flatten_operator(
    children: Vec<&dyn ConstraintEvaluator>,
    is_and: bool,
) -> Vec<&dyn ConstraintEvaluator> {
    let mut flat = Vec::with_capacity(children.len());
    for child in children {
        let any = child.as_any();
        let nested = match is_and {
            true => any.downcast_ref::<AndEvaluator>().map(|v| &v.constraints),
            false => any.downcast_ref::<OrEvaluator>().map(|v| &v.constraints),
        };
        match nested {
            Some(members) => flat.extend(flatten_operator(
                members.iter().map(|member| &**member).collect(),
                is_and,
            )),
            None => flat.push(child),
        }
    }
    flat
}

/// Evaluate the members that are plain direction tests in one pass over the
/// grid. Returns the members still to fold in and, when at least two were
/// fused, their combined mask.
fn fuse_direction_rules<'a>(
    children: Vec<&'a dyn ConstraintEvaluator>,
    ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
    ras: &[f64],
    decs: &[f64],
    time_indices: Option<&[usize]>,
    n_times: usize,
    is_and: bool,
) -> PyResult<(Members<'a>, Option<Array2<bool>>)> {
    // An apparent view corrects the targets per epoch.
    if children.len() < 2 || ras.len() != decs.len() || ephemeris.target_corrections().is_some() {
        return Ok((children, None));
    }
    let (mut fused, mut rules, mut rest) = (Vec::new(), Vec::new(), Vec::new());
    for child in children {
        let bounds = match child.is_expensive() {
            true => None,
            false => child.direction_bounds(ephemeris, time_indices)?,
        };
        match bounds {
            Some(bounds) if bounds.epochs.len() == n_times => {
                rules.push(bounds);
                fused.push(child);
            }
            _ => rest.push(child),
        }
    }
    if rules.len() < 2 {
        fused.extend(rest);
        return Ok((fused, None));
    }
    let targets = crate::utils::vector_math::radec_to_unit_vectors_batch(ras, decs);
    let mask = crate::constraints::angular_mask::fused_direction_mask(&targets, &rules, is_and)?;
    Ok((rest, Some(mask)))
}

/// The target x time mask of an AND (`is_and`) or OR of `children`, each
/// evaluated by `in_constraint_batch` (`roll` is `None`) or
/// `in_constraint_batch_at_roll`.
///
/// Cheap members are evaluated on the whole grid. An expensive member is then
/// given only the cells still undecided, as paired elements, where it has a
/// paired kernel that answers as its grid kernel does; otherwise it too is
/// evaluated on the whole grid.
fn combine_child_masks(
    children: Vec<&dyn ConstraintEvaluator>,
    ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
    ras: &[f64],
    decs: &[f64],
    time_indices: Option<&[usize]>,
    roll: Option<EvaluationRoll>,
    is_and: bool,
) -> PyResult<Array2<bool>> {
    let n_times = batch_n_times(ephemeris, time_indices)?;
    let children = flatten_operator(children, is_and);
    let (children, fused) = fuse_direction_rules(
        children,
        ephemeris,
        ras,
        decs,
        time_indices,
        n_times,
        is_and,
    )?;
    let mut result = fused.unwrap_or_else(|| Array2::from_elem((ras.len(), n_times), is_and));
    let whole_grid = |child: &dyn ConstraintEvaluator| match roll {
        None => child.in_constraint_batch(ephemeris, ras, decs, time_indices),
        Some(roll) => child.in_constraint_batch_at_roll(ephemeris, ras, decs, time_indices, roll),
    };
    for child in cheapest_first(children) {
        // The roll each undecided element is evaluated at, where a paired
        // evaluation is the grid evaluation: an explicit roll, or none for a
        // member no roll sweep can move. A view whose batch kernels correct
        // the targets themselves must stay on the grid.
        let paired_roll = match roll {
            _ if !child.is_expensive() || ephemeris.target_corrections().is_some() => None,
            None => (!child.is_roll_dependent()).then_some(None),
            Some(roll) => roll.is_fixed().then(|| Some(roll.degrees())),
        };
        let cells = result
            .as_slice_mut()
            .expect("a new array is in standard layout");
        let pending: Vec<usize> = match paired_roll {
            Some(_) => (0..cells.len()).filter(|&c| cells[c] == is_and).collect(),
            None => Vec::new(),
        };
        let mut done = false;
        if let Some(element_roll) = paired_roll {
            if pending.is_empty() {
                continue;
            }
            if pending.len() < cells.len() {
                done = true;
                for block in pending.chunks(UNDECIDED_BLOCK_CELLS) {
                    let block_ras: Vec<f64> = block.iter().map(|&c| ras[c / n_times]).collect();
                    let block_decs: Vec<f64> = block.iter().map(|&c| decs[c / n_times]).collect();
                    let rows: Vec<usize> = block
                        .iter()
                        .map(|&c| time_indices.map_or(c % n_times, |rows| rows[c % n_times]))
                        .collect();
                    let rolls = element_roll.map(|roll| vec![Some(roll); block.len()]);
                    let Some(mask) = child.mask_diagonal(
                        ephemeris,
                        &block_ras,
                        &block_decs,
                        Some(&rows),
                        rolls.as_deref(),
                    )?
                    else {
                        done = false;
                        break;
                    };
                    for (&c, violated) in block.iter().zip(mask) {
                        cells[c] = fold_mask(is_and, cells[c], violated);
                    }
                }
            }
        }
        if !done {
            let mask = whole_grid(child)?;
            let children = std::slice::from_ref(&mask);
            // A constant operator per branch keeps each loop free of dispatch.
            if is_and {
                fold_into(&mut result, children, |value, violated| value & violated);
            } else {
                fold_into(&mut result, children, |value, violated| value | violated);
            }
        }
    }
    Ok(result)
}

/// Cache independent subtrees once, preserving each child's original cause
/// namespace and the same shared candidate roll for every dependent child.
fn prepare_children_with_causes<'a>(
    children: &'a [Box<dyn ConstraintEvaluator>],
    ephemeris: &'a dyn crate::ephemeris::ephemeris_common::EphemerisBase,
    ras: &'a [f64],
    decs: &'a [f64],
    indices: Option<&'a [usize]>,
    accept: impl Fn(usize) -> bool + 'a,
) -> PyResult<roll_sweep::PreparedAttributedRollEvaluator<'a>> {
    if ras.len() != decs.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "target_ras and target_decs must have the same length",
        ));
    }
    let n_times = batch_n_times(ephemeris, indices)?;
    let prepared = children
        .iter()
        .map(|child| roll_sweep::prepare_with_causes(&**child, ephemeris, ras, decs, indices))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(roll_sweep::PreparedAttributedRollEvaluator::new(
        move |roll| {
            let mut counts = Array2::zeros((ras.len(), n_times));
            let mut named = HashMap::new();
            for child in &prepared {
                let result = child.evaluate(roll)?;
                counts.zip_mut_with(&result.violated, |count, &v| *count += usize::from(v));
                for (key, mask) in sorted_entries(result.named) {
                    insert_no_collision(&mut named, key, mask);
                }
            }
            Ok(BatchWithCauses {
                violated: counts.mapv(&accept),
                named,
            })
        },
    ))
}

fn prepare_children<'a>(
    children: &'a [Box<dyn ConstraintEvaluator>],
    ephemeris: &'a dyn crate::ephemeris::ephemeris_common::EphemerisBase,
    ras: &'a [f64],
    decs: &'a [f64],
    time_indices: Option<&'a [usize]>,
    cells: &[RollCell],
    accept: impl Fn(usize) -> bool + 'a,
) -> PyResult<PreparedRollEvaluator<'a>> {
    let prepared: Vec<_> = children
        .iter()
        .map(|child| roll_sweep::prepare(&**child, ephemeris, ras, decs, time_indices, cells))
        .collect::<PyResult<_>>()?;
    Ok(PreparedRollEvaluator::new(move |cells, roll| {
        let mut counts = vec![0; cells.len()];
        for child in &prepared {
            for (count, violated) in counts.iter_mut().zip(child.evaluate(cells, roll)?) {
                *count += usize::from(violated);
            }
        }
        Ok(counts.into_iter().map(&accept).collect())
    }))
}

/// Hoist independent siblings, then sweep only cells whose answer still depends
/// on roll. A single dependent child can use its own optimized complete sweep.
fn sweep_combination(
    children: &[Box<dyn ConstraintEvaluator>],
    ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
    ras: &[f64],
    decs: &[f64],
    time_indices: Option<&[usize]>,
    n_roll_samples: usize,
    is_and: bool,
) -> PyResult<Array2<bool>> {
    // A child can share the candidate roll without starting a sweep itself.
    let (dependent, fixed): (Vec<&dyn ConstraintEvaluator>, Vec<_>) = children
        .iter()
        .map(|child| &**child)
        .partition(|child| child.follows_sweep_roll());
    let mut independent =
        combine_child_masks(fixed, ephemeris, ras, decs, time_indices, None, is_and)?;
    if dependent.is_empty() {
        return Ok(independent);
    }
    if !independent.iter().any(|&v| v == is_and) {
        return Ok(independent);
    }
    if dependent.len() == 1 {
        let rows: Vec<_> = (0..ras.len())
            .filter(|&i| independent.row(i).iter().any(|&v| v == is_and))
            .collect();
        let subset_ras: Vec<_> = rows.iter().map(|&i| ras[i]).collect();
        let subset_decs: Vec<_> = rows.iter().map(|&i| decs[i]).collect();
        let mask = dependent[0].in_constraint_batch_constrained_at_every_roll(
            ephemeris,
            &subset_ras,
            &subset_decs,
            time_indices,
            n_roll_samples,
        )?;
        for (local, &i) in rows.iter().enumerate() {
            independent
                .row_mut(i)
                .zip_mut_with(&mask.row(local), |v, &b| {
                    *v = if is_and { *v && b } else { *v || b }
                });
        }
        return Ok(independent);
    }
    let mut result = independent;
    roll_sweep::sweep_chunks(&mut result, is_and, n_roll_samples, |cells| {
        let prepared: Vec<_> = dependent
            .iter()
            .map(|child| roll_sweep::prepare(*child, ephemeris, ras, decs, time_indices, cells))
            .collect::<PyResult<_>>()?;
        Ok(PreparedRollEvaluator::new(move |cells, roll| {
            let mut result = vec![is_and; cells.len()];
            for child in &prepared {
                for (v, b) in result.iter_mut().zip(child.evaluate(cells, roll)?) {
                    *v = if is_and { *v && b } else { *v || b };
                }
            }
            Ok(result)
        }))
    })?;
    Ok(result)
}

/// Merge named-value maps from a set of child evaluators, namespacing each child's
/// keys under a short type tag (e.g. `sun.sun_angle_deg`) so composite constraints
/// don't lose per-child detail or silently collide on identical key names. On tag
/// collision (two children of the same type), the 2nd+ occurrence gets a numeric
/// suffix (`sun_2`, `sun_3`, ...).
fn merge_children_named_values(
    children: &[Box<dyn ConstraintEvaluator>],
    ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
    target_ras: &[f64],
    target_decs: &[f64],
    time_indices: Option<&[usize]>,
    target_roll: Option<f64>,
) -> PyResult<HashMap<String, Array2<f64>>> {
    let mut merged = HashMap::new();
    let mut tag_counts: HashMap<String, usize> = HashMap::new();

    for child in children {
        let child_values = child.compute_named_values_at_roll(
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            target_roll,
        )?;
        if child_values.is_empty() {
            continue;
        }

        let prefix = next_value_prefix(&mut tag_counts, &child.name(), true).unwrap();

        for (key, arr) in child_values {
            merged.insert(format!("{prefix}.{key}"), arr);
        }
    }

    Ok(merged)
}

/// Insert `(key, value)` into `merged`, renaming on collision by appending `_2`,
/// `_3`, ... until a free slot is found. Checking against `merged` itself (rather
/// than a separate per-original-key counter) guarantees no entry is ever silently
/// discarded via `HashMap::insert`, even when a nested child's own merge already
/// produced a suffixed key (e.g. `sun_2`) that a sibling's rename would otherwise
/// collide with.
fn insert_no_collision<V>(merged: &mut HashMap<String, V>, key: String, value: V) {
    let mut final_key = key.clone();
    let mut suffix = 2;
    while merged.contains_key(&final_key) {
        final_key = format!("{key}_{suffix}");
        suffix += 1;
    }
    merged.insert(final_key, value);
}

/// Drain a child's own returned key/value pairs in key-sorted order. `HashMap`
/// iteration order is otherwise unspecified (randomized per-instance), which would
/// make `insert_no_collision`'s renaming choice for same-named entries within a
/// single child's map nondeterministic across calls. Sorting first makes the
/// resulting key strings reproducible, which `compute_cause_value_keys` relies on
/// to stay in lockstep with this merge's actual output.
fn sorted_entries<V>(map: HashMap<String, V>) -> Vec<(String, V)> {
    let mut entries: Vec<(String, V)> = map.into_iter().collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    entries
}

/// What `eval_children_with_causes` hands back: each child's own combined violation
/// mask in child list order, plus the merged per-leaf cause masks for the whole subtree.
type ChildrenWithCauses = (Vec<Array2<bool>>, HashMap<String, Array2<bool>>);

/// Evaluate every child once via `in_constraint_batch_with_causes`, returning each
/// child's own combined mask (in child list order, for the parent's operator to fold)
/// alongside the merged per-leaf violation masks.
///
/// The merge flattens each child's own tag(s) — e.g. `sun` for a leaf, or `moon`/`sun_2`
/// for an already-merged nested combinator — into one map. On tag collision between
/// sibling children, the 2nd+ occurrence gets a numeric suffix (`sun_2`, `sun_3`, ...);
/// see `insert_no_collision`. Children are visited in list order and each child's own
/// map drained in key-sorted order, so the tags produced here match
/// `merge_children_cause_value_keys` exactly and `ConstraintResult.cause_value_keys`
/// stays valid for them.
///
/// `roll_deg` is forwarded unchanged: `Some(θ)` evaluates *every* child at that same
/// candidate roll, so the merged map describes one single, physically realisable
/// spacecraft orientation rather than a per-child mixture of different ones. That
/// shared roll is the whole point of the free-roll attribution — a sweep asks whether
/// *some* orientation clears the tree, and two children can each have some clear roll
/// without ever sharing the same one, so per-child "is this child violated at every
/// roll" answers cannot be recombined into the combined result for OR, XOR or AT_LEAST.
/// `sweep_rolls_with_attribution` therefore drives this once per roll step and keeps the
/// leaf masks from the roll it selects as that cell's witness.
fn eval_children_with_causes(
    children: &[Box<dyn ConstraintEvaluator>],
    ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
    target_ras: &[f64],
    target_decs: &[f64],
    time_indices: Option<&[usize]>,
    roll_deg: Option<EvaluationRoll>,
) -> PyResult<ChildrenWithCauses> {
    let mut combined = Vec::with_capacity(children.len());
    let mut merged = HashMap::new();

    for child in children {
        let child_eval = child.in_constraint_batch_with_causes(
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            roll_deg,
        )?;
        combined.push(child_eval.violated);
        for (key, arr) in sorted_entries(child_eval.named) {
            insert_no_collision(&mut merged, key, arr);
        }
    }

    Ok((combined, merged))
}

/// Number of time columns a batch evaluation will produce, matching how every
/// `in_constraint_batch*` implementation sizes its output.
fn batch_n_times(
    ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
    time_indices: Option<&[usize]>,
) -> PyResult<usize> {
    match time_indices {
        Some(idx) => Ok(idx.len()),
        None => Ok(ephemeris.get_times()?.len()),
    }
}

/// Fewest cells whose combination is shared across threads.
const COMBINE_PARALLEL_MIN_CELLS: usize = 262_144;

/// Cells handed to one task: small enough to stay in cache while each child
/// is folded in, large enough to keep scheduling cost negligible.
const COMBINE_CHUNK_CELLS: usize = 65_536;

/// Run `combine(offset, cells)` over consecutive chunks of `cells`, on the
/// thread pool when the mask is large.
fn for_each_chunk(cells: &mut [bool], combine: impl Fn(usize, &mut [bool]) + Sync) {
    use rayon::prelude::*;
    let task = |(k, chunk): (usize, &mut [bool])| combine(k * COMBINE_CHUNK_CELLS, chunk);
    if should_parallelize(cells.len(), COMBINE_PARALLEL_MIN_CELLS) {
        cells
            .par_chunks_mut(COMBINE_CHUNK_CELLS)
            .enumerate()
            .for_each(task);
    } else {
        cells
            .chunks_mut(COMBINE_CHUNK_CELLS)
            .enumerate()
            .for_each(task);
    }
}

/// Each mask's cells in row order, or `None` if any is not in standard layout.
fn mask_cells(masks: &[Array2<bool>]) -> Option<Vec<&[bool]>> {
    masks.iter().map(|mask| mask.as_slice()).collect()
}

/// Fold each of `masks` into the same-shaped `result` with a per-cell
/// operator: AND or OR.
fn fold_into(
    result: &mut Array2<bool>,
    masks: &[Array2<bool>],
    op: impl Fn(bool, bool) -> bool + Sync,
) {
    match (result.as_slice_mut(), mask_cells(masks)) {
        (Some(cells), Some(others)) => for_each_chunk(cells, |offset, chunk| {
            for other in &others {
                let other = &other[offset..offset + chunk.len()];
                for (cell, &value) in chunk.iter_mut().zip(other) {
                    *cell = op(*cell, value);
                }
            }
        }),
        _ => {
            for other in masks {
                result.zip_mut_with(other, |cell, &value| *cell = op(*cell, value));
            }
        }
    }
}

/// Fold same-shaped child masks into the first. `masks` must not be empty.
fn fold_masks(
    mut masks: Vec<Array2<bool>>,
    op: impl Fn(bool, bool) -> bool + Sync,
) -> Array2<bool> {
    let mut result = masks.remove(0);
    fold_into(&mut result, &masks, op);
    result
}

/// Invert every cell of a mask.
fn invert_mask(mut mask: Array2<bool>) -> Array2<bool> {
    match mask.as_slice_mut() {
        Some(cells) => for_each_chunk(cells, |_, chunk| {
            for cell in chunk {
                *cell = !*cell;
            }
        }),
        None => mask.mapv_inplace(|cell| !cell),
    }
    mask
}

/// Fold children's combined masks with a per-cell count predicate: XOR accepts a count
/// of exactly one, AT_LEAST a count of at least `k`. An empty child list yields
/// `accept(0)` everywhere, preserving each combinator's own vacuous case.
fn fold_children_by_count(
    children_violated: &[Array2<bool>],
    n_targets: usize,
    n_times: usize,
    accept: impl Fn(usize) -> bool + Sync,
) -> Array2<bool> {
    let mut result = Array2::from_elem((n_targets, n_times), false);
    let cells = result
        .as_slice_mut()
        .expect("a new array is in standard layout");
    match mask_cells(children_violated) {
        Some(children) => for_each_chunk(cells, |offset, chunk| {
            let mut counts = vec![0usize; chunk.len()];
            for child in &children {
                let child = &child[offset..offset + chunk.len()];
                for (count, &violated) in counts.iter_mut().zip(child) {
                    *count += usize::from(violated);
                }
            }
            for (cell, count) in chunk.iter_mut().zip(counts) {
                *cell = accept(count);
            }
        }),
        None => {
            for ((i, j), cell) in result.indexed_iter_mut() {
                *cell = accept(children_violated.iter().filter(|r| r[[i, j]]).count());
            }
        }
    }
    result
}

/// Shared body of every combinator's `in_constraint_batch_with_causes`: validate the
/// inputs, evaluate each child exactly once (collecting the merged per-leaf cause masks
/// for the whole subtree), then combine the children's own masks with `fold`.
///
/// `fold` receives the per-child masks in child list order plus the output shape, so
/// each combinator keeps its own operator *and* its own vacuous case for an empty child
/// list without repeating the surrounding traversal.
fn combinator_batch_with_causes(
    children: &[Box<dyn ConstraintEvaluator>],
    ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
    target_ras: &[f64],
    target_decs: &[f64],
    time_indices: Option<&[usize]>,
    roll_deg: Option<EvaluationRoll>,
    fold: impl FnOnce(Vec<Array2<bool>>, usize, usize) -> Array2<bool>,
) -> PyResult<BatchWithCauses> {
    if target_ras.len() != target_decs.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "target_ras and target_decs must have the same length",
        ));
    }
    let n_targets = target_ras.len();
    let n_times = batch_n_times(ephemeris, time_indices)?;
    let (children_violated, named) = eval_children_with_causes(
        children,
        ephemeris,
        target_ras,
        target_decs,
        time_indices,
        roll_deg,
    )?;

    Ok(BatchWithCauses {
        violated: fold(children_violated, n_targets, n_times),
        named,
    })
}

/// Merge per-leaf cause-tag → `constraint_values`-key mapping from a set of child
/// evaluators, mirroring `eval_children_with_causes`' cause-tag identity/
/// collision-renaming and `merge_children_named_values`' per-child value-key
/// prefixing *in lockstep*, so a caller can look up which `constraint_values`
/// key(s) a given cause tag corresponds to without guessing from string prefixes
/// (which don't match — cause tags are flat/nesting-stable, value keys are
/// hierarchical/path-based; see `ConstraintResult.cause_value_keys`).
///
/// The cause-tag side mirrors `eval_children_with_causes`; note that key *names* don't
/// depend on roll, so this non-swept mapping stays valid for the tags a swept
/// attribution produces.
fn merge_children_cause_value_keys(
    children: &[Box<dyn ConstraintEvaluator>],
    ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
    target_ras: &[f64],
    target_decs: &[f64],
    time_indices: Option<&[usize]>,
) -> PyResult<HashMap<String, Vec<String>>> {
    let mut merged: HashMap<String, Vec<String>> = HashMap::new();
    let mut value_tag_counts: HashMap<String, usize> = HashMap::new();

    for child in children {
        let child_map =
            child.compute_cause_value_keys(ephemeris, target_ras, target_decs, time_indices)?;

        // A child with no named values anywhere in its subtree (e.g. a bare SAA
        // leaf) doesn't consume a numbering slot here, matching
        // merge_children_named_values' `if child_values.is_empty() { continue; }`
        // skip — but its cause tag(s) must still surface, just with an empty
        // value-key list, so `cause_value_keys` never silently drops a tag.
        let has_any_values = child_map.values().any(|v| !v.is_empty());
        let value_prefix = next_value_prefix(&mut value_tag_counts, &child.name(), has_any_values);

        for (cause_tag, value_key_names) in sorted_entries(child_map) {
            let prefixed_value_keys: Vec<String> = match &value_prefix {
                Some(prefix) => value_key_names
                    .into_iter()
                    .map(|k| format!("{prefix}.{k}"))
                    .collect(),
                None => value_key_names,
            };
            // Mirrors eval_children_with_causes' cause-tag collision renaming.
            insert_no_collision(&mut merged, cause_tag, prefixed_value_keys);
        }
    }

    Ok(merged)
}

/// The children's cause tags in child order, named as
/// `merge_children_cause_value_keys` names them: a child's tags are taken in
/// sorted order when one has to be renamed, and keep the child's own order in
/// the result.
fn merge_children_cause_tags(children: &[Box<dyn ConstraintEvaluator>]) -> Vec<String> {
    let mut taken: HashMap<String, ()> = HashMap::new();
    let mut merged = Vec::new();
    for child in children {
        let tags = child.cause_tags();
        let mut sorted: Vec<&String> = tags.iter().collect();
        sorted.sort();
        let mut renamed: HashMap<&String, String> = HashMap::new();
        for tag in sorted {
            let mut name = tag.clone();
            let mut suffix = 2;
            while taken.contains_key(&name) {
                name = format!("{tag}_{suffix}");
                suffix += 1;
            }
            taken.insert(name.clone(), ());
            renamed.insert(tag, name);
        }
        merged.extend(tags.iter().map(|tag| renamed[tag].clone()));
    }
    merged
}

fn validate_unit_vector_shape(target_unit_vectors: &Array2<f64>) -> PyResult<()> {
    if target_unit_vectors.ncols() != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "target_unit_vectors must have shape (N, 3)",
        ));
    }
    Ok(())
}

fn eval_constraint_batch_from_unit_vectors(
    constraint: &dyn ConstraintEvaluator,
    ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
    target_unit_vectors: &Array2<f64>,
    time_indices: Option<&[usize]>,
) -> PyResult<Array2<bool>> {
    validate_unit_vector_shape(target_unit_vectors)?;

    if let Some(result) =
        constraint.in_constraint_batch_unit_vectors(ephemeris, target_unit_vectors, time_indices)?
    {
        return Ok(result);
    }

    let (target_ras, target_decs) = unit_vectors_to_radec_batch(target_unit_vectors);
    constraint.in_constraint_batch(ephemeris, &target_ras, &target_decs, time_indices)
}

fn eval_constraints_batch_from_unit_vectors(
    constraints: &[Box<dyn ConstraintEvaluator>],
    ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
    target_unit_vectors: &Array2<f64>,
    time_indices: Option<&[usize]>,
) -> PyResult<Vec<Array2<bool>>> {
    validate_unit_vector_shape(target_unit_vectors)?;

    let mut fallback_radec: Option<(Vec<f64>, Vec<f64>)> = None;
    let mut results = Vec::with_capacity(constraints.len());

    for constraint in constraints {
        if let Some(result) = constraint.in_constraint_batch_unit_vectors(
            ephemeris,
            target_unit_vectors,
            time_indices,
        )? {
            results.push(result);
        } else {
            let (target_ras, target_decs) = fallback_radec
                .get_or_insert_with(|| unit_vectors_to_radec_batch(target_unit_vectors));
            results.push(constraint.in_constraint_batch(
                ephemeris,
                target_ras,
                target_decs,
                time_indices,
            )?);
        }
    }

    Ok(results)
}

pub(super) struct AndEvaluator {
    pub(super) constraints: Vec<Box<dyn ConstraintEvaluator>>,
}

impl ConstraintEvaluator for AndEvaluator {
    fn prepare_attributed_roll_sweep<'a>(
        &'a self,
        ephemeris: &'a dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &'a [f64],
        decs: &'a [f64],
        indices: Option<&'a [usize]>,
    ) -> PyResult<Option<roll_sweep::PreparedAttributedRollEvaluator<'a>>> {
        Ok(Some(prepare_children_with_causes(
            &self.constraints,
            ephemeris,
            ras,
            decs,
            indices,
            move |count| count == self.constraints.len(),
        )?))
    }

    fn is_expensive(&self) -> bool {
        self.constraints.iter().any(|c| c.is_expensive())
    }

    fn mask_diagonal(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &[f64],
        decs: &[f64],
        indices: Option<&[usize]>,
        rolls: Option<&[Option<f64>]>,
    ) -> PyResult<Option<Vec<bool>>> {
        mask_children_diagonal(
            &self.constraints,
            ephemeris,
            ras,
            decs,
            indices,
            rolls,
            true,
        )
    }

    fn evaluate_diagonal(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &[f64],
        decs: &[f64],
        indices: Option<&[usize]>,
    ) -> PyResult<DiagonalEvaluation> {
        evaluate_children_diagonal(&self.constraints, ephemeris, ras, decs, indices, |count| {
            count == self.constraints.len()
        })
    }

    fn evaluate_diagonal_at_rolls(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &[f64],
        decs: &[f64],
        indices: Option<&[usize]>,
        rolls: &[Option<f64>],
    ) -> PyResult<Option<DiagonalEvaluation>> {
        evaluate_children_diagonal_at_rolls(
            &self.constraints,
            ephemeris,
            ras,
            decs,
            indices,
            rolls,
            |count| count == self.constraints.len(),
        )
    }

    fn prepare_roll_sweep<'a>(
        &'a self,
        ephemeris: &'a dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &'a [f64],
        target_decs: &'a [f64],
        time_indices: Option<&'a [usize]>,
        cells: &[RollCell],
    ) -> PyResult<Option<PreparedRollEvaluator<'a>>> {
        let n_children = self.constraints.len();
        Ok(Some(prepare_children(
            &self.constraints,
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            cells,
            move |count| count == n_children,
        )?))
    }

    fn evaluate(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ra: f64,
        target_dec: f64,
        time_indices: Option<&[usize]>,
    ) -> PyResult<ConstraintResult> {
        let times = ephemeris.get_times()?;

        // Build the actual indices we'll iterate over
        let indices: Vec<usize> = if let Some(idx) = time_indices {
            idx.to_vec()
        } else {
            (0..times.len()).collect()
        };

        let times_filtered: Vec<_> = indices.iter().map(|&i| times[i]).collect();

        let violations = track_violations(
            &times_filtered,
            |i| {
                let mut all_violated = true;
                let mut min_severity = f64::MAX;

                // Use the ORIGINAL index, not the loop index
                let original_idx = indices[i];

                // Check each constraint at this time
                for constraint in &self.constraints {
                    let result = constraint.evaluate(
                        ephemeris,
                        target_ra,
                        target_dec,
                        Some(&[original_idx]),
                    );
                    if let Ok(ref res) = result {
                        if res.violations.is_empty() {
                            all_violated = false;
                        } else {
                            for violation in &res.violations {
                                min_severity = min_severity.min(violation.max_severity);
                            }
                        }
                    } else {
                        all_violated = false;
                    }
                }

                (
                    all_violated,
                    if min_severity == f64::MAX {
                        1.0
                    } else {
                        min_severity
                    },
                )
            },
            |i, _is_open| {
                let mut descriptions = Vec::new();
                let original_idx = indices[i];

                // Get descriptions from all violated constraints at this time
                for constraint in &self.constraints {
                    let result = constraint.evaluate(
                        ephemeris,
                        target_ra,
                        target_dec,
                        Some(&[original_idx]),
                    );
                    if let Ok(ref res) = result {
                        for violation in &res.violations {
                            descriptions.push(violation.description.clone());
                        }
                    }
                }

                if descriptions.is_empty() {
                    "AND violation".to_string()
                } else {
                    format!("AND violation: {}", descriptions.join("; "))
                }
            },
        );

        let all_satisfied = violations.is_empty();
        Ok(ConstraintResult::new(
            violations,
            all_satisfied,
            self.name(),
            times_filtered,
        ))
    }

    fn in_constraint_batch(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> pyo3::PyResult<Array2<bool>> {
        if target_ras.len() != target_decs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_ras and target_decs must have the same length",
            ));
        }

        combine_child_masks(
            self.constraints.iter().map(|c| &**c).collect(),
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            None,
            true,
        )
    }

    fn in_constraint_batch_unit_vectors(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_indices: Option<&[usize]>,
    ) -> PyResult<Option<Array2<bool>>> {
        let results = eval_constraints_batch_from_unit_vectors(
            &self.constraints,
            ephemeris,
            target_unit_vectors,
            time_indices,
        )?;

        let n_times = if let Some(first) = results.first() {
            first.ncols()
        } else {
            time_indices
                .map(|idx| idx.len())
                .unwrap_or(ephemeris.get_times()?.len())
        };

        let n_targets = target_unit_vectors.nrows();

        if results.is_empty() {
            return Ok(Some(Array2::from_elem((n_targets, n_times), true)));
        }

        let result = fold_masks(results, |a, b| a & b);

        Ok(Some(result))
    }

    fn in_constraint_batch_at_roll(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        roll_deg: EvaluationRoll,
    ) -> pyo3::PyResult<Array2<bool>> {
        if target_ras.len() != target_decs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_ras and target_decs must have the same length",
            ));
        }
        if self.is_expensive() {
            return combine_child_masks(
                self.constraints.iter().map(|c| &**c).collect(),
                ephemeris,
                target_ras,
                target_decs,
                time_indices,
                Some(roll_deg),
                true,
            );
        }
        let times = ephemeris.get_times()?;
        let n_times = time_indices.map(|idx| idx.len()).unwrap_or(times.len());
        let results: Result<Vec<_>, _> = self
            .constraints
            .iter()
            .map(|c| {
                c.in_constraint_batch_at_roll(
                    ephemeris,
                    target_ras,
                    target_decs,
                    time_indices,
                    roll_deg,
                )
            })
            .collect();
        let results = results?;
        let n_targets = target_ras.len();
        if results.is_empty() {
            return Ok(Array2::from_elem((n_targets, n_times), true));
        }
        let result = fold_masks(results, |a, b| a & b);
        Ok(result)
    }

    fn is_target_dependent(&self) -> bool {
        self.constraints.iter().any(|c| c.is_target_dependent())
    }

    fn values_depend_on_target(&self) -> bool {
        self.constraints.iter().any(|c| c.values_depend_on_target())
    }

    fn applies_target_corrections(&self) -> bool {
        self.constraints
            .iter()
            .all(|c| c.applies_target_corrections())
    }

    fn is_roll_dependent(&self) -> bool {
        self.constraints.iter().any(|c| c.is_roll_dependent())
    }

    fn follows_sweep_roll(&self) -> bool {
        self.constraints.iter().any(|c| c.follows_sweep_roll())
    }

    /// Hoist roll-independent children: `AND_step (V_indep ∧ V_dep_at_step)
    /// = V_indep ∧ AND_step (V_dep_at_step)` since V_indep doesn't depend on the roll.
    fn in_constraint_batch_constrained_at_every_roll(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        n_roll_samples: usize,
    ) -> PyResult<Array2<bool>> {
        sweep_combination(
            &self.constraints,
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            n_roll_samples,
            true,
        )
    }

    fn field_of_regard_violated_at_roll(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_index: usize,
        roll_deg: f64,
    ) -> PyResult<Vec<bool>> {
        let n_targets = target_unit_vectors.nrows();
        if self.constraints.is_empty() {
            return Ok(vec![true; n_targets]);
        }
        let mut result = self.constraints[0].field_of_regard_violated_at_roll(
            ephemeris,
            target_unit_vectors,
            time_index,
            roll_deg,
        )?;
        for constraint in &self.constraints[1..] {
            let sub = constraint.field_of_regard_violated_at_roll(
                ephemeris,
                target_unit_vectors,
                time_index,
                roll_deg,
            )?;
            for i in 0..n_targets {
                result[i] = result[i] && sub[i];
            }
        }
        Ok(result)
    }

    /// AND decomposes trivially through the universal quantifier:
    /// `∀θ. ⋀_c c(θ) violated  =  ⋀_c (∀θ. c(θ) violated)`,
    /// i.e. the AND combinator's FoR-violation is the AND of each child's FoR-violation.
    /// Each child therefore gets to use its own optimised `field_of_regard_violated_batch`
    /// (e.g. bright_star's cached gnomonic projection), avoiding the default coupled sweep
    /// that would re-call every child once per roll step.
    fn field_of_regard_violated_batch(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_index: usize,
        n_roll_samples: usize,
    ) -> PyResult<Vec<bool>> {
        let n_targets = target_unit_vectors.nrows();
        if self.constraints.is_empty() {
            return Ok(vec![true; n_targets]);
        }
        // The decomposition needs each child's own "violated at every roll".
        // A child that only follows a sweep (stray light) has none: alone it
        // is evaluated at its nominal attitude. Sweep such a tree jointly.
        if self.is_roll_dependent()
            && self
                .constraints
                .iter()
                .any(|c| c.follows_sweep_roll() && !c.is_roll_dependent())
        {
            let (ras, decs) = unit_vectors_to_radec_batch(target_unit_vectors);
            let result = sweep_combination(
                &self.constraints,
                ephemeris,
                &ras,
                &decs,
                Some(&[time_index]),
                n_roll_samples,
                true,
            )?;
            return Ok(result.column(0).to_vec());
        }

        let mut result = self.constraints[0].field_of_regard_violated_batch(
            ephemeris,
            target_unit_vectors,
            time_index,
            n_roll_samples,
        )?;
        for c in &self.constraints[1..] {
            if result.iter().all(|&v| !v) {
                return Ok(result); // every target already accessible — AND can't flip it back
            }
            let sub = c.field_of_regard_violated_batch(
                ephemeris,
                target_unit_vectors,
                time_index,
                n_roll_samples,
            )?;
            for i in 0..n_targets {
                result[i] = result[i] && sub[i];
            }
        }
        Ok(result)
    }

    fn compute_named_values(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<HashMap<String, Array2<f64>>> {
        self.compute_named_values_at_roll(ephemeris, target_ras, target_decs, time_indices, None)
    }

    fn compute_named_values_at_roll(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        target_roll: Option<f64>,
    ) -> PyResult<HashMap<String, Array2<f64>>> {
        merge_children_named_values(
            &self.constraints,
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            target_roll,
        )
    }

    fn cause_tags(&self) -> Vec<String> {
        merge_children_cause_tags(&self.constraints)
    }

    fn compute_cause_value_keys(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<HashMap<String, Vec<String>>> {
        merge_children_cause_value_keys(
            &self.constraints,
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
        )
    }

    /// One traversal produces both this AND's combined mask and its subtree's leaf
    /// masks: each child is evaluated exactly once and its own combined result is
    /// AND-folded here, rather than the whole subtree being walked once for the
    /// combined answer and again for attribution.
    fn in_constraint_batch_with_causes(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        roll_deg: Option<EvaluationRoll>,
    ) -> PyResult<BatchWithCauses> {
        combinator_batch_with_causes(
            &self.constraints,
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            roll_deg,
            |children_violated, n_targets, n_times| {
                // Preserve vacuous truth: AND over zero constraints is true everywhere.
                let mut children_violated = children_violated.into_iter();
                match children_violated.next() {
                    None => Array2::from_elem((n_targets, n_times), true),
                    Some(mut acc) => {
                        for sub_result in children_violated {
                            acc.zip_mut_with(&sub_result, |x, &y| *x &= y);
                        }
                        acc
                    }
                }
            },
        )
    }

    fn name(&self) -> String {
        self.name_at_roll(None)
    }

    fn name_at_roll(&self, target_roll: Option<f64>) -> String {
        format!(
            "AND({})",
            self.constraints
                .iter()
                .map(|c| c.name_at_roll(target_roll))
                .collect::<Vec<_>>()
                .join(", ")
        )
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

pub(super) struct OrEvaluator {
    pub(super) constraints: Vec<Box<dyn ConstraintEvaluator>>,
}

impl ConstraintEvaluator for OrEvaluator {
    fn prepare_attributed_roll_sweep<'a>(
        &'a self,
        ephemeris: &'a dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &'a [f64],
        decs: &'a [f64],
        indices: Option<&'a [usize]>,
    ) -> PyResult<Option<roll_sweep::PreparedAttributedRollEvaluator<'a>>> {
        Ok(Some(prepare_children_with_causes(
            &self.constraints,
            ephemeris,
            ras,
            decs,
            indices,
            move |count| count > 0,
        )?))
    }

    fn is_expensive(&self) -> bool {
        self.constraints.iter().any(|c| c.is_expensive())
    }

    fn mask_diagonal(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &[f64],
        decs: &[f64],
        indices: Option<&[usize]>,
        rolls: Option<&[Option<f64>]>,
    ) -> PyResult<Option<Vec<bool>>> {
        mask_children_diagonal(
            &self.constraints,
            ephemeris,
            ras,
            decs,
            indices,
            rolls,
            false,
        )
    }

    fn evaluate_diagonal(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &[f64],
        decs: &[f64],
        indices: Option<&[usize]>,
    ) -> PyResult<DiagonalEvaluation> {
        evaluate_children_diagonal(&self.constraints, ephemeris, ras, decs, indices, |count| {
            count > 0
        })
    }

    fn evaluate_diagonal_at_rolls(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &[f64],
        decs: &[f64],
        indices: Option<&[usize]>,
        rolls: &[Option<f64>],
    ) -> PyResult<Option<DiagonalEvaluation>> {
        evaluate_children_diagonal_at_rolls(
            &self.constraints,
            ephemeris,
            ras,
            decs,
            indices,
            rolls,
            |count| count > 0,
        )
    }

    fn prepare_roll_sweep<'a>(
        &'a self,
        ephemeris: &'a dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &'a [f64],
        target_decs: &'a [f64],
        time_indices: Option<&'a [usize]>,
        cells: &[RollCell],
    ) -> PyResult<Option<PreparedRollEvaluator<'a>>> {
        Ok(Some(prepare_children(
            &self.constraints,
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            cells,
            move |count| count > 0,
        )?))
    }

    fn evaluate(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ra: f64,
        target_dec: f64,
        time_indices: Option<&[usize]>,
    ) -> PyResult<ConstraintResult> {
        let times = ephemeris.get_times()?;

        // Build the actual indices we'll iterate over
        let indices: Vec<usize> = if let Some(idx) = time_indices {
            idx.to_vec()
        } else {
            (0..times.len()).collect()
        };

        let times_filtered: Vec<_> = indices.iter().map(|&i| times[i]).collect();

        let violations = track_violations(
            &times_filtered,
            |i| {
                let mut any_violated = false;
                let mut max_severity = 0.0f64;

                // Use the ORIGINAL index, not the loop index
                let original_idx = indices[i];

                // OR logic: violated if ANY sub-constraint is violated
                // (if any constraint blocks observation, target is not visible)
                for constraint in &self.constraints {
                    let result = constraint.evaluate(
                        ephemeris,
                        target_ra,
                        target_dec,
                        Some(&[original_idx]),
                    );
                    if let Ok(ref res) = result {
                        if !res.violations.is_empty() {
                            any_violated = true;
                            for violation in &res.violations {
                                max_severity = max_severity.max(violation.max_severity);
                            }
                        }
                    }
                }

                (any_violated, max_severity)
            },
            |i, _is_open| {
                let mut descriptions = Vec::new();
                let original_idx = indices[i];

                // Get descriptions from all violated constraints at this time
                for constraint in &self.constraints {
                    let result = constraint.evaluate(
                        ephemeris,
                        target_ra,
                        target_dec,
                        Some(&[original_idx]),
                    );
                    if let Ok(ref res) = result {
                        for violation in &res.violations {
                            descriptions.push(violation.description.clone());
                        }
                    }
                }

                if descriptions.is_empty() {
                    "OR violation".to_string()
                } else {
                    format!("OR violation: {}", descriptions.join("; "))
                }
            },
        );

        let all_satisfied = violations.is_empty();
        Ok(ConstraintResult::new(
            violations,
            all_satisfied,
            self.name(),
            times_filtered,
        ))
    }

    fn in_constraint_batch(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> pyo3::PyResult<Array2<bool>> {
        if target_ras.len() != target_decs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_ras and target_decs must have the same length",
            ));
        }

        combine_child_masks(
            self.constraints.iter().map(|c| &**c).collect(),
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            None,
            false,
        )
    }

    fn in_constraint_batch_unit_vectors(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_indices: Option<&[usize]>,
    ) -> PyResult<Option<Array2<bool>>> {
        let results = eval_constraints_batch_from_unit_vectors(
            &self.constraints,
            ephemeris,
            target_unit_vectors,
            time_indices,
        )?;

        let n_times = if let Some(first) = results.first() {
            first.ncols()
        } else {
            time_indices
                .map(|idx| idx.len())
                .unwrap_or(ephemeris.get_times()?.len())
        };

        let n_targets = target_unit_vectors.nrows();

        if results.is_empty() {
            return Ok(Some(Array2::from_elem((n_targets, n_times), false)));
        }

        let result = fold_masks(results, |a, b| a | b);

        Ok(Some(result))
    }

    fn in_constraint_batch_at_roll(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        roll_deg: EvaluationRoll,
    ) -> pyo3::PyResult<Array2<bool>> {
        if target_ras.len() != target_decs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_ras and target_decs must have the same length",
            ));
        }
        if self.is_expensive() {
            return combine_child_masks(
                self.constraints.iter().map(|c| &**c).collect(),
                ephemeris,
                target_ras,
                target_decs,
                time_indices,
                Some(roll_deg),
                false,
            );
        }
        let times = ephemeris.get_times()?;
        let n_times = time_indices.map(|idx| idx.len()).unwrap_or(times.len());
        let results: Result<Vec<_>, _> = self
            .constraints
            .iter()
            .map(|c| {
                c.in_constraint_batch_at_roll(
                    ephemeris,
                    target_ras,
                    target_decs,
                    time_indices,
                    roll_deg,
                )
            })
            .collect();
        let results = results?;
        let n_targets = target_ras.len();
        if results.is_empty() {
            return Ok(Array2::from_elem((n_targets, n_times), false));
        }
        let result = fold_masks(results, |a, b| a | b);
        Ok(result)
    }

    fn is_target_dependent(&self) -> bool {
        self.constraints.iter().any(|c| c.is_target_dependent())
    }

    fn values_depend_on_target(&self) -> bool {
        self.constraints.iter().any(|c| c.values_depend_on_target())
    }

    fn applies_target_corrections(&self) -> bool {
        self.constraints
            .iter()
            .all(|c| c.applies_target_corrections())
    }

    fn is_roll_dependent(&self) -> bool {
        self.constraints.iter().any(|c| c.is_roll_dependent())
    }

    fn follows_sweep_roll(&self) -> bool {
        self.constraints.iter().any(|c| c.follows_sweep_roll())
    }

    /// Hoist roll-independent children: `AND_step (V_indep ∨ V_dep_at_step)
    /// = V_indep ∨ AND_step (V_dep_at_step)` since V_indep doesn't depend on the roll.
    /// Avoids re-evaluating roll-independent siblings 360 times in the outer sweep.
    fn in_constraint_batch_constrained_at_every_roll(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        n_roll_samples: usize,
    ) -> PyResult<Array2<bool>> {
        sweep_combination(
            &self.constraints,
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            n_roll_samples,
            false,
        )
    }

    fn field_of_regard_violated_at_roll(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_index: usize,
        roll_deg: f64,
    ) -> PyResult<Vec<bool>> {
        let n_targets = target_unit_vectors.nrows();
        if self.constraints.is_empty() {
            return Ok(vec![false; n_targets]);
        }
        let mut result = self.constraints[0].field_of_regard_violated_at_roll(
            ephemeris,
            target_unit_vectors,
            time_index,
            roll_deg,
        )?;
        for constraint in &self.constraints[1..] {
            let sub = constraint.field_of_regard_violated_at_roll(
                ephemeris,
                target_unit_vectors,
                time_index,
                roll_deg,
            )?;
            for i in 0..n_targets {
                result[i] = result[i] || sub[i];
            }
        }
        Ok(result)
    }

    /// Mirror of `in_constraint_batch_constrained_at_every_roll` for the FoR path.
    ///
    /// Hoist roll-independent children out of the sweep — they evaluate to a constant
    /// `V_indep_or` per target, so a target with `V_indep_or[i] = true` is FoR-violated
    /// regardless of θ and is removed from the dep sweep entirely.  When there is exactly
    /// one roll-dependent child left, delegate to its own optimised
    /// `field_of_regard_violated_batch` (this is the `OR(sun_prox, bright_star)` shape that
    /// users typically write).  Multiple dep children stay coupled and sweep together.
    fn field_of_regard_violated_batch(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_index: usize,
        n_roll_samples: usize,
    ) -> PyResult<Vec<bool>> {
        let n_targets = target_unit_vectors.nrows();
        if self.constraints.is_empty() {
            return Ok(vec![false; n_targets]);
        }

        let (indep_children, dep_children): (Vec<_>, Vec<_>) = self
            .constraints
            .iter()
            .partition(|c| !c.follows_sweep_roll());

        if dep_children.len() > 1 {
            // Multiple children need the same sampled roll. Reuse the prepared
            // batch sweep, including its pruning of independently blocked cells.
            let (ras, decs) = unit_vectors_to_radec_batch(target_unit_vectors);
            let result = sweep_combination(
                &self.constraints,
                ephemeris,
                &ras,
                &decs,
                Some(&[time_index]),
                n_roll_samples,
                false,
            )?;
            return Ok(result.column(0).to_vec());
        }

        // V_indep_or — OR of all roll-independent children, evaluated once each.
        let mut v_indep = vec![false; n_targets];
        for c in &indep_children {
            let sub = c.field_of_regard_violated_batch(
                ephemeris,
                target_unit_vectors,
                time_index,
                n_roll_samples,
            )?;
            for i in 0..n_targets {
                v_indep[i] = v_indep[i] || sub[i];
            }
        }

        if dep_children.is_empty() {
            return Ok(v_indep);
        }

        // Preserve the child's specialized sweep, excluding directions already
        // blocked by an independent sibling.
        let active: Vec<_> = (0..n_targets).filter(|&i| !v_indep[i]).collect();
        if active.is_empty() {
            return Ok(v_indep);
        }
        let units = target_unit_vectors.select(ndarray::Axis(0), &active);
        let dep_for = dep_children[0].field_of_regard_violated_batch(
            ephemeris,
            &units,
            time_index,
            n_roll_samples,
        )?;
        for (i, value) in active.into_iter().zip(dep_for) {
            v_indep[i] = value;
        }
        Ok(v_indep)
    }

    fn compute_named_values(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<HashMap<String, Array2<f64>>> {
        self.compute_named_values_at_roll(ephemeris, target_ras, target_decs, time_indices, None)
    }

    fn compute_named_values_at_roll(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        target_roll: Option<f64>,
    ) -> PyResult<HashMap<String, Array2<f64>>> {
        merge_children_named_values(
            &self.constraints,
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            target_roll,
        )
    }

    fn cause_tags(&self) -> Vec<String> {
        merge_children_cause_tags(&self.constraints)
    }

    fn compute_cause_value_keys(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<HashMap<String, Vec<String>>> {
        merge_children_cause_value_keys(
            &self.constraints,
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
        )
    }

    /// See `AndEvaluator::in_constraint_batch_with_causes` — same single-traversal
    /// fusion, OR-folded.
    fn in_constraint_batch_with_causes(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        roll_deg: Option<EvaluationRoll>,
    ) -> PyResult<BatchWithCauses> {
        combinator_batch_with_causes(
            &self.constraints,
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            roll_deg,
            |children_violated, n_targets, n_times| {
                // Preserve identity: OR over zero constraints is false everywhere.
                let mut violated = Array2::from_elem((n_targets, n_times), false);
                for sub_result in &children_violated {
                    violated.zip_mut_with(sub_result, |x, &y| *x |= y);
                }
                violated
            },
        )
    }

    fn name(&self) -> String {
        self.name_at_roll(None)
    }

    fn name_at_roll(&self, target_roll: Option<f64>) -> String {
        format!(
            "OR({})",
            self.constraints
                .iter()
                .map(|c| c.name_at_roll(target_roll))
                .collect::<Vec<_>>()
                .join(", ")
        )
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

pub(super) struct NotEvaluator {
    pub(super) constraint: Box<dyn ConstraintEvaluator>,
}

impl ConstraintEvaluator for NotEvaluator {
    fn prepare_attributed_roll_sweep<'a>(
        &'a self,
        ephemeris: &'a dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &'a [f64],
        decs: &'a [f64],
        indices: Option<&'a [usize]>,
    ) -> PyResult<Option<roll_sweep::PreparedAttributedRollEvaluator<'a>>> {
        let inner =
            roll_sweep::prepare_with_causes(&*self.constraint, ephemeris, ras, decs, indices)?;
        Ok(Some(roll_sweep::PreparedAttributedRollEvaluator::new(
            move |roll| {
                let inner = inner.evaluate(roll)?;
                Ok(BatchWithCauses {
                    violated: inner.violated.mapv(|v| !v),
                    named: inner
                        .named
                        .into_iter()
                        .map(|(key, arr)| (format!("not.{key}"), arr))
                        .collect(),
                })
            },
        )))
    }

    fn is_expensive(&self) -> bool {
        self.constraint.is_expensive()
    }

    fn mask_diagonal(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &[f64],
        decs: &[f64],
        indices: Option<&[usize]>,
        rolls: Option<&[Option<f64>]>,
    ) -> PyResult<Option<Vec<bool>>> {
        Ok(self
            .constraint
            .mask_diagonal(ephemeris, ras, decs, indices, rolls)?
            .map(|mask| mask.into_iter().map(|violated| !violated).collect()))
    }

    fn evaluate_diagonal(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &[f64],
        decs: &[f64],
        indices: Option<&[usize]>,
    ) -> PyResult<DiagonalEvaluation> {
        self.constraint
            .evaluate_diagonal(ephemeris, ras, decs, indices)
            .map(negated_diagonal)
    }

    fn evaluate_diagonal_at_rolls(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &[f64],
        decs: &[f64],
        indices: Option<&[usize]>,
        rolls: &[Option<f64>],
    ) -> PyResult<Option<DiagonalEvaluation>> {
        Ok(self
            .constraint
            .evaluate_diagonal_at_rolls(ephemeris, ras, decs, indices, rolls)?
            .map(negated_diagonal))
    }

    fn prepare_roll_sweep<'a>(
        &'a self,
        ephemeris: &'a dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &'a [f64],
        target_decs: &'a [f64],
        time_indices: Option<&'a [usize]>,
        cells: &[RollCell],
    ) -> PyResult<Option<PreparedRollEvaluator<'a>>> {
        let child = roll_sweep::prepare(
            &*self.constraint,
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            cells,
        )?;
        Ok(Some(PreparedRollEvaluator::new(move |cells, roll| {
            Ok(child
                .evaluate(cells, roll)?
                .into_iter()
                .map(|v| !v)
                .collect())
        })))
    }

    fn evaluate(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ra: f64,
        target_dec: f64,
        time_indices: Option<&[usize]>,
    ) -> PyResult<ConstraintResult> {
        let times = ephemeris.get_times()?;

        // Build the filtered timeline – consistent with And/Or/AtLeast evaluators.
        let indices: Vec<usize> = if let Some(idx) = time_indices {
            idx.to_vec()
        } else {
            (0..times.len()).collect()
        };
        let times_filtered: Vec<_> = indices.iter().map(|&i| times[i]).collect();

        let result = self
            .constraint
            .evaluate(ephemeris, target_ra, target_dec, time_indices)?;

        // Invert violations over times_filtered only, not the full timeline.
        let mut inverted_violations = Vec::new();

        if times_filtered.is_empty() {
            // Nothing to invert.
        } else if result.violations.is_empty() {
            // Inner constraint was satisfied everywhere in the subset → NOT is violated everywhere.
            inverted_violations.push(ConstraintViolation {
                start_time_internal: times_filtered[0],
                end_time_internal: times_filtered[times_filtered.len() - 1],
                max_severity: 1.0,
                description: format!(
                    "NOT({}): inner constraint was satisfied",
                    self.constraint.name()
                ),
            });
        } else {
            // Find gaps between violations within times_filtered (gaps become new violations).
            let mut last_end = times_filtered[0];

            for violation in &result.violations {
                if last_end < violation.start_time_internal {
                    inverted_violations.push(ConstraintViolation {
                        start_time_internal: last_end,
                        end_time_internal: violation.start_time_internal,
                        max_severity: 0.5,
                        description: format!(
                            "NOT({}): inner constraint was satisfied",
                            self.constraint.name()
                        ),
                    });
                }
                last_end = violation.end_time_internal;
            }

            // Check for a gap after the last violation.
            let final_time = times_filtered[times_filtered.len() - 1];
            if last_end < final_time {
                inverted_violations.push(ConstraintViolation {
                    start_time_internal: last_end,
                    end_time_internal: final_time,
                    max_severity: 0.5,
                    description: format!(
                        "NOT({}): inner constraint was satisfied",
                        self.constraint.name()
                    ),
                });
            }
        }

        let all_satisfied = inverted_violations.is_empty();
        Ok(ConstraintResult::new(
            inverted_violations,
            all_satisfied,
            self.name(),
            times_filtered,
        ))
    }

    fn in_constraint_batch(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> pyo3::PyResult<Array2<bool>> {
        let sub_result = self.constraint.in_constraint_batch(
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
        )?;
        Ok(invert_mask(sub_result))
    }

    fn in_constraint_batch_unit_vectors(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_indices: Option<&[usize]>,
    ) -> PyResult<Option<Array2<bool>>> {
        let sub_result = eval_constraint_batch_from_unit_vectors(
            self.constraint.as_ref(),
            ephemeris,
            target_unit_vectors,
            time_indices,
        )?;

        Ok(Some(invert_mask(sub_result)))
    }

    fn in_constraint_batch_at_roll(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        roll_deg: EvaluationRoll,
    ) -> pyo3::PyResult<Array2<bool>> {
        let sub_result = self.constraint.in_constraint_batch_at_roll(
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            roll_deg,
        )?;
        Ok(invert_mask(sub_result))
    }

    fn is_target_dependent(&self) -> bool {
        self.constraint.is_target_dependent()
    }

    fn values_depend_on_target(&self) -> bool {
        self.constraint.values_depend_on_target()
    }

    fn applies_target_corrections(&self) -> bool {
        self.constraint.applies_target_corrections()
    }

    fn is_roll_dependent(&self) -> bool {
        self.constraint.is_roll_dependent()
    }

    fn follows_sweep_roll(&self) -> bool {
        self.constraint.follows_sweep_roll()
    }

    fn field_of_regard_violated_at_roll(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_index: usize,
        roll_deg: f64,
    ) -> PyResult<Vec<bool>> {
        let sub = self.constraint.field_of_regard_violated_at_roll(
            ephemeris,
            target_unit_vectors,
            time_index,
            roll_deg,
        )?;
        // NOTE: Do not negate here: inner result is already aggregated over roll freedom.
        Ok(sub)
    }

    fn compute_named_values(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<HashMap<String, Array2<f64>>> {
        self.compute_named_values_at_roll(ephemeris, target_ras, target_decs, time_indices, None)
    }

    fn compute_named_values_at_roll(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        target_roll: Option<f64>,
    ) -> PyResult<HashMap<String, Array2<f64>>> {
        // Single child, no collision risk - pass its values straight through unprefixed.
        self.constraint.compute_named_values_at_roll(
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            target_roll,
        )
    }

    fn cause_tags(&self) -> Vec<String> {
        self.constraint
            .cause_tags()
            .into_iter()
            .map(|tag| format!("not.{tag}"))
            .collect()
    }

    fn compute_cause_value_keys(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<HashMap<String, Vec<String>>> {
        // Cause tags get "not." (matching in_constraint_batch_with_causes); value keys
        // pass through unprefixed (matching compute_named_values' passthrough — "single
        // child, no collision risk").
        let child_map = self.constraint.compute_cause_value_keys(
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
        )?;
        Ok(child_map
            .into_iter()
            .map(|(cause_tag, value_keys)| (format!("not.{cause_tag}"), value_keys))
            .collect())
    }

    /// One traversal of the wrapped subtree yields both the negated combined mask and
    /// its leaf masks.
    ///
    /// The leaf masks are left *uninverted* — cause attribution reports whether the
    /// underlying leaf condition (e.g. "too close to sun") itself changed, not the
    /// NOT-negated combined value — but their keys are prefixed with "not." so a
    /// wrapped leaf's cause tag is never mistaken for its non-negated counterpart,
    /// matching how `merge_children_named_values` already tags a NOT child when nested
    /// under AND/OR/XOR/AT_LEAST.
    fn in_constraint_batch_with_causes(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        roll_deg: Option<EvaluationRoll>,
    ) -> PyResult<BatchWithCauses> {
        let inner = self.constraint.in_constraint_batch_with_causes(
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            roll_deg,
        )?;
        Ok(BatchWithCauses {
            violated: inner.violated.mapv(|v| !v),
            named: inner
                .named
                .into_iter()
                .map(|(key, arr)| (format!("not.{key}"), arr))
                .collect(),
        })
    }

    fn name(&self) -> String {
        self.name_at_roll(None)
    }

    fn name_at_roll(&self, target_roll: Option<f64>) -> String {
        format!("NOT({})", self.constraint.name_at_roll(target_roll))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

pub(super) struct XorEvaluator {
    pub(super) constraints: Vec<Box<dyn ConstraintEvaluator>>,
}

impl ConstraintEvaluator for XorEvaluator {
    fn prepare_attributed_roll_sweep<'a>(
        &'a self,
        ephemeris: &'a dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &'a [f64],
        decs: &'a [f64],
        indices: Option<&'a [usize]>,
    ) -> PyResult<Option<roll_sweep::PreparedAttributedRollEvaluator<'a>>> {
        Ok(Some(prepare_children_with_causes(
            &self.constraints,
            ephemeris,
            ras,
            decs,
            indices,
            move |count| count == 1,
        )?))
    }

    fn is_expensive(&self) -> bool {
        self.constraints.iter().any(|c| c.is_expensive())
    }

    fn evaluate_diagonal(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &[f64],
        decs: &[f64],
        indices: Option<&[usize]>,
    ) -> PyResult<DiagonalEvaluation> {
        evaluate_children_diagonal(&self.constraints, ephemeris, ras, decs, indices, |count| {
            count == 1
        })
    }

    fn evaluate_diagonal_at_rolls(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &[f64],
        decs: &[f64],
        indices: Option<&[usize]>,
        rolls: &[Option<f64>],
    ) -> PyResult<Option<DiagonalEvaluation>> {
        evaluate_children_diagonal_at_rolls(
            &self.constraints,
            ephemeris,
            ras,
            decs,
            indices,
            rolls,
            |count| count == 1,
        )
    }

    fn prepare_roll_sweep<'a>(
        &'a self,
        ephemeris: &'a dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &'a [f64],
        target_decs: &'a [f64],
        time_indices: Option<&'a [usize]>,
        cells: &[RollCell],
    ) -> PyResult<Option<PreparedRollEvaluator<'a>>> {
        Ok(Some(prepare_children(
            &self.constraints,
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            cells,
            move |count| count == 1,
        )?))
    }

    fn evaluate(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ra: f64,
        target_dec: f64,
        time_indices: Option<&[usize]>,
    ) -> PyResult<ConstraintResult> {
        let times = ephemeris.get_times()?;

        // Build the filtered timeline – consistent with And/Or/Not/AtLeast evaluators.
        let indices: Vec<usize> = if let Some(idx) = time_indices {
            idx.to_vec()
        } else {
            (0..times.len()).collect()
        };
        let times_filtered: Vec<_> = indices.iter().map(|&i| times[i]).collect();

        // Evaluate all constraints
        let results: Vec<_> = self
            .constraints
            .iter()
            .map(|c| c.evaluate(ephemeris, target_ra, target_dec, time_indices))
            .collect::<PyResult<Vec<_>>>()?;

        // Violate when EXACTLY ONE sub-constraint is violated
        let mut merged_violations = Vec::new();
        let mut current_violation: Option<(usize, f64, Vec<String>)> = None;

        for (i, time) in times_filtered.iter().enumerate() {
            let mut active: Vec<&ConstraintViolation> = Vec::new();

            for result in &results {
                for violation in &result.violations {
                    if violation.start_time_internal <= *time
                        && *time <= violation.end_time_internal
                    {
                        active.push(violation);
                        break;
                    }
                }
            }

            if active.len() == 1 {
                let violation = active[0];
                match &mut current_violation {
                    Some((_, sev, descs)) => {
                        *sev = sev.max(violation.max_severity);
                        if !descs.iter().any(|d| d == &violation.description) {
                            descs.push(violation.description.clone());
                        }
                    }
                    None => {
                        current_violation = Some((
                            i,
                            violation.max_severity,
                            vec![violation.description.clone()],
                        ));
                    }
                }
            } else if let Some((start_idx, severity, descs)) = current_violation.take() {
                merged_violations.push(ConstraintViolation {
                    start_time_internal: times_filtered[start_idx],
                    end_time_internal: times_filtered[i - 1],
                    max_severity: severity,
                    description: format!("XOR violation: {}", descs.join("; ")),
                });
            }
        }

        if let Some((start_idx, severity, descs)) = current_violation {
            merged_violations.push(ConstraintViolation {
                start_time_internal: times_filtered[start_idx],
                end_time_internal: times_filtered[times_filtered.len() - 1],
                max_severity: severity,
                description: format!("XOR violation: {}", descs.join("; ")),
            });
        }

        let all_satisfied = merged_violations.is_empty();
        Ok(ConstraintResult::new(
            merged_violations,
            all_satisfied,
            self.name(),
            times_filtered,
        ))
    }

    fn in_constraint_batch(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> pyo3::PyResult<Array2<bool>> {
        if target_ras.len() != target_decs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_ras and target_decs must have the same length",
            ));
        }

        let times = ephemeris.get_times()?;
        // Use filtered time count if time_indices provided, otherwise full times
        let n_times = time_indices.map(|idx| idx.len()).unwrap_or(times.len());

        // Evaluate all sub-constraints in batch
        let results: Result<Vec<_>, _> = self
            .constraints
            .iter()
            .map(|c| c.in_constraint_batch(ephemeris, target_ras, target_decs, time_indices))
            .collect();
        let results = results?;

        let n_targets = target_ras.len();
        let result = fold_children_by_count(&results, n_targets, n_times, |count| count == 1);

        Ok(result)
    }

    fn in_constraint_batch_unit_vectors(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_indices: Option<&[usize]>,
    ) -> PyResult<Option<Array2<bool>>> {
        let results = eval_constraints_batch_from_unit_vectors(
            &self.constraints,
            ephemeris,
            target_unit_vectors,
            time_indices,
        )?;

        let n_times = if let Some(first) = results.first() {
            first.ncols()
        } else {
            time_indices
                .map(|idx| idx.len())
                .unwrap_or(ephemeris.get_times()?.len())
        };

        let n_targets = target_unit_vectors.nrows();
        let result = fold_children_by_count(&results, n_targets, n_times, |count| count == 1);

        Ok(Some(result))
    }

    fn in_constraint_batch_at_roll(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        roll_deg: EvaluationRoll,
    ) -> pyo3::PyResult<Array2<bool>> {
        if target_ras.len() != target_decs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_ras and target_decs must have the same length",
            ));
        }
        let times = ephemeris.get_times()?;
        let n_times = time_indices.map(|idx| idx.len()).unwrap_or(times.len());
        let results: Result<Vec<_>, _> = self
            .constraints
            .iter()
            .map(|c| {
                c.in_constraint_batch_at_roll(
                    ephemeris,
                    target_ras,
                    target_decs,
                    time_indices,
                    roll_deg,
                )
            })
            .collect();
        let results = results?;
        let n_targets = target_ras.len();
        let result = fold_children_by_count(&results, n_targets, n_times, |count| count == 1);
        Ok(result)
    }

    fn is_target_dependent(&self) -> bool {
        self.constraints.iter().any(|c| c.is_target_dependent())
    }

    fn values_depend_on_target(&self) -> bool {
        self.constraints.iter().any(|c| c.values_depend_on_target())
    }

    fn applies_target_corrections(&self) -> bool {
        self.constraints
            .iter()
            .all(|c| c.applies_target_corrections())
    }

    fn is_roll_dependent(&self) -> bool {
        self.constraints.iter().any(|c| c.is_roll_dependent())
    }

    fn follows_sweep_roll(&self) -> bool {
        self.constraints.iter().any(|c| c.follows_sweep_roll())
    }

    fn field_of_regard_violated_at_roll(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_index: usize,
        roll_deg: f64,
    ) -> PyResult<Vec<bool>> {
        let n_targets = target_unit_vectors.nrows();
        let sub_results: PyResult<Vec<_>> = self
            .constraints
            .iter()
            .map(|c| {
                c.field_of_regard_violated_at_roll(
                    ephemeris,
                    target_unit_vectors,
                    time_index,
                    roll_deg,
                )
            })
            .collect();
        let sub_results = sub_results?;
        let mut result = Vec::with_capacity(n_targets);
        for i in 0..n_targets {
            let count = sub_results.iter().filter(|r| r[i]).count();
            result.push(count == 1);
        }
        Ok(result)
    }

    fn compute_named_values(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<HashMap<String, Array2<f64>>> {
        self.compute_named_values_at_roll(ephemeris, target_ras, target_decs, time_indices, None)
    }

    fn compute_named_values_at_roll(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        target_roll: Option<f64>,
    ) -> PyResult<HashMap<String, Array2<f64>>> {
        merge_children_named_values(
            &self.constraints,
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            target_roll,
        )
    }

    fn cause_tags(&self) -> Vec<String> {
        merge_children_cause_tags(&self.constraints)
    }

    fn compute_cause_value_keys(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<HashMap<String, Vec<String>>> {
        merge_children_cause_value_keys(
            &self.constraints,
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
        )
    }

    /// See `AndEvaluator::in_constraint_batch_with_causes` — same single-traversal
    /// fusion, folded by "exactly one child violated".
    fn in_constraint_batch_with_causes(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        roll_deg: Option<EvaluationRoll>,
    ) -> PyResult<BatchWithCauses> {
        combinator_batch_with_causes(
            &self.constraints,
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            roll_deg,
            |children_violated, n_targets, n_times| {
                fold_children_by_count(&children_violated, n_targets, n_times, |count| count == 1)
            },
        )
    }

    fn name(&self) -> String {
        self.name_at_roll(None)
    }

    fn name_at_roll(&self, target_roll: Option<f64>) -> String {
        format!(
            "XOR({})",
            self.constraints
                .iter()
                .map(|c| c.name_at_roll(target_roll))
                .collect::<Vec<_>>()
                .join(", ")
        )
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

pub(super) struct AtLeastEvaluator {
    pub(super) constraints: Vec<Box<dyn ConstraintEvaluator>>,
    pub(super) min_violated: usize,
}

impl ConstraintEvaluator for AtLeastEvaluator {
    fn prepare_attributed_roll_sweep<'a>(
        &'a self,
        ephemeris: &'a dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &'a [f64],
        decs: &'a [f64],
        indices: Option<&'a [usize]>,
    ) -> PyResult<Option<roll_sweep::PreparedAttributedRollEvaluator<'a>>> {
        Ok(Some(prepare_children_with_causes(
            &self.constraints,
            ephemeris,
            ras,
            decs,
            indices,
            move |count| count >= self.min_violated,
        )?))
    }

    fn is_expensive(&self) -> bool {
        self.constraints.iter().any(|c| c.is_expensive())
    }

    fn evaluate_diagonal(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &[f64],
        decs: &[f64],
        indices: Option<&[usize]>,
    ) -> PyResult<DiagonalEvaluation> {
        evaluate_children_diagonal(&self.constraints, ephemeris, ras, decs, indices, |count| {
            count >= self.min_violated
        })
    }

    fn evaluate_diagonal_at_rolls(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &[f64],
        decs: &[f64],
        indices: Option<&[usize]>,
        rolls: &[Option<f64>],
    ) -> PyResult<Option<DiagonalEvaluation>> {
        evaluate_children_diagonal_at_rolls(
            &self.constraints,
            ephemeris,
            ras,
            decs,
            indices,
            rolls,
            |count| count >= self.min_violated,
        )
    }

    fn prepare_roll_sweep<'a>(
        &'a self,
        ephemeris: &'a dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &'a [f64],
        target_decs: &'a [f64],
        time_indices: Option<&'a [usize]>,
        cells: &[RollCell],
    ) -> PyResult<Option<PreparedRollEvaluator<'a>>> {
        Ok(Some(prepare_children(
            &self.constraints,
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            cells,
            move |count| count >= self.min_violated,
        )?))
    }

    fn evaluate(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ra: f64,
        target_dec: f64,
        time_indices: Option<&[usize]>,
    ) -> PyResult<ConstraintResult> {
        let times = ephemeris.get_times()?;

        let indices: Vec<usize> = if let Some(idx) = time_indices {
            idx.to_vec()
        } else {
            (0..times.len()).collect()
        };

        let times_filtered: Vec<_> = indices.iter().map(|&i| times[i]).collect();
        let n_times = times_filtered.len();

        let mut violated_descriptions: Vec<Vec<String>> = vec![Vec::new(); n_times];
        let mut is_violated: Vec<bool> = vec![false; n_times];
        let mut severity: Vec<f64> = vec![0.0; n_times];

        // Evaluate each sub-constraint once per selected time index and cache
        // the results for both violation tracking and descriptions.
        for (i, &original_idx) in indices.iter().enumerate() {
            let mut violation_count = 0usize;
            let mut max_severity = 0.0f64;

            for constraint in &self.constraints {
                let result =
                    constraint.evaluate(ephemeris, target_ra, target_dec, Some(&[original_idx]));
                if let Ok(ref res) = result {
                    if !res.violations.is_empty() {
                        violation_count += 1;
                        for violation in &res.violations {
                            max_severity = max_severity.max(violation.max_severity);
                            violated_descriptions[i].push(violation.description.clone());
                        }
                    }
                }
            }

            is_violated[i] = violation_count >= self.min_violated;
            severity[i] = max_severity;
        }

        let violations = track_violations(
            &times_filtered,
            |i| (is_violated[i], severity[i]),
            |i, _is_open| {
                let descriptions = &violated_descriptions[i];

                if descriptions.is_empty() {
                    format!("AT_LEAST(k={}) violation", self.min_violated)
                } else {
                    format!(
                        "AT_LEAST(k={}) violation: {}",
                        self.min_violated,
                        descriptions.join("; ")
                    )
                }
            },
        );

        let all_satisfied = violations.is_empty();
        Ok(ConstraintResult::new(
            violations,
            all_satisfied,
            self.name(),
            times_filtered,
        ))
    }

    fn in_constraint_batch(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> pyo3::PyResult<Array2<bool>> {
        if target_ras.len() != target_decs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_ras and target_decs must have the same length",
            ));
        }

        let times = ephemeris.get_times()?;
        let n_times = time_indices.map(|idx| idx.len()).unwrap_or(times.len());

        let results: Result<Vec<_>, _> = self
            .constraints
            .iter()
            .map(|c| c.in_constraint_batch(ephemeris, target_ras, target_decs, time_indices))
            .collect();
        let results = results?;

        let n_targets = target_ras.len();
        let result = fold_children_by_count(&results, n_targets, n_times, |count| {
            count >= self.min_violated
        });

        Ok(result)
    }

    fn in_constraint_batch_unit_vectors(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_indices: Option<&[usize]>,
    ) -> PyResult<Option<Array2<bool>>> {
        let results = eval_constraints_batch_from_unit_vectors(
            &self.constraints,
            ephemeris,
            target_unit_vectors,
            time_indices,
        )?;

        let n_times = if let Some(first) = results.first() {
            first.ncols()
        } else {
            time_indices
                .map(|idx| idx.len())
                .unwrap_or(ephemeris.get_times()?.len())
        };

        let n_targets = target_unit_vectors.nrows();
        let result = fold_children_by_count(&results, n_targets, n_times, |count| {
            count >= self.min_violated
        });

        Ok(Some(result))
    }

    fn in_constraint_batch_at_roll(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        roll_deg: EvaluationRoll,
    ) -> pyo3::PyResult<Array2<bool>> {
        if target_ras.len() != target_decs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_ras and target_decs must have the same length",
            ));
        }
        let times = ephemeris.get_times()?;
        let n_times = time_indices.map(|idx| idx.len()).unwrap_or(times.len());
        let results: Result<Vec<_>, _> = self
            .constraints
            .iter()
            .map(|c| {
                c.in_constraint_batch_at_roll(
                    ephemeris,
                    target_ras,
                    target_decs,
                    time_indices,
                    roll_deg,
                )
            })
            .collect();
        let results = results?;
        let n_targets = target_ras.len();
        let result = fold_children_by_count(&results, n_targets, n_times, |count| {
            count >= self.min_violated
        });
        Ok(result)
    }

    fn is_target_dependent(&self) -> bool {
        self.constraints.iter().any(|c| c.is_target_dependent())
    }

    fn values_depend_on_target(&self) -> bool {
        self.constraints.iter().any(|c| c.values_depend_on_target())
    }

    fn applies_target_corrections(&self) -> bool {
        self.constraints
            .iter()
            .all(|c| c.applies_target_corrections())
    }

    fn is_roll_dependent(&self) -> bool {
        self.constraints.iter().any(|c| c.is_roll_dependent())
    }

    fn follows_sweep_roll(&self) -> bool {
        self.constraints.iter().any(|c| c.follows_sweep_roll())
    }

    fn field_of_regard_violated_at_roll(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_index: usize,
        roll_deg: f64,
    ) -> PyResult<Vec<bool>> {
        let n_targets = target_unit_vectors.nrows();
        let sub_results: PyResult<Vec<_>> = self
            .constraints
            .iter()
            .map(|c| {
                c.field_of_regard_violated_at_roll(
                    ephemeris,
                    target_unit_vectors,
                    time_index,
                    roll_deg,
                )
            })
            .collect();
        let sub_results = sub_results?;
        let mut result = Vec::with_capacity(n_targets);
        for i in 0..n_targets {
            let count = sub_results.iter().filter(|r| r[i]).count();
            result.push(count >= self.min_violated);
        }
        Ok(result)
    }

    fn compute_named_values(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<HashMap<String, Array2<f64>>> {
        self.compute_named_values_at_roll(ephemeris, target_ras, target_decs, time_indices, None)
    }

    fn compute_named_values_at_roll(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        target_roll: Option<f64>,
    ) -> PyResult<HashMap<String, Array2<f64>>> {
        merge_children_named_values(
            &self.constraints,
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            target_roll,
        )
    }

    fn cause_tags(&self) -> Vec<String> {
        merge_children_cause_tags(&self.constraints)
    }

    fn compute_cause_value_keys(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<HashMap<String, Vec<String>>> {
        merge_children_cause_value_keys(
            &self.constraints,
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
        )
    }

    /// See `AndEvaluator::in_constraint_batch_with_causes` — same single-traversal
    /// fusion, folded by "at least `min_violated` children violated".
    fn in_constraint_batch_with_causes(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        roll_deg: Option<EvaluationRoll>,
    ) -> PyResult<BatchWithCauses> {
        combinator_batch_with_causes(
            &self.constraints,
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            roll_deg,
            |children_violated, n_targets, n_times| {
                fold_children_by_count(&children_violated, n_targets, n_times, |count| {
                    count >= self.min_violated
                })
            },
        )
    }

    fn name(&self) -> String {
        self.name_at_roll(None)
    }

    fn name_at_roll(&self, target_roll: Option<f64>) -> String {
        format!(
            "AT_LEAST(k={}, {})",
            self.min_violated,
            self.constraints
                .iter()
                .map(|c| c.name_at_roll(target_roll))
                .collect::<Vec<_>>()
                .join(", ")
        )
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod attributed_sweep_tests {
    use super::*;
    use crate::constraints::core::sweep_rolls_with_attribution;
    use crate::constraints::test_support::TestEphemeris;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    struct CountingLeaf {
        calls: Arc<AtomicUsize>,
        dependent: bool,
    }

    impl ConstraintEvaluator for CountingLeaf {
        fn evaluate(
            &self,
            _: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
            _: f64,
            _: f64,
            _: Option<&[usize]>,
        ) -> PyResult<ConstraintResult> {
            unreachable!()
        }
        fn in_constraint_batch(
            &self,
            eph: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
            ras: &[f64],
            decs: &[f64],
            indices: Option<&[usize]>,
        ) -> PyResult<Array2<bool>> {
            self.in_constraint_batch_at_roll(eph, ras, decs, indices, EvaluationRoll::Sweep(0.0))
        }
        fn in_constraint_batch_at_roll(
            &self,
            eph: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
            ras: &[f64],
            _: &[f64],
            indices: Option<&[usize]>,
            roll: EvaluationRoll,
        ) -> PyResult<Array2<bool>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let n_times = batch_n_times(eph, indices)?;
            Ok(Array2::from_shape_fn((ras.len(), n_times), |(i, j)| {
                if self.dependent {
                    (roll.degrees() as usize / 15 + i + indices.map_or(j, |idx| idx[j])) % 3 == 0
                } else {
                    eph.data().gcrs.as_ref().unwrap()[[0, 0]] < 0.0
                }
            }))
        }
        fn is_roll_dependent(&self) -> bool {
            self.dependent
        }
        fn name(&self) -> String {
            "SunProximity(test)".into()
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    fn leaf(dependent: bool) -> Box<dyn ConstraintEvaluator> {
        Box::new(CountingLeaf {
            calls: Arc::new(AtomicUsize::new(0)),
            dependent,
        })
    }

    #[test]
    fn independent_causes_run_once_per_sweep_and_refresh_between_calls() {
        let independent = Arc::new(AtomicUsize::new(0));
        let dependent = Arc::new(AtomicUsize::new(0));
        let evaluator = OrEvaluator {
            constraints: vec![
                Box::new(CountingLeaf {
                    calls: independent.clone(),
                    dependent: false,
                }),
                Box::new(CountingLeaf {
                    calls: dependent.clone(),
                    dependent: true,
                }),
            ],
        };
        let mut eph = TestEphemeris::new(5);
        let result =
            sweep_rolls_with_attribution(&evaluator, &eph, &[0.0, 40.0], &[0.0; 2], None, 24)
                .unwrap();
        assert!(result.violated.iter().all(|&v| v));
        assert_eq!(independent.load(Ordering::Relaxed), 1);
        assert_eq!(dependent.load(Ordering::Relaxed), 24);
        assert!(result.named.contains_key("sun") && result.named.contains_key("sun_2"));
        eph.data.gcrs.as_mut().unwrap()[[0, 0]] = 7000.0;
        let refreshed =
            sweep_rolls_with_attribution(&evaluator, &eph, &[0.0, 40.0], &[0.0; 2], None, 24)
                .unwrap();
        assert!(refreshed.violated.iter().all(|&v| !v));
        assert_eq!(independent.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn prepared_nested_operators_match_unprepared_masks_and_cause_tags() {
        let eph = TestEphemeris::new(5);
        let evaluator = AtLeastEvaluator {
            min_violated: 2,
            constraints: vec![
                Box::new(OrEvaluator {
                    constraints: vec![leaf(false), leaf(true)],
                }),
                Box::new(NotEvaluator {
                    constraint: Box::new(AndEvaluator {
                        constraints: vec![leaf(false), leaf(true)],
                    }),
                }),
                Box::new(XorEvaluator {
                    constraints: vec![leaf(true), leaf(false), leaf(true)],
                }),
            ],
        };
        let ras = [10.0, 90.0];
        let decs = [0.0; 2];
        let indices = [4, 1, 1, 0];
        let prepared =
            roll_sweep::prepare_with_causes(&evaluator, &eph, &ras, &decs, Some(&indices)).unwrap();
        for roll in [0.0, 15.0, 45.0, 180.0, 345.0] {
            let expected = evaluator
                .in_constraint_batch_with_causes(
                    &eph,
                    &ras,
                    &decs,
                    Some(&indices),
                    Some(EvaluationRoll::Sweep(roll)),
                )
                .unwrap();
            let actual = prepared.evaluate(roll).unwrap();
            assert_eq!(actual.violated, expected.violated);
            assert_eq!(actual.named, expected.named);
        }
    }
}

#[cfg(test)]
mod short_circuit_tests {
    use super::*;
    use crate::constraints::test_support::TestEphemeris;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    /// Violated where `(target + time row) % modulus == 0` (the target is its
    /// right ascension); counts the cells it is asked about.
    struct Rule {
        modulus: usize,
        expensive: bool,
        cells: Arc<AtomicUsize>,
    }

    impl Rule {
        fn violated(&self, ra: f64, row: usize) -> bool {
            (ra as usize + row).is_multiple_of(self.modulus)
        }
    }

    impl ConstraintEvaluator for Rule {
        fn evaluate(
            &self,
            _: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
            _: f64,
            _: f64,
            _: Option<&[usize]>,
        ) -> PyResult<ConstraintResult> {
            unreachable!()
        }
        fn in_constraint_batch(
            &self,
            eph: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
            ras: &[f64],
            _: &[f64],
            indices: Option<&[usize]>,
        ) -> PyResult<Array2<bool>> {
            let n_times = batch_n_times(eph, indices)?;
            self.cells.fetch_add(ras.len() * n_times, Ordering::Relaxed);
            Ok(Array2::from_shape_fn((ras.len(), n_times), |(i, j)| {
                self.violated(ras[i], indices.map_or(j, |rows| rows[j]))
            }))
        }
        fn mask_diagonal(
            &self,
            _: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
            ras: &[f64],
            _: &[f64],
            indices: Option<&[usize]>,
            _: Option<&[Option<f64>]>,
        ) -> PyResult<Option<Vec<bool>>> {
            self.cells.fetch_add(ras.len(), Ordering::Relaxed);
            let rows = indices.expect("paired callers name their rows");
            Ok(Some(
                ras.iter()
                    .zip(rows)
                    .map(|(&ra, &row)| self.violated(ra, row))
                    .collect(),
            ))
        }
        fn is_expensive(&self) -> bool {
            self.expensive
        }
        fn name(&self) -> String {
            "SunProximity(test)".into()
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    type Counter = Arc<AtomicUsize>;

    /// An expensive rule listed before a cheap one, and their counters.
    fn children(cheap_modulus: usize) -> (Vec<Box<dyn ConstraintEvaluator>>, Counter, Counter) {
        let (cheap, expensive) = (Counter::default(), Counter::default());
        let rules: Vec<Box<dyn ConstraintEvaluator>> = vec![
            Box::new(Rule {
                modulus: 3,
                expensive: true,
                cells: expensive.clone(),
            }),
            Box::new(Rule {
                modulus: cheap_modulus,
                expensive: false,
                cells: cheap.clone(),
            }),
        ];
        (rules, cheap, expensive)
    }

    const RAS: [f64; 4] = [0.0, 1.0, 2.0, 3.0];
    const DECS: [f64; 4] = [0.0; 4];
    const ROWS: [usize; 3] = [4, 0, 1];

    fn cheap_violated(i: usize, j: usize) -> bool {
        (i + ROWS[j]).is_multiple_of(2)
    }

    fn expected(is_and: bool, i: usize, j: usize) -> bool {
        fold_mask(
            is_and,
            cheap_violated(i, j),
            (i + ROWS[j]).is_multiple_of(3),
        )
    }

    #[test]
    fn grid_masks_give_an_expensive_member_only_the_undecided_cells() {
        let eph = TestEphemeris::new(5);
        for is_and in [false, true] {
            let (constraints, cheap, expensive) = children(2);
            let mask = if is_and {
                AndEvaluator { constraints }.in_constraint_batch(&eph, &RAS, &DECS, Some(&ROWS))
            } else {
                OrEvaluator { constraints }.in_constraint_batch(&eph, &RAS, &DECS, Some(&ROWS))
            }
            .unwrap();
            let undecided = (0..12)
                .filter(|c| cheap_violated(c / 3, c % 3) == is_and)
                .count();
            assert!(undecided > 0 && undecided < 12);
            for ((i, j), &violated) in mask.indexed_iter() {
                assert_eq!(violated, expected(is_and, i, j));
            }
            assert_eq!(cheap.load(Ordering::Relaxed), 12);
            assert_eq!(expensive.load(Ordering::Relaxed), undecided);
        }
    }

    #[test]
    fn paired_masks_give_an_expensive_member_only_the_undecided_elements() {
        let eph = TestEphemeris::new(5);
        let ras: Vec<f64> = (0..12).map(|c| RAS[c / 3]).collect();
        let rows: Vec<usize> = (0..12).map(|c| ROWS[c % 3]).collect();
        for is_and in [false, true] {
            let (constraints, cheap, expensive) = children(2);
            let mask = if is_and {
                AndEvaluator { constraints }.mask_diagonal(
                    &eph,
                    &ras,
                    &[0.0; 12],
                    Some(&rows),
                    None,
                )
            } else {
                OrEvaluator { constraints }.mask_diagonal(&eph, &ras, &[0.0; 12], Some(&rows), None)
            }
            .unwrap()
            .unwrap();
            let undecided = (0..12)
                .filter(|c| cheap_violated(c / 3, c % 3) == is_and)
                .count();
            for (c, &violated) in mask.iter().enumerate() {
                assert_eq!(violated, expected(is_and, c / 3, c % 3));
            }
            assert_eq!(cheap.load(Ordering::Relaxed), 12);
            assert_eq!(expensive.load(Ordering::Relaxed), undecided);
        }
    }

    #[test]
    fn a_decided_grid_skips_the_expensive_member_and_an_open_one_uses_its_grid_kernel() {
        let eph = TestEphemeris::new(5);
        // Modulus 1: the cheap rule is violated everywhere, which decides an OR.
        let (constraints, _, expensive) = children(1);
        let mask = OrEvaluator { constraints }
            .in_constraint_batch(&eph, &RAS, &DECS, Some(&ROWS))
            .unwrap();
        assert!(mask.iter().all(|&violated| violated));
        assert_eq!(expensive.load(Ordering::Relaxed), 0);
        // The same rule leaves every cell of an AND open: one whole-grid call.
        let (constraints, _, expensive) = children(1);
        let mask = AndEvaluator { constraints }
            .in_constraint_batch(&eph, &RAS, &DECS, Some(&ROWS))
            .unwrap();
        for ((i, j), &violated) in mask.indexed_iter() {
            assert_eq!(violated, (i + ROWS[j]).is_multiple_of(3));
        }
        assert_eq!(expensive.load(Ordering::Relaxed), 12);
    }

    #[test]
    fn negation_and_nesting_keep_the_short_circuit() {
        let eph = TestEphemeris::new(5);
        let (constraints, _, expensive) = children(2);
        let evaluator = NotEvaluator {
            constraint: Box::new(OrEvaluator { constraints }),
        };
        assert!(evaluator.is_expensive());
        let ras: Vec<f64> = (0..12).map(|c| RAS[c / 3]).collect();
        let rows: Vec<usize> = (0..12).map(|c| ROWS[c % 3]).collect();
        let mask = evaluator
            .mask_diagonal(&eph, &ras, &[0.0; 12], Some(&rows), None)
            .unwrap()
            .unwrap();
        for (c, &violated) in mask.iter().enumerate() {
            assert_eq!(violated, !expected(false, c / 3, c % 3));
        }
        assert_eq!(expensive.load(Ordering::Relaxed), 6);
    }
}
