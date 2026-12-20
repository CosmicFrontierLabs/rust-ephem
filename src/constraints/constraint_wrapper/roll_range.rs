//! Vectorized roll sweeps for `roll_range`. Direction-only leaves can evaluate
//! all samples together. Offset subtrees use the paired attitude evaluator.
use super::json_parser::parse_constraint_json;
use crate::constraints::elementwise::evaluate_elements;
use crate::constraints::solar_roll::{
    circular_diff_deg as solar_circular_diff_deg,
    roll_is_unconstrained as solar_roll_unconstrained, solar_optimal_roll_deg, SolarRollConfig,
};
use crate::ephemeris::ephemeris_common::EphemerisBase;
use pyo3::PyResult;

// ---------------------------------------------------------------------------
// Low-level vector helpers (avoid pulling in a heavy dependency for 3-element ops)
// ---------------------------------------------------------------------------

#[inline]
fn rsv_norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

#[inline]
fn rsv_radec_to_unit(ra_deg: f64, dec_deg: f64) -> [f64; 3] {
    let ra = ra_deg.to_radians();
    let dec = dec_deg.to_radians();
    let (sd, cd) = dec.sin_cos();
    let (sr, cr) = ra.sin_cos();
    [cd * cr, cd * sr, sd]
}

// ---------------------------------------------------------------------------
// Sun-direction helper
// ---------------------------------------------------------------------------

/// Return the normalized sun direction relative to the observer at `time_idx`.
/// Falls back to `[1, 0, 0]` if the positions are degenerate.
pub(super) fn get_sun_unit_at(ephem: &dyn EphemerisBase, time_idx: usize) -> PyResult<[f64; 3]> {
    let sun = ephem.get_sun_positions()?;
    let obs = ephem.get_gcrs_positions()?;
    let v = [
        sun[[time_idx, 0]] - obs[[time_idx, 0]],
        sun[[time_idx, 1]] - obs[[time_idx, 1]],
        sun[[time_idx, 2]] - obs[[time_idx, 2]],
    ];
    let n = rsv_norm(v);
    if n < 1.0e-12 {
        return Ok([1.0, 0.0, 0.0]);
    }
    Ok([v[0] / n, v[1] / n, v[2] / n])
}

// ---------------------------------------------------------------------------
// Vectorized roll sweep
// ---------------------------------------------------------------------------

/// Compute the violated status for every roll sample in a single tree-walk pass.
///
/// Returns `Vec<bool>` of length `rolls.len()` where `result[i] = true` means the
/// constraint is **violated** at spacecraft roll `rolls[i]`.
///
/// Each roll is paired with the corresponding target direction.
pub(super) fn roll_sweep_vec(
    config: &serde_json::Value,
    target_ras: &[f64],
    target_decs: &[f64],
    rolls: &[f64],
    ephem: &dyn EphemerisBase,
    time_idx: usize,
    sun_unit: &[f64; 3],
) -> PyResult<Vec<bool>> {
    let n = rolls.len();
    debug_assert_eq!(target_ras.len(), n);
    debug_assert_eq!(target_decs.len(), n);

    match config.get("type").and_then(|v| v.as_str()) {
        // A boresight changes both the direction and the roll of every
        // sample. Use the paired evaluator so nested offsets, polygons and
        // roll-dependent leaves all see the same attitude as a fixed call.
        Some("boresight_offset") => {
            let evaluator = parse_constraint_json(config)?;
            let fixed: Vec<_> = rolls.iter().copied().map(Some).collect();
            Ok(evaluate_elements(
                evaluator.as_ref(),
                ephem,
                target_ras,
                target_decs,
                &vec![time_idx; n],
                Some(&fixed),
                1,
                false,
            )?
            .violated)
        }

        // OR: violated if ANY child is violated.
        Some("or") => {
            let children = config
                .get("constraints")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err("'or' node is missing 'constraints'")
                })?;
            if children.is_empty() {
                return Ok(vec![false; n]);
            }
            let mut result = roll_sweep_vec(
                &children[0],
                target_ras,
                target_decs,
                rolls,
                ephem,
                time_idx,
                sun_unit,
            )?;
            for child in &children[1..] {
                let child_result = roll_sweep_vec(
                    child,
                    target_ras,
                    target_decs,
                    rolls,
                    ephem,
                    time_idx,
                    sun_unit,
                )?;
                for (r, c) in result.iter_mut().zip(child_result) {
                    *r = *r || c;
                }
            }
            Ok(result)
        }

        // AND: violated only if ALL children are violated.
        Some("and") => {
            let children = config
                .get("constraints")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err("'and' node is missing 'constraints'")
                })?;
            if children.is_empty() {
                return Ok(vec![true; n]); // vacuously all violated
            }
            let mut result = roll_sweep_vec(
                &children[0],
                target_ras,
                target_decs,
                rolls,
                ephem,
                time_idx,
                sun_unit,
            )?;
            for child in &children[1..] {
                let child_result = roll_sweep_vec(
                    child,
                    target_ras,
                    target_decs,
                    rolls,
                    ephem,
                    time_idx,
                    sun_unit,
                )?;
                for (r, c) in result.iter_mut().zip(child_result) {
                    *r = *r && c;
                }
            }
            Ok(result)
        }

        Some("not") => {
            let inner = config.get("constraint").ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("'not' node is missing 'constraint'")
            })?;
            let result = roll_sweep_vec(
                inner,
                target_ras,
                target_decs,
                rolls,
                ephem,
                time_idx,
                sun_unit,
            )?;
            Ok(result.into_iter().map(|v| !v).collect())
        }

        // AT_LEAST: violated if at least `min_violated` children are violated.
        Some("at_least") => {
            let children = config
                .get("constraints")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(
                        "at_least node is missing 'constraints'",
                    )
                })?;
            if children.is_empty() {
                return Ok(vec![false; n]);
            }
            let min_violated = config
                .get("min_violated")
                .and_then(|v| v.as_u64())
                .unwrap_or(1) as usize;

            // collect child results
            let mut child_results: Vec<Vec<bool>> = Vec::with_capacity(children.len());
            for child in children {
                child_results.push(roll_sweep_vec(
                    child,
                    target_ras,
                    target_decs,
                    rolls,
                    ephem,
                    time_idx,
                    sun_unit,
                )?);
            }

            let mut result = vec![false; n];
            for i in 0..n {
                let mut count = 0usize;
                for cr in &child_results {
                    if cr[i] {
                        count += 1;
                        if count >= min_violated {
                            break;
                        }
                    }
                }
                result[i] = count >= min_violated;
            }
            Ok(result)
        }

        // XOR: violated if exactly one child is violated.
        Some("xor") => {
            let children = config
                .get("constraints")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err("xor node is missing 'constraints'")
                })?;
            if children.is_empty() {
                return Ok(vec![false; n]);
            }

            let mut child_results: Vec<Vec<bool>> = Vec::with_capacity(children.len());
            for child in children {
                child_results.push(roll_sweep_vec(
                    child,
                    target_ras,
                    target_decs,
                    rolls,
                    ephem,
                    time_idx,
                    sun_unit,
                )?);
            }

            let mut result = vec![false; n];
            for i in 0..n {
                let count = child_results.iter().filter(|cr| cr[i]).count();
                result[i] = count == 1;
            }
            Ok(result)
        }

        // SolarRoll: analytically check each roll sample against the solar-optimal roll.
        Some("solar_roll") => {
            let cfg: SolarRollConfig = serde_json::from_value(config.clone()).map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "Invalid solar_roll constraint JSON: {e}"
                ))
            })?;
            Ok((0..n)
                .map(|i| {
                    let target = rsv_radec_to_unit(target_ras[i], target_decs[i]);
                    if solar_roll_unconstrained(&target, sun_unit, cfg.panel_normal) {
                        false
                    } else {
                        let opt = solar_optimal_roll_deg(&target, sun_unit, cfg.panel_normal);
                        solar_circular_diff_deg(rolls[i], opt) > cfg.tolerance_deg
                    }
                })
                .collect())
        }

        // Stray light: the candidate roll is the attitude the model is run at,
        // so each roll is its own evaluation of the same pointing.
        Some("stray_light") => {
            let evaluator = parse_constraint_json(config)?;
            (0..n)
                .map(|i| {
                    let mask = evaluator.in_constraint_batch_at_roll(
                        ephem,
                        &target_ras[i..i + 1],
                        &target_decs[i..i + 1],
                        Some(&[time_idx]),
                        crate::constraints::core::EvaluationRoll::Fixed(rolls[i]),
                    )?;
                    Ok(mask[[0, 0]])
                })
                .collect()
        }

        _ => {
            // Leaf constraint (sun, moon, eclipse, …) or unsupported compound (xor,
            // at_least).  Build ONE evaluator, call in_constraint_batch once with all N
            // pre-rotated targets at time_idx.  arr[[i, 0]] = violated status for roll i.
            let evaluator = parse_constraint_json(config)?;
            let arr =
                evaluator.in_constraint_batch(ephem, target_ras, target_decs, Some(&[time_idx]))?;
            Ok((0..n).map(|i| arr[[i, 0]]).collect())
        }
    }
}

/// Resolve sun unit vector at `time_idx`, then run the vectorized roll sweep.
pub(super) fn run_roll_sweep(
    config: &serde_json::Value,
    target_ras: &[f64],
    target_decs: &[f64],
    rolls: &[f64],
    ephem: &dyn EphemerisBase,
    time_idx: usize,
) -> PyResult<Vec<bool>> {
    let sun_unit = get_sun_unit_at(ephem, time_idx)?;
    roll_sweep_vec(
        config,
        target_ras,
        target_decs,
        rolls,
        ephem,
        time_idx,
        &sun_unit,
    )
}
