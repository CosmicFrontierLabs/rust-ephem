use crate::constraints::core::{
    sweep_rolls_with_attribution, track_violations, ConstraintEvaluator, ConstraintResult,
    EvaluationRoll, PARALLEL_MIN_GRID_CELLS,
};
use crate::constraints::diagonal::{
    DiagonalEvaluation, PARALLEL_CHUNK_ELEMENTS, PARALLEL_MIN_ELEMENTS,
};
use crate::constraints::elementwise::evaluate_elements;
use crate::constraints::grid::GridEvaluation;
use crate::ephemeris::ephemeris_common::EphemerisBase;
use crate::ephemeris::sampled_ephemeris::{locate_times, SampledEphemeris};
use crate::ephemeris::FileEphemeris;
use crate::ephemeris::GroundEphemeris;
use crate::ephemeris::OEMEphemeris;
use crate::ephemeris::ParquetEphemeris;
use crate::ephemeris::SPICEEphemeris;
use crate::ephemeris::TLEEphemeris;
use crate::utils::apparent::ObserverAberration;
use crate::utils::parallel::should_parallelize;
use chrono::{DateTime, Utc};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::HashMap;

use super::PyConstraint;

/// Target-vector components corrected per block of times (about 64 MB).
const APPARENT_BLOCK_VALUES: usize = 8_000_000;
/// An apparent paired call finds its distinct ephemeris rows by sorting them
/// when it has fewer elements than one in this many rows, and by marking them
/// in a table of every row otherwise. The table costs time in proportion to
/// the ephemeris, whatever the number of elements.
const DISTINCT_ROWS_TABLE_RATIO: usize = 16;

/// The explicit roll of every target, and the targets that share each roll.
type GroupedRolls<'a> = (&'a [f64], &'a std::collections::BTreeMap<u64, Vec<usize>>);

/// Cells of the target x time grid evaluated at a time when only a summary
/// of each target's row is kept.
const REDUCE_BLOCK_CELLS: usize = 1 << 24;

/// Fewest cells of such a block whose rows are summarised across the cores.
/// Scanning a row costs about a nanosecond per cell or less.
const REDUCE_PARALLEL_MIN_CELLS: usize = 262_144;

/// Cells of an apparent grid evaluated as paired elements in one call.
const APPARENT_PAIRED_BLOCK_CELLS: usize = 1 << 20;

/// The distinct values of `indices` in ascending order, and the place of each
/// index among them. Every index must be below `n_source`.
///
/// Few indices into a long ephemeris are sorted, so the cost follows the
/// indices and not the ephemeris; many are marked in a table of `n_source`
/// entries, which needs no sort.
fn distinct_rows(indices: &[usize], n_source: usize) -> (Vec<usize>, Vec<usize>) {
    if indices.len().saturating_mul(DISTINCT_ROWS_TABLE_RATIO) < n_source {
        let mut rows = indices.to_vec();
        rows.sort_unstable();
        rows.dedup();
        let local = indices
            .iter()
            .map(|row| rows.binary_search(row).expect("every index is among them"))
            .collect();
        return (rows, local);
    }
    let mut place = vec![usize::MAX; n_source];
    for &row in indices {
        place[row] = 0;
    }
    let rows: Vec<usize> = (0..n_source).filter(|&row| place[row] == 0).collect();
    for (position, &row) in rows.iter().enumerate() {
        place[row] = position;
    }
    let local = indices.iter().map(|&row| place[row]).collect();
    (rows, local)
}

/// Read a 1-D sequence of numbers as `f64`s. A NumPy array is copied in one
/// step; anything else goes through `numpy.asarray`, so lists, tuples and
/// arrays of other numeric dtypes are accepted alike.
///
/// Only numbers are accepted. NumPy would also parse strings (`"10.5"`) into
/// floats, which the methods taking a list of floats refuse: a `TypeError`
/// here too.
///
/// Numbers held as Python objects (an object array, a list of `Decimal` or
/// `Fraction`) are converted one by one as `float()` would, which is what
/// those methods do with each element of a list; a string or `None` among
/// them is a `TypeError`.
pub(super) fn extract_f64s(values: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    use numpy::{PyArray1, PyArrayMethods};

    let invalid = |reason: String| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "{name} must be a 1-D sequence of numbers: {reason}"
        ))
    };
    let array = match values.cast::<PyArray1<f64>>() {
        Ok(array) => array.clone(),
        Err(_) => {
            let numpy = values.py().import("numpy")?;
            let as_given = numpy
                .call_method1("asarray", (values,))
                .map_err(|err| invalid(err.to_string()))?;
            let dtype = as_given.getattr("dtype")?;
            let kind: String = dtype.getattr("kind")?.extract()?;
            if kind == "O" {
                if as_given.getattr("ndim")?.extract::<usize>()? != 1 {
                    return Err(invalid("it is not one-dimensional".to_string()));
                }
                return as_given
                    .try_iter()?
                    .enumerate()
                    .map(|(i, item)| {
                        let item = item?;
                        item.extract::<f64>().map_err(|_| {
                            let kind = item
                                .get_type()
                                .name()
                                .map_or_else(|_| "object".to_string(), |n| n.to_string());
                            pyo3::exceptions::PyTypeError::new_err(format!(
                                "{name} must be a 1-D sequence of numbers: {name}[{i}] is a {kind}"
                            ))
                        })
                    })
                    .collect();
            }
            // Booleans, integers and floats.
            if !matches!(kind.as_str(), "b" | "i" | "u" | "f") {
                return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "{name} must be a 1-D sequence of numbers, not of dtype {dtype}"
                )));
            }
            let converted = numpy
                .call_method1("asarray", (as_given, "float64"))
                .map_err(|err| invalid(err.to_string()))?;
            converted
                .cast_into::<PyArray1<f64>>()
                .map_err(|_| invalid("it is not one-dimensional".to_string()))?
        }
    };
    let values = array.readonly().as_array().to_vec();
    Ok(values)
}

impl PyConstraint {
    pub(super) fn parse_datetime_input(times: &Bound<PyAny>) -> PyResult<Vec<DateTime<Utc>>> {
        crate::utils::time_utils::python_datetimes_to_utc(times)
    }

    /// Keep exact-grid queries on the original ephemeris. Off-grid queries use
    /// a small interpolated view at the requested times, in the supplied order.
    pub(super) fn with_evaluation_ephemeris<T, F>(
        &self,
        bound: &Bound<'_, PyAny>,
        times: Option<&Bound<'_, PyAny>>,
        indices: Option<&Bound<'_, PyAny>>,
        mut f: F,
    ) -> PyResult<T>
    where
        F: FnMut(&dyn EphemerisBase, Option<Vec<usize>>) -> PyResult<T>,
    {
        if times.is_some() && indices.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Cannot specify both 'times' and 'indices' parameters",
            ));
        }
        let requested = times.map(Self::parse_datetime_input).transpose()?;
        let indices = indices.map(|arg| self.parse_indices(arg)).transpose()?;
        self.with_ephemeris(bound, |source| {
            let Some(ref times) = requested else {
                // Validate once before any leaf, cached sweep, or empty-target
                // shortcut can use user-supplied indices for unchecked indexing.
                if let Some(ref selected) = indices {
                    let n_times = source
                        .data()
                        .times
                        .as_ref()
                        .ok_or_else(|| {
                            pyo3::exceptions::PyValueError::new_err(
                                "No ephemeris timestamps available",
                            )
                        })?
                        .len();
                    if let Some(index) = selected.iter().find(|&&index| index >= n_times) {
                        return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                            "index {index} out of bounds for ephemeris with {n_times} timestamps"
                        )));
                    }
                }
                return f(source, indices.clone());
            };
            let source_times = source.data().times.as_deref().ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("No ephemeris timestamps available")
            })?;
            let locations = locate_times(source_times, times)?;
            if let Ok(exact) = locations.iter().copied().collect::<Result<Vec<_>, _>>() {
                return f(source, Some(exact));
            }
            let sampled = SampledEphemeris::new(source, times, &locations)?;
            f(&sampled, None)
        })
    }

    /// Resolve per-element times to ONE evaluation ephemeris plus, for each
    /// element, the row of that ephemeris holding its time.
    ///
    /// `times = None` pairs element `i` with ephemeris timestamp `i`. Otherwise
    /// the requested times (any order, duplicates allowed) are deduplicated; if
    /// every unique time is an ephemeris sample the original ephemeris is used
    /// directly, else a `SampledEphemeris` is interpolated at the unique times
    /// (exact samples copied, off-grid ones Hermite-interpolated from their
    /// bracketing samples). Each element is evaluated at its own time — never
    /// paired with an ephemeris row by position.
    pub(super) fn with_elementwise_ephemeris<T, F>(
        &self,
        bound: &Bound<'_, PyAny>,
        n_elements: usize,
        times: Option<&Bound<'_, PyAny>>,
        mut f: F,
    ) -> PyResult<T>
    where
        F: FnMut(&dyn EphemerisBase, &[usize], Vec<DateTime<Utc>>) -> PyResult<T>,
    {
        let mut requested = times.map(Self::parse_datetime_input).transpose()?;
        if let Some(ref requested) = requested {
            if requested.len() != n_elements {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "times must have the same length as target_ras and target_decs \
                     (got {} times for {} targets)",
                    requested.len(),
                    n_elements
                )));
            }
        }
        self.with_ephemeris(bound, |source| {
            let source_times = source.data().times.as_deref().ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("No ephemeris timestamps available")
            })?;
            let Some(requested) = requested.take() else {
                if n_elements != source_times.len() {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "times=None pairs element i with ephemeris timestamp i, so \
                         target_ras/target_decs must have one entry per ephemeris \
                         timestamp (got {} targets, ephemeris has {} timestamps)",
                        n_elements,
                        source_times.len()
                    )));
                }
                let indices: Vec<usize> = (0..n_elements).collect();
                return f(source, &indices, source_times.to_vec());
            };
            // Elements usually share few distinct times, all on the grid:
            // each is then found directly, with nothing to sort.
            let find = |time: &DateTime<Utc>| source_times.binary_search(time).ok();
            let parallel = should_parallelize(requested.len(), PARALLEL_MIN_ELEMENTS);
            let on_grid: Option<Vec<usize>> = if parallel {
                requested
                    .par_iter()
                    .with_min_len(PARALLEL_CHUNK_ELEMENTS)
                    .map(find)
                    .collect()
            } else {
                requested.iter().map(find).collect()
            };
            if let Some(indices) = on_grid {
                return f(source, &indices, requested);
            }
            let mut unique = requested.clone();
            if parallel {
                unique.par_sort_unstable();
            } else {
                unique.sort_unstable();
            }
            unique.dedup();
            let locations = locate_times(source_times, &unique)?;
            let row = |time: &DateTime<Utc>| unique.binary_search(time).unwrap_or_else(|i| i);
            let element_rows: Vec<usize> = if parallel {
                requested
                    .par_iter()
                    .with_min_len(PARALLEL_CHUNK_ELEMENTS)
                    .map(row)
                    .collect()
            } else {
                requested.iter().map(row).collect()
            };
            let sampled = SampledEphemeris::new(source, &unique, &locations)?;
            f(&sampled, &element_rows, requested)
        })
    }

    /// Shared body of `in_constraint_elementwise` / `evaluate_elementwise`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn elementwise(
        &self,
        py: Python,
        ephemeris: &Py<PyAny>,
        target_ras: &[f64],
        target_decs: &[f64],
        times: Option<&Bound<PyAny>>,
        target_rolls: Option<&[Option<f64>]>,
        roll_offsets: Option<&[Option<f64>]>,
        n_roll_samples: usize,
        with_values: bool,
        apparent: bool,
    ) -> PyResult<(Vec<DateTime<Utc>>, DiagonalEvaluation)> {
        Self::validate_n_roll_samples(n_roll_samples)?;
        if target_ras.len() != target_decs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_ras and target_decs must have the same length",
            ));
        }
        if let Some(offsets) = roll_offsets {
            if target_rolls.is_some() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Cannot specify both 'target_rolls' and 'roll_offsets'",
                ));
            }
            if offsets.len() != target_ras.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "roll_offsets must have the same length as target_ras and target_decs",
                ));
            }
            if offsets.iter().flatten().any(|offset| !offset.is_finite()) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "roll_offsets must be finite numbers",
                ));
            }
        }
        // Offsets become rolls once the geometry they are measured from is
        // known: the ephemeris the elements are evaluated on, apparent or not.
        let rolls_on = |ephem: &dyn EphemerisBase, ras: &[f64], decs: &[f64], rows: &[usize]| {
            roll_offsets
                .map(|offsets| {
                    crate::constraints::solar_roll::rolls_from_nominal(
                        ephem, ras, decs, rows, offsets,
                    )
                })
                .transpose()
        };
        if let Some(rolls) = target_rolls {
            if rolls.len() != target_ras.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "target_rolls must have the same length as target_ras and target_decs",
                ));
            }
            rolls
                .iter()
                .flatten()
                .try_for_each(|&roll| Self::validate_target_roll(roll))?;
        }
        let bound = ephemeris.bind(py);
        self.with_elementwise_ephemeris(
            bound,
            target_ras.len(),
            times,
            |ephem, indices, element_times| {
                if apparent {
                    // One apparent row per distinct time; each target is aberrated
                    // for the observer state of its own time.
                    // The length alone: `get_times` would copy every timestamp.
                    let n_source = ephem.data().times.as_ref().map_or(0, Vec::len);
                    if let Some(row) = indices.iter().find(|&&row| row >= n_source) {
                        return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                            "index {row} out of bounds for ephemeris with {n_source} timestamps"
                        )));
                    }
                    let (rows, local) = distinct_rows(indices, n_source);
                    let (view, aberrations) = SampledEphemeris::apparent(ephem, &rows)?;
                    let correct = |i: usize| {
                        aberrations[local[i]].apply_radec_deg(target_ras[i], target_decs[i])
                    };
                    let (ras, decs): (Vec<f64>, Vec<f64>) =
                        if should_parallelize(local.len(), PARALLEL_MIN_ELEMENTS) {
                            (0..local.len())
                                .into_par_iter()
                                .with_min_len(PARALLEL_CHUNK_ELEMENTS)
                                .map(correct)
                                .unzip()
                        } else {
                            (0..local.len()).map(correct).unzip()
                        };
                    let rolls = rolls_on(&view, &ras, &decs, &local)?;
                    let evaluation = evaluate_elements(
                        &*self.evaluator,
                        &view,
                        &ras,
                        &decs,
                        &local,
                        rolls.as_deref().or(target_rolls),
                        n_roll_samples,
                        with_values,
                    )?;
                    return Ok((element_times, evaluation));
                }
                let rolls = rolls_on(ephem, target_ras, target_decs, indices)?;
                let evaluation = evaluate_elements(
                    &*self.evaluator,
                    ephem,
                    target_ras,
                    target_decs,
                    indices,
                    rolls.as_deref().or(target_rolls),
                    n_roll_samples,
                    with_values,
                )?;
                Ok((element_times, evaluation))
            },
        )
    }

    /// The target x time violation grid `in_constraint_batch` returns, on an
    /// ephemeris already resolved to the requested times.
    ///
    /// `rolls` contains the validated spacecraft roll of each target.
    /// Only group targets by roll for kernels that require a uniform roll.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mask_rows(
        &self,
        ephemeris: &dyn EphemerisBase,
        time_indices: Option<&[usize]>,
        target_ras: &[f64],
        target_decs: &[f64],
        rolls: Option<&[f64]>,
        n_roll_samples: usize,
        apparent: bool,
    ) -> PyResult<ndarray::Array2<bool>> {
        if apparent {
            // The observer and body states depend on the selected times
            // alone. Solve them once, outside any grouping by roll.
            let rows: Vec<_> = match time_indices {
                Some(indices) => indices.to_vec(),
                None => (0..ephemeris.get_times()?.len()).collect(),
            };
            let (view, aberrations) = SampledEphemeris::apparent(ephemeris, &rows)?;
            return self.apparent_batch(
                view,
                aberrations,
                target_ras,
                target_decs,
                rolls,
                n_roll_samples,
            );
        }
        let groups = rolls.map(Self::build_roll_groups).transpose()?;
        self.mask_at_directions(
            ephemeris,
            time_indices,
            target_ras,
            target_decs,
            rolls.zip(groups.as_ref()),
            n_roll_samples,
        )
    }

    /// The directions are already in the frame of this ephemeris.
    fn mask_at_directions(
        &self,
        ephemeris: &dyn EphemerisBase,
        time_indices: Option<&[usize]>,
        target_ras: &[f64],
        target_decs: &[f64],
        rolls: Option<GroupedRolls>,
        n_roll_samples: usize,
    ) -> PyResult<ndarray::Array2<bool>> {
        let evaluator = &*self.evaluator;
        let Some((rolls, groups)) = rolls else {
            return evaluator.in_constraint_batch_constrained_at_every_roll(
                ephemeris,
                target_ras,
                target_decs,
                time_indices,
                n_roll_samples,
            );
        };
        let n_times = match time_indices {
            Some(indices) => indices.len(),
            None => ephemeris.get_times()?.len(),
        };
        let mut result = ndarray::Array2::from_elem((target_ras.len(), n_times), false);
        for members in groups.values() {
            let (ras, decs) = Self::extract_group_targets(target_ras, target_decs, members);
            let roll = EvaluationRoll::Fixed(rolls[members[0]]);
            let mask = evaluator.in_constraint_batch_at_roll(
                ephemeris,
                &ras,
                &decs,
                time_indices,
                roll,
            )?;
            for (local, &target) in members.iter().enumerate() {
                result.row_mut(target).assign(&mask.row(local));
            }
        }
        Ok(result)
    }

    /// Summarise each row of the grid `in_constraint_batch` returns with
    /// `summarise`, and hand the summaries to `collect` in target order,
    /// without holding the grid: targets are evaluated in blocks of about
    /// `REDUCE_BLOCK_CELLS` cells, and a block's rows are summarised across
    /// the cores. Returns the number of times.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn reduce_rows<T: Send>(
        &self,
        py: Python,
        ephemeris: &Py<PyAny>,
        target_ras: &Bound<PyAny>,
        target_decs: &Bound<PyAny>,
        times: Option<&Bound<PyAny>>,
        indices: Option<&Bound<PyAny>>,
        target_rolls: Option<Vec<f64>>,
        n_roll_samples: usize,
        apparent: bool,
        summarise: impl Fn(&[bool]) -> T + Sync,
        mut collect: impl FnMut(T),
    ) -> PyResult<usize> {
        Self::validate_n_roll_samples(n_roll_samples)?;
        let target_ras = extract_f64s(target_ras, "target_ras")?;
        let target_decs = extract_f64s(target_decs, "target_decs")?;
        let n_targets = target_ras.len();
        if target_decs.len() != n_targets {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_ras and target_decs must have the same length",
            ));
        }
        if let Some(rolls) = &target_rolls {
            if rolls.len() != n_targets {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "target_rolls must have the same length as target_ras and target_decs",
                ));
            }
            rolls
                .iter()
                .try_for_each(|&roll| Self::validate_target_roll(roll))?;
        }
        let bound = ephemeris.bind(py);
        self.with_evaluation_ephemeris(bound, times, indices, |ephem_ref, time_indices| {
            let n_times = match &time_indices {
                Some(indices) => indices.len(),
                None => ephem_ref.get_times()?.len(),
            };
            let block = (REDUCE_BLOCK_CELLS / n_times.max(1)).max(1);
            for first in (0..n_targets).step_by(block) {
                let targets = first..(first + block).min(n_targets);
                let rolls = target_rolls.as_deref().map(|rolls| &rolls[targets.clone()]);
                let mask = self.mask_rows(
                    ephem_ref,
                    time_indices.as_deref(),
                    &target_ras[targets.clone()],
                    &target_decs[targets],
                    rolls,
                    n_roll_samples,
                    apparent,
                )?;
                let summaries: Vec<T> = match mask.as_slice() {
                    Some(cells) if n_times > 0 => {
                        if should_parallelize(cells.len(), REDUCE_PARALLEL_MIN_CELLS) {
                            cells.par_chunks(n_times).map(&summarise).collect()
                        } else {
                            cells.chunks(n_times).map(&summarise).collect()
                        }
                    }
                    _ => mask
                        .rows()
                        .into_iter()
                        .map(|row| summarise(&row.to_vec()))
                        .collect(),
                };
                summaries.into_iter().for_each(&mut collect);
            }
            Ok(n_times)
        })
    }

    /// Evaluate all rolls together as paired (direction, time, roll) cells.
    /// An expensive child sees only cells its cheaper siblings left undecided.
    /// A tree without a paired kernel returns None for the column fallback.
    fn apparent_mask_paired(
        &self,
        view: &dyn EphemerisBase,
        aberrations: &[ObserverAberration],
        target_ras: &[f64],
        target_decs: &[f64],
        rolls: Option<&[f64]>,
    ) -> PyResult<Option<ndarray::Array2<bool>>> {
        let evaluator = &*self.evaluator;
        let (n_targets, n_times) = (target_ras.len(), aberrations.len());
        let mut result = ndarray::Array2::from_elem((n_targets, n_times), false);
        // Whole targets per call, so the paired lists stay bounded.
        let targets_per_block = (APPARENT_PAIRED_BLOCK_CELLS / n_times).max(1);
        let local: Vec<usize> = (0..targets_per_block.min(n_targets))
            .flat_map(|_| 0..n_times)
            .collect();
        for (block, (ras, decs)) in target_ras
            .chunks(targets_per_block)
            .zip(target_decs.chunks(targets_per_block))
            .enumerate()
        {
            let cells = ras.len() * n_times;
            let correct = |c: usize| {
                aberrations[c % n_times].apply_radec_deg(ras[c / n_times], decs[c / n_times])
            };
            let (cell_ras, cell_decs): (Vec<f64>, Vec<f64>) =
                if should_parallelize(cells, PARALLEL_MIN_GRID_CELLS) {
                    (0..cells).into_par_iter().map(correct).unzip()
                } else {
                    (0..cells).map(correct).unzip()
                };
            let first = block * targets_per_block;
            let cell_rolls = rolls.map(|r| {
                r[first..first + ras.len()]
                    .iter()
                    .flat_map(|&roll| std::iter::repeat_n(Some(roll), n_times))
                    .collect::<Vec<_>>()
            });
            let Some(mask) = evaluator.mask_diagonal(
                view,
                &cell_ras,
                &cell_decs,
                Some(&local[..cells]),
                cell_rolls.as_deref(),
            )?
            else {
                return Ok(None);
            };
            for (c, violated) in mask.into_iter().enumerate() {
                result[[first + c / n_times, c % n_times]] = violated;
            }
        }
        Ok(Some(result))
    }

    /// Evaluate a sampled apparent view, with one target correction per column.
    fn apparent_batch(
        &self,
        view: SampledEphemeris,
        aberrations: Vec<ObserverAberration>,
        target_ras: &[f64],
        target_decs: &[f64],
        rolls: Option<&[f64]>,
        n_roll_samples: usize,
    ) -> PyResult<ndarray::Array2<bool>> {
        let evaluator = &*self.evaluator;
        let shape = (target_ras.len(), aberrations.len());
        if shape.0 == 0 || shape.1 == 0 {
            return Ok(ndarray::Array2::from_elem(shape, false));
        }
        if !evaluator.is_target_dependent() {
            let row =
                evaluator.in_constraint_batch(&view, &target_ras[..1], &target_decs[..1], None)?;
            let mut result = ndarray::Array2::from_elem(shape, false);
            result.assign(&row);
            return Ok(result);
        }

        // A configured polygon or solar roll may be overridden even when
        // there is no free roll to sweep. Only discard truly unused rolls.
        let rolls = rolls.filter(|_| !evaluator.ignores_explicit_roll());
        let unit_vectors = rolls.is_none() && !evaluator.is_roll_dependent();
        if rolls.is_some() || (unit_vectors && evaluator.is_expensive()) {
            if let Some(mask) =
                self.apparent_mask_paired(&view, &aberrations, target_ras, target_decs, rolls)?
            {
                return Ok(mask);
            }
        }
        let catalogue =
            crate::utils::vector_math::radec_to_unit_vectors_batch(target_ras, target_decs);
        if unit_vectors && evaluator.applies_target_corrections() {
            let view = view.with_target_corrections(aberrations);
            return match evaluator.in_constraint_batch_unit_vectors(&view, &catalogue, None)? {
                Some(mask) => Ok(mask),
                None => evaluator.in_constraint_batch(&view, target_ras, target_decs, None),
            };
        }
        let groups = rolls.map(Self::build_roll_groups).transpose()?;
        let rolls = rolls.zip(groups.as_ref());
        let catalogue = catalogue
            .as_slice()
            .expect("unit vectors are built in standard layout");
        let n_targets = target_ras.len();
        let mut result = ndarray::Array2::from_elem(shape, false);
        let (mut ras, mut decs) = (vec![0.0; n_targets], vec![0.0; n_targets]);
        // Correcting every target for every time is the one per-cell cost of
        // apparent evaluation. It is plain arithmetic, so a block of times is
        // corrected across the cores before its columns are evaluated in turn
        // (the evaluators themselves are not shared between threads).
        let block = (APPARENT_BLOCK_VALUES / (3 * n_targets).max(1)).clamp(1, 4096);
        let mut proper =
            vec![ndarray::Array2::<f64>::zeros((n_targets, 3)); block.min(aberrations.len())];
        for (start, corrections) in aberrations.chunks(block).enumerate() {
            let start = start * block;
            let correct = |(out, aberration): (&mut ndarray::Array2<f64>, &ObserverAberration)| {
                let out = out.as_slice_mut().expect("standard layout");
                for (out, p) in out
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .zip(catalogue.as_chunks::<3>().0)
                {
                    *out = aberration.apply(*p);
                }
            };
            if should_parallelize(corrections.len() * n_targets, PARALLEL_MIN_GRID_CELLS) {
                proper
                    .par_iter_mut()
                    .zip(corrections.par_iter())
                    .for_each(correct);
            } else {
                proper.iter_mut().zip(corrections).for_each(correct);
            }
            for (offset, vectors) in proper.iter().take(corrections.len()).enumerate() {
                // Many kernels obtain owned state arrays before selecting
                // rows. Giving them the full view here costs O(times²).
                let sample =
                    crate::constraints::diagonal::SampleEphemeris::new(&view, start + offset);
                let fast = if unit_vectors {
                    evaluator.in_constraint_batch_unit_vectors(&sample, vectors, None)?
                } else {
                    None
                };
                let mask = match fast {
                    Some(mask) => mask,
                    None => {
                        for (i, p) in vectors.rows().into_iter().enumerate() {
                            ras[i] = p[1].atan2(p[0]).to_degrees().rem_euclid(360.0);
                            decs[i] = p[2].atan2(p[0].hypot(p[1])).to_degrees();
                        }
                        self.mask_at_directions(&sample, None, &ras, &decs, rolls, n_roll_samples)?
                    }
                };
                result.column_mut(start + offset).assign(&mask.column(0));
            }
        }
        Ok(result)
    }

    /// The grid with apparent geometry: the bodies of each time are apparent
    /// (`SampledEphemeris::apparent`) and every target is corrected for that
    /// time's observer state.
    ///
    /// A tree whose kernels correct targets themselves is evaluated in one
    /// grid call, as `apparent_batch` does for the mask alone. Any other tree
    /// needs each target corrected per time before it is handed over, which is
    /// done along the shorter side of the grid: per time column for a wide
    /// grid, per target for a long one.
    pub(super) fn grid_apparent(
        &self,
        ephemeris: &dyn EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        n_roll_samples: usize,
        target_roll: Option<f64>,
    ) -> PyResult<GridEvaluation> {
        let evaluator = &*self.evaluator;
        let rows: Vec<usize> = match time_indices {
            Some(indices) => indices.to_vec(),
            None => (0..ephemeris.get_times()?.len()).collect(),
        };
        let (view, aberrations) = SampledEphemeris::apparent(ephemeris, &rows)?;
        let (n_targets, n_times) = (target_ras.len(), rows.len());
        if evaluator.applies_target_corrections() && !evaluator.is_roll_dependent() {
            let view = view.with_target_corrections(aberrations);
            return Self::grid_geometric(
                evaluator,
                &view,
                target_ras,
                target_decs,
                None,
                n_roll_samples,
                target_roll,
            );
        }
        if n_targets == 0 || n_times == 0 {
            // Nothing to correct: the kernels report the empty grid's schema.
            return Self::grid_geometric(
                evaluator,
                &view,
                target_ras,
                target_decs,
                None,
                n_roll_samples,
                target_roll,
            );
        }

        let times: std::sync::Arc<[DateTime<Utc>]> = view.get_times()?.into();
        let mut violated = ndarray::Array2::from_elem((n_targets, n_times), false);
        let mut named: HashMap<String, ndarray::Array2<bool>> = HashMap::new();
        let mut values: HashMap<String, ndarray::Array2<f64>> = HashMap::new();
        if n_targets > n_times {
            // Wide: one time at a time, every target corrected for it.
            for (column, aberration) in aberrations.iter().enumerate() {
                let correct = |(&ra, &dec): (&f64, &f64)| aberration.apply_radec_deg(ra, dec);
                let (ras, decs): (Vec<f64>, Vec<f64>) =
                    if should_parallelize(n_targets, PARALLEL_MIN_GRID_CELLS) {
                        target_ras
                            .par_iter()
                            .zip(target_decs.par_iter())
                            .map(correct)
                            .unzip()
                    } else {
                        target_ras.iter().zip(target_decs).map(correct).unzip()
                    };
                let part = Self::grid_geometric(
                    evaluator,
                    &view,
                    &ras,
                    &decs,
                    Some(&[column]),
                    n_roll_samples,
                    target_roll,
                )?;
                violated.column_mut(column).assign(&part.violated.column(0));
                for (key, array) in part.named {
                    named
                        .entry(key)
                        .or_insert_with(|| ndarray::Array2::from_elem((n_targets, n_times), false))
                        .column_mut(column)
                        .assign(&array.column(0));
                }
                for (key, array) in part.values {
                    values
                        .entry(key)
                        .or_insert_with(|| {
                            ndarray::Array2::from_elem((n_targets, n_times), f64::NAN)
                        })
                        .column_mut(column)
                        .assign(&array.column(0));
                }
            }
        } else {
            // Long: one target at a time, corrected for every time and
            // evaluated as paired elements.
            let local: Vec<usize> = (0..n_times).collect();
            let rolls = target_roll.map(|roll| vec![Some(roll); n_times]);
            for (row, (&ra, &dec)) in target_ras.iter().zip(target_decs).enumerate() {
                let (ras, decs): (Vec<f64>, Vec<f64>) = aberrations
                    .iter()
                    .map(|aberration| aberration.apply_radec_deg(ra, dec))
                    .unzip();
                let evaluation = evaluate_elements(
                    evaluator,
                    &view,
                    &ras,
                    &decs,
                    &local,
                    rolls.as_deref(),
                    n_roll_samples,
                    true,
                )?;
                for (cell, flag) in violated.row_mut(row).iter_mut().zip(evaluation.violated) {
                    *cell = flag;
                }
                for (key, flags) in evaluation.named {
                    let array = named
                        .entry(key)
                        .or_insert_with(|| ndarray::Array2::from_elem((n_targets, n_times), false));
                    for (cell, flag) in array.row_mut(row).iter_mut().zip(flags) {
                        *cell = flag;
                    }
                }
                for (key, numbers) in evaluation.values {
                    let array = values.entry(key).or_insert_with(|| {
                        ndarray::Array2::from_elem((n_targets, n_times), f64::NAN)
                    });
                    for (cell, number) in array.row_mut(row).iter_mut().zip(numbers) {
                        *cell = number;
                    }
                }
            }
        }
        Ok(GridEvaluation {
            name: evaluator.name_at_roll(target_roll),
            target_names: None,
            times,
            violated,
            named,
            values,
            cause_value_keys: std::sync::Arc::new(Self::cause_value_keys_for(evaluator, &view)?),
        })
    }

    pub(super) fn validate_target_roll(roll: f64) -> PyResult<()> {
        if !roll.is_finite() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_roll must be a finite number",
            ));
        }
        Ok(())
    }

    pub(super) fn build_roll_groups(
        rolls: &[f64],
    ) -> PyResult<std::collections::BTreeMap<u64, Vec<usize>>> {
        let mut groups = std::collections::BTreeMap::new();
        for (idx, &roll) in rolls.iter().enumerate() {
            Self::validate_target_roll(roll)?;
            groups
                .entry(roll.to_bits())
                .or_insert_with(Vec::new)
                .push(idx);
        }
        Ok(groups)
    }

    pub(super) fn extract_group_targets(
        target_ras: &[f64],
        target_decs: &[f64],
        indices: &[usize],
    ) -> (Vec<f64>, Vec<f64>) {
        (
            indices.iter().map(|&i| target_ras[i]).collect(),
            indices.iter().map(|&i| target_decs[i]).collect(),
        )
    }

    pub(super) fn with_ephemeris<T, F>(&self, bound: &Bound<'_, PyAny>, mut f: F) -> PyResult<T>
    where
        F: FnMut(&dyn EphemerisBase) -> PyResult<T>,
    {
        if let Ok(ephem) = bound.extract::<PyRef<TLEEphemeris>>() {
            return f(&*ephem as &dyn EphemerisBase);
        }
        if let Ok(ephem) = bound.extract::<PyRef<SPICEEphemeris>>() {
            return f(&*ephem as &dyn EphemerisBase);
        }
        if let Ok(ephem) = bound.extract::<PyRef<GroundEphemeris>>() {
            return f(&*ephem as &dyn EphemerisBase);
        }
        if let Ok(ephem) = bound.extract::<PyRef<OEMEphemeris>>() {
            return f(&*ephem as &dyn EphemerisBase);
        }
        if let Ok(ephem) = bound.extract::<PyRef<FileEphemeris>>() {
            return f(&*ephem as &dyn EphemerisBase);
        }
        if let Ok(ephem) = bound.extract::<PyRef<ParquetEphemeris>>() {
            return f(&*ephem as &dyn EphemerisBase);
        }

        Err(pyo3::exceptions::PyTypeError::new_err(
            "Unsupported ephemeris type. Expected TLEEphemeris, SPICEEphemeris, GroundEphemeris, OEMEphemeris, FileEphemeris, or ParquetEphemeris",
        ))
    }

    /// Reject a zero roll-sample count before it reaches a sweep loop, where it
    /// would divide by zero computing the roll step and silently produce a
    /// zero-iteration sweep.
    pub(super) fn validate_n_roll_samples(n_roll_samples: usize) -> PyResult<()> {
        if n_roll_samples == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "n_roll_samples must be greater than 0",
            ));
        }
        Ok(())
    }

    /// Slice out a single target's row from each named matrix keyed by name (shape
    /// M x N, targets x times) — the per-target values from `compute_named_values`
    /// and the per-leaf cause masks from the sweep are both shaped this way.
    pub(super) fn extract_target_row<T: Copy>(
        matrices: &HashMap<String, ndarray::Array2<T>>,
        target_index: usize,
    ) -> HashMap<String, Vec<T>> {
        matrices
            .iter()
            .map(|(key, arr)| (key.clone(), arr.row(target_index).to_vec()))
            .collect()
    }

    /// Cause tag → `constraint_values` key(s) for this evaluator's tree.
    ///
    /// Only key *names* are wanted, and those depend on the evaluator's structure
    /// rather than on the target position or time, so this probes a single dummy
    /// target/time instead of paying for a full recompute just to introspect key
    /// structure.
    pub(super) fn cause_value_keys_for(
        evaluator: &dyn ConstraintEvaluator,
        ephemeris: &dyn EphemerisBase,
    ) -> PyResult<HashMap<String, Vec<String>>> {
        evaluator.compute_cause_value_keys(ephemeris, &[0.0], &[0.0], Some(&[0]))
    }

    /// Internal helper to evaluate against any Ephemeris implementing EphemerisBase
    #[allow(deprecated)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_with_ephemeris(
        &self,
        evaluator: &dyn ConstraintEvaluator,
        ephemeris: &dyn EphemerisBase,
        target_ra: f64,
        target_dec: f64,
        time_indices: Option<Vec<usize>>,
        n_roll_samples: usize,
        target_roll: Option<f64>,
    ) -> PyResult<ConstraintResult> {
        // PERFORMANCE OPTIMIZATION: Use fast batch path internally
        // Instead of the slow evaluate() that tracks violations step-by-step,
        // use in_constraint_batch() which is 1700x faster, then construct violations from the result

        // One coordinated free-roll sweep yields both the violation array and the
        // per-leaf cause masks, taken at the same witness roll per timestamp, so the
        // reported cause always describes an orientation consistent with the
        // visibility it explains.  A no-op single evaluation when the tree isn't
        // roll-dependent.
        let swept = if let Some(roll) = target_roll {
            evaluator.in_constraint_batch_with_causes(
                ephemeris,
                &[target_ra],
                &[target_dec],
                time_indices.as_deref(),
                Some(EvaluationRoll::Fixed(roll)),
            )?
        } else {
            sweep_rolls_with_attribution(
                evaluator,
                ephemeris,
                &[target_ra],
                &[target_dec],
                time_indices.as_deref(),
                n_roll_samples,
            )?
        };
        let violation_array = swept.violated;

        // Get the times we evaluated
        let all_times = ephemeris.get_times()?;
        let times: Vec<_> = if let Some(ref indices) = time_indices {
            indices.iter().map(|&i| all_times[i]).collect()
        } else {
            all_times.to_vec()
        };

        // Extract the boolean array for our single target (first row)
        // Note: in_constraint_batch now consistently returns true when VIOLATED (matches track_violations)
        let violated: Vec<bool> = (0..violation_array.ncols())
            .map(|i| violation_array[[0, i]])
            .collect();

        // Track violations using the same helper function
        let violations = track_violations(
            &times,
            |i| (violated[i], if violated[i] { 1.0 } else { 0.0 }),
            |_i, _is_open| evaluator.name_at_roll(target_roll),
        );

        let all_satisfied = violations.is_empty();

        // Compute named continuous values once (not swept across roll angles).
        let values_map = evaluator.compute_named_values_at_roll(
            ephemeris,
            &[target_ra],
            &[target_dec],
            time_indices.as_deref(),
            target_roll,
        )?;
        let values = Self::extract_target_row(&values_map, 0);

        // Per-leaf violation masks used to attribute
        // VisibilityWindow.start_cause/end_cause, from the same sweep that produced
        // `violation_array` above.
        let component_violated = Self::extract_target_row(&swept.named, 0);
        let cause_value_keys = Self::cause_value_keys_for(evaluator, ephemeris)?;

        Ok(ConstraintResult::new(
            violations,
            all_satisfied,
            evaluator.name_at_roll(target_roll),
            times,
        )
        .with_constraint_values(values)
        .with_component_violated(component_violated)
        .with_cause_value_keys(cause_value_keys))
    }

    /// The grid of the tree: the combined mask, the per-leaf masks and the
    /// named values of every target at the selected times, with the roll
    /// semantics of `evaluate_batch` (`target_roll = None` sweeps the rolls of a
    /// roll-dependent tree).
    pub(super) fn grid_geometric(
        evaluator: &dyn ConstraintEvaluator,
        ephemeris: &dyn EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        n_roll_samples: usize,
        target_roll: Option<f64>,
    ) -> PyResult<GridEvaluation> {
        let (violated, named, values) = if let Some(grid) =
            evaluator.fused_leaf_grid(ephemeris, target_ras, target_decs, time_indices)?
        {
            let tag = crate::constraints::core::value_key_prefix(&evaluator.name());
            let named = HashMap::from([(tag, grid.violated.clone())]);
            (
                grid.violated,
                named,
                HashMap::from([(grid.key.to_owned(), grid.values)]),
            )
        } else if let Some((violated, values)) = evaluator.fused_values_grid(
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            target_roll,
        )? {
            let tag = crate::constraints::core::value_key_prefix(&evaluator.name());
            (violated.clone(), HashMap::from([(tag, violated)]), values)
        } else {
            let swept = if let Some(roll) = target_roll {
                evaluator.in_constraint_batch_with_causes(
                    ephemeris,
                    target_ras,
                    target_decs,
                    time_indices,
                    Some(EvaluationRoll::Fixed(roll)),
                )?
            } else {
                sweep_rolls_with_attribution(
                    evaluator,
                    ephemeris,
                    target_ras,
                    target_decs,
                    time_indices,
                    n_roll_samples,
                )?
            };
            let values = evaluator.compute_named_values_at_roll(
                ephemeris,
                target_ras,
                target_decs,
                time_indices,
                target_roll,
            )?;
            (swept.violated, swept.named, values)
        };
        Ok(GridEvaluation {
            name: evaluator.name_at_roll(target_roll),
            target_names: None,
            times: ephemeris.get_times_at_indices(time_indices)?.into(),
            violated,
            named,
            values,
            // The mapping depends only on the evaluator's structure, not on
            // the target positions.
            cause_value_keys: std::sync::Arc::new(Self::cause_value_keys_for(
                evaluator, ephemeris,
            )?),
        })
    }

    /// The grid, geometric or apparent.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn grid(
        &self,
        ephemeris: &dyn EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        n_roll_samples: usize,
        target_roll: Option<f64>,
        apparent: bool,
    ) -> PyResult<GridEvaluation> {
        if apparent {
            self.grid_apparent(
                ephemeris,
                target_ras,
                target_decs,
                time_indices,
                n_roll_samples,
                target_roll,
            )
        } else {
            Self::grid_geometric(
                &*self.evaluator,
                ephemeris,
                target_ras,
                target_decs,
                time_indices,
                n_roll_samples,
                target_roll,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constraints::test_support::TestEphemeris;
    use ndarray::Array2;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingMask {
        target_dependent: bool,
        cells: AtomicUsize,
    }

    impl ConstraintEvaluator for CountingMask {
        fn is_target_dependent(&self) -> bool {
            self.target_dependent
        }

        fn in_constraint_batch(
            &self,
            eph: &dyn EphemerisBase,
            ras: &[f64],
            _: &[f64],
            _: Option<&[usize]>,
        ) -> PyResult<Array2<bool>> {
            // Model a kernel that copies all states before selecting its rows.
            let n = eph.get_sun_positions()?.nrows();
            self.cells.fetch_add(n * ras.len(), Ordering::Relaxed);
            Ok(Array2::from_elem((ras.len(), n), true))
        }

        fn evaluate(
            &self,
            _: &dyn EphemerisBase,
            _: f64,
            _: f64,
            _: Option<&[usize]>,
        ) -> PyResult<ConstraintResult> {
            unreachable!()
        }

        fn name(&self) -> String {
            "CountingMask".into()
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn apparent_masks_bound_state_reads_for_distinct_rolls() {
        let source = TestEphemeris::new(37);
        let times = source.data.times.as_ref().unwrap();
        let n = times.len();
        let locations: Vec<_> = (0..n).map(Ok).collect();
        // Supply corrections directly so this work-count test needs no SPICE data.
        let (_, corrections) = crate::utils::apparent::apparent_from_states(
            source.data.gcrs.as_ref().unwrap(),
            source.data.sun_gcrs.as_ref().unwrap(),
            &Array2::zeros((n, 3)),
            &[],
        )
        .unwrap();
        let rolls = [0., 90., 180., 270.];
        for target_dependent in [true, false] {
            let constraint = PyConstraint {
                evaluator: Box::new(CountingMask {
                    target_dependent,
                    cells: AtomicUsize::new(0),
                }),
                config_json: String::new(),
            };
            let view = SampledEphemeris::new(&source, times, &locations).unwrap();
            let mask = constraint
                .apparent_batch(
                    view,
                    corrections.clone(),
                    &[15.; 4],
                    &[-7.; 4],
                    Some(&rolls),
                    8,
                )
                .unwrap();
            assert_eq!(mask.dim(), (rolls.len(), n));
            assert!(mask.iter().all(|&v| v));
            let leaf = constraint
                .evaluator
                .as_any()
                .downcast_ref::<CountingMask>()
                .unwrap();
            assert_eq!(
                leaf.cells.load(Ordering::Relaxed),
                if target_dependent { n * rolls.len() } else { n }
            );
        }
    }

    /// Few indices are sorted and many are marked in a table; both must give
    /// the distinct rows in order and each index's place among them.
    #[test]
    fn distinct_rows_are_the_same_by_sort_and_by_table() {
        let indices = [7, 2, 7, 40, 0, 2, 39];
        let expected_rows = vec![0, 2, 7, 39, 40];
        let expected_local = vec![2, 1, 2, 4, 0, 1, 3];
        let sparse = indices.len() * DISTINCT_ROWS_TABLE_RATIO + 1;
        for n_source in [41, sparse - 1, sparse, 1_000_000] {
            let (rows, local) = distinct_rows(&indices, n_source);
            assert_eq!(rows, expected_rows, "n_source {n_source}");
            assert_eq!(local, expected_local, "n_source {n_source}");
        }
        assert_eq!(distinct_rows(&[], 10), (vec![], vec![]));
        assert_eq!(distinct_rows(&[], 0), (vec![], vec![]));
    }
}
