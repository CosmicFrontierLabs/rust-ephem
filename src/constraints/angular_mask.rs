//! Target-by-epoch angular masks on the CPU, with CubeCL dispatch for large
//! grids when GPU execution is enabled.
use super::gpu;
use crate::utils::parallel::should_parallelize;
use ndarray::Array2;
use pyo3::PyResult;

/// How a mask kernel reduces a target row and an epoch direction to the
/// cosine it compares with the bounds.
#[derive(Clone, Copy)]
pub(super) enum Angle {
    Direction,
    NearestPole,
    Apparent,
    RollWedge { wide: bool },
}

impl Angle {
    pub(super) fn projection(self, dot: impl Fn(usize) -> f64) -> f64 {
        match self {
            Self::Direction | Self::Apparent => dot(0),
            Self::NearestPole => dot(0).abs(),
            Self::RollWedge { wide: true } => dot(0).min(dot(3)),
            Self::RollWedge { wide: false } => dot(0).max(dot(3)),
        }
    }
}

/// One epoch of a mask: its direction with the upper and optional lower
/// cosine bound.
pub(super) type AngularBounds = ([f64; 3], f64, Option<f64>);

/// Fewest target/time pairs whose CPU mask is shared across threads. A
/// screened pair costs about a nanosecond, so smaller grids finish sooner
/// on the calling thread.
const CPU_PARALLEL_MIN_PAIRS: usize = 262_144;

/// A target-by-direction grid shared by rules with per-epoch angular bounds.
pub(super) fn angular_grid(
    targets: &Array2<f64>,
    epochs: &[AngularBounds],
    angle: Angle,
) -> PyResult<Array2<bool>> {
    let mask = angle_mask(
        targets,
        epochs.len(),
        |t| epochs[t],
        angle,
        None,
        gpu::ANGULAR_MIN_PAIRS,
    )?;
    Ok(mask.expect("an unrefined mask accepts any input"))
}

/// A target-by-epoch mask of one direction and its cosine bounds per epoch.
pub(super) fn direction_mask(
    targets: &Array2<f64>,
    times: usize,
    row: impl Fn(usize) -> AngularBounds,
) -> PyResult<Array2<bool>> {
    let mask = angle_mask(
        targets,
        times,
        row,
        Angle::Direction,
        None,
        gpu::ANGULAR_MIN_PAIRS,
    )?;
    Ok(mask.expect("an unrefined mask accepts any input"))
}

/// Mark each target/time pair whose projection lies outside its bounds. With
/// `refine`, a pair near a bound takes the caller's exact test instead. The
/// result is `None` when that screen does not apply to the inputs. A grid of
/// at least `gpu_min_pairs` runs on CubeCL when GPU execution is enabled.
pub(super) fn angle_mask(
    targets: &Array2<f64>,
    times: usize,
    row: impl Fn(usize) -> AngularBounds,
    angle: Angle,
    refine: Option<&(dyn Fn(usize, usize) -> bool + Sync)>,
    gpu_min_pairs: usize,
) -> PyResult<Option<Array2<bool>>> {
    if gpu::mask_eligible(targets.nrows(), times, gpu_min_pairs) {
        if let Some(mask) = gpu::dispatch_angle_mask(targets, times, &row, angle, refine)? {
            return Ok(Some(mask));
        }
    }
    Ok(cpu_angle_mask(targets, times, row, angle, refine))
}

/// Inputs of one CPU mask: flattened target rows and, for each epoch, its
/// direction with the upper and lower cosine bounds.
struct Screen<'a> {
    vectors: &'a [f64],
    width: usize,
    epochs: &'a [([f64; 3], f64, f64)],
    margin: f64,
    refine: Option<&'a (dyn Fn(usize, usize) -> bool + Sync)>,
}

impl Screen<'_> {
    fn fill(&self, mask: &mut [bool], project: impl Fn(&[f64], [f64; 3]) -> f64 + Sync) {
        use rayon::prelude::*;

        let times = self.epochs.len();
        let row = |(i, cells): (usize, &mut [bool])| {
            let target = &self.vectors[i * self.width..(i + 1) * self.width];
            let pairs = cells.iter_mut().zip(self.epochs);
            match self.refine {
                Some(exact) => {
                    for (t, (cell, &(unit, upper, lower))) in pairs.enumerate() {
                        let cosine = project(target, unit);
                        let near = |bound: f64| (cosine - bound).abs() <= self.margin;
                        *cell = if near(upper) || near(lower) {
                            exact(i, t)
                        } else {
                            cosine > upper || cosine < lower
                        };
                    }
                }
                None => {
                    for (cell, &(unit, upper, lower)) in pairs {
                        let cosine = project(target, unit);
                        *cell = cosine > upper || cosine < lower;
                    }
                }
            }
        };
        if should_parallelize(mask.len(), CPU_PARALLEL_MIN_PAIRS) {
            mask.par_chunks_mut(times).enumerate().for_each(row);
        } else {
            mask.chunks_mut(times).enumerate().for_each(row);
        }
    }
}

/// The double-precision form of the CubeCL mask kernel, with the same bounds
/// test and the same band of pairs handed to `refine`.
fn cpu_angle_mask(
    targets: &Array2<f64>,
    times: usize,
    row: impl Fn(usize) -> AngularBounds,
    angle: Angle,
    refine: Option<&(dyn Fn(usize, usize) -> bool + Sync)>,
) -> Option<Array2<bool>> {
    // The refinement band is sized for unit vectors.
    let bounded = |x: &f64| x.abs() <= 1.000001;
    if refine.is_some() && !targets.iter().all(bounded) {
        return None;
    }
    let mut epochs = Vec::with_capacity(times);
    for t in 0..times {
        let (direction, upper, lower) = row(t);
        if refine.is_some() && !direction.iter().all(bounded) {
            return None;
        }
        // No cosine falls below an absent lower bound or within its band.
        epochs.push((direction, upper, lower.unwrap_or(f64::NEG_INFINITY)));
    }
    let shape = (targets.nrows(), times);
    let mut mask = vec![false; shape.0 * shape.1];
    if mask.is_empty() {
        return Some(Array2::from_elem(shape, false));
    }
    let margin = match angle {
        Angle::Apparent => 0.002,
        _ => 2e-6,
    };
    let targets = targets.as_standard_layout();
    let grid = Screen {
        vectors: targets.as_slice().expect("contiguous target vectors"),
        width: targets.ncols(),
        epochs: &epochs,
        margin,
        refine,
    };
    // A constant angle gives each projection its own loop, free of per-pair
    // dispatch.
    macro_rules! fill {
        ($angle:expr) => {
            grid.fill(&mut mask, |v, unit| {
                $angle.projection(|k| v[k] * unit[0] + v[k + 1] * unit[1] + v[k + 2] * unit[2])
            })
        };
    }
    match angle {
        Angle::Direction | Angle::Apparent => fill!(Angle::Direction),
        Angle::NearestPole => fill!(Angle::NearestPole),
        Angle::RollWedge { wide: true } => fill!(Angle::RollWedge { wide: true }),
        Angle::RollWedge { wide: false } => fill!(Angle::RollWedge { wide: false }),
    }
    Some(Array2::from_shape_vec(shape, mask).expect("one cell per target and time"))
}

/// Finish the surviving polygon candidates in a densely packed screening mask.
pub(super) fn refine_polygon_mask(
    mask: &mut Array2<bool>,
    candidate: bool,
    exact: impl Fn(usize, usize) -> bool + Sync,
) {
    use rayon::prelude::*;
    let times = mask.ncols();
    if times == 0 {
        return;
    }
    let finish = |(i, row): (usize, &mut [bool])| {
        for (t, cell) in row.iter_mut().enumerate() {
            if *cell == candidate {
                *cell = exact(i, t);
            }
        }
    };
    let cells = mask.as_slice_mut().expect("contiguous screening mask");
    if should_parallelize(cells.len(), super::core::PARALLEL_MIN_GRID_CELLS) {
        cells.par_chunks_mut(times).enumerate().for_each(finish);
    } else {
        cells.chunks_mut(times).enumerate().for_each(finish);
    }
}
