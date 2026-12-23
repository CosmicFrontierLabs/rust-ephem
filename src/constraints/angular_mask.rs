//! Target-by-epoch angular masks on the CPU, with CubeCL dispatch for large
//! grids when GPU execution is enabled.
use super::gpu;
use crate::utils::parallel::should_parallelize;
use ndarray::Array2;
use pyo3::PyResult;

/// How a mask kernel reduces a target row and an epoch direction to the
/// cosine it compares with the bounds.
#[derive(Clone, Copy)]
pub enum Angle {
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
pub type AngularBounds = ([f64; 3], f64, Option<f64>);

/// A rule whose batch mask is the bounds test of each target's catalogue unit
/// vector against one direction per epoch. A combinator can evaluate several
/// such rules in one pass over the grid.
pub struct DirectionBounds {
    pub epochs: Vec<AngularBounds>,
    /// `Angle::Direction` or `Angle::NearestPole`.
    pub angle: Angle,
}

/// Per-epoch directions and cosine bounds, one array per component so the
/// compiler can vectorise a row of cosines. An absent lower bound is negative
/// infinity, which no cosine falls below or near.
struct Epochs {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    upper: Vec<f64>,
    lower: Vec<f64>,
}

impl Epochs {
    fn new(bounds: impl ExactSizeIterator<Item = AngularBounds>) -> Self {
        let n = bounds.len();
        let column = || Vec::with_capacity(n);
        let mut epochs = Self {
            x: column(),
            y: column(),
            z: column(),
            upper: column(),
            lower: column(),
        };
        for ([x, y, z], upper, lower) in bounds {
            epochs.x.push(x);
            epochs.y.push(y);
            epochs.z.push(z);
            epochs.upper.push(upper);
            epochs.lower.push(lower.unwrap_or(f64::NEG_INFINITY));
        }
        epochs
    }

    fn len(&self) -> usize {
        self.x.len()
    }

    /// Call `cell(k, cosine, upper, lower)` for each epoch `k` below `count`,
    /// where `project` turns the epoch's direction into its cosine.
    #[inline(always)]
    fn for_each(
        &self,
        count: usize,
        project: impl Fn([f64; 3]) -> f64,
        mut cell: impl FnMut(usize, f64, f64, f64),
    ) {
        let (x, y, z) = (&self.x[..count], &self.y[..count], &self.z[..count]);
        let (upper, lower) = (&self.upper[..count], &self.lower[..count]);
        for k in 0..count {
            cell(k, project([x[k], y[k], z[k]]), upper[k], lower[k]);
        }
    }
}

/// The AND (`is_and`) or OR of the masks of `rules`, computed in one pass so
/// only the combined mask is ever written to memory. `rules` must not be
/// empty and each must have one entry per epoch. A large grid runs on CubeCL
/// when GPU execution is enabled.
pub(super) fn fused_direction_mask(
    targets: &Array2<f64>,
    rules: &[DirectionBounds],
    is_and: bool,
) -> PyResult<Array2<bool>> {
    let times = rules[0].epochs.len();
    if gpu::mask_eligible(targets.nrows(), times, gpu::ANGULAR_MIN_PAIRS)
        && !gpu::auto_native_directions(false)
    {
        if let Some(mask) = gpu::dispatch_fused_mask(targets, rules, is_and)? {
            return Ok(mask);
        }
    }
    Ok(cpu_fused_mask(targets, rules, is_and))
}

/// The row-by-row CPU form of `fused_direction_mask`.
fn cpu_fused_mask(targets: &Array2<f64>, rules: &[DirectionBounds], is_and: bool) -> Array2<bool> {
    use rayon::prelude::*;

    let times = rules[0].epochs.len();
    let shape = (targets.nrows(), times);
    let mut mask = vec![false; shape.0 * shape.1];
    if mask.is_empty() {
        return Array2::from_elem(shape, false);
    }
    let rules: Vec<(Epochs, bool)> = rules
        .iter()
        .map(|rule| {
            assert_eq!(rule.epochs.len(), times, "one bound per epoch");
            let pole = matches!(rule.angle, Angle::NearestPole);
            (Epochs::new(rule.epochs.iter().copied()), pole)
        })
        .collect();
    let targets = targets.as_standard_layout();
    let vectors = targets.as_slice().expect("contiguous target vectors");
    // Each combination of projection and fold gets its own loop, free of
    // per-pair dispatch.
    #[inline(always)]
    fn fold(
        cells: &mut [bool],
        epochs: &Epochs,
        project: impl Fn([f64; 3]) -> f64,
        combine: impl Fn(bool, bool) -> bool,
    ) {
        epochs.for_each(cells.len(), project, |k, cosine, upper, lower| {
            cells[k] = combine(cells[k], (cosine > upper) | (cosine < lower));
        });
    }
    let row = |(i, cells): (usize, &mut [bool])| {
        let [x, y, z] = [vectors[3 * i], vectors[3 * i + 1], vectors[3 * i + 2]];
        let dot = |unit: [f64; 3]| x * unit[0] + y * unit[1] + z * unit[2];
        for (k, (epochs, pole)) in rules.iter().enumerate() {
            match (*pole, k == 0, is_and) {
                (false, true, _) => fold(cells, epochs, dot, |_, v| v),
                (false, false, true) => fold(cells, epochs, dot, |a, v| a & v),
                (false, false, false) => fold(cells, epochs, dot, |a, v| a | v),
                (true, true, _) => fold(cells, epochs, |u| dot(u).abs(), |_, v| v),
                (true, false, true) => fold(cells, epochs, |u| dot(u).abs(), |a, v| a & v),
                (true, false, false) => fold(cells, epochs, |u| dot(u).abs(), |a, v| a | v),
            }
        }
    };
    if should_parallelize(mask.len(), CPU_PARALLEL_MIN_PAIRS) {
        mask.par_chunks_mut(times).enumerate().for_each(row);
    } else {
        mask.chunks_mut(times).enumerate().for_each(row);
    }
    Array2::from_shape_vec(shape, mask).expect("one cell per target and time")
}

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
    if gpu::mask_eligible(targets.nrows(), times, gpu_min_pairs)
        && !(refine.is_none()
            && matches!(angle, Angle::Direction | Angle::NearestPole)
            && gpu::auto_native_directions(true))
    {
        if let Some(mask) = gpu::dispatch_angle_mask(targets, times, &row, angle, refine)? {
            return Ok(Some(mask));
        }
    }
    Ok(cpu_angle_mask(targets, times, row, angle, refine))
}

/// Inputs of one CPU mask: flattened target rows of `width` values each and
/// the epoch bounds they are tested against.
struct Screen<'a> {
    vectors: &'a [f64],
    width: usize,
    epochs: &'a Epochs,
    margin: f64,
    refine: Option<&'a (dyn Fn(usize, usize) -> bool + Sync)>,
}

impl Screen<'_> {
    /// Fill `mask`, where `project` reduces a target row (padded to six
    /// values) and an epoch direction to the cosine compared with the bounds.
    fn fill(&self, mask: &mut [bool], project: impl Fn(&[f64; 6], [f64; 3]) -> f64 + Sync) {
        use rayon::prelude::*;

        let times = self.epochs.len();
        let margin = self.margin;
        // `near` is scratch space for one row of the refinement band.
        let row = |near: &mut Vec<bool>, (i, cells): (usize, &mut [bool])| {
            let mut target = [0.0; 6];
            target[..self.width]
                .copy_from_slice(&self.vectors[i * self.width..(i + 1) * self.width]);
            let project = |unit| project(&target, unit);
            let Some(exact) = self.refine else {
                self.epochs
                    .for_each(times, project, |k, cosine, upper, lower| {
                        cells[k] = (cosine > upper) | (cosine < lower);
                    });
                return;
            };
            near.resize(times, false);
            self.epochs
                .for_each(times, project, |k, cosine, upper, lower| {
                    cells[k] = (cosine > upper) | (cosine < lower);
                    near[k] =
                        ((cosine - upper).abs() <= margin) | ((cosine - lower).abs() <= margin);
                });
            for (t, _) in near.iter().enumerate().filter(|(_, &near)| near) {
                cells[t] = exact(i, t);
            }
        };
        if should_parallelize(mask.len(), CPU_PARALLEL_MIN_PAIRS) {
            mask.par_chunks_mut(times)
                .enumerate()
                .for_each_init(Vec::new, row);
        } else {
            let mut near = Vec::new();
            mask.chunks_mut(times)
                .enumerate()
                .for_each(|cells| row(&mut near, cells));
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
    let bounds: Vec<AngularBounds> = (0..times).map(row).collect();
    if refine.is_some() && !bounds.iter().all(|(unit, ..)| unit.iter().all(bounded)) {
        return None;
    }
    let epochs = Epochs::new(bounds.into_iter());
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
