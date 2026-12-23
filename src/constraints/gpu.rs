//! Optional CubeCL dispatch for angular masks and star catalogue searches.
use super::angular_mask::{Angle, AngularBounds, DirectionBounds};
use ndarray::Array2;
use pyo3::{exceptions::PyRuntimeError, PyResult};

#[cfg(feature = "cubecl")]
mod batch;
#[cfg(feature = "cubecl")]
mod cube;
#[cfg(feature = "cubecl")]
pub(super) use batch::{Catalogue, DirectionGrid};

#[cfg(not(feature = "cubecl"))]
pub(super) struct Catalogue;
#[cfg(not(feature = "cubecl"))]
impl Catalogue {
    pub(super) fn new(_: impl IntoIterator<Item = [f64; 3]>) -> Self {
        Self
    }
}

#[cfg(not(feature = "cubecl"))]
const GPU_BUILD_REQUIRED: &str =
    "GPU execution requires a build with the Cargo gpu or cubecl feature";

pub(super) fn enabled() -> bool {
    let mode = std::env::var("RUST_EPHEM_GPU");
    matches!(mode.as_deref(), Ok("1" | "cubecl"))
        || (cfg!(feature = "cubecl") && mode.as_deref() == Ok("auto"))
}

/// In auto mode the native vectorised loop wins for a simple geometric
/// mask. Multiple rules and large summaries amortize GPU dispatch, but
/// running those kernels on CubeCL CPU loses to the native implementation.
pub(super) fn auto_native_directions(simple_mask: bool) -> bool {
    std::env::var("RUST_EPHEM_GPU").as_deref() == Ok("auto")
        && (simple_mask || std::env::var("RUST_EPHEM_CUBECL_BACKEND").as_deref() == Ok("cpu"))
}

pub(super) const ANGULAR_MIN_PAIRS: usize = 4_194_304;
pub(super) const TRIG_MIN_PAIRS: usize = 131_072;

pub(super) fn mask_eligible(targets: usize, times: usize, minimum: usize) -> bool {
    targets.saturating_mul(times) >= minimum && enabled()
}

/// Dispatch after the caller checks eligibility and prepares its geometry.
/// The callback resolves ambiguous cells in the original target/time indices.
pub(super) fn dispatch_angle_mask(
    targets: &Array2<f64>,
    times: usize,
    row: impl Fn(usize) -> AngularBounds,
    angle: Angle,
    refine: Option<&(dyn Fn(usize, usize) -> bool + Sync)>,
) -> PyResult<Option<Array2<bool>>> {
    #[cfg(feature = "cubecl")]
    return batch::mask(targets, times, row, angle, refine).map_err(PyRuntimeError::new_err);
    #[cfg(not(feature = "cubecl"))]
    {
        let _ = (targets, times, row, angle, refine);
        Err(PyRuntimeError::new_err(GPU_BUILD_REQUIRED))
    }
}

/// The AND (`all`) or OR of `rules` in one kernel. `None` when the inputs
/// are not bounded like unit vectors.
pub(super) fn dispatch_fused_mask(
    targets: &Array2<f64>,
    rules: &[DirectionBounds],
    all: bool,
) -> PyResult<Option<Array2<bool>>> {
    #[cfg(feature = "cubecl")]
    return batch::fused_mask(targets, rules, all).map_err(PyRuntimeError::new_err);
    #[cfg(not(feature = "cubecl"))]
    {
        let _ = (targets, rules, all);
        Err(PyRuntimeError::new_err(GPU_BUILD_REQUIRED))
    }
}

/// A point-source transmittance table as the stray-light kernel reads it:
/// the natural log of the PST row by row over off-axis angle and azimuth,
/// and the PST beyond the last row.
#[cfg_attr(not(feature = "cubecl"), allow(dead_code))]
pub(super) struct StrayTable<'a> {
    pub(super) off_axis: &'a [f64],
    pub(super) azimuth: &'a [f64],
    pub(super) ln_pst: &'a [f64],
    pub(super) floor: f64,
    pub(super) symmetric: bool,
}

/// Sums of weight x PST over the Earth samples of two quadrature levels, in
/// single precision, for each boresight of `cells` (ten values each: the
/// telescope frame, then its epoch slot). `samples` holds `first + second`
/// directions and weights per epoch slot.
pub(super) fn dispatch_stray_sums(
    table: &StrayTable<'_>,
    first: usize,
    second: usize,
    samples: Vec<f32>,
    cells: Vec<f32>,
) -> PyResult<Vec<[f64; 2]>> {
    #[cfg(feature = "cubecl")]
    return batch::stray_sums(table, first, second, samples, cells)
        .map_err(PyRuntimeError::new_err);
    #[cfg(not(feature = "cubecl"))]
    {
        let _ = (table, first, second, samples, cells);
        Err(PyRuntimeError::new_err(GPU_BUILD_REQUIRED))
    }
}

pub(super) fn catalogue_hits(
    targets: &Array2<f64>,
    stars: &Catalogue,
    threshold: f64,
) -> PyResult<Option<Vec<bool>>> {
    if !enabled() {
        return Ok(None);
    }
    #[cfg(feature = "cubecl")]
    return batch::catalogue_hits(targets, stars, threshold).map_err(PyRuntimeError::new_err);
    #[cfg(not(feature = "cubecl"))]
    {
        let _ = (targets, stars, threshold);
        Err(PyRuntimeError::new_err(GPU_BUILD_REQUIRED))
    }
}

pub(super) fn nearest_catalogue_cosines(
    targets: &ndarray::ArrayRef2<f64>,
    stars: &Catalogue,
) -> PyResult<Option<Vec<f64>>> {
    #[cfg(feature = "cubecl")]
    return batch::nearest_cosines(targets, stars).map_err(PyRuntimeError::new_err);
    #[cfg(not(feature = "cubecl"))]
    {
        let _ = (targets, stars);
        Err(PyRuntimeError::new_err(GPU_BUILD_REQUIRED))
    }
}

pub(super) fn angle_values(
    targets: &Array2<f64>,
    bodies: &[[f64; 3]],
    upper: f64,
    lower: f64,
    grid: &mut super::core::LeafValueGrid,
) -> PyResult<bool> {
    #[cfg(feature = "cubecl")]
    return batch::angle_grid(targets, bodies, upper, lower, grid).map_err(PyRuntimeError::new_err);
    #[cfg(not(feature = "cubecl"))]
    {
        let _ = (targets, bodies, upper, lower, grid);
        Err(PyRuntimeError::new_err(GPU_BUILD_REQUIRED))
    }
}
