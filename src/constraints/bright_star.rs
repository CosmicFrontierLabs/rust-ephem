use super::core::EvaluationRoll;
/// Bright star avoidance constraint
///
/// Violated when at least `min_stars` catalog stars (one by default) fall
/// within the telescope field of view.
/// FoV is defined either as a circle (radius around boresight) or a polygon
/// in instrument frame coordinates that rotates with spacecraft roll.
use super::core::{ConstraintConfig, ConstraintEvaluator, ConstraintResult};
use crate::utils::parallel::should_parallelize;
use chrono::{DateTime, Utc};
use ndarray::Array2;
use pyo3::PyResult;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::PI;

/// Number of roll samples when sweeping all rolls (5° resolution)
const N_ROLL_SAMPLES: usize = 72;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrightStarConfig {
    /// Stars to avoid: (ra_deg, dec_deg) pairs
    pub stars: Vec<[f64; 2]>,
    /// Circular FoV radius in degrees (mutually exclusive with fov_polygon)
    pub fov_radius: Option<f64>,
    /// Polygon FoV vertices in instrument frame (u_deg, v_deg), mutually exclusive with fov_radius.
    /// At roll=0, +u points east and +v points north on the sky.
    pub fov_polygon: Option<Vec<[f64; 2]>>,
    /// Roll angle in degrees (position angle of instrument +v from north, east of north).
    /// None means sweep all rolls: violated only if every roll has a star in the FoV.
    pub roll_deg: Option<f64>,
    /// Number of stars that must be inside the FoV for a violation.
    #[serde(default = "default_min_stars")]
    pub min_stars: usize,
}

pub fn default_min_stars() -> usize {
    1
}

impl ConstraintConfig for BrightStarConfig {
    fn to_evaluator(&self) -> Box<dyn ConstraintEvaluator> {
        let stars: Vec<StarData> = self
            .stars
            .iter()
            .map(|&[ra, dec]| StarData::new(ra, dec))
            .collect();

        let fov = if let Some(radius) = self.fov_radius {
            FovDefinition::Circle {
                cos_radius: radius.to_radians().cos(),
            }
        } else if let Some(vertices) = &self.fov_polygon {
            FovDefinition::Polygon {
                vertices: vertices.clone(),
                roll_rad: self.roll_deg.map(|r| r.to_radians()),
            }
        } else {
            // Validated at the Python layer; this path should not be reachable
            FovDefinition::Circle { cos_radius: 1.0 }
        };

        // For polygon FoV, precompute a bounding-circle threshold: the maximum angular
        // separation at which a star could possibly fall inside the polygon at any roll.
        // Stars outside this circle are skipped with a cheap dot-product test before
        // the more expensive gnomonic projection.
        let bounding_cos = if let FovDefinition::Polygon { ref vertices, .. } = fov {
            let max_dist_deg = vertices
                .iter()
                .map(|&[u, v]| (u * u + v * v).sqrt())
                .fold(0.0f64, f64::max);
            // Add 1° margin to be safe around polygon edges
            Some((max_dist_deg + 1.0).to_radians().cos())
        } else {
            None
        };

        Box::new(BrightStarEvaluator {
            stars,
            fov,
            bounding_cos,
            min_stars: self.min_stars.max(1),
            catalogue: Default::default(),
        })
    }
}

struct StarData {
    ra_rad: f64,
    sin_dec: f64,
    cos_dec: f64,
    /// Precomputed ICRS unit vector for dot-product checks
    unit: [f64; 3],
}

impl StarData {
    fn new(ra_deg: f64, dec_deg: f64) -> Self {
        let ra_rad = ra_deg.to_radians();
        let dec_rad = dec_deg.to_radians();
        let (sin_dec, cos_dec) = dec_rad.sin_cos();
        let (sin_ra, cos_ra) = ra_rad.sin_cos();
        Self {
            ra_rad,
            sin_dec,
            cos_dec,
            unit: [cos_dec * cos_ra, cos_dec * sin_ra, sin_dec],
        }
    }
}

enum FovDefinition {
    Circle {
        /// cos(radius): star is inside if dot(target_unit, star_unit) > cos_radius
        cos_radius: f64,
    },
    Polygon {
        /// Vertices in instrument frame (u_deg, v_deg)
        vertices: Vec<[f64; 2]>,
        /// None = sweep all rolls; Some(r) = evaluate at this roll only
        roll_rad: Option<f64>,
    },
}

pub struct BrightStarEvaluator {
    catalogue: std::sync::OnceLock<super::gpu::Catalogue>,
    stars: Vec<StarData>,
    fov: FovDefinition,
    /// Precomputed cos(max_polygon_radius + 1°) for fast star rejection in polygon mode.
    /// None for circular FoV (unused).
    bounding_cos: Option<f64>,
    /// Number of stars that must be inside the FoV for a violation (at least 1).
    min_stars: usize,
}

impl BrightStarEvaluator {
    // ── Circle helpers ────────────────────────────────────────────────────────

    fn gpu_catalogue(&self) -> &super::gpu::Catalogue {
        self.catalogue
            .get_or_init(|| super::gpu::Catalogue::new(self.stars.iter().map(|s| s.unit)))
    }

    fn gpu_circle_hits(
        &self,
        count: usize,
        radius_cos: f64,
        direction: impl Fn(usize) -> [f64; 3],
    ) -> PyResult<Option<Vec<bool>>> {
        // The GPU kernel reports whether any star is in the circle, so a count
        // above one is always found on the CPU.
        // A CPU search stops at the first hit. The sky fraction of a circular
        // field estimates the number of stars examined for a uniform catalogue.
        let expected_scan = (2.0 / (1.0 - radius_cos)).ceil() as usize;
        let comparisons = count.saturating_mul(self.stars.len().min(expected_scan));
        if self.min_stars > 1 || comparisons < 67_108_864 || !super::gpu::enabled() {
            return Ok(None);
        }
        let units: Vec<_> = (0..count).map(direction).collect();
        let targets = Array2::from_shape_vec((count, 3), units.into_flattened())
            .expect("three coordinates per target");
        super::gpu::catalogue_hits(&targets, self.gpu_catalogue(), radius_cos)
    }

    fn circle_hits_vectors(&self, targets: &Array2<f64>, radius_cos: f64) -> PyResult<Vec<bool>> {
        let direction = |i: usize| std::array::from_fn(|j| targets[[i, j]]);
        if let Some(hits) = self.gpu_circle_hits(targets.nrows(), radius_cos, direction)? {
            return Ok(hits);
        }
        Ok(each_target_index(0..targets.nrows(), |i| {
            self.enough_stars_in_circle(direction(i), radius_cos)
        }))
    }

    /// True when at least `min_stars` stars are inside the circle. The scan
    /// stops at the star that completes the count.
    fn enough_stars_in_circle(&self, target_unit: [f64; 3], cos_radius: f64) -> bool {
        self.stars
            .iter()
            .filter(|star| {
                target_unit[0] * star.unit[0]
                    + target_unit[1] * star.unit[1]
                    + target_unit[2] * star.unit[2]
                    > cos_radius
            })
            .take(self.min_stars)
            .count()
            == self.min_stars
    }

    fn nearest_cosines(&self, ras: &[f64], decs: &[f64]) -> PyResult<Vec<f64>> {
        let units: Vec<_> = ras
            .iter()
            .zip(decs)
            .map(|(&ra, &dec)| StarData::new(ra, dec).unit)
            .collect();
        if units.len().saturating_mul(self.stars.len()) >= 67_108_864 && super::gpu::enabled() {
            let targets = ndarray::ArrayView2::from_shape((units.len(), 3), units.as_flattened())
                .expect("three coordinates per target");
            if let Some(best) =
                super::gpu::nearest_catalogue_cosines(&targets, self.gpu_catalogue())?
            {
                return Ok(best);
            }
        }
        let nearest = |unit: &[f64; 3]| {
            self.stars
                .iter()
                .map(|s| crate::utils::vector_math::dot_product(unit, &s.unit))
                .fold(f64::NEG_INFINITY, f64::max)
        };
        if units.len().saturating_mul(self.stars.len()) >= super::core::PARALLEL_MIN_GRID_CELLS {
            Ok(units.par_iter().map(nearest).collect())
        } else {
            Ok(units.iter().map(nearest).collect())
        }
    }

    // ── Polygon helpers ───────────────────────────────────────────────────────

    /// Transform tangent-plane (east, north) offsets to instrument (u, v) at the given roll.
    ///
    /// Convention: at roll=0, u=east and v=north.  Roll is position angle of instrument
    /// +v from north, measured east of north.
    ///
    ///   u = east * cos(roll) - north * sin(roll)
    ///   v = east * sin(roll) + north * cos(roll)
    #[inline]
    fn to_instrument(east: f64, north: f64, sin_roll: f64, cos_roll: f64) -> (f64, f64) {
        (
            east * cos_roll - north * sin_roll,
            east * sin_roll + north * cos_roll,
        )
    }

    /// Ray-casting point-in-polygon test for (u, v) against `vertices` (both in degrees).
    fn point_in_polygon(u: f64, v: f64, vertices: &[[f64; 2]]) -> bool {
        let n = vertices.len();
        if n < 3 {
            return false;
        }
        // Robust ray-casting. Guard against near-horizontal edges (vj == vi)
        // to avoid division by zero and treat points on the polygon boundary as inside.
        let mut inside = false;
        let mut j = n - 1;
        const EPS: f64 = 1.0e-12;
        for i in 0..n {
            let ui = vertices[i][0];
            let vi = vertices[i][1];
            let uj = vertices[j][0];
            let vj = vertices[j][1];

            if (vi > v) != (vj > v) {
                let denom = vj - vi;
                if denom.abs() < EPS {
                    // Nearly horizontal segment: skip the crossing test but
                    // still check for boundary-on-segment cases below.
                } else {
                    let x_intersect = (uj - ui) * (v - vi) / denom + ui;
                    // Point lies exactly on the edge -> consider inside
                    if (u - x_intersect).abs() < EPS {
                        return true;
                    }
                    if u < x_intersect {
                        inside = !inside;
                    }
                }
            } else if (v - vi).abs() < EPS {
                // v equals a vertex v coordinate and the segment is (nearly)
                // horizontal: check if u lies between the segment endpoints.
                let min_u = ui.min(uj) - EPS;
                let max_u = ui.max(uj) + EPS;
                if u >= min_u && u <= max_u {
                    return true;
                }
            }

            j = i;
        }

        inside
    }

    /// Gnomonic (tangent-plane) project all stars that pass the bounding-circle filter
    /// into (east, north) offsets relative to the target.
    ///
    /// Returns a small Vec of (east_rad, north_rad) pairs — typically 0-50 entries.
    /// Projections are roll-independent; the result is reused across all roll samples.
    fn nearby_tangent_offsets(
        &self,
        target_unit: [f64; 3],
        target_ra_rad: f64,
        sin_tdec: f64,
        cos_tdec: f64,
    ) -> Vec<(f64, f64)> {
        let mut out = Vec::new();
        for star in &self.stars {
            // Bounding-circle fast rejection
            if let Some(cos_thresh) = self.bounding_cos {
                let dot = target_unit[0] * star.unit[0]
                    + target_unit[1] * star.unit[1]
                    + target_unit[2] * star.unit[2];
                if dot < cos_thresh {
                    continue;
                }
            }
            // Gnomonic projection (roll-independent)
            let delta_ra = star.ra_rad - target_ra_rad;
            let (sin_dra, cos_dra) = delta_ra.sin_cos();
            let cos_c = sin_tdec * star.sin_dec + cos_tdec * star.cos_dec * cos_dra;
            if cos_c <= 0.0 {
                continue;
            }
            let east = star.cos_dec * sin_dra / cos_c;
            let north = (cos_tdec * star.sin_dec - sin_tdec * star.cos_dec * cos_dra) / cos_c;
            out.push((east, north));
        }
        out
    }

    /// True when at least `min_stars` of the projected stars are inside the
    /// polygon at one roll. The scan stops at the star that completes the count.
    fn enough_stars_in_polygon(
        &self,
        nearby: &[(f64, f64)],
        sin_roll: f64,
        cos_roll: f64,
        vertices: &[[f64; 2]],
    ) -> bool {
        nearby.len() >= self.min_stars
            && nearby
                .iter()
                .filter(|&&(east, north)| {
                    let (u, v) = Self::to_instrument(east, north, sin_roll, cos_roll);
                    Self::point_in_polygon(u.to_degrees(), v.to_degrees(), vertices)
                })
                .take(self.min_stars)
                .count()
                == self.min_stars
    }

    // ── Top-level check ───────────────────────────────────────────────────────

    /// Returns true when the constraint is violated for this target.
    fn is_violated(&self, target_ra_deg: f64, target_dec_deg: f64) -> bool {
        let target_ra_rad = target_ra_deg.to_radians();
        let target_dec_rad = target_dec_deg.to_radians();

        match &self.fov {
            FovDefinition::Circle { cos_radius } => {
                let (sin_dec, cos_dec) = target_dec_rad.sin_cos();
                let (sin_ra, cos_ra) = target_ra_rad.sin_cos();
                let target_unit = [cos_dec * cos_ra, cos_dec * sin_ra, sin_dec];
                self.enough_stars_in_circle(target_unit, *cos_radius)
            }

            FovDefinition::Polygon { vertices, roll_rad } => {
                let (sin_tdec, cos_tdec) = target_dec_rad.sin_cos();
                let (sin_tra, cos_tra) = target_ra_rad.sin_cos();
                let target_unit = [cos_tdec * cos_tra, cos_tdec * sin_tra, sin_tdec];

                // Gnomonic-project nearby stars once; then only the cheap rotation
                // (to_instrument) is repeated per roll sample.
                let nearby =
                    self.nearby_tangent_offsets(target_unit, target_ra_rad, sin_tdec, cos_tdec);

                if let Some(&roll) = roll_rad.as_ref() {
                    let (sin_roll, cos_roll) = roll.sin_cos();
                    self.enough_stars_in_polygon(&nearby, sin_roll, cos_roll, vertices)
                } else {
                    // Sweep N_ROLL_SAMPLES roll angles evenly over [0°, 360°).
                    // Violated only if every roll has enough stars in the FoV
                    // (i.e., no clear roll exists).
                    let roll_step = 2.0 * PI / N_ROLL_SAMPLES as f64;
                    for step in 0..N_ROLL_SAMPLES {
                        let roll = step as f64 * roll_step;
                        let (sin_roll, cos_roll) = roll.sin_cos();
                        let any_blocked =
                            self.enough_stars_in_polygon(&nearby, sin_roll, cos_roll, vertices);
                        if !any_blocked {
                            return false; // clear roll found
                        }
                    }
                    true // every roll blocked
                }
            }
        }
    }

    /// The star count of a name, with the required number when it is above one.
    fn star_count(&self) -> String {
        if self.min_stars > 1 {
            format!("at least {} of {} stars", self.min_stars, self.stars.len())
        } else {
            format!("{} stars", self.stars.len())
        }
    }

    fn format_name(&self) -> String {
        self.format_name_at_roll(None)
    }

    fn format_name_at_roll(&self, target_roll: Option<f64>) -> String {
        match &self.fov {
            FovDefinition::Circle { cos_radius } => {
                let r = cos_radius.acos().to_degrees();
                format!("BrightStar(fov_radius={r:.3}°, {})", self.star_count())
            }
            FovDefinition::Polygon { vertices, roll_rad } => {
                match target_roll.map(f64::to_radians).or(*roll_rad) {
                    Some(r) => format!(
                        "BrightStar(fov_polygon={} vertices, roll={:.1}°, {})",
                        vertices.len(),
                        r.to_degrees(),
                        self.star_count()
                    ),
                    None => format!(
                        "BrightStar(fov_polygon={} vertices, any_roll, {})",
                        vertices.len(),
                        self.star_count()
                    ),
                }
            }
        }
    }
}

/// Catalogue coordinates of targets handed to this leaf.
///
/// Stars and target are displaced together by the observer's aberration and
/// by solar deflection, so whether a star lies in the field is decided in the
/// catalogue frame: there the common displacement cancels, leaving only its
/// variation across the field (under 0.4" per degree from the boresight).
/// On an apparent view the targets arrive as proper directions for the one
/// selected time and are taken back to the catalogue frame here; on any other
/// ephemeris, and on a view whose kernels are handed catalogue targets, they
/// are returned unchanged.
fn catalogue_aberration(
    ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
    time_indices: Option<&[usize]>,
) -> PyResult<Option<crate::utils::apparent::ObserverAberration>> {
    if ephemeris.target_corrections().is_some() {
        return Ok(None);
    }
    let Some(aberrations) = ephemeris.target_aberrations() else {
        return Ok(None);
    };
    match (time_indices, aberrations) {
        (Some([row]), _) if *row < aberrations.len() => Ok(Some(aberrations[*row])),
        (None, [only]) => Ok(Some(*only)),
        // Nothing to evaluate, so nothing to take back.
        (Some([]), _) | (None, []) => Ok(None),
        _ => Err(pyo3::exceptions::PyRuntimeError::new_err(
            "bright-star evaluation on an apparent view needs exactly one time per call",
        )),
    }
}

type Targets<'a> = (std::borrow::Cow<'a, [f64]>, std::borrow::Cow<'a, [f64]>);

fn catalogue_targets<'a>(
    ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
    target_ras: &'a [f64],
    target_decs: &'a [f64],
    time_indices: Option<&[usize]>,
) -> PyResult<Targets<'a>> {
    let Some(aberration) = catalogue_aberration(ephemeris, time_indices)? else {
        return Ok((target_ras.into(), target_decs.into()));
    };
    let (ras, decs): (Vec<f64>, Vec<f64>) = target_ras
        .iter()
        .zip(target_decs)
        .map(|(&ra, &dec)| aberration.remove_radec_deg(ra, dec))
        .unzip();
    Ok((ras.into(), decs.into()))
}

/// [`catalogue_targets`] for the unit vectors of the field-of-regard kernels.
fn catalogue_unit_vectors<'a>(
    ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
    target_unit_vectors: &'a Array2<f64>,
    time_index: usize,
) -> PyResult<std::borrow::Cow<'a, Array2<f64>>> {
    let Some(aberration) = catalogue_aberration(ephemeris, Some(&[time_index]))? else {
        return Ok(std::borrow::Cow::Borrowed(target_unit_vectors));
    };
    let mut catalogue = target_unit_vectors.clone();
    for mut row in catalogue.rows_mut() {
        let removed = aberration.remove([row[0], row[1], row[2]]);
        row.iter_mut().zip(removed).for_each(|(x, r)| *x = r);
    }
    Ok(std::borrow::Cow::Owned(catalogue))
}

/// Targets evaluated on the calling thread first, to learn what one costs.
const PROBE_TARGETS: usize = 8;
/// Least work left after the probe that is worth spreading over the cores.
/// Handing work to the pool costs tens of microseconds on a machine with many
/// cores, so less than this is quicker on the calling thread.
const PARALLEL_MIN_WORK: std::time::Duration = std::time::Duration::from_micros(500);
/// Least work handed to one core.
const PARALLEL_CHUNK_WORK: std::time::Duration = std::time::Duration::from_micros(100);

/// `one(ra, dec)` for every target, in order.
///
/// What a target costs varies by orders of magnitude: a scan of the catalogue
/// for a circle, and for a polygon also a test of every nearby star, at every
/// candidate roll when the roll is free. How many stars are nearby depends on
/// the field and on where the stars lie, so the cost is measured, not
/// estimated: the first few targets run on the calling thread and are timed.
/// The rest are spread across the cores only if they amount to
/// [`PARALLEL_MIN_WORK`], in shares of at least [`PARALLEL_CHUNK_WORK`]. A
/// group of a few cheap targets (the paired fallback passes the targets of one
/// time) therefore never reaches the pool, and a batch of dear ones always
/// does. The results do not depend on the choice.
fn each_target<T: Send>(
    target_ras: &[f64],
    target_decs: &[f64],
    one: impl Fn(f64, f64) -> T + Sync,
) -> Vec<T> {
    each_target_index(0..target_ras.len(), |i| one(target_ras[i], target_decs[i]))
}

fn each_target_index<T: Send>(
    indices: std::ops::Range<usize>,
    one: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    if indices.len() <= PROBE_TARGETS {
        return indices.map(one).collect();
    }
    let split = indices.start + PROBE_TARGETS;
    let started = std::time::Instant::now();
    let mut results: Vec<T> = (indices.start..split).map(&one).collect();
    let rest = split..indices.end;
    let per_target = started.elapsed().as_secs_f64() / PROBE_TARGETS as f64;
    let remaining = per_target * rest.len() as f64;
    if remaining < PARALLEL_MIN_WORK.as_secs_f64() || !should_parallelize(rest.len(), 2) {
        results.extend(rest.map(one));
        return results;
    }
    // Truncation is intended: a share is a whole number of targets.
    let chunk = (PARALLEL_CHUNK_WORK.as_secs_f64() / per_target.max(f64::MIN_POSITIVE))
        .ceil()
        .clamp(1.0, rest.len() as f64) as usize;
    results.par_extend(rest.into_par_iter().with_min_len(chunk).map(&one));
    results
}

impl ConstraintEvaluator for BrightStarEvaluator {
    fn fused_leaf_grid(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<Option<super::core::LeafValueGrid>> {
        let FovDefinition::Circle { cos_radius } = self.fov else {
            return Ok(None);
        };
        // The nearest star decides a violation only when one star is enough.
        if self.min_stars > 1 {
            return Ok(None);
        }
        let (ras, decs) = catalogue_targets(ephemeris, target_ras, target_decs, time_indices)?;
        let times = ephemeris.get_times()?;
        let shape = (ras.len(), time_indices.map_or(times.len(), |v| v.len()));
        let best = self.nearest_cosines(&ras, &decs)?;
        // Compare before clamping for acos to preserve strict ties at the cone edge.
        let violated = Array2::from_shape_fn(shape, |(i, _)| best[i] > cos_radius);
        let angles: Vec<_> = best
            .into_iter()
            .map(|c| c.clamp(-1.0, 1.0).acos().to_degrees())
            .collect();
        Ok(Some(super::core::LeafValueGrid {
            violated,
            key: "nearest_bright_star_angle_deg",
            values: Array2::from_shape_fn(shape, |(i, _)| angles[i]),
        }))
    }

    fn prepare_attributed_roll_sweep<'a>(
        &'a self,
        ephemeris: &'a dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &'a [f64],
        decs: &'a [f64],
        indices: Option<&'a [usize]>,
    ) -> pyo3::PyResult<Option<super::roll_sweep::PreparedAttributedRollEvaluator<'a>>> {
        super::roll_sweep::prepare_attributed_leaf(self, ephemeris, ras, decs, indices, true)
    }

    fn name_at_roll(&self, target_roll: Option<f64>) -> String {
        self.format_name_at_roll(target_roll)
    }

    /// Catalogue targets are what this leaf evaluates (see `catalogue_targets`),
    /// so a view that leaves target corrections to the kernels needs none here.
    fn applies_target_corrections(&self) -> bool {
        true
    }

    fn prepare_roll_sweep<'a>(
        &'a self,
        ephemeris: &'a dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &'a [f64],
        target_decs: &'a [f64],
        time_indices: Option<&'a [usize]>,
        cells: &[super::roll_sweep::RollCell],
    ) -> PyResult<Option<super::roll_sweep::PreparedRollEvaluator<'a>>> {
        let vertices = match &self.fov {
            FovDefinition::Polygon {
                vertices,
                roll_rad: None,
            } => vertices,
            _ => return Ok(None),
        };
        let (target_ras, target_decs) =
            catalogue_targets(ephemeris, target_ras, target_decs, time_indices)?;
        let (target_ras, target_decs) = (&*target_ras, &*target_decs);
        let first = cells.iter().map(|&(i, _)| i).min().unwrap_or(0);
        let end = cells.iter().map(|&(i, _)| i + 1).max().unwrap_or(first);
        // A star's projection depends on the target, but neither time nor roll.
        // Keep only this chunk's rows, rather than allocating for every target.
        let offsets: Vec<_> = each_target_index(first..end, |i| {
            let ra = target_ras[i].to_radians();
            let (sd, cd) = target_decs[i].to_radians().sin_cos();
            let (sr, cr) = ra.sin_cos();
            self.nearby_tangent_offsets([cd * cr, cd * sr, sd], ra, sd, cd)
        });
        Ok(Some(super::roll_sweep::PreparedRollEvaluator::new(
            move |cells, roll| {
                let (sr, cr) = roll.to_radians().sin_cos();
                // Reuse each target's polygon result across all timestamps at
                // this candidate roll, even as other children prune cells.
                Ok(super::roll_sweep::evaluate_per_target(
                    cells,
                    first,
                    offsets.len(),
                    |i| self.enough_stars_in_polygon(&offsets[i - first], sr, cr, vertices),
                ))
            },
        )))
    }

    fn evaluate(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ra: f64,
        target_dec: f64,
        time_indices: Option<&[usize]>,
    ) -> PyResult<ConstraintResult> {
        let all_times = ephemeris.get_times()?;
        let times: Vec<DateTime<Utc>> = match time_indices {
            Some(idx) => idx.iter().map(|&i| all_times[i]).collect(),
            None => all_times.to_vec(),
        };

        let (target_ra, target_dec) = match catalogue_aberration(ephemeris, time_indices)? {
            Some(aberration) => aberration.remove_radec_deg(target_ra, target_dec),
            None => (target_ra, target_dec),
        };
        // The result is time-invariant: compute once.
        let violated = self.is_violated(target_ra, target_dec);

        let violations = super::core::track_violations(
            &times,
            |_i| (violated, if violated { 1.0 } else { 0.0 }),
            |_i, _open| self.format_name(),
        );
        let all_satisfied = violations.is_empty();
        Ok(ConstraintResult::new(
            violations,
            all_satisfied,
            self.format_name(),
            times,
        ))
    }

    fn in_constraint_batch(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<Array2<bool>> {
        let (target_ras, target_decs) =
            catalogue_targets(ephemeris, target_ras, target_decs, time_indices)?;
        let (target_ras, target_decs) = (&*target_ras, &*target_decs);
        let all_times = ephemeris.get_times()?;
        let n_times = match time_indices {
            Some(idx) => idx.len(),
            None => all_times.len(),
        };
        let n_targets = target_ras.len();

        // Bright-star violation is time-invariant: evaluate once per target.
        // Parallelise across targets since each is fully independent.
        let hits = match self.fov {
            FovDefinition::Circle { cos_radius } => {
                self.gpu_circle_hits(n_targets, cos_radius, |i| {
                    StarData::new(target_ras[i], target_decs[i]).unit
                })?
            }
            _ => None,
        };
        let violated = hits.unwrap_or_else(|| {
            each_target(target_ras, target_decs, |ra, dec| self.is_violated(ra, dec))
        });

        let mut result = Array2::from_elem((n_targets, n_times), false);
        for (i, &v) in violated.iter().enumerate() {
            if v {
                for j in 0..n_times {
                    result[[i, j]] = true;
                }
            }
        }
        Ok(result)
    }

    /// Cached-projection sweep: project nearby stars per target ONCE, then test
    /// `n_roll_samples` rolls against the cached tangent-plane offsets.  Returns
    /// (n_targets × n_times) where true = violated at every sampled roll.
    /// Falls back to `in_constraint_batch` for circle and fixed-roll polygon modes.
    fn in_constraint_batch_constrained_at_every_roll(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        n_roll_samples: usize,
    ) -> PyResult<Array2<bool>> {
        let (target_ras, target_decs) =
            catalogue_targets(ephemeris, target_ras, target_decs, time_indices)?;
        let (target_ras, target_decs) = (&*target_ras, &*target_decs);
        let vertices = match &self.fov {
            FovDefinition::Polygon {
                vertices,
                roll_rad: None,
            } => vertices,
            _ => return self.in_constraint_batch(ephemeris, target_ras, target_decs, time_indices),
        };

        let n_times = match time_indices {
            Some(idx) => idx.len(),
            None => ephemeris.get_times()?.len(),
        };
        let n_targets = target_ras.len();

        // Pre-compute (sin, cos) of each candidate roll once.
        let roll_table: Vec<(f64, f64)> = (0..n_roll_samples)
            .map(|step| {
                let roll = step as f64 * (2.0 * PI / n_roll_samples as f64);
                roll.sin_cos()
            })
            .collect();

        // Each target is independent and time-invariant: parallelise across targets,
        // do gnomonic projection ONCE per target, then sweep cached rolls.
        let violated = each_target(target_ras, target_decs, |ra_deg, dec_deg| {
            let target_ra_rad = ra_deg.to_radians();
            let target_dec_rad = dec_deg.to_radians();
            let (sin_tdec, cos_tdec) = target_dec_rad.sin_cos();
            let (sin_tra, cos_tra) = target_ra_rad.sin_cos();
            let target_unit = [cos_tdec * cos_tra, cos_tdec * sin_tra, sin_tdec];
            let nearby =
                self.nearby_tangent_offsets(target_unit, target_ra_rad, sin_tdec, cos_tdec);
            if nearby.is_empty() {
                return false;
            }
            for &(sin_roll, cos_roll) in &roll_table {
                let any_blocked =
                    self.enough_stars_in_polygon(&nearby, sin_roll, cos_roll, vertices);
                if !any_blocked {
                    return false; // clear roll exists for this target
                }
            }
            true
        });

        let mut result = Array2::from_elem((n_targets, n_times), false);
        for (i, &v) in violated.iter().enumerate() {
            if v {
                for j in 0..n_times {
                    result[[i, j]] = true;
                }
            }
        }
        Ok(result)
    }

    /// Evaluate polygon geometry without rebuilding the evaluator. Explicit fixed
    /// rolls override configured rolls; sweep candidates preserve them. Circles
    /// ignore roll and delegate to the ordinary batch implementation.
    fn in_constraint_batch_at_roll(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        roll_deg: EvaluationRoll,
    ) -> PyResult<Array2<bool>> {
        let (target_ras, target_decs) =
            catalogue_targets(ephemeris, target_ras, target_decs, time_indices)?;
        let (target_ras, target_decs) = (&*target_ras, &*target_decs);
        let vertices = match &self.fov {
            FovDefinition::Polygon { vertices, roll_rad }
                if roll_deg.is_fixed() || roll_rad.is_none() =>
            {
                vertices
            }
            _ => return self.in_constraint_batch(ephemeris, target_ras, target_decs, time_indices),
        };

        let all_times = ephemeris.get_times()?;
        let n_times = match time_indices {
            Some(idx) => idx.len(),
            None => all_times.len(),
        };
        let n_targets = target_ras.len();
        let (sin_roll, cos_roll) = roll_deg.degrees().to_radians().sin_cos();

        // Bright-star violation is time-invariant; evaluate once per target, parallelise.
        let violated = each_target(target_ras, target_decs, |ra_deg, dec_deg| {
            let target_ra_rad = ra_deg.to_radians();
            let target_dec_rad = dec_deg.to_radians();
            let sin_tdec = target_dec_rad.sin();
            let cos_tdec = target_dec_rad.cos();
            let (sin_tra, cos_tra) = target_ra_rad.sin_cos();
            let target_unit = [cos_tdec * cos_tra, cos_tdec * sin_tra, sin_tdec];
            let nearby =
                self.nearby_tangent_offsets(target_unit, target_ra_rad, sin_tdec, cos_tdec);
            self.enough_stars_in_polygon(&nearby, sin_roll, cos_roll, vertices)
        });

        let mut result = Array2::from_elem((n_targets, n_times), false);
        for (i, &v) in violated.iter().enumerate() {
            if v {
                for j in 0..n_times {
                    result[[i, j]] = true;
                }
            }
        }
        Ok(result)
    }

    /// Free-roll polygon mode: the polygon rotates with roll, so the outer
    /// field-of-regard sweep must test every constraint at the same roll step.
    fn is_roll_dependent(&self) -> bool {
        matches!(&self.fov, FovDefinition::Polygon { roll_rad: None, .. })
    }

    /// Evaluate at a specific roll angle supplied by the outer sweep, rather than
    /// running an independent internal roll sweep.
    fn field_of_regard_violated_at_roll(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_index: usize,
        roll_deg: f64,
    ) -> PyResult<Vec<bool>> {
        let target_unit_vectors =
            catalogue_unit_vectors(ephemeris, target_unit_vectors, time_index)?;
        let target_unit_vectors = &*target_unit_vectors;
        let n_targets = target_unit_vectors.nrows();

        let (vertices, stored_roll_rad) = match &self.fov {
            FovDefinition::Polygon { vertices, roll_rad } => (vertices, roll_rad),
            FovDefinition::Circle { cos_radius } => {
                return self.circle_hits_vectors(target_unit_vectors, *cos_radius);
            }
        };

        // Use stored fixed roll if set, otherwise use the roll from the outer sweep.
        let effective_roll_rad = stored_roll_rad.unwrap_or_else(|| roll_deg.to_radians());
        let (sin_roll, cos_roll) = effective_roll_rad.sin_cos();

        Ok(each_target_index(0..n_targets, |i| {
            let ux = target_unit_vectors[[i, 0]];
            let uy = target_unit_vectors[[i, 1]];
            let uz = target_unit_vectors[[i, 2]];
            let target_ra_rad = uy.atan2(ux);
            let target_dec_rad = uz.clamp(-1.0, 1.0).asin();
            let sin_tdec = target_dec_rad.sin();
            let cos_tdec = target_dec_rad.cos();
            let nearby =
                self.nearby_tangent_offsets([ux, uy, uz], target_ra_rad, sin_tdec, cos_tdec);
            self.enough_stars_in_polygon(&nearby, sin_roll, cos_roll, vertices)
        }))
    }

    /// Cached-projection FoR sweep: project nearby stars per target ONCE, then test
    /// `n_roll_samples` rolls against the cached tangent-plane offsets.  Mirrors
    /// `in_constraint_batch_constrained_at_every_roll` but operates on the unit-vector
    /// grid that the FoR pipeline supplies, avoiding the 360× re-projection that the
    /// default core-trait sweep would otherwise do via `field_of_regard_violated_at_roll`.
    fn field_of_regard_violated_batch(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_index: usize,
        n_roll_samples: usize,
    ) -> PyResult<Vec<bool>> {
        let target_unit_vectors =
            catalogue_unit_vectors(ephemeris, target_unit_vectors, time_index)?;
        let target_unit_vectors = &*target_unit_vectors;
        let n_targets = target_unit_vectors.nrows();

        match &self.fov {
            FovDefinition::Circle { cos_radius } => {
                self.circle_hits_vectors(target_unit_vectors, *cos_radius)
            }

            FovDefinition::Polygon {
                vertices,
                roll_rad: Some(roll),
            } => {
                let (sin_roll, cos_roll) = roll.sin_cos();
                Ok(each_target_index(0..n_targets, |i| {
                    let ux = target_unit_vectors[[i, 0]];
                    let uy = target_unit_vectors[[i, 1]];
                    let uz = target_unit_vectors[[i, 2]];
                    let target_ra_rad = uy.atan2(ux);
                    let target_dec_rad = uz.clamp(-1.0, 1.0).asin();
                    let (sin_tdec, cos_tdec) = target_dec_rad.sin_cos();
                    let nearby = self.nearby_tangent_offsets(
                        [ux, uy, uz],
                        target_ra_rad,
                        sin_tdec,
                        cos_tdec,
                    );
                    self.enough_stars_in_polygon(&nearby, sin_roll, cos_roll, vertices)
                }))
            }

            FovDefinition::Polygon {
                vertices,
                roll_rad: None,
            } => {
                if n_roll_samples == 0 {
                    return Ok(vec![false; n_targets]);
                }
                let roll_table: Vec<(f64, f64)> = (0..n_roll_samples)
                    .map(|step| {
                        let roll = step as f64 * (2.0 * PI / n_roll_samples as f64);
                        roll.sin_cos()
                    })
                    .collect();

                Ok(each_target_index(0..n_targets, |i| {
                    let ux = target_unit_vectors[[i, 0]];
                    let uy = target_unit_vectors[[i, 1]];
                    let uz = target_unit_vectors[[i, 2]];
                    let target_ra_rad = uy.atan2(ux);
                    let target_dec_rad = uz.clamp(-1.0, 1.0).asin();
                    let (sin_tdec, cos_tdec) = target_dec_rad.sin_cos();
                    let nearby = self.nearby_tangent_offsets(
                        [ux, uy, uz],
                        target_ra_rad,
                        sin_tdec,
                        cos_tdec,
                    );
                    if nearby.is_empty() {
                        return false; // accessible at every roll
                    }
                    for &(sin_roll, cos_roll) in &roll_table {
                        let any_blocked =
                            self.enough_stars_in_polygon(&nearby, sin_roll, cos_roll, vertices);
                        if !any_blocked {
                            return false; // a clear roll exists for this target
                        }
                    }
                    true // every roll blocked
                }))
            }
        }
    }

    fn compute_named_values(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<HashMap<String, Array2<f64>>> {
        let (target_ras, target_decs) =
            catalogue_targets(ephemeris, target_ras, target_decs, time_indices)?;
        let (target_ras, target_decs) = (&*target_ras, &*target_decs);
        // Only circle mode has a single natural scalar; polygon mode is roll-swept
        // and has no canonical angle to report.
        if !matches!(self.fov, FovDefinition::Circle { .. }) {
            return Ok(HashMap::new());
        }

        let all_times = ephemeris.get_times()?;
        let n_times = time_indices.map(|idx| idx.len()).unwrap_or(all_times.len());
        let n_targets = target_ras.len();

        let nearest_deg: Vec<_> = self
            .nearest_cosines(target_ras, target_decs)?
            .into_iter()
            .map(|c| c.clamp(-1.0, 1.0).acos().to_degrees())
            .collect();

        let nearest_bright_star_angle_deg =
            Array2::from_shape_fn((n_targets, n_times), |(j, _)| nearest_deg[j]);

        let mut values = HashMap::new();
        values.insert(
            "nearest_bright_star_angle_deg".to_string(),
            nearest_bright_star_angle_deg,
        );
        Ok(values)
    }

    fn name(&self) -> String {
        self.format_name()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}
