use super::core::EvaluationRoll;
/// Generic solar system body proximity constraint implementation
use super::core::{track_violations, ConstraintConfig, ConstraintEvaluator, ConstraintResult};
use crate::constraints::fov_polygon;
use crate::utils::parallel::should_parallelize;
use chrono::{DateTime, Utc};
use ndarray::Array2;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

/// Full-input fingerprint: matching endpoints do not establish that the
/// intermediate time grid, observer, or precomputed Sun/Moon positions match.
#[derive(Clone, PartialEq, Eq)]
struct EphemerisFingerprint(u64);

/// Smallest target/time grid whose polygon screen is shared across threads.
/// The disk test costs about a nanosecond per pair, and each surviving
/// candidate costs roughly ten times that.
const POLYGON_PARALLEL_MIN_PAIRS: usize = 262_144;

/// Configuration for generic solar system body proximity constraint
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BodyProximityConfig {
    /// Body identifier (NAIF ID or name, e.g., "Jupiter", "499")
    pub body: String,
    /// Minimum allowed angular separation in degrees (circle mode; mutually exclusive with fov_polygon)
    #[serde(default)]
    pub min_angle: Option<f64>,
    /// Maximum allowed angular separation in degrees (circle mode only)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_angle: Option<f64>,
    /// Polygon FoV vertices in instrument frame (u_deg, v_deg), mutually exclusive with min_angle.
    /// At roll=0, +u points east and +v points north on the sky.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fov_polygon: Option<Vec<[f64; 2]>>,
    /// Right-handed spacecraft roll about the boresight in degrees (+u turns east to north).
    /// None means sweep all rolls (polygon mode only).
    #[serde(default)]
    pub roll_deg: Option<f64>,
}

impl ConstraintConfig for BodyProximityConfig {
    fn to_evaluator(&self) -> Box<dyn ConstraintEvaluator> {
        Box::new(BodyProximityEvaluator {
            body: self.body.clone(),
            // Kept for macro-generated evaluate_common (only used in circle mode)
            min_angle_deg: self.min_angle.unwrap_or(0.0),
            max_angle_deg: self.max_angle,
            fov_polygon: self.fov_polygon.clone(),
            roll_rad: self.roll_deg.map(|r| r.to_radians()),
            roll_sweep_cache: Mutex::new(None),
        })
    }
}

struct RollSweepCacheEntry {
    fingerprint: EphemerisFingerprint,
    time_indices: Option<Vec<usize>>,
    body_positions: Array2<f64>,
    observer_positions: Array2<f64>,
    n_times: usize,
}

/// Evaluator for generic body proximity - requires body positions computed externally
pub struct BodyProximityEvaluator {
    pub body: String,
    /// Used by the macro-generated evaluate_common (circle mode only)
    pub min_angle_deg: f64,
    pub max_angle_deg: Option<f64>,
    /// When set, the body must not fall inside this polygon FoV
    pub fov_polygon: Option<Vec<[f64; 2]>>,
    /// Fixed roll in radians; None means sweep all rolls (polygon mode only)
    pub roll_rad: Option<f64>,
    /// Cached body/observer slices for repeated roll-step evaluation.
    roll_sweep_cache: Mutex<Option<Arc<RollSweepCacheEntry>>>,
}

impl_proximity_evaluator!(BodyProximityEvaluator, "Body", "body", sun_positions);

impl BodyProximityEvaluator {
    fn ephemeris_fingerprint(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
    ) -> pyo3::PyResult<EphemerisFingerprint> {
        let data = ephemeris.data();
        let times = data
            .times
            .as_ref()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("No times available"))?;
        let observer = data.gcrs.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("No GCRS positions available")
        })?;
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        self.body.hash(&mut hash);
        crate::ephemeris::spice_manager::planetary_ephemeris_generation().hash(&mut hash);
        times.hash(&mut hash);
        let body = match self.body.to_ascii_lowercase().as_str() {
            "sun" => data.sun_gcrs.as_ref(),
            "moon" => data.moon_gcrs.as_ref(),
            _ => None,
        };
        for array in [Some(observer), body].into_iter().flatten() {
            array.shape().hash(&mut hash);
            for row in array.rows() {
                for value in row.iter().take(3) {
                    value.to_bits().hash(&mut hash);
                }
            }
        }
        Ok(EphemerisFingerprint(hash.finish()))
    }

    fn roll_geometry(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        time_indices: Option<&[usize]>,
    ) -> pyo3::PyResult<Arc<RollSweepCacheEntry>> {
        let fingerprint = self.ephemeris_fingerprint(ephemeris)?;
        let indices_key = time_indices.map(|idx| idx.to_vec());
        {
            let cache = self.roll_sweep_cache.lock().map_err(|_| {
                pyo3::exceptions::PyRuntimeError::new_err("roll_sweep_cache mutex was poisoned")
            })?;
            if let Some(entry) = cache.as_ref() {
                if entry.fingerprint == fingerprint && entry.time_indices == indices_key {
                    return Ok(Arc::clone(entry));
                }
            }
        }
        let body = self.body_positions(ephemeris)?;
        let observer = ephemeris.get_gcrs_positions()?;
        let (body_positions, observer_positions) = match time_indices {
            Some(indices) => (
                body.select(ndarray::Axis(0), indices),
                observer.select(ndarray::Axis(0), indices),
            ),
            None => (body, observer),
        };
        let n_times = body_positions.nrows();
        let entry = Arc::new(RollSweepCacheEntry {
            fingerprint,
            time_indices: indices_key,
            body_positions,
            observer_positions,
            n_times,
        });
        let mut cache = self.roll_sweep_cache.lock().map_err(|_| {
            pyo3::exceptions::PyRuntimeError::new_err("roll_sweep_cache mutex was poisoned")
        })?;
        *cache = Some(Arc::clone(&entry));
        // Own this entry throughout evaluation; concurrent calls may replace the
        // cached entry without changing the geometry used by this call.
        Ok(entry)
    }

    /// Return body positions in GCRS (km) for the correct body.
    ///
    /// Earth centre is the GCRS origin so its position is all zeros.
    fn body_positions(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
    ) -> pyo3::PyResult<Array2<f64>> {
        match self.body.to_lowercase().as_str() {
            "sun" => ephemeris.get_sun_positions(),
            "moon" => ephemeris.get_moon_positions(),
            "earth" => {
                // Earth centre = GCRS origin: return zero array with the same shape as observer.
                let obs = ephemeris.get_gcrs_positions()?;
                Ok(Array2::zeros(obs.raw_dim()))
            }
            _ => ephemeris.get_any_body_gcrs_positions(&self.body),
        }
    }

    #[allow(dead_code)]
    fn final_violation_description(&self) -> String {
        match self.max_angle_deg {
            Some(max) => format!(
                "Target too close to {} (min: {:.1}°, max: {:.1}°)",
                self.body, self.min_angle_deg, max
            ),
            None => format!(
                "Target too close to {} (min allowed: {:.1}°)",
                self.body, self.min_angle_deg
            ),
        }
    }

    #[allow(dead_code)]
    fn intermediate_violation_description(&self) -> String {
        format!("Target violates {} proximity constraint", self.body)
    }

    fn format_name(&self) -> String {
        self.format_name_at_roll(None)
    }

    fn format_name_at_roll(&self, target_roll: Option<f64>) -> String {
        if let Some(ref vertices) = self.fov_polygon {
            match target_roll.map(f64::to_radians).or(self.roll_rad) {
                Some(r) => format!(
                    "BodyProximity(body='{}', fov_polygon={} vertices, roll={:.1}°)",
                    self.body,
                    vertices.len(),
                    r.to_degrees()
                ),
                None => format!(
                    "BodyProximity(body='{}', fov_polygon={} vertices, any_roll)",
                    self.body,
                    vertices.len()
                ),
            }
        } else {
            match self.max_angle_deg {
                Some(max) => format!(
                    "BodyProximity(body='{}', min={:.1}°, max={:.1}°)",
                    self.body, self.min_angle_deg, max
                ),
                None => format!(
                    "BodyProximity(body='{}', min={:.1}°)",
                    self.body, self.min_angle_deg
                ),
            }
        }
    }

    fn circle_mask(
        &self,
        targets: &Array2<f64>,
        body: &Array2<f64>,
        observer: &Array2<f64>,
        corrections: Option<Vec<crate::utils::apparent::ObserverAberration>>,
    ) -> pyo3::PyResult<Array2<bool>> {
        let epochs = self.circle_bounds(body, observer);
        if let Some(corrections) = corrections {
            let bodies: Vec<_> = epochs.iter().map(|e| e.0).collect();
            return super::core::apparent_mask(targets, &bodies, &corrections, |t| {
                (epochs[t].1, epochs[t].2)
            });
        }
        super::angular_mask::angular_grid(targets, &epochs, super::angular_mask::Angle::Direction)
    }

    /// The body's direction and the circle's cosine bounds at each epoch.
    fn circle_bounds(
        &self,
        body: &Array2<f64>,
        observer: &Array2<f64>,
    ) -> Vec<super::angular_mask::AngularBounds> {
        let min = self.min_angle_deg.to_radians().cos();
        let max = self.max_angle_deg.map(|v| v.to_radians().cos());
        (0..body.nrows())
            .map(|t| match Self::relative_direction(body, observer, t) {
                Some(direction) => (direction, min, max),
                None => ([0.0; 3], 1.0, None),
            })
            .collect()
    }

    fn polygon_mask(
        targets: &[(f64, f64)],
        body: &Array2<f64>,
        observer: &Array2<f64>,
        vertices: &[[f64; 2]],
        roll: Option<f64>,
    ) -> pyo3::PyResult<Array2<bool>> {
        let directions: Vec<_> = (0..body.nrows())
            .map(|t| Self::body_radec_at(body, observer, t))
            .collect();
        let shape = (targets.len(), directions.len());
        let inside = |i: usize, t: usize| {
            directions[t].is_some_and(|(ra, dec)| {
                fov_polygon::point_violates_polygon(
                    targets[i].0,
                    targets[i].1,
                    ra,
                    dec,
                    vertices,
                    roll,
                )
            })
        };
        // The disk screen compares unit vectors. It needs wrapped target
        // coordinates and vertices within the tangent plane's useful range.
        if shape.1 == 0
            || !targets
                .iter()
                .all(|&(ra, dec)| ra.abs() <= std::f64::consts::TAU && dec.is_finite())
            || !vertices.iter().flatten().all(|v| v.abs() <= 360.0)
        {
            return Ok(Array2::from_shape_fn(shape, |(i, t)| inside(i, t)));
        }
        // Gnomonic radius is tan(separation). A disk enclosing every
        // vertex also encloses every polygon edge at every roll.
        let radius = vertices
            .iter()
            .map(|v| v[0].hypot(v[1]))
            .fold(0.0, f64::max)
            .to_radians();
        let bound = 1.0 / 1.0_f64.hypot(radius) - 1e-12;
        let unit = |(ra, dec): (f64, f64)| [dec.cos() * ra.cos(), dec.cos() * ra.sin(), dec.sin()];
        let vectors: Vec<_> = targets.iter().copied().map(unit).collect();
        if super::gpu::mask_eligible(shape.0, shape.1, super::gpu::TRIG_MIN_PAIRS) {
            let vectors =
                Array2::from_shape_vec((shape.0, 3), vectors.as_flattened().to_vec()).unwrap();
            if let Some(mut mask) = super::gpu::dispatch_angle_mask(
                &vectors,
                shape.1,
                |t| (directions[t].map_or([0.0; 3], unit), bound, None),
                super::angular_mask::Angle::Direction,
                None,
            )? {
                super::angular_mask::refine_polygon_mask(&mut mask, true, inside);
                return Ok(mask);
            }
        }
        // A missing body direction has a zero vector, which the disk excludes.
        let bodies: Vec<_> = directions
            .iter()
            .map(|d| d.map_or([0.0; 3], unit))
            .collect();
        let screen = |(i, row): (usize, &mut [bool])| {
            let [x, y, z] = vectors[i];
            for (t, (cell, body)) in row.iter_mut().zip(&bodies).enumerate() {
                let cos_separation = x * body[0] + y * body[1] + z * body[2];
                // Only a point inside the disk can be inside the polygon. A
                // NaN direction takes the exact test as well.
                let candidate = cos_separation >= bound || cos_separation.is_nan();
                *cell = candidate && inside(i, t);
            }
        };
        let mut mask = vec![false; shape.0 * shape.1];
        if should_parallelize(mask.len(), POLYGON_PARALLEL_MIN_PAIRS) {
            mask.par_chunks_mut(shape.1).enumerate().for_each(screen);
        } else {
            mask.chunks_mut(shape.1).enumerate().for_each(screen);
        }
        Ok(Array2::from_shape_vec(shape, mask).expect("mask shape"))
    }

    /// Compute the body's RA/Dec (radians) from its GCRS position relative to the observer.
    fn body_radec_at(
        body_positions: &Array2<f64>,
        observer_positions: &Array2<f64>,
        i: usize,
    ) -> Option<(f64, f64)> {
        Self::relative_direction(body_positions, observer_positions, i)
            .map(|u| fov_polygon::unit_to_radec(&u))
    }

    fn relative_direction(
        body_positions: &Array2<f64>,
        observer_positions: &Array2<f64>,
        i: usize,
    ) -> Option<[f64; 3]> {
        let body_rel = [
            body_positions[[i, 0]] - observer_positions[[i, 0]],
            body_positions[[i, 1]] - observer_positions[[i, 1]],
            body_positions[[i, 2]] - observer_positions[[i, 2]],
        ];
        let dist =
            (body_rel[0] * body_rel[0] + body_rel[1] * body_rel[1] + body_rel[2] * body_rel[2])
                .sqrt();
        if dist == 0.0 {
            return None;
        }
        let unit = [body_rel[0] / dist, body_rel[1] / dist, body_rel[2] / dist];
        Some(unit)
    }
}

impl ConstraintEvaluator for BodyProximityEvaluator {
    fn ignores_explicit_roll(&self) -> bool {
        self.fov_polygon.is_none()
    }

    fn applies_target_corrections(&self) -> bool {
        self.fov_polygon.is_none()
    }

    // Paired directions have already been corrected. Keep the body states
    // indexed by time even when many different rolls use the same sample.
    fn mask_diagonal(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &[f64],
        decs: &[f64],
        indices: Option<&[usize]>,
        rolls: Option<&[Option<f64>]>,
    ) -> pyo3::PyResult<Option<Vec<bool>>> {
        let rows = super::diagonal::time_indices(ephemeris, ras, decs, indices)?;
        let body = self.body_positions(ephemeris)?;
        let observer = ephemeris.get_gcrs_positions()?;
        if let Some(vertices) = &self.fov_polygon {
            let directions: Vec<_> = (0..body.nrows())
                .map(|t| Self::body_radec_at(&body, &observer, t))
                .collect();
            return Ok(Some(super::diagonal::each_element(rows.len(), |i| {
                let roll = rolls
                    .and_then(|r| r[i])
                    .map(f64::to_radians)
                    .or(self.roll_rad);
                directions[rows[i]].is_some_and(|(ra, dec)| {
                    fov_polygon::point_violates_polygon(
                        ras[i].to_radians(),
                        decs[i].to_radians(),
                        ra,
                        dec,
                        vertices,
                        roll,
                    )
                })
            })));
        }
        let bounds = self.circle_bounds(&body, &observer);
        Ok(Some(super::diagonal::each_element(rows.len(), |i| {
            let (direction, upper, lower) = bounds[rows[i]];
            let target = crate::utils::vector_math::radec_to_unit_vector(ras[i], decs[i]);
            let cosine = crate::utils::vector_math::dot_product(&target, &direction);
            cosine > upper || lower.is_some_and(|limit| cosine < limit)
        })))
    }

    fn prepare_attributed_roll_sweep<'a>(
        &'a self,
        ephemeris: &'a dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &'a [f64],
        decs: &'a [f64],
        indices: Option<&'a [usize]>,
    ) -> pyo3::PyResult<Option<super::roll_sweep::PreparedAttributedRollEvaluator<'a>>> {
        super::roll_sweep::prepare_attributed_leaf(self, ephemeris, ras, decs, indices, false)
    }

    fn name_at_roll(&self, target_roll: Option<f64>) -> String {
        self.format_name_at_roll(target_roll)
    }

    fn prepare_roll_sweep<'a>(
        &'a self,
        ephemeris: &'a dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &'a [f64],
        target_decs: &'a [f64],
        time_indices: Option<&'a [usize]>,
        cells: &[super::roll_sweep::RollCell],
    ) -> pyo3::PyResult<Option<super::roll_sweep::PreparedRollEvaluator<'a>>> {
        let vertices = match &self.fov_polygon {
            Some(vertices) if self.roll_rad.is_none() => vertices,
            _ => return Ok(None),
        };
        let entry = self.roll_geometry(ephemeris, time_indices)?;
        let n_times = entry.n_times;
        let mut columns: Vec<_> = cells.iter().map(|&(_, j)| j).collect();
        columns.sort_unstable();
        columns.dedup();
        let body_radec: Vec<_> = columns
            .iter()
            .map(|&j| Self::body_radec_at(&entry.body_positions, &entry.observer_positions, j))
            .collect();
        let mut offsets = super::roll_sweep::PreparedGrid::new(n_times, cells, None);
        for &(i, j) in cells {
            if let Some((ra, dec)) = body_radec[columns.binary_search(&j).unwrap()] {
                offsets[(i, j)] = fov_polygon::gnomonic_project(
                    target_ras[i].to_radians(),
                    target_decs[i].to_radians(),
                    ra,
                    dec,
                );
            }
        }
        Ok(Some(super::roll_sweep::PreparedRollEvaluator::new(
            move |cells, roll| {
                let (sr, cr) = roll.to_radians().sin_cos();
                Ok(cells
                    .iter()
                    .map(|&(i, j)| {
                        offsets[(i, j)].is_some_and(|(east, north)| {
                            let (u, v) = fov_polygon::to_instrument(east, north, sr, cr);
                            fov_polygon::point_in_polygon(u.to_degrees(), v.to_degrees(), vertices)
                        })
                    })
                    .collect())
            },
        )))
    }

    fn evaluate(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ra: f64,
        target_dec: f64,
        time_indices: Option<&[usize]>,
    ) -> pyo3::PyResult<ConstraintResult> {
        let all_times = ephemeris.get_times()?;
        let body_all = self.body_positions(ephemeris)?;
        let obs_all = ephemeris.get_gcrs_positions()?;
        let (times_slice, body_positions_slice, observer_positions_slice) =
            if let Some(indices) = time_indices {
                (
                    indices.iter().map(|&i| all_times[i]).collect::<Vec<_>>(),
                    body_all.select(ndarray::Axis(0), indices),
                    obs_all.select(ndarray::Axis(0), indices),
                )
            } else {
                (all_times.to_vec(), body_all, obs_all)
            };

        if let Some(ref vertices) = self.fov_polygon {
            let target_ra_rad = target_ra.to_radians();
            let target_dec_rad = target_dec.to_radians();
            let roll_rad = self.roll_rad;
            let name = self.format_name();
            let name_clone = name.clone();

            let violations = track_violations(
                &times_slice,
                |i| {
                    let violated =
                        Self::body_radec_at(&body_positions_slice, &observer_positions_slice, i)
                            .map(|(body_ra, body_dec)| {
                                fov_polygon::point_violates_polygon(
                                    target_ra_rad,
                                    target_dec_rad,
                                    body_ra,
                                    body_dec,
                                    vertices,
                                    roll_rad,
                                )
                            })
                            .unwrap_or(false);
                    (violated, if violated { 1.0 } else { 0.0 })
                },
                |_, _| name_clone.clone(),
            );
            let all_satisfied = violations.is_empty();
            return Ok(ConstraintResult::new(
                violations,
                all_satisfied,
                name,
                times_slice,
            ));
        }

        // Circle mode
        let result = self.evaluate_common(
            &times_slice,
            (target_ra, target_dec),
            &body_positions_slice,
            &observer_positions_slice,
            || self.final_violation_description(),
            || self.intermediate_violation_description(),
        );
        Ok(result)
    }

    fn in_constraint_batch(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> pyo3::PyResult<Array2<bool>> {
        use crate::utils::vector_math::radec_to_unit_vectors_batch;

        let (body_positions_slice, observer_positions_slice) = if let Some(indices) = time_indices {
            let body_filtered = self
                .body_positions(ephemeris)?
                .select(ndarray::Axis(0), indices);
            let obs_filtered = ephemeris
                .get_gcrs_positions()?
                .select(ndarray::Axis(0), indices);
            (body_filtered, obs_filtered)
        } else {
            let body_positions = self.body_positions(ephemeris)?;
            let observer_positions = ephemeris.get_gcrs_positions()?;
            (body_positions, observer_positions)
        };
        if target_ras.len() != target_decs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_ras and target_decs must have the same length",
            ));
        }

        if let Some(vertices) = &self.fov_polygon {
            let targets: Vec<_> = target_ras
                .iter()
                .zip(target_decs)
                .map(|(ra, dec)| (ra.to_radians(), dec.to_radians()))
                .collect();
            return Self::polygon_mask(
                &targets,
                &body_positions_slice,
                &observer_positions_slice,
                vertices,
                self.roll_rad,
            );
        }

        let targets = radec_to_unit_vectors_batch(target_ras, target_decs);
        self.circle_mask(
            &targets,
            &body_positions_slice,
            &observer_positions_slice,
            super::core::target_corrections_at(ephemeris, time_indices),
        )
    }

    fn direction_bounds(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        time_indices: Option<&[usize]>,
    ) -> pyo3::PyResult<Option<super::angular_mask::DirectionBounds>> {
        if self.fov_polygon.is_some() || ephemeris.target_corrections().is_some() {
            return Ok(None);
        }
        let mut body = self.body_positions(ephemeris)?;
        let mut observer = ephemeris.get_gcrs_positions()?;
        if let Some(indices) = time_indices {
            body = body.select(ndarray::Axis(0), indices);
            observer = observer.select(ndarray::Axis(0), indices);
        }
        Ok(Some(super::angular_mask::DirectionBounds {
            epochs: self.circle_bounds(&body, &observer),
            angle: super::angular_mask::Angle::Direction,
        }))
    }

    fn in_constraint_batch_unit_vectors(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_indices: Option<&[usize]>,
    ) -> pyo3::PyResult<Option<Array2<bool>>> {
        let (body_positions_slice, observer_positions_slice) = if let Some(indices) = time_indices {
            let body_filtered = self
                .body_positions(ephemeris)?
                .select(ndarray::Axis(0), indices);
            let obs_filtered = ephemeris
                .get_gcrs_positions()?
                .select(ndarray::Axis(0), indices);
            (body_filtered, obs_filtered)
        } else {
            let body_positions = self.body_positions(ephemeris)?;
            let observer_positions = ephemeris.get_gcrs_positions()?;
            (body_positions, observer_positions)
        };

        if target_unit_vectors.ncols() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_unit_vectors must have shape (N, 3)",
            ));
        }

        if let Some(vertices) = &self.fov_polygon {
            let targets: Vec<_> = target_unit_vectors
                .rows()
                .into_iter()
                .map(|r| fov_polygon::unit_to_radec(&[r[0], r[1], r[2]]))
                .collect();
            return Self::polygon_mask(
                &targets,
                &body_positions_slice,
                &observer_positions_slice,
                vertices,
                self.roll_rad,
            )
            .map(Some);
        }

        self.circle_mask(
            target_unit_vectors,
            &body_positions_slice,
            &observer_positions_slice,
            super::core::target_corrections_at(ephemeris, time_indices),
        )
        .map(Some)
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
    ) -> pyo3::PyResult<Array2<bool>> {
        let vertices = match &self.fov_polygon {
            Some(v) if roll_deg.is_fixed() || self.roll_rad.is_none() => v,
            _ => return self.in_constraint_batch(ephemeris, target_ras, target_decs, time_indices),
        };

        let entry = self.roll_geometry(ephemeris, time_indices)?;
        let targets: Vec<_> = target_ras
            .iter()
            .zip(target_decs)
            .map(|(ra, dec)| (ra.to_radians(), dec.to_radians()))
            .collect();
        Self::polygon_mask(
            &targets,
            &entry.body_positions,
            &entry.observer_positions,
            vertices,
            Some(roll_deg.degrees().to_radians()),
        )
    }

    /// When this evaluator uses a free-roll polygon (no fixed roll), the polygon
    /// orientation changes with roll, so the outer field-of-regard sweep must pass
    /// the same roll to every constraint at each step.  Returning `true` here opts
    /// this evaluator into that sweep.
    fn is_roll_dependent(&self) -> bool {
        self.fov_polygon.is_some() && self.roll_rad.is_none()
    }

    /// For the free-roll polygon case: check whether the body falls inside the polygon
    /// at the specific `roll_deg` coming from the outer sweep.  This ensures the body
    /// and solar-roll constraints are evaluated at the same roll angle simultaneously.
    fn field_of_regard_violated_at_roll(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_index: usize,
        roll_deg: f64,
    ) -> pyo3::PyResult<Vec<bool>> {
        let n_targets = target_unit_vectors.nrows();

        // Not free-roll polygon mode — fall back to the default (uses in_constraint_batch_unit_vectors).
        let vertices = match &self.fov_polygon {
            Some(v) if self.roll_rad.is_none() => v,
            _ => {
                if let Some(result) = self.in_constraint_batch_unit_vectors(
                    ephemeris,
                    target_unit_vectors,
                    Some(&[time_index]),
                )? {
                    return Ok((0..n_targets).map(|i| result[[i, 0]]).collect());
                }
                return Ok(vec![false; n_targets]);
            }
        };

        let entry = self.roll_geometry(ephemeris, Some(&[time_index]))?;
        let body_radec = Self::body_radec_at(&entry.body_positions, &entry.observer_positions, 0);

        let (sin_roll, cos_roll) = roll_deg.to_radians().sin_cos();
        let mut result = Vec::with_capacity(n_targets);
        for i in 0..n_targets {
            let ux = target_unit_vectors[[i, 0]];
            let uy = target_unit_vectors[[i, 1]];
            let uz = target_unit_vectors[[i, 2]];
            let (target_ra_rad, target_dec_rad) = fov_polygon::unit_to_radec(&[ux, uy, uz]);
            let violated = match body_radec {
                Some((body_ra, body_dec)) => fov_polygon::point_in_polygon_at_roll(
                    target_ra_rad,
                    target_dec_rad,
                    body_ra,
                    body_dec,
                    vertices,
                    sin_roll,
                    cos_roll,
                ),
                None => false,
            };
            result.push(violated);
        }
        Ok(result)
    }

    fn compute_named_values(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> pyo3::PyResult<std::collections::HashMap<String, Array2<f64>>> {
        // Only circle mode has a single natural scalar; polygon mode is roll-swept
        // and has no canonical angle to report.
        if self.fov_polygon.is_some() {
            return Ok(std::collections::HashMap::new());
        }

        let body_all = self.body_positions(ephemeris)?;
        let obs_all = ephemeris.get_gcrs_positions()?;
        let (body_positions_slice, observer_positions_slice) = if let Some(indices) = time_indices {
            (
                body_all.select(ndarray::Axis(0), indices),
                obs_all.select(ndarray::Axis(0), indices),
            )
        } else {
            (body_all, obs_all)
        };

        let angle_deg = super::core::compute_angle_deg_batch_on(
            ephemeris,
            time_indices,
            target_ras,
            target_decs,
            &body_positions_slice,
            &observer_positions_slice,
        );
        let mut values = std::collections::HashMap::new();
        values.insert("body_angle_deg".to_string(), angle_deg);
        Ok(values)
    }

    fn name(&self) -> String {
        self.format_name()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;
    use crate::constraints::test_support::TestEphemeris;
    use std::sync::atomic::Ordering;

    #[test]
    fn chunks_and_fixed_roll_groups_reuse_body_queries_but_refresh_on_interior_changes() {
        let mut eph = TestEphemeris::new(3);
        let evaluator = BodyProximityConfig {
            body: "Venus".to_owned(),
            min_angle: None,
            max_angle: None,
            fov_polygon: Some(vec![
                [-10.0, -10.0],
                [10.0, -10.0],
                [10.0, 10.0],
                [-10.0, 10.0],
            ]),
            roll_deg: None,
        }
        .to_evaluator();
        let ras = [0.0, 30.0];
        let decs = [0.0, 10.0];
        for cells in [&[(0, 0), (0, 1)][..], &[(1, 1), (1, 2)][..]] {
            evaluator
                .prepare_roll_sweep(&eph, &ras, &decs, None, cells)
                .unwrap();
        }
        for roll in [0.0, 45.0, 90.0] {
            evaluator
                .in_constraint_batch_at_roll(&eph, &ras, &decs, None, EvaluationRoll::Fixed(roll))
                .unwrap();
        }
        assert_eq!(eph.body_queries.load(Ordering::Relaxed), 1);
        eph.data.gcrs.as_mut().unwrap()[[1, 0]] += 1000.0;
        evaluator
            .in_constraint_batch_at_roll(&eph, &ras, &decs, None, EvaluationRoll::Fixed(0.0))
            .unwrap();
        assert_eq!(eph.body_queries.load(Ordering::Relaxed), 2);
        eph.data.times.as_mut().unwrap()[1] += chrono::Duration::milliseconds(1);
        evaluator
            .in_constraint_batch_at_roll(&eph, &ras, &decs, None, EvaluationRoll::Fixed(0.0))
            .unwrap();
        assert_eq!(eph.body_queries.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn cached_geometry_keeps_its_own_sample_and_body_data() {
        let mut eph = TestEphemeris::new(3);
        let evaluator = BodyProximityConfig {
            body: "Moon".to_owned(),
            min_angle: None,
            max_angle: None,
            fov_polygon: Some(vec![
                [-10.0, -10.0],
                [10.0, -10.0],
                [10.0, 10.0],
                [-10.0, 10.0],
            ]),
            roll_deg: None,
        }
        .to_evaluator();
        let leaf = evaluator
            .as_any()
            .downcast_ref::<BodyProximityEvaluator>()
            .unwrap();
        let first = leaf.roll_geometry(&eph, Some(&[1])).unwrap();
        eph.data.moon_gcrs.as_mut().unwrap()[[1, 1]] += 1000.0;
        let changed = leaf.roll_geometry(&eph, Some(&[1])).unwrap();
        assert!(!Arc::ptr_eq(&first, &changed));
        assert_ne!(first.body_positions[[0, 1]], changed.body_positions[[0, 1]]);
        let other = leaf.roll_geometry(&eph, Some(&[2])).unwrap();
        assert_eq!(first.time_indices.as_deref(), Some(&[1][..]));
        assert_eq!(other.time_indices.as_deref(), Some(&[2][..]));
        let directions = ndarray::arr2(&[[1.0, 0.0, 0.0]]);
        let at_sample = leaf
            .field_of_regard_violated_at_roll(&eph, &directions, 2, 0.0)
            .unwrap();
        let reference = leaf
            .in_constraint_batch_at_roll(
                &eph,
                &[0.0],
                &[0.0],
                Some(&[2]),
                EvaluationRoll::Sweep(0.0),
            )
            .unwrap();
        assert_eq!(at_sample, reference.column(0).to_vec());
    }
}
