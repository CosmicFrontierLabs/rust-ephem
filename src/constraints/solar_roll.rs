use super::core::EvaluationRoll;
/// Solar roll constraint implementation.
///
/// Violated when the spacecraft's actual roll deviates from the solar-optimal roll
/// (the roll that maximises solar illumination of the +Y body panel) by more than
/// `tolerance_deg` degrees.  The optimal roll is computed using the north-referenced
/// body frame convention shared with `boresight_rotate` in roll_range.rs.
use super::core::{track_violations, ConstraintConfig, ConstraintEvaluator, ConstraintResult};
use crate::ephemeris::ephemeris_common::EphemerisBase;
use crate::utils::vector_math::radec_to_unit_vectors_batch;
use ndarray::Array2;
use pyo3::PyResult;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub fn default_panel_normal() -> [f64; 3] {
    [0.0, 1.0, 0.0]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolarRollConfig {
    pub tolerance_deg: f64,
    #[serde(default)]
    pub roll_deg: Option<f64>,
    #[serde(default = "default_panel_normal")]
    pub panel_normal: [f64; 3],
}

impl ConstraintConfig for SolarRollConfig {
    fn to_evaluator(&self) -> Box<dyn ConstraintEvaluator> {
        Box::new(SolarRollEvaluator {
            tolerance_deg: self.tolerance_deg,
            roll_deg: self.roll_deg,
            panel_normal: self.panel_normal,
        })
    }
}

struct SolarRollEvaluator {
    tolerance_deg: f64,
    roll_deg: Option<f64>,
    panel_normal: [f64; 3],
}

const NEAR_ZERO: f64 = 1.0e-12;

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let n = norm3(v);
    if n <= NEAR_ZERO {
        None
    } else {
        Some([v[0] / n, v[1] / n, v[2] / n])
    }
}

#[inline]
fn radec_to_unit(ra_deg: f64, dec_deg: f64) -> [f64; 3] {
    let ra = ra_deg.to_radians();
    let dec = dec_deg.to_radians();
    let (sd, cd) = dec.sin_cos();
    let (sr, cr) = ra.sin_cos();
    [cd * cr, cd * sr, sd]
}

#[inline]
pub fn roll_is_unconstrained(
    target: &[f64; 3],
    sun_unit: &[f64; 3],
    panel_normal: [f64; 3],
) -> bool {
    // Roll is unconstrained when sun is along the boresight (target direction).
    // In that case the panel is edge-on to the sun regardless of roll angle.
    let sun_along_boresight = dot3(*sun_unit, *target).abs() > 1.0 - NEAR_ZERO;

    // Also unconstrained if panel normal has no Y/Z component in body frame
    // (perpendicular to the Y-Z plane, so roll can't change illumination).
    let panel_proj = (panel_normal[1] * panel_normal[1] + panel_normal[2] * panel_normal[2]).sqrt();

    sun_along_boresight || panel_proj <= NEAR_ZERO
}

/// Roll-zero axes of the north-referenced body frame for boresight `x_axis`:
/// `(y, z)` with `z` celestial north projected perpendicular to the boresight
/// and `y = z x boresight`. At spacecraft roll `theta` (CCW about the
/// boresight) body +Y is `y cos(theta) + z sin(theta)`.
pub fn north_referenced_axes(x_axis: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let z_ref = [0.0_f64, 0.0, 1.0];

    let zref_dot_x = dot3(x_axis, z_ref);
    let z_raw = [
        z_ref[0] - zref_dot_x * x_axis[0],
        z_ref[1] - zref_dot_x * x_axis[1],
        z_ref[2] - zref_dot_x * x_axis[2],
    ];

    let z_axis = normalize3(z_raw).unwrap_or_else(|| {
        // Boresight near the celestial pole — pick a stable orthogonal fallback.
        let fallback: [f64; 3] = if x_axis[2].abs() < 0.9 {
            [0.0, 0.0, 1.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let d = dot3(x_axis, fallback);
        let raw = [
            fallback[0] - d * x_axis[0],
            fallback[1] - d * x_axis[1],
            fallback[2] - d * x_axis[2],
        ];
        normalize3(raw).unwrap_or([0.0, 1.0, 0.0])
    });

    let y_raw = cross3(z_axis, x_axis);
    let y_axis = normalize3(y_raw).unwrap_or([0.0, 1.0, 0.0]);
    let z_axis = cross3(x_axis, y_axis); // recomputed for strict orthonormality
    (y_axis, z_axis)
}

/// Compute the north-referenced spacecraft roll (degrees, CCW positive) that maximises
/// solar illumination of the panel with the given body-frame normal.
///
/// North-referenced body frame (same convention as `boresight_rotate` in roll_range.rs):
///   x = boresight (target direction)
///   z = celestial north projected onto the plane perpendicular to x
///   y = z × x  (recomputed for orthonormality)
///
/// At roll θ the body Y-axis is:  y_ref·cos(θ) + z_ref·sin(θ)
/// For panel normal n = [nx, ny, nz] (body frame, x = boresight), the panel
/// illumination is maximised at:
///   θ_opt = atan2(sun_z, sun_y) - atan2(nz, ny)
/// The +Y default (ny=1, nz=0) recovers the original formula.
pub fn solar_optimal_roll_deg(
    target: &[f64; 3],
    sun_unit: &[f64; 3],
    panel_normal: [f64; 3],
) -> f64 {
    // Shift by the angle of the panel normal in the body Y-Z plane.
    let panel_angle = f64::atan2(panel_normal[2], panel_normal[1]);
    optimal_roll_from_axes(north_referenced_axes(*target), sun_unit, panel_angle)
}

/// `solar_optimal_roll_deg` from the boresight's roll-zero axes and the angle
/// of the panel normal in the body Y-Z plane. Both are the same for every
/// epoch of one target, so a grid computes them once per row.
#[inline]
fn optimal_roll_from_axes(
    (y_axis, z_axis): ([f64; 3], [f64; 3]),
    sun_unit: &[f64; 3],
    panel_angle: f64,
) -> f64 {
    let sun_y = dot3(*sun_unit, y_axis);
    let sun_z = dot3(*sun_unit, z_axis);
    (f64::atan2(sun_z, sun_y) - panel_angle).to_degrees()
}

/// The nominal spacecraft roll (degrees) for a boresight and the vector from
/// the observer to the Sun: body +Y toward the Sun, the solar-optimal roll of
/// a +Y panel.
pub fn nominal_roll_deg(boresight: [f64; 3], sun: [f64; 3]) -> f64 {
    let scale = 1.0 / norm3(sun);
    let sun_unit = [sun[0] * scale, sun[1] * scale, sun[2] * scale];
    solar_optimal_roll_deg(&boresight, &sun_unit, default_panel_normal())
}

/// Spacecraft rolls from offsets measured from the nominal roll: element `i`
/// points at (`ras[i]`, `decs[i]`) at ephemeris row `rows[i]`, and
/// `offsets[i]` degrees from its nominal roll (`nominal_roll_deg`). An element
/// without an offset has no roll.
pub fn rolls_from_nominal(
    ephemeris: &dyn EphemerisBase,
    ras: &[f64],
    decs: &[f64],
    rows: &[usize],
    offsets: &[Option<f64>],
) -> PyResult<Vec<Option<f64>>> {
    let missing = |what: &str| {
        pyo3::exceptions::PyValueError::new_err(format!("No {what} positions available"))
    };
    let data = ephemeris.data();
    let observer = data.gcrs.as_ref().ok_or_else(|| missing("GCRS"))?;
    let sun = data.sun_gcrs.as_ref().ok_or_else(|| missing("Sun"))?;
    Ok(offsets
        .iter()
        .enumerate()
        .map(|(i, offset)| {
            offset.map(|offset| {
                let row = rows[i];
                let to_sun: [f64; 3] = std::array::from_fn(|k| sun[[row, k]] - observer[[row, k]]);
                let boresight = crate::utils::vector_math::radec_to_unit_vector(ras[i], decs[i]);
                nominal_roll_deg(boresight, to_sun) + offset
            })
        })
        .collect())
}

/// Shortest angular arc between two roll angles (result in [0, 180]).
#[inline]
pub fn circular_diff_deg(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(360.0);
    180.0 - (d - 180.0).abs()
}

impl SolarRollEvaluator {
    fn sun_units(
        ephemeris: &dyn EphemerisBase,
        indices: Option<&[usize]>,
    ) -> PyResult<Vec<[f64; 3]>> {
        let sun = ephemeris.get_sun_positions()?;
        let obs = ephemeris.get_gcrs_positions()?;
        let unit = |i: usize| {
            let v = std::array::from_fn(|j| sun[[i, j]] - obs[[i, j]]);
            let n = norm3(v);
            if n < NEAR_ZERO {
                [1.0, 0.0, 0.0]
            } else {
                v.map(|x| x / n)
            }
        };
        Ok(match indices {
            Some(rows) => rows.iter().copied().map(unit).collect(),
            None => (0..sun.nrows()).map(unit).collect(),
        })
    }

    fn violates_roll(&self, target: &[f64; 3], sun: &[f64; 3], roll: f64) -> bool {
        !roll_is_unconstrained(target, sun, self.panel_normal)
            && circular_diff_deg(roll, solar_optimal_roll_deg(target, sun, self.panel_normal))
                > self.tolerance_deg
    }

    fn fixed_roll_mask(
        &self,
        ephemeris: &dyn EphemerisBase,
        ras: &[f64],
        decs: &[f64],
        indices: Option<&[usize]>,
        roll: f64,
    ) -> PyResult<Array2<bool>> {
        let suns = Self::sun_units(ephemeris, indices)?;
        let targets: Vec<_> = ras
            .iter()
            .zip(decs)
            .map(|(&ra, &dec)| radec_to_unit(ra, dec))
            .collect();
        let shape = (targets.len(), suns.len());
        let exact = |i: usize, t: usize| self.violates_roll(&targets[i], &suns[t], roll);
        if roll.abs() <= 360.0
            && (0.0..=180.0).contains(&self.tolerance_deg)
            && self.panel_normal.iter().all(|v| v.is_finite())
        {
            let [_, ny, nz] = self.panel_normal;
            if (ny * ny + nz * nz).sqrt() <= NEAR_ZERO || self.tolerance_deg == 180.0 {
                return Ok(Array2::from_elem(shape, false));
            }
            // The allowed Sun projection is a wedge in the target's Y-Z plane.
            // Its two edges are great circles. The exact test handles ties
            // and a Sun along the boresight, whose projections are near zero.
            let center = roll.to_radians() + nz.atan2(ny);
            let half = self.tolerance_deg.to_radians();
            let (ls, lc) = (center - half).sin_cos();
            let (rs, rc) = (center + half).sin_cos();
            let mut planes = Array2::zeros((shape.0, 6));
            for (i, &x) in targets.iter().enumerate() {
                let (y, z) = north_referenced_axes(x);
                for k in 0..3 {
                    planes[[i, k]] = ls * y[k] - lc * z[k];
                    planes[[i, k + 3]] = rc * z[k] - rs * y[k];
                }
            }
            if let Some(result) = super::angular_mask::angle_mask(
                &planes,
                shape.1,
                |t| (suns[t], 0.0, None),
                super::angular_mask::Angle::RollWedge {
                    wide: self.tolerance_deg > 90.0,
                },
                Some(&exact),
                super::gpu::TRIG_MIN_PAIRS,
            )? {
                return Ok(result);
            }
        }
        Ok(Array2::from_shape_fn(shape, |(i, t)| exact(i, t)))
    }

    fn name_str(&self) -> String {
        format!("SolarRollConstraint(tolerance={:.1}°)", self.tolerance_deg)
    }
}

impl ConstraintEvaluator for SolarRollEvaluator {
    fn mask_diagonal(
        &self,
        ephemeris: &dyn EphemerisBase,
        ras: &[f64],
        decs: &[f64],
        indices: Option<&[usize]>,
        rolls: Option<&[Option<f64>]>,
    ) -> PyResult<Option<Vec<bool>>> {
        let rows = super::diagonal::time_indices(ephemeris, ras, decs, indices)?;
        let suns = Self::sun_units(ephemeris, None)?;
        Ok(Some(super::diagonal::each_element(rows.len(), |i| {
            rolls
                .and_then(|r| r[i])
                .or(self.roll_deg)
                .is_some_and(|roll| {
                    self.violates_roll(&radec_to_unit(ras[i], decs[i]), &suns[rows[i]], roll)
                })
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

    fn prepare_roll_sweep<'a>(
        &'a self,
        ephemeris: &'a dyn EphemerisBase,
        target_ras: &'a [f64],
        target_decs: &'a [f64],
        time_indices: Option<&'a [usize]>,
        cells: &[super::roll_sweep::RollCell],
    ) -> PyResult<Option<super::roll_sweep::PreparedRollEvaluator<'a>>> {
        if self.roll_deg.is_some() {
            return Ok(None);
        }
        let sun_units = Self::sun_units(ephemeris, time_indices)?;
        let n_times = sun_units.len();
        let targets: Vec<_> = target_ras
            .iter()
            .zip(target_decs)
            .map(|(&ra, &dec)| radec_to_unit(ra, dec))
            .collect();
        let mut optimal = super::roll_sweep::PreparedGrid::new(n_times, cells, None);
        for &(i, j) in cells {
            if !roll_is_unconstrained(&targets[i], &sun_units[j], self.panel_normal) {
                optimal[(i, j)] = Some(solar_optimal_roll_deg(
                    &targets[i],
                    &sun_units[j],
                    self.panel_normal,
                ));
            }
        }
        Ok(Some(super::roll_sweep::PreparedRollEvaluator::new(
            move |cells, roll| {
                Ok(cells
                    .iter()
                    .map(|&(i, j)| {
                        optimal[(i, j)]
                            .is_some_and(|opt| circular_diff_deg(roll, opt) > self.tolerance_deg)
                    })
                    .collect())
            },
        )))
    }

    fn evaluate(
        &self,
        ephemeris: &dyn EphemerisBase,
        target_ra: f64,
        target_dec: f64,
        time_indices: Option<&[usize]>,
    ) -> PyResult<ConstraintResult> {
        let times = ephemeris.get_times()?;
        let times_filtered: Vec<_> = if let Some(idx) = time_indices {
            idx.iter().map(|&i| times[i]).collect()
        } else {
            times.to_vec()
        };

        let Some(roll) = self.roll_deg else {
            // No roll provided — constraint is not applicable; report always satisfied.
            return Ok(ConstraintResult::new(
                vec![],
                true,
                self.name_str(),
                times_filtered,
            ));
        };

        let target = radec_to_unit(target_ra, target_dec);

        // Pre-compute sun unit vectors with correct ephemeris index mapping.
        let sun = ephemeris.get_sun_positions()?;
        let obs = ephemeris.get_gcrs_positions()?;
        let sun_units: Vec<[f64; 3]> = (0..times_filtered.len())
            .map(|i| {
                let idx = time_indices.map_or(i, |indices| indices[i]);
                let v = [
                    sun[[idx, 0]] - obs[[idx, 0]],
                    sun[[idx, 1]] - obs[[idx, 1]],
                    sun[[idx, 2]] - obs[[idx, 2]],
                ];
                let n = norm3(v);
                if n < NEAR_ZERO {
                    [1.0, 0.0, 0.0]
                } else {
                    [v[0] / n, v[1] / n, v[2] / n]
                }
            })
            .collect();

        let violations = track_violations(
            &times_filtered,
            |i| {
                if roll_is_unconstrained(&target, &sun_units[i], self.panel_normal) {
                    return (false, 0.0);
                }
                let opt = solar_optimal_roll_deg(&target, &sun_units[i], self.panel_normal);
                let diff = circular_diff_deg(roll, opt);
                let violated = diff > self.tolerance_deg;
                (
                    violated,
                    if violated {
                        diff - self.tolerance_deg
                    } else {
                        0.0
                    },
                )
            },
            |i, violated| {
                if !violated {
                    return "".to_string();
                }
                let opt = solar_optimal_roll_deg(&target, &sun_units[i], self.panel_normal);
                let diff = circular_diff_deg(roll, opt);
                format!(
                    "Roll {:.1}° deviates {:.1}° from solar-optimal {:.1}° (tolerance {:.1}°)",
                    roll, diff, opt, self.tolerance_deg
                )
            },
        );

        let all_satisfied = violations.is_empty();
        Ok(ConstraintResult::new(
            violations,
            all_satisfied,
            self.name_str(),
            times_filtered,
        ))
    }

    fn in_constraint_batch(
        &self,
        ephemeris: &dyn EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<Array2<bool>> {
        if let Some(roll) = self.roll_deg {
            return self.fixed_roll_mask(ephemeris, target_ras, target_decs, time_indices, roll);
        }
        let times =
            time_indices.map_or_else(|| ephemeris.get_times().map(|v| v.len()), |v| Ok(v.len()))?;
        Ok(Array2::from_elem((target_ras.len(), times), false))
    }

    fn in_constraint_batch_unit_vectors(
        &self,
        _ephemeris: &dyn EphemerisBase,
        _target_unit_vectors: &Array2<f64>,
        _time_indices: Option<&[usize]>,
    ) -> PyResult<Option<Array2<bool>>> {
        Ok(None)
    }

    /// Evaluate a supplied roll without rebuilding the evaluator. Sweep candidates
    /// preserve a configured roll; explicit fixed rolls override it.
    fn in_constraint_batch_at_roll(
        &self,
        ephemeris: &dyn EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        roll_deg: EvaluationRoll,
    ) -> PyResult<Array2<bool>> {
        if self.roll_deg.is_some() && !roll_deg.is_fixed() {
            // A sweep candidate leaves the configured roll in force.
            return self.in_constraint_batch(ephemeris, target_ras, target_decs, time_indices);
        }
        self.fixed_roll_mask(
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            roll_deg.degrees(),
        )
    }

    /// Whether a (target, time) pair is violated at *every* sampled roll over [0°, 360°)
    /// is fully determined by the optimal roll — independent of the candidate roll.
    /// The default trait implementation re-runs `in_constraint_batch_at_roll` `n_roll_samples`
    /// times (recomputing every optimal roll from scratch on each pass); here we compute
    /// the optimum once per cell and reduce the per-cell test to a single mod operation.
    fn in_constraint_batch_constrained_at_every_roll(
        &self,
        ephemeris: &dyn EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        n_roll_samples: usize,
    ) -> PyResult<Array2<bool>> {
        if self.roll_deg.is_some() {
            // Fixed roll: roll-independent — the trait default already returns
            // `in_constraint_batch` directly for non-roll-dependent leaves.
            return self.in_constraint_batch(ephemeris, target_ras, target_decs, time_indices);
        }

        let (times_filtered,) = extract_time_data!(ephemeris, time_indices);
        let n_targets = target_ras.len();
        let n_times = times_filtered.len();
        let mut result = Array2::<bool>::from_elem((n_targets, n_times), false);

        if n_targets == 0 || n_times == 0 || n_roll_samples == 0 {
            return Ok(result);
        }

        let sun = ephemeris.get_sun_positions()?;
        let obs = ephemeris.get_gcrs_positions()?;
        let step = 360.0 / n_roll_samples as f64;

        for j in 0..n_targets {
            let target = radec_to_unit(target_ras[j], target_decs[j]);
            for i in 0..n_times {
                let source_i = time_indices.map_or(i, |indices| indices[i]);
                let v = [
                    sun[[source_i, 0]] - obs[[source_i, 0]],
                    sun[[source_i, 1]] - obs[[source_i, 1]],
                    sun[[source_i, 2]] - obs[[source_i, 2]],
                ];
                let n = norm3(v);
                let sun_unit = if n < NEAR_ZERO {
                    [1.0, 0.0, 0.0]
                } else {
                    [v[0] / n, v[1] / n, v[2] / n]
                };
                if roll_is_unconstrained(&target, &sun_unit, self.panel_normal) {
                    continue;
                }
                let opt = solar_optimal_roll_deg(&target, &sun_unit, self.panel_normal);
                let phase = opt.rem_euclid(step);
                let min_dist = phase.min(step - phase);
                if min_dist > self.tolerance_deg {
                    result[[j, i]] = true;
                }
            }
        }

        Ok(result)
    }

    /// Same optimisation as `in_constraint_batch_constrained_at_every_roll` for the
    /// FoR sweep path: compute the optimal roll once per target and reduce the
    /// per-roll test to a constant-time modular comparison.
    fn field_of_regard_violated_batch(
        &self,
        ephemeris: &dyn EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_index: usize,
        n_roll_samples: usize,
    ) -> PyResult<Vec<bool>> {
        if self.roll_deg.is_some() {
            // Fixed roll: result is identical at every candidate roll, so a single
            // evaluation suffices — matches the default fast path for roll-independent
            // constraints.
            return self.field_of_regard_violated_at_roll(
                ephemeris,
                target_unit_vectors,
                time_index,
                0.0,
            );
        }

        let n_targets = target_unit_vectors.nrows();
        if n_targets == 0 || n_roll_samples == 0 {
            return Ok(vec![false; n_targets]);
        }

        let sun = ephemeris.get_sun_positions()?;
        let obs = ephemeris.get_gcrs_positions()?;
        let v = [
            sun[[time_index, 0]] - obs[[time_index, 0]],
            sun[[time_index, 1]] - obs[[time_index, 1]],
            sun[[time_index, 2]] - obs[[time_index, 2]],
        ];
        let n = norm3(v);
        let sun_unit = if n < NEAR_ZERO {
            [1.0, 0.0, 0.0]
        } else {
            [v[0] / n, v[1] / n, v[2] / n]
        };

        let step = 360.0 / n_roll_samples as f64;
        let mut result = vec![false; n_targets];
        for i in 0..n_targets {
            let target = [
                target_unit_vectors[[i, 0]],
                target_unit_vectors[[i, 1]],
                target_unit_vectors[[i, 2]],
            ];
            if roll_is_unconstrained(&target, &sun_unit, self.panel_normal) {
                continue;
            }
            let opt = solar_optimal_roll_deg(&target, &sun_unit, self.panel_normal);
            let phase = opt.rem_euclid(step);
            let min_dist = phase.min(step - phase);
            if min_dist > self.tolerance_deg {
                result[i] = true;
            }
        }
        Ok(result)
    }

    /// When no fixed roll is configured the constraint participates in the
    /// field-of-regard roll sweep: each candidate roll angle is checked for
    /// solar compliance, so only solar-valid rolls contribute accessible sky.
    fn is_roll_dependent(&self) -> bool {
        self.roll_deg.is_none()
    }

    /// For the free-roll case: violated when the sweep candidate `roll_deg` is
    /// outside the solar-tolerance band for the given target direction.
    /// For the fixed-roll case: fall through to the default (calls `in_constraint_batch`).
    fn field_of_regard_violated_at_roll(
        &self,
        ephemeris: &dyn EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_index: usize,
        roll_deg: f64,
    ) -> PyResult<Vec<bool>> {
        if self.roll_deg.is_some() {
            // Fixed roll — the default implementation calls in_constraint_batch,
            // which already uses self.roll_deg.
            let n_targets = target_unit_vectors.nrows();
            let result = self.in_constraint_batch(
                ephemeris,
                &(0..n_targets)
                    .map(|i| {
                        target_unit_vectors[[i, 1]]
                            .atan2(target_unit_vectors[[i, 0]])
                            .to_degrees()
                            .rem_euclid(360.0)
                    })
                    .collect::<Vec<_>>(),
                &(0..n_targets)
                    .map(|i| {
                        target_unit_vectors[[i, 2]]
                            .clamp(-1.0, 1.0)
                            .asin()
                            .to_degrees()
                    })
                    .collect::<Vec<_>>(),
                Some(&[time_index]),
            )?;
            return Ok((0..n_targets).map(|i| result[[i, 0]]).collect());
        }

        // Free-roll: check whether this sweep roll is within solar tolerance for each target.
        let sun = ephemeris.get_sun_positions()?;
        let obs = ephemeris.get_gcrs_positions()?;
        let v = [
            sun[[time_index, 0]] - obs[[time_index, 0]],
            sun[[time_index, 1]] - obs[[time_index, 1]],
            sun[[time_index, 2]] - obs[[time_index, 2]],
        ];
        let n = norm3(v);
        let sun_unit = if n < NEAR_ZERO {
            [1.0, 0.0, 0.0]
        } else {
            [v[0] / n, v[1] / n, v[2] / n]
        };

        // Check each target individually since roll_is_unconstrained depends on target direction
        let n_targets = target_unit_vectors.nrows();
        let mut result = Vec::with_capacity(n_targets);
        for i in 0..n_targets {
            let target = [
                target_unit_vectors[[i, 0]],
                target_unit_vectors[[i, 1]],
                target_unit_vectors[[i, 2]],
            ];
            if roll_is_unconstrained(&target, &sun_unit, self.panel_normal) {
                result.push(false);
            } else {
                let opt = solar_optimal_roll_deg(&target, &sun_unit, self.panel_normal);
                result.push(circular_diff_deg(roll_deg, opt) > self.tolerance_deg);
            }
        }
        Ok(result)
    }

    fn compute_named_values(
        &self,
        ephemeris: &dyn EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<HashMap<String, Array2<f64>>> {
        let (times_filtered,) = extract_time_data!(ephemeris, time_indices);
        let n_targets = target_ras.len();
        let n_times = times_filtered.len();

        let sun = ephemeris.get_sun_positions()?;
        let obs = ephemeris.get_gcrs_positions()?;
        let sun_units: Vec<[f64; 3]> = (0..n_times)
            .map(|i| {
                let idx = time_indices.map_or(i, |indices| indices[i]);
                let v = [
                    sun[[idx, 0]] - obs[[idx, 0]],
                    sun[[idx, 1]] - obs[[idx, 1]],
                    sun[[idx, 2]] - obs[[idx, 2]],
                ];
                let n = norm3(v);
                if n < NEAR_ZERO {
                    [1.0, 0.0, 0.0]
                } else {
                    [v[0] / n, v[1] / n, v[2] / n]
                }
            })
            .collect();

        let target_vectors = radec_to_unit_vectors_batch(target_ras, target_decs);
        let panel_angle = f64::atan2(self.panel_normal[2], self.panel_normal[1]);
        let solar_optimal_roll_deg_arr = super::core::value_grid(n_targets, n_times, |j, row| {
            let axes = north_referenced_axes([
                target_vectors[[j, 0]],
                target_vectors[[j, 1]],
                target_vectors[[j, 2]],
            ]);
            for (cell, sun_unit) in row.iter_mut().zip(&sun_units) {
                *cell = optimal_roll_from_axes(axes, sun_unit, panel_angle);
            }
        });

        let mut values = HashMap::new();
        values.insert(
            "solar_optimal_roll_deg".to_string(),
            solar_optimal_roll_deg_arr,
        );
        Ok(values)
    }

    fn name(&self) -> String {
        self.name_str()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Boresight along GCRS +X gives a clean reference frame:
    //   x_axis = [1, 0, 0]
    //   z_ref  = [0, 0, 1]  → z_raw = [0, 0, 1] (z_ref fully perpendicular to x)
    //   z_axis = [0, 0, 1]
    //   y_raw  = z × x = [0, 1, 0]
    //   y_axis = [0, 1, 0]
    // So sun_y = sun·ŷ and sun_z = sun·ẑ are just the sun's Y and Z GCRS components.
    const X_BORESIGHT: [f64; 3] = [1.0, 0.0, 0.0];

    fn approx_eq(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-8
    }

    // --- solar_optimal_roll_deg ---

    #[test]
    fn test_optimal_roll_default_panel_sun_along_y() {
        // Sun on +Y, panel normal +Y → sun is already on the panel → optimal roll = 0°
        let opt = solar_optimal_roll_deg(&X_BORESIGHT, &[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]);
        assert!(approx_eq(opt, 0.0), "expected 0°, got {opt}");
    }

    #[test]
    fn test_optimal_roll_default_panel_sun_along_z() {
        // Sun on +Z, panel normal +Y → need 90° roll to face the sun
        let opt = solar_optimal_roll_deg(&X_BORESIGHT, &[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]);
        assert!(approx_eq(opt, 90.0), "expected 90°, got {opt}");
    }

    #[test]
    fn test_optimal_roll_default_panel_sun_along_neg_y() {
        // Sun on -Y, panel normal +Y → need ±180° roll
        let opt = solar_optimal_roll_deg(&X_BORESIGHT, &[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]);
        assert!(approx_eq(opt.abs(), 180.0), "expected ±180°, got {opt}");
    }

    #[test]
    fn test_optimal_roll_panel_z_sun_along_z() {
        // Sun on +Z, panel normal +Z → no roll needed, optimal = 0°
        let opt = solar_optimal_roll_deg(&X_BORESIGHT, &[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]);
        assert!(approx_eq(opt, 0.0), "expected 0°, got {opt}");
    }

    #[test]
    fn test_optimal_roll_panel_z_sun_along_y() {
        // Sun on +Y, panel normal +Z → optimal is -90° (panel must roll -90° to face +Y)
        let opt = solar_optimal_roll_deg(&X_BORESIGHT, &[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
        assert!(approx_eq(opt, -90.0), "expected -90°, got {opt}");
    }

    #[test]
    fn test_optimal_roll_panel_45deg_sun_along_z() {
        // Panel tilted 45° from +Y toward +Z, sun on +Z → need 45° roll
        let c = 45.0_f64.to_radians().cos();
        let s = 45.0_f64.to_radians().sin();
        let opt = solar_optimal_roll_deg(&X_BORESIGHT, &[0.0, 0.0, 1.0], [0.0, c, s]);
        assert!(approx_eq(opt, 45.0), "expected 45°, got {opt}");
    }

    #[test]
    fn test_panel_normal_shift_is_90deg() {
        // Rotating the panel 90° in the Y-Z plane shifts the optimal roll by exactly -90°
        // for any sun direction in the Y-Z plane.
        let sun = [0.0, 1.0_f64 / 2.0_f64.sqrt(), 1.0_f64 / 2.0_f64.sqrt()];
        let opt_y = solar_optimal_roll_deg(&X_BORESIGHT, &sun, [0.0, 1.0, 0.0]);
        let opt_z = solar_optimal_roll_deg(&X_BORESIGHT, &sun, [0.0, 0.0, 1.0]);
        // +Z panel needs 90° less roll than +Y panel to face the same sun direction.
        assert!(
            approx_eq(opt_y - opt_z, 90.0),
            "expected 90° shift, got {opt_y} - {opt_z} = {}",
            opt_y - opt_z
        );
    }

    #[test]
    fn test_panel_x_component_ignored() {
        // The X component of the panel normal (along boresight) does not affect the result.
        let sun = [0.0, 0.0, 1.0];
        let opt_no_x = solar_optimal_roll_deg(&X_BORESIGHT, &sun, [0.0, 1.0, 0.0]);
        let opt_with_x = solar_optimal_roll_deg(&X_BORESIGHT, &sun, [5.0, 1.0, 0.0]);
        assert!(
            approx_eq(opt_no_x, opt_with_x),
            "X component changed result: {opt_no_x} vs {opt_with_x}"
        );
    }

    // --- circular_diff_deg ---

    #[test]
    fn test_circular_diff_identical() {
        assert!(approx_eq(circular_diff_deg(45.0, 45.0), 0.0));
    }

    #[test]
    fn test_circular_diff_antipodal() {
        assert!(approx_eq(circular_diff_deg(0.0, 180.0), 180.0));
        assert!(approx_eq(circular_diff_deg(180.0, 0.0), 180.0));
    }

    #[test]
    fn test_circular_diff_wraparound() {
        // 350° and 10° differ by 20° across the 0/360 boundary.
        assert!(approx_eq(circular_diff_deg(350.0, 10.0), 20.0));
        assert!(approx_eq(circular_diff_deg(10.0, 350.0), 20.0));
    }

    #[test]
    fn test_circular_diff_symmetric() {
        let a = 270.0_f64;
        let b = 90.0_f64;
        assert!(approx_eq(circular_diff_deg(a, b), circular_diff_deg(b, a)));
    }
}
