use super::roll_convention::coordinated_roll_ccw_deg;
use crate::constraints::core::{
    track_violations, BatchWithCauses, ConstraintEvaluator, ConstraintResult, EvaluationRoll,
};
use crate::constraints::diagonal::{self, DiagonalEvaluation};
use crate::constraints::elementwise::evaluate_elements;
use crate::constraints::solar_roll::north_referenced_axes;
use crate::ephemeris::ephemeris_common::EphemerisBase;
use crate::utils::vector_math::{dot_product, radec_to_unit_vector, unit_vectors_to_radec_batch};
use ndarray::Array2;
use pyo3::PyResult;
use std::collections::HashMap;

/// Threshold below which a vector norm or angle (in degrees) is treated as zero.
const NEAR_ZERO: f64 = 1.0e-12;

#[derive(Debug, Clone, Copy)]
pub(super) enum RollReference {
    Sun,
    North,
}

pub(super) struct BoresightOffsetEvaluator {
    pub(super) constraint: Box<dyn ConstraintEvaluator>,
    /// Fixed instrument mounting roll about the boresight +X axis, or `None` for a
    /// free roll mounted at 0°. See `roll_free`.
    pub(super) roll_deg: Option<f64>,
    /// Spacecraft roll is free (to be swept), with `roll_deg` retained as the
    /// instrument's mounting angle that every swept candidate is added to.
    pub(super) roll_free: bool,
    pub(super) pitch_deg: f64,
    pub(super) yaw_deg: f64,
    /// Rotation about the final line of sight, positive from +Y to +Z.
    pub(super) twist_deg: f64,
    pub(super) fixed_target_roll: Option<f64>,
    pub(super) roll_clockwise: bool,
    pub(super) roll_reference: RollReference,
}

#[derive(Clone, Copy)]
struct RotationParams {
    sr: f64,
    cr: f64,
    local_x: f64,
    local_y: f64,
    local_z: f64,
    sy: f64,
    cy: f64,
}

struct OffsetFrame {
    sight: [f64; 3],
    side: [f64; 3],
}

impl OffsetFrame {
    fn roll_deg(&self, twist_deg: f64) -> f64 {
        let (east, north) = north_referenced_axes(self.sight);
        let roll = dot_product(&self.side, &north).atan2(dot_product(&self.side, &east));
        (roll.to_degrees() + twist_deg).rem_euclid(360.0)
    }
}

struct RotatedTargets {
    ras: Vec<f64>,
    decs: Vec<f64>,
    rolls: Option<Vec<Option<f64>>>,
}

// North-referenced attitudes are constant across a row. Sun-referenced
// attitudes can change in every column. Assemble the same blocks for masks,
// cause tags and continuous values so all three use the same local roll.
trait GridOutput {
    fn empty(shape: (usize, usize)) -> Self;
    fn place(&mut self, shape: (usize, usize), row: usize, col: usize, block: Self);
}

impl<T: Clone + Default> GridOutput for Array2<T> {
    fn empty(shape: (usize, usize)) -> Self {
        Array2::default(shape)
    }

    fn place(&mut self, _shape: (usize, usize), row: usize, col: usize, block: Self) {
        self.slice_mut(ndarray::s![
            row..row + block.nrows(),
            col..col + block.ncols()
        ])
        .assign(&block);
    }
}

impl<T: Clone + Default> GridOutput for HashMap<String, Array2<T>> {
    fn empty(_: (usize, usize)) -> Self {
        HashMap::new()
    }

    fn place(&mut self, shape: (usize, usize), row: usize, col: usize, block: Self) {
        for (key, values) in block {
            self.entry(key)
                .or_insert_with(|| Array2::default(shape))
                .place(shape, row, col, values);
        }
    }
}

impl GridOutput for BatchWithCauses {
    fn empty(shape: (usize, usize)) -> Self {
        Self {
            violated: Array2::default(shape),
            named: HashMap::new(),
        }
    }

    fn place(&mut self, shape: (usize, usize), row: usize, col: usize, block: Self) {
        self.violated.place(shape, row, col, block.violated);
        self.named.place(shape, row, col, block.named);
    }
}

impl BoresightOffsetEvaluator {
    fn rotation_params(&self) -> RotationParams {
        self.rotation_params_with_roll(self.roll_deg.unwrap_or(0.0))
    }

    /// Build rotation params for a specific roll angle (degrees), using the
    /// configured clockwise convention but overriding the stored roll_deg.
    fn rotation_params_with_roll(&self, roll_deg: f64) -> RotationParams {
        let signed_roll = if self.roll_clockwise {
            -roll_deg
        } else {
            roll_deg
        };
        self.rotation_params_from_signed_roll(signed_roll)
    }

    /// Build rotation params from a roll angle already expressed in the
    /// physical (`roll_clockwise = false`) sign convention, bypassing this
    /// node's own clockwise flip. See `rotation_params_at_candidate_roll`.
    fn rotation_params_from_signed_roll(&self, signed_roll: f64) -> RotationParams {
        let (sr, cr) = signed_roll.to_radians().sin_cos();

        // Apply yaw then pitch in the rolled local frame (same sign convention
        // as existing Euler usage in this codebase).
        let (sp, cp) = self.pitch_deg.to_radians().sin_cos();
        let (sy, cy) = self.yaw_deg.to_radians().sin_cos();

        RotationParams {
            sr,
            cr,
            local_x: cp * cy,
            local_y: cp * sy,
            local_z: -sp,
            sy,
            cy,
        }
    }

    /// True when this node's own boresight offset leaves the spacecraft roll free,
    /// i.e. there is a pitch/yaw offset for a roll to act on and the roll is not
    /// pinned. Does not consider the inner constraint; see `is_roll_dependent` for
    /// the whole-subtree question.
    fn own_roll_is_free(&self) -> bool {
        (self.roll_free || self.roll_deg.is_none())
            && !(self.pitch_deg.abs() <= NEAR_ZERO && self.yaw_deg.abs() <= NEAR_ZERO)
    }

    /// Rotation params for a swept candidate spacecraft roll.
    ///
    /// Sibling instruments share a spacecraft roll. Nested instruments use
    /// their parent frame’s local roll. Both use one fixed physical sign
    /// convention (the same one `roll_clockwise = false` uses) regardless of any
    /// individual node's own convention. Only this node's own mounting angle
    /// (`roll_deg`) is converted through its own `roll_clockwise` sign before the
    /// candidate is added. Applying the candidate's sign flip per-node instead
    /// (as a naive `rotation_params_with_roll(roll_deg + candidate)` would) shifts
    /// the relative orientation between a CW- and a CCW-convention node by twice
    /// the candidate roll, which defeats the "coordinated spacecraft roll" this
    /// sweep exists to model — a tree holding several offsets must keep their
    /// relative mounting angles fixed as the spacecraft rolls.
    fn rotation_params_at_candidate_roll(&self, candidate_roll_deg: f64) -> RotationParams {
        let composed = coordinated_roll_ccw_deg(
            self.roll_deg.unwrap_or(0.0),
            self.roll_clockwise,
            candidate_roll_deg,
        );
        self.rotation_params_from_signed_roll(composed)
    }

    // Explicit rolls override a leaf's configured roll. Sweep candidates
    // leave pinned leaves alone, including inside a composite constraint.
    fn local_roll(parent: EvaluationRoll, degrees: f64) -> EvaluationRoll {
        match parent {
            EvaluationRoll::Fixed(_) => EvaluationRoll::Fixed(degrees),
            EvaluationRoll::Sweep(_) => EvaluationRoll::Sweep(degrees),
        }
    }

    /// A batch kernel accepts a single roll. Keep the full batch for
    /// direction-only children, and split only where the child roll varies.
    fn rotated_grid<T: GridOutput>(
        &self,
        ephemeris: &dyn EphemerisBase,
        ras: &[f64],
        decs: &[f64],
        indices: Option<&[usize]>,
        roll: Option<EvaluationRoll>,
        mut evaluate: impl FnMut(
            &[f64],
            &[f64],
            Option<&[usize]>,
            Option<EvaluationRoll>,
        ) -> PyResult<T>,
    ) -> PyResult<T> {
        if ras.len() != decs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_ras and target_decs must have the same length",
            ));
        }
        let roll = roll.or(self.fixed_target_roll.map(EvaluationRoll::Fixed));
        // A pinned offset keeps its pointing during a sweep, but a free
        // child still turns around that line of sight.
        let (params, twist) = match roll {
            Some(r) if r.is_fixed() || self.own_roll_is_free() => (
                self.rotation_params_at_candidate_roll(r.degrees()),
                self.twist_deg,
            ),
            Some(r) => (self.rotation_params(), self.twist_deg + r.degrees()),
            None => (self.rotation_params(), self.twist_deg),
        };
        let inner = roll.filter(|r| {
            if r.is_fixed() {
                !self.constraint.ignores_explicit_roll()
            } else {
                self.constraint.follows_sweep_roll()
            }
        });
        // A pure roll in the north frame is the same at every target.
        // Preserve the input coordinates and avoid splitting this batch.
        if matches!(self.roll_reference, RollReference::North)
            && self.pitch_deg == 0.0
            && self.yaw_deg == 0.0
        {
            let local = inner.map(|r| {
                let angle = coordinated_roll_ccw_deg(
                    self.roll_deg.unwrap_or(0.0),
                    self.roll_clockwise,
                    r.degrees(),
                ) + self.twist_deg;
                Self::local_roll(r, angle.rem_euclid(360.0))
            });
            return evaluate(ras, decs, indices, local);
        }
        let targets: Vec<_> = ras
            .iter()
            .zip(decs)
            .map(|(&ra, &dec)| radec_to_unit_vector(ra, dec))
            .collect();
        let column = |sun: [f64; 3], times: Option<&[usize]>| -> PyResult<T> {
            let mut rotated_ras = Vec::with_capacity(ras.len());
            let mut rotated_decs = Vec::with_capacity(ras.len());
            let mut rolls = Vec::new();
            for target in &targets {
                let frame = self.offset_frame(target, &sun, params)?;
                let (ra, dec) = Self::unit_vector_to_radec(&frame.sight);
                rotated_ras.push(ra);
                rotated_decs.push(dec);
                if let Some(r) = inner {
                    rolls.push(Self::local_roll(r, frame.roll_deg(twist)));
                }
            }
            if rolls.len() <= 1 {
                return evaluate(&rotated_ras, &rotated_decs, times, rolls.first().copied());
            }
            let n_times = match times {
                Some(idx) => idx.len(),
                None => ephemeris.get_times()?.len(),
            };
            let shape = (ras.len(), n_times);
            let mut result = T::empty(shape);
            for (i, roll) in rolls.into_iter().enumerate() {
                let row = evaluate(&rotated_ras[i..=i], &rotated_decs[i..=i], times, Some(roll))?;
                result.place(shape, i, 0, row);
            }
            Ok(result)
        };

        self.for_reference(ephemeris, ras.len(), indices, column)
    }

    /// The north frame is constant across times. The Sun frame has a
    /// different zero-roll reference at every timestamp.
    fn for_reference<T: GridOutput>(
        &self,
        ephemeris: &dyn EphemerisBase,
        n_targets: usize,
        indices: Option<&[usize]>,
        mut column: impl FnMut([f64; 3], Option<&[usize]>) -> PyResult<T>,
    ) -> PyResult<T> {
        if matches!(self.roll_reference, RollReference::North) {
            return column([0.0; 3], indices);
        }
        let n_times = match indices {
            Some(idx) => idx.len(),
            None => ephemeris.get_times()?.len(),
        };
        let sun = ephemeris.get_sun_positions()?;
        let observer = ephemeris.get_gcrs_positions()?;
        let shape = (n_targets, n_times);
        let mut result = T::empty(shape);
        for j in 0..n_times {
            let t = indices.map_or(j, |idx| idx[j]);
            let relative = std::array::from_fn(|k| sun[[t, k]] - observer[[t, k]]);
            let block = column(relative, Some(&[t]))?;
            if n_times == 1 {
                return Ok(block);
            }
            result.place(shape, 0, j, block);
        }
        Ok(result)
    }

    /// No roll to forward. Let direction-only kernels consume unit vectors
    /// directly, without a round trip through right ascension and declination.
    fn direction_mask(
        &self,
        ephemeris: &dyn EphemerisBase,
        units: &Array2<f64>,
        indices: Option<&[usize]>,
        params: RotationParams,
    ) -> PyResult<Array2<bool>> {
        let mut rotated = Array2::zeros(units.raw_dim());
        let evaluate = |sun: [f64; 3], times: Option<&[usize]>| {
            for (i, row) in units.rows().into_iter().enumerate() {
                let target = [row[0], row[1], row[2]];
                let sight = self.offset_frame(&target, &sun, params)?.sight;
                for k in 0..3 {
                    rotated[[i, k]] = sight[k];
                }
            }
            if let Some(mask) = self
                .constraint
                .in_constraint_batch_unit_vectors(ephemeris, &rotated, times)?
            {
                return Ok(mask);
            }
            let (ras, decs) = unit_vectors_to_radec_batch(&rotated);
            self.constraint
                .in_constraint_batch(ephemeris, &ras, &decs, times)
        };
        self.for_reference(ephemeris, units.nrows(), indices, evaluate)
    }

    /// Pair each target with its own time and optional commanded roll.
    fn rotated_diagonal(
        &self,
        ephemeris: &dyn EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        rolls: Option<&[Option<f64>]>,
    ) -> PyResult<RotatedTargets> {
        if target_ras.len() != target_decs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_ras and target_decs must have the same length",
            ));
        }

        let indices = diagonal::time_indices(ephemeris, target_ras, target_decs, time_indices)?;
        let n = target_ras.len();
        if n == 0 {
            return Ok(RotatedTargets {
                ras: vec![],
                decs: vec![],
                rolls: None,
            });
        }

        let params = self.rotation_params();
        let north = matches!(self.roll_reference, RollReference::North);

        // Sun-referenced roll makes the rotation time-dependent, so the per-sample
        // Sun direction is needed; North-referenced roll is time-independent.
        let sun_observer = if north {
            None
        } else {
            let sun_positions = ephemeris.get_sun_positions()?;
            let observer_positions = ephemeris.get_gcrs_positions()?;
            if indices
                .iter()
                .any(|&i| i >= sun_positions.nrows() || i >= observer_positions.nrows())
            {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Ephemeris does not have enough samples for diagonal boresight evaluation",
                ));
            }
            Some((sun_positions, observer_positions))
        };

        let mut rotated_ras = Vec::with_capacity(n);
        let mut rotated_decs = Vec::with_capacity(n);
        let mut local_rolls = ((rolls.is_some() || self.fixed_target_roll.is_some())
            && !self.constraint.ignores_explicit_roll())
        .then(|| Vec::with_capacity(n));
        for i in 0..n {
            let target_unit = radec_to_unit_vector(target_ras[i], target_decs[i]);
            let sun_rel = match &sun_observer {
                None => [0.0, 0.0, 0.0],
                Some((sun_positions, observer_positions)) => [
                    sun_positions[[indices[i], 0]] - observer_positions[[indices[i], 0]],
                    sun_positions[[indices[i], 1]] - observer_positions[[indices[i], 1]],
                    sun_positions[[indices[i], 2]] - observer_positions[[indices[i], 2]],
                ],
            };
            let roll = rolls.and_then(|r| r[i]).or(self.fixed_target_roll);
            let params = roll.map_or(params, |roll| self.rotation_params_at_candidate_roll(roll));
            let frame = self.offset_frame(&target_unit, &sun_rel, params)?;
            let (ra, dec) = Self::unit_vector_to_radec(&frame.sight);
            rotated_ras.push(ra);
            rotated_decs.push(dec);
            if let Some(local) = &mut local_rolls {
                local.push(roll.map(|_| frame.roll_deg(self.twist_deg)));
            }
        }

        Ok(RotatedTargets {
            ras: rotated_ras,
            decs: rotated_decs,
            rolls: local_rolls,
        })
    }

    fn cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }

    fn norm(v: &[f64; 3]) -> f64 {
        (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
    }

    fn normalize_or_none(v: &[f64; 3]) -> Option<[f64; 3]> {
        let n = Self::norm(v);
        if n <= 0.0 {
            None
        } else {
            Some([v[0] / n, v[1] / n, v[2] / n])
        }
    }

    fn choose_perpendicular_reference(x: &[f64; 3]) -> [f64; 3] {
        // Pick the inertial axis least parallel to boresight for numerical stability.
        if x[2].abs() < 0.9 {
            [0.0, 0.0, 1.0]
        } else {
            [0.0, 1.0, 0.0]
        }
    }

    fn unit_vector_to_radec(v: &[f64; 3]) -> (f64, f64) {
        let dec_deg = v[2].clamp(-1.0, 1.0).asin().to_degrees();
        let mut ra_deg = v[1].atan2(v[0]).to_degrees();
        if ra_deg < 0.0 {
            ra_deg += 360.0;
        }
        (ra_deg, dec_deg)
    }

    fn rotated_target_for_time_with_params(
        &self,
        target_unit: &[f64; 3],
        sun_rel: &[f64; 3],
        params: RotationParams,
    ) -> PyResult<[f64; 3]> {
        Ok(self.offset_frame(target_unit, sun_rel, params)?.sight)
    }

    fn offset_frame(
        &self,
        target_unit: &[f64; 3],
        sun_rel: &[f64; 3],
        params: RotationParams,
    ) -> PyResult<OffsetFrame> {
        let x_axis = *target_unit;

        // Roll=0 frame basis:
        // - Sun reference: +Z is Sun direction projected into plane normal to +X.
        // - North reference: +Z is celestial north projected into plane normal to +X.
        let z_ref = match self.roll_reference {
            RollReference::Sun => *sun_rel,
            RollReference::North => [0.0, 0.0, 1.0],
        };
        let zref_dot_x = x_axis[0] * z_ref[0] + x_axis[1] * z_ref[1] + x_axis[2] * z_ref[2];
        let mut z_axis = [
            z_ref[0] - zref_dot_x * x_axis[0],
            z_ref[1] - zref_dot_x * x_axis[1],
            z_ref[2] - zref_dot_x * x_axis[2],
        ];

        if Self::norm(&z_axis) <= NEAR_ZERO {
            let reference = Self::choose_perpendicular_reference(&x_axis);
            let dot_ref_x =
                x_axis[0] * reference[0] + x_axis[1] * reference[1] + x_axis[2] * reference[2];
            z_axis = [
                reference[0] - dot_ref_x * x_axis[0],
                reference[1] - dot_ref_x * x_axis[1],
                reference[2] - dot_ref_x * x_axis[2],
            ];
        }

        let z_axis = Self::normalize_or_none(&z_axis).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "Unable to construct boresight frame for roll calculation",
            )
        })?;
        let mut y_axis = Self::cross(&z_axis, &x_axis);
        y_axis = Self::normalize_or_none(&y_axis).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "Unable to construct boresight +Y axis for roll calculation",
            )
        })?;

        // Recompute Z from X and Y to enforce an orthonormal right-handed frame.
        let z_axis = Self::cross(&x_axis, &y_axis);

        // Rotate local +Y/+Z around +X by roll.
        let y_roll = [
            y_axis[0] * params.cr + z_axis[0] * params.sr,
            y_axis[1] * params.cr + z_axis[1] * params.sr,
            y_axis[2] * params.cr + z_axis[2] * params.sr,
        ];
        let z_roll = [
            -y_axis[0] * params.sr + z_axis[0] * params.cr,
            -y_axis[1] * params.sr + z_axis[1] * params.cr,
            -y_axis[2] * params.sr + z_axis[2] * params.cr,
        ];

        // Intrinsic yaw about +Z, then pitch about the yawed +Y. Pitch
        // leaves that side axis unchanged, even at +/-90 degrees of pitch.
        Ok(OffsetFrame {
            sight: std::array::from_fn(|i| {
                params.local_x * x_axis[i] + params.local_y * y_roll[i] + params.local_z * z_roll[i]
            }),
            side: std::array::from_fn(|i| params.cy * y_roll[i] - params.sy * x_axis[i]),
        })
    }
}

impl ConstraintEvaluator for BoresightOffsetEvaluator {
    fn mask_diagonal(
        &self,
        ephemeris: &dyn EphemerisBase,
        ras: &[f64],
        decs: &[f64],
        indices: Option<&[usize]>,
        rolls: Option<&[Option<f64>]>,
    ) -> PyResult<Option<Vec<bool>>> {
        // A free element needs the coordinated sweep, which the paired
        // kernel cannot perform without a sampling resolution.
        if self.is_roll_dependent() && rolls.is_some_and(|rs| rs.iter().any(Option::is_none)) {
            return Ok(None);
        }
        let targets = self.rotated_diagonal(ephemeris, ras, decs, indices, rolls)?;
        self.constraint.mask_diagonal(
            ephemeris,
            &targets.ras,
            &targets.decs,
            indices,
            targets.rolls.as_deref(),
        )
    }

    fn evaluate_diagonal_at_rolls(
        &self,
        ephemeris: &dyn EphemerisBase,
        ras: &[f64],
        decs: &[f64],
        indices: Option<&[usize]>,
        rolls: &[Option<f64>],
    ) -> PyResult<Option<DiagonalEvaluation>> {
        if self.is_roll_dependent() && rolls.iter().any(Option::is_none) {
            return Ok(None);
        }
        let targets = self.rotated_diagonal(ephemeris, ras, decs, indices, Some(rolls))?;
        match targets.rolls {
            Some(local) => self.constraint.evaluate_diagonal_at_rolls(
                ephemeris,
                &targets.ras,
                &targets.decs,
                indices,
                &local,
            ),
            None => self
                .constraint
                .evaluate_diagonal(ephemeris, &targets.ras, &targets.decs, indices)
                .map(Some),
        }
    }

    fn evaluate_diagonal(
        &self,
        ephemeris: &dyn EphemerisBase,
        ras: &[f64],
        decs: &[f64],
        indices: Option<&[usize]>,
    ) -> PyResult<DiagonalEvaluation> {
        let targets = self.rotated_diagonal(ephemeris, ras, decs, indices, None)?;
        if let Some(rolls) = targets.rolls {
            let rows = diagonal::time_indices(ephemeris, ras, decs, indices)?;
            return evaluate_elements(
                self.constraint.as_ref(),
                ephemeris,
                &targets.ras,
                &targets.decs,
                &rows,
                Some(&rolls),
                1,
                true,
            );
        }
        self.constraint
            .evaluate_diagonal(ephemeris, &targets.ras, &targets.decs, indices)
    }

    fn evaluate(
        &self,
        ephemeris: &dyn EphemerisBase,
        target_ra: f64,
        target_dec: f64,
        time_indices: Option<&[usize]>,
    ) -> PyResult<ConstraintResult> {
        if self.fixed_target_roll.is_some() {
            let mask =
                self.in_constraint_batch(ephemeris, &[target_ra], &[target_dec], time_indices)?;
            let times = ephemeris.get_times_at_indices(time_indices)?;
            let violations = track_violations(&times, |i| (mask[[0, i]], 1.0), |_, _| self.name());
            let clear = violations.is_empty();
            return Ok(ConstraintResult::new(violations, clear, self.name(), times));
        }
        let params = self.rotation_params();

        if matches!(self.roll_reference, RollReference::North) {
            let target_unit = radec_to_unit_vector(target_ra, target_dec);
            let rotated =
                self.rotated_target_for_time_with_params(&target_unit, &[0.0, 0.0, 0.0], params)?;
            let (rotated_ra, rotated_dec) = Self::unit_vector_to_radec(&rotated);
            let inner =
                self.constraint
                    .evaluate(ephemeris, rotated_ra, rotated_dec, time_indices)?;

            return Ok(ConstraintResult::new(
                inner.violations,
                inner.all_satisfied,
                self.name(),
                inner.times,
            ));
        }

        let all_times = ephemeris.get_times()?;
        let indices: Vec<usize> = if let Some(subset) = time_indices {
            subset.to_vec()
        } else {
            (0..all_times.len()).collect()
        };
        let times_filtered: Vec<_> = indices.iter().map(|&idx| all_times[idx]).collect();

        let target_unit = radec_to_unit_vector(target_ra, target_dec);
        let sun_positions = ephemeris.get_sun_positions()?;
        let observer_positions = ephemeris.get_gcrs_positions()?;

        // Preserve wrapped-constraint metadata by evaluating one timestamp at a time
        // after boresight rotation and carrying forward the inner severity/description.
        let mut per_time_eval = Vec::with_capacity(indices.len());
        for &time_idx in &indices {
            let sun_rel = [
                sun_positions[[time_idx, 0]] - observer_positions[[time_idx, 0]],
                sun_positions[[time_idx, 1]] - observer_positions[[time_idx, 1]],
                sun_positions[[time_idx, 2]] - observer_positions[[time_idx, 2]],
            ];

            let rotated =
                self.rotated_target_for_time_with_params(&target_unit, &sun_rel, params)?;
            let (rotated_ra, rotated_dec) = Self::unit_vector_to_radec(&rotated);
            let inner =
                self.constraint
                    .evaluate(ephemeris, rotated_ra, rotated_dec, Some(&[time_idx]))?;

            if inner.violations.is_empty() {
                per_time_eval.push((false, 0.0f64, String::new()));
            } else {
                let severity = inner
                    .violations
                    .iter()
                    .map(|v| v.max_severity)
                    .fold(0.0f64, f64::max);
                let description = inner
                    .violations
                    .iter()
                    .map(|v| v.description.as_str())
                    .collect::<Vec<_>>()
                    .join("; ");
                per_time_eval.push((true, severity, description));
            }
        }

        let violations = track_violations(
            &times_filtered,
            |i| (per_time_eval[i].0, per_time_eval[i].1),
            |i, _is_open| {
                if per_time_eval[i].2.is_empty() {
                    self.name()
                } else {
                    per_time_eval[i].2.clone()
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
        ephemeris: &dyn EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<Array2<bool>> {
        if let Some(roll) = self.fixed_target_roll {
            return self.in_constraint_batch_at_roll(
                ephemeris,
                target_ras,
                target_decs,
                time_indices,
                EvaluationRoll::Fixed(roll),
            );
        }
        if target_ras.len() != target_decs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_ras and target_decs must have the same length",
            ));
        }
        let units = crate::utils::vector_math::radec_to_unit_vectors_batch(target_ras, target_decs);
        self.direction_mask(ephemeris, &units, time_indices, self.rotation_params())
    }

    fn in_constraint_batch_at_roll(
        &self,
        ephemeris: &dyn EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        roll_deg: EvaluationRoll,
    ) -> PyResult<Array2<bool>> {
        if !roll_deg.is_fixed() && !self.constraint.follows_sweep_roll() && self.own_roll_is_free()
        {
            if target_ras.len() != target_decs.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "target_ras and target_decs must have the same length",
                ));
            }
            let units =
                crate::utils::vector_math::radec_to_unit_vectors_batch(target_ras, target_decs);
            return self.direction_mask(
                ephemeris,
                &units,
                time_indices,
                self.rotation_params_at_candidate_roll(roll_deg.degrees()),
            );
        }
        // At a single timestamp the grid is already a paired evaluation.
        // This avoids a separate child query per direction for a fixed FoR.
        if let Some(&[time]) = time_indices {
            if roll_deg.is_fixed()
                && target_ras.len() > 1
                && !self.constraint.ignores_explicit_roll()
                && ephemeris.target_corrections().is_none()
            {
                let n = target_ras.len();
                if let Some(mask) = self.mask_diagonal(
                    ephemeris,
                    target_ras,
                    target_decs,
                    Some(&vec![time; n]),
                    Some(&vec![Some(roll_deg.degrees()); n]),
                )? {
                    return Ok(ndarray::Array1::from(mask).insert_axis(ndarray::Axis(1)));
                }
            }
        }
        self.rotated_grid(
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            Some(roll_deg),
            |ras, decs, indices, roll| match roll {
                Some(r) => self
                    .constraint
                    .in_constraint_batch_at_roll(ephemeris, ras, decs, indices, r),
                None => self
                    .constraint
                    .in_constraint_batch(ephemeris, ras, decs, indices),
            },
        )
    }

    fn in_constraint_batch_unit_vectors(
        &self,
        ephemeris: &dyn EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_indices: Option<&[usize]>,
    ) -> PyResult<Option<Array2<bool>>> {
        if target_unit_vectors.ncols() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_unit_vectors must have shape (N, 3)",
            ));
        }

        if let Some(roll) = self.fixed_target_roll {
            let (ras, decs) = unit_vectors_to_radec_batch(target_unit_vectors);
            return self
                .in_constraint_batch_at_roll(
                    ephemeris,
                    &ras,
                    &decs,
                    time_indices,
                    EvaluationRoll::Fixed(roll),
                )
                .map(Some);
        }
        self.direction_mask(
            ephemeris,
            target_unit_vectors,
            time_indices,
            self.rotation_params(),
        )
        .map(Some)
    }

    fn is_target_dependent(&self) -> bool {
        self.constraint.is_target_dependent()
    }

    fn values_depend_on_target(&self) -> bool {
        self.constraint.values_depend_on_target()
    }

    /// The offset must be applied to the target as the observer sees it, so
    /// the target is corrected before it is rotated. A view that leaves the
    /// correction to the kernels would have the inner rule correct the rotated
    /// direction instead, which is a different direction (by degrees, for a
    /// target near a celestial pole). So an offset rule takes such a view only
    /// when that cannot matter:
    ///
    /// - without a pitch or yaw offset the rotated direction is the target
    ///   itself, and the inner rule decides;
    /// - an inner rule whose mask and values both ignore the target (eclipse,
    ///   daytime, SAA) gives the same result for any direction. The mask alone
    ///   is not enough: a Moon phase rule reports a distance to the target.
    fn applies_target_corrections(&self) -> bool {
        if self.pitch_deg.abs() <= NEAR_ZERO && self.yaw_deg.abs() <= NEAR_ZERO {
            return self.constraint.applies_target_corrections();
        }
        !self.constraint.is_target_dependent() && !self.constraint.values_depend_on_target()
    }

    /// Roll-dependent if this node's own offset leaves roll free, or if the inner
    /// constraint is itself roll-dependent (e.g. a `SolarRoll` or a polygon FoV
    /// nested under a zero-offset wrapper). Mirrors the Python-side
    /// `RustConstraintMixin._is_roll_dependent`, which likewise recurses through a
    /// boresight node into its child; without the recursion a sweep would stop at
    /// this wrapper and the inner constraint would never see a candidate roll.
    fn is_roll_dependent(&self) -> bool {
        self.fixed_target_roll.is_none()
            && (self.own_roll_is_free() || self.constraint.is_roll_dependent())
    }

    fn follows_sweep_roll(&self) -> bool {
        self.fixed_target_roll.is_none()
            && (self.own_roll_is_free() || self.constraint.follows_sweep_roll())
    }

    /// Use the coordinated sweep when the child needs an attitude. For
    /// direction-only children reuse the same unit vectors across roll steps.
    fn field_of_regard_violated_batch(
        &self,
        ephemeris: &dyn EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_index: usize,
        n_roll_samples: usize,
    ) -> pyo3::PyResult<Vec<bool>> {
        if self.fixed_target_roll.is_some() || self.constraint.follows_sweep_roll() {
            let (ras, decs) = unit_vectors_to_radec_batch(target_unit_vectors);
            let mask = self.in_constraint_batch_constrained_at_every_roll(
                ephemeris,
                &ras,
                &decs,
                Some(&[time_index]),
                n_roll_samples,
            )?;
            return Ok(mask.column(0).to_vec());
        }
        if !self.own_roll_is_free() {
            return self.field_of_regard_violated_at_roll(
                ephemeris,
                target_unit_vectors,
                time_index,
                0.0,
            );
        }

        let n_targets = target_unit_vectors.nrows();
        let roll_step_deg = 360.0 / n_roll_samples as f64;

        // Compute sun_rel once outside the loop.
        let sun_rel: [f64; 3] = match self.roll_reference {
            RollReference::Sun => {
                let sun_positions = ephemeris.get_sun_positions()?;
                let observer_positions = ephemeris.get_gcrs_positions()?;
                [
                    sun_positions[[time_index, 0]] - observer_positions[[time_index, 0]],
                    sun_positions[[time_index, 1]] - observer_positions[[time_index, 1]],
                    sun_positions[[time_index, 2]] - observer_positions[[time_index, 2]],
                ]
            }
            RollReference::North => [0.0, 0.0, 0.0],
        };

        // Reuse a single allocation for the rotated unit vectors across all roll steps.
        let mut accessible = vec![false; n_targets];
        let mut rotated_units = Array2::<f64>::zeros((n_targets, 3));

        for step in 0..n_roll_samples {
            if accessible.iter().all(|&a| a) {
                break;
            }

            let params = self.rotation_params_at_candidate_roll(step as f64 * roll_step_deg);

            for i in 0..n_targets {
                let target_unit = [
                    target_unit_vectors[[i, 0]],
                    target_unit_vectors[[i, 1]],
                    target_unit_vectors[[i, 2]],
                ];
                let rotated =
                    self.rotated_target_for_time_with_params(&target_unit, &sun_rel, params)?;
                rotated_units[[i, 0]] = rotated[0];
                rotated_units[[i, 1]] = rotated[1];
                rotated_units[[i, 2]] = rotated[2];
            }

            let violated_col = if let Some(r) = self.constraint.in_constraint_batch_unit_vectors(
                ephemeris,
                &rotated_units,
                Some(&[time_index]),
            )? {
                r
            } else {
                let (ras, decs) = unit_vectors_to_radec_batch(&rotated_units);
                self.constraint
                    .in_constraint_batch(ephemeris, &ras, &decs, Some(&[time_index]))?
            };

            for i in 0..n_targets {
                if !violated_col[[i, 0]] {
                    accessible[i] = true;
                }
            }
        }

        Ok(accessible.iter().map(|&a| !a).collect())
    }

    fn field_of_regard_violated_at_roll(
        &self,
        ephemeris: &dyn EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_index: usize,
        roll_deg: f64,
    ) -> pyo3::PyResult<Vec<bool>> {
        let (ras, decs) = unit_vectors_to_radec_batch(target_unit_vectors);
        let indices = Some(&[time_index][..]);
        let mask = if self.follows_sweep_roll() {
            self.in_constraint_batch_at_roll(
                ephemeris,
                &ras,
                &decs,
                indices,
                EvaluationRoll::Sweep(roll_deg),
            )?
        } else {
            self.in_constraint_batch(ephemeris, &ras, &decs, indices)?
        };
        Ok(mask.column(0).to_vec())
    }

    fn compute_named_values(
        &self,
        ephemeris: &dyn EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<HashMap<String, Array2<f64>>> {
        self.compute_named_values_at_roll(ephemeris, target_ras, target_decs, time_indices, None)
    }

    fn compute_named_values_at_roll(
        &self,
        ephemeris: &dyn EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        target_roll: Option<f64>,
    ) -> PyResult<HashMap<String, Array2<f64>>> {
        self.rotated_grid(
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            target_roll.map(EvaluationRoll::Fixed),
            |ras, decs, indices, roll| {
                self.constraint.compute_named_values_at_roll(
                    ephemeris,
                    ras,
                    decs,
                    indices,
                    roll.map(EvaluationRoll::degrees),
                )
            },
        )
    }

    // Keep the wrapped subtree's per-leaf attribution at the instrument attitude.
    fn in_constraint_batch_with_causes(
        &self,
        ephemeris: &dyn EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
        roll_deg: Option<EvaluationRoll>,
    ) -> PyResult<BatchWithCauses> {
        self.rotated_grid(
            ephemeris,
            target_ras,
            target_decs,
            time_indices,
            roll_deg,
            |ras, decs, indices, roll| {
                self.constraint
                    .in_constraint_batch_with_causes(ephemeris, ras, decs, indices, roll)
            },
        )
    }

    fn cause_tags(&self) -> Vec<String> {
        self.constraint.cause_tags()
    }

    /// Maps this wrapper's (pass-through) cause tag(s) to their `constraint_values`
    /// key(s), mirroring `in_constraint_batch_with_causes`' unprefixed passthrough so a
    /// wrapped leaf's cause tag (e.g. `sun`) — not `boresight_offset` — is what
    /// callers see. The rotated position only needs to be *some* valid boresight
    /// direction: the value-key *names* a child returns from
    /// `compute_named_values` don't vary with target position, only the numeric
    /// values do, so a single representative rotation (rather than per-time-column
    /// rotation) is sufficient here.
    fn compute_cause_value_keys(
        &self,
        ephemeris: &dyn EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<HashMap<String, Vec<String>>> {
        let params = self.rotation_params();
        let n_targets = target_ras.len();
        let target_units: Vec<[f64; 3]> = target_ras
            .iter()
            .zip(target_decs.iter())
            .map(|(&ra, &dec)| radec_to_unit_vector(ra, dec))
            .collect();

        let sun_rel: [f64; 3] = match self.roll_reference {
            RollReference::North => [0.0, 0.0, 0.0],
            RollReference::Sun => {
                let all_times = ephemeris.get_times()?;
                if all_times.is_empty() {
                    [0.0, 0.0, 0.0]
                } else {
                    let time_idx = time_indices
                        .and_then(|idx| idx.first().copied())
                        .unwrap_or(0)
                        .min(all_times.len() - 1);
                    let sun_positions = ephemeris.get_sun_positions()?;
                    let observer_positions = ephemeris.get_gcrs_positions()?;
                    [
                        sun_positions[[time_idx, 0]] - observer_positions[[time_idx, 0]],
                        sun_positions[[time_idx, 1]] - observer_positions[[time_idx, 1]],
                        sun_positions[[time_idx, 2]] - observer_positions[[time_idx, 2]],
                    ]
                }
            }
        };

        let mut rotated_units = Array2::<f64>::zeros((n_targets, 3));
        for (i, target_unit) in target_units.iter().enumerate() {
            let rotated =
                self.rotated_target_for_time_with_params(target_unit, &sun_rel, params)?;
            rotated_units[[i, 0]] = rotated[0];
            rotated_units[[i, 1]] = rotated[1];
            rotated_units[[i, 2]] = rotated[2];
        }
        let (rotated_ras, rotated_decs) = unit_vectors_to_radec_batch(&rotated_units);

        self.constraint.compute_cause_value_keys(
            ephemeris,
            &rotated_ras,
            &rotated_decs,
            time_indices,
        )
    }

    fn name(&self) -> String {
        self.name_at_roll(None)
    }

    fn name_at_roll(&self, target_roll: Option<f64>) -> String {
        let target_roll = target_roll.or(self.fixed_target_roll);
        let roll = target_roll.map_or(self.roll_deg.unwrap_or(0.0), |r| {
            coordinated_roll_ccw_deg(self.roll_deg.unwrap_or(0.0), self.roll_clockwise, r)
        });
        format!(
            "BoresightOffset({}, roll={:.3}°, roll_clockwise={}, roll_reference={}, pitch={:.3}°, yaw={:.3}°, twist={:.3}°)",
            self.constraint.name(),
            roll,
            target_roll.is_none() && self.roll_clockwise,
            match self.roll_reference {
                RollReference::Sun => "sun",
                RollReference::North => "north",
            },
            self.pitch_deg,
            self.yaw_deg,
            self.twist_deg
        )
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constraints::core::ConstraintResult;

    #[test]
    fn sun_referenced_columns_do_not_copy_the_full_grid_per_child() {
        use crate::constraints::constraint_wrapper::combinators::OrEvaluator;
        use crate::constraints::{
            core::ConstraintConfig, earth_limb::EarthLimbConfig,
            moon_proximity::MoonProximityConfig, sun_proximity::SunProximityConfig,
            test_support::TestEphemeris,
        };
        use std::sync::atomic::Ordering;
        let eph = TestEphemeris::new(32);
        let evaluator = BoresightOffsetEvaluator {
            constraint: Box::new(OrEvaluator {
                constraints: vec![
                    SunProximityConfig {
                        min_angle: 47.0,
                        max_angle: None,
                    }
                    .to_evaluator(),
                    MoonProximityConfig {
                        min_angle: 23.0,
                        max_angle: None,
                        from_limb: false,
                    }
                    .to_evaluator(),
                    EarthLimbConfig {
                        min_angle: 33.0,
                        max_angle: None,
                        include_refraction: false,
                        horizon_dip: false,
                    }
                    .to_evaluator(),
                ],
            }),
            roll_deg: Some(15.0),
            roll_free: false,
            twist_deg: 0.0,
            fixed_target_roll: None,
            pitch_deg: 20.0,
            yaw_deg: 10.0,
            roll_clockwise: false,
            roll_reference: RollReference::Sun,
        };
        evaluator
            .in_constraint_batch_with_causes(&eph, &[66.0], &[-29.0], None, None)
            .unwrap();
        assert_eq!(eph.full_grid_rows_read.swap(0, Ordering::Relaxed), 3 * 32);
        evaluator
            .compute_named_values(&eph, &[66.0], &[-29.0], None)
            .unwrap();
        assert_eq!(eph.full_grid_rows_read.swap(0, Ordering::Relaxed), 3 * 32);
        evaluator
            .in_constraint_batch(&eph, &[66.0], &[-29.0], None)
            .unwrap();
        assert_eq!(eph.full_grid_rows_read.load(Ordering::Relaxed), 3 * 32);
    }

    struct DummyLeaf;

    impl ConstraintEvaluator for DummyLeaf {
        fn evaluate(
            &self,
            _ephemeris: &dyn EphemerisBase,
            _target_ra: f64,
            _target_dec: f64,
            _time_indices: Option<&[usize]>,
        ) -> PyResult<ConstraintResult> {
            unimplemented!("not exercised by these rotation-math tests")
        }

        fn in_constraint_batch(
            &self,
            _ephemeris: &dyn EphemerisBase,
            _target_ras: &[f64],
            _target_decs: &[f64],
            _time_indices: Option<&[usize]>,
        ) -> PyResult<Array2<bool>> {
            unimplemented!("not exercised by these rotation-math tests")
        }

        fn name(&self) -> String {
            "dummy".to_string()
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    fn evaluator(roll_deg: f64, roll_clockwise: bool) -> BoresightOffsetEvaluator {
        BoresightOffsetEvaluator {
            constraint: Box::new(DummyLeaf),
            roll_deg: Some(roll_deg),
            roll_free: true,
            twist_deg: 0.0,
            fixed_target_roll: None,
            pitch_deg: 5.0,
            yaw_deg: 3.0,
            roll_clockwise,
            roll_reference: RollReference::North,
        }
    }

    fn approx_eq(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    fn assert_params_eq(a: RotationParams, b: RotationParams, context: &str) {
        assert!(
            approx_eq(a.sr, b.sr),
            "{context}: sr differs ({} vs {})",
            a.sr,
            b.sr
        );
        assert!(
            approx_eq(a.cr, b.cr),
            "{context}: cr differs ({} vs {})",
            a.cr,
            b.cr
        );
    }

    /// A coordinated spacecraft-roll candidate must be applied in one fixed
    /// physical convention: `roll_deg=90, roll_clockwise=false` and
    /// `roll_deg=-90, roll_clockwise=true` describe the *same* physical
    /// mounting, so `rotation_params_at_candidate_roll` must return identical
    /// results for both, at every candidate roll. Before the fix, the candidate
    /// was re-signed through each node's own convention, so the CW node's result
    /// diverged from the CCW node's by twice the candidate roll.
    #[test]
    fn candidate_roll_preserves_relative_geometry_across_conventions() {
        let ccw_node = evaluator(90.0, false);
        let cw_node = evaluator(-90.0, true);

        for candidate in [0.0, 30.0, 137.5, 200.0, 359.0] {
            let ccw_params = ccw_node.rotation_params_at_candidate_roll(candidate);
            let cw_params = cw_node.rotation_params_at_candidate_roll(candidate);
            assert_params_eq(ccw_params, cw_params, &format!("candidate={candidate}"));
        }
    }

    /// Sanity check pinning down the actual physical convention: with no
    /// mounting offset (`roll_deg=0`), the candidate roll alone must produce
    /// the same signed roll a plain `roll_clockwise=false` node would apply
    /// directly, regardless of `self`'s own `roll_clockwise`.
    #[test]
    fn candidate_roll_alone_matches_ccw_convention() {
        let zero_mount_ccw = evaluator(0.0, false);
        let zero_mount_cw = evaluator(0.0, true);

        for candidate in [0.0, 45.0, 90.0, 271.0] {
            let expected = zero_mount_ccw.rotation_params_with_roll(candidate);
            let ccw_result = zero_mount_ccw.rotation_params_at_candidate_roll(candidate);
            let cw_result = zero_mount_cw.rotation_params_at_candidate_roll(candidate);
            assert_params_eq(expected, ccw_result, &format!("ccw candidate={candidate}"));
            assert_params_eq(expected, cw_result, &format!("cw candidate={candidate}"));
        }
    }
}
