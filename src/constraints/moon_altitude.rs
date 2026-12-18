/// Moon altitude constraint implementation
use super::core::{track_violations, ConstraintConfig, ConstraintEvaluator, ConstraintResult};
use super::moon_phase::moon_altitudes;
use ndarray::Array2;
use pyo3::PyResult;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Configuration for the Moon altitude constraint
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoonAltitudeConfig {
    /// Minimum allowed altitude of the Moon's center in degrees
    pub min_altitude: Option<f64>,
    /// Maximum allowed altitude of the Moon's center in degrees
    pub max_altitude: Option<f64>,
}

impl MoonAltitudeConfig {
    pub fn validate(&self) -> Result<(), String> {
        let bounds = [self.min_altitude, self.max_altitude];
        if bounds.iter().all(Option::is_none) {
            return Err("at least one of min_altitude and max_altitude is required".to_string());
        }
        if bounds.iter().flatten().any(|v| !(-90.0..=90.0).contains(v)) {
            return Err(
                "min_altitude and max_altitude must be between -90 and 90 degrees".to_string(),
            );
        }
        if let (Some(min), Some(max)) = (self.min_altitude, self.max_altitude) {
            if max < min {
                return Err("max_altitude must be >= min_altitude".to_string());
            }
        }
        Ok(())
    }
}

impl ConstraintConfig for MoonAltitudeConfig {
    fn to_evaluator(&self) -> Box<dyn ConstraintEvaluator> {
        Box::new(MoonAltitudeEvaluator {
            min_altitude: self.min_altitude,
            max_altitude: self.max_altitude,
        })
    }
}

struct MoonAltitudeEvaluator {
    min_altitude: Option<f64>,
    max_altitude: Option<f64>,
}

impl MoonAltitudeEvaluator {
    fn violated(&self, altitude: f64) -> bool {
        self.min_altitude.is_some_and(|min| altitude < min)
            || self.max_altitude.is_some_and(|max| altitude > max)
    }
}

impl ConstraintEvaluator for MoonAltitudeEvaluator {
    fn is_target_dependent(&self) -> bool {
        false
    }

    fn evaluate(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        _target_ra: f64,
        _target_dec: f64,
        time_indices: Option<&[usize]>,
    ) -> PyResult<ConstraintResult> {
        let times = ephemeris.get_times_at_indices(time_indices)?;
        let altitudes = moon_altitudes(ephemeris, time_indices)?;
        let violations = track_violations(
            &times,
            |i| (self.violated(altitudes[i]), 1.0),
            |i, _| format!("Moon altitude: {:.1}°", altitudes[i]),
        );
        let all_satisfied = violations.is_empty();
        Ok(ConstraintResult::new(
            violations,
            all_satisfied,
            self.name(),
            times,
        ))
    }

    fn in_constraint_batch(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        _target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<Array2<bool>> {
        let altitudes = moon_altitudes(ephemeris, time_indices)?;
        Ok(Array2::from_shape_fn(
            (target_ras.len(), altitudes.len()),
            |(_, t)| self.violated(altitudes[t]),
        ))
    }

    fn compute_named_values(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        _target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<HashMap<String, Array2<f64>>> {
        let altitudes = moon_altitudes(ephemeris, time_indices)?;
        let grid =
            Array2::from_shape_fn((target_ras.len(), altitudes.len()), |(_, t)| altitudes[t]);
        Ok(HashMap::from([("moon_altitude_deg".to_string(), grid)]))
    }

    fn name(&self) -> String {
        let bound = |v: Option<f64>| v.map_or("none".to_string(), |v| format!("{v}°"));
        format!(
            "MoonAltitudeConstraint(min={}, max={})",
            bound(self.min_altitude),
            bound(self.max_altitude)
        )
    }

    fn ignores_explicit_roll(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}
