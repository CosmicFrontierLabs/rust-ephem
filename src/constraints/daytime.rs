/// Daytime constraint implementation
use super::core::{track_violations, ConstraintConfig, ConstraintEvaluator, ConstraintResult};
use ndarray::Array2;
use pyo3::PyResult;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Twilight type for daytime constraint
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TwilightType {
    /// Civil twilight (-6° below horizon)
    Civil,
    /// Nautical twilight (-12° below horizon)
    Nautical,
    /// Astronomical twilight (-18° below horizon)
    Astronomical,
    /// No twilight - strict daytime only
    None,
}

/// Configuration for Daytime constraint
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaytimeConfig {
    /// Twilight definition to use
    pub twilight: TwilightType,
    /// Largest solar altitude, in degrees, at which observing is allowed.
    ///
    /// Positive above the horizon and negative below it. When set it replaces
    /// the altitude implied by `twilight`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_sun_altitude: Option<f64>,
}

impl DaytimeConfig {
    /// Reject a solar-altitude threshold outside the physical range.
    pub fn validate(&self) -> Result<(), String> {
        if self
            .max_sun_altitude
            .is_some_and(|v| !(-90.0..=90.0).contains(&v))
        {
            return Err("max_sun_altitude must be between -90 and 90 degrees".to_string());
        }
        Ok(())
    }
}

impl ConstraintConfig for DaytimeConfig {
    fn to_evaluator(&self) -> Box<dyn ConstraintEvaluator> {
        Box::new(DaytimeEvaluator {
            twilight: self.twilight.clone(),
            max_sun_altitude: self.max_sun_altitude,
        })
    }
}

/// Evaluator for Daytime constraint
struct DaytimeEvaluator {
    twilight: TwilightType,
    max_sun_altitude: Option<f64>,
}

impl DaytimeEvaluator {
    /// Solar altitude above which the constraint is violated, in degrees.
    ///
    /// A numeric threshold takes precedence over the twilight preset. The
    /// comparison is strict, so a Sun exactly at the threshold is allowed.
    fn twilight_angle(&self) -> f64 {
        if let Some(threshold) = self.max_sun_altitude {
            return threshold;
        }
        match self.twilight {
            TwilightType::Civil => -6.0,
            TwilightType::Nautical => -12.0,
            TwilightType::Astronomical => -18.0,
            TwilightType::None => -0.8333, // Approximate angle for Sun just below horizon
        }
    }

    fn format_name(&self) -> String {
        if let Some(threshold) = self.max_sun_altitude {
            return format!("DaytimeConstraint(max_sun_altitude={threshold}°)");
        }
        let twilight_str = match self.twilight {
            TwilightType::Civil => "civil",
            TwilightType::Nautical => "nautical",
            TwilightType::Astronomical => "astronomical",
            TwilightType::None => "none",
        };
        format!("DaytimeConstraint(twilight={})", twilight_str)
    }
}

impl ConstraintEvaluator for DaytimeEvaluator {
    fn is_target_dependent(&self) -> bool {
        false
    }

    fn evaluate_diagonal(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        ras: &[f64],
        decs: &[f64],
        indices: Option<&[usize]>,
    ) -> PyResult<super::diagonal::DiagonalEvaluation> {
        let indices = super::diagonal::time_indices(ephemeris, ras, decs, indices)?;
        let altitudes =
            crate::utils::celestial::calculate_sun_altitudes_batch_fast(ephemeris, Some(&indices));
        let mask = altitudes
            .iter()
            .map(|&alt| alt > self.twilight_angle())
            .collect();
        Ok(super::diagonal::DiagonalEvaluation::leaf(
            &self.name(),
            mask,
            HashMap::from([("sun_altitude_deg".to_string(), altitudes.to_vec())]),
        ))
    }

    fn evaluate(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        _target_ra: f64,
        _target_dec: f64,
        time_indices: Option<&[usize]>,
    ) -> PyResult<ConstraintResult> {
        // Use cached Sun altitudes if available, otherwise compute them
        // Use the fast geocentric approximation (good enough for daytime/twilight)
        let sun_altitudes = if let Some(_indices) = time_indices {
            // When filtering times, we need to compute altitudes for just those indices
            crate::utils::celestial::calculate_sun_altitudes_batch_fast(ephemeris, time_indices)
        } else {
            // When using all times, try to use cache first
            if let Some(cached) = ephemeris.data().sun_altitudes_cache.get() {
                cached.clone()
            } else {
                // Compute and cache for all times using fast approximation
                let altitudes =
                    crate::utils::celestial::calculate_sun_altitudes_batch_fast(ephemeris, None);
                let _ = ephemeris.data().sun_altitudes_cache.set(altitudes.clone());
                altitudes
            }
        };

        // Get filtered times
        let times = ephemeris.get_times().expect("Ephemeris must have times");
        let times_filtered = if let Some(indices) = time_indices {
            indices.iter().map(|&i| times[i]).collect()
        } else {
            times.to_vec()
        };

        let twilight_angle = self.twilight_angle();

        let violations = track_violations(
            &times_filtered,
            |i| {
                let sun_alt = sun_altitudes[i];
                let is_daytime = sun_alt > twilight_angle;
                let violated = is_daytime; // Daytime observations are not allowed

                (violated, 1.0)
            },
            |_, _| "Daytime - target not visible during required nighttime hours".to_string(),
        );

        let all_satisfied = violations.is_empty();
        Ok(ConstraintResult::new(
            violations,
            all_satisfied,
            self.format_name(),
            times_filtered,
        ))
    }

    fn in_constraint_batch(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        _target_ras: &[f64],
        _target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<Array2<bool>> {
        // Use fast geocentric approximation for daytime constraint
        let sun_altitudes =
            crate::utils::celestial::calculate_sun_altitudes_batch_fast(ephemeris, time_indices);

        let n_targets = _target_ras.len();
        let n_times = sun_altitudes.len();

        // Broadcast Sun altitudes to all targets (Sun position is time-dependent, not target-dependent)
        let mut result = Array2::from_elem((n_targets, n_times), false);

        let twilight_angle = self.twilight_angle();

        for i in 0..n_times {
            let is_daytime = sun_altitudes[i] > twilight_angle;
            let violated = is_daytime; // Daytime observations are not allowed

            for j in 0..n_targets {
                result[[j, i]] = violated;
            }
        }

        Ok(result)
    }

    fn in_constraint_batch_unit_vectors(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_unit_vectors: &Array2<f64>,
        time_indices: Option<&[usize]>,
    ) -> PyResult<Option<Array2<bool>>> {
        if target_unit_vectors.ncols() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_unit_vectors must have shape (N, 3)",
            ));
        }

        let sun_altitudes =
            crate::utils::celestial::calculate_sun_altitudes_batch_fast(ephemeris, time_indices);

        let n_targets = target_unit_vectors.nrows();
        let n_times = sun_altitudes.len();
        let mut result = Array2::from_elem((n_targets, n_times), false);

        let twilight_angle = self.twilight_angle();
        for i in 0..n_times {
            let violated = sun_altitudes[i] > twilight_angle;
            for j in 0..n_targets {
                result[[j, i]] = violated;
            }
        }

        Ok(Some(result))
    }

    fn compute_named_values(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        _target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<HashMap<String, Array2<f64>>> {
        let sun_altitudes =
            crate::utils::celestial::calculate_sun_altitudes_batch_fast(ephemeris, time_indices);

        let n_targets = target_ras.len();
        let n_times = sun_altitudes.len();
        let sun_altitude_deg =
            Array2::from_shape_fn((n_targets, n_times), |(_, t)| sun_altitudes[t]);

        let mut values = HashMap::new();
        values.insert("sun_altitude_deg".to_string(), sun_altitude_deg);
        Ok(values)
    }

    fn name(&self) -> String {
        self.format_name()
    }

    fn ignores_explicit_roll(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn evaluator(twilight: TwilightType, max_sun_altitude: Option<f64>) -> DaytimeEvaluator {
        DaytimeEvaluator {
            twilight,
            max_sun_altitude,
        }
    }

    #[test]
    fn presets_keep_their_altitudes() {
        assert_eq!(evaluator(TwilightType::Civil, None).twilight_angle(), -6.0);
        assert_eq!(
            evaluator(TwilightType::Nautical, None).twilight_angle(),
            -12.0
        );
        assert_eq!(
            evaluator(TwilightType::Astronomical, None).twilight_angle(),
            -18.0
        );
        assert_eq!(
            evaluator(TwilightType::None, None).twilight_angle(),
            -0.8333
        );
    }

    #[test]
    fn numeric_threshold_replaces_the_preset() {
        let limit = evaluator(TwilightType::Civil, Some(-10.0));
        assert_eq!(limit.twilight_angle(), -10.0);
        assert_eq!(
            limit.format_name(),
            "DaytimeConstraint(max_sun_altitude=-10°)"
        );
        // Violated only when the Sun is strictly above the threshold.
        let violated = |altitude: f64| altitude > limit.twilight_angle();
        assert!(!violated(-11.0));
        assert!(!violated(-10.0));
        assert!(violated(-9.0));
    }

    #[test]
    fn validate_bounds_the_threshold() {
        let config = |max_sun_altitude| DaytimeConfig {
            twilight: TwilightType::Civil,
            max_sun_altitude,
        };
        for ok in [None, Some(-90.0), Some(-10.0), Some(0.0), Some(90.0)] {
            assert!(config(ok).validate().is_ok());
        }
        for bad in [-90.5, 90.5, f64::NAN, f64::INFINITY] {
            assert!(config(Some(bad)).validate().is_err());
        }
    }
}
