/// Local sidereal time interval constraint implementation
use super::core::{track_violations, ConstraintConfig, ConstraintEvaluator, ConstraintResult};
use crate::utils::time_utils::{datetime_to_jd_tt, datetime_to_jd_ut1};
use chrono::{DateTime, Utc};
use ndarray::Array2;
use pyo3::PyResult;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Sidereal hours in one turn.
const HOURS_PER_TURN: f64 = 24.0;

/// Configuration for the local sidereal time interval constraint.
///
/// The window is the closed interval that runs forward in sidereal time from
/// `start_hours` to `end_hours`. Both endpoints belong to the window. When
/// `end_hours` is less than `start_hours` the window wraps through 0 h.
///
/// 24 h is the same instant as 0 h and either spelling is accepted for an
/// endpoint. `start_hours = 0`, `end_hours = 24` is the whole sidereal day and
/// is never violated. Any other pair naming the same instant has zero width and
/// is rejected.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LstConfig {
    /// Start of the allowed window in sidereal hours, 0 to 24.
    pub start_hours: f64,
    /// End of the allowed window in sidereal hours, 0 to 24.
    pub end_hours: f64,
}

impl LstConfig {
    /// Check the endpoints shared by every way of building the constraint.
    pub fn validate(&self) -> Result<(), String> {
        for (name, value) in [
            ("start_hours", self.start_hours),
            ("end_hours", self.end_hours),
        ] {
            if !(0.0..=HOURS_PER_TURN).contains(&value) {
                return Err(format!("{name} must be between 0 and 24 sidereal hours"));
            }
        }
        if !self.is_full_day()
            && self.start_hours.rem_euclid(HOURS_PER_TURN)
                == self.end_hours.rem_euclid(HOURS_PER_TURN)
        {
            return Err(
                "start_hours and end_hours name the same instant, which leaves a window \
                 of zero width; use start_hours=0 and end_hours=24 for the whole sidereal day"
                    .to_string(),
            );
        }
        Ok(())
    }

    fn is_full_day(&self) -> bool {
        self.start_hours == 0.0 && self.end_hours == HOURS_PER_TURN
    }
}

impl ConstraintConfig for LstConfig {
    fn to_evaluator(&self) -> Box<dyn ConstraintEvaluator> {
        Box::new(LstEvaluator {
            start_hours: self.start_hours,
            end_hours: self.end_hours,
            full_day: self.is_full_day(),
        })
    }
}

/// Local apparent sidereal time in hours, in [0, 24).
///
/// Greenwich apparent sidereal time (IAU 2006 precession, IAU 2000A nutation)
/// plus the east-positive geodetic longitude of the observer.
pub fn local_apparent_sidereal_time_hours(time: &DateTime<Utc>, east_longitude_deg: f64) -> f64 {
    let (ut1_a, ut1_b) = datetime_to_jd_ut1(time);
    let (tt_a, tt_b) = datetime_to_jd_tt(time);
    let gast_rad = sofars::erst::gst06a(ut1_a, ut1_b, tt_a, tt_b);
    let hours = gast_rad.to_degrees() / 15.0 + east_longitude_deg / 15.0;
    // rem_euclid can round a tiny negative up to exactly 24.
    let wrapped = hours.rem_euclid(HOURS_PER_TURN);
    if wrapped >= HOURS_PER_TURN {
        0.0
    } else {
        wrapped
    }
}

/// Evaluator for the local sidereal time interval constraint.
struct LstEvaluator {
    start_hours: f64,
    end_hours: f64,
    full_day: bool,
}

impl LstEvaluator {
    /// Whether a local sidereal time in [0, 24) lies outside the window.
    fn outside(&self, lst_hours: f64) -> bool {
        if self.full_day {
            return false;
        }
        let start = self.start_hours.rem_euclid(HOURS_PER_TURN);
        let end = self.end_hours.rem_euclid(HOURS_PER_TURN);
        let inside = if start < end {
            lst_hours >= start && lst_hours <= end
        } else {
            // Wraps through 0 h.
            lst_hours >= start || lst_hours <= end
        };
        !inside
    }

    fn format_name(&self) -> String {
        format!(
            "LSTConstraint(start={}h, end={}h)",
            self.start_hours, self.end_hours
        )
    }

    /// Local sidereal time of the observer at each selected time.
    fn lst_hours(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        time_indices: Option<&[usize]>,
    ) -> PyResult<(Vec<DateTime<Utc>>, Vec<f64>)> {
        let (times, _lats, lons) = extract_latlon_data!(ephemeris, time_indices);
        let lst = times
            .iter()
            .zip(&lons)
            .map(|(time, &lon)| local_apparent_sidereal_time_hours(time, lon))
            .collect();
        Ok((times, lst))
    }

    fn broadcast_mask(&self, n_targets: usize, lst: &[f64]) -> Array2<bool> {
        let row: Vec<bool> = lst.iter().map(|&hours| self.outside(hours)).collect();
        Array2::from_shape_fn((n_targets, row.len()), |(_, t)| row[t])
    }
}

impl ConstraintEvaluator for LstEvaluator {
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
        let (_times, lst) = self.lst_hours(ephemeris, Some(&indices))?;
        let mask = lst.iter().map(|&hours| self.outside(hours)).collect();
        Ok(super::diagonal::DiagonalEvaluation::leaf(
            &self.name(),
            mask,
            HashMap::from([("lst_hours".to_string(), lst)]),
        ))
    }

    fn evaluate(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        _target_ra: f64,
        _target_dec: f64,
        time_indices: Option<&[usize]>,
    ) -> PyResult<ConstraintResult> {
        let (times, lst) = self.lst_hours(ephemeris, time_indices)?;
        let violations = track_violations(
            &times,
            |i| (self.outside(lst[i]), 1.0),
            |i, _| {
                format!(
                    "Local sidereal time {:.4} h outside window {} h to {} h",
                    lst[i], self.start_hours, self.end_hours
                )
            },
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
        _target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<Array2<bool>> {
        let (_times, lst) = self.lst_hours(ephemeris, time_indices)?;
        Ok(self.broadcast_mask(target_ras.len(), &lst))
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
        let (_times, lst) = self.lst_hours(ephemeris, time_indices)?;
        Ok(Some(self.broadcast_mask(target_unit_vectors.nrows(), &lst)))
    }

    fn compute_named_values(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        _target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<HashMap<String, Array2<f64>>> {
        let (_times, lst) = self.lst_hours(ephemeris, time_indices)?;
        let grid = Array2::from_shape_fn((target_ras.len(), lst.len()), |(_, t)| lst[t]);
        Ok(HashMap::from([("lst_hours".to_string(), grid)]))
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

    fn evaluator(start_hours: f64, end_hours: f64) -> LstEvaluator {
        let config = LstConfig {
            start_hours,
            end_hours,
        };
        config.validate().expect("valid window");
        LstEvaluator {
            start_hours,
            end_hours,
            full_day: config.is_full_day(),
        }
    }

    #[test]
    fn ordinary_interval_includes_both_endpoints() {
        let window = evaluator(2.0, 6.0);
        for inside in [2.0, 2.0001, 4.0, 5.9999, 6.0] {
            assert!(!window.outside(inside), "{inside} h should pass");
        }
        for outside in [0.0, 1.9999, 6.0001, 12.0, 23.9999] {
            assert!(window.outside(outside), "{outside} h should fail");
        }
    }

    #[test]
    fn wraparound_interval_crosses_zero_hours() {
        let window = evaluator(22.0, 2.0);
        for inside in [22.0, 23.0, 23.9999, 0.0, 1.0, 2.0] {
            assert!(!window.outside(inside), "{inside} h should pass");
        }
        for outside in [2.0001, 12.0, 21.9999] {
            assert!(window.outside(outside), "{outside} h should fail");
        }
    }

    #[test]
    fn twenty_four_hours_is_zero_hours() {
        // 22 h to 24 h ends at the instant 0 h, which is included.
        let to_midnight = evaluator(22.0, 24.0);
        assert!(!to_midnight.outside(23.5));
        assert!(!to_midnight.outside(0.0));
        assert!(to_midnight.outside(0.0001));
        assert!(to_midnight.outside(21.9));

        // 24 h to 2 h starts at the instant 0 h.
        let from_midnight = evaluator(24.0, 2.0);
        assert!(!from_midnight.outside(0.0));
        assert!(!from_midnight.outside(2.0));
        assert!(from_midnight.outside(23.9999));
    }

    #[test]
    fn zero_to_twenty_four_is_the_whole_day() {
        let window = evaluator(0.0, 24.0);
        for hours in [0.0, 6.0, 12.0, 18.0, 23.9999] {
            assert!(!window.outside(hours));
        }
    }

    #[test]
    fn validate_rejects_bad_endpoints() {
        let config = |start_hours, end_hours| LstConfig {
            start_hours,
            end_hours,
        };
        for (start, end) in [
            (-0.1, 2.0),
            (2.0, 24.1),
            (f64::NAN, 2.0),
            (2.0, f64::INFINITY),
        ] {
            assert!(config(start, end).validate().is_err());
        }
        // The same instant at both ends has zero width.
        for (start, end) in [(5.0, 5.0), (0.0, 0.0), (24.0, 24.0), (24.0, 0.0)] {
            assert!(config(start, end).validate().is_err());
        }
        assert!(config(0.0, 24.0).validate().is_ok());
        assert!(config(22.0, 2.0).validate().is_ok());
    }

    #[test]
    fn local_sidereal_time_adds_east_longitude() {
        use chrono::TimeZone;
        let time = Utc.with_ymd_and_hms(2024, 3, 20, 3, 0, 0).unwrap();
        let greenwich = local_apparent_sidereal_time_hours(&time, 0.0);
        let east = local_apparent_sidereal_time_hours(&time, 15.0);
        let west = local_apparent_sidereal_time_hours(&time, -15.0);
        let hour_ahead = (east - greenwich).rem_euclid(24.0);
        let hour_behind = (greenwich - west).rem_euclid(24.0);
        assert!((hour_ahead - 1.0).abs() < 1e-9);
        assert!((hour_behind - 1.0).abs() < 1e-9);
        assert!((0.0..24.0).contains(&greenwich));
    }
}
