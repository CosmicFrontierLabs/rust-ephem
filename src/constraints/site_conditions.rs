/// Site-condition constraint implementation: seeing, transparency and
/// precipitable water vapour limits evaluated against supplied samples.
use super::core::{ConstraintConfig, ConstraintEvaluator, ConstraintResult, ConstraintViolation};
use chrono::{DateTime, Utc};
use ndarray::Array2;
use pyo3::PyResult;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Sky transparency, ordered from worst to best.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Transparency {
    /// Thin cloud: extinction is present and variable.
    ThinCloud,
    /// Clear: no visible cloud, but extinction is not guaranteed stable.
    Clear,
    /// Photometric: clear with stable extinction, fit for absolute photometry.
    Photometric,
}

impl Transparency {
    /// Position on the scale: 0 thin cloud, 1 clear, 2 photometric.
    fn rank(self) -> f64 {
        match self {
            Transparency::ThinCloud => 0.0,
            Transparency::Clear => 1.0,
            Transparency::Photometric => 2.0,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Transparency::ThinCloud => "thin_cloud",
            Transparency::Clear => "clear",
            Transparency::Photometric => "photometric",
        }
    }
}

/// Whether a sample was measured or forecast. Carried for the caller; it does
/// not affect evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SampleSource {
    Measured,
    Forecast,
}

/// One measured or forecast set of conditions at a site.
///
/// The sample is valid over the half-open interval
/// `valid_from <= t < valid_until`. It may carry any subset of the three
/// quantities; a quantity it omits is simply not provided by this sample.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SiteConditionSample {
    /// Start of validity (inclusive).
    pub valid_from: DateTime<Utc>,
    /// End of validity (exclusive).
    pub valid_until: DateTime<Utc>,
    /// Seeing as image full width at half maximum, in arcseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seeing_arcsec: Option<f64>,
    /// Sky transparency.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transparency: Option<Transparency>,
    /// Precipitable water vapour as column depth, in millimetres.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pwv_mm: Option<f64>,
    /// Site the sample belongs to. A sample naming a different site from the
    /// constraint is ignored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub site: Option<String>,
    /// Whether the sample was measured or forecast.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<SampleSource>,
}

/// Configuration for the site-conditions constraint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SiteConditionsConfig {
    /// Largest acceptable seeing FWHM in arcseconds (inclusive).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_seeing_arcsec: Option<f64>,
    /// Worst acceptable transparency (inclusive).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_transparency: Option<Transparency>,
    /// Largest acceptable precipitable water vapour in millimetres (inclusive).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_pwv_mm: Option<f64>,
    /// Site the limits apply to. When set, samples naming another site are
    /// ignored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub site: Option<String>,
    /// Measured or forecast conditions to evaluate the limits against.
    #[serde(default)]
    pub samples: Vec<SiteConditionSample>,
}

impl SiteConditionsConfig {
    /// Check the limits and samples shared by every way of building the constraint.
    pub fn validate(&self) -> Result<(), String> {
        if self.max_seeing_arcsec.is_none()
            && self.min_transparency.is_none()
            && self.max_pwv_mm.is_none()
        {
            return Err(
                "at least one of max_seeing_arcsec, min_transparency or max_pwv_mm is required"
                    .to_string(),
            );
        }
        if self
            .max_seeing_arcsec
            .is_some_and(|v| !(v.is_finite() && v > 0.0))
        {
            return Err("max_seeing_arcsec must be a finite number greater than 0".to_string());
        }
        if self
            .max_pwv_mm
            .is_some_and(|v| !(v.is_finite() && v >= 0.0))
        {
            return Err("max_pwv_mm must be a finite number of at least 0".to_string());
        }
        for (index, sample) in self.samples.iter().enumerate() {
            if sample.valid_until <= sample.valid_from {
                return Err(format!(
                    "samples[{index}]: valid_until must be later than valid_from"
                ));
            }
            if sample.seeing_arcsec.is_none()
                && sample.transparency.is_none()
                && sample.pwv_mm.is_none()
            {
                return Err(format!(
                    "samples[{index}]: at least one of seeing_arcsec, transparency or pwv_mm is required"
                ));
            }
            if sample
                .seeing_arcsec
                .is_some_and(|v| !(v.is_finite() && v > 0.0))
            {
                return Err(format!(
                    "samples[{index}]: seeing_arcsec must be a finite number greater than 0"
                ));
            }
            if sample.pwv_mm.is_some_and(|v| !(v.is_finite() && v >= 0.0)) {
                return Err(format!(
                    "samples[{index}]: pwv_mm must be a finite number of at least 0"
                ));
            }
        }
        Ok(())
    }
}

impl ConstraintConfig for SiteConditionsConfig {
    fn to_evaluator(&self) -> Box<dyn ConstraintEvaluator> {
        Box::new(SiteConditionsEvaluator {
            config: self.clone(),
        })
    }
}

// Reasons a sample of time is violated. Several can hold at once.
const SEEING_EXCEEDED: u8 = 1;
const SEEING_MISSING: u8 = 1 << 1;
const TRANSPARENCY_BELOW: u8 = 1 << 2;
const TRANSPARENCY_MISSING: u8 = 1 << 3;
const PWV_EXCEEDED: u8 = 1 << 4;
const PWV_MISSING: u8 = 1 << 5;
const ANY_MISSING: u8 = SEEING_MISSING | TRANSPARENCY_MISSING | PWV_MISSING;

/// The conditions in force at one time, and how they compare with the limits.
#[derive(Debug, Clone, Copy)]
struct Conditions {
    seeing_arcsec: Option<f64>,
    transparency: Option<Transparency>,
    pwv_mm: Option<f64>,
    /// Bitmask of the reasons the limits are not established as met.
    reasons: u8,
}

/// Evaluator for the site-conditions constraint.
struct SiteConditionsEvaluator {
    config: SiteConditionsConfig,
}

impl SiteConditionsEvaluator {
    /// The value of one quantity in force at `time`.
    ///
    /// Among the samples that belong to this site, provide the quantity and
    /// are valid at `time`, the one whose validity began most recently wins;
    /// a tie goes to the sample listed later.
    fn value_at<T: Copy>(
        &self,
        time: &DateTime<Utc>,
        quantity: impl Fn(&SiteConditionSample) -> Option<T>,
    ) -> Option<T> {
        let mut best: Option<(DateTime<Utc>, T)> = None;
        for sample in &self.config.samples {
            if let (Some(wanted), Some(given)) = (&self.config.site, &sample.site) {
                if wanted != given {
                    continue;
                }
            }
            if *time < sample.valid_from || *time >= sample.valid_until {
                continue;
            }
            let Some(value) = quantity(sample) else {
                continue;
            };
            if best.is_none_or(|(from, _)| sample.valid_from >= from) {
                best = Some((sample.valid_from, value));
            }
        }
        best.map(|(_, value)| value)
    }

    fn conditions_at(&self, time: &DateTime<Utc>) -> Conditions {
        let seeing_arcsec = self.value_at(time, |s| s.seeing_arcsec);
        let transparency = self.value_at(time, |s| s.transparency);
        let pwv_mm = self.value_at(time, |s| s.pwv_mm);

        let mut reasons = 0;
        if let Some(limit) = self.config.max_seeing_arcsec {
            match seeing_arcsec {
                Some(value) if value > limit => reasons |= SEEING_EXCEEDED,
                Some(_) => {}
                None => reasons |= SEEING_MISSING,
            }
        }
        if let Some(limit) = self.config.min_transparency {
            match transparency {
                Some(value) if value < limit => reasons |= TRANSPARENCY_BELOW,
                Some(_) => {}
                None => reasons |= TRANSPARENCY_MISSING,
            }
        }
        if let Some(limit) = self.config.max_pwv_mm {
            match pwv_mm {
                Some(value) if value > limit => reasons |= PWV_EXCEEDED,
                Some(_) => {}
                None => reasons |= PWV_MISSING,
            }
        }
        Conditions {
            seeing_arcsec,
            transparency,
            pwv_mm,
            reasons,
        }
    }

    fn conditions(&self, times: &[DateTime<Utc>]) -> Vec<Conditions> {
        times.iter().map(|time| self.conditions_at(time)).collect()
    }

    fn describe(&self, conditions: &Conditions) -> String {
        const MISSING: &str = "sample missing or outside its validity period";
        let mut parts = Vec::new();
        let reasons = conditions.reasons;
        if reasons & SEEING_EXCEEDED != 0 {
            parts.push(format!(
                "seeing {} arcsec exceeds limit {} arcsec",
                conditions.seeing_arcsec.unwrap_or(f64::NAN),
                self.config.max_seeing_arcsec.unwrap_or(f64::NAN)
            ));
        }
        if reasons & SEEING_MISSING != 0 {
            parts.push(format!("seeing {MISSING}"));
        }
        if reasons & TRANSPARENCY_BELOW != 0 {
            parts.push(format!(
                "transparency {} is below required {}",
                conditions.transparency.map_or("unknown", |t| t.label()),
                self.config
                    .min_transparency
                    .map_or("unknown", |t| t.label())
            ));
        }
        if reasons & TRANSPARENCY_MISSING != 0 {
            parts.push(format!("transparency {MISSING}"));
        }
        if reasons & PWV_EXCEEDED != 0 {
            parts.push(format!(
                "PWV {} mm exceeds limit {} mm",
                conditions.pwv_mm.unwrap_or(f64::NAN),
                self.config.max_pwv_mm.unwrap_or(f64::NAN)
            ));
        }
        if reasons & PWV_MISSING != 0 {
            parts.push(format!("PWV {MISSING}"));
        }
        format!("Site conditions: {}", parts.join("; "))
    }

    /// Violation windows, split wherever the reason changes so that each
    /// description holds for its whole window.
    fn violations(
        &self,
        times: &[DateTime<Utc>],
        conditions: &[Conditions],
    ) -> Vec<ConstraintViolation> {
        let mut violations = Vec::new();
        let mut start: Option<usize> = None;
        for i in 0..=times.len() {
            let reasons = conditions.get(i).map_or(0, |c| c.reasons);
            if let Some(begin) = start {
                if reasons != conditions[begin].reasons {
                    violations.push(ConstraintViolation {
                        start_time_internal: times[begin],
                        end_time_internal: times[i - 1],
                        max_severity: 1.0,
                        description: self.describe(&conditions[begin]),
                    });
                    start = None;
                }
            }
            if start.is_none() && reasons != 0 {
                start = Some(i);
            }
        }
        violations
    }

    fn format_name(&self) -> String {
        let mut parts = Vec::new();
        if let Some(limit) = self.config.max_seeing_arcsec {
            parts.push(format!("max_seeing={limit}arcsec"));
        }
        if let Some(limit) = self.config.min_transparency {
            parts.push(format!("min_transparency={}", limit.label()));
        }
        if let Some(limit) = self.config.max_pwv_mm {
            parts.push(format!("max_pwv={limit}mm"));
        }
        format!("SiteConditionsConstraint({})", parts.join(", "))
    }

    /// Per-time values reported alongside the mask.
    ///
    /// Each quantity is NaN where no valid sample provides it. A `*_missing`
    /// flag is 1 where a limit is set but no valid sample provides that
    /// quantity, which is what makes the limit impossible to establish.
    fn named_rows(conditions: &[Conditions]) -> [(&'static str, Vec<f64>); 7] {
        let flag = |bits: u8| -> Vec<f64> {
            conditions
                .iter()
                .map(|c| f64::from(u8::from(c.reasons & bits != 0)))
                .collect()
        };
        [
            (
                "seeing_arcsec",
                conditions
                    .iter()
                    .map(|c| c.seeing_arcsec.unwrap_or(f64::NAN))
                    .collect(),
            ),
            (
                "transparency_rank",
                conditions
                    .iter()
                    .map(|c| c.transparency.map_or(f64::NAN, Transparency::rank))
                    .collect(),
            ),
            (
                "pwv_mm",
                conditions
                    .iter()
                    .map(|c| c.pwv_mm.unwrap_or(f64::NAN))
                    .collect(),
            ),
            ("seeing_missing", flag(SEEING_MISSING)),
            ("transparency_missing", flag(TRANSPARENCY_MISSING)),
            ("pwv_missing", flag(PWV_MISSING)),
            ("site_conditions_missing", flag(ANY_MISSING)),
        ]
    }

    fn broadcast_mask(n_targets: usize, conditions: &[Conditions]) -> Array2<bool> {
        Array2::from_shape_fn((n_targets, conditions.len()), |(_, t)| {
            conditions[t].reasons != 0
        })
    }
}

impl ConstraintEvaluator for SiteConditionsEvaluator {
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
        let times = ephemeris.get_times_at_indices(Some(&indices))?;
        let conditions = self.conditions(&times);
        let mask = conditions.iter().map(|c| c.reasons != 0).collect();
        let values = Self::named_rows(&conditions)
            .into_iter()
            .map(|(name, row)| (name.to_string(), row))
            .collect();
        Ok(super::diagonal::DiagonalEvaluation::leaf(
            &self.name(),
            mask,
            values,
        ))
    }

    fn evaluate(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        _target_ra: f64,
        _target_dec: f64,
        time_indices: Option<&[usize]>,
    ) -> PyResult<ConstraintResult> {
        let times = ephemeris.get_times_at_indices(time_indices)?;
        let conditions = self.conditions(&times);
        let violations = self.violations(&times, &conditions);
        let all_satisfied = violations.is_empty();
        Ok(ConstraintResult::new(
            violations,
            all_satisfied,
            self.format_name(),
            times.to_vec(),
        ))
    }

    fn in_constraint_batch(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        _target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<Array2<bool>> {
        let times = ephemeris.get_times_at_indices(time_indices)?;
        let conditions = self.conditions(&times);
        Ok(Self::broadcast_mask(target_ras.len(), &conditions))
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
        let times = ephemeris.get_times_at_indices(time_indices)?;
        let conditions = self.conditions(&times);
        Ok(Some(Self::broadcast_mask(
            target_unit_vectors.nrows(),
            &conditions,
        )))
    }

    fn compute_named_values(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        _target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<HashMap<String, Array2<f64>>> {
        let times = ephemeris.get_times_at_indices(time_indices)?;
        let conditions = self.conditions(&times);
        let n_targets = target_ras.len();
        Ok(Self::named_rows(&conditions)
            .into_iter()
            .map(|(name, row)| {
                (
                    name.to_string(),
                    Array2::from_shape_fn((n_targets, row.len()), |(_, t)| row[t]),
                )
            })
            .collect())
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
    use chrono::TimeZone;

    fn at(hour: u32, minute: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2024, 3, 20, hour, minute, 0).unwrap()
    }

    fn sample(from: DateTime<Utc>, until: DateTime<Utc>) -> SiteConditionSample {
        SiteConditionSample {
            valid_from: from,
            valid_until: until,
            seeing_arcsec: None,
            transparency: None,
            pwv_mm: None,
            site: None,
            source: None,
        }
    }

    fn limits() -> SiteConditionsConfig {
        SiteConditionsConfig {
            max_seeing_arcsec: None,
            min_transparency: None,
            max_pwv_mm: None,
            site: None,
            samples: Vec::new(),
        }
    }

    fn reasons(config: &SiteConditionsConfig, time: DateTime<Utc>) -> u8 {
        config.validate().expect("valid config");
        SiteConditionsEvaluator {
            config: config.clone(),
        }
        .conditions_at(&time)
        .reasons
    }

    #[test]
    fn seeing_limit_is_inclusive() {
        for (seeing, expected) in [(0.7, 0), (0.8, 0), (0.9, SEEING_EXCEEDED)] {
            let mut config = limits();
            config.max_seeing_arcsec = Some(0.8);
            config.samples.push(SiteConditionSample {
                seeing_arcsec: Some(seeing),
                ..sample(at(3, 0), at(4, 0))
            });
            assert_eq!(reasons(&config, at(3, 30)), expected, "seeing {seeing}");
        }
    }

    #[test]
    fn transparency_scale_is_ordered() {
        assert!(Transparency::ThinCloud < Transparency::Clear);
        assert!(Transparency::Clear < Transparency::Photometric);
        for (transparency, expected) in [
            (Transparency::ThinCloud, TRANSPARENCY_BELOW),
            (Transparency::Clear, 0),
            (Transparency::Photometric, 0),
        ] {
            let mut config = limits();
            config.min_transparency = Some(Transparency::Clear);
            config.samples.push(SiteConditionSample {
                transparency: Some(transparency),
                ..sample(at(3, 0), at(4, 0))
            });
            assert_eq!(reasons(&config, at(3, 30)), expected);
        }
    }

    #[test]
    fn pwv_limit_is_inclusive() {
        for (pwv, expected) in [(1.0, 0), (2.0, 0), (2.1, PWV_EXCEEDED)] {
            let mut config = limits();
            config.max_pwv_mm = Some(2.0);
            config.samples.push(SiteConditionSample {
                pwv_mm: Some(pwv),
                ..sample(at(3, 0), at(4, 0))
            });
            assert_eq!(reasons(&config, at(3, 30)), expected, "pwv {pwv}");
        }
    }

    #[test]
    fn validity_is_half_open() {
        let mut config = limits();
        config.max_seeing_arcsec = Some(0.8);
        config.samples.push(SiteConditionSample {
            seeing_arcsec: Some(0.7),
            ..sample(at(3, 0), at(4, 0))
        });
        assert_eq!(reasons(&config, at(2, 59)), SEEING_MISSING);
        assert_eq!(reasons(&config, at(3, 0)), 0);
        assert_eq!(reasons(&config, at(3, 59)), 0);
        assert_eq!(reasons(&config, at(4, 0)), SEEING_MISSING);
    }

    #[test]
    fn missing_quantity_cannot_establish_a_combined_limit() {
        let mut config = limits();
        config.max_seeing_arcsec = Some(0.8);
        config.max_pwv_mm = Some(2.0);
        config.samples.push(SiteConditionSample {
            seeing_arcsec: Some(0.7),
            ..sample(at(3, 0), at(4, 0))
        });
        assert_eq!(reasons(&config, at(3, 30)), PWV_MISSING);
        // With no samples at all, both are missing.
        config.samples.clear();
        assert_eq!(reasons(&config, at(3, 30)), SEEING_MISSING | PWV_MISSING);
    }

    #[test]
    fn quantities_resolve_independently_and_latest_wins() {
        let mut config = limits();
        config.max_seeing_arcsec = Some(0.8);
        config.max_pwv_mm = Some(2.0);
        config.samples.push(SiteConditionSample {
            seeing_arcsec: Some(0.7),
            pwv_mm: Some(1.5),
            ..sample(at(3, 0), at(6, 0))
        });
        // A later seeing-only sample overrides seeing but leaves PWV in force.
        config.samples.push(SiteConditionSample {
            seeing_arcsec: Some(1.2),
            ..sample(at(4, 0), at(5, 0))
        });
        assert_eq!(reasons(&config, at(3, 30)), 0);
        assert_eq!(reasons(&config, at(4, 30)), SEEING_EXCEEDED);
        assert_eq!(reasons(&config, at(5, 30)), 0);
    }

    #[test]
    fn samples_for_another_site_are_ignored() {
        let mut config = limits();
        config.max_seeing_arcsec = Some(0.8);
        config.site = Some("north".to_string());
        config.samples.push(SiteConditionSample {
            seeing_arcsec: Some(0.7),
            site: Some("south".to_string()),
            ..sample(at(3, 0), at(4, 0))
        });
        assert_eq!(reasons(&config, at(3, 30)), SEEING_MISSING);
        config.samples[0].site = Some("north".to_string());
        assert_eq!(reasons(&config, at(3, 30)), 0);
        // A sample that names no site applies to any site.
        config.samples[0].site = None;
        assert_eq!(reasons(&config, at(3, 30)), 0);
    }

    #[test]
    fn violation_windows_split_when_the_reason_changes() {
        let mut config = limits();
        config.max_seeing_arcsec = Some(0.8);
        config.samples.push(SiteConditionSample {
            seeing_arcsec: Some(0.9),
            ..sample(at(3, 0), at(3, 20))
        });
        config.samples.push(SiteConditionSample {
            seeing_arcsec: Some(0.7),
            ..sample(at(3, 40), at(3, 50))
        });
        let evaluator = SiteConditionsEvaluator {
            config: config.clone(),
        };
        let times: Vec<_> = (0..6).map(|i| at(3, i * 10)).collect();
        let conditions = evaluator.conditions(&times);
        let violations = evaluator.violations(&times, &conditions);
        // 3:00-3:10 exceeded, 3:20-3:30 missing, 3:40 fine, 3:50 missing.
        assert_eq!(violations.len(), 3);
        assert_eq!(violations[0].start_time_internal, at(3, 0));
        assert_eq!(violations[0].end_time_internal, at(3, 10));
        assert!(violations[0].description.contains("exceeds"));
        assert_eq!(violations[1].start_time_internal, at(3, 20));
        assert_eq!(violations[1].end_time_internal, at(3, 30));
        assert!(violations[1].description.contains("missing"));
        assert_eq!(violations[2].start_time_internal, at(3, 50));
        assert_eq!(violations[2].end_time_internal, at(3, 50));
    }

    #[test]
    fn validate_rejects_bad_configs() {
        assert!(limits().validate().is_err());

        let mut negative = limits();
        negative.max_seeing_arcsec = Some(0.0);
        assert!(negative.validate().is_err());

        let mut bad_pwv = limits();
        bad_pwv.max_pwv_mm = Some(f64::NAN);
        assert!(bad_pwv.validate().is_err());

        let mut inverted = limits();
        inverted.max_pwv_mm = Some(2.0);
        inverted.samples.push(SiteConditionSample {
            pwv_mm: Some(1.0),
            ..sample(at(4, 0), at(3, 0))
        });
        assert!(inverted.validate().is_err());

        let mut empty_sample = limits();
        empty_sample.max_pwv_mm = Some(2.0);
        empty_sample.samples.push(sample(at(3, 0), at(4, 0)));
        assert!(empty_sample.validate().is_err());
    }
}
