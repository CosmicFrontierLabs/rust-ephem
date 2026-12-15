/// Sky-background constraint implementation: a surface-brightness limit in
/// mag/arcsec² and a limit relative to zodiacal light, evaluated against
/// supplied samples.
use super::core::{ConstraintConfig, ConstraintEvaluator, ConstraintResult, ConstraintViolation};
use chrono::{DateTime, Utc};
use ndarray::Array2;
use pyo3::PyResult;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// How the zodiacal reference brightness in the denominator is obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ZodiReference {
    /// Each sample supplies `zodi_brightness` for its own direction and time.
    #[default]
    Sample,
    /// One value, `zodi_reference_brightness`, for every direction and time.
    Constant,
}

/// Whether a sample was measured or modelled. Carried for the caller; it does
/// not affect evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SampleSource {
    Measured,
    Forecast,
    Model,
}

/// What evaluating does when no samples at all were supplied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WithoutSamples {
    /// Evaluating is an error.
    #[default]
    Raise,
    /// The constraint is bypassed: it is satisfied for every target and time.
    Pass,
}

/// One measured or modelled sky brightness in a band.
///
/// Valid over the half-open interval `valid_from <= t < valid_until`. Either
/// bound may be left out: without `valid_from` it has always been valid, and
/// without `valid_until` it never expires. When
/// `ra_deg`, `dec_deg` and `radius_deg` are given, it applies only to targets
/// within `radius_deg` of that direction; otherwise it applies to any target.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkyBrightnessSample {
    /// Start of validity (inclusive).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_from: Option<DateTime<Utc>>,
    /// End of validity (exclusive).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_until: Option<DateTime<Utc>>,
    /// Observing band the values are in.
    pub band: String,
    /// Total sky surface brightness in mag/arcsec².
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sky_mag_arcsec2: Option<f64>,
    /// Total sky surface brightness in the constraint's linear unit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sky_brightness: Option<f64>,
    /// Zodiacal-light surface brightness in the constraint's linear unit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zodi_brightness: Option<f64>,
    /// Right ascension of the direction the sample describes, in degrees.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ra_deg: Option<f64>,
    /// Declination of the direction the sample describes, in degrees.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dec_deg: Option<f64>,
    /// Angular radius around the direction within which the sample applies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius_deg: Option<f64>,
    /// Whether the sample was measured, forecast or modelled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<SampleSource>,
}

/// Configuration for the sky-background constraint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkyBackgroundConfig {
    /// Observing band the limits are stated in. Samples in another band are ignored.
    pub band: String,
    /// The sky may be no brighter than this many mag/arcsec². Larger
    /// magnitudes are fainter, so the limit is met when the sky's magnitude
    /// is greater than or equal to it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_sky_mag_arcsec2: Option<f64>,
    /// Largest allowed ratio of sky brightness to the zodiacal reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_zodi_ratio: Option<f64>,
    /// How the zodiacal reference is obtained.
    #[serde(default)]
    pub zodi_reference: ZodiReference,
    /// The constant zodiacal reference, in `brightness_unit`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zodi_reference_brightness: Option<f64>,
    /// Linear surface-brightness unit of `sky_brightness`, `zodi_brightness`
    /// and `zodi_reference_brightness`, for example "MJy/sr".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub brightness_unit: Option<String>,
    /// What evaluating does when no samples at all were supplied. Once any
    /// sample is supplied, a target and time that none covers is always an
    /// error.
    #[serde(default)]
    pub without_samples: WithoutSamples,
    /// Measured or modelled sky brightness to evaluate the limits against.
    #[serde(default)]
    pub samples: Vec<SkyBrightnessSample>,
}

impl SkyBackgroundConfig {
    /// Check the limits and samples shared by every way of building the constraint.
    pub fn validate(&self) -> Result<(), String> {
        if self.band.trim().is_empty() {
            return Err("band must not be empty".to_string());
        }
        if self.min_sky_mag_arcsec2.is_none() && self.max_zodi_ratio.is_none() {
            return Err(
                "at least one of min_sky_mag_arcsec2 or max_zodi_ratio is required".to_string(),
            );
        }
        if self.min_sky_mag_arcsec2.is_some_and(|v| !v.is_finite()) {
            return Err("min_sky_mag_arcsec2 must be a finite number".to_string());
        }
        if self
            .max_zodi_ratio
            .is_some_and(|v| !(v.is_finite() && v > 0.0))
        {
            return Err("max_zodi_ratio must be a finite number greater than 0".to_string());
        }
        if self
            .zodi_reference_brightness
            .is_some_and(|v| !(v.is_finite() && v >= 0.0))
        {
            return Err(
                "zodi_reference_brightness must be a finite number of at least 0".to_string(),
            );
        }
        if self.max_zodi_ratio.is_some() {
            if self
                .brightness_unit
                .as_ref()
                .is_none_or(|unit| unit.trim().is_empty())
            {
                return Err("brightness_unit is required with max_zodi_ratio".to_string());
            }
            if self.zodi_reference == ZodiReference::Constant
                && self.zodi_reference_brightness.is_none()
            {
                return Err(
                    "zodi_reference_brightness is required when zodi_reference is 'constant'"
                        .to_string(),
                );
            }
        }
        for (index, sample) in self.samples.iter().enumerate() {
            let fail = |message: &str| Err(format!("samples[{index}]: {message}"));
            if matches!(
                (sample.valid_from, sample.valid_until),
                (Some(from), Some(until)) if until <= from
            ) {
                return fail("valid_until must be later than valid_from");
            }
            if sample.band.trim().is_empty() {
                return fail("band must not be empty");
            }
            if sample.sky_mag_arcsec2.is_none()
                && sample.sky_brightness.is_none()
                && sample.zodi_brightness.is_none()
            {
                return fail(
                    "at least one of sky_mag_arcsec2, sky_brightness or zodi_brightness is required",
                );
            }
            if sample.sky_mag_arcsec2.is_some_and(|v| !v.is_finite()) {
                return fail("sky_mag_arcsec2 must be a finite number");
            }
            for (name, value) in [
                ("sky_brightness", sample.sky_brightness),
                ("zodi_brightness", sample.zodi_brightness),
            ] {
                if value.is_some_and(|v| !(v.is_finite() && v >= 0.0)) {
                    return fail(&format!("{name} must be a finite number of at least 0"));
                }
            }
            match (sample.ra_deg, sample.dec_deg, sample.radius_deg) {
                (None, None, None) => {}
                (Some(ra), Some(dec), Some(radius)) => {
                    if !(ra.is_finite() && (0.0..=360.0).contains(&ra)) {
                        return fail("ra_deg must be between 0 and 360");
                    }
                    if !(dec.is_finite() && (-90.0..=90.0).contains(&dec)) {
                        return fail("dec_deg must be between -90 and 90");
                    }
                    if !(radius.is_finite() && radius > 0.0 && radius <= 180.0) {
                        return fail("radius_deg must be greater than 0 and at most 180");
                    }
                }
                _ => return fail("ra_deg, dec_deg and radius_deg must be given together"),
            }
        }
        Ok(())
    }
}

impl ConstraintConfig for SkyBackgroundConfig {
    fn to_evaluator(&self) -> Box<dyn ConstraintEvaluator> {
        Box::new(SkyBackgroundEvaluator {
            config: self.clone(),
        })
    }
}

// Reasons the limits are not met. Several can hold at once. The `UNEVALUABLE`
// ones are never reported as a violation: evaluating a target and time that
// has one is an error, see `Uncovered`.
const TOO_BRIGHT: u8 = 1;
const SKY_MAG_MISSING: u8 = 1 << 1;
const RATIO_EXCEEDED: u8 = 1 << 2;
const SKY_BRIGHTNESS_MISSING: u8 = 1 << 3;
const ZODI_REFERENCE_MISSING: u8 = 1 << 4;
const ZODI_REFERENCE_ZERO: u8 = 1 << 5;
const UNEVALUABLE: u8 =
    SKY_MAG_MISSING | SKY_BRIGHTNESS_MISSING | ZODI_REFERENCE_MISSING | ZODI_REFERENCE_ZERO;

/// The sky in force for one target at one time, compared with the limits.
#[derive(Debug, Clone, Copy)]
struct Sky {
    sky_mag_arcsec2: Option<f64>,
    sky_brightness: Option<f64>,
    zodi_brightness: Option<f64>,
    /// `sky_brightness / zodi_brightness`, when both exist and the reference is not zero.
    ratio: Option<f64>,
    /// Bitmask of the reasons the limits are not established as met.
    reasons: u8,
}

/// The evaluated targets and times at which a limit could not be judged.
///
/// A limit can only be judged against a sample that is valid at that time and
/// covers that target, so it is an error for any evaluated cell to lack one:
/// the caller did not supply the data the constraint requires. Nothing is
/// evaluated then, rather than reporting the target as blocked.
#[derive(Default)]
struct Uncovered {
    cells: usize,
    uncovered: usize,
    reasons: u8,
    /// Earliest uncovered time, with the first target found uncovered then.
    first: Option<(DateTime<Utc>, f64, f64)>,
    last: Option<DateTime<Utc>>,
}

impl Uncovered {
    /// Record one evaluated cell and hand it back.
    fn note(&mut self, sky: Sky, time: &DateTime<Utc>, ra: f64, dec: f64) -> Sky {
        self.cells += 1;
        let reasons = sky.reasons & UNEVALUABLE;
        if reasons != 0 {
            self.uncovered += 1;
            self.reasons |= reasons;
            if self.first.is_none_or(|(first, _, _)| *time < first) {
                self.first = Some((*time, ra, dec));
            }
            if self.last.is_none_or(|last| *time > last) {
                self.last = Some(*time);
            }
        }
        sky
    }
}

/// Angular separation of two directions, in degrees.
fn separation_deg(ra1: f64, dec1: f64, ra2: f64, dec2: f64) -> f64 {
    let (ra1, dec1, ra2, dec2) = (
        ra1.to_radians(),
        dec1.to_radians(),
        ra2.to_radians(),
        dec2.to_radians(),
    );
    let half_dec = ((dec2 - dec1) / 2.0).sin();
    let half_ra = ((ra2 - ra1) / 2.0).sin();
    let a = half_dec * half_dec + dec1.cos() * dec2.cos() * half_ra * half_ra;
    (2.0 * a.sqrt().min(1.0).asin()).to_degrees()
}

/// Evaluator for the sky-background constraint.
struct SkyBackgroundEvaluator {
    config: SkyBackgroundConfig,
}

impl SkyBackgroundEvaluator {
    /// Whether any sample is tied to a direction, which makes the result
    /// depend on the target.
    fn has_directional_samples(&self) -> bool {
        self.config.samples.iter().any(|s| s.radius_deg.is_some())
    }

    /// The value of one quantity in force for a target at `time`.
    ///
    /// Among the samples in the constraint's band that provide the quantity,
    /// are valid at `time` and cover the target's direction, the one whose
    /// validity began most recently wins; a tie goes to the sample listed later.
    fn value_at(
        &self,
        time: &DateTime<Utc>,
        ra: f64,
        dec: f64,
        quantity: impl Fn(&SkyBrightnessSample) -> Option<f64>,
    ) -> Option<f64> {
        // A sample with no `valid_from` began before any that has one, so a
        // dated sample always overrides it: `None < Some(_)`.
        let mut best: Option<(Option<DateTime<Utc>>, f64)> = None;
        for sample in &self.config.samples {
            if sample.band != self.config.band {
                continue;
            }
            if sample.valid_from.is_some_and(|from| *time < from)
                || sample.valid_until.is_some_and(|until| *time >= until)
            {
                continue;
            }
            if let (Some(sample_ra), Some(sample_dec), Some(radius)) =
                (sample.ra_deg, sample.dec_deg, sample.radius_deg)
            {
                if separation_deg(ra, dec, sample_ra, sample_dec) > radius {
                    continue;
                }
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

    /// Whether the limits are skipped because no samples were supplied and
    /// the constraint is set to pass then.
    fn bypassed(&self) -> bool {
        self.config.samples.is_empty() && self.config.without_samples == WithoutSamples::Pass
    }

    fn sky_at(&self, time: &DateTime<Utc>, ra: f64, dec: f64) -> Sky {
        if self.bypassed() {
            // Nothing is judged: no values and no limit unmet.
            return Sky {
                sky_mag_arcsec2: None,
                sky_brightness: None,
                zodi_brightness: None,
                ratio: None,
                reasons: 0,
            };
        }
        let sky_mag_arcsec2 = self.value_at(time, ra, dec, |s| s.sky_mag_arcsec2);
        let sky_brightness = self.value_at(time, ra, dec, |s| s.sky_brightness);
        let zodi_brightness = match self.config.zodi_reference {
            ZodiReference::Sample => self.value_at(time, ra, dec, |s| s.zodi_brightness),
            ZodiReference::Constant => self.config.zodi_reference_brightness,
        };
        let ratio = match (sky_brightness, zodi_brightness) {
            (Some(sky), Some(zodi)) if zodi > 0.0 => Some(sky / zodi),
            _ => None,
        };

        let mut reasons = 0;
        if let Some(limit) = self.config.min_sky_mag_arcsec2 {
            match sky_mag_arcsec2 {
                // Larger magnitudes are fainter: brighter than the limit is smaller.
                Some(value) if value < limit => reasons |= TOO_BRIGHT,
                Some(_) => {}
                None => reasons |= SKY_MAG_MISSING,
            }
        }
        if let Some(limit) = self.config.max_zodi_ratio {
            if sky_brightness.is_none() {
                reasons |= SKY_BRIGHTNESS_MISSING;
            }
            match zodi_brightness {
                None => reasons |= ZODI_REFERENCE_MISSING,
                Some(zodi) if zodi <= 0.0 => reasons |= ZODI_REFERENCE_ZERO,
                Some(_) => {}
            }
            if ratio.is_some_and(|value| value > limit) {
                reasons |= RATIO_EXCEEDED;
            }
        }
        Sky {
            sky_mag_arcsec2,
            sky_brightness,
            zodi_brightness,
            ratio,
            reasons,
        }
    }

    /// The sky for one target at every time, recording what could not be judged.
    fn row(
        &self,
        times: &[DateTime<Utc>],
        ra: f64,
        dec: f64,
        uncovered: &mut Uncovered,
    ) -> Vec<Sky> {
        times
            .iter()
            .map(|time| uncovered.note(self.sky_at(time, ra, dec), time, ra, dec))
            .collect()
    }

    /// The error for cells that could not be judged, if there were any.
    fn require_covered(&self, uncovered: &Uncovered) -> Result<(), String> {
        let (Some((first, ra, dec)), Some(last)) = (uncovered.first, uncovered.last) else {
            return Ok(());
        };
        let band = &self.config.band;
        let mut missing = Vec::new();
        if uncovered.reasons & SKY_MAG_MISSING != 0 {
            missing.push("sky_mag_arcsec2");
        }
        if uncovered.reasons & SKY_BRIGHTNESS_MISSING != 0 {
            missing.push("sky_brightness");
        }
        if uncovered.reasons & ZODI_REFERENCE_MISSING != 0 {
            missing.push("zodi_brightness");
        }
        let mut problems = Vec::new();
        if !missing.is_empty() {
            problems.push(format!(
                "no valid {band} sample provides {}",
                missing.join(", ")
            ));
        }
        if uncovered.reasons & ZODI_REFERENCE_ZERO != 0 {
            problems.push(format!(
                "the {band} zodiacal reference is zero, so no ratio to it exists"
            ));
        }
        let stamp = |time: DateTime<Utc>| time.to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
        let extent = if self.has_directional_samples() {
            format!(
                "{} of {} evaluated target and time pairs (first {} at ra={ra}, dec={dec}, last {})",
                uncovered.uncovered,
                uncovered.cells,
                stamp(first),
                stamp(last)
            )
        } else {
            format!(
                "{} of {} evaluated times (first {}, last {})",
                uncovered.uncovered,
                uncovered.cells,
                stamp(first),
                stamp(last)
            )
        };
        let given = if self.config.samples.is_empty() {
            "no sky brightness was supplied (set without_samples=\"pass\" to bypass \
             the limits then)"
                .to_string()
        } else {
            format!(
                "the {} supplied sample(s) do not cover them",
                self.config.samples.len()
            )
        };
        Err(format!(
            "{}: {} at {extent}; {given}. Supply sky brightness covering every \
             evaluated time and target with with_sky_brightness(samples)",
            self.format_name(),
            problems.join(" and "),
        ))
    }

    /// `require_covered`, with the error raised to Python as a `ValueError`.
    fn checked(&self, uncovered: &Uncovered) -> PyResult<()> {
        self.require_covered(uncovered)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    fn describe(&self, sky: &Sky) -> String {
        let band = &self.config.band;
        let mut parts = Vec::new();
        let reasons = sky.reasons;
        if reasons & TOO_BRIGHT != 0 {
            parts.push(format!(
                "sky {} mag/arcsec2 in {band} is brighter than limit {} mag/arcsec2",
                sky.sky_mag_arcsec2.unwrap_or(f64::NAN),
                self.config.min_sky_mag_arcsec2.unwrap_or(f64::NAN)
            ));
        }
        if reasons & RATIO_EXCEEDED != 0 {
            parts.push(format!(
                "sky is {} times the zodiacal reference in {band}, above limit {}",
                sky.ratio.unwrap_or(f64::NAN),
                self.config.max_zodi_ratio.unwrap_or(f64::NAN)
            ));
        }
        format!("Sky background: {}", parts.join("; "))
    }

    /// Violation windows, split wherever the reason changes so that each
    /// description holds for its whole window.
    fn violations(&self, times: &[DateTime<Utc>], row: &[Sky]) -> Vec<ConstraintViolation> {
        let mut violations = Vec::new();
        let mut start: Option<usize> = None;
        for i in 0..=times.len() {
            let reasons = row.get(i).map_or(0, |sky| sky.reasons);
            if let Some(begin) = start {
                if reasons != row[begin].reasons {
                    violations.push(ConstraintViolation {
                        start_time_internal: times[begin],
                        end_time_internal: times[i - 1],
                        max_severity: 1.0,
                        description: self.describe(&row[begin]),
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
        let mut parts = vec![format!("band={}", self.config.band)];
        if let Some(limit) = self.config.min_sky_mag_arcsec2 {
            parts.push(format!("min_sky_mag={limit}mag/arcsec2"));
        }
        if let Some(limit) = self.config.max_zodi_ratio {
            parts.push(format!("max_zodi_ratio={limit}"));
        }
        if self.config.without_samples == WithoutSamples::Pass {
            parts.push("without_samples=pass".to_string());
        }
        format!("SkyBackgroundConstraint({})", parts.join(", "))
    }

    /// Per-time values for one target, reported alongside the mask.
    ///
    /// A quantity a limit needs always has a value, since evaluating a cell
    /// without one is an error. A quantity no limit needs is NaN where no
    /// valid sample provides it. `sky_background_bypassed` is 1 where the
    /// limits were skipped because no samples were supplied, and every value
    /// is NaN there.
    fn named_rows(&self, row: &[Sky]) -> [(&'static str, Vec<f64>); 5] {
        let bypassed = f64::from(u8::from(self.bypassed()));
        let value = |get: fn(&Sky) -> Option<f64>| -> Vec<f64> {
            row.iter().map(|sky| get(sky).unwrap_or(f64::NAN)).collect()
        };
        [
            ("sky_mag_arcsec2", value(|sky| sky.sky_mag_arcsec2)),
            ("sky_brightness", value(|sky| sky.sky_brightness)),
            ("zodi_brightness", value(|sky| sky.zodi_brightness)),
            ("sky_zodi_ratio", value(|sky| sky.ratio)),
            ("sky_background_bypassed", vec![bypassed; row.len()]),
        ]
    }
}

impl ConstraintEvaluator for SkyBackgroundEvaluator {
    fn is_target_dependent(&self) -> bool {
        self.has_directional_samples()
    }

    fn evaluate(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ra: f64,
        target_dec: f64,
        time_indices: Option<&[usize]>,
    ) -> PyResult<ConstraintResult> {
        let times = ephemeris.get_times_at_indices(time_indices)?;
        let mut uncovered = Uncovered::default();
        let row = self.row(&times, target_ra, target_dec, &mut uncovered);
        self.checked(&uncovered)?;
        let violations = self.violations(&times, &row);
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
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<Array2<bool>> {
        let times = ephemeris.get_times_at_indices(time_indices)?;
        let shape = (target_ras.len(), times.len());
        let mut uncovered = Uncovered::default();
        // Only the mask is wanted, so no sky record is kept: each cell is
        // reduced to its boolean as it is computed.
        if !self.has_directional_samples() {
            // Every target sees the same samples: evaluate the times once
            // and repeat the booleans for each target.
            let violated: Vec<bool> = times
                .iter()
                .map(|time| {
                    uncovered
                        .note(self.sky_at(time, 0.0, 0.0), time, 0.0, 0.0)
                        .reasons
                        != 0
                })
                .collect();
            self.checked(&uncovered)?;
            return Ok(Array2::from_shape_fn(shape, |(_, time)| violated[time]));
        }
        let mut violated = Array2::from_elem(shape, false);
        for (target, (&ra, &dec)) in target_ras.iter().zip(target_decs).enumerate() {
            for (time, instant) in times.iter().enumerate() {
                let sky = uncovered.note(self.sky_at(instant, ra, dec), instant, ra, dec);
                violated[[target, time]] = sky.reasons != 0;
            }
        }
        self.checked(&uncovered)?;
        Ok(violated)
    }

    fn compute_named_values(
        &self,
        ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        target_ras: &[f64],
        target_decs: &[f64],
        time_indices: Option<&[usize]>,
    ) -> PyResult<HashMap<String, Array2<f64>>> {
        let times = ephemeris.get_times_at_indices(time_indices)?;
        let shape = (target_ras.len(), times.len());
        if !self.has_directional_samples() {
            // Every target sees the same samples: evaluate one row and
            // repeat it.
            let mut uncovered = Uncovered::default();
            let row = self.row(&times, 0.0, 0.0, &mut uncovered);
            self.checked(&uncovered)?;
            return Ok(self
                .named_rows(&row)
                .into_iter()
                .map(|(name, cells)| {
                    (
                        name.to_string(),
                        Array2::from_shape_fn(shape, |(_, time)| cells[time]),
                    )
                })
                .collect());
        }
        // One target's sky records at a time, so only the output arrays grow
        // with the number of targets.
        let mut values: HashMap<String, Array2<f64>> = HashMap::new();
        let mut uncovered = Uncovered::default();
        for (target, (&ra, &dec)) in target_ras.iter().zip(target_decs).enumerate() {
            for (name, cells) in self.named_rows(&self.row(&times, ra, dec, &mut uncovered)) {
                let array = values
                    .entry(name.to_string())
                    .or_insert_with(|| Array2::from_elem(shape, f64::NAN));
                for (time, cell) in cells.into_iter().enumerate() {
                    array[[target, time]] = cell;
                }
            }
        }
        self.checked(&uncovered)?;
        Ok(values)
    }

    /// The value keys are fixed, so they are listed without evaluating: the
    /// default probes the first time of the ephemeris at one direction, which
    /// need not be a time or target the caller asked for or one the samples
    /// cover.
    fn compute_cause_value_keys(
        &self,
        _ephemeris: &dyn crate::ephemeris::ephemeris_common::EphemerisBase,
        _target_ras: &[f64],
        _target_decs: &[f64],
        _time_indices: Option<&[usize]>,
    ) -> PyResult<HashMap<String, Vec<String>>> {
        let mut value_keys: Vec<String> = self
            .named_rows(&[])
            .into_iter()
            .map(|(name, _)| name.to_string())
            .collect();
        value_keys.sort();
        Ok(HashMap::from([(
            super::core::value_key_prefix(&self.name()),
            value_keys,
        )]))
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

    fn at(hour: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2024, 3, 20, hour, 0, 0).unwrap()
    }

    fn sample(band: &str) -> SkyBrightnessSample {
        SkyBrightnessSample {
            valid_from: Some(at(3)),
            valid_until: Some(at(5)),
            band: band.to_string(),
            sky_mag_arcsec2: None,
            sky_brightness: None,
            zodi_brightness: None,
            ra_deg: None,
            dec_deg: None,
            radius_deg: None,
            source: None,
        }
    }

    fn mag_limit(limit: f64) -> SkyBackgroundConfig {
        SkyBackgroundConfig {
            band: "V".to_string(),
            min_sky_mag_arcsec2: Some(limit),
            max_zodi_ratio: None,
            zodi_reference: ZodiReference::Sample,
            zodi_reference_brightness: None,
            brightness_unit: None,
            without_samples: WithoutSamples::Raise,
            samples: Vec::new(),
        }
    }

    fn ratio_limit(limit: f64) -> SkyBackgroundConfig {
        SkyBackgroundConfig {
            band: "V".to_string(),
            min_sky_mag_arcsec2: None,
            max_zodi_ratio: Some(limit),
            zodi_reference: ZodiReference::Sample,
            zodi_reference_brightness: None,
            brightness_unit: Some("MJy/sr".to_string()),
            without_samples: WithoutSamples::Raise,
            samples: Vec::new(),
        }
    }

    fn sky(config: &SkyBackgroundConfig, time: DateTime<Utc>, ra: f64, dec: f64) -> Sky {
        config.validate().expect("valid config");
        SkyBackgroundEvaluator {
            config: config.clone(),
        }
        .sky_at(&time, ra, dec)
    }

    #[test]
    fn fainter_skies_have_larger_magnitudes() {
        for (magnitude, expected) in [(22.0, 0), (21.0, 0), (20.0, TOO_BRIGHT)] {
            let mut config = mag_limit(21.0);
            config.samples.push(SkyBrightnessSample {
                sky_mag_arcsec2: Some(magnitude),
                ..sample("V")
            });
            assert_eq!(
                sky(&config, at(4), 0.0, 0.0).reasons,
                expected,
                "{magnitude}"
            );
        }
    }

    #[test]
    fn ratio_limit_is_inclusive() {
        for (brightness, expected) in [(0.15, 0), (0.2, 0), (0.25, RATIO_EXCEEDED)] {
            let mut config = ratio_limit(2.0);
            config.samples.push(SkyBrightnessSample {
                sky_brightness: Some(brightness),
                zodi_brightness: Some(0.1),
                ..sample("V")
            });
            let result = sky(&config, at(4), 0.0, 0.0);
            assert_eq!(result.reasons, expected, "{brightness}");
            assert!((result.ratio.unwrap() - brightness / 0.1).abs() < 1e-12);
        }
    }

    #[test]
    fn constant_reference_divides_every_sample() {
        let mut config = ratio_limit(2.0);
        config.zodi_reference = ZodiReference::Constant;
        config.zodi_reference_brightness = Some(0.1);
        config.samples.push(SkyBrightnessSample {
            sky_brightness: Some(0.25),
            // Ignored: the reference is the constant.
            zodi_brightness: Some(10.0),
            ..sample("V")
        });
        let result = sky(&config, at(4), 0.0, 0.0);
        assert_eq!(result.reasons, RATIO_EXCEEDED);
        assert!((result.ratio.unwrap() - 2.5).abs() < 1e-12);
    }

    #[test]
    fn zero_reference_cannot_be_evaluated() {
        let mut config = ratio_limit(2.0);
        config.samples.push(SkyBrightnessSample {
            sky_brightness: Some(0.2),
            zodi_brightness: Some(0.0),
            ..sample("V")
        });
        let result = sky(&config, at(4), 0.0, 0.0);
        assert_eq!(result.reasons, ZODI_REFERENCE_ZERO);
        assert!(result.ratio.is_none());

        let mut constant = ratio_limit(2.0);
        constant.zodi_reference = ZodiReference::Constant;
        constant.zodi_reference_brightness = Some(0.0);
        constant.samples.push(SkyBrightnessSample {
            sky_brightness: Some(0.2),
            ..sample("V")
        });
        assert_eq!(sky(&constant, at(4), 0.0, 0.0).reasons, ZODI_REFERENCE_ZERO);
    }

    #[test]
    fn missing_measurements_are_reported() {
        // No samples at all.
        assert_eq!(
            sky(&mag_limit(21.0), at(4), 0.0, 0.0).reasons,
            SKY_MAG_MISSING
        );
        assert_eq!(
            sky(&ratio_limit(2.0), at(4), 0.0, 0.0).reasons,
            SKY_BRIGHTNESS_MISSING | ZODI_REFERENCE_MISSING
        );

        // A measurement in another band does not count.
        let mut other_band = mag_limit(21.0);
        other_band.samples.push(SkyBrightnessSample {
            sky_mag_arcsec2: Some(22.0),
            ..sample("R")
        });
        assert_eq!(sky(&other_band, at(4), 0.0, 0.0).reasons, SKY_MAG_MISSING);

        // Outside the validity period: the end is exclusive.
        let mut expired = mag_limit(21.0);
        expired.samples.push(SkyBrightnessSample {
            sky_mag_arcsec2: Some(22.0),
            ..sample("V")
        });
        assert_eq!(sky(&expired, at(3), 0.0, 0.0).reasons, 0);
        assert_eq!(sky(&expired, at(5), 0.0, 0.0).reasons, SKY_MAG_MISSING);
        assert_eq!(sky(&expired, at(2), 0.0, 0.0).reasons, SKY_MAG_MISSING);

        // A sky value without a reference.
        let mut no_reference = ratio_limit(2.0);
        no_reference.samples.push(SkyBrightnessSample {
            sky_brightness: Some(0.2),
            ..sample("V")
        });
        assert_eq!(
            sky(&no_reference, at(4), 0.0, 0.0).reasons,
            ZODI_REFERENCE_MISSING
        );
    }

    #[test]
    fn directional_samples_apply_within_their_radius() {
        let mut config = mag_limit(21.0);
        config.samples.push(SkyBrightnessSample {
            sky_mag_arcsec2: Some(22.0),
            ra_deg: Some(10.0),
            dec_deg: Some(20.0),
            radius_deg: Some(5.0),
            ..sample("V")
        });
        assert_eq!(sky(&config, at(4), 10.0, 20.0).reasons, 0);
        assert_eq!(sky(&config, at(4), 10.0, 24.9).reasons, 0);
        assert_eq!(sky(&config, at(4), 10.0, 25.1).reasons, SKY_MAG_MISSING);
        assert_eq!(sky(&config, at(4), 190.0, -20.0).reasons, SKY_MAG_MISSING);
    }

    #[test]
    fn separation_is_the_great_circle_angle() {
        assert!((separation_deg(0.0, 0.0, 90.0, 0.0) - 90.0).abs() < 1e-9);
        assert!((separation_deg(10.0, 20.0, 10.0, 25.0) - 5.0).abs() < 1e-9);
        assert!((separation_deg(359.0, 0.0, 1.0, 0.0) - 2.0).abs() < 1e-9);
        assert!((separation_deg(0.0, 90.0, 123.0, -90.0) - 180.0).abs() < 1e-9);
    }

    fn covered(config: &SkyBackgroundConfig, cells: &[(u32, f64, f64)]) -> Result<(), String> {
        config.validate().expect("valid config");
        let evaluator = SkyBackgroundEvaluator {
            config: config.clone(),
        };
        let mut uncovered = Uncovered::default();
        for &(hour, ra, dec) in cells {
            uncovered.note(evaluator.sky_at(&at(hour), ra, dec), &at(hour), ra, dec);
        }
        evaluator.require_covered(&uncovered)
    }

    #[test]
    fn evaluating_without_any_samples_is_an_error() {
        let error = covered(&mag_limit(21.0), &[(3, 0.0, 0.0), (4, 0.0, 0.0)])
            .expect_err("nothing supplied");
        assert!(error.contains("no sky brightness was supplied"), "{error}");
        assert!(
            error.contains("no valid V sample provides sky_mag_arcsec2"),
            "{error}"
        );
        assert!(error.contains("2 of 2 evaluated times"), "{error}");
        assert!(error.contains("with_sky_brightness(samples)"), "{error}");

        let error = covered(&ratio_limit(2.0), &[(4, 0.0, 0.0)]).expect_err("nothing supplied");
        assert!(
            error.contains("provides sky_brightness, zodi_brightness"),
            "{error}"
        );
    }

    #[test]
    fn evaluating_a_time_no_sample_covers_is_an_error() {
        let mut config = mag_limit(21.0);
        // Valid from 3:00 (inclusive) to 5:00 (exclusive); too bright.
        config.samples.push(SkyBrightnessSample {
            sky_mag_arcsec2: Some(20.0),
            ..sample("V")
        });
        // A sky that is too bright is a violation, not an error.
        assert!(covered(&config, &[(3, 0.0, 0.0), (4, 0.0, 0.0)]).is_ok());

        let error = covered(&config, &[(3, 0.0, 0.0), (4, 0.0, 0.0), (5, 0.0, 0.0)])
            .expect_err("expired at 5:00");
        assert!(error.contains("1 of 3 evaluated times"), "{error}");
        assert!(error.contains("first 2024-03-20T05:00:00Z"), "{error}");
        assert!(
            error.contains("1 supplied sample(s) do not cover"),
            "{error}"
        );
    }

    #[test]
    fn evaluating_a_target_no_sample_covers_is_an_error() {
        let mut config = mag_limit(21.0);
        config.samples.push(SkyBrightnessSample {
            sky_mag_arcsec2: Some(22.0),
            ra_deg: Some(10.0),
            dec_deg: Some(20.0),
            radius_deg: Some(5.0),
            ..sample("V")
        });
        assert!(covered(&config, &[(4, 10.0, 20.0), (4, 10.0, 24.0)]).is_ok());

        let error = covered(&config, &[(4, 10.0, 20.0), (4, 190.0, -20.0)])
            .expect_err("the second target is outside the sample");
        assert!(
            error.contains("1 of 2 evaluated target and time pairs"),
            "{error}"
        );
        assert!(error.contains("at ra=190, dec=-20"), "{error}");
    }

    #[test]
    fn a_zero_reference_is_an_error() {
        let mut config = ratio_limit(2.0);
        config.samples.push(SkyBrightnessSample {
            sky_brightness: Some(0.2),
            zodi_brightness: Some(0.0),
            ..sample("V")
        });
        let error = covered(&config, &[(4, 0.0, 0.0)]).expect_err("no ratio to zero");
        assert!(
            error.contains("the V zodiacal reference is zero"),
            "{error}"
        );
        assert!(!error.contains("provides"), "{error}");
    }

    #[test]
    fn a_quantity_no_limit_needs_takes_no_sample() {
        let mut config = mag_limit(21.0);
        config.samples.push(SkyBrightnessSample {
            sky_mag_arcsec2: Some(22.0),
            ..sample("V")
        });
        assert!(covered(&config, &[(4, 0.0, 0.0)]).is_ok());
        let result = sky(&config, at(4), 0.0, 0.0);
        assert_eq!(result.reasons, 0);
        assert!(result.sky_brightness.is_none() && result.ratio.is_none());
    }

    #[test]
    fn passing_without_samples_bypasses_the_limits() {
        let mut config = ratio_limit(2.0);
        config.min_sky_mag_arcsec2 = Some(21.0);
        config.without_samples = WithoutSamples::Pass;
        assert!(covered(&config, &[(3, 0.0, 0.0), (9, 190.0, -20.0)]).is_ok());
        let result = sky(&config, at(4), 0.0, 0.0);
        assert_eq!(result.reasons, 0);
        assert!(result.sky_mag_arcsec2.is_none() && result.ratio.is_none());
        let evaluator = SkyBackgroundEvaluator {
            config: config.clone(),
        };
        let rows = evaluator.named_rows(&[result, result]);
        assert_eq!(rows[4].0, "sky_background_bypassed");
        assert_eq!(rows[4].1, vec![1.0, 1.0]);
        assert!(rows[0].1.iter().all(|value| value.is_nan()));
        assert!(evaluator.format_name().contains("without_samples=pass"));
    }

    #[test]
    fn passing_without_samples_does_not_excuse_samples_that_fall_short() {
        let mut config = mag_limit(21.0);
        config.without_samples = WithoutSamples::Pass;
        // Valid from 3:00 (inclusive) to 5:00 (exclusive).
        config.samples.push(SkyBrightnessSample {
            sky_mag_arcsec2: Some(22.0),
            ..sample("V")
        });
        // Samples were supplied, so a time they do not cover is an error.
        let error = covered(&config, &[(4, 0.0, 0.0), (5, 0.0, 0.0)]).expect_err("expired");
        assert!(error.contains("1 of 2 evaluated times"), "{error}");
        // Where they do cover, the limit is judged as usual.
        assert!(covered(&config, &[(4, 0.0, 0.0)]).is_ok());
        let evaluator = SkyBackgroundEvaluator {
            config: config.clone(),
        };
        let rows = evaluator.named_rows(&[sky(&config, at(4), 0.0, 0.0)]);
        assert_eq!(rows[4].1, vec![0.0]);
        assert_eq!(rows[0].1, vec![22.0]);
    }

    #[test]
    fn a_sample_without_bounds_never_expires() {
        let mut config = mag_limit(21.0);
        // A measurement for 3:00 to 5:00 near one field, then a baseline with
        // no validity period and no direction, listed after it.
        config.samples.push(SkyBrightnessSample {
            sky_mag_arcsec2: Some(19.5),
            ra_deg: Some(10.0),
            dec_deg: Some(20.0),
            radius_deg: Some(5.0),
            ..sample("V")
        });
        config.samples.push(SkyBrightnessSample {
            valid_from: None,
            valid_until: None,
            sky_mag_arcsec2: Some(21.5),
            ..sample("V")
        });
        let far = Utc.with_ymd_and_hms(2090, 1, 1, 0, 0, 0).unwrap();
        let long_ago = Utc.with_ymd_and_hms(1990, 1, 1, 0, 0, 0).unwrap();
        for time in [long_ago, at(2), at(5), far] {
            let result = sky(&config, time, 10.0, 20.0);
            assert_eq!(result.sky_mag_arcsec2, Some(21.5));
            assert_eq!(result.reasons, 0);
        }
        // The dated measurement overrides the baseline while it is valid and
        // covers the target.
        assert_eq!(sky(&config, at(4), 10.0, 20.0).reasons, TOO_BRIGHT);
        assert_eq!(sky(&config, at(4), 190.0, -20.0).reasons, 0);
    }

    #[test]
    fn a_sample_can_be_open_at_one_end() {
        let mut config = mag_limit(21.0);
        config.samples.push(SkyBrightnessSample {
            valid_until: None,
            sky_mag_arcsec2: Some(22.0),
            ..sample("V")
        });
        assert_eq!(sky(&config, at(2), 0.0, 0.0).reasons, SKY_MAG_MISSING);
        assert_eq!(sky(&config, at(23), 0.0, 0.0).reasons, 0);

        config.samples[0].valid_from = None;
        config.samples[0].valid_until = Some(at(5));
        assert_eq!(sky(&config, at(0), 0.0, 0.0).reasons, 0);
        assert_eq!(sky(&config, at(5), 0.0, 0.0).reasons, SKY_MAG_MISSING);
    }

    #[test]
    fn validate_rejects_bad_configs() {
        let mut no_limit = mag_limit(21.0);
        no_limit.min_sky_mag_arcsec2 = None;
        assert!(no_limit.validate().is_err());

        let mut no_band = mag_limit(21.0);
        no_band.band = " ".to_string();
        assert!(no_band.validate().is_err());

        let mut no_unit = ratio_limit(2.0);
        no_unit.brightness_unit = None;
        assert!(no_unit.validate().is_err());

        let mut no_constant = ratio_limit(2.0);
        no_constant.zodi_reference = ZodiReference::Constant;
        assert!(no_constant.validate().is_err());

        let mut bad_ratio = ratio_limit(0.0);
        bad_ratio.max_zodi_ratio = Some(0.0);
        assert!(bad_ratio.validate().is_err());

        let mut partial_direction = mag_limit(21.0);
        partial_direction.samples.push(SkyBrightnessSample {
            sky_mag_arcsec2: Some(22.0),
            ra_deg: Some(10.0),
            ..sample("V")
        });
        assert!(partial_direction.validate().is_err());

        let mut negative = ratio_limit(2.0);
        negative.samples.push(SkyBrightnessSample {
            sky_brightness: Some(-0.1),
            ..sample("V")
        });
        assert!(negative.validate().is_err());
    }
}
