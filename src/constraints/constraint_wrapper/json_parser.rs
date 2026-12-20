use crate::constraints::airmass::AirmassConfig;
use crate::constraints::alt_az::AltAzConfig;
use crate::constraints::body_proximity::BodyProximityConfig;
use crate::constraints::bright_star::BrightStarConfig;
use crate::constraints::core::{ConstraintConfig, ConstraintEvaluator};
use crate::constraints::daytime::{DaytimeConfig, TwilightType};
use crate::constraints::earth_limb::EarthLimbConfig;
use crate::constraints::eclipse::EclipseConfig;
use crate::constraints::lst::LstConfig;
use crate::constraints::moon_altitude::MoonAltitudeConfig;
use crate::constraints::moon_phase::MoonPhaseConfig;
use crate::constraints::moon_proximity::MoonProximityConfig;
use crate::constraints::orbit_pole::OrbitPoleConfig;
use crate::constraints::orbit_ram::OrbitRamConfig;
use crate::constraints::saa::SAAConfig;
use crate::constraints::site_conditions::SiteConditionsConfig;
use crate::constraints::sky_background::SkyBackgroundConfig;
use crate::constraints::solar_roll::{default_panel_normal, SolarRollConfig};
use crate::constraints::stray_light::StrayLightConfig;
use crate::constraints::sun_proximity::SunProximityConfig;
use pyo3::PyResult;
use serde::Deserialize;

use super::boresight::{BoresightOffsetEvaluator, RollReference};
use super::combinators::{AndEvaluator, AtLeastEvaluator, NotEvaluator, OrEvaluator, XorEvaluator};

fn default_umbra_only() -> bool {
    true
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
enum TwilightSpec {
    #[default]
    Civil,
    Nautical,
    Astronomical,
    None,
}

impl From<TwilightSpec> for TwilightType {
    fn from(value: TwilightSpec) -> Self {
        match value {
            TwilightSpec::Civil => TwilightType::Civil,
            TwilightSpec::Nautical => TwilightType::Nautical,
            TwilightSpec::Astronomical => TwilightType::Astronomical,
            TwilightSpec::None => TwilightType::None,
        }
    }
}

fn default_full() -> String {
    "full".to_string()
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
enum RollReferenceSpec {
    #[default]
    North,
    Sun,
}

impl From<RollReferenceSpec> for RollReference {
    fn from(value: RollReferenceSpec) -> Self {
        match value {
            RollReferenceSpec::Sun => RollReference::Sun,
            RollReferenceSpec::North => RollReference::North,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
enum ConstraintSpec {
    #[serde(rename = "sun")]
    Sun {
        min_angle: f64,
        max_angle: Option<f64>,
    },
    #[serde(rename = "moon")]
    Moon {
        min_angle: f64,
        max_angle: Option<f64>,
        #[serde(default)]
        from_limb: bool,
    },
    /// Moon limb avoidance: shorthand for `moon` with `from_limb: true`.
    #[serde(rename = "moon_limb")]
    MoonLimb {
        min_angle: f64,
        max_angle: Option<f64>,
    },
    #[serde(rename = "eclipse")]
    Eclipse {
        #[serde(default = "default_umbra_only")]
        umbra_only: bool,
    },
    #[serde(rename = "earth_limb")]
    EarthLimb {
        min_angle: f64,
        max_angle: Option<f64>,
        #[serde(default)]
        include_refraction: bool,
        #[serde(default)]
        horizon_dip: bool,
    },
    #[serde(rename = "body")]
    Body {
        body: String,
        #[serde(default)]
        min_angle: Option<f64>,
        #[serde(default)]
        max_angle: Option<f64>,
        #[serde(default)]
        fov_polygon: Option<Vec<[f64; 2]>>,
        #[serde(default)]
        roll_deg: Option<f64>,
    },
    #[serde(rename = "daytime")]
    Daytime {
        #[serde(default)]
        twilight: TwilightSpec,
        /// Numeric solar-altitude threshold in degrees; replaces `twilight`.
        #[serde(default)]
        max_sun_altitude: Option<f64>,
    },
    /// Local sidereal time window at the observing site.
    #[serde(rename = "lst")]
    Lst { start_hours: f64, end_hours: f64 },
    #[serde(rename = "moon_altitude")]
    MoonAltitude {
        #[serde(default)]
        min_altitude: Option<f64>,
        #[serde(default)]
        max_altitude: Option<f64>,
    },
    #[serde(rename = "airmass")]
    Airmass {
        min_airmass: Option<f64>,
        max_airmass: f64,
    },
    #[serde(rename = "moon_phase")]
    MoonPhase {
        min_illumination: Option<f64>,
        max_illumination: f64,
        min_distance: Option<f64>,
        max_distance: Option<f64>,
        #[serde(default)]
        enforce_when_below_horizon: bool,
        #[serde(default = "default_full")]
        moon_visibility: String,
        #[serde(default)]
        horizon_altitude: f64,
    },
    #[serde(rename = "saa")]
    #[allow(clippy::upper_case_acronyms)]
    SAA { polygon: Vec<(f64, f64)> },
    #[serde(rename = "alt_az")]
    AltAz {
        min_altitude: Option<f64>,
        max_altitude: Option<f64>,
        min_azimuth: Option<f64>,
        max_azimuth: Option<f64>,
        polygon: Option<Vec<(f64, f64)>>,
    },
    #[serde(rename = "and")]
    And { constraints: Vec<ConstraintSpec> },
    #[serde(rename = "or")]
    Or { constraints: Vec<ConstraintSpec> },
    #[serde(rename = "xor")]
    Xor { constraints: Vec<ConstraintSpec> },
    #[serde(rename = "at_least")]
    AtLeast {
        min_violated: usize,
        constraints: Vec<ConstraintSpec>,
    },
    #[serde(rename = "not")]
    Not { constraint: Box<ConstraintSpec> },
    #[serde(rename = "boresight_offset")]
    BoresightOffset {
        constraint: Box<ConstraintSpec>,
        #[serde(default)]
        roll_deg: Option<f64>,
        /// Leave the spacecraft roll free for free-roll evaluation while keeping
        /// `roll_deg` as the instrument's fixed mounting angle: a swept candidate
        /// roll is *added* to it rather than replacing it.  Two instruments mounted
        /// 90° apart must stay 90° apart at every step of a sweep, which the older
        /// `roll_deg: null` spelling (free, and implicitly mounted at 0°) cannot
        /// express.  `roll_deg: null` is still accepted and still means free.
        #[serde(default)]
        roll_free: bool,
        #[serde(default)]
        roll_clockwise: bool,
        #[serde(default)]
        roll_reference: RollReferenceSpec,
        #[serde(default)]
        pitch_deg: f64,
        #[serde(default)]
        yaw_deg: f64,
        #[serde(default)]
        twist_deg: f64,
        /// Bound for the moving-body and field-of-regard APIs. The roll at
        /// the child depends on the pointing, so it cannot be bound there.
        #[serde(default)]
        fixed_target_roll: Option<f64>,
    },
    #[serde(rename = "orbit_pole")]
    OrbitPole {
        min_angle: f64,
        max_angle: Option<f64>,
        #[serde(default)]
        earth_limb_pole: bool,
    },
    #[serde(rename = "orbit_ram")]
    OrbitRam {
        min_angle: f64,
        max_angle: Option<f64>,
    },
    /// Sky surface-brightness limits against supplied samples.
    #[serde(rename = "sky_background")]
    SkyBackground(Box<SkyBackgroundConfig>),
    #[serde(rename = "bright_star")]
    BrightStar {
        stars: Vec<[f64; 2]>,
        fov_radius: Option<f64>,
        fov_polygon: Option<Vec<[f64; 2]>>,
        #[serde(default)]
        roll_deg: Option<f64>,
    },
    #[serde(rename = "solar_roll")]
    SolarRoll {
        tolerance_deg: f64,
        #[serde(default)]
        roll_deg: Option<f64>,
        #[serde(default = "default_panel_normal")]
        panel_normal: [f64; 3],
    },
    #[serde(rename = "stray_light")]
    StrayLight(Box<StrayLightConfig>),
    /// Seeing, transparency and PWV limits against supplied samples.
    #[serde(rename = "site_conditions")]
    SiteConditions(Box<SiteConditionsConfig>),
}

impl ConstraintSpec {
    fn into_sub_evaluators(
        constraints: Vec<ConstraintSpec>,
    ) -> PyResult<Vec<Box<dyn ConstraintEvaluator>>> {
        constraints
            .into_iter()
            .map(ConstraintSpec::into_evaluator)
            .collect()
    }

    /// Flatten nested same-kind chains into a single n-ary node.  The Python `|`/`&`
    /// operators produce left-deep binary trees (e.g. `OR(OR(OR(a,b),c),d)`); flattening
    /// gives a single OR/AND with all siblings, which lets the per-level
    /// `in_constraint_batch_constrained_at_every_roll` hoist all roll-independent siblings
    /// out of the outer roll sweep instead of only the ones at the topmost level.
    fn flatten_or(constraints: Vec<ConstraintSpec>) -> Vec<ConstraintSpec> {
        let mut out = Vec::with_capacity(constraints.len());
        for c in constraints {
            match c {
                ConstraintSpec::Or {
                    constraints: nested,
                } => {
                    out.extend(Self::flatten_or(nested));
                }
                other => out.push(other),
            }
        }
        out
    }

    fn flatten_and(constraints: Vec<ConstraintSpec>) -> Vec<ConstraintSpec> {
        let mut out = Vec::with_capacity(constraints.len());
        for c in constraints {
            match c {
                ConstraintSpec::And {
                    constraints: nested,
                } => {
                    out.extend(Self::flatten_and(nested));
                }
                other => out.push(other),
            }
        }
        out
    }

    fn into_evaluator(self) -> PyResult<Box<dyn ConstraintEvaluator>> {
        match self {
            ConstraintSpec::Sun {
                min_angle,
                max_angle,
            } => Ok(SunProximityConfig {
                min_angle,
                max_angle,
            }
            .to_evaluator()),
            ConstraintSpec::Moon {
                min_angle,
                max_angle,
                from_limb,
            } => Ok(MoonProximityConfig {
                min_angle,
                max_angle,
                from_limb,
            }
            .to_evaluator()),
            ConstraintSpec::MoonLimb {
                min_angle,
                max_angle,
            } => Ok(MoonProximityConfig {
                min_angle,
                max_angle,
                from_limb: true,
            }
            .to_evaluator()),
            ConstraintSpec::Eclipse { umbra_only } => {
                Ok(EclipseConfig { umbra_only }.to_evaluator())
            }
            ConstraintSpec::EarthLimb {
                min_angle,
                max_angle,
                include_refraction,
                horizon_dip,
            } => Ok(EarthLimbConfig {
                min_angle,
                max_angle,
                include_refraction,
                horizon_dip,
            }
            .to_evaluator()),
            ConstraintSpec::Body {
                body,
                min_angle,
                max_angle,
                fov_polygon,
                roll_deg,
            } => Ok(BodyProximityConfig {
                body,
                min_angle,
                max_angle,
                fov_polygon,
                roll_deg,
            }
            .to_evaluator()),
            ConstraintSpec::Daytime {
                twilight,
                max_sun_altitude,
            } => {
                let config = DaytimeConfig {
                    twilight: twilight.into(),
                    max_sun_altitude,
                };
                config.validate().map_err(|message| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "Invalid daytime constraint: {message}"
                    ))
                })?;
                Ok(config.to_evaluator())
            }
            ConstraintSpec::Lst {
                start_hours,
                end_hours,
            } => {
                let config = LstConfig {
                    start_hours,
                    end_hours,
                };
                config.validate().map_err(|message| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "Invalid lst constraint: {message}"
                    ))
                })?;
                Ok(config.to_evaluator())
            }
            ConstraintSpec::MoonAltitude {
                min_altitude,
                max_altitude,
            } => {
                let config = MoonAltitudeConfig {
                    min_altitude,
                    max_altitude,
                };
                config
                    .validate()
                    .map_err(pyo3::exceptions::PyValueError::new_err)?;
                Ok(config.to_evaluator())
            }
            ConstraintSpec::Airmass {
                min_airmass,
                max_airmass,
            } => Ok(AirmassConfig {
                min_airmass,
                max_airmass,
            }
            .to_evaluator()),
            ConstraintSpec::MoonPhase {
                min_illumination,
                max_illumination,
                min_distance,
                max_distance,
                enforce_when_below_horizon,
                moon_visibility,
                horizon_altitude,
            } => Ok(MoonPhaseConfig {
                min_illumination,
                max_illumination,
                min_distance,
                max_distance,
                enforce_when_below_horizon,
                moon_visibility,
                horizon_altitude,
            }
            .to_evaluator()),
            ConstraintSpec::SAA { polygon } => Ok(SAAConfig { polygon }.to_evaluator()),
            ConstraintSpec::AltAz {
                min_altitude,
                max_altitude,
                min_azimuth,
                max_azimuth,
                polygon,
            } => {
                let config = AltAzConfig {
                    min_altitude,
                    max_altitude,
                    min_azimuth,
                    max_azimuth,
                    polygon,
                };
                config.validate().map_err(|message| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "Invalid alt_az constraint: {message}"
                    ))
                })?;
                Ok(config.to_evaluator())
            }
            ConstraintSpec::And { constraints } => {
                if constraints.is_empty() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "AND requires at least one sub-constraint",
                    ));
                }
                let flattened = ConstraintSpec::flatten_and(constraints);
                if flattened.is_empty() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "AND requires at least one sub-constraint",
                    ));
                }
                let evaluators = ConstraintSpec::into_sub_evaluators(flattened)?;
                Ok(Box::new(AndEvaluator {
                    constraints: evaluators,
                }))
            }
            ConstraintSpec::Or { constraints } => {
                if constraints.is_empty() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "OR requires at least one sub-constraint",
                    ));
                }
                let flattened = ConstraintSpec::flatten_or(constraints);
                if flattened.is_empty() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "OR requires at least one sub-constraint",
                    ));
                }
                let evaluators = ConstraintSpec::into_sub_evaluators(flattened)?;
                Ok(Box::new(OrEvaluator {
                    constraints: evaluators,
                }))
            }
            ConstraintSpec::Xor { constraints } => {
                if constraints.len() < 2 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "XOR requires at least two sub-constraints",
                    ));
                }
                let evaluators = ConstraintSpec::into_sub_evaluators(constraints)?;
                Ok(Box::new(XorEvaluator {
                    constraints: evaluators,
                }))
            }
            ConstraintSpec::AtLeast {
                min_violated,
                constraints,
            } => {
                if constraints.is_empty() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "at_least requires at least one sub-constraint",
                    ));
                }
                if min_violated == 0 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "min_violated must be at least 1",
                    ));
                }
                if min_violated > constraints.len() {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "min_violated ({min_violated}) cannot exceed number of constraints ({})",
                        constraints.len()
                    )));
                }

                let evaluators = ConstraintSpec::into_sub_evaluators(constraints)?;
                Ok(Box::new(AtLeastEvaluator {
                    constraints: evaluators,
                    min_violated,
                }))
            }
            ConstraintSpec::Not { constraint } => Ok(Box::new(NotEvaluator {
                constraint: constraint.into_evaluator()?,
            })),
            ConstraintSpec::BoresightOffset {
                constraint,
                roll_deg,
                roll_free,
                roll_clockwise,
                roll_reference,
                pitch_deg,
                yaw_deg,
                twist_deg,
                fixed_target_roll,
            } => {
                if let Some(roll) = roll_deg {
                    if !roll.is_finite() {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "roll_deg must be a finite number when provided",
                        ));
                    }
                }
                if !pitch_deg.is_finite() || !yaw_deg.is_finite() || !twist_deg.is_finite() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "pitch_deg, yaw_deg and twist_deg must be finite numbers",
                    ));
                }

                Ok(Box::new(BoresightOffsetEvaluator {
                    constraint: constraint.into_evaluator()?,
                    roll_deg,
                    roll_free,
                    roll_clockwise,
                    roll_reference: roll_reference.into(),
                    pitch_deg,
                    yaw_deg,
                    twist_deg,
                    fixed_target_roll,
                }))
            }
            ConstraintSpec::OrbitPole {
                min_angle,
                max_angle,
                earth_limb_pole,
            } => Ok(OrbitPoleConfig {
                min_angle,
                max_angle,
                earth_limb_pole,
            }
            .to_evaluator()),
            ConstraintSpec::OrbitRam {
                min_angle,
                max_angle,
            } => Ok(OrbitRamConfig {
                min_angle,
                max_angle,
            }
            .to_evaluator()),
            ConstraintSpec::SkyBackground(config) => {
                config.validate().map_err(|message| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "Invalid sky_background constraint: {message}"
                    ))
                })?;
                Ok(config.to_evaluator())
            }
            ConstraintSpec::BrightStar {
                stars,
                fov_radius,
                fov_polygon,
                roll_deg,
            } => Ok(BrightStarConfig {
                stars,
                fov_radius,
                fov_polygon,
                roll_deg,
            }
            .to_evaluator()),
            ConstraintSpec::SolarRoll {
                tolerance_deg,
                roll_deg,
                panel_normal,
            } => Ok(SolarRollConfig {
                tolerance_deg,
                roll_deg,
                panel_normal,
            }
            .to_evaluator()),
            ConstraintSpec::SiteConditions(config) => {
                config.validate().map_err(|message| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "Invalid site_conditions constraint: {message}"
                    ))
                })?;
                Ok(config.to_evaluator())
            }
            ConstraintSpec::StrayLight(config) => {
                config.validate().map_err(|message| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "Invalid stray_light constraint: {message}"
                    ))
                })?;
                Ok(config.to_evaluator())
            }
        }
    }
}

/// Constraint types whose limits are judged against samples that are not part
/// of the serialized constraint: the caller attaches them when evaluating.
pub(super) const SAMPLED_TYPES: [&str; 2] = ["site_conditions", "sky_background"];

fn is_sampled_node(object: &serde_json::Map<String, serde_json::Value>, types: &[&str]) -> bool {
    object
        .get("type")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|name| types.contains(&name))
}

/// Whether any sampled constraint in the tree carries samples.
pub(super) fn carries_samples(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Object(object) => {
            (is_sampled_node(object, &SAMPLED_TYPES) && object.contains_key("samples"))
                || object.values().any(carries_samples)
        }
        serde_json::Value::Array(items) => items.iter().any(carries_samples),
        _ => false,
    }
}

/// Remove the samples of every sampled constraint in the tree, leaving the
/// constraint as it is serialized.
pub(super) fn strip_samples(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(object) => {
            if is_sampled_node(object, &SAMPLED_TYPES) {
                object.remove("samples");
            }
            object.values_mut().for_each(strip_samples);
        }
        serde_json::Value::Array(items) => items.iter_mut().for_each(strip_samples),
        _ => {}
    }
}

/// Give `samples` to every constraint of type `type_name` in the tree,
/// replacing any it held.
pub(super) fn attach_samples(
    value: &mut serde_json::Value,
    type_name: &str,
    samples: &serde_json::Value,
) {
    match value {
        serde_json::Value::Object(object) => {
            if is_sampled_node(object, &[type_name]) {
                object.insert("samples".to_string(), samples.clone());
            }
            object
                .values_mut()
                .for_each(|child| attach_samples(child, type_name, samples));
        }
        serde_json::Value::Array(items) => items
            .iter_mut()
            .for_each(|child| attach_samples(child, type_name, samples)),
        _ => {}
    }
}

/// Status of a constraint that does not state one.
pub(super) const DEFAULT_STATUS: &str = "required";

/// The statuses a constraint can carry.
const STATUSES: [&str; 2] = ["required", "preferred"];

/// Check a status string, returning it on success.
pub(super) fn validate_status(status: &str) -> PyResult<&str> {
    if STATUSES.contains(&status) {
        Ok(status)
    } else {
        Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Invalid constraint status '{status}': expected 'required' or 'preferred'"
        )))
    }
}

/// The status of the constraint at the root of `value`.
///
/// A constraint that omits `status`, or gives it as null, is required.
pub(super) fn constraint_status(value: &serde_json::Value) -> PyResult<&str> {
    match value.get("status") {
        None | Some(serde_json::Value::Null) => Ok(DEFAULT_STATUS),
        Some(serde_json::Value::String(status)) => validate_status(status),
        Some(other) => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Invalid constraint status {other}: expected 'required' or 'preferred'"
        ))),
    }
}

/// Check the status of a constraint and of every constraint nested in it.
///
/// The status is metadata for whoever interprets a result. Evaluators never
/// see it, so it is validated here and otherwise carried in the JSON untouched.
fn validate_statuses(value: &serde_json::Value) -> PyResult<()> {
    constraint_status(value)?;
    if let Some(children) = value.get("constraints").and_then(|c| c.as_array()) {
        for child in children {
            validate_statuses(child)?;
        }
    }
    if let Some(child) = value.get("constraint").filter(|c| c.is_object()) {
        validate_statuses(child)?;
    }
    Ok(())
}

// Helper function to parse constraint JSON into evaluator
pub(super) fn parse_constraint_json(
    value: &serde_json::Value,
) -> PyResult<Box<dyn ConstraintEvaluator>> {
    validate_statuses(value)?;
    let spec: ConstraintSpec = serde_json::from_value(value.clone()).map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("Invalid constraint JSON: {e}"))
    })?;
    spec.into_evaluator()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn status_defaults_to_required() {
        assert_eq!(
            constraint_status(&json!({"type": "sun", "min_angle": 45.0})).unwrap(),
            "required"
        );
        assert_eq!(
            constraint_status(&json!({"type": "sun", "min_angle": 45.0, "status": null})).unwrap(),
            "required"
        );
    }

    #[test]
    fn status_reads_both_values() {
        for status in ["required", "preferred"] {
            let value = json!({"type": "sun", "min_angle": 45.0, "status": status});
            assert_eq!(constraint_status(&value).unwrap(), status);
            assert!(validate_statuses(&value).is_ok());
        }
    }

    #[test]
    fn nested_statuses_are_checked() {
        let good = json!({
            "type": "and",
            "status": "preferred",
            "constraints": [
                {"type": "sun", "min_angle": 45.0, "status": "required"},
                {"type": "not", "constraint": {"type": "moon", "min_angle": 5.0}},
            ],
        });
        assert!(validate_statuses(&good).is_ok());
        assert_eq!(constraint_status(&good).unwrap(), "preferred");

        let bad_child = json!({
            "type": "and",
            "constraints": [{"type": "sun", "min_angle": 45.0, "status": "optional"}],
        });
        assert!(validate_statuses(&bad_child).is_err());

        let bad_wrapped = json!({
            "type": "not",
            "constraint": {"type": "sun", "min_angle": 45.0, "status": 1},
        });
        assert!(validate_statuses(&bad_wrapped).is_err());
    }
}
