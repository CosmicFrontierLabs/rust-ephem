/// Python wrapper for constraint system
///
/// This module provides the Python API for constraint evaluation,
/// including JSON-based configuration and convenient factory methods.
use crate::constraints::airmass::AirmassConfig;
use crate::constraints::alt_az::AltAzConfig;
use crate::constraints::body_proximity::BodyProximityConfig;
use crate::constraints::bright_star::BrightStarConfig;
use crate::constraints::core::*;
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
use crate::constraints::sun_proximity::SunProximityConfig;
use crate::ephemeris::ephemeris_common::EphemerisBase;
use crate::ephemeris::sampled_ephemeris::SampledEphemeris;
use crate::ephemeris::FileEphemeris;
use crate::ephemeris::GroundEphemeris;
use crate::ephemeris::OEMEphemeris;
use crate::ephemeris::ParquetEphemeris;
use crate::ephemeris::SPICEEphemeris;
use crate::ephemeris::TLEEphemeris;
use chrono::{DateTime, Utc};
use numpy::{PyArray2, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyList};

use super::field_of_regard::instantaneous_field_of_regard_impl;
use super::field_of_regard::DEFAULT_N_POINTS;
use super::field_of_regard::DEFAULT_N_ROLL_SAMPLES;
use super::json_parser::parse_constraint_json;
use super::json_to_py::json_to_pyobject;
use super::roll_range::run_roll_sweep;
use crate::constraints::elementwise::ElementwiseResult;
use crate::constraints::grid::{GridEvaluation, GridResult};
#[path = "py_api_helpers.rs"]
mod py_api_helpers;
use py_api_helpers::extract_f64s;

/// Python-facing constraint evaluator
///
/// This wraps the Rust constraint system and provides a convenient Python API.
#[pyclass(name = "Constraint")]
pub struct PyConstraint {
    evaluator: Box<dyn ConstraintEvaluator>,
    config_json: String,
}

impl PyConstraint {
    /// The configuration as it is serialized: without attached samples.
    fn serialized_config(&self) -> PyResult<serde_json::Value> {
        let mut value: serde_json::Value = serde_json::from_str(&self.config_json)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Invalid JSON: {e}")))?;
        super::json_parser::strip_samples(&mut value);
        Ok(value)
    }

    /// A copy in which every constraint of type `type_name` is judged against
    /// the samples in `samples_json`, a JSON array.
    fn with_samples_for(&self, type_name: &str, samples_json: &str) -> PyResult<Self> {
        let samples: serde_json::Value = serde_json::from_str(samples_json)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Invalid JSON: {e}")))?;
        if !samples.is_array() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "samples must be a JSON array",
            ));
        }
        let mut value: serde_json::Value = serde_json::from_str(&self.config_json)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Invalid JSON: {e}")))?;
        super::json_parser::attach_samples(&mut value, type_name, &samples);
        let evaluator = parse_constraint_json(&value)?;
        Ok(PyConstraint {
            evaluator,
            config_json: value.to_string(),
        })
    }
}

#[pymethods]
impl PyConstraint {
    /// Route a sampled great-circle slew around this constraint at one time.
    ///
    /// Angles are ICRS degrees. Supply exactly one of time (datetime or Unix
    /// seconds, selecting the sample at or before it) or index. None target_roll
    /// sweeps coordinated rolls; a point is blocked only at every sampled roll.
    /// Times outside the ephemeris range are rejected.
    /// The default tries perpendicular offsets doubled up to 90 degrees. Set
    /// grow_margin=false for coast-sim's legacy candidate geometry. A route
    /// is validated on the specified sample grid, not continuously along arcs.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (ephemeris, start_ra, start_dec, end_ra, end_dec, time=None, index=None, target_roll=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, samples=50, margin_deg=5.0, grow_margin=true, apparent=false))]
    fn route_around(
        &self,
        ephemeris: &Bound<'_, PyAny>,
        start_ra: f64,
        start_dec: f64,
        end_ra: f64,
        end_dec: f64,
        time: Option<Bound<'_, PyAny>>,
        index: Option<usize>,
        target_roll: Option<f64>,
        n_roll_samples: usize,
        samples: usize,
        margin_deg: f64,
        grow_margin: bool,
        apparent: bool,
    ) -> PyResult<super::route::RouteResult> {
        if let Some(roll) = target_roll {
            Self::validate_target_roll(roll)?;
        }
        self.with_ephemeris(ephemeris, |eph| {
            let index = super::route::sample_index(eph, time.as_ref(), index)?;
            if apparent {
                // Route in the sky the observer sees: the end points are taken
                // to their proper directions, the bodies of the view are
                // apparent, and the waypoint is returned to catalogue coordinates.
                let (view, aberrations) = SampledEphemeris::apparent(eph, &[index])?;
                let aberration = aberrations[0];
                let (start_ra, start_dec) = aberration.apply_radec_deg(start_ra, start_dec);
                let (end_ra, end_dec) = aberration.apply_radec_deg(end_ra, end_dec);
                let mut result = super::route::route_around(
                    self.evaluator.as_ref(),
                    &view,
                    start_ra,
                    start_dec,
                    end_ra,
                    end_dec,
                    0,
                    target_roll,
                    n_roll_samples,
                    samples,
                    margin_deg,
                    grow_margin,
                )?;
                result.waypoint = result
                    .waypoint
                    .map(|(ra, dec)| aberration.remove_radec_deg(ra, dec));
                return Ok(result);
            }
            super::route::route_around(
                self.evaluator.as_ref(),
                eph,
                start_ra,
                start_dec,
                end_ra,
                end_dec,
                index,
                target_roll,
                n_roll_samples,
                samples,
                margin_deg,
                grow_margin,
            )
        })
    }

    /// Create a Sun proximity constraint
    ///
    /// Args:
    ///     min_angle (float): Minimum allowed angular separation from Sun in degrees
    ///     max_angle (float, optional): Maximum allowed angular separation from Sun in degrees
    ///
    /// Returns:
    ///     Constraint: A new constraint object
    #[pyo3(signature=(min_angle, max_angle=None))]
    #[staticmethod]
    fn sun_proximity(min_angle: f64, max_angle: Option<f64>) -> PyResult<Self> {
        if !(0.0..=180.0).contains(&min_angle) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "min_angle must be between 0 and 180 degrees",
            ));
        }

        if let Some(max) = max_angle {
            if !(0.0..=180.0).contains(&max) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "max_angle must be between 0 and 180 degrees",
                ));
            }
            if max <= min_angle {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "max_angle must be greater than min_angle",
                ));
            }
        }

        let config = SunProximityConfig {
            min_angle,
            max_angle,
        };
        let mut json_obj = serde_json::json!({
            "type": "sun",
            "min_angle": min_angle
        });
        if let Some(max) = max_angle {
            json_obj["max_angle"] = serde_json::json!(max);
        }
        let config_json = json_obj.to_string();

        Ok(PyConstraint {
            evaluator: config.to_evaluator(),
            config_json,
        })
    }

    /// Create a Moon proximity constraint
    ///
    /// Args:
    ///     min_angle (float): Minimum allowed angular separation from Moon in degrees
    ///     max_angle (float, optional): Maximum allowed angular separation from Moon in degrees
    ///     from_limb (bool, optional): Measure angles from the Moon's limb rather than its
    ///         centre, i.e. add the Moon's apparent angular radius at each time step to
    ///         ``min_angle``/``max_angle`` (default: False)
    ///
    /// Returns:
    ///     Constraint: A new constraint object
    #[pyo3(signature=(min_angle, max_angle=None, from_limb=false))]
    #[staticmethod]
    fn moon_proximity(min_angle: f64, max_angle: Option<f64>, from_limb: bool) -> PyResult<Self> {
        if !(0.0..=180.0).contains(&min_angle) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "min_angle must be between 0 and 180 degrees",
            ));
        }

        if let Some(max) = max_angle {
            if !(0.0..=180.0).contains(&max) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "max_angle must be between 0 and 180 degrees",
                ));
            }
            if max <= min_angle {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "max_angle must be greater than min_angle",
                ));
            }
        }

        let config = MoonProximityConfig {
            min_angle,
            max_angle,
            from_limb,
        };
        let mut json_obj = serde_json::json!({
            "type": "moon",
            "min_angle": min_angle
        });
        if let Some(max) = max_angle {
            json_obj["max_angle"] = serde_json::json!(max);
        }
        if from_limb {
            json_obj["from_limb"] = serde_json::json!(true);
        }
        let config_json = json_obj.to_string();

        Ok(PyConstraint {
            evaluator: config.to_evaluator(),
            config_json,
        })
    }

    /// Create an eclipse constraint
    ///
    /// Args:
    ///     umbra_only (bool): If True, only umbra counts as eclipse. If False, penumbra also counts.
    ///
    /// Returns:
    ///     Constraint: A new constraint object
    #[staticmethod]
    #[pyo3(signature = (umbra_only=true))]
    fn eclipse(umbra_only: bool) -> PyResult<Self> {
        let config = EclipseConfig { umbra_only };
        let config_json = serde_json::json!({
            "type": "eclipse",
            "umbra_only": umbra_only
        })
        .to_string();

        Ok(PyConstraint {
            evaluator: config.to_evaluator(),
            config_json,
        })
    }

    /// Create an Earth limb avoidance constraint
    ///
    /// Args:
    ///     min_angle (float): Additional margin beyond Earth's apparent angular radius (degrees)
    ///     max_angle (float, optional): Maximum allowed angular separation from Earth limb (degrees)
    ///     include_refraction (bool, optional): Include atmospheric refraction correction for ground observers (default: False)
    ///     horizon_dip (bool, optional): Include geometric horizon dip correction for ground observers (default: False)
    ///
    /// Returns:
    ///     Constraint: A new constraint object
    #[pyo3(signature=(min_angle, max_angle=None, include_refraction=false, horizon_dip=false))]
    #[staticmethod]
    fn earth_limb(
        min_angle: f64,
        max_angle: Option<f64>,
        include_refraction: bool,
        horizon_dip: bool,
    ) -> PyResult<Self> {
        if !(0.0..=180.0).contains(&min_angle) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "min_angle must be between 0 and 180 degrees",
            ));
        }

        if let Some(max) = max_angle {
            if !(0.0..=180.0).contains(&max) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "max_angle must be between 0 and 180 degrees",
                ));
            }
            if max <= min_angle {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "max_angle must be greater than min_angle",
                ));
            }
        }

        let config = EarthLimbConfig {
            min_angle,
            max_angle,
            include_refraction,
            horizon_dip,
        };
        let mut json_obj = serde_json::json!({
            "type": "earth_limb",
            "min_angle": min_angle,
            "include_refraction": include_refraction
        });
        if let Some(max) = max_angle {
            json_obj["max_angle"] = serde_json::json!(max);
        }
        json_obj["horizon_dip"] = serde_json::json!(horizon_dip);
        let config_json = json_obj.to_string();

        Ok(PyConstraint {
            evaluator: config.to_evaluator(),
            config_json,
        })
    }

    /// Create a Daytime constraint
    ///
    /// This constraint prevents observations during daytime hours.
    ///
    /// Args:
    ///     twilight (str, optional): Twilight definition - "civil", "nautical", "astronomical", or "none" (default: "civil")
    ///     max_sun_altitude (float, optional): Largest solar altitude in degrees at which
    ///         observing is allowed, from -90 to 90. Positive is above the horizon and
    ///         negative below it. When given it replaces the twilight preset.
    ///
    /// Returns:
    ///     Constraint: A new constraint object
    ///
    /// Twilight definitions:
    ///     - "civil": Civil twilight (-6° below horizon)
    ///     - "nautical": Nautical twilight (-12° below horizon)
    ///     - "astronomical": Astronomical twilight (-18° below horizon)
    ///     - "none": Strict daytime only (Sun above horizon)
    ///
    /// The constraint is violated while the Sun is strictly above the threshold, so a
    /// Sun exactly at the threshold is allowed.
    #[pyo3(signature=(twilight="civil", max_sun_altitude=None))]
    #[staticmethod]
    fn daytime(twilight: &str, max_sun_altitude: Option<f64>) -> PyResult<Self> {
        let twilight_type = match twilight.to_lowercase().as_str() {
            "civil" => TwilightType::Civil,
            "nautical" => TwilightType::Nautical,
            "astronomical" => TwilightType::Astronomical,
            "none" => TwilightType::None,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "twilight must be one of: 'civil', 'nautical', 'astronomical', 'none'",
                ));
            }
        };

        let config = DaytimeConfig {
            twilight: twilight_type,
            max_sun_altitude,
        };
        config
            .validate()
            .map_err(pyo3::exceptions::PyValueError::new_err)?;

        let twilight_str = match config.twilight {
            TwilightType::Civil => "civil",
            TwilightType::Nautical => "nautical",
            TwilightType::Astronomical => "astronomical",
            TwilightType::None => "none",
        };

        let mut json_obj = serde_json::json!({
            "type": "daytime",
            "twilight": twilight_str
        });
        if let Some(threshold) = max_sun_altitude {
            json_obj["max_sun_altitude"] = serde_json::json!(threshold);
        }
        let config_json = json_obj.to_string();

        Ok(PyConstraint {
            evaluator: config.to_evaluator(),
            config_json,
        })
    }

    /// Create a local sidereal time (LST) interval constraint
    ///
    /// The constraint is satisfied while the local apparent sidereal time at the
    /// observing site lies in the closed window from `start_hours` forward to
    /// `end_hours`, and violated otherwise. It does not depend on the target.
    ///
    /// Args:
    ///     start_hours (float): Start of the window in sidereal hours, 0 to 24
    ///     end_hours (float): End of the window in sidereal hours, 0 to 24
    ///
    /// Returns:
    ///     Constraint: A new constraint object
    ///
    /// Conventions:
    ///     - Both endpoints belong to the window.
    ///     - If `end_hours` is less than `start_hours` the window wraps through 0 h.
    ///     - 24 h is the same instant as 0 h. `start_hours=0, end_hours=24` is the
    ///       whole sidereal day; any other pair naming one instant is rejected.
    ///     - LST is apparent: Greenwich apparent sidereal time (IAU 2006/2000A)
    ///       plus the observer's geodetic longitude, positive east.
    #[pyo3(signature=(start_hours, end_hours))]
    #[staticmethod]
    fn lst(start_hours: f64, end_hours: f64) -> PyResult<Self> {
        let config = LstConfig {
            start_hours,
            end_hours,
        };
        config
            .validate()
            .map_err(pyo3::exceptions::PyValueError::new_err)?;

        let config_json = serde_json::json!({
            "type": "lst",
            "start_hours": start_hours,
            "end_hours": end_hours
        })
        .to_string();

        Ok(PyConstraint {
            evaluator: config.to_evaluator(),
            config_json,
        })
    }

    /// Create a Moon altitude constraint
    ///
    /// The constraint is violated while the Moon's center is below
    /// `min_altitude` or above `max_altitude`, as seen by the observer. It
    /// does not depend on the target.
    ///
    /// Args:
    ///     min_altitude (float, optional): Minimum allowed Moon altitude in degrees (-90 to 90)
    ///     max_altitude (float, optional): Maximum allowed Moon altitude in degrees (-90 to 90)
    ///
    /// Returns:
    ///     Constraint: A new constraint object
    #[pyo3(signature=(min_altitude=None, max_altitude=None))]
    #[staticmethod]
    fn moon_altitude(min_altitude: Option<f64>, max_altitude: Option<f64>) -> PyResult<Self> {
        let config = MoonAltitudeConfig {
            min_altitude,
            max_altitude,
        };
        config
            .validate()
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let config_json = serde_json::json!({
            "type": "moon_altitude",
            "min_altitude": min_altitude,
            "max_altitude": max_altitude
        })
        .to_string();
        Ok(PyConstraint {
            evaluator: config.to_evaluator(),
            config_json,
        })
    }

    /// Create an Airmass constraint
    ///
    /// Args:
    ///     max_airmass (float): Maximum allowed airmass (lower = better observing conditions)
    ///     min_airmass (float, optional): Minimum allowed airmass (for excluding very high targets)
    ///
    /// Returns:
    ///     Constraint: A new constraint object
    ///
    /// Airmass represents the optical path length through the atmosphere:
    /// - Airmass = 1 at zenith (best conditions)
    /// - Airmass = 2 at 30° altitude
    /// - Airmass = 3 at ~19° altitude
    /// - Higher airmass = worse observing conditions
    #[pyo3(signature=(max_airmass, min_airmass=None))]
    #[staticmethod]
    fn airmass(max_airmass: f64, min_airmass: Option<f64>) -> PyResult<Self> {
        if max_airmass <= 1.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "max_airmass must be greater than 1.0",
            ));
        }

        if let Some(min) = min_airmass {
            if min <= 1.0 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "min_airmass must be greater than 1.0",
                ));
            }
            if min >= max_airmass {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "min_airmass must be less than max_airmass",
                ));
            }
        }

        let config = AirmassConfig {
            max_airmass,
            min_airmass,
        };

        let mut json_obj = serde_json::json!({
            "type": "airmass",
            "max_airmass": max_airmass
        });
        if let Some(min) = min_airmass {
            json_obj["min_airmass"] = serde_json::json!(min);
        }
        let config_json = json_obj.to_string();

        Ok(PyConstraint {
            evaluator: config.to_evaluator(),
            config_json,
        })
    }

    /// Create a Moon phase constraint
    ///
    /// Args:
    ///     max_illumination (float): Maximum allowed Moon illumination fraction (0.0 = new moon, 1.0 = full moon)
    ///     min_illumination (float, optional): Minimum allowed Moon illumination fraction
    ///     min_distance (float, optional): Minimum allowed Moon distance in degrees from target
    ///     max_distance (float, optional): Maximum allowed Moon distance in degrees from target
    ///     enforce_when_below_horizon (bool, optional): Whether to enforce constraint when Moon is below horizon (default: false)
    ///     moon_visibility (str, optional): Moon visibility requirement - "full" or "partial" (default: "full")
    ///     horizon_altitude (float, optional): Altitude in degrees treated as the horizon for the Moon (default: 0.0)
    ///
    /// Returns:
    ///     Constraint: A new constraint object
    ///
    /// Moon illumination affects observing conditions:
    /// - 0.0: New moon (dark, best for deep observations)
    /// - 0.5: Quarter moon
    /// - 1.0: Full moon (bright, worst for deep observations)
    ///
    /// Moon visibility options:
    /// - "full": Only enforce when Moon is fully above horizon
    /// - "partial": Enforce when any part of Moon is visible above horizon
    #[pyo3(signature=(max_illumination, min_illumination=None, min_distance=None, max_distance=None, enforce_when_below_horizon=false, moon_visibility="full", horizon_altitude=0.0))]
    #[staticmethod]
    fn moon_phase(
        max_illumination: f64,
        min_illumination: Option<f64>,
        min_distance: Option<f64>,
        max_distance: Option<f64>,
        enforce_when_below_horizon: bool,
        moon_visibility: &str,
        horizon_altitude: f64,
    ) -> PyResult<Self> {
        if !(0.0..=1.0).contains(&max_illumination) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "max_illumination must be between 0.0 and 1.0",
            ));
        }

        if let Some(min) = min_illumination {
            if !(0.0..=1.0).contains(&min) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "min_illumination must be between 0.0 and 1.0",
                ));
            }
            if min >= max_illumination {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "min_illumination must be less than max_illumination",
                ));
            }
        }

        if let Some(min_dist) = min_distance {
            if min_dist < 0.0 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "min_distance must be non-negative",
                ));
            }
        }

        if let Some(max_dist) = max_distance {
            if max_dist < 0.0 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "max_distance must be non-negative",
                ));
            }
            if let Some(min_dist) = min_distance {
                if min_dist >= max_dist {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "min_distance must be less than max_distance",
                    ));
                }
            }
        }

        if moon_visibility != "full" && moon_visibility != "partial" {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "moon_visibility must be 'full' or 'partial'",
            ));
        }

        if !(-90.0..=90.0).contains(&horizon_altitude) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "horizon_altitude must be between -90 and 90 degrees",
            ));
        }

        let config = MoonPhaseConfig {
            max_illumination,
            min_illumination,
            min_distance,
            max_distance,
            enforce_when_below_horizon,
            moon_visibility: moon_visibility.to_string(),
            horizon_altitude,
        };

        let mut json_obj = serde_json::json!({
            "type": "moon_phase",
            "max_illumination": max_illumination,
            "enforce_when_below_horizon": enforce_when_below_horizon,
            "moon_visibility": moon_visibility,
            "horizon_altitude": horizon_altitude
        });
        if let Some(min) = min_illumination {
            json_obj["min_illumination"] = serde_json::json!(min);
        }
        if let Some(min_dist) = min_distance {
            json_obj["min_distance"] = serde_json::json!(min_dist);
        }
        if let Some(max_dist) = max_distance {
            json_obj["max_distance"] = serde_json::json!(max_dist);
        }
        let config_json = json_obj.to_string();

        Ok(PyConstraint {
            evaluator: config.to_evaluator(),
            config_json,
        })
    }

    /// Create a South Atlantic Anomaly constraint
    ///
    /// The South Atlantic Anomaly is a region of reduced magnetic field strength
    /// that increases radiation exposure for satellites.
    ///
    /// Args:
    ///     polygon (list of tuples): List of (longitude, latitude) pairs defining the SAA region boundary
    ///
    /// Returns:
    ///     Constraint: A new constraint object
    #[pyo3(signature=(polygon))]
    #[staticmethod]
    fn saa(polygon: Vec<(f64, f64)>) -> PyResult<Self> {
        if polygon.len() < 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Polygon must have at least 3 vertices",
            ));
        }

        let config = SAAConfig {
            polygon: polygon.clone(),
        };
        let config_json = serde_json::json!({
            "type": "saa",
            "polygon": polygon
        })
        .to_string();

        Ok(PyConstraint {
            evaluator: config.to_evaluator(),
            config_json,
        })
    }

    /// Create an Orbit RAM direction constraint
    ///
    /// Ensures target maintains minimum angular separation from the spacecraft's
    /// velocity vector (RAM direction). Useful for instruments that need to sample
    /// the atmosphere or for thermal management.
    ///
    /// Args:
    ///     min_angle (float): Minimum allowed angular separation from RAM direction in degrees
    ///     max_angle (float, optional): Maximum allowed angular separation from RAM direction in degrees
    ///
    /// Returns:
    ///     Constraint: A new constraint object
    #[pyo3(signature=(min_angle, max_angle=None))]
    #[staticmethod]
    fn orbit_ram(min_angle: f64, max_angle: Option<f64>) -> PyResult<Self> {
        if !(0.0..=180.0).contains(&min_angle) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "min_angle must be between 0 and 180 degrees",
            ));
        }

        if let Some(max) = max_angle {
            if !(0.0..=180.0).contains(&max) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "max_angle must be between 0 and 180 degrees",
                ));
            }
            if max <= min_angle {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "max_angle must be greater than min_angle",
                ));
            }
        }

        let config = OrbitRamConfig {
            min_angle,
            max_angle,
        };
        let mut json_obj = serde_json::json!({
            "type": "orbit_ram",
            "min_angle": min_angle
        });
        if let Some(max) = max_angle {
            json_obj["max_angle"] = serde_json::json!(max);
        }
        let config_json = json_obj.to_string();

        Ok(PyConstraint {
            evaluator: config.to_evaluator(),
            config_json,
        })
    }

    /// Create an Orbit pole direction constraint
    ///
    /// Ensures target maintains minimum angular separation from both the north and south
    /// orbital poles (directions perpendicular to the orbital plane). Useful for maintaining
    /// specific orientations relative to the spacecraft's orbit.
    ///
    /// Args:
    ///     min_angle (float): Minimum allowed angular separation from both orbital poles in degrees
    ///     max_angle (float, optional): Maximum allowed angular separation from both orbital poles in degrees
    ///     earth_limb_pole (bool, optional): If True, pole avoidance angle is earth_radius_deg + min_angle - 90.
    ///                                       Used for NASA's Neil Gehrels Swift Observatory.
    ///
    /// Returns:
    ///     Constraint: A new constraint object
    #[pyo3(signature=(min_angle, max_angle=None, earth_limb_pole=false))]
    #[staticmethod]
    fn orbit_pole(
        min_angle: f64,
        max_angle: Option<f64>,
        earth_limb_pole: Option<bool>,
    ) -> PyResult<Self> {
        if !(0.0..=180.0).contains(&min_angle) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "min_angle must be between 0 and 180 degrees",
            ));
        }

        if let Some(max) = max_angle {
            if !(0.0..=180.0).contains(&max) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "max_angle must be between 0 and 180 degrees",
                ));
            }
            if max <= min_angle {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "max_angle must be greater than min_angle",
                ));
            }
        }

        let earth_limb_pole = earth_limb_pole.unwrap_or(false);

        let config = OrbitPoleConfig {
            min_angle,
            max_angle,
            earth_limb_pole,
        };
        let mut json_obj = serde_json::json!({
            "type": "orbit_pole",
            "min_angle": min_angle,
            "earth_limb_pole": earth_limb_pole
        });
        if let Some(max) = max_angle {
            json_obj["max_angle"] = serde_json::json!(max);
        }
        let config_json = json_obj.to_string();

        Ok(PyConstraint {
            evaluator: config.to_evaluator(),
            config_json,
        })
    }

    /// Create an Altitude/Azimuth constraint
    ///
    /// Args:
    ///     min_altitude (float, optional): Minimum allowed altitude in degrees, -90 to 90
    ///         (0 = local horizontal, 90 = zenith; negative is below horizontal)
    ///     max_altitude (float, optional): Maximum allowed altitude in degrees
    ///     min_azimuth (float, optional): Minimum allowed azimuth in degrees (0 = North, 90 = East)
    ///     max_azimuth (float, optional): Maximum allowed azimuth in degrees
    ///     polygon (list of tuples, optional): List of (altitude, azimuth) pairs defining allowed region
    ///
    /// Returns:
    ///     Constraint: A new constraint object
    ///
    /// Altitude and azimuth define the target's position in the sky:
    /// - Altitude: Angular distance from horizon (0° = horizon, 90° = zenith)
    /// - Azimuth: Angular distance from North, measured eastward (0° = North, 90° = East, etc.)
    ///
    /// For azimuth ranges that cross North (e.g., 330° to 30°), specify min_azimuth > max_azimuth.
    /// If polygon is provided, the target must be inside this polygon to satisfy the constraint.
    #[pyo3(signature=(min_altitude=None, max_altitude=None, min_azimuth=None, max_azimuth=None, polygon=None))]
    #[staticmethod]
    fn alt_az(
        min_altitude: Option<f64>,
        max_altitude: Option<f64>,
        min_azimuth: Option<f64>,
        max_azimuth: Option<f64>,
        polygon: Option<Vec<(f64, f64)>>,
    ) -> PyResult<Self> {
        let config = AltAzConfig {
            min_altitude,
            max_altitude,
            min_azimuth,
            max_azimuth,
            polygon: polygon.clone(),
        };

        config
            .validate()
            .map_err(pyo3::exceptions::PyValueError::new_err)?;

        let mut json_obj = serde_json::json!({
            "type": "alt_az"
        });
        if let Some(min_alt) = min_altitude {
            json_obj["min_altitude"] = serde_json::json!(min_alt);
        }
        if let Some(max_alt) = max_altitude {
            json_obj["max_altitude"] = serde_json::json!(max_alt);
        }
        if let Some(min_az) = min_azimuth {
            json_obj["min_azimuth"] = serde_json::json!(min_az);
        }
        if let Some(max_az) = max_azimuth {
            json_obj["max_azimuth"] = serde_json::json!(max_az);
        }
        if let Some(poly) = polygon {
            json_obj["polygon"] = serde_json::json!(poly);
        }
        let config_json = json_obj.to_string();

        Ok(PyConstraint {
            evaluator: config.to_evaluator(),
            config_json,
        })
    }

    /// Create a generic solar system body avoidance constraint
    ///
    /// The exclusion zone can be defined as a circular angular separation (min_angle) or as
    /// a polygon in the instrument frame (fov_polygon). These are mutually exclusive.
    ///
    /// Args:
    ///     body (str): Body identifier - NAIF ID or name (e.g., "Jupiter", "499", "Mars")
    ///     min_angle (float, optional): Minimum allowed angular separation in degrees (circle mode)
    ///     max_angle (float, optional): Maximum allowed angular separation in degrees (circle mode only)
    ///     fov_polygon (list[tuple[float, float]], optional): Polygon FoV as (u_deg, v_deg) vertices
    ///         in the instrument frame. At roll=0, +u points east and +v points north.
    ///         Mutually exclusive with min_angle.
    ///     roll_deg (float, optional): Right-handed spacecraft roll in degrees about the
    ///         boresight (+u turns from east toward north). Only used with fov_polygon.
    ///         None (default) sweeps all rolls and requires the body to be inside at every
    ///         roll for a violation.
    ///
    /// Returns:
    ///     Constraint: A new constraint object
    ///
    /// Note:
    ///     Supported bodies depend on the ephemeris type and loaded kernels.
    ///     Common bodies: Sun (10), Moon (301), planets (199, 299, 399, 499, 599, 699, 799, 899)
    #[pyo3(signature=(body, min_angle=None, max_angle=None, fov_polygon=None, roll_deg=None))]
    #[staticmethod]
    fn body_proximity(
        body: String,
        min_angle: Option<f64>,
        max_angle: Option<f64>,
        fov_polygon: Option<Vec<(f64, f64)>>,
        roll_deg: Option<f64>,
    ) -> PyResult<Self> {
        let has_angle = min_angle.is_some();
        let has_polygon = fov_polygon.is_some();

        match (has_angle, has_polygon) {
            (false, false) => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "either min_angle or fov_polygon must be specified",
                ))
            }
            (true, true) => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "min_angle and fov_polygon are mutually exclusive",
                ))
            }
            _ => {}
        }

        if let Some(min) = min_angle {
            if !(0.0..=180.0).contains(&min) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "min_angle must be between 0 and 180 degrees",
                ));
            }
            if let Some(max) = max_angle {
                if !(0.0..=180.0).contains(&max) {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "max_angle must be between 0 and 180 degrees",
                    ));
                }
                if max <= min {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "max_angle must be greater than min_angle",
                    ));
                }
            }
        }

        if has_angle && roll_deg.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "roll_deg has no effect with min_angle",
            ));
        }

        if has_angle && max_angle.is_none() {
            // max_angle only meaningful in circle mode; check already done above
        }

        if let Some(ref poly) = fov_polygon {
            if poly.len() < 3 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "fov_polygon must have at least 3 vertices",
                ));
            }
        }

        if let Some(r) = roll_deg {
            if !r.is_finite() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "roll_deg must be a finite number when provided",
                ));
            }
        }

        let poly_array: Option<Vec<[f64; 2]>> = fov_polygon
            .as_ref()
            .map(|v| v.iter().map(|&(u, v)| [u, v]).collect());

        let config = BodyProximityConfig {
            body: body.clone(),
            min_angle,
            max_angle,
            fov_polygon: poly_array.clone(),
            roll_deg,
        };

        let mut json_obj = serde_json::json!({ "type": "body", "body": body });
        if let Some(min) = min_angle {
            json_obj["min_angle"] = serde_json::json!(min);
        }
        if let Some(max) = max_angle {
            json_obj["max_angle"] = serde_json::json!(max);
        }
        if let Some(ref poly) = poly_array {
            json_obj["fov_polygon"] = serde_json::json!(poly);
        }
        if let Some(r) = roll_deg {
            json_obj["roll_deg"] = serde_json::json!(r);
        }
        let config_json = json_obj.to_string();

        Ok(PyConstraint {
            evaluator: config.to_evaluator(),
            config_json,
        })
    }

    /// Create a bright star avoidance constraint
    ///
    /// Violated when any catalog star falls within the telescope field of view.
    ///
    /// Args:
    ///     stars (list[tuple[float, float]]): Stars to avoid as (ra_deg, dec_deg) pairs.
    ///     fov_radius (float, optional): Circular FoV radius in degrees. Mutually exclusive
    ///         with fov_polygon.
    ///     fov_polygon (list[tuple[float, float]], optional): Polygon FoV as a list of
    ///         (u_deg, v_deg) vertices in the instrument frame. At roll=0, +u points east
    ///         and +v points north. Mutually exclusive with fov_radius.
    ///     roll_deg (float, optional): Right-handed spacecraft roll in degrees about the
    ///         boresight (+u turns from east toward north). Only used with fov_polygon.
    ///         None (default) sweeps all rolls and requires a star inside the FoV at every
    ///         roll for a violation.
    ///
    /// Returns:
    ///     Constraint: A new constraint object
    #[pyo3(signature = (stars, fov_radius=None, fov_polygon=None, roll_deg=None))]
    #[staticmethod]
    fn bright_star(
        stars: Vec<(f64, f64)>,
        fov_radius: Option<f64>,
        fov_polygon: Option<Vec<(f64, f64)>>,
        roll_deg: Option<f64>,
    ) -> PyResult<Self> {
        if stars.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "stars list cannot be empty",
            ));
        }
        match (&fov_radius, &fov_polygon) {
            (None, None) => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "either fov_radius or fov_polygon must be specified",
                ))
            }
            (Some(_), Some(_)) => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "fov_radius and fov_polygon are mutually exclusive",
                ))
            }
            _ => {}
        }
        if let Some(r) = fov_radius {
            if !(0.0..=180.0).contains(&r) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "fov_radius must be between 0 and 180 degrees",
                ));
            }
        }
        if let Some(ref poly) = fov_polygon {
            if poly.len() < 3 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "fov_polygon must have at least 3 vertices",
                ));
            }
        }
        if let Some(r) = roll_deg {
            if !r.is_finite() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "roll_deg must be a finite number when provided",
                ));
            }
        }
        if fov_radius.is_some() && roll_deg.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "roll_deg has no effect with fov_radius",
            ));
        }

        let stars_arr: Vec<[f64; 2]> = stars.iter().map(|&(ra, dec)| [ra, dec]).collect();
        let poly_arr: Option<Vec<[f64; 2]>> = fov_polygon
            .as_ref()
            .map(|verts| verts.iter().map(|&(u, v)| [u, v]).collect());

        let config = BrightStarConfig {
            stars: stars_arr.clone(),
            fov_radius,
            fov_polygon: poly_arr.clone(),
            roll_deg,
        };

        let mut json_obj = serde_json::json!({
            "type": "bright_star",
            "stars": stars_arr,
        });
        if let Some(r) = fov_radius {
            json_obj["fov_radius"] = serde_json::json!(r);
        }
        if let Some(ref p) = poly_arr {
            json_obj["fov_polygon"] = serde_json::json!(p);
            json_obj["roll_deg"] = serde_json::json!(roll_deg);
        }
        let config_json = json_obj.to_string();

        Ok(PyConstraint {
            evaluator: config.to_evaluator(),
            config_json,
        })
    }

    /// Create a constraint from JSON configuration
    ///
    /// Args:
    ///     json_str (str): JSON string containing constraint configuration
    ///
    /// Returns:
    ///     Constraint: A new constraint object
    ///
    /// Example JSON formats:
    ///     {"type": "sun", "min_angle": 45.0}
    ///     {"type": "moon", "min_angle": 10.0}
    ///     {"type": "eclipse", "umbra_only": true}
    ///     {"type": "boresight_offset", "constraint": {...}, "roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 1.5}
    ///     {"type": "and", "constraints": [...]}
    ///     {"type": "or", "constraints": [...]}
    ///     {"type": "xor", "constraints": [...]}  // exactly one violated -> violation
    ///     {"type": "at_least", "min_violated": 2, "constraints": [...]}  // k-of-n violated -> violation
    ///     {"type": "not", "constraint": {...}}
    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        let value: serde_json::Value = serde_json::from_str(json_str)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Invalid JSON: {e}")))?;

        // Samples are supplied when evaluating, never stored in a constraint.
        if super::json_parser::carries_samples(&value) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "samples are not part of a serialized constraint: attach them when \
                 evaluating with with_site_conditions(samples_json) or with_sky_brightness(samples_json)",
            ));
        }
        let evaluator = parse_constraint_json(&value)?;

        Ok(PyConstraint {
            evaluator,
            config_json: json_str.to_string(),
        })
    }

    /// Build a constraint from JSON in which sampled constraints already
    /// carry their samples. Used by the Python models, which keep the samples
    /// beside each constraint; `to_json` still leaves them out.
    #[staticmethod]
    fn _from_json_with_samples(json_str: &str) -> PyResult<Self> {
        let value: serde_json::Value = serde_json::from_str(json_str)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Invalid JSON: {e}")))?;
        let evaluator = parse_constraint_json(&value)?;
        Ok(PyConstraint {
            evaluator,
            config_json: json_str.to_string(),
        })
    }

    /// Return a copy of this constraint evaluated against site-condition samples
    ///
    /// Args:
    ///     samples_json (str): JSON array of samples, each with `valid_from`,
    ///         `valid_until` and any of `seeing_arcsec`, `transparency`,
    ///         `pwv_mm`, `site`, `source`
    ///
    /// Returns:
    ///     Constraint: A new constraint in which every `site_conditions`
    ///     constraint, at any depth, is judged against these samples. They
    ///     replace any attached before. A constraint with no `site_conditions`
    ///     part is returned unchanged.
    ///
    /// The samples are used for evaluation only: `to_json` and `to_dict` give
    /// the constraint without them.
    fn with_site_conditions(&self, samples_json: &str) -> PyResult<Self> {
        self.with_samples_for("site_conditions", samples_json)
    }

    /// Return a copy of this constraint evaluated against sky-brightness samples
    ///
    /// Args:
    ///     samples_json (str): JSON array of samples, each with `valid_from`,
    ///         `valid_until`, `band` and any of `sky_mag_arcsec2`,
    ///         `sky_brightness`, `zodi_brightness`, `ra_deg`, `dec_deg`,
    ///         `radius_deg`, `source`
    ///
    /// Returns:
    ///     Constraint: A new constraint in which every `sky_background`
    ///     constraint, at any depth, is judged against these samples. They
    ///     replace any attached before. A constraint with no `sky_background`
    ///     part is returned unchanged.
    ///
    /// The samples are used for evaluation only: `to_json` and `to_dict` give
    /// the constraint without them.
    fn with_sky_brightness(&self, samples_json: &str) -> PyResult<Self> {
        self.with_samples_for("sky_background", samples_json)
    }

    /// Whether a violation makes an observation ineligible or only unmet a preference
    ///
    /// Returns:
    ///     str: "required" or "preferred". A constraint whose JSON omits `status`
    ///     is "required".
    ///
    /// The status is metadata for whoever interprets a result. It never changes
    /// how the constraint is evaluated. On a combinator it describes the result of
    /// the whole expression; children keep any status of their own in the JSON.
    #[getter]
    fn status(&self) -> PyResult<String> {
        let value: serde_json::Value = serde_json::from_str(&self.config_json)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Invalid JSON: {e}")))?;
        Ok(super::json_parser::constraint_status(&value)?.to_string())
    }

    /// Return a copy of this constraint with the given status
    ///
    /// Args:
    ///     status (str): "required" or "preferred"
    ///
    /// Returns:
    ///     Constraint: A new constraint that evaluates identically and whose JSON
    ///     carries the status. Statuses on nested constraints are left unchanged.
    fn with_status(&self, status: &str) -> PyResult<Self> {
        let status = super::json_parser::validate_status(status)?;
        let mut value: serde_json::Value = serde_json::from_str(&self.config_json)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Invalid JSON: {e}")))?;
        let object = value.as_object_mut().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("Constraint JSON must be an object")
        })?;
        object.insert("status".to_string(), serde_json::json!(status));
        let evaluator = parse_constraint_json(&value)?;
        Ok(PyConstraint {
            evaluator,
            config_json: value.to_string(),
        })
    }

    /// Combine constraints with logical AND
    ///
    /// Args:
    ///     *constraints: Variable number of Constraint objects
    ///
    /// Returns:
    ///     Constraint: A new constraint that is satisfied only if all input constraints are satisfied
    #[staticmethod]
    #[pyo3(name = "and_", signature = (*constraints))]
    fn and(constraints: Vec<PyRef<PyConstraint>>) -> PyResult<Self> {
        if constraints.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "At least one constraint required for AND",
            ));
        }

        let configs: Vec<serde_json::Value> = constraints
            .iter()
            .map(|c| serde_json::from_str(&c.config_json).unwrap())
            .collect();

        let config_json = serde_json::json!({
            "type": "and",
            "constraints": configs
        })
        .to_string();

        let evaluator = parse_constraint_json(&serde_json::from_str(&config_json).unwrap())?;

        Ok(PyConstraint {
            evaluator,
            config_json,
        })
    }

    /// Combine this constraint with others using logical AND (instance method)
    ///
    /// Args:
    ///     *constraints: Variable number of Constraint objects to combine with self
    ///
    /// Returns:
    ///     Constraint: A new constraint that is violated only if ALL input constraints are violated
    ///
    /// Example:
    ///     >>> combined = sun_constraint.combine_and(moon_constraint, saa_constraint)
    #[pyo3(signature = (*constraints))]
    fn combine_and(&self, constraints: Vec<PyRef<PyConstraint>>) -> PyResult<Self> {
        // Start with self's config
        let mut configs: Vec<serde_json::Value> =
            vec![serde_json::from_str(&self.config_json).unwrap()];

        // Add all other constraints
        configs.extend(
            constraints
                .iter()
                .map(|c| serde_json::from_str(&c.config_json).unwrap()),
        );

        let config_json = serde_json::json!({
            "type": "and",
            "constraints": configs
        })
        .to_string();

        let evaluator = parse_constraint_json(&serde_json::from_str(&config_json).unwrap())?;

        Ok(PyConstraint {
            evaluator,
            config_json,
        })
    }

    /// Combine constraints with logical OR
    ///
    /// Args:
    ///     *constraints: Variable number of Constraint objects
    ///
    /// Returns:
    ///     Constraint: A new constraint that is satisfied if any input constraint is satisfied
    #[staticmethod]
    #[pyo3(name = "or_", signature = (*constraints))]
    fn or(constraints: Vec<PyRef<PyConstraint>>) -> PyResult<Self> {
        if constraints.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "At least one constraint required for OR",
            ));
        }

        let configs: Vec<serde_json::Value> = constraints
            .iter()
            .map(|c| serde_json::from_str(&c.config_json).unwrap())
            .collect();

        let config_json = serde_json::json!({
            "type": "or",
            "constraints": configs
        })
        .to_string();

        let evaluator = parse_constraint_json(&serde_json::from_str(&config_json).unwrap())?;

        Ok(PyConstraint {
            evaluator,
            config_json,
        })
    }

    /// Combine this constraint with others using logical OR (instance method)
    ///
    /// Args:
    ///     *constraints: Variable number of Constraint objects to combine with self
    ///
    /// Returns:
    ///     Constraint: A new constraint that is violated if ANY input constraint is violated
    ///
    /// Example:
    ///     >>> combined = sun_constraint.combine_or(moon_constraint, saa_constraint)
    #[pyo3(signature = (*constraints))]
    fn combine_or(&self, constraints: Vec<PyRef<PyConstraint>>) -> PyResult<Self> {
        // Start with self's config
        let mut configs: Vec<serde_json::Value> =
            vec![serde_json::from_str(&self.config_json).unwrap()];

        // Add all other constraints
        configs.extend(
            constraints
                .iter()
                .map(|c| serde_json::from_str(&c.config_json).unwrap()),
        );

        let config_json = serde_json::json!({
            "type": "or",
            "constraints": configs
        })
        .to_string();

        let evaluator = parse_constraint_json(&serde_json::from_str(&config_json).unwrap())?;

        Ok(PyConstraint {
            evaluator,
            config_json,
        })
    }

    /// Combine constraints with logical XOR
    ///
    /// Args:
    ///     *constraints: Variable number of Constraint objects (minimum 2)
    ///
    /// Returns:
    ///     Constraint: A new constraint that is violated when EXACTLY ONE input constraint is violated
    #[staticmethod]
    #[pyo3(name = "xor_", signature = (*constraints))]
    fn xor(constraints: Vec<PyRef<PyConstraint>>) -> PyResult<Self> {
        if constraints.len() < 2 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "At least two constraints required for XOR",
            ));
        }

        let configs: Vec<serde_json::Value> = constraints
            .iter()
            .map(|c| serde_json::from_str(&c.config_json).unwrap())
            .collect();

        let config_json = serde_json::json!({
            "type": "xor",
            "constraints": configs
        })
        .to_string();

        let evaluator = parse_constraint_json(&serde_json::from_str(&config_json).unwrap())?;

        Ok(PyConstraint {
            evaluator,
            config_json,
        })
    }

    /// Combine constraints with threshold logic (k-of-n)
    ///
    /// Args:
    ///     min_violated: Minimum number of sub-constraints that must be violated
    ///                   for this combined constraint to be violated (k)
    ///     constraints: List of sub-constraints (n)
    ///
    /// Returns:
    ///     Constraint: A new constraint violated when at least `min_violated` sub-constraints
    ///         are violated
    #[staticmethod]
    fn at_least(min_violated: usize, constraints: Vec<PyRef<PyConstraint>>) -> PyResult<Self> {
        if constraints.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "At least one constraint required for at_least",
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

        let configs: Vec<serde_json::Value> = constraints
            .iter()
            .map(|c| serde_json::from_str(&c.config_json).unwrap())
            .collect();

        let config_json = serde_json::json!({
            "type": "at_least",
            "min_violated": min_violated,
            "constraints": configs
        })
        .to_string();

        let evaluator = parse_constraint_json(&serde_json::from_str(&config_json).unwrap())?;

        Ok(PyConstraint {
            evaluator,
            config_json,
        })
    }

    /// Negate a constraint with logical NOT
    ///
    /// Args:
    ///     constraint (Constraint): Constraint to negate
    ///
    /// Returns:
    ///     Constraint: A new constraint that is satisfied when the input is violated
    #[staticmethod]
    #[pyo3(name = "not_")]
    fn not(constraint: PyRef<PyConstraint>) -> PyResult<Self> {
        let config: serde_json::Value = serde_json::from_str(&constraint.config_json).unwrap();

        let config_json = serde_json::json!({
            "type": "not",
            "constraint": config
        })
        .to_string();

        let evaluator = parse_constraint_json(&serde_json::from_str(&config_json).unwrap())?;

        Ok(PyConstraint {
            evaluator,
            config_json,
        })
    }

    /// Apply a fixed boresight offset to a constraint using Euler angles
    ///
    /// This wraps an existing constraint and evaluates it at a rotated target direction,
    /// enabling shared-axis telescope planning where secondary instruments are offset
    /// from the primary boresight.
    ///
    /// ``roll_deg`` represents the fixed mechanical roll of the instrument relative to
    /// the spacecraft coordinate frame.  It defaults to ``0.0`` (instrument aligned with
    /// spacecraft).  Spacecraft roll at observation time is applied separately via
    /// ``target_roll`` on the evaluation methods.
    ///
    /// Args:
    ///     constraint (Constraint): Inner constraint to evaluate at offset direction
    ///     roll_deg (float): Fixed instrument roll offset about boresight +X in degrees,
    ///         relative to the spacecraft's nominal roll frame.  Default ``0.0``.
    ///     roll_clockwise (bool): If True, positive roll is clockwise when looking along +X.
    ///     roll_reference (str): Roll-zero reference axis: "north" (default) or "sun".
    ///     pitch_deg (float): Pitch angle about +Y in degrees
    ///     yaw_deg (float): Yaw angle about +Z in degrees
    ///     twist_deg (float): Additional roll about the offset line of sight in
    ///         degrees, positive from instrument +Y toward +Z.
    ///
    /// Returns:
    ///     Constraint: A new boresight-offset wrapped constraint
    #[staticmethod]
    #[pyo3(signature = (constraint, roll_deg=0.0, roll_clockwise=false, roll_reference="north", pitch_deg=0.0, yaw_deg=0.0, twist_deg=0.0))]
    fn boresight_offset(
        constraint: PyRef<PyConstraint>,
        roll_deg: f64,
        roll_clockwise: bool,
        roll_reference: &str,
        pitch_deg: f64,
        yaw_deg: f64,
        twist_deg: f64,
    ) -> PyResult<Self> {
        if !roll_deg.is_finite() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "roll_deg must be a finite number",
            ));
        }
        if !pitch_deg.is_finite() || !yaw_deg.is_finite() || !twist_deg.is_finite() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "pitch_deg, yaw_deg and twist_deg must be finite numbers",
            ));
        }

        let roll_reference_normalized = roll_reference.to_ascii_lowercase();
        if roll_reference_normalized != "sun" && roll_reference_normalized != "north" {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "roll_reference must be either 'sun' or 'north'",
            ));
        }

        let config: serde_json::Value = serde_json::from_str(&constraint.config_json).unwrap();

        let mut config_obj = serde_json::json!({
            "type": "boresight_offset",
            "constraint": config,
            "roll_clockwise": roll_clockwise,
            "roll_reference": roll_reference_normalized,
            "pitch_deg": pitch_deg,
            "yaw_deg": yaw_deg,
            "twist_deg": twist_deg
        });

        config_obj["roll_deg"] = serde_json::json!(roll_deg);

        let config_json = config_obj.to_string();
        let evaluator = parse_constraint_json(&serde_json::from_str(&config_json).unwrap())?;

        Ok(PyConstraint {
            evaluator,
            config_json,
        })
    }

    /// Evaluate constraint against any supported ephemeris type
    ///
    /// Args:
    ///     ephemeris: One of `TLEEphemeris`, `SPICEEphemeris`, `GroundEphemeris`, `OEMEphemeris`, `FileEphemeris`, or `ParquetEphemeris`
    ///     target_ra (float): Target right ascension in degrees (ICRS/J2000)
    ///     target_dec (float): Target declination in degrees (ICRS/J2000)
    ///     times (datetime or list[datetime], optional): Specific time(s) to evaluate.
    ///         Can be a single datetime or list of datetimes. If provided, only these
    ///         times will be evaluated (must exist in the ephemeris).
    ///     indices (int or list[int], optional): Specific time index/indices to evaluate.
    ///         Can be a single index or list of indices into the ephemeris timestamp array.
    ///     target_roll (float, optional): Fixed spacecraft roll in degrees.  When
    ///         omitted and the constraint is roll-dependent, every roll is swept and a
    ///         timestamp counts as violated only if no orientation clears it.
    ///     n_roll_samples (int, optional): Number of roll angles swept uniformly over
    ///         [0°, 360°) in that free-roll case.  Ignored when `target_roll` is given
    ///         or the constraint does not depend on roll.
    ///
    /// Returns:
    ///     ConstraintResult: Result containing violation windows
    ///
    /// Note:
    ///     Only one of `times` or `indices` should be provided. If neither is provided,
    ///     all ephemeris times are evaluated.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (ephemeris, target_ra, target_dec, times=None, indices=None, target_roll=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=false))]
    fn evaluate(
        &self,
        py: Python,
        ephemeris: Py<PyAny>,
        target_ra: f64,
        target_dec: f64,
        times: Option<&Bound<PyAny>>,
        indices: Option<&Bound<PyAny>>,
        target_roll: Option<f64>,
        n_roll_samples: usize,
        apparent: bool,
    ) -> PyResult<ConstraintResult> {
        Self::validate_n_roll_samples(n_roll_samples)?;
        if let Some(roll) = target_roll {
            Self::validate_target_roll(roll)?;
        }
        let bound = ephemeris.bind(py);
        self.with_evaluation_ephemeris(bound, times, indices, |ephem_ref, time_indices| {
            if apparent {
                let grid = self.grid_apparent(
                    ephem_ref,
                    &[target_ra],
                    &[target_dec],
                    time_indices.as_deref(),
                    n_roll_samples,
                    target_roll,
                )?;
                return Ok(grid.target(0));
            }
            self.eval_with_ephemeris(
                &*self.evaluator,
                ephem_ref,
                target_ra,
                target_dec,
                time_indices.clone(),
                n_roll_samples,
                target_roll,
            )
        })
    }

    /// Evaluate constraint for multiple targets and return one result per target.
    ///
    /// `target_rolls` gives a fixed spacecraft roll per target; entries left unset
    /// sweep `n_roll_samples` roll angles uniformly over [0°, 360°) and count a
    /// timestamp as violated only where no orientation clears the constraint.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (ephemeris, target_ras, target_decs, times=None, indices=None, target_rolls=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=false))]
    fn evaluate_batch(
        &self,
        py: Python,
        ephemeris: Py<PyAny>,
        target_ras: Vec<f64>,
        target_decs: Vec<f64>,
        times: Option<&Bound<PyAny>>,
        indices: Option<&Bound<PyAny>>,
        target_rolls: Option<Vec<f64>>,
        n_roll_samples: usize,
        apparent: bool,
    ) -> PyResult<Vec<ConstraintResult>> {
        Self::validate_n_roll_samples(n_roll_samples)?;
        if target_ras.len() != target_decs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_ras and target_decs must have the same length",
            ));
        }
        if target_rolls
            .as_ref()
            .is_some_and(|rolls| rolls.len() != target_ras.len())
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_rolls must have the same length as target_ras and target_decs",
            ));
        }
        let bound = ephemeris.bind(py);
        let Some(rolls) = target_rolls else {
            return self.with_evaluation_ephemeris(
                bound,
                times,
                indices,
                |ephem_ref, time_indices| {
                    Ok(self
                        .grid(
                            ephem_ref,
                            &target_ras,
                            &target_decs,
                            time_indices.as_deref(),
                            n_roll_samples,
                            None,
                            apparent,
                        )?
                        .into_results())
                },
            );
        };
        let groups = Self::build_roll_groups(&rolls)?;
        self.with_evaluation_ephemeris(bound, times, indices, |ephem_ref, time_indices| {
            let mut results: Vec<Option<ConstraintResult>> =
                (0..target_ras.len()).map(|_| None).collect();
            for group_indices in groups.values() {
                let roll = rolls[group_indices[0]];
                let (ras, decs) =
                    Self::extract_group_targets(&target_ras, &target_decs, group_indices);
                let group_results = self
                    .grid(
                        ephem_ref,
                        &ras,
                        &decs,
                        time_indices.as_deref(),
                        n_roll_samples,
                        Some(roll),
                        apparent,
                    )?
                    .into_results();
                if group_results.len() != group_indices.len() {
                    return Err(pyo3::exceptions::PyRuntimeError::new_err(
                        "Batch evaluation returned an incorrect number of results",
                    ));
                }
                for (result, &idx) in group_results.into_iter().zip(group_indices) {
                    results[idx] = Some(result);
                }
            }
            results
                .into_iter()
                .enumerate()
                .map(|(idx, result)| {
                    result.ok_or_else(|| {
                        pyo3::exceptions::PyRuntimeError::new_err(format!(
                            "Batch evaluation did not produce a result for target index {}",
                            idx
                        ))
                    })
                })
                .collect()
        })
    }

    /// Evaluate the constraint for every target at every time and return the
    /// grid as arrays.
    ///
    /// Same arguments, time handling, roll semantics and polarity as
    /// `evaluate_batch`, without one result object per target: the mask, the
    /// named values and the per-leaf masks stay `(n_targets, n_times)` arrays.
    ///
    /// Args:
    ///     ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, OEMEphemeris, FileEphemeris, or ParquetEphemeris
    ///     target_ras (array-like): Right ascensions in degrees (ICRS/J2000)
    ///     target_decs (array-like): Declinations in degrees (ICRS/J2000)
    ///     times (datetime, list[datetime] or datetime64 array, optional): Times to evaluate
    ///     indices (int or list[int], optional): Time indices to evaluate
    ///     target_rolls (list[float | None], optional): Per-target spacecraft roll in
    ///         degrees; ``None`` entries (or ``target_rolls=None``) sweep
    ///         ``n_roll_samples`` rolls for roll-dependent constraints.
    ///     n_roll_samples (int, optional): Roll angles swept in the free-roll case.
    ///     apparent (bool, optional): Measure apparent rather than geometric angles.
    ///
    /// Returns:
    ///     GridResult: ``constraint_array`` (n_targets, n_times) bool (True =
    ///     violated, equal to ``in_constraint_batch``), ``visibility_flags``,
    ///     ``constraint_values``, ``component_violated``, ``cause_value_keys``,
    ///     ``constraint_name``, ``timestamp``, ``ras``, ``decs`` and ``target(i)``.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (ephemeris, target_ras, target_decs, times=None, indices=None, target_rolls=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=false))]
    fn evaluate_grid(
        &self,
        py: Python,
        ephemeris: Py<PyAny>,
        target_ras: &Bound<PyAny>,
        target_decs: &Bound<PyAny>,
        times: Option<&Bound<PyAny>>,
        indices: Option<&Bound<PyAny>>,
        target_rolls: Option<Vec<Option<f64>>>,
        n_roll_samples: usize,
        apparent: bool,
    ) -> PyResult<GridResult> {
        Self::validate_n_roll_samples(n_roll_samples)?;
        let target_ras = extract_f64s(target_ras, "target_ras")?;
        let target_decs = extract_f64s(target_decs, "target_decs")?;
        let n_targets = target_ras.len();
        if target_decs.len() != n_targets {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_ras and target_decs must have the same length",
            ));
        }
        // Targets that share a roll (or the lack of one) are evaluated together.
        let mut groups: std::collections::BTreeMap<Option<u64>, Vec<usize>> =
            std::collections::BTreeMap::new();
        match &target_rolls {
            Some(rolls) => {
                if rolls.len() != n_targets {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "target_rolls must have the same length as target_ras and target_decs",
                    ));
                }
                for (index, roll) in rolls.iter().enumerate() {
                    if let Some(roll) = roll {
                        Self::validate_target_roll(*roll)?;
                    }
                    groups
                        .entry(roll.map(f64::to_bits))
                        .or_default()
                        .push(index);
                }
            }
            None => {
                groups.insert(None, (0..n_targets).collect());
            }
        }
        let bound = ephemeris.bind(py);
        let grid =
            self.with_evaluation_ephemeris(bound, times, indices, |ephem_ref, time_indices| {
                let mut parts = Vec::with_capacity(groups.len());
                for (roll, members) in &groups {
                    let whole = members.len() == n_targets;
                    let (ras, decs) = if whole {
                        (target_ras.clone(), target_decs.clone())
                    } else {
                        Self::extract_group_targets(&target_ras, &target_decs, members)
                    };
                    parts.push((
                        members.clone(),
                        self.grid(
                            ephem_ref,
                            &ras,
                            &decs,
                            time_indices.as_deref(),
                            n_roll_samples,
                            roll.map(f64::from_bits),
                            apparent,
                        )?,
                    ));
                }
                GridEvaluation::from_target_groups(self.evaluator.name(), n_targets, parts)
                    .ok_or_else(|| {
                        pyo3::exceptions::PyRuntimeError::new_err(
                            "Grid evaluation produced no result",
                        )
                    })
            })?;
        Ok(GridResult::new(
            grid,
            target_ras,
            target_decs,
            self.evaluator.cause_tags(),
        ))
    }

    /// Check if targets are in-constraint for multiple RA/Dec positions (vectorized)
    ///
    /// This method efficiently evaluates the constraint for many target positions
    /// at once, returning a 2D boolean array where rows correspond to targets
    /// and columns correspond to times.
    ///
    /// Args:
    ///     ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, OEMEphemeris, FileEphemeris, or ParquetEphemeris
    ///     target_ras (array-like): Array of right ascensions in degrees (ICRS/J2000)
    ///     target_decs (array-like): Array of declinations in degrees (ICRS/J2000)
    ///     times (datetime or list[datetime], optional): Specific times to evaluate
    ///     indices (int or list[int], optional): Specific time index/indices to evaluate
    ///     target_rolls (list[float], optional): Per-target spacecraft roll angles in degrees
    ///
    /// Returns:
    ///     numpy.ndarray: 2D boolean array of shape (n_targets, n_times) where True
    ///                    indicates the constraint is VIOLATED (target not allowed) at that time
    ///
    /// Example:
    ///     >>> ras = [10.0, 20.0, 30.0]  # Three targets
    ///     >>> decs = [45.0, -10.0, 60.0]
    ///     >>> violations = constraint.in_constraint_batch(ephem, ras, decs)
    ///     >>> violations.shape  # (3, n_times)
    ///     >>> violations[0, :]  # Violations for first target across all times
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (ephemeris, target_ras, target_decs, times=None, indices=None, target_rolls=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=false))]
    fn in_constraint_batch(
        &self,
        py: Python,
        ephemeris: Py<PyAny>,
        target_ras: Vec<f64>,
        target_decs: Vec<f64>,
        times: Option<&Bound<PyAny>>,
        indices: Option<&Bound<PyAny>>,
        target_rolls: Option<Vec<f64>>,
        n_roll_samples: usize,
        apparent: bool,
    ) -> PyResult<Py<PyAny>> {
        Self::validate_n_roll_samples(n_roll_samples)?;
        if target_ras.len() != target_decs.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "target_ras and target_decs must have the same length",
            ));
        }
        if let Some(rolls) = &target_rolls {
            if rolls.len() != target_ras.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "target_rolls must have the same length as target_ras and target_decs",
                ));
            }
            rolls
                .iter()
                .try_for_each(|&roll| Self::validate_target_roll(roll))?;
        }
        let bound = ephemeris.bind(py);
        let result =
            self.with_evaluation_ephemeris(bound, times, indices, |ephem_ref, time_indices| {
                self.mask_rows(
                    ephem_ref,
                    time_indices.as_deref(),
                    &target_ras,
                    &target_decs,
                    target_rolls.as_deref(),
                    n_roll_samples,
                    apparent,
                )
            })?;
        use numpy::IntoPyArray;
        Ok(result.into_pyarray(py).into())
    }

    /// Number of times at which each target is in-constraint
    ///
    /// The row sums of ``in_constraint_batch``, without building the
    /// (n_targets, n_times) mask: targets are evaluated a block at a time.
    ///
    /// Args:
    ///     As ``in_constraint_batch``.
    ///
    /// Returns:
    ///     tuple[numpy.ndarray, int]: int64 array of shape (n_targets,) with the
    ///     number of times each target VIOLATES the constraint, and the number
    ///     of times evaluated.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (ephemeris, target_ras, target_decs, times=None, indices=None, target_rolls=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=false))]
    fn violated_count(
        &self,
        py: Python,
        ephemeris: Py<PyAny>,
        target_ras: &Bound<PyAny>,
        target_decs: &Bound<PyAny>,
        times: Option<&Bound<PyAny>>,
        indices: Option<&Bound<PyAny>>,
        target_rolls: Option<Vec<f64>>,
        n_roll_samples: usize,
        apparent: bool,
    ) -> PyResult<(Py<PyAny>, usize)> {
        let mut counts: Vec<i64> = Vec::new();
        let n_times = self.reduce_rows(
            py,
            &ephemeris,
            target_ras,
            target_decs,
            times,
            indices,
            target_rolls,
            n_roll_samples,
            apparent,
            |row| row.iter().filter(|&&violated| violated).count() as i64,
            |count| counts.push(count),
        )?;
        use numpy::IntoPyArray;
        Ok((counts.into_pyarray(py).into_any().unbind(), n_times))
    }

    /// Runs of consecutive times at which each target is NOT in-constraint
    ///
    /// The visibility windows of every row of ``in_constraint_batch``, without
    /// building the (n_targets, n_times) mask: targets are evaluated a block
    /// at a time.
    ///
    /// Args:
    ///     As ``in_constraint_batch``.
    ///
    /// Returns:
    ///     tuple[numpy.ndarray, numpy.ndarray, int]: int64 array of shape
    ///     (n_targets,) with the number of windows of each target; int64 array
    ///     of shape (n_windows, 2) with the first and last time index of each
    ///     window, the windows of target 0 first; and the number of times
    ///     evaluated.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (ephemeris, target_ras, target_decs, times=None, indices=None, target_rolls=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=false))]
    fn visibility_windows(
        &self,
        py: Python,
        ephemeris: Py<PyAny>,
        target_ras: &Bound<PyAny>,
        target_decs: &Bound<PyAny>,
        times: Option<&Bound<PyAny>>,
        indices: Option<&Bound<PyAny>>,
        target_rolls: Option<Vec<f64>>,
        n_roll_samples: usize,
        apparent: bool,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>, usize)> {
        let mut counts: Vec<i64> = Vec::new();
        let mut bounds: Vec<i64> = Vec::new();
        let n_times = self.reduce_rows(
            py,
            &ephemeris,
            target_ras,
            target_decs,
            times,
            indices,
            target_rolls,
            n_roll_samples,
            apparent,
            |row| {
                let mut windows: Vec<i64> = Vec::new();
                let mut start = None;
                for (index, &violated) in row.iter().enumerate() {
                    match (violated, start) {
                        (false, None) => start = Some(index),
                        (true, Some(first)) => {
                            windows.extend([first as i64, index as i64 - 1]);
                            start = None;
                        }
                        _ => {}
                    }
                }
                if let Some(first) = start {
                    windows.extend([first as i64, row.len() as i64 - 1]);
                }
                windows
            },
            |windows| {
                counts.push((windows.len() / 2) as i64);
                bounds.extend(windows);
            },
        )?;
        use numpy::IntoPyArray;
        let windows = ndarray::Array2::from_shape_vec((bounds.len() / 2, 2), bounds)
            .expect("two bounds per window");
        Ok((
            counts.into_pyarray(py).into_any().unbind(),
            windows.into_pyarray(py).into_any().unbind(),
            n_times,
        ))
    }

    /// Compute instantaneous field of regard for this constraint in steradians.
    ///
    /// Field of regard is the visible solid angle at a single timestamp, where
    /// visibility is defined by `constraint == False` (not violated).
    ///
    /// Compute instantaneous field of regard for this constraint in steradians.
    ///
    /// Field of regard is the visible solid angle at a single timestamp, where
    /// visibility is defined by `constraint == False` (not violated).
    ///
    /// For boresight-offset constraints with non-zero pitch or yaw, the spacecraft
    /// may be commanded at different roll angles.  When ``roll_deg`` is ``None``
    /// (set internally by the Python layer when no ``target_roll`` is specified),
    /// the field of regard is computed by sweeping ``n_roll_samples`` spacecraft roll
    /// angles uniformly over [0°, 360°) and marking a sky direction accessible if
    /// *any* roll satisfies the inner constraint, giving the total accessible sky
    /// over all possible roll states.
    ///
    /// Args:
    ///     ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, OEMEphemeris, FileEphemeris, or ParquetEphemeris
    ///     time (datetime, optional): Specific timestamp to evaluate (must exist in ephemeris)
    ///     index (int, optional): Specific time index to evaluate
    ///     n_points (int, optional): Number of sky samples (Fibonacci sphere). Default 20000.
    ///     n_roll_samples (int, optional): Number of spacecraft roll angles to sweep when
    ///         computing FoR over all roll states.  Each angle is spaced uniformly over
    ///         [0°, 360°).  Ignored for fixed-roll or roll-independent constraints.
    ///         Default 360 (1° resolution). Can be reduced (e.g., 72 for 5° resolution) for faster evaluation.
    ///
    /// Returns:
    ///     float: Instantaneous field of regard in steradians (range [0, 4π])
    ///
    /// Notes:
    ///     - Exactly one of `time` or `index` must be provided.
    ///     - Higher `n_points` improves accuracy at higher computational cost.
    ///     - Spacecraft-roll sweeps scale with ``n_roll_samples``; each additional roll sample
    ///       increases evaluation time proportionally.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (ephemeris, time=None, index=None, n_points=DEFAULT_N_POINTS, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=false))]
    fn instantaneous_field_of_regard(
        &self,
        py: Python,
        ephemeris: Py<PyAny>,
        time: Option<&Bound<PyAny>>,
        index: Option<usize>,
        n_points: usize,
        n_roll_samples: usize,
        apparent: bool,
    ) -> PyResult<f64> {
        instantaneous_field_of_regard_impl(
            py,
            ephemeris,
            time,
            index,
            n_points,
            n_roll_samples,
            apparent,
            &*self.evaluator,
            |bound, t| self.parse_times_to_indices(bound, t),
        )
    }

    /// Evaluate constraint for multiple RA/Dec positions (vectorized)
    ///
    /// **DEPRECATED:** Use `in_constraint_batch()` instead. This method will be removed
    /// in a future version.
    /// Check if target is in-constraint at given time(s)
    ///
    /// This method evaluates the constraint for a single target position at one or more times.
    /// For multiple times, it efficiently uses the batch evaluation internally.
    ///
    /// Args:
    ///     time (datetime or list[datetime] or numpy.ndarray): Time(s) to check within the ephemeris range (interpolated between samples).
    ///           Can be a single datetime, list of datetimes, or numpy array of datetimes.
    ///     ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, OEMEphemeris, FileEphemeris, or ParquetEphemeris
    ///     target_ra (float): Target right ascension in degrees (ICRS/J2000)
    ///     target_dec (float): Target declination in degrees (ICRS/J2000)
    ///
    /// Returns:
    ///     bool or list[bool]: True if constraint is violated at the given time(s).
    ///     Returns a single bool for a single time, or a list of bools for multiple times.
    /// Helper to parse times parameter and convert to indices
    fn parse_times_to_indices(
        &self,
        ephemeris: &Bound<PyAny>,
        times_arg: &Bound<PyAny>,
    ) -> PyResult<Vec<usize>> {
        use std::collections::HashMap;

        // Get ephemeris times - need to clone to avoid lifetime issues
        let ephem_times: Vec<DateTime<Utc>> =
            if let Ok(ephem) = ephemeris.extract::<PyRef<TLEEphemeris>>() {
                ephem.data().times.as_ref().cloned()
            } else if let Ok(ephem) = ephemeris.extract::<PyRef<SPICEEphemeris>>() {
                ephem.data().times.as_ref().cloned()
            } else if let Ok(ephem) = ephemeris.extract::<PyRef<GroundEphemeris>>() {
                ephem.data().times.as_ref().cloned()
            } else if let Ok(ephem) = ephemeris.extract::<PyRef<OEMEphemeris>>() {
                ephem.data().times.as_ref().cloned()
            } else if let Ok(ephem) = ephemeris.extract::<PyRef<FileEphemeris>>() {
                ephem.data().times.as_ref().cloned()
            } else if let Ok(ephem) = ephemeris.extract::<PyRef<ParquetEphemeris>>() {
                ephem.data().times.as_ref().cloned()
            } else {
                None
            }
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("No times in ephemeris"))?;

        let input_times = Self::parse_datetime_input(times_arg)?;

        // Build HashMap for O(1) lookup when multiple times are requested
        let mut indices = Vec::with_capacity(input_times.len());

        if input_times.len() > 3 {
            // Use HashMap for multiple lookups
            let time_map: HashMap<DateTime<Utc>, usize> = ephem_times
                .iter()
                .enumerate()
                .map(|(i, t)| (*t, i))
                .collect();

            for dt in input_times {
                if let Some(&idx) = time_map.get(&dt) {
                    indices.push(idx);
                } else {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "Time {} not found in ephemeris timestamps",
                        dt.to_rfc3339()
                    )));
                }
            }
        } else {
            // Use linear search for small number of lookups
            for dt in input_times {
                if let Some(idx) = ephem_times.iter().position(|t| t == &dt) {
                    indices.push(idx);
                } else {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "Time {} not found in ephemeris timestamps",
                        dt.to_rfc3339()
                    )));
                }
            }
        }

        Ok(indices)
    }

    /// Helper to parse indices parameter
    fn parse_indices(&self, indices_arg: &Bound<PyAny>) -> PyResult<Vec<usize>> {
        if indices_arg.is_instance_of::<pyo3::types::PyList>() {
            let list = indices_arg.cast::<pyo3::types::PyList>()?;
            list.iter()
                .map(|item| item.extract::<usize>())
                .collect::<PyResult<_>>()
        } else {
            // Single index
            let idx: usize = indices_arg.extract()?;
            Ok(vec![idx])
        }
    }

    /// Check if the target violates the constraint at a given time
    ///
    /// Args:
    ///     time (datetime): Time within the ephemeris range; geometry is interpolated between samples.
    ///     ephemeris: One of `TLEEphemeris`, `SPICEEphemeris`, `GroundEphemeris`, `OEMEphemeris`, `FileEphemeris`, or `ParquetEphemeris`
    ///     target_ra (float): Target right ascension in degrees (ICRS/J2000)
    ///     target_dec (float): Target declination in degrees (ICRS/J2000)
    ///
    /// Returns:
    ///     bool: True if constraint is violated at the given time, False otherwise
    /// Check if the constraint is satisfied for the given times and target.
    ///
    /// This method wraps `in_constraint_batch` for efficiency when evaluating multiple times
    /// for a single target. If a single time is provided, it returns a boolean. If multiple
    /// times are provided, it returns a list of booleans.
    ///
    /// # Arguments
    /// * `time` - A single time or list of times to evaluate
    /// * `ephemeris` - The ephemeris to use for evaluation
    /// * `target_ra` - Right ascension of the target in degrees
    /// * `target_dec` - Declination of the target in degrees
    /// * `target_roll` - Fixed spacecraft roll in degrees, or `None` to sweep every
    ///   roll and report violated only where no orientation clears the constraint
    /// * `n_roll_samples` - Roll angles swept uniformly over [0°, 360°) in that
    ///   free-roll case; ignored for a fixed or roll-independent evaluation
    ///
    /// # Returns
    /// A boolean if a single time is provided, or a list of booleans if multiple times are provided
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (time, ephemeris, target_ra, target_dec, target_roll=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=false))]
    fn in_constraint(
        &self,
        py: Python,
        time: Py<PyAny>,
        ephemeris: Py<PyAny>,
        target_ra: f64,
        target_dec: f64,
        target_roll: Option<f64>,
        n_roll_samples: usize,
        apparent: bool,
    ) -> PyResult<Py<PyAny>> {
        Self::validate_n_roll_samples(n_roll_samples)?;
        // Check if time is a single value or a sequence
        let bound_time = time.bind(py);

        // Try to get the length - if it succeeds, it's a sequence
        let len_result = bound_time.len();
        let is_sequence = len_result.is_ok();
        let num_times = len_result.unwrap_or(1);

        // One target against every time: a 1 x N grid. Repeating the target
        // per time would evaluate N x N cells to keep one row of them.
        let target_ras = vec![target_ra];
        let target_decs = vec![target_dec];
        let target_rolls = target_roll.map(|roll| vec![roll]);
        let result_array = self.in_constraint_batch(
            py,
            ephemeris,
            target_ras,
            target_decs,
            Some(bound_time),
            None,
            target_rolls,
            n_roll_samples,
            apparent,
        )?;

        // Extract the results for the single target (first row)
        let array = result_array.cast_bound::<PyArray2<bool>>(py)?;
        let readonly_array = array.readonly();
        let array_data = readonly_array.as_array();
        let mut results: Vec<bool> = Vec::with_capacity(num_times);
        for i in 0..num_times {
            results.push(array_data[[0, i]]);
        }

        // Return single bool if single time, else list of bools
        if is_sequence {
            Ok(PyList::new(py, &results)?.as_any().clone().unbind())
        } else {
            Ok(PyBool::new(py, results[0]).as_any().clone().unbind())
        }
    }

    /// Return contiguous roll-angle intervals where the constraint is satisfied.
    ///
    /// Sweeps ``n_roll_samples`` uniformly-spaced spacecraft roll angles over [0°, 360°),
    /// identifies those where the constraint is *not* violated, and collapses adjacent
    /// valid samples into ``(min_deg, max_deg)`` intervals.
    ///
    /// The swept angles, and the returned interval bounds, are always expressed in the
    /// fixed physical CCW-positive spacecraft convention (the one ``roll_clockwise=False``
    /// uses on a ``boresight_offset`` node) — independent of any ``roll_clockwise`` setting
    /// configured on boresight nodes in this constraint. A node's own ``roll_clockwise``
    /// only affects how its fixed instrument mounting angle combines with the swept
    /// spacecraft roll; it does not change the convention of the roll values returned here.
    ///
    /// Args:
    ///     time (datetime): Time within the ephemeris range; geometry is interpolated between samples.
    ///     ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, OEMEphemeris, FileEphemeris, or ParquetEphemeris
    ///     target_ra (float): Target right ascension in degrees (ICRS/J2000)
    ///     target_dec (float): Target declination in degrees (ICRS/J2000)
    ///     n_roll_samples (int, optional): Number of roll angles to sweep uniformly over
    ///         [0°, 360°). Default 360 (1° resolution).
    ///
    /// Returns:
    ///     list[tuple[float, float]]: Contiguous ``(min_deg, max_deg)`` intervals of valid
    ///     roll angles. Empty list if no roll is valid.
    ///
    /// Raises:
    ///     ValueError: If time is outside the sampled ephemeris range.
    ///     TypeError: If ephemeris type is not supported.
    #[pyo3(signature = (time, ephemeris, target_ra, target_dec, n_roll_samples=360))]
    fn roll_range(
        &self,
        py: Python,
        time: &Bound<PyAny>,
        ephemeris: Py<PyAny>,
        target_ra: f64,
        target_dec: f64,
        n_roll_samples: usize,
    ) -> PyResult<Vec<(f64, f64)>> {
        if n_roll_samples == 0 {
            return Ok(Vec::new());
        }

        let bound = ephemeris.bind(py);
        let base_config: serde_json::Value = serde_json::from_str(&self.config_json)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;

        let step = 360.0_f64 / n_roll_samples as f64;
        // All N roll samples share the same base target; boresight nodes rotate them
        // per-sample inside roll_sweep_vec.
        let rolls: Vec<f64> = (0..n_roll_samples).map(|i| i as f64 * step).collect();
        let target_ras = vec![target_ra; n_roll_samples];
        let target_decs = vec![target_dec; n_roll_samples];

        // Dispatch to a typed ephemeris reference, then run the vectorized sweep.
        let violated: Vec<bool> =
            self.with_evaluation_ephemeris(bound, Some(time), None, |ephem_ref, indices| {
                let time_idx = match indices {
                    Some(indices) => *indices.first().ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err("No time provided")
                    })?,
                    None => 0,
                };
                run_roll_sweep(
                    &base_config,
                    &target_ras,
                    &target_decs,
                    &rolls,
                    ephem_ref,
                    time_idx,
                )
            })?;

        // Collapse contiguous valid (not-violated) samples into (lo, hi) intervals.
        let mut intervals: Vec<(f64, f64)> = Vec::new();
        let mut i = 0;
        while i < n_roll_samples {
            if violated[i] {
                i += 1;
                continue;
            }
            let lo = i as f64 * step;
            while i + 1 < n_roll_samples && !violated[i + 1] {
                i += 1;
            }
            let hi = i as f64 * step;
            intervals.push((lo, hi));
            i += 1;
        }

        Ok(intervals)
    }

    /// Evaluate constraint for a moving body (varying RA/Dec over time)
    ///
    /// This method evaluates the constraint for a body whose position changes over time,
    /// such as a comet, asteroid, or planet. It returns detailed results including
    /// per-timestamp violation status, visibility windows, and the body's coordinates.
    ///
    /// There are two ways to specify the body's position:
    /// 1. Explicit coordinates: Provide `target_ras`, `target_decs`, and optionally `times`
    /// 2. Body lookup: Provide `body` name/ID and optionally `use_horizons` to query positions
    ///
    /// Exact explicit times select matching ephemeris rows. Off-grid tracks
    /// retain positional pairing with the first N rows and the supplied
    /// timestamps; no geometry is interpolated.
    ///
    /// Args:
    ///     ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, OEMEphemeris, FileEphemeris, or ParquetEphemeris
    ///     target_ras (list[float], optional): Array of right ascensions in degrees (ICRS/J2000)
    ///     target_decs (list[float], optional): Array of declinations in degrees (ICRS/J2000)
    ///     times (datetime or list[datetime], optional): Specific times to evaluate (must match ras/decs length)
    ///     body (str, optional): Body identifier (NAIF ID or name like "Jupiter", "90004910")
    ///     use_horizons (bool): If True, query JPL Horizons for body positions (default: False)
    ///     spice_kernel (str, optional): SPICE kernel specification for body lookup
    ///
    /// Returns:
    ///     MovingBodyResult: Result object containing:
    ///         - timestamps: list of datetime objects
    ///         - ras: list of right ascensions in degrees
    ///         - decs: list of declinations in degrees
    ///         - constraint_array: list of bools (True = violated)
    ///         - visibility_flags: list of bools (True = visible, inverse of constraint_array)
    ///         - visibility: list of visibility window dicts with start_time, end_time, duration_seconds
    ///         - all_satisfied: bool indicating if constraint was never violated
    ///         - constraint_name: string name of the constraint
    ///
    /// Example:
    ///     >>> # Using body name (queries SPICE or Horizons for positions)
    ///     >>> result = constraint.evaluate_moving_body(ephem, body="Jupiter")
    ///     >>> # Using explicit coordinates for a comet
    ///     >>> result = constraint.evaluate_moving_body(ephem, target_ras=ras, target_decs=decs)
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (ephemeris, target_ras=None, target_decs=None, times=None, body=None, use_horizons=false, spice_kernel=None, apparent=false))]
    fn evaluate_moving_body(
        &self,
        py: Python,
        ephemeris: Py<PyAny>,
        target_ras: Option<Vec<f64>>,
        target_decs: Option<Vec<f64>>,
        times: Option<&Bound<PyAny>>,
        body: Option<&str>,
        use_horizons: bool,
        spice_kernel: Option<&str>,
        apparent: bool,
    ) -> PyResult<MovingBodyResult> {
        let bound = ephemeris.bind(py);
        let all_times = self.with_ephemeris(bound, |ephem| ephem.get_times())?;
        let mut track_times = None;
        // A named body in apparent mode is placed where its light arrives from
        // (light time, solar deflection and aberration), which already is the
        // proper direction: it must not be corrected a second time below.
        let apparent_body = apparent && body.is_some();
        let (ras, decs, indices) = if let (true, Some(body_id)) = (apparent_body, body) {
            if use_horizons {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "apparent=True needs the body in a SPICE kernel; it cannot be combined \
                     with use_horizons=True",
                ));
            }
            let positions = self.with_ephemeris(bound, |ephem| {
                let observer = ephem.data().gcrs.as_ref().ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(
                        "Apparent evaluation needs observer positions and velocities",
                    )
                })?;
                crate::utils::apparent::apparent_body_positions(
                    &all_times,
                    observer,
                    body_id,
                    spice_kernel,
                )
                .map_err(pyo3::exceptions::PyValueError::new_err)
            })?;
            let (ras, decs) = positions
                .rows()
                .into_iter()
                .map(|p| crate::utils::vector_math::vector_to_radec(&[p[0], p[1], p[2]]))
                .unzip();
            (ras, decs, (0..all_times.len()).collect::<Vec<_>>())
        } else if let Some(body_id) = body {
            let kwargs = pyo3::types::PyDict::new(py);
            kwargs.set_item("use_horizons", use_horizons)?;
            if let Some(kernel) = spice_kernel {
                kwargs.set_item("spice_kernel", kernel)?;
            }
            let skycoord = bound.call_method("get_body", (body_id,), Some(&kwargs))?;
            let ras: Vec<f64> = skycoord.getattr("ra")?.getattr("deg")?.extract()?;
            let decs: Vec<f64> = skycoord.getattr("dec")?.getattr("deg")?.extract()?;
            (ras, decs, (0..all_times.len()).collect::<Vec<_>>())
        } else {
            let ras = target_ras.ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(
                    "Either 'body' or 'target_ras'/'target_decs' must be provided",
                )
            })?;
            let decs = target_decs.ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(
                    "target_decs must be provided when target_ras is specified",
                )
            })?;
            if ras.len() != decs.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "target_ras and target_decs must have the same length",
                ));
            }
            let indices = match times {
                Some(times) => {
                    let supplied_times = Self::parse_datetime_input(times)?;
                    // Preserve off-grid tracks: historically these
                    // were paired with ephemeris rows by position. Exact subsets
                    // continue to select the matching ephemeris samples.
                    let exact: Option<Vec<_>> = supplied_times
                        .iter()
                        .map(|time| all_times.binary_search(time).ok())
                        .collect();
                    let indices = match exact {
                        Some(indices) => indices,
                        None if supplied_times.len() <= all_times.len() => {
                            (0..supplied_times.len()).collect()
                        }
                        None => {
                            return Err(pyo3::exceptions::PyValueError::new_err(
                                "Off-grid tracks cannot exceed the ephemeris length",
                            ))
                        }
                    };
                    track_times = Some(supplied_times);
                    indices
                }
                None => (0..all_times.len()).collect(),
            };
            (ras, decs, indices)
        };
        if ras.len() != decs.len() || ras.len() != indices.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "timestamps length must match target_ras/target_decs length",
            ));
        }
        let timestamps =
            track_times.unwrap_or_else(|| indices.iter().map(|&i| all_times[i]).collect());
        let evaluation = self.with_ephemeris(bound, |ephem| {
            if !apparent {
                return self
                    .evaluator
                    .evaluate_diagonal(ephem, &ras, &decs, Some(&indices));
            }
            // One apparent row per distinct sample; a supplied track is taken
            // to its proper direction for the observer state of its own row.
            let mut rows = indices.clone();
            rows.sort_unstable();
            rows.dedup();
            let (view, aberrations) = SampledEphemeris::apparent(ephem, &rows)?;
            let local: Vec<usize> = indices
                .iter()
                .map(|row| rows.binary_search(row).unwrap_or_else(|i| i))
                .collect();
            if apparent_body {
                return self
                    .evaluator
                    .evaluate_diagonal(&view, &ras, &decs, Some(&local));
            }
            let (proper_ras, proper_decs): (Vec<f64>, Vec<f64>) = local
                .iter()
                .enumerate()
                .map(|(i, &row)| aberrations[row].apply_radec_deg(ras[i], decs[i]))
                .unzip();
            self.evaluator
                .evaluate_diagonal(&view, &proper_ras, &proper_decs, Some(&local))
        })?;
        let violations = track_violations(
            &timestamps,
            |i| {
                (
                    evaluation.violated[i],
                    if evaluation.violated[i] { 1.0 } else { 0.0 },
                )
            },
            |_i, _is_open| self.evaluator.name(),
        );
        let all_satisfied = !evaluation.violated.iter().any(|&v| v);
        Ok(MovingBodyResult::new(
            violations,
            all_satisfied,
            self.evaluator.name(),
            timestamps,
            ras,
            decs,
            evaluation.violated,
        )
        .with_constraint_values(evaluation.values)
        .with_component_violated(evaluation.named)
        .with_cause_value_keys(evaluation.cause_value_keys))
    }

    /// Check targets paired elementwise with times (vectorized, no Cartesian grid)
    ///
    /// Element ``i`` is the target ``(target_ras[i], target_decs[i])`` at
    /// ``times[i]``. The result equals the diagonal of
    /// ``in_constraint_batch(ephemeris, target_ras, target_decs, times=times)``
    /// but costs O(N) rather than O(N^2).
    ///
    /// Args:
    ///     ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, OEMEphemeris, FileEphemeris, or ParquetEphemeris
    ///     target_ras (array-like): Right ascensions in degrees (ICRS/J2000), length N
    ///     target_decs (array-like): Declinations in degrees (ICRS/J2000), length N
    ///     times (list[datetime], optional): One time per element (length N). Times
    ///         may be unsorted, duplicated, and between ephemeris samples (geometry is
    ///         interpolated, as in ``in_constraint``), but must lie within the
    ///         ephemeris range. ``None`` pairs element ``i`` with ephemeris timestamp
    ///         ``i`` (N must equal the ephemeris length).
    ///     target_rolls (list[float | None], optional): Per-element spacecraft roll in
    ///         degrees; ``None`` entries (or ``target_rolls=None``) sweep
    ///         ``n_roll_samples`` rolls for roll-dependent constraints, exactly as
    ///         ``in_constraint_batch``.
    ///     n_roll_samples (int, optional): Roll angles swept in the free-roll case.
    ///     roll_offsets (list[float | None], optional): Per-element spacecraft roll
    ///         in degrees from the nominal roll of that element (body +Y toward
    ///         the Sun), in place of ``target_rolls``. ``None`` entries are
    ///         elements without a roll.
    ///
    /// Returns:
    ///     numpy.ndarray: 1D boolean array of shape (N,), True where the constraint
    ///     is VIOLATED.
    ///
    /// Raises:
    ///     ValueError: On length mismatches or times outside the ephemeris range.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (ephemeris, target_ras, target_decs, times=None, target_rolls=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=false, roll_offsets=None))]
    fn in_constraint_elementwise(
        &self,
        py: Python,
        ephemeris: Py<PyAny>,
        target_ras: &Bound<PyAny>,
        target_decs: &Bound<PyAny>,
        times: Option<&Bound<PyAny>>,
        target_rolls: Option<Vec<Option<f64>>>,
        n_roll_samples: usize,
        apparent: bool,
        roll_offsets: Option<Vec<Option<f64>>>,
    ) -> PyResult<Py<PyAny>> {
        let target_ras = extract_f64s(target_ras, "target_ras")?;
        let target_decs = extract_f64s(target_decs, "target_decs")?;
        let (_, evaluation) = self.elementwise(
            py,
            &ephemeris,
            &target_ras,
            &target_decs,
            times,
            target_rolls.as_deref(),
            roll_offsets.as_deref(),
            n_roll_samples,
            false,
            apparent,
        )?;
        use numpy::IntoPyArray;
        Ok(evaluation.violated.into_pyarray(py).into_any().unbind())
    }

    /// Evaluate targets paired elementwise with times, with per-element values
    ///
    /// Same pairing, time handling and polarity as ``in_constraint_elementwise``.
    /// ``constraint_values`` has exactly the keys ``evaluate`` / ``evaluate_batch``
    /// report for this constraint (e.g. ``sun_angle_deg``, or ``sun.sun_angle_deg``
    /// inside a combinator), each an (N,) float array.
    ///
    /// Returns:
    ///     ElementwiseResult: with ``constraint_array`` (N,) bool (True = violated),
    ///     ``visibility_flags``, ``constraint_values``, ``component_violated``,
    ///     ``cause_value_keys``, ``timestamp``, ``ras`` and ``decs``.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (ephemeris, target_ras, target_decs, times=None, target_rolls=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=false, roll_offsets=None))]
    fn evaluate_elementwise(
        &self,
        py: Python,
        ephemeris: Py<PyAny>,
        target_ras: &Bound<PyAny>,
        target_decs: &Bound<PyAny>,
        times: Option<&Bound<PyAny>>,
        target_rolls: Option<Vec<Option<f64>>>,
        n_roll_samples: usize,
        apparent: bool,
        roll_offsets: Option<Vec<Option<f64>>>,
    ) -> PyResult<ElementwiseResult> {
        let target_ras = extract_f64s(target_ras, "target_ras")?;
        let target_decs = extract_f64s(target_decs, "target_decs")?;
        let (element_times, evaluation) = self.elementwise(
            py,
            &ephemeris,
            &target_ras,
            &target_decs,
            times,
            target_rolls.as_deref(),
            roll_offsets.as_deref(),
            n_roll_samples,
            true,
            apparent,
        )?;
        Ok(ElementwiseResult::new(
            self.evaluator.name(),
            element_times,
            target_ras,
            target_decs,
            evaluation,
            self.evaluator.cause_tags(),
        ))
    }

    /// Get constraint configuration as JSON string
    ///
    /// Samples attached for evaluation are not part of the configuration.
    fn to_json(&self) -> PyResult<String> {
        // Without samples the stored text is the configuration as written.
        if !self.config_json.contains("\"samples\"") {
            return Ok(self.config_json.clone());
        }
        Ok(self.serialized_config()?.to_string())
    }

    /// Get constraint configuration as Python dictionary
    ///
    /// Samples attached for evaluation are not part of the configuration.
    fn to_dict(&self, py: Python) -> PyResult<Py<PyAny>> {
        json_to_pyobject(py, &self.serialized_config()?)
    }

    fn __repr__(&self) -> String {
        format!("Constraint({})", self.evaluator.name())
    }
}
