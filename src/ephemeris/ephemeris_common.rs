use chrono::{DateTime, Datelike, Duration, Timelike, Utc};
use ndarray::{s, Array2};
use numpy::IntoPyArray;
use pyo3::{prelude::*, types::PyDateTime};
use std::sync::OnceLock;

use crate::ephemeris::position_velocity::PositionVelocityData;
use crate::utils::celestial::compute_angular_radii_rad;
use crate::utils::celestial::{calculate_moon_positions, calculate_sun_positions};
use crate::utils::config::MAX_TIMESTAMPS;
use crate::utils::conversions::{convert_frames, Frame};
use crate::utils::geo::{deg_to_rad_array, ecef_to_geodetic_deg};
use crate::utils::time_utils::{python_datetime_to_utc, utc_to_python_datetime};
use crate::utils::to_skycoord::{to_skycoord, AstropyModules, SkyCoordConfig};
use ndarray::Array1;

/// Select rows from the borrowed position columns before allocating. Preserves
/// duplicate/reordered indices and returns only x/y/z, including for N x 6 data.
fn selected_positions(
    data: &Option<Array2<f64>>,
    indices: Option<&[usize]>,
    missing: &str,
) -> PyResult<Array2<f64>> {
    let data = data
        .as_ref()
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err(missing.to_owned()))?;
    let positions = data.slice(s![.., 0..3]);
    Ok(match indices {
        Some(indices) => positions.select(ndarray::Axis(0), indices),
        None => positions.to_owned(),
    })
}

/// Helper function for getting begin time from ephemeris common data
#[inline]
pub fn get_begin_time(times: &Option<Vec<DateTime<Utc>>>, py: Python) -> PyResult<Py<PyAny>> {
    if let Some(times) = times {
        if let Some(first_time) = times.first() {
            return utc_to_python_datetime(py, first_time);
        }
    }
    Err(pyo3::exceptions::PyValueError::new_err(
        "No times available",
    ))
}

/// Helper function for getting end time from ephemeris common data
#[inline]
pub fn get_end_time(times: &Option<Vec<DateTime<Utc>>>, py: Python) -> PyResult<Py<PyAny>> {
    if let Some(times) = times {
        if let Some(last_time) = times.last() {
            return utc_to_python_datetime(py, last_time);
        }
    }
    Err(pyo3::exceptions::PyValueError::new_err(
        "No times available",
    ))
}

/// Helper function for getting step size from ephemeris common data
#[inline]
pub fn get_step_size(times: &Option<Vec<DateTime<Utc>>>) -> PyResult<i64> {
    if let Some(times) = times {
        if times.len() >= 2 {
            let step = times[1].signed_duration_since(times[0]);
            return Ok(step.num_seconds());
        }
    }
    Err(pyo3::exceptions::PyValueError::new_err(
        "Cannot compute step size",
    ))
}

/// Splits a stacked position+velocity (N x 6) array into a PositionVelocityData struct.
///
/// # Arguments
/// * `arr` - Reference to an N x 6 array where columns 0-2 are position (km) and 3-5 are velocity (km/s).
///
/// # Returns
/// `PositionVelocityData` containing separate position and velocity arrays (both N x 3).
pub(crate) fn split_pos_vel(arr: &Array2<f64>) -> PositionVelocityData {
    let position = arr.slice(s![.., 0..3]).to_owned();
    let velocity = arr.slice(s![.., 3..6]).to_owned();
    PositionVelocityData { position, velocity }
}

/// Sample an N x 6 state table at arbitrary Python datetime(s), returning
/// `PositionVelocityData` in input order. Grid times return the stored rows
/// unchanged; off-grid times use the same Hermite interpolation as constraint
/// evaluation (`sampled_ephemeris::sample_states`). Times outside the
/// ephemeris span raise `ValueError`.
pub(crate) fn pv_at(
    py: Python,
    source_times: Option<&[DateTime<Utc>]>,
    states: Option<&Array2<f64>>,
    times: &Bound<PyAny>,
    what: &str,
) -> PyResult<Py<PositionVelocityData>> {
    let source_times = source_times.ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("No ephemeris timestamps available")
    })?;
    let states = states.ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!("No {what} data available"))
    })?;
    let requested = crate::utils::time_utils::python_datetimes_to_utc(times)?;
    let sampled =
        crate::ephemeris::sampled_ephemeris::sample_states_at(states, source_times, &requested)?;
    Py::new(py, split_pos_vel(&sampled))
}

/// Reject an array of more than one dimension: its rows would otherwise be
/// flattened without the caller knowing in what order.
fn require_at_most_1d(values: &Bound<PyAny>, what: &str) -> PyResult<()> {
    let Ok(ndim) = values.getattr("ndim").and_then(|n| n.extract::<usize>()) else {
        return Ok(());
    };
    if ndim > 1 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{what} must be a single value or one-dimensional, not {ndim}-dimensional"
        )));
    }
    Ok(())
}

/// A float or a one-dimensional sequence/array of floats.
fn floats(values: &Bound<PyAny>, what: &str) -> PyResult<Vec<f64>> {
    if let Ok(value) = values.extract::<f64>() {
        return Ok(vec![value]);
    }
    require_at_most_1d(values, what)?;
    if let Ok(array) = values.extract::<numpy::PyReadonlyArrayDyn<f64>>() {
        return Ok(array.as_array().iter().copied().collect());
    }
    values.extract::<Vec<f64>>().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err(format!(
            "{what} must be a float or a sequence of floats"
        ))
    })
}

/// Observer, Sun and Moon states of `data` at arbitrary times: the rows
/// constraint evaluation with `times=` works from.
struct StatesAt {
    observer: Array2<f64>,
    sun: Option<Array2<f64>>,
    moon: Option<Array2<f64>>,
}

/// The body whose states a request needs besides the observer's.
#[derive(Clone, Copy, PartialEq)]
enum Held {
    Earth,
    Sun,
    Moon,
}

impl Held {
    /// `body` if the ephemeris holds its states.
    fn parse(body: &str) -> Option<Self> {
        use crate::utils::config::{EARTH_NAIF_ID, MOON_NAIF_ID, SUN_NAIF_ID};
        match crate::utils::naif_ids::parse_body_identifier(body) {
            Some(EARTH_NAIF_ID) => Some(Self::Earth),
            Some(SUN_NAIF_ID) => Some(Self::Sun),
            Some(MOON_NAIF_ID) => Some(Self::Moon),
            _ => None,
        }
    }
}

impl StatesAt {
    /// The observer's states, with the Sun's and the Moon's only if asked for:
    /// interpolating a table is most of the cost of a request.
    fn new(data: &EphemerisData, times: &[DateTime<Utc>], sun: bool, moon: bool) -> PyResult<Self> {
        use crate::ephemeris::sampled_ephemeris::{locate_times, sample_states};
        let source_times = data.source_times()?;
        let locations = locate_times(source_times, times)?;
        let sample = |states: &Array2<f64>| sample_states(states, source_times, times, &locations);
        Ok(Self {
            observer: data
                .gcrs
                .as_ref()
                .map(sample)
                .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("No GCRS data available"))?,
            sun: data.sun_gcrs.as_ref().filter(|_| sun).map(sample),
            moon: data.moon_gcrs.as_ref().filter(|_| moon).map(sample),
        })
    }

    /// The same states, but with the Sun's velocity interpolated linearly
    /// between the stored rows, for differencing in time.
    ///
    /// The cubic that interpolates the Sun's state takes its velocity from
    /// differences of positions 1.5e8 km long, so between rows that velocity
    /// carries rounding noise of about `1e-7 km/s / step in seconds`. It sets
    /// the aberration, where the noise is a hundred-millionth of an
    /// arcsecond: harmless to a direction, but centimetres per second once a
    /// position 1 au away is differenced over a fraction of a second. The
    /// Sun's velocity changes so slowly that a straight line between rows is
    /// both smooth and accurate (under 1e-9 km/s on a minute's step).
    fn smoothed(data: &EphemerisData, times: &[DateTime<Utc>], moon: bool) -> PyResult<Self> {
        use crate::ephemeris::sampled_ephemeris::locate_times;
        let mut states = Self::new(data, times, true, moon)?;
        let (Some(source_times), Some(stored), Some(sun)) = (
            data.times.as_deref(),
            data.sun_gcrs.as_ref(),
            states.sun.as_mut(),
        ) else {
            return Ok(states);
        };
        let seconds = |d: Duration| d.num_microseconds().unwrap_or(0) as f64 / 1e6;
        for (i, location) in locate_times(source_times, times)?.into_iter().enumerate() {
            if let Err(right) = location {
                let (before, after) = (source_times[right - 1], source_times[right]);
                let f = seconds(times[i] - before) / seconds(after - before);
                for j in 3..6 {
                    sun[[i, j]] = stored[[right - 1, j]] * (1.0 - f) + stored[[right, j]] * f;
                }
            }
        }
        Ok(states)
    }

    fn sun(&self) -> PyResult<&Array2<f64>> {
        self.sun
            .as_ref()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("No Sun data available"))
    }

    fn moon(&self) -> PyResult<&Array2<f64>> {
        self.moon
            .as_ref()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("No Moon data available"))
    }

    /// Apparent positions of `bodies` (`None` is the Earth) and the target
    /// correction of each row, exactly as `SampledEphemeris::apparent` builds
    /// them for constraint evaluation.
    fn apparent(
        &self,
        times: &[DateTime<Utc>],
        bodies: &[Option<&Array2<f64>>],
    ) -> PyResult<(
        Vec<Array2<f64>>,
        Vec<crate::utils::apparent::ObserverAberration>,
    )> {
        use crate::utils::apparent::{apparent_from_states, earth_barycentric_velocities};
        let sun = self.sun()?;
        let earth_velocity = earth_barycentric_velocities(times, sun, None)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        apparent_from_states(&self.observer, sun, &earth_velocity, bodies)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }
}

impl StatesAt {
    /// The states of a held body; `None` for the Earth, at the origin.
    /// Use the same Sun and Moon states as the constraints, warning if a
    /// kernel was loaded after the ephemeris computed its analytic states.
    fn held(&self, data: &EphemerisData, body: Held) -> PyResult<Option<&Array2<f64>>> {
        let states = match body {
            Held::Earth => return Ok(None),
            Held::Sun => self.sun()?,
            Held::Moon => self.moon()?,
        };
        if data.sun_moon_analytic
            && crate::ephemeris::spice_manager::is_planetary_ephemeris_initialized()
        {
            warn_analytic_states_in_use()?;
        }
        Ok(Some(states))
    }
}

/// Warn that the Sun and Moon states an ephemeris holds are analytic although
/// a planetary kernel is now loaded.
fn warn_analytic_states_in_use() -> PyResult<()> {
    Python::attach(|py| {
        let category = py.get_type::<pyo3::exceptions::PyUserWarning>();
        PyErr::warn(
            py,
            &category,
            c"This ephemeris was built before a planetary kernel was loaded, so the Sun and Moon \
              states it holds are analytic (the Moon may be off by ~200 km and the Sun by a few \
              km). They are used here, as they are by constraints and by sun_pv_at/moon_pv_at. \
              Rebuild the ephemeris to use the kernel, or pass spice_kernel= to read it for this \
              call.",
            1,
        )
    })
}

/// Observer-centred geometric states (N x 6, km and km/s, GCRS axes) of a body
/// at arbitrary times.
///
/// With no kernel named, the Earth, Sun and Moon come from the states the
/// ephemeris holds, interpolated like the observer, so the result is exactly
/// `sun_pv_at - gcrs_pv_at`. Anything else is read from the kernels.
fn geometric_body_states_at(
    data: &EphemerisData,
    bodies: &[&str],
    times: &[DateTime<Utc>],
    spice_kernel: Option<&str>,
    use_horizons: bool,
) -> PyResult<Vec<Array2<f64>>> {
    let held = held_bodies(bodies, spice_kernel);
    let states = StatesAt::new(
        data,
        times,
        held.contains(&Some(Held::Sun)),
        held.contains(&Some(Held::Moon)),
    )?;
    bodies
        .iter()
        .zip(&held)
        .map(|(body, held)| {
            Ok(match held {
                Some(held) => match states.held(data, *held)? {
                    None => &states.observer * -1.0,
                    Some(body) => body - &states.observer,
                },
                None => {
                    use crate::utils::celestial::calculate_body_by_id_or_name;
                    use crate::utils::config::EARTH_NAIF_ID;
                    calculate_body_by_id_or_name(
                        times,
                        body,
                        EARTH_NAIF_ID,
                        spice_kernel,
                        use_horizons,
                    )
                    .map_err(pyo3::exceptions::PyValueError::new_err)?
                        - &states.observer
                }
            })
        })
        .collect()
}

/// Which of `bodies` the ephemeris holds states for. None of them when a
/// kernel is named: every body is then read from it.
fn held_bodies(bodies: &[&str], spice_kernel: Option<&str>) -> Vec<Option<Held>> {
    bodies
        .iter()
        .map(|body| Held::parse(body).filter(|_| spice_kernel.is_none()))
        .collect()
}

/// Observer-centred apparent positions (N x 3, km, GCRS axes) of a body at
/// arbitrary times: where its light arrives from, at the light-time distance.
///
/// With no kernel named, the Earth, Sun and Moon are solved from the states
/// the ephemeris holds by the routine constraint evaluation uses
/// (`SampledEphemeris::apparent`), so the directions are the ones constraints
/// see. Anything else is solved against the kernels.
fn apparent_body_positions_at(
    data: &EphemerisData,
    bodies: &[&str],
    times: &[DateTime<Utc>],
    spice_kernel: Option<&str>,
    for_differencing: bool,
) -> PyResult<Vec<Array2<f64>>> {
    let held = held_bodies(bodies, spice_kernel);
    let moon = held.contains(&Some(Held::Moon));
    let states = if for_differencing {
        StatesAt::smoothed(data, times, moon)?
    } else {
        StatesAt::new(data, times, held.iter().any(Option::is_some), moon)?
    };
    // The held bodies are solved together; each is solved on its own terms,
    // so its positions do not depend on what else was asked for.
    let tables = held
        .iter()
        .flatten()
        .map(|held| states.held(data, *held))
        .collect::<PyResult<Vec<_>>>()?;
    let mut solved = if tables.is_empty() {
        Vec::new()
    } else {
        states.apparent(times, &tables)?.0
    }
    .into_iter();
    bodies
        .iter()
        .zip(&held)
        .map(|(body, held)| match held {
            Some(_) => Ok(solved.next().expect("one solution per held body")),
            None => crate::utils::apparent::apparent_body_positions(
                times,
                &states.observer,
                body,
                spice_kernel,
            )
            .map_err(pyo3::exceptions::PyValueError::new_err),
        })
        .collect()
}

/// Half-width of the stencil that differentiates an apparent position. Small
/// enough that the curvature of a low orbit contributes under 0.1 mm/s, large
/// enough that rounding in the Sun's position (1.5e8 km) contributes no more.
const APPARENT_VELOCITY_STEP_MICROSECONDS: i64 = 250_000;

/// Observer-centred apparent states (N x 6, km and km/s, GCRS axes) of a body
/// at arbitrary times.
///
/// The velocity is the rate of change of the apparent position, which is not
/// the geometric velocity: the light time, the aberration (through the
/// observer's acceleration) and the deflection all change with time. It is the
/// second-order finite difference of the apparent position, centred where the
/// ephemeris covers both sides and one-sided at the ends of its span. An
/// ephemeris too short for the stencil gets NaN velocities.
///
/// The observer's acceleration is that of the interpolated ephemeris, which
/// steps at each stored row; the aberration multiplies an error in it by the
/// light time to the body. Where the stored velocities are the derivative of
/// the stored positions, this limits the velocity of a body at 1 au seen from
/// low orbit on a one-minute step to about 1 m/s, a few microarcseconds per
/// second in direction. Where they are not (SGP4, by `dv` of 0.02 to 0.5 m/s),
/// the interpolant's acceleration is off by about `6 dv / step`, which grows
/// as the step shrinks.
fn apparent_body_states_at(
    data: &EphemerisData,
    bodies: &[&str],
    times: &[DateTime<Utc>],
    spice_kernel: Option<&str>,
) -> PyResult<Vec<Array2<f64>>> {
    let n = times.len();
    let mut out: Vec<Array2<f64>> =
        apparent_body_positions_at(data, bodies, times, spice_kernel, false)?
            .into_iter()
            .map(|positions| {
                let mut states = Array2::from_elem((n, 6), f64::NAN);
                states.slice_mut(s![.., 0..3]).assign(&positions);
                states
            })
            .collect();

    let span = data.times.as_deref().and_then(|t| t.first().zip(t.last()));
    let step = Duration::microseconds(APPARENT_VELOCITY_STEP_MICROSECONDS);
    let h = APPARENT_VELOCITY_STEP_MICROSECONDS as f64 / 1e6;
    // Per row: the sample offsets (in steps) and their weights in the
    // derivative. A centred difference does not use the time itself.
    type Stencil = &'static [(i32, f64)];
    const CENTRED: Stencil = &[(-1, -0.5), (1, 0.5)];
    const FORWARD: Stencil = &[(0, -1.5), (1, 2.0), (2, -0.5)];
    const BACKWARD: Stencil = &[(-2, 0.5), (-1, -2.0), (0, 1.5)];
    let stencil = |time: &DateTime<Utc>| -> Option<Stencil> {
        let (first, last) = span?;
        let fits = |k: i32| *time + step * k >= *first && *time + step * k <= *last;
        if fits(-1) && fits(1) {
            Some(CENTRED)
        } else if fits(2) {
            Some(FORWARD)
        } else if fits(-2) {
            Some(BACKWARD)
        } else {
            None
        }
    };
    let stencils: Vec<_> = times.iter().map(stencil).collect();
    let samples: Vec<DateTime<Utc>> = times
        .iter()
        .zip(&stencils)
        .flat_map(|(time, stencil)| {
            stencil
                .unwrap_or(&[])
                .iter()
                .map(move |&(k, _)| *time + step * k)
        })
        .collect();
    let sampled = apparent_body_positions_at(data, bodies, &samples, spice_kernel, true)?;
    for (out, sampled) in out.iter_mut().zip(&sampled) {
        let mut rows = sampled.outer_iter();
        for (i, stencil) in stencils.iter().enumerate() {
            let Some(stencil) = stencil else {
                continue;
            };
            let mut velocity = [0.0; 3];
            for (_, weight) in *stencil {
                let Some(position) = rows.next() else { break };
                for j in 0..3 {
                    velocity[j] += weight * position[j] / h;
                }
            }
            for j in 0..3 {
                out[[i, j + 3]] = velocity[j];
            }
        }
    }
    Ok(out)
}

/// Catalogue space motion of targets at a Julian epoch (TT). Each list has one
/// entry per target or a single entry used for every target; zero is "none".
pub(crate) struct SpaceMotion {
    epoch: f64,
    pm_ra_cosdec_mas_yr: Vec<f64>,
    pm_dec_mas_yr: Vec<f64>,
    parallax_mas: Vec<f64>,
    radial_velocity_km_s: Vec<f64>,
}

impl SpaceMotion {
    fn has_parallax(&self) -> bool {
        self.parallax_mas.iter().any(|p| *p > 0.0)
    }

    /// From the Python arguments; `None` without an epoch and without motions.
    pub(crate) fn from_py(
        epoch: Option<f64>,
        pm_ra_cosdec_mas_yr: Option<&Bound<PyAny>>,
        pm_dec_mas_yr: Option<&Bound<PyAny>>,
        parallax_mas: Option<&Bound<PyAny>>,
        radial_velocity_km_s: Option<&Bound<PyAny>>,
    ) -> PyResult<Option<Self>> {
        let motions = [
            (pm_ra_cosdec_mas_yr, "pm_ra_cosdec_mas_yr"),
            (pm_dec_mas_yr, "pm_dec_mas_yr"),
            (parallax_mas, "parallax_mas"),
            (radial_velocity_km_s, "radial_velocity_km_s"),
        ];
        let Some(epoch) = epoch else {
            return match motions.iter().find(|(values, _)| values.is_some()) {
                Some((_, what)) => Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "{what} needs the epoch of the catalogue position"
                ))),
                None => Ok(None),
            };
        };
        if !epoch.is_finite() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "epoch is {epoch}; it must be a finite Julian epoch such as 2016.0"
            )));
        }
        let [pm_ra_cosdec_mas_yr, pm_dec_mas_yr, parallax_mas, radial_velocity_km_s] = motions
            .map(|(values, what)| values.map_or(Ok(vec![0.0]), |values| floats(values, what)));
        Ok(Some(Self {
            epoch,
            pm_ra_cosdec_mas_yr: pm_ra_cosdec_mas_yr?,
            pm_dec_mas_yr: pm_dec_mas_yr?,
            parallax_mas: parallax_mas?,
            radial_velocity_km_s: radial_velocity_km_s?,
        }))
    }
}

/// ICRS (RA, Dec) in degrees of the line from the observer to catalogue
/// targets at arbitrary times: `EphemerisBase::get_astrometric_target_at`.
/// Each of `ras`, `decs`, `times` and the lists of `motion` has one entry per
/// row or a single entry used for every row. The caller checks the times and
/// supplies the observer's geocentric states only for parallax.
fn astrometric_targets_at(
    geocentric: Option<&Array2<f64>>,
    ras: &[f64],
    decs: &[f64],
    times: &[DateTime<Utc>],
    motion: Option<&SpaceMotion>,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    use crate::utils::config::AU_TO_KM;
    const MAS_TO_RAD: f64 = std::f64::consts::PI / (180.0 * 3600.0 * 1000.0);

    let mut lengths = vec![
        (ras.len(), "ras"),
        (decs.len(), "decs"),
        (times.len(), "times"),
    ];
    let mut values = vec![(ras, "ras", f64::INFINITY), (decs, "decs", 90.0)];
    if let Some(motion) = motion {
        for (motions, what) in [
            (&motion.pm_ra_cosdec_mas_yr, "pm_ra_cosdec_mas_yr"),
            (&motion.pm_dec_mas_yr, "pm_dec_mas_yr"),
            (&motion.parallax_mas, "parallax_mas"),
            (&motion.radial_velocity_km_s, "radial_velocity_km_s"),
        ] {
            lengths.push((motions.len(), what));
            values.push((motions, what, f64::INFINITY));
        }
    }
    // Scalar motion defaults must not turn an empty catalogue into one row.
    let n = if ras.is_empty() && decs.is_empty() && times.is_empty() {
        0
    } else {
        lengths.iter().map(|(len, _)| *len).max().unwrap_or(0)
    };
    for (len, what) in lengths {
        if len != n && len != 1 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{what} has {len} entries; expected 1 or {n} to match the other arguments"
            )));
        }
    }
    for (values, what, limit) in values {
        if let Some(i) = values
            .iter()
            .position(|v| !v.is_finite() || v.abs() > limit)
        {
            let allowed = if limit.is_finite() {
                "between -90 and 90 degrees"
            } else {
                "finite"
            };
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{what}[{i}] is {}; it must be {allowed}",
                values[i]
            )));
        }
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let pick = |values: &[f64], i: usize| values[i.min(values.len() - 1)];
    let wrap_ra = |ra: f64| {
        let ra = ra.rem_euclid(360.0);
        // A tiny negative angle can round up to exactly 360.
        if ra == 360.0 {
            0.0
        } else {
            ra
        }
    };
    let Some(motion) = motion else {
        return Ok((0..n)
            .map(|i| (wrap_ra(pick(ras, i)), pick(decs, i)))
            .unzip());
    };
    // Barycentric position of the observer (au), needed only for parallax.
    let observer = if let Some(geocentric) = geocentric {
        let earth = crate::utils::apparent::earth_barycentric_positions(times, None)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Some((earth + geocentric.slice(s![.., 0..3])) / AU_TO_KM)
    } else {
        None
    };
    let (epoch1, epoch2) = sofars::cal::epj2jd(motion.epoch);
    let (mut out_ras, mut out_decs) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for i in 0..n {
        let (ra, dec) = (pick(ras, i), pick(decs, i));
        let pm_ra_cosdec = pick(&motion.pm_ra_cosdec_mas_yr, i) * MAS_TO_RAD;
        let pm_dec = pick(&motion.pm_dec_mas_yr, i) * MAS_TO_RAD;
        // A star with no parallax has no distance, so no radial motion either.
        let parallax = pick(&motion.parallax_mas, i).max(0.0) / 1000.0;
        let radial_velocity = if parallax > 0.0 {
            pick(&motion.radial_velocity_km_s, i)
        } else {
            0.0
        };
        if pm_ra_cosdec == 0.0 && pm_dec == 0.0 && parallax == 0.0 {
            out_ras.push(wrap_ra(ra));
            out_decs.push(dec);
            continue;
        }
        let row = i.min(times.len() - 1);
        let (date1, date2) = crate::utils::time_utils::datetime_to_jd_tt(&times[row]);
        let (star, status) = sofars::astro::pmsafe(
            ra.to_radians(),
            dec.to_radians(),
            pm_ra_cosdec / dec.to_radians().cos(),
            pm_dec,
            parallax,
            radial_velocity,
            epoch1,
            epoch2,
            date1,
            date2,
        )
        .map_err(|_| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "The space motion of target {i} cannot be propagated to {}",
                times[row]
            ))
        })?;
        if status & 2 != 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Cannot propagate target {i}: space velocity exceeds SOFA's limit of 0.5c"
            )));
        }
        if status & 4 != 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Cannot propagate target {i}: SOFA's velocity correction did not converge"
            )));
        }
        let (mut ra, mut dec) = (star[0], star[1]);
        if let Some(observer) = observer.as_ref().filter(|_| parallax > 0.0) {
            // pmsafe replaces a parallax too small for the proper motion: keep the catalogue's.
            let parallax = if status & 1 == 1 { parallax } else { star[4] };
            let shift = (parallax / 3600.0).to_radians();
            let p = [dec.cos() * ra.cos(), dec.cos() * ra.sin(), dec.sin()];
            let p: [f64; 3] = std::array::from_fn(|j| p[j] - shift * observer[[row, j]]);
            (ra, dec) = (p[1].atan2(p[0]), p[2].atan2(p[0].hypot(p[1])));
        }
        out_ras.push(wrap_ra(ra.to_degrees()));
        out_decs.push(dec.to_degrees());
    }
    Ok((out_ras, out_decs))
}

/// Proper unit vectors (N x 3, GCRS axes) of catalogue targets at arbitrary
/// times: `EphemerisBase::get_apparent_target_at`. Arguments as for
/// `astrometric_targets_at`, whose directions are corrected.
pub(crate) fn apparent_targets_at(
    data: &EphemerisData,
    ras: &[f64],
    decs: &[f64],
    times: &[DateTime<Utc>],
    motion: Option<&SpaceMotion>,
) -> PyResult<Array2<f64>> {
    let states = StatesAt::new(data, times, true, false)?;
    let geocentric = motion
        .is_some_and(SpaceMotion::has_parallax)
        .then_some(&states.observer);
    let (ras, decs) = astrometric_targets_at(geocentric, ras, decs, times, motion)?;
    let (_, corrections) = states.apparent(times, &[])?;
    let mut out = Array2::zeros((ras.len(), 3));
    for i in 0..ras.len() {
        let (ra, dec) = (ras[i].to_radians(), decs[i].to_radians());
        let catalogue = [dec.cos() * ra.cos(), dec.cos() * ra.sin(), dec.sin()];
        let proper = corrections[i.min(corrections.len() - 1)].apply(catalogue);
        for j in 0..3 {
            out[[i, j]] = proper[j];
        }
    }
    Ok(out)
}

/// Make sure Sun and Moon positions come from a planetary kernel when one is
/// to hand, and say so when they cannot.
///
/// With no kernel initialised, a DE440/DE440s file already in the cache
/// directory is loaded on demand (no download is attempted). Failing that, the
/// analytic models are used and a `UserWarning` reports it: they are good to a
/// few km for the Sun but only to a few hundred km for the Moon, which is easy
/// to miss when the only symptom is a slightly different angle.
fn prepare_planetary_ephemeris() {
    use crate::ephemeris::spice_manager;
    if spice_manager::is_planetary_ephemeris_initialized() {
        return;
    }
    let reason = match spice_manager::best_available_planetary_path() {
        Some(path) => match spice_manager::ensure_planetary_ephemeris(&path) {
            Ok(()) => return,
            Err(err) => format!(
                "the kernel at '{}' could not be loaded ({err})",
                path.display()
            ),
        },
        None => "no planetary kernel is loaded or cached".to_string(),
    };
    let message = format!(
        "Sun and Moon positions use analytic models because {reason}: the Moon may be off by \
         ~200 km and the Sun by a few km. Call rust_ephem.ensure_planetary_ephemeris() before \
         building an ephemeris for kernel accuracy."
    );
    Python::attach(|py| {
        // A warning that cannot be issued (or was promoted to an error by the
        // caller's filters) must not change how the ephemeris is built.
        if let Ok(message) = std::ffi::CString::new(message) {
            let category = py.get_type::<pyo3::exceptions::PyUserWarning>();
            let _ = PyErr::warn(py, &category, &message, 1);
        }
    });
}

/// Generate a vector of timestamps from begin to end (inclusive) with step_size in seconds
/// This is common logic shared between TLEEphemeris and SPICEEphemeris constructors.
///
/// # Arguments
/// * `begin` - Python datetime for the start of the time range
/// * `end` - Python datetime for the end of the time range
/// * `step_size` - Step size in seconds between timestamps
///
/// # Returns
/// `Vec<DateTime<Utc>>` of generated timestamps
///
/// # Errors
/// Returns error if:
/// - begin > end
/// - step_size <= 0
/// - Expected timestamp count exceeds MAX_TIMESTAMPS
pub fn generate_timestamps(
    begin: &Bound<'_, PyDateTime>,
    end: &Bound<'_, PyDateTime>,
    step_size: i64,
) -> PyResult<Vec<DateTime<Utc>>> {
    // Convert Python datetime objects to Rust DateTime<Utc>
    let begin_dt = python_datetime_to_utc(begin)?;
    let end_dt = python_datetime_to_utc(end)?;
    generate_timestamps_utc(begin_dt, end_dt, step_size)
}

/// Same as [`generate_timestamps`], for bounds that are already `DateTime<Utc>`.
pub fn generate_timestamps_utc(
    begin_dt: DateTime<Utc>,
    end_dt: DateTime<Utc>,
    step_size: i64,
) -> PyResult<Vec<DateTime<Utc>>> {
    // Validate inputs
    if begin_dt > end_dt {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "begin must be before or equal to end",
        ));
    }
    if step_size <= 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "step_size must be positive",
        ));
    }

    // Calculate expected number of timestamps to prevent excessive memory allocation
    // Using ceiling division: (a + b - 1) / b to handle non-evenly divisible ranges
    let time_range_secs = (end_dt - begin_dt).num_seconds();
    let expected_count = (time_range_secs + step_size) / step_size;

    // Limit to prevent memory exhaustion
    if expected_count > MAX_TIMESTAMPS {
        return Err(pyo3::exceptions::PyValueError::new_err(
            format!("Time range would generate approximately {expected_count} timestamps (max: {MAX_TIMESTAMPS}). Use a larger step_size.")
        ));
    }

    // Generate timestamps from begin to end (inclusive) with step_size in seconds
    // Pre-allocate with expected capacity to avoid reallocations
    let mut times = Vec::with_capacity(expected_count as usize);
    let mut current = begin_dt;
    let step_duration = Duration::seconds(step_size);

    while current <= end_dt {
        times.push(current);
        current += step_duration;
    }

    Ok(times)
}

/// Common data structure for ephemeris objects
/// This holds the shared state between TLEEphemeris and SPICEEphemeris
pub struct EphemerisData {
    pub gcrs: Option<Array2<f64>>,
    pub times: Option<Vec<DateTime<Utc>>>,
    pub sun_gcrs: Option<Array2<f64>>,
    pub moon_gcrs: Option<Array2<f64>>,
    /// Whether `sun_gcrs` and `moon_gcrs` came from the analytic models,
    /// because no planetary kernel was loaded when they were computed.
    pub sun_moon_analytic: bool,
    /// Lazy-initialized SkyCoord caches - created on first access
    pub gcrs_skycoord: OnceLock<Py<PyAny>>,
    pub earth_skycoord: OnceLock<Py<PyAny>>,
    pub sun_skycoord: OnceLock<Py<PyAny>>,
    pub moon_skycoord: OnceLock<Py<PyAny>>,
    /// Cached Python timestamp array (NumPy array of datetime objects)
    pub timestamp_cache: OnceLock<Py<PyAny>>,
    /// Cached Python timestamp vector (Vec of Python datetime objects for SkyCoord creation)
    pub timestamp_vec_cache: OnceLock<Vec<Py<PyDateTime>>>,
    /// Cached angular radius arrays
    pub sun_angular_radius_cache: OnceLock<Py<PyAny>>,
    pub moon_angular_radius_cache: OnceLock<Py<PyAny>>,
    pub earth_angular_radius_cache: OnceLock<Py<PyAny>>,
    pub sun_angular_radius_rad_cache: OnceLock<Py<PyAny>>,
    pub latitude_qty_cache: OnceLock<Py<PyAny>>,
    pub longitude_qty_cache: OnceLock<Py<PyAny>>,
    pub height_qty_cache: OnceLock<Py<PyAny>>,
    pub latitude_deg_cache: OnceLock<Array1<f64>>,
    pub longitude_deg_cache: OnceLock<Array1<f64>>,
    pub latitude_rad_cache: OnceLock<Array1<f64>>,
    pub longitude_rad_cache: OnceLock<Array1<f64>>,
    pub height_km_cache: OnceLock<Array1<f64>>,
    pub height_cache: OnceLock<Array1<f64>>,
    pub moon_angular_radius_rad_cache: OnceLock<Py<PyAny>>,
    pub earth_angular_radius_rad_cache: OnceLock<Py<PyAny>>,
    /// Cached Sun altitude angles (in degrees) for all times
    #[allow(dead_code)]
    pub sun_altitudes_cache: OnceLock<Array1<f64>>,
    /// Cached RA/Dec arrays (Nx2 arrays with RA in column 0, Dec in column 1)
    pub sun_ra_dec_deg_cache: OnceLock<Py<PyAny>>,
    pub moon_ra_dec_deg_cache: OnceLock<Py<PyAny>>,
    pub earth_ra_dec_deg_cache: OnceLock<Py<PyAny>>,
    pub sun_ra_dec_rad_cache: OnceLock<Py<PyAny>>,
    pub moon_ra_dec_rad_cache: OnceLock<Py<PyAny>>,
    pub earth_ra_dec_rad_cache: OnceLock<Py<PyAny>>,
}

impl EphemerisData {
    fn source_times(&self) -> PyResult<&[DateTime<Utc>]> {
        self.times.as_deref().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("No ephemeris timestamps available")
        })
    }

    /// Create a new empty EphemerisData
    pub fn new() -> Self {
        EphemerisData {
            gcrs: None,
            times: None,
            sun_gcrs: None,
            moon_gcrs: None,
            sun_moon_analytic: false,
            gcrs_skycoord: OnceLock::new(),
            earth_skycoord: OnceLock::new(),
            sun_skycoord: OnceLock::new(),
            moon_skycoord: OnceLock::new(),
            timestamp_cache: OnceLock::new(),
            timestamp_vec_cache: OnceLock::new(),
            sun_angular_radius_cache: OnceLock::new(),
            moon_angular_radius_cache: OnceLock::new(),
            earth_angular_radius_cache: OnceLock::new(),
            sun_angular_radius_rad_cache: OnceLock::new(),
            latitude_qty_cache: OnceLock::new(),
            longitude_qty_cache: OnceLock::new(),
            height_qty_cache: OnceLock::new(),
            moon_angular_radius_rad_cache: OnceLock::new(),
            earth_angular_radius_rad_cache: OnceLock::new(),
            latitude_deg_cache: OnceLock::new(),
            longitude_deg_cache: OnceLock::new(),
            latitude_rad_cache: OnceLock::new(),
            longitude_rad_cache: OnceLock::new(),
            height_km_cache: OnceLock::new(),
            height_cache: OnceLock::new(),
            sun_altitudes_cache: OnceLock::new(),
            sun_ra_dec_deg_cache: OnceLock::new(),
            moon_ra_dec_deg_cache: OnceLock::new(),
            earth_ra_dec_deg_cache: OnceLock::new(),
            sun_ra_dec_rad_cache: OnceLock::new(),
            moon_ra_dec_rad_cache: OnceLock::new(),
            earth_ra_dec_rad_cache: OnceLock::new(),
        }
    }
}

impl Default for EphemerisData {
    fn default() -> Self {
        Self::new()
    }
}

/// Geometric geocentric GCRS positions (N x 3, km) of a body at the times of
/// `ephemeris`: the default of `EphemerisBase::get_any_body_gcrs_positions`.
pub(crate) fn geometric_body_gcrs_positions<E: EphemerisBase + ?Sized>(
    ephemeris: &E,
    body_identifier: &str,
) -> PyResult<Array2<f64>> {
    use crate::utils::celestial::calculate_body_by_id_or_name;
    use crate::utils::config::EARTH_NAIF_ID;

    let times = ephemeris
        .data()
        .times
        .as_ref()
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("No times available."))?;

    let pv = calculate_body_by_id_or_name(times, body_identifier, EARTH_NAIF_ID, None, false)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    // First 3 columns are positions (km); velocities are not needed here.
    Ok(pv.slice(s![.., 0..3]).to_owned())
}

/// Positions (N x 3, km) of a body on an apparent view, placed like the
/// view's Sun and Moon: its apparent position from the true observer, relative
/// to the view's shifted observer. Geometric if `ephemeris` is not such a view.
pub(crate) fn apparent_view_body_gcrs_positions<E: EphemerisBase + ?Sized>(
    ephemeris: &E,
    body_identifier: &str,
) -> PyResult<Array2<f64>> {
    let (Some(observer), Some(shifted), Some(times)) = (
        ephemeris.apparent_observer(),
        ephemeris.data().gcrs.as_ref(),
        ephemeris.data().times.as_deref(),
    ) else {
        return geometric_body_gcrs_positions(ephemeris, body_identifier);
    };
    let apparent =
        crate::utils::apparent::apparent_body_positions(times, observer, body_identifier, None)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(apparent + shifted.slice(s![.., 0..3]))
}

/// Trait defining common behavior for ephemeris objects
pub trait EphemerisBase {
    /// Get a reference to the common ephemeris data
    fn data(&self) -> &EphemerisData;

    /// One target correction per row when this is an apparent view that asks
    /// the batch kernels to correct catalogue targets themselves (see
    /// `SampledEphemeris::apparent`); `None` for every ordinary ephemeris.
    fn target_corrections(&self) -> Option<&[crate::utils::apparent::ObserverAberration]> {
        None
    }

    /// The target correction of each row when this is an apparent view (see
    /// `SampledEphemeris::apparent`); `None` for every ordinary ephemeris.
    ///
    /// On such a view the targets handed to a kernel are already the proper
    /// directions for the selected row, unless `target_corrections` says the
    /// kernel is to correct catalogue targets itself. A leaf that compares the
    /// target with other catalogue directions (bright stars) uses this to
    /// return to the catalogue frame, where the common correction cancels.
    fn target_aberrations(&self) -> Option<&[crate::utils::apparent::ObserverAberration]> {
        None
    }

    /// The true observer states (N x 6) when this is an apparent view, whose
    /// `data().gcrs` holds shifted positions instead; `None` otherwise.
    fn apparent_observer(&self) -> Option<&Array2<f64>> {
        None
    }

    /// Get a mutable reference to the common ephemeris data
    fn data_mut(&mut self) -> &mut EphemerisData;

    /// Get a reference to ITRS data
    /// This must be implemented by each ephemeris type that supports ITRS
    fn get_itrs_data(&self) -> Option<&Array2<f64>>;

    /// Get a reference to cached ITRS SkyCoord (if already created)
    /// This must be implemented by each ephemeris type that caches ITRS SkyCoord
    /// Returns None if not yet created (lazy initialization)
    fn get_itrs_skycoord_ref(&self) -> Option<&Py<PyAny>>;

    /// Set the ITRS SkyCoord cache
    /// This must be implemented by each ephemeris type to store in its OnceLock
    fn set_itrs_skycoord_cache(&self, skycoord: Py<PyAny>) -> Result<(), Py<PyAny>>;

    /// Convert RA/Dec to Altitude/Azimuth for this ephemeris
    ///
    /// This function calculates the topocentric altitude and azimuth of a celestial target
    /// as seen from the observer locations defined in this ephemeris.
    ///
    /// # Arguments
    /// * `ra_deg` - Right ascension in degrees
    /// * `dec_deg` - Declination in degrees
    /// * `time_indices` - Optional indices into ephemeris times to evaluate (default: all times)
    ///
    /// # Returns
    /// Array2 with shape (N, 2) containing [altitude_deg, azimuth_deg] for each time
    /// where N is the number of selected times
    fn radec_to_altaz(
        &self,
        ra_deg: f64,
        dec_deg: f64,
        time_indices: Option<&[usize]>,
    ) -> PyResult<Array2<f64>>;

    /// Calculate airmass for a target at given RA/Dec
    ///
    /// Airmass represents the relative path length through Earth's atmosphere compared to
    /// zenith observation. This is a convenience method that combines altitude calculation
    /// with airmass computation, accounting for observer height above sea level.
    ///
    /// # Arguments
    /// * `ra_deg` - Right ascension in degrees (ICRS/J2000)
    /// * `dec_deg` - Declination in degrees (ICRS/J2000)
    /// * `time_indices` - Optional indices into ephemeris times to evaluate (default: all times)
    ///
    /// # Returns
    /// Vector of airmass values for each selected time:
    /// - 1.0 at zenith (directly overhead)
    /// - ~2.0 at 30° altitude
    /// - ~5.8 at 10° altitude
    /// - Infinity for targets below horizon
    ///
    /// # Example
    /// ```rust,ignore
    /// let airmass = ephemeris.calculate_airmass(180.0, 45.0, None)?;
    /// // Returns airmass for all ephemeris times
    /// ```
    fn calculate_airmass(
        &self,
        ra_deg: f64,
        dec_deg: f64,
        time_indices: Option<&[usize]>,
    ) -> PyResult<Vec<f64>> {
        use crate::utils::celestial::calculate_airmass_kasten;

        // Get altitudes
        let altaz = self.radec_to_altaz(ra_deg, dec_deg, time_indices)?;

        // Calculate airmass for each time using Kasten formula
        // Kasten & Czeplak (1980): accurate to ±0.02 airmass for zenith angles up to ~75°
        let airmass: Vec<f64> = (0..altaz.nrows())
            .map(|i| {
                let altitude_deg = altaz[[i, 0]];
                calculate_airmass_kasten(altitude_deg)
            })
            .collect();

        Ok(airmass)
    }

    /// Get ITRS position and velocity in PositionVelocityData format
    fn get_itrs_pv(&self, py: Python) -> Option<Py<PositionVelocityData>> {
        self.get_itrs_data()
            .map(|arr| Py::new(py, split_pos_vel(arr)).unwrap())
    }

    /// Get cached ITRS SkyCoord object
    fn get_itrs(&self, py: Python) -> PyResult<Py<PyAny>> {
        // Check if already cached
        if let Some(cached) = self.get_itrs_skycoord_ref() {
            return Ok(cached.clone_ref(py));
        }

        // Lazy create and cache - implementation will handle caching
        self.itrs_to_skycoord_helper(py)
    }

    fn get_gcrs_pv(&self, py: Python) -> Option<Py<PositionVelocityData>> {
        self.data()
            .gcrs
            .as_ref()
            .map(|arr| Py::new(py, split_pos_vel(arr)).unwrap())
    }

    /// Get cached GCRS SkyCoord object
    fn get_gcrs(&self, py: Python) -> PyResult<Py<PyAny>> {
        // Lazy initialization: create on first access
        if let Some(cached) = self.data().gcrs_skycoord.get() {
            return Ok(cached.clone_ref(py));
        }

        // Create the SkyCoord
        let modules = AstropyModules::import(py)?;
        let skycoord = self.gcrs_to_skycoord(py, &modules)?;

        // Try to cache it (may fail if another thread cached it first, which is fine)
        let _ = self.data().gcrs_skycoord.set(skycoord.clone_ref(py));

        Ok(skycoord)
    }

    /// Get cached Earth SkyCoord object
    fn get_earth(&self, py: Python) -> PyResult<Py<PyAny>> {
        // Lazy initialization: create on first access
        if let Some(cached) = self.data().earth_skycoord.get() {
            return Ok(cached.clone_ref(py));
        }

        // Create the SkyCoord
        let modules = AstropyModules::import(py)?;
        let skycoord = self.earth_to_skycoord(py, &modules)?;

        // Try to cache it
        let _ = self.data().earth_skycoord.set(skycoord.clone_ref(py));

        Ok(skycoord)
    }

    /// Get cached Sun SkyCoord object
    fn get_sun(&self, py: Python) -> PyResult<Py<PyAny>> {
        // Lazy initialization: create on first access
        if let Some(cached) = self.data().sun_skycoord.get() {
            return Ok(cached.clone_ref(py));
        }

        // Create the SkyCoord
        let modules = AstropyModules::import(py)?;
        let skycoord = self.sun_to_skycoord(py, &modules)?;

        // Try to cache it
        let _ = self.data().sun_skycoord.set(skycoord.clone_ref(py));

        Ok(skycoord)
    }

    /// Get cached Moon SkyCoord object
    fn get_moon(&self, py: Python) -> PyResult<Py<PyAny>> {
        // Lazy initialization: create on first access
        if let Some(cached) = self.data().moon_skycoord.get() {
            return Ok(cached.clone_ref(py));
        }

        // Create the SkyCoord
        let modules = AstropyModules::import(py)?;
        let skycoord = self.moon_to_skycoord(py, &modules)?;

        // Try to cache it
        let _ = self.data().moon_skycoord.set(skycoord.clone_ref(py));

        Ok(skycoord)
    }

    /// Get timestamps as Python datetime objects (for internal use by SkyCoordConfig)
    fn get_timestamp_vec(&self, py: Python) -> PyResult<Option<Vec<Py<PyDateTime>>>> {
        // Check cache first
        if let Some(cached) = self.data().timestamp_vec_cache.get() {
            // Clone each Py<PyDateTime> using clone_ref
            let cloned: Vec<Py<PyDateTime>> = cached.iter().map(|dt| dt.clone_ref(py)).collect();
            return Ok(Some(cloned));
        }

        let result: Option<Vec<Py<PyDateTime>>> = self.data().times.as_ref().map(|times| {
            times
                .iter()
                .map(|dt| {
                    PyDateTime::new(
                        py,
                        dt.year(),
                        dt.month() as u8,
                        dt.day() as u8,
                        dt.hour() as u8,
                        dt.minute() as u8,
                        dt.second() as u8,
                        dt.timestamp_subsec_micros(),
                        None,
                    )
                    .unwrap()
                    .into()
                })
                .collect()
        });

        // Cache the result if it exists (store by value since we own it)
        if let Some(vec) = &result {
            // Create a clone for caching - each Py<PyDateTime> uses clone_ref
            let cache_vec: Vec<Py<PyDateTime>> = vec.iter().map(|dt| dt.clone_ref(py)).collect();
            let _ = self.data().timestamp_vec_cache.set(cache_vec);
        }

        Ok(result)
    }

    /// Get timestamps as numpy array of Python datetime objects (optimized for property access)
    fn get_timestamp(&self, py: Python) -> PyResult<Option<Py<PyAny>>> {
        use crate::utils::time_utils::utc_to_python_datetime;

        Ok(self.data().times.as_ref().map(|times| {
            // Check cache first
            if let Some(cached) = self.data().timestamp_cache.get() {
                return cached.clone_ref(py);
            }

            // Import numpy
            let np = pyo3::types::PyModule::import(py, "numpy")
                .map_err(|_| pyo3::exceptions::PyImportError::new_err("numpy is required"))
                .unwrap();

            // Build list of Python datetime objects
            let py_list = pyo3::types::PyList::empty(py);
            for dt in times {
                let py_dt = utc_to_python_datetime(py, dt).unwrap();
                py_list.append(py_dt).unwrap();
            }

            // Convert to numpy array with dtype=object
            let np_array = np.getattr("array").unwrap().call1((py_list,)).unwrap();
            let result: Py<PyAny> = np_array.into();

            // Cache the result
            let _ = self.data().timestamp_cache.set(result.clone_ref(py));

            result
        }))
    }

    /// Get Sun position and velocity in GCRS frame
    fn get_sun_pv(&self, py: Python) -> Option<Py<PositionVelocityData>> {
        self.data()
            .sun_gcrs
            .as_ref()
            .map(|arr| Py::new(py, split_pos_vel(arr)).unwrap())
    }

    /// Get Moon position and velocity in GCRS frame
    fn get_moon_pv(&self, py: Python) -> Option<Py<PositionVelocityData>> {
        self.data()
            .moon_gcrs
            .as_ref()
            .map(|arr| Py::new(py, split_pos_vel(arr)).unwrap())
    }

    /// Observer position and velocity in GCRS at arbitrary time(s)
    fn get_gcrs_pv_at(
        &self,
        py: Python,
        times: &Bound<PyAny>,
    ) -> PyResult<Py<PositionVelocityData>> {
        let data = self.data();
        pv_at(py, data.times.as_deref(), data.gcrs.as_ref(), times, "GCRS")
    }

    /// Observer position and velocity in ITRS at arbitrary time(s)
    fn get_itrs_pv_at(
        &self,
        py: Python,
        times: &Bound<PyAny>,
    ) -> PyResult<Py<PositionVelocityData>> {
        pv_at(
            py,
            self.data().times.as_deref(),
            self.get_itrs_data(),
            times,
            "ITRS",
        )
    }

    /// Sun position and velocity in GCRS at arbitrary time(s)
    fn get_sun_pv_at(
        &self,
        py: Python,
        times: &Bound<PyAny>,
    ) -> PyResult<Py<PositionVelocityData>> {
        let data = self.data();
        pv_at(
            py,
            data.times.as_deref(),
            data.sun_gcrs.as_ref(),
            times,
            "Sun",
        )
    }

    /// Moon position and velocity in GCRS at arbitrary time(s)
    fn get_moon_pv_at(
        &self,
        py: Python,
        times: &Bound<PyAny>,
    ) -> PyResult<Py<PositionVelocityData>> {
        let data = self.data();
        pv_at(
            py,
            data.times.as_deref(),
            data.moon_gcrs.as_ref(),
            times,
            "Moon",
        )
    }

    /// Unit vectors (N x 3, GCRS axes) in which catalogue targets are seen at
    /// arbitrary time(s): the correction `apparent=True` applies to targets.
    fn get_apparent_target_at(
        &self,
        py: Python,
        ras: &Bound<PyAny>,
        decs: &Bound<PyAny>,
        times: &Bound<PyAny>,
        motion: Option<SpaceMotion>,
    ) -> PyResult<Py<PyAny>> {
        require_at_most_1d(times, "times")?;
        let times = crate::utils::time_utils::python_datetimes_to_utc(times)?;
        let (ras, decs) = (floats(ras, "ras")?, floats(decs, "decs")?);
        let targets = apparent_targets_at(self.data(), &ras, &decs, &times, motion.as_ref())?;
        Ok(targets.into_pyarray(py).into_any().unbind())
    }

    /// ICRS RA and Dec (degrees) of the line from the observer to catalogue
    /// targets at arbitrary time(s): space motion and parallax only.
    fn get_astrometric_target_at(
        &self,
        py: Python,
        ras: &Bound<PyAny>,
        decs: &Bound<PyAny>,
        times: &Bound<PyAny>,
        motion: Option<SpaceMotion>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        require_at_most_1d(times, "times")?;
        let times = crate::utils::time_utils::python_datetimes_to_utc(times)?;
        let (ras, decs) = (floats(ras, "ras")?, floats(decs, "decs")?);
        let geocentric = if motion.as_ref().is_some_and(SpaceMotion::has_parallax) {
            Some(StatesAt::new(self.data(), &times, false, false)?.observer)
        } else {
            // Check the span without interpolating unused observer states.
            crate::ephemeris::sampled_ephemeris::locate_times(self.data().source_times()?, &times)?;
            None
        };
        let (ras, decs) =
            astrometric_targets_at(geocentric.as_ref(), &ras, &decs, &times, motion.as_ref())?;
        Ok((
            ras.into_pyarray(py).into_any().unbind(),
            decs.into_pyarray(py).into_any().unbind(),
        ))
    }

    // ========== Constraint helper methods ==========

    /// Get times as Vec<DateTime<Utc>> for constraint evaluation
    fn get_times(&self) -> PyResult<Vec<DateTime<Utc>>> {
        self.get_times_at_indices(None)
    }

    /// Copy only selected timestamps. A single-column evaluation must not clone
    /// the full timeline before selecting one sample.
    fn get_times_at_indices(&self, indices: Option<&[usize]>) -> PyResult<Vec<DateTime<Utc>>> {
        let times = self
            .data()
            .times
            .as_ref()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("No times available"))?;
        Ok(match indices {
            Some(indices) => indices.iter().map(|&i| times[i]).collect(),
            None => times.clone(),
        })
    }

    /// Get Sun positions in GCRS (N x 3 array, km) for constraint evaluation.
    fn get_sun_positions(&self) -> PyResult<Array2<f64>> {
        self.get_sun_positions_at_indices(None)
    }

    fn get_sun_positions_at_indices(&self, indices: Option<&[usize]>) -> PyResult<Array2<f64>> {
        selected_positions(&self.data().sun_gcrs, indices, "No Sun positions available")
    }

    /// Get Moon positions in GCRS (N x 3 array, km) for constraint evaluation.
    fn get_moon_positions(&self) -> PyResult<Array2<f64>> {
        self.get_moon_positions_at_indices(None)
    }

    fn get_moon_positions_at_indices(&self, indices: Option<&[usize]>) -> PyResult<Array2<f64>> {
        selected_positions(
            &self.data().moon_gcrs,
            indices,
            "No Moon positions available",
        )
    }

    /// Get geocentric GCRS positions (N x 3, km) for any body supported by the
    /// loaded DE440 almanac or SPICE kernels.  Body can be a name ("Jupiter",
    /// "Mars") or a NAIF ID string ("599", "499").
    ///
    /// On an apparent view (`apparent_observer`) the body is placed like the
    /// view's Sun and Moon: its apparent position from the true observer,
    /// relative to the view's shifted observer.
    fn get_any_body_gcrs_positions(&self, body_identifier: &str) -> PyResult<Array2<f64>> {
        if self.apparent_observer().is_some() {
            return apparent_view_body_gcrs_positions(self, body_identifier);
        }
        geometric_body_gcrs_positions(self, body_identifier)
    }

    /// Calculate Moon illumination fraction for all ephemeris times
    ///
    /// Returns the fraction of the Moon's illuminated surface as seen from the
    /// spacecraft observer (0.0 = new moon, 1.0 = full moon).
    ///
    /// # Arguments
    /// * `time_indices` - Optional indices into ephemeris times to evaluate (default: all times)
    ///
    /// # Returns
    /// Vector of Moon illumination fractions for each selected time
    fn moon_illumination(&self, time_indices: Option<&[usize]>) -> PyResult<Vec<f64>> {
        use crate::utils::moon::calculate_moon_illumination_from_vectors;

        let n_times = self
            .data()
            .times
            .as_ref()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("No times available"))?
            .len();

        let indices: Vec<usize> = if let Some(indices) = time_indices {
            indices.to_vec()
        } else {
            (0..n_times).collect()
        };

        let n = indices.len();

        let observer_positions = match self.data().gcrs.as_ref() {
            Some(pos) => pos,
            None => return Ok(vec![0.5; n]),
        };

        let sun_positions = match self.data().sun_gcrs.as_ref() {
            Some(pos) => pos,
            None => return Ok(vec![0.5; n]),
        };

        let moon_positions = match self.data().moon_gcrs.as_ref() {
            Some(pos) => pos,
            None => return Ok(vec![0.5; n]),
        };

        let mut illuminations = Vec::with_capacity(n);

        for &i in indices.iter() {
            let obs_x = observer_positions[[i, 0]];
            let obs_y = observer_positions[[i, 1]];
            let obs_z = observer_positions[[i, 2]];

            let sun_rel = [
                sun_positions[[i, 0]] - obs_x,
                sun_positions[[i, 1]] - obs_y,
                sun_positions[[i, 2]] - obs_z,
            ];
            let moon_rel = [
                moon_positions[[i, 0]] - obs_x,
                moon_positions[[i, 1]] - obs_y,
                moon_positions[[i, 2]] - obs_z,
            ];

            illuminations.push(calculate_moon_illumination_from_vectors(sun_rel, moon_rel));
        }

        Ok(illuminations)
    }

    /// Get observer (spacecraft/satellite) positions in GCRS (N x 3 array, km) for constraint evaluation
    fn get_gcrs_positions(&self) -> PyResult<Array2<f64>> {
        self.get_gcrs_positions_at_indices(None)
    }

    fn get_gcrs_positions_at_indices(&self, indices: Option<&[usize]>) -> PyResult<Array2<f64>> {
        selected_positions(&self.data().gcrs, indices, "No GCRS positions available")
    }

    // ========== End constraint helper methods ==========

    /// Get observer geocentric location (obsgeoloc) - alias for GCRS position
    fn get_obsgeoloc(&self, py: Python) -> PyResult<Option<Py<PyAny>>> {
        Ok(self.data().gcrs.as_ref().map(|arr| {
            let position = arr.slice(s![.., 0..3]).to_owned();
            position.into_pyarray(py).to_owned().into()
        }))
    }

    /// Get observer geodetic latitude (astropy Quantity array). Uses EarthLocation
    /// from observer geocentric coords (obsgeoloc). Returns None if obsgeoloc is missing.
    fn get_latitude(&self, py: Python) -> PyResult<Option<Py<PyAny>>> {
        self.compute_latlon_caches()?;
        // Return cached Quantity if present
        if let Some(qty_cache) = self.data().latitude_qty_cache.get() {
            return Ok(Some(qty_cache.clone_ref(py)));
        }
        if let Some(lats) = self.data().latitude_deg_cache.get() {
            // Convert to numpy array and wrap as astropy Quantity deg
            let arr = lats.clone().into_pyarray(py);
            let modules = AstropyModules::import(py)?;
            let deg_unit = modules.units.getattr("deg")?;
            let qty = deg_unit.call_method1("__rmul__", (arr,))?;
            let _ = self.data().latitude_qty_cache.set(qty.into());
            Ok(Some(
                self.data().latitude_qty_cache.get().unwrap().clone_ref(py),
            ))
        } else {
            Ok(None)
        }
    }

    /// Get observer geodetic longitude as Quantity array (degrees)
    fn get_longitude(&self, py: Python) -> PyResult<Option<Py<PyAny>>> {
        self.compute_latlon_caches()?;
        if let Some(qty_cache) = self.data().longitude_qty_cache.get() {
            return Ok(Some(qty_cache.clone_ref(py)));
        }
        if let Some(lons) = self.data().longitude_deg_cache.get() {
            let arr = lons.clone().into_pyarray(py);
            let modules = AstropyModules::import(py)?;
            let deg_unit = modules.units.getattr("deg")?;
            let qty = deg_unit.call_method1("__rmul__", (arr,))?;
            let _ = self.data().longitude_qty_cache.set(qty.into());
            Ok(Some(
                self.data().longitude_qty_cache.get().unwrap().clone_ref(py),
            ))
        } else {
            Ok(None)
        }
    }

    /// Return raw deg float arrays (latitude_deg)
    fn get_latitude_deg(&self, py: Python) -> PyResult<Option<Py<PyAny>>> {
        self.compute_latlon_caches()?;
        if let Some(lat_arr) = self.data().latitude_deg_cache.get() {
            let arr = lat_arr.clone().into_pyarray(py).to_owned();
            Ok(Some(arr.into()))
        } else {
            Ok(None)
        }
    }

    fn get_longitude_deg(&self, py: Python) -> PyResult<Option<Py<PyAny>>> {
        self.compute_latlon_caches()?;
        if let Some(lon_arr) = self.data().longitude_deg_cache.get() {
            let arr = lon_arr.clone().into_pyarray(py).to_owned();
            Ok(Some(arr.into()))
        } else {
            Ok(None)
        }
    }

    fn get_latitude_rad(&self, py: Python) -> PyResult<Option<Py<PyAny>>> {
        self.compute_latlon_caches()?;
        if let Some(lat_arr) = self.data().latitude_rad_cache.get() {
            let arr = lat_arr.clone().into_pyarray(py).to_owned();
            Ok(Some(arr.into()))
        } else {
            Ok(None)
        }
    }

    fn get_longitude_rad(&self, py: Python) -> PyResult<Option<Py<PyAny>>> {
        self.compute_latlon_caches()?;
        if let Some(lon_arr) = self.data().longitude_rad_cache.get() {
            let arr = lon_arr.clone().into_pyarray(py).to_owned();
            Ok(Some(arr.into()))
        } else {
            Ok(None)
        }
    }

    /// Get observer geodetic height as Quantity array (meters)
    fn get_height(&self, py: Python) -> PyResult<Option<Py<PyAny>>> {
        self.compute_latlon_caches()?;
        if let Some(qty_cache) = self.data().height_qty_cache.get() {
            return Ok(Some(qty_cache.clone_ref(py)));
        }
        if let Some(h_m) = self.data().height_cache.get() {
            let arr = h_m.clone().into_pyarray(py);
            let modules = AstropyModules::import(py)?;
            let m_unit = modules.units.getattr("m")?;
            let qty = m_unit.call_method1("__rmul__", (arr,))?;
            let _ = self.data().height_qty_cache.set(qty.into());
            Ok(Some(
                self.data().height_qty_cache.get().unwrap().clone_ref(py),
            ))
        } else {
            Ok(None)
        }
    }

    /// Return raw height array in meters
    fn get_height_m(&self, py: Python) -> PyResult<Option<Py<PyAny>>> {
        self.compute_latlon_caches()?;
        if let Some(h_arr) = self.data().height_cache.get() {
            let arr = h_arr.clone().into_pyarray(py).to_owned();
            Ok(Some(arr.into()))
        } else {
            Ok(None)
        }
    }

    /// Return raw height array in kilometers
    fn get_height_km(&self, py: Python) -> PyResult<Option<Py<PyAny>>> {
        self.compute_latlon_caches()?;
        if let Some(h_arr) = self.data().height_km_cache.get() {
            let arr = h_arr.clone().into_pyarray(py).to_owned();
            Ok(Some(arr.into()))
        } else if let Some(h_m_arr) = self.data().height_cache.get() {
            // fallback: convert meters to kilometers if km cache missing
            let h_km = h_m_arr.mapv(|v| v / 1000.0);
            let arr = h_km.into_pyarray(py).to_owned();
            Ok(Some(arr.into()))
        } else {
            Ok(None)
        }
    }

    /// Get observer geocentric velocity (obsgeovel) - alias for GCRS velocity
    fn get_obsgeovel(&self, py: Python) -> PyResult<Option<Py<PyAny>>> {
        Ok(self.data().gcrs.as_ref().map(|arr| {
            let velocity = arr.slice(s![.., 3..6]).to_owned();
            velocity.into_pyarray(py).to_owned().into()
        }))
    }

    /// Ensure latitude/longitude caches are computed
    fn compute_latlon_caches(&self) -> PyResult<()> {
        // Already computed
        if self.data().latitude_deg_cache.get().is_some() {
            return Ok(());
        }

        // Get ITRS positions if available, otherwise convert from GCRS
        let positions_itrs_opt: Option<Array2<f64>> = if let Some(itrs) = self.get_itrs_data() {
            Some(itrs.slice(s![.., 0..3]).to_owned())
        } else if let Some(gcrs) = self.data().gcrs.as_ref() {
            // Convert to ITRS
            let times = self
                .data()
                .times
                .as_ref()
                .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("No times available"))?;
            let itrs_array = convert_frames(gcrs, times, Frame::GCRS, Frame::ITRS, false)?;
            Some(itrs_array.slice(s![.., 0..3]).to_owned())
        } else {
            None
        };

        if let Some(positions_itrs) = positions_itrs_opt {
            let (lats_deg, lons_deg, h_km) = ecef_to_geodetic_deg(&positions_itrs);
            let lats_rad = deg_to_rad_array(&lats_deg);
            let lons_rad = deg_to_rad_array(&lons_deg);
            // Convert height from km (returned by ecef_to_geodetic_deg) to meters
            let h_m = h_km.mapv(|v| v * 1000.0);
            let _ = self.data().latitude_deg_cache.set(lats_deg);
            let _ = self.data().longitude_deg_cache.set(lons_deg);
            let _ = self.data().latitude_rad_cache.set(lats_rad);
            let _ = self.data().longitude_rad_cache.set(lons_rad);
            // Store both km and m caches
            let _ = self.data().height_km_cache.set(h_km);
            let _ = self.data().height_cache.set(h_m);
        }

        Ok(())
    }

    /// Helper to build SkyCoordConfig with common data retrieval pattern
    /// This eliminates duplication across all xxx_to_skycoord methods
    fn build_skycoord_config<'a>(
        &'a self,
        py: Python,
        data: &'a Array2<f64>,
        frame_name: &'a str,
        negate_vectors: bool,
        observer_data: Option<&'a Array2<f64>>,
    ) -> PyResult<SkyCoordConfig<'a>> {
        let time_objects = self
            .get_timestamp_vec(py)?
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("No times available."))?;

        Ok(SkyCoordConfig {
            data,
            include_velocity: true,
            time_objects,
            frame_name,
            negate_vectors,
            observer_data,
        })
    }

    /// Convert to astropy SkyCoord object with GCRS frame
    fn gcrs_to_skycoord(&self, py: Python, modules: &AstropyModules) -> PyResult<Py<PyAny>> {
        let gcrs_data = self.data().gcrs.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "No GCRS data available. Ephemeris should compute GCRS during initialization.",
            )
        })?;

        let config = self.build_skycoord_config(py, gcrs_data, "GCRS", false, None)?;
        to_skycoord(py, Some(modules), config)
    }

    /// Convert Earth position to astropy SkyCoord object (Earth relative to spacecraft)
    fn earth_to_skycoord(&self, py: Python, modules: &AstropyModules) -> PyResult<Py<PyAny>> {
        let gcrs_data = self.data().gcrs.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "No GCRS data available. Ephemeris should compute GCRS during initialization.",
            )
        })?;

        let config = self.build_skycoord_config(py, gcrs_data, "GCRS", true, Some(gcrs_data))?;
        to_skycoord(py, Some(modules), config)
    }

    /// Convert Sun positions to astropy SkyCoord object
    fn sun_to_skycoord(&self, py: Python, modules: &AstropyModules) -> PyResult<Py<PyAny>> {
        self.celestial_body_to_skycoord(py, modules, "sun")
    }

    /// Convert Moon positions to astropy SkyCoord object
    fn moon_to_skycoord(&self, py: Python, modules: &AstropyModules) -> PyResult<Py<PyAny>> {
        self.celestial_body_to_skycoord(py, modules, "moon")
    }

    /// Helper method to convert celestial body positions to SkyCoord
    fn celestial_body_to_skycoord(
        &self,
        py: Python,
        modules: &AstropyModules,
        body: &str,
    ) -> PyResult<Py<PyAny>> {
        let body_data =
            match body {
                "sun" => self.data().sun_gcrs.as_ref().ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err("No Sun data available.")
                })?,
                "moon" => self.data().moon_gcrs.as_ref().ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err("No Moon data available.")
                })?,
                _ => {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "Invalid body. Must be 'sun' or 'moon'.",
                    ))
                }
            };

        let gcrs_data = self.data().gcrs.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "No GCRS data available. Ephemeris should compute GCRS during initialization.",
            )
        })?;

        // Correct observer position and velocity to be that of the spacecraft
        let body_data_corr: ndarray::ArrayBase<ndarray::OwnedRepr<f64>, ndarray::Dim<[usize; 2]>> =
            body_data - gcrs_data;

        let config =
            self.build_skycoord_config(py, &body_data_corr, "GCRS", false, Some(gcrs_data))?;
        to_skycoord(py, Some(modules), config)
    }

    /// Calculate Sun and Moon positions in GCRS frame for all timestamps
    fn calculate_sun_moon(&mut self) -> PyResult<()> {
        let times = self
            .data()
            .times
            .as_ref()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("No times available."))?;

        prepare_planetary_ephemeris();

        // Use batch calculations for better performance
        let sun_out =
            calculate_sun_positions(times).map_err(pyo3::exceptions::PyValueError::new_err)?;
        let moon_out = calculate_moon_positions(times);
        // Both routines above choose the kernel or the analytic model by this
        // same test.
        let analytic = !crate::ephemeris::spice_manager::is_planetary_ephemeris_initialized();

        let data_mut = self.data_mut();
        data_mut.sun_moon_analytic = analytic;
        data_mut.sun_gcrs = Some(sun_out);
        data_mut.moon_gcrs = Some(moon_out);
        Ok(())
    }

    /// Get ITRS SkyCoord - helper for ephemeris types that support ITRS
    /// Default implementation provides lazy initialization with caching
    fn itrs_to_skycoord_helper(&self, py: Python) -> PyResult<Py<PyAny>> {
        // Check cache first
        if let Some(cached) = self.get_itrs_skycoord_ref() {
            return Ok(cached.clone_ref(py));
        }

        // Create the SkyCoord
        let modules = AstropyModules::import(py)?;
        let skycoord = self.itrs_to_skycoord(py, &modules)?;

        // Try to cache it (may fail if another thread cached it first, which is fine)
        let _ = self.set_itrs_skycoord_cache(skycoord.clone_ref(py));

        Ok(skycoord)
    }

    /// Convert to astropy SkyCoord object with ITRS frame
    /// Returns a SkyCoord with ITRS (Earth-fixed) frame containing all time points
    /// This is much faster than creating SkyCoord objects in a Python loop
    fn itrs_to_skycoord(&self, py: Python, modules: &AstropyModules) -> PyResult<Py<PyAny>> {
        let itrs_data = self.get_itrs_data().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "No ITRS data available. Ephemeris should compute ITRS during initialization.",
            )
        })?;

        let config = self.build_skycoord_config(py, itrs_data, "ITRS", false, None)?;
        to_skycoord(py, Some(modules), config)
    }

    /// Calculate positions for any body identified by NAIF ID or name relative to the observer
    ///
    /// This is analogous to astropy's `get_body()` function. Returns position and velocity
    /// vectors for the specified body in the observer's GCRS frame.
    ///
    /// # Arguments
    /// * `body_identifier` - NAIF ID (as string) or body name (e.g., "Jupiter", "mars", "301")
    /// * `times` - Arbitrary time(s) to evaluate at instead of the ephemeris
    ///   grid; the observer is interpolated as in `get_gcrs_pv_at`
    /// * `apparent` - Return the state as seen (reception light time, solar
    ///   deflection, observer aberration): see `apparent_body_states_at`
    ///
    /// # Returns
    /// `PositionVelocityData` containing position and velocity arrays in km and km/s
    ///
    /// # Example Python usage
    /// ```python
    /// eph = TLEEphemeris(...)
    /// jupiter = eph.get_body("Jupiter")  # By name
    /// mars = eph.get_body("499")  # By NAIF ID
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn get_body_pv(
        &self,
        py: Python,
        body: &Bound<PyAny>,
        spice_kernel: Option<&str>,
        use_horizons: bool,
        times: Option<&Bound<PyAny>>,
        apparent: bool,
    ) -> PyResult<Py<PyAny>> {
        // One name gives one result; a sequence of names gives a dict of them.
        let single = body.extract::<String>().ok();
        let names: Vec<String> = match &single {
            Some(name) => vec![name.clone()],
            None => body.extract().map_err(|_| {
                pyo3::exceptions::PyTypeError::new_err(
                    "body must be a name or NAIF ID string, or a sequence of them",
                )
            })?,
        };
        let bodies: Vec<&str> = names.iter().map(String::as_str).collect();
        let states = self.body_states(&bodies, spice_kernel, use_horizons, times, apparent)?;
        if single.is_some() {
            return Ok(Py::new(py, split_pos_vel(&states[0]))?.into_any());
        }
        let result = pyo3::types::PyDict::new(py);
        for (name, states) in names.iter().zip(&states) {
            result.set_item(name, Py::new(py, split_pos_vel(states))?)?;
        }
        Ok(result.into_any().unbind())
    }

    /// Observer-centred states (N x 6, km and km/s) of each of `bodies`: what
    /// `get_body_pv` returns for it.
    fn body_states(
        &self,
        bodies: &[&str],
        spice_kernel: Option<&str>,
        use_horizons: bool,
        times: Option<&Bound<PyAny>>,
        apparent: bool,
    ) -> PyResult<Vec<Array2<f64>>> {
        use crate::utils::celestial::calculate_body_by_id_or_name;
        use crate::utils::config::EARTH_NAIF_ID;

        if times.is_some() || apparent {
            if apparent && use_horizons {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "apparent=True requires SPICE kernels; use_horizons=True is not supported",
                ));
            }
            let times = match times {
                Some(times) => {
                    require_at_most_1d(times, "times")?;
                    crate::utils::time_utils::python_datetimes_to_utc(times)?
                }
                None => self.get_times()?,
            };
            return if apparent {
                apparent_body_states_at(self.data(), bodies, &times, spice_kernel)
            } else {
                geometric_body_states_at(self.data(), bodies, &times, spice_kernel, use_horizons)
            };
        }

        let times = self
            .data()
            .times
            .as_ref()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("No times available."))?;
        // Get observer's geocentric position
        let observer_geocentric = self.data().gcrs.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "No GCRS data available. Ephemeris should compute GCRS during initialization.",
            )
        })?;
        bodies
            .iter()
            .map(|body| {
                // Body position relative to Earth center, then to the observer.
                let body_geocentric = calculate_body_by_id_or_name(
                    times,
                    body,
                    EARTH_NAIF_ID,
                    spice_kernel,
                    use_horizons,
                )
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
                Ok(&body_geocentric - observer_geocentric)
            })
            .collect()
    }

    /// Get SkyCoord object for any body identified by NAIF ID or name
    ///
    /// The default is geometric. With `apparent`, return a position-only SkyCoord
    /// including reception light time, solar deflection and observer aberration,
    /// using a planetary SPICE kernel. The returned GCRS frame has obsgeoloc and
    /// obsgeovel set to the observer's state.
    ///
    /// # Arguments
    /// * `body_identifier` - NAIF ID (as string) or body name (e.g., "Jupiter", "mars", "301")
    ///
    /// # Returns
    /// Astropy SkyCoord object in GCRS frame with observer location set
    ///
    /// # Example Python usage
    /// ```python
    /// eph = TLEEphemeris(...)
    /// jupiter = eph.get_body("Jupiter")
    /// # Can now compute separations, altaz coordinates, etc.
    /// separation = jupiter.separation(target_sc)
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn get_body(
        &self,
        py: Python,
        modules: &AstropyModules,
        body_identifier: &str,
        spice_kernel: Option<&str>,
        use_horizons: bool,
        apparent: bool,
    ) -> PyResult<Py<PyAny>> {
        use crate::utils::celestial::calculate_body_by_id_or_name;
        use crate::utils::config::EARTH_NAIF_ID;

        let times = self
            .data()
            .times
            .as_ref()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("No times available."))?;

        if apparent {
            if use_horizons {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "apparent=True requires SPICE kernels; use_horizons=True is not supported",
                ));
            }
            let observer = self.data().gcrs.as_ref().ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("No GCRS observer states available")
            })?;
            let positions = crate::utils::apparent::apparent_body_positions(
                times,
                observer,
                body_identifier,
                spice_kernel,
            )
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
            let mut config =
                self.build_skycoord_config(py, &positions, "GCRS", false, Some(observer))?;
            config.include_velocity = false;
            return to_skycoord(py, Some(modules), config);
        }

        // Calculate body position relative to Earth center
        let body_geocentric = calculate_body_by_id_or_name(
            times,
            body_identifier,
            EARTH_NAIF_ID,
            spice_kernel,
            use_horizons,
        )
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

        // Get observer's geocentric position
        let observer_geocentric = self.data().gcrs.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "No GCRS data available. Ephemeris should compute GCRS during initialization.",
            )
        })?;

        // Calculate body position relative to observer: body - observer
        let body_observer_centric = &body_geocentric - observer_geocentric;

        // Create SkyCoord with observer location set
        let config = self.build_skycoord_config(
            py,
            &body_observer_centric,
            "GCRS",
            false,
            Some(observer_geocentric),
        )?;
        to_skycoord(py, Some(modules), config)
    }

    fn body_observer_distances(&self, body_data: &Array2<f64>) -> PyResult<Vec<f64>> {
        let observer_data = self.data().gcrs.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "No GCRS data available. Ephemeris should compute GCRS during initialization.",
            )
        })?;

        if body_data.nrows() != observer_data.nrows() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Body and observer data must have the same number of rows.",
            ));
        }

        let n = body_data.nrows();
        let mut distances = Vec::with_capacity(n);

        for i in 0..n {
            let body_row = body_data.row(i);
            let obs_row = observer_data.row(i);
            let dx = body_row[0] - obs_row[0];
            let dy = body_row[1] - obs_row[1];
            let dz = body_row[2] - obs_row[2];
            distances.push((dx * dx + dy * dy + dz * dz).sqrt());
        }

        Ok(distances)
    }

    /// Helper to compute sun angular radii in radians
    /// Returns a Vec<f64> of angular radii for each timestamp
    fn compute_sun_angular_radii(&self) -> PyResult<Vec<f64>> {
        use crate::utils::config::SUN_RADIUS_KM;

        let sun_geocentric = self
            .data()
            .sun_gcrs
            .as_ref()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("No Sun data available."))?;

        let distances = self.body_observer_distances(sun_geocentric)?;
        Ok(compute_angular_radii_rad(SUN_RADIUS_KM, distances))
    }

    /// Helper to compute moon angular radii in radians
    /// Returns a Vec<f64> of angular radii for each timestamp
    fn compute_moon_angular_radii(&self) -> PyResult<Vec<f64>> {
        use crate::utils::config::MOON_RADIUS_KM;

        let moon_geocentric =
            self.data().moon_gcrs.as_ref().ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("No Moon data available.")
            })?;

        let distances = self.body_observer_distances(moon_geocentric)?;
        Ok(compute_angular_radii_rad(MOON_RADIUS_KM, distances))
    }

    /// Helper to compute earth angular radii in radians
    /// Returns a Vec<f64> of angular radii for each timestamp
    fn compute_earth_angular_radii(&self) -> PyResult<Vec<f64>> {
        use crate::utils::config::EARTH_RADIUS_KM;

        let gcrs_data =
            self.data().gcrs.as_ref().ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("No GCRS data available.")
            })?;

        let n = gcrs_data.nrows();
        let distances = (0..n).map(|i| {
            let row = gcrs_data.row(i);
            let x = row[0];
            let y = row[1];
            let z = row[2];
            (x * x + y * y + z * z).sqrt()
        });

        Ok(compute_angular_radii_rad(EARTH_RADIUS_KM, distances))
    }

    /// Get angular radius of the Sun as seen from the observer (in degrees)
    ///
    /// Returns a NumPy array of angular radii for each timestamp.
    /// Angular radius = arcsin(physical_radius / distance)
    ///
    /// # Returns
    /// NumPy array of angular radii in degrees
    fn get_sun_radius_deg(&self, py: Python) -> PyResult<Py<PyAny>> {
        // Check cache first
        if let Some(cached) = self.data().sun_angular_radius_cache.get() {
            return Ok(cached.clone_ref(py));
        }

        use numpy::PyArray1;

        // Compute in Rust, then convert to degrees
        let angular_radii_rad = self.compute_sun_angular_radii()?;
        let angular_radii_deg: Vec<f64> =
            angular_radii_rad.iter().map(|r| r.to_degrees()).collect();
        let result: Py<PyAny> = PyArray1::from_vec(py, angular_radii_deg).to_owned().into();

        // Cache the result
        let _ = self
            .data()
            .sun_angular_radius_cache
            .set(result.clone_ref(py));

        Ok(result)
    }

    /// Get angular radius of the Moon as seen from the observer (in degrees)
    ///
    /// Returns a NumPy array of angular radii for each timestamp.
    /// Angular radius = arcsin(physical_radius / distance)
    ///
    /// # Returns
    /// NumPy array of angular radii in degrees
    fn get_moon_radius_deg(&self, py: Python) -> PyResult<Py<PyAny>> {
        // Check cache first
        if let Some(cached) = self.data().moon_angular_radius_cache.get() {
            return Ok(cached.clone_ref(py));
        }

        use numpy::PyArray1;

        // Compute in Rust, then convert to degrees
        let angular_radii_rad = self.compute_moon_angular_radii()?;
        let angular_radii_deg: Vec<f64> =
            angular_radii_rad.iter().map(|r| r.to_degrees()).collect();
        let result: Py<PyAny> = PyArray1::from_vec(py, angular_radii_deg).to_owned().into();

        // Cache the result
        let _ = self
            .data()
            .moon_angular_radius_cache
            .set(result.clone_ref(py));

        Ok(result)
    }

    /// Get angular radius of the Earth as seen from the observer (in degrees)
    ///
    /// Returns a NumPy array of angular radii for each timestamp.
    /// Angular radius = arcsin(physical_radius / distance)
    ///
    /// # Returns
    /// NumPy array of angular radii in degrees
    fn get_earth_radius_deg(&self, py: Python) -> PyResult<Py<PyAny>> {
        // Check cache first
        if let Some(cached) = self.data().earth_angular_radius_cache.get() {
            return Ok(cached.clone_ref(py));
        }

        use numpy::PyArray1;

        // Compute in Rust, then convert to degrees
        let angular_radii_rad = self.compute_earth_angular_radii()?;
        let angular_radii_deg: Vec<f64> =
            angular_radii_rad.iter().map(|r| r.to_degrees()).collect();
        let result: Py<PyAny> = PyArray1::from_vec(py, angular_radii_deg).to_owned().into();

        // Cache the result
        let _ = self
            .data()
            .earth_angular_radius_cache
            .set(result.clone_ref(py));

        Ok(result)
    }

    /// Get angular radius of the Sun with astropy units (degrees)
    ///
    /// Returns an astropy Quantity with units of degrees
    ///
    /// # Returns
    /// astropy Quantity array with units of degrees
    fn get_sun_radius(&self, py: Python) -> PyResult<Py<PyAny>> {
        let angular_radii_array = self.get_sun_radius_deg(py)?;
        let astropy = py.import("astropy.units")?;
        let quantity_class = astropy.getattr("Quantity")?;
        let deg_unit = astropy.getattr("deg")?;

        Ok(quantity_class
            .call1((angular_radii_array, deg_unit))?
            .into())
    }

    /// Get angular radius of the Moon with astropy units (degrees)
    ///
    /// Returns an astropy Quantity with units of degrees
    ///
    /// # Returns
    /// astropy Quantity array with units of degrees
    fn get_moon_radius(&self, py: Python) -> PyResult<Py<PyAny>> {
        let angular_radii_array = self.get_moon_radius_deg(py)?;
        let astropy = py.import("astropy.units")?;
        let quantity_class = astropy.getattr("Quantity")?;
        let deg_unit = astropy.getattr("deg")?;

        Ok(quantity_class
            .call1((angular_radii_array, deg_unit))?
            .into())
    }

    /// Get angular radius of the Earth with astropy units (degrees)
    ///
    /// Returns an astropy Quantity with units of degrees
    ///
    /// # Returns
    /// astropy Quantity array with units of degrees
    fn get_earth_radius(&self, py: Python) -> PyResult<Py<PyAny>> {
        let angular_radii_array = self.get_earth_radius_deg(py)?;
        let astropy = py.import("astropy.units")?;
        let quantity_class = astropy.getattr("Quantity")?;
        let deg_unit = astropy.getattr("deg")?;

        Ok(quantity_class
            .call1((angular_radii_array, deg_unit))?
            .into())
    }

    /// Get angular radius of the Sun as seen from the observer (in radians)
    ///
    /// Returns a NumPy array of angular radii for each timestamp.
    /// Angular radius = arcsin(physical_radius / distance)
    ///
    /// # Returns
    /// NumPy array of angular radii in radians
    fn get_sun_radius_rad(&self, py: Python) -> PyResult<Py<PyAny>> {
        // Check cache first
        if let Some(cached) = self.data().sun_angular_radius_rad_cache.get() {
            return Ok(cached.clone_ref(py));
        }

        use numpy::PyArray1;

        // Compute using helper
        let angular_radii = self.compute_sun_angular_radii()?;
        let result: Py<PyAny> = PyArray1::from_vec(py, angular_radii).to_owned().into();

        // Cache the result
        let _ = self
            .data()
            .sun_angular_radius_rad_cache
            .set(result.clone_ref(py));

        Ok(result)
    }

    /// Get angular radius of the Moon as seen from the observer (in radians)
    ///
    /// Returns a NumPy array of angular radii for each timestamp.
    /// Angular radius = arcsin(physical_radius / distance)
    ///
    /// # Returns
    /// NumPy array of angular radii in radians
    fn get_moon_radius_rad(&self, py: Python) -> PyResult<Py<PyAny>> {
        // Check cache first
        if let Some(cached) = self.data().moon_angular_radius_rad_cache.get() {
            return Ok(cached.clone_ref(py));
        }

        use numpy::PyArray1;

        // Compute using helper
        let angular_radii = self.compute_moon_angular_radii()?;
        let result: Py<PyAny> = PyArray1::from_vec(py, angular_radii).to_owned().into();

        // Cache the result
        let _ = self
            .data()
            .moon_angular_radius_rad_cache
            .set(result.clone_ref(py));

        Ok(result)
    }

    /// Get angular radius of the Earth as seen from the observer (in radians)
    ///
    /// Returns a NumPy array of angular radii for each timestamp.
    /// Angular radius = arcsin(physical_radius / distance)
    ///
    /// # Returns
    /// NumPy array of angular radii in radians
    fn get_earth_radius_rad(&self, py: Python) -> PyResult<Py<PyAny>> {
        // Check cache first
        if let Some(cached) = self.data().earth_angular_radius_rad_cache.get() {
            return Ok(cached.clone_ref(py));
        }

        use numpy::PyArray1;

        // Compute using helper
        let angular_radii = self.compute_earth_angular_radii()?;
        let result: Py<PyAny> = PyArray1::from_vec(py, angular_radii).to_owned().into();

        // Cache the result
        let _ = self
            .data()
            .earth_angular_radius_rad_cache
            .set(result.clone_ref(py));

        Ok(result)
    }

    /// Helper method to extract RA/Dec from a SkyCoord object and create Nx2 array
    ///
    /// # Arguments
    /// * `py` - Python context
    /// * `cache` - Cache reference to check and store result
    /// * `skycoord` - The SkyCoord object
    /// * `unit` - Unit attribute name ("deg" or "rad")
    ///
    /// # Returns
    /// NumPy array of shape (N, 2) with RA and Dec
    fn build_ra_dec_array(
        &self,
        py: Python,
        cache: &OnceLock<Py<PyAny>>,
        skycoord: Py<PyAny>,
        unit: &str,
    ) -> PyResult<Py<PyAny>> {
        // Check cache first
        if let Some(cached) = cache.get() {
            return Ok(cached.clone_ref(py));
        }

        // Extract RA and Dec with specified unit
        let ra = skycoord.getattr(py, "ra")?.getattr(py, unit)?;
        let dec = skycoord.getattr(py, "dec")?.getattr(py, unit)?;

        // Convert to numpy arrays
        let ra_array = ra.bind(py);
        let dec_array = dec.bind(py);

        // Stack them into Nx2 array using numpy
        let np = py.import("numpy")?;
        let vstack = np.getattr("vstack")?;
        let stacked = vstack.call1(((ra_array, dec_array),))?;
        let result = stacked.getattr("T")?; // Transpose to get Nx2 instead of 2xN

        let result_py: Py<PyAny> = result.into();

        // Cache the result
        let _ = cache.set(result_py.clone_ref(py));

        Ok(result_py)
    }

    /// Get RA and Dec of the Sun in degrees as an Nx2 array
    ///
    /// Returns a NumPy array where column 0 is RA in degrees and column 1 is Dec in degrees.
    ///
    /// # Returns
    /// NumPy array of shape (N, 2) with RA and Dec in degrees
    fn get_sun_ra_dec_deg(&self, py: Python) -> PyResult<Py<PyAny>> {
        let sun_skycoord = self.get_sun(py)?;
        self.build_ra_dec_array(py, &self.data().sun_ra_dec_deg_cache, sun_skycoord, "deg")
    }

    /// Get RA and Dec of the Moon in degrees as an Nx2 array
    ///
    /// Returns a NumPy array where column 0 is RA in degrees and column 1 is Dec in degrees.
    ///
    /// # Returns
    /// NumPy array of shape (N, 2) with RA and Dec in degrees
    fn get_moon_ra_dec_deg(&self, py: Python) -> PyResult<Py<PyAny>> {
        let moon_skycoord = self.get_moon(py)?;
        self.build_ra_dec_array(py, &self.data().moon_ra_dec_deg_cache, moon_skycoord, "deg")
    }

    /// Get RA and Dec of the Earth in degrees as an Nx2 array
    ///
    /// Returns a NumPy array where column 0 is RA in degrees and column 1 is Dec in degrees.
    ///
    /// # Returns
    /// NumPy array of shape (N, 2) with RA and Dec in degrees
    fn get_earth_ra_dec_deg(&self, py: Python) -> PyResult<Py<PyAny>> {
        let earth_skycoord = self.get_earth(py)?;
        self.build_ra_dec_array(
            py,
            &self.data().earth_ra_dec_deg_cache,
            earth_skycoord,
            "deg",
        )
    }

    /// Get RA and Dec of the Sun in radians as an Nx2 array
    ///
    /// Returns a NumPy array where column 0 is RA in radians and column 1 is Dec in radians.
    ///
    /// # Returns
    /// NumPy array of shape (N, 2) with RA and Dec in radians
    fn get_sun_ra_dec_rad(&self, py: Python) -> PyResult<Py<PyAny>> {
        let sun_skycoord = self.get_sun(py)?;
        self.build_ra_dec_array(py, &self.data().sun_ra_dec_rad_cache, sun_skycoord, "rad")
    }

    /// Get RA and Dec of the Moon in radians as an Nx2 array
    ///
    /// Returns a NumPy array where column 0 is RA in radians and column 1 is Dec in radians.
    ///
    /// # Returns
    /// NumPy array of shape (N, 2) with RA and Dec in radians
    fn get_moon_ra_dec_rad(&self, py: Python) -> PyResult<Py<PyAny>> {
        let moon_skycoord = self.get_moon(py)?;
        self.build_ra_dec_array(py, &self.data().moon_ra_dec_rad_cache, moon_skycoord, "rad")
    }

    /// Get RA and Dec of the Earth in radians as an Nx2 array
    ///
    /// Returns a NumPy array where column 0 is RA in radians and column 1 is Dec in radians.
    ///
    /// # Returns
    /// NumPy array of shape (N, 2) with RA and Dec in radians
    fn get_earth_ra_dec_rad(&self, py: Python) -> PyResult<Py<PyAny>> {
        let earth_skycoord = self.get_earth(py)?;
        self.build_ra_dec_array(
            py,
            &self.data().earth_ra_dec_rad_cache,
            earth_skycoord,
            "rad",
        )
    }

    /// Helper method to extract a column from an Nx2 array
    ///
    /// # Arguments
    /// * `ra_dec_array` - The Nx2 array to extract from
    /// * `column` - Column index (0 for RA, 1 for Dec)
    /// * `py` - Python context
    ///
    /// # Returns
    /// 1D NumPy array with the extracted column
    fn extract_column(
        &self,
        py: Python,
        ra_dec_array: Py<PyAny>,
        column: usize,
    ) -> PyResult<Py<PyAny>> {
        let ra_dec_bound = ra_dec_array.bind(py);
        let result = ra_dec_bound.call_method1("__getitem__", ((py.Ellipsis(), column),))?;
        Ok(result.into())
    }

    /// Get RA of the Sun in degrees as a 1D array
    ///
    /// Convenience method that extracts just the RA column from sun_ra_dec_deg.
    ///
    /// # Returns
    /// NumPy array of shape (N,) with RA in degrees
    fn get_sun_ra_deg(&self, py: Python) -> PyResult<Py<PyAny>> {
        self.extract_column(py, self.get_sun_ra_dec_deg(py)?, 0)
    }

    /// Get Dec of the Sun in degrees as a 1D array
    ///
    /// Convenience method that extracts just the Dec column from sun_ra_dec_deg.
    ///
    /// # Returns
    /// NumPy array of shape (N,) with Dec in degrees
    fn get_sun_dec_deg(&self, py: Python) -> PyResult<Py<PyAny>> {
        self.extract_column(py, self.get_sun_ra_dec_deg(py)?, 1)
    }

    /// Get RA of the Moon in degrees as a 1D array
    ///
    /// Convenience method that extracts just the RA column from moon_ra_dec_deg.
    ///
    /// # Returns
    /// NumPy array of shape (N,) with RA in degrees
    fn get_moon_ra_deg(&self, py: Python) -> PyResult<Py<PyAny>> {
        self.extract_column(py, self.get_moon_ra_dec_deg(py)?, 0)
    }

    /// Get Dec of the Moon in degrees as a 1D array
    ///
    /// Convenience method that extracts just the Dec column from moon_ra_dec_deg.
    ///
    /// # Returns
    /// NumPy array of shape (N,) with Dec in degrees
    fn get_moon_dec_deg(&self, py: Python) -> PyResult<Py<PyAny>> {
        self.extract_column(py, self.get_moon_ra_dec_deg(py)?, 1)
    }

    /// Get RA of the Earth in degrees as a 1D array
    ///
    /// Convenience method that extracts just the RA column from earth_ra_dec_deg.
    ///
    /// # Returns
    /// NumPy array of shape (N,) with RA in degrees
    fn get_earth_ra_deg(&self, py: Python) -> PyResult<Py<PyAny>> {
        self.extract_column(py, self.get_earth_ra_dec_deg(py)?, 0)
    }

    /// Get Dec of the Earth in degrees as a 1D array
    ///
    /// Convenience method that extracts just the Dec column from earth_ra_dec_deg.
    ///
    /// # Returns
    /// NumPy array of shape (N,) with Dec in degrees
    fn get_earth_dec_deg(&self, py: Python) -> PyResult<Py<PyAny>> {
        self.extract_column(py, self.get_earth_ra_dec_deg(py)?, 1)
    }

    /// Get RA of the Sun in radians as a 1D array
    ///
    /// Convenience method that extracts just the RA column from sun_ra_dec_rad.
    ///
    /// # Returns
    /// NumPy array of shape (N,) with RA in radians
    fn get_sun_ra_rad(&self, py: Python) -> PyResult<Py<PyAny>> {
        self.extract_column(py, self.get_sun_ra_dec_rad(py)?, 0)
    }

    /// Get Dec of the Sun in radians as a 1D array
    ///
    /// Convenience method that extracts just the Dec column from sun_ra_dec_rad.
    ///
    /// # Returns
    /// NumPy array of shape (N,) with Dec in radians
    fn get_sun_dec_rad(&self, py: Python) -> PyResult<Py<PyAny>> {
        self.extract_column(py, self.get_sun_ra_dec_rad(py)?, 1)
    }

    /// Get RA of the Moon in radians as a 1D array
    ///
    /// Convenience method that extracts just the RA column from moon_ra_dec_rad.
    ///
    /// # Returns
    /// NumPy array of shape (N,) with RA in radians
    fn get_moon_ra_rad(&self, py: Python) -> PyResult<Py<PyAny>> {
        self.extract_column(py, self.get_moon_ra_dec_rad(py)?, 0)
    }

    /// Get Dec of the Moon in radians as a 1D array
    ///
    /// Convenience method that extracts just the Dec column from moon_ra_dec_rad.
    ///
    /// # Returns
    /// NumPy array of shape (N,) with Dec in radians
    fn get_moon_dec_rad(&self, py: Python) -> PyResult<Py<PyAny>> {
        self.extract_column(py, self.get_moon_ra_dec_rad(py)?, 1)
    }

    /// Get RA of the Earth in radians as a 1D array
    ///
    /// Convenience method that extracts just the RA column from earth_ra_dec_rad.
    ///
    /// # Returns
    /// NumPy array of shape (N,) with RA in radians
    fn get_earth_ra_rad(&self, py: Python) -> PyResult<Py<PyAny>> {
        self.extract_column(py, self.get_earth_ra_dec_rad(py)?, 0)
    }

    /// Get Dec of the Earth in radians as a 1D array
    ///
    /// Convenience method that extracts just the Dec column from earth_ra_dec_rad.
    ///
    /// # Returns
    /// NumPy array of shape (N,) with Dec in radians
    fn get_earth_dec_rad(&self, py: Python) -> PyResult<Py<PyAny>> {
        self.extract_column(py, self.get_earth_ra_dec_rad(py)?, 1)
    }

    /// Find the index of the closest timestamp to the given datetime
    ///
    /// Returns the index in the ephemeris timestamp array that is closest to the provided time.
    /// This can be used to index into any of the ephemeris arrays (positions, velocities, etc.)
    ///
    /// # Arguments
    /// * `time` - Python datetime object to find the closest match for
    ///
    /// # Returns
    /// `usize` - Index of the closest timestamp
    ///
    /// # Errors
    /// Returns error if:
    /// - No timestamps are available in the ephemeris
    /// - The provided datetime cannot be converted to UTC
    ///
    /// # Example Python usage
    /// ```python
    /// from datetime import datetime
    /// eph = TLEEphemeris(...)
    /// target_time = datetime(2024, 1, 15, 12, 0, 0)
    /// idx = eph.index(target_time)
    /// # Now you can use idx to access specific data points
    /// position = eph.gcrs_pv.position[idx]
    /// ```
    fn find_closest_index(&self, time: &Bound<'_, PyDateTime>) -> PyResult<usize> {
        use crate::utils::time_utils::python_datetime_to_utc;

        let times = self.data().times.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("No timestamps available in ephemeris.")
        })?;

        if times.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Ephemeris contains no timestamps.",
            ));
        }

        let target_time = python_datetime_to_utc(time)?;

        // Use binary search to find the closest timestamp - O(log n) complexity
        // Since timestamps are guaranteed to be sorted (generated in ascending order),
        // we can use binary_search_by to efficiently locate the insertion point
        match times.binary_search(&target_time) {
            // Exact match found
            Ok(idx) => Ok(idx),
            // Not found - idx is the insertion point
            Err(idx) => {
                // Handle edge cases
                if idx == 0 {
                    // Target is before all timestamps, return first index
                    Ok(0)
                } else if idx >= times.len() {
                    // Target is after all timestamps, return last index
                    Ok(times.len() - 1)
                } else {
                    // Target is between idx-1 and idx, find which is closer
                    let before = &times[idx - 1];
                    let after = &times[idx];

                    let diff_before = (target_time - *before).num_milliseconds().abs();
                    let diff_after = (*after - target_time).num_milliseconds().abs();

                    if diff_before <= diff_after {
                        Ok(idx - 1)
                    } else {
                        Ok(idx)
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod selected_data_tests {
    use super::*;
    use crate::constraints::test_support::TestEphemeris;

    #[test]
    fn selected_data_preserves_rows_order_duplicates_and_position_columns() {
        let mut eph = TestEphemeris::new(5);
        for data in [
            Array2::from_shape_fn((5, 6), |(i, j)| (i * 10 + j) as f64),
            Array2::from_shape_fn((6, 5), |(j, i)| (i * 10 + j) as f64).reversed_axes(),
        ] {
            eph.data.gcrs = Some(data.clone());
            eph.data.sun_gcrs = Some(data.clone());
            eph.data.moon_gcrs = Some(data.clone());
            for indices in [None, Some(vec![4, 1, 1, 0]), Some(vec![]), Some(vec![2])] {
                let positions = data.slice(s![.., 0..3]).to_owned();
                let expected = match indices.as_deref() {
                    Some(idx) => positions.select(ndarray::Axis(0), idx),
                    None => positions,
                };
                assert_eq!(
                    eph.get_gcrs_positions_at_indices(indices.as_deref())
                        .unwrap(),
                    expected
                );
                assert_eq!(
                    eph.get_sun_positions_at_indices(indices.as_deref())
                        .unwrap(),
                    expected
                );
                assert_eq!(
                    eph.get_moon_positions_at_indices(indices.as_deref())
                        .unwrap(),
                    expected
                );
                let times = eph.data.times.as_ref().unwrap();
                let expected_times = indices.as_ref().map_or_else(
                    || times.clone(),
                    |idx| idx.iter().map(|&i| times[i]).collect(),
                );
                assert_eq!(
                    eph.get_times_at_indices(indices.as_deref()).unwrap(),
                    expected_times
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::generate_timestamps_utc;
    use chrono::{Duration, TimeZone, Utc};

    #[test]
    fn generate_timestamps_utc_inclusive_grid() {
        let begin = Utc.with_ymd_and_hms(2024, 1, 1, 0, 0, 0).unwrap();
        let end = begin + Duration::seconds(3600);
        let times = generate_timestamps_utc(begin, end, 600).unwrap();
        assert_eq!(times.len(), 7);
        assert_eq!(times[0], begin);
        assert_eq!(times[6], end);
    }

    #[test]
    fn generate_timestamps_utc_rejects_bad_input() {
        let begin = Utc.with_ymd_and_hms(2024, 1, 1, 0, 0, 0).unwrap();
        assert!(generate_timestamps_utc(begin, begin - Duration::seconds(1), 60).is_err());
        assert!(generate_timestamps_utc(begin, begin, 0).is_err());
    }
}
