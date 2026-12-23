//! Apparent solar-system positions for a receiving observer.
//!
//! Work in barycentric coordinates when solving light time: retarding only
//! the geocentric vector omits the Earth's motion and is especially wrong for
//! the Moon. Apply observer aberration only after solving the light path.

use chrono::{DateTime, Utc};
use ndarray::Array2;
use sofars::astro::{ab, ld, ldsun};

use crate::utils::celestial::planetary_almanac;
use crate::utils::config::{AU_TO_KM, EARTH_NAIF_ID, SUN_NAIF_ID};
use crate::utils::horizons::{query_horizons_table, HorizonsTable};
use crate::utils::naif_ids::{parse_body_identifier, SOLAR_SYSTEM_BARYCENTER};
use crate::utils::time_utils::chrono_to_epoch;

const LIGHT_SPEED_KM_S: f64 = 299_792.458;
const LIGHT_TIME_TOLERANCE_S: f64 = 1e-8;
const MAX_LIGHT_TIME_ITERATIONS: usize = 12;
// Match Astropy's finite-distance solar deflection, including its limiter
// near the solar centre (astropy.coordinates.builtin_frames.utils.atciqz).
const SOLAR_DEFLECTION_LIMIT: f64 = 1e-6;
const MIN_SUN_SOURCE_DISTANCE_AU: f64 = 1e-10;

fn norm(v: &[f64; 3]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// The apparent-place correction of a distant target for one observer state:
/// maps a catalogue ICRS direction to the proper direction in which the moving
/// observer receives its light (solar light deflection, then aberration from
/// the observer's barycentric velocity). The counterpart, for targets, of
/// what `apparent_body_positions` applies to solar-system bodies.
#[derive(Clone, Copy, Debug)]
pub struct ObserverAberration {
    beta: [f64; 3],
    lorentz_inverse: f64,
    sun_to_observer: [f64; 3],
    sun_distance_au: f64,
}

impl ObserverAberration {
    /// Whether the GPU mask's 0.002-wide cosine screening band is safe at this observer state.
    pub(crate) fn can_screen_cosine(&self) -> bool {
        can_screen_apparent_direction(self.sun_distance_au, &self.beta, &self.sun_to_observer)
    }

    /// Correct a catalogue unit vector (GCRS/ICRS axes).
    pub fn apply(&self, direction: [f64; 3]) -> [f64; 3] {
        let natural = ldsun(direction, self.sun_to_observer, self.sun_distance_au);
        ab(
            &natural,
            &self.beta,
            self.sun_distance_au,
            self.lorentz_inverse,
        )
    }

    /// Constants for the apparent cosine between distant targets and a body
    /// in the apparent direction `body` (a unit vector) at this observer state.
    pub fn toward(&self, body: [f64; 3]) -> ApparentCosine {
        let dot = |a: &[f64; 3], b: &[f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        ApparentCosine {
            beta: self.beta,
            lorentz_inverse: self.lorentz_inverse,
            sun_to_observer: self.sun_to_observer,
            deflection: SCHWARZSCHILD_RADIUS_SUN_AU / self.sun_distance_au,
            deflection_limit: 1e-6 / (self.sun_distance_au * self.sun_distance_au).max(1.0),
            beta_dot_body: dot(&self.beta, &body),
            sun_dot_body: dot(&self.sun_to_observer, &body),
            sun_dot_beta: dot(&self.sun_to_observer, &self.beta),
            beta_squared: dot(&self.beta, &self.beta),
        }
    }

    /// Correct a catalogue (RA, Dec) in degrees; RA is returned in [0, 360).
    pub fn apply_radec_deg(&self, ra_deg: f64, dec_deg: f64) -> (f64, f64) {
        let (ra, dec) = (ra_deg.to_radians(), dec_deg.to_radians());
        let p = self.apply([dec.cos() * ra.cos(), dec.cos() * ra.sin(), dec.sin()]);
        (
            p[1].atan2(p[0]).to_degrees().rem_euclid(360.0),
            p[2].atan2(p[0].hypot(p[1])).to_degrees(),
        )
    }

    /// The inverse of [`apply`](Self::apply): the catalogue unit vector whose
    /// proper direction for this observer state is `proper`.
    ///
    /// The correction moves a direction by at most ~1e-4 rad and varies slowly
    /// across the sky, so adding back the residual converges by about four
    /// digits per pass; four passes reach rounding error.
    pub fn remove(&self, proper: [f64; 3]) -> [f64; 3] {
        let mut catalogue = proper;
        for _ in 0..4 {
            let reached = self.apply(catalogue);
            let mut next: [f64; 3] = std::array::from_fn(|k| catalogue[k] + proper[k] - reached[k]);
            let length = norm(&next);
            next.iter_mut().for_each(|x| *x /= length);
            catalogue = next;
        }
        catalogue
    }

    /// [`remove`](Self::remove) for an (RA, Dec) in degrees; RA is returned in [0, 360).
    pub fn remove_radec_deg(&self, ra_deg: f64, dec_deg: f64) -> (f64, f64) {
        let (ra, dec) = (ra_deg.to_radians(), dec_deg.to_radians());
        let p = self.remove([dec.cos() * ra.cos(), dec.cos() * ra.sin(), dec.sin()]);
        (
            p[1].atan2(p[0]).to_degrees().rem_euclid(360.0),
            p[2].atan2(p[0].hypot(p[1])).to_degrees(),
        )
    }
}

pub(crate) fn can_screen_apparent_direction(
    distance_au: f64,
    beta: &[f64; 3],
    sun_to_observer: &[f64; 3],
) -> bool {
    (0.5..=2.0).contains(&distance_au)
        && norm(beta) <= 0.0002
        && (norm(sun_to_observer) - 1.0).abs() < 1e-12
}

/// Spacing of the SPICE samples of the Sun's barycentric velocity. It changes
/// by under a millimetre per second in a day, so linear interpolation between
/// samples is good to a microarcsecond of aberration.
const SUN_VELOCITY_KNOT_SECONDS: f64 = 86_400.0;

/// Schwarzschild radius of the Sun in au (the SOFA `SRS` constant).
const SCHWARZSCHILD_RADIUS_SUN_AU: f64 = 1.974_125_743_36e-8;

/// The cosine of the apparent angle between a distant target and a body, from
/// the catalogue direction of the target alone: `ObserverAberration::apply`
/// followed by a dot product with the body, written out so a batch kernel
/// spends three dot products per target and time instead of correcting and
/// renormalising every target vector.
///
/// With `n` the target after solar deflection, the aberrated direction is a
/// normalised combination of `n` and the velocity, so its cosine with the body
/// needs only `n.body`, `n.beta` and `|n|`. All three follow from the target's
/// dot products with the body, the velocity and the Sun.
#[derive(Clone, Copy, Debug)]
pub struct ApparentCosine {
    beta: [f64; 3],
    lorentz_inverse: f64,
    sun_to_observer: [f64; 3],
    deflection: f64,
    deflection_limit: f64,
    beta_dot_body: f64,
    sun_dot_body: f64,
    sun_dot_beta: f64,
    beta_squared: f64,
}

impl ApparentCosine {
    /// `geometric` is the dot product of the catalogue unit vector `target`
    /// with the (apparent) body direction given to `ObserverAberration::toward`.
    #[inline(always)]
    pub fn cosine(&self, target: [f64; 3], geometric: f64) -> f64 {
        let dot = |a: &[f64; 3]| target[0] * a[0] + target[1] * a[1] + target[2] * a[2];
        let (to_sun, along) = (dot(&self.sun_to_observer), dot(&self.beta));
        // Deflection: n = target + w (e - (target.e) target), e from the Sun to the observer.
        let w = self.deflection / (1.0 + to_sun).max(self.deflection_limit);
        let keep = 1.0 - w * to_sun;
        let n_dot_body = geometric * keep + w * self.sun_dot_body;
        let n_dot_beta = along * keep + w * self.sun_dot_beta;
        let n_squared = 1.0 + w * w * (1.0 - to_sun * to_sun);
        // Aberration, term for term as SOFA `ab`: p = a n + b beta, normalised.
        let a = self.lorentz_inverse - self.deflection * n_dot_beta;
        let b = 1.0 + n_dot_beta / (1.0 + self.lorentz_inverse) + self.deflection;
        (a * n_dot_body + b * self.beta_dot_body)
            / (a * a * n_squared + 2.0 * a * b * n_dot_beta + b * b * self.beta_squared).sqrt()
    }
}

/// Barycentric velocity of the Earth (km/s), one row per time: the one
/// quantity the apparent place of the Earth, Sun and Moon needs beyond the
/// geocentric states an ephemeris already holds.
///
/// It is the Sun's barycentric velocity minus the Sun's geocentric velocity
/// (`sun`, (N, 6) geocentric states). The first is a few metres per second and
/// nearly constant, so it is read from SPICE once a day across the span of
/// `times` (which may be in any order) rather than once per time.
pub fn earth_barycentric_velocities(
    times: &[DateTime<Utc>],
    sun: &Array2<f64>,
    spice_kernel: Option<&str>,
) -> Result<Array2<f64>, String> {
    use anise::prelude::Frame;

    if sun.dim() != (times.len(), 6) {
        return Err("Apparent evaluation needs one (N, 6) Sun state per time".into());
    }
    let mut out = Array2::zeros((times.len(), 3));
    let (Some(first), Some(last)) = (times.iter().min(), times.iter().max()) else {
        return Ok(out);
    };
    let almanac = planetary_almanac(spice_kernel)?;
    let barycentre = Frame::from_ephem_j2000(0);
    let span = (*last - *first).num_microseconds().unwrap_or(i64::MAX) as f64 / 1e6;
    let intervals = (span / SUN_VELOCITY_KNOT_SECONDS).ceil().max(1.0) as usize;
    let step = span / intervals as f64;
    let knots = (0..=intervals)
        .map(|k| {
            let dt = *first + chrono::Duration::microseconds((k as f64 * step * 1e6) as i64);
            let epoch = chrono_to_epoch(&dt).to_time_scale(hifitime::TimeScale::TAI);
            almanac
                .translate_geometric(Frame::from_ephem_j2000(SUN_NAIF_ID), barycentre, epoch)
                .map(|state| state.velocity_km_s)
                .map_err(|e| {
                    format!(
                        "SPICE cannot compute the Sun's barycentric velocity at {dt}: {e}. \
                         Apparent evaluation needs a planetary kernel covering the times."
                    )
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    for (i, time) in times.iter().enumerate() {
        let elapsed = (*time - *first).num_microseconds().unwrap_or(0) as f64 / 1e6;
        let x = if step > 0.0 { elapsed / step } else { 0.0 };
        let k = (x.floor() as usize).min(intervals - 1);
        let f = x - k as f64;
        for j in 0..3 {
            let sun_barycentric = knots[k][j] * (1.0 - f) + knots[k + 1][j] * f;
            out[[i, j]] = sun_barycentric - sun[[i, j + 3]];
        }
    }
    Ok(out)
}

/// Apparent places from geocentric states (GCRS axes, km and km/s, one row
/// per time) for constraint evaluation, without a SPICE query per body.
///
/// `observer` and `sun` are (N, 6); `earth_velocity` is (N, 3) barycentric
/// (`earth_barycentric_velocities`). Returns, for each of `bodies` ((N, 6)
/// geocentric states; `None` is the Earth itself), the (N, 3) observer-centred
/// apparent positions, and the correction of each row for distant targets.
///
/// The light path is solved to first order in the light time, using the body's
/// barycentric velocity at reception. The neglected acceleration term is a few
/// centimetres for the Moon and less for the Earth and Sun, far below a
/// microarcsecond; deflection and aberration are those of
/// `apparent_body_positions`.
pub fn apparent_from_states(
    observer: &Array2<f64>,
    sun: &Array2<f64>,
    earth_velocity: &Array2<f64>,
    bodies: &[Option<&Array2<f64>>],
) -> Result<(Vec<Array2<f64>>, Vec<ObserverAberration>), String> {
    let n = observer.nrows();
    if observer.ncols() != 6 || sun.dim() != (n, 6) || earth_velocity.dim() != (n, 3) {
        return Err("Apparent evaluation needs (N, 6) observer and Sun states".into());
    }
    if bodies.iter().flatten().any(|body| body.dim() != (n, 6)) {
        return Err("Apparent evaluation needs (N, 6) body states".into());
    }
    if !observer.iter().all(|x| x.is_finite()) {
        return Err("Apparent evaluation requires finite observer states".into());
    }
    let mut positions = vec![Array2::zeros((n, 3)); bodies.len()];
    let mut corrections = Vec::with_capacity(n);
    for i in 0..n {
        let beta: [f64; 3] = std::array::from_fn(|j| {
            (earth_velocity[[i, j]] + observer[[i, j + 3]]) / LIGHT_SPEED_KM_S
        });
        let beta_squared = beta.iter().map(|x| x * x).sum::<f64>();
        if beta_squared >= 1.0 {
            return Err("Observer barycentric speed must be less than the speed of light".into());
        }
        let sun_to_observer: [f64; 3] = std::array::from_fn(|j| observer[[i, j]] - sun[[i, j]]);
        let sun_distance = norm(&sun_to_observer);
        if sun_distance == 0.0 {
            return Err("Apparent coordinates are undefined at the solar centre".into());
        }
        let correction = ObserverAberration {
            beta,
            lorentz_inverse: (1.0 - beta_squared).sqrt(),
            sun_to_observer: sun_to_observer.map(|x| x / sun_distance),
            sun_distance_au: sun_distance / AU_TO_KM,
        };
        for (body, out) in bodies.iter().zip(positions.iter_mut()) {
            // Geocentric position and barycentric velocity of the body at reception.
            let (position, velocity): ([f64; 3], [f64; 3]) = match body {
                Some(states) => (
                    std::array::from_fn(|j| states[[i, j]]),
                    std::array::from_fn(|j| earth_velocity[[i, j]] + states[[i, j + 3]]),
                ),
                None => ([0.0; 3], std::array::from_fn(|j| earth_velocity[[i, j]])),
            };
            let geometric: [f64; 3] = std::array::from_fn(|j| position[j] - observer[[i, j]]);
            let mut relative = geometric;
            for _ in 0..3 {
                let light_time = norm(&relative) / LIGHT_SPEED_KM_S;
                relative = std::array::from_fn(|j| geometric[j] - velocity[j] * light_time);
            }
            let distance = norm(&relative);
            if distance == 0.0 {
                return Err("Apparent direction is undefined for a body at the observer".into());
            }
            let direction = relative.map(|x| x / distance);
            let sun_to_source: [f64; 3] = std::array::from_fn(|j| sun_to_observer[j] + relative[j]);
            let sun_source_distance = norm(&sun_to_source);
            let source_direction = if sun_source_distance > MIN_SUN_SOURCE_DISTANCE_AU * AU_TO_KM {
                sun_to_source.map(|x| x / sun_source_distance)
            } else {
                direction
            };
            let natural = ld(
                1.0,
                direction,
                source_direction,
                correction.sun_to_observer,
                correction.sun_distance_au,
                SOLAR_DEFLECTION_LIMIT,
            );
            let proper = ab(
                &natural,
                &correction.beta,
                correction.sun_distance_au,
                correction.lorentz_inverse,
            );
            for j in 0..3 {
                out[[i, j]] = proper[j] * distance;
            }
        }
        corrections.push(correction);
    }
    Ok((positions, corrections))
}

/// Only missing target coverage can be supplied by Horizons. The local
/// planetary kernel must still provide barycentric Earth and Sun states.
pub fn horizons_fallback_table(
    times: &[DateTime<Utc>],
    body: &str,
    spice_kernel: Option<&str>,
    use_horizons: bool,
) -> Result<Option<HorizonsTable>, String> {
    use anise::prelude::Frame;

    let Some(target_id) = parse_body_identifier(body).filter(|_| use_horizons) else {
        return Ok(None);
    };
    let almanac = planetary_almanac(spice_kernel)?;
    // The barycentre is the origin and has no SPK segment of its own.
    if target_id == SOLAR_SYSTEM_BARYCENTER
        || times.iter().all(|dt| {
            almanac
                .spk_summary_at_epoch(target_id, chrono_to_epoch(dt))
                .is_ok()
        })
    {
        return Ok(None);
    }
    let barycentre = Frame::from_ephem_j2000(SOLAR_SYSTEM_BARYCENTER);
    for dt in times {
        let epoch = chrono_to_epoch(dt).to_time_scale(hifitime::TimeScale::TAI);
        for (id, name) in [(EARTH_NAIF_ID, "Earth"), (SUN_NAIF_ID, "Sun")] {
            almanac
                .translate_geometric(Frame::from_ephem_j2000(id), barycentre, epoch)
                .map_err(|e| {
                    format!("SPICE cannot compute the barycentric state of {name} at {dt}: {e}")
                })?;
        }
    }
    query_horizons_table(times, target_id).map(Some)
}

/// Observer-centred apparent positions in GCRS axes (km), without velocities.
/// Uses converged reception light time, finite-distance solar deflection,
/// and relativistic aberration from the observer's barycentric velocity.
///
/// The body is read from the kernel, or with `horizons` from those samples
/// (`horizons_fallback_table`); the Earth and Sun always come from the kernel.
pub fn apparent_body_positions(
    times: &[DateTime<Utc>],
    observer: &Array2<f64>,
    body: &str,
    spice_kernel: Option<&str>,
    horizons: Option<&HorizonsTable>,
) -> Result<Array2<f64>, String> {
    use anise::prelude::Frame;

    if observer.nrows() != times.len() || observer.ncols() != 6 {
        return Err("Apparent positions require one six-component observer state per time".into());
    }
    if !observer.iter().all(|x| x.is_finite()) {
        return Err("Apparent positions require finite observer states".into());
    }
    let target_id = parse_body_identifier(body)
        .ok_or_else(|| format!("Unknown body identifier '{body}' for apparent coordinates"))?;
    let almanac = planetary_almanac(spice_kernel)?;
    let barycentre = Frame::from_ephem_j2000(0);
    let mut out = Array2::zeros((times.len(), 3));

    for (i, dt) in times.iter().enumerate() {
        // hifitime subtracts durations in the epoch's stored time scale.
        // Use continuous TAI so light time remains physical elapsed time
        // when reception and emission straddle a UTC leap second.
        let reception = chrono_to_epoch(dt).to_time_scale(hifitime::TimeScale::TAI);
        let state = |id, epoch| {
            almanac
                .translate_geometric(Frame::from_ephem_j2000(id), barycentre, epoch)
                .map_err(|e| {
                    format!(
                        "SPICE cannot compute apparent body {body} at {dt}: {e}. \
                             The kernel must cover the reception and emission times and \
                             contain the target, Earth, and Sun relative to the barycentre."
                    )
                })
        };
        let earth = state(EARTH_NAIF_ID, reception)?;
        let sun = state(SUN_NAIF_ID, reception)?;
        let observer_position: [f64; 3] =
            std::array::from_fn(|j| earth.radius_km[j] + observer[[i, j]]);
        let beta: [f64; 3] = std::array::from_fn(|j| {
            (earth.velocity_km_s[j] + observer[[i, j + 3]]) / LIGHT_SPEED_KM_S
        });
        let beta_squared = beta.iter().map(|x| x * x).sum::<f64>();
        if beta_squared >= 1.0 {
            return Err("Observer barycentric speed must be less than the speed of light".into());
        }

        let mut light_time = 0.0;
        let mut relative = [0.0; 3];
        let mut converged = false;
        for _ in 0..MAX_LIGHT_TIME_ITERATIONS {
            let emission = reception - hifitime::Duration::from_seconds(light_time);
            let target: [f64; 3] = match horizons {
                // Horizons states are geocentric: add the Earth at the same instant.
                Some(table) => {
                    let earth = state(EARTH_NAIF_ID, emission)?;
                    let geocentric = table.position(emission)?;
                    std::array::from_fn(|j| earth.radius_km[j] + geocentric[j])
                }
                None => state(target_id, emission)?.radius_km.into(),
            };
            relative = std::array::from_fn(|j| target[j] - observer_position[j]);
            let next = norm(&relative) / LIGHT_SPEED_KM_S;
            if (next - light_time).abs() < LIGHT_TIME_TOLERANCE_S {
                converged = true;
                break;
            }
            light_time = next;
        }
        if !converged {
            return Err(format!(
                "Light time failed to converge for body '{body}' at {dt}"
            ));
        }
        let distance = norm(&relative);
        // Barycentric additions/subtractions can leave a few ulps when a
        // body's own ephemeris is used as the observer. Such a residual
        // must not be normalized into an arbitrary apparent direction.
        if distance <= 4.0 * f64::EPSILON * norm(&observer_position) {
            return Err(format!(
                "Apparent direction is undefined for body '{body}' at the observer"
            ));
        }
        let direction = relative.map(|x| x / distance);
        let sun_to_observer: [f64; 3] =
            std::array::from_fn(|j| observer_position[j] - sun.radius_km[j]);
        let sun_distance = norm(&sun_to_observer);
        if sun_distance == 0.0 {
            return Err("Apparent coordinates are undefined at the solar centre".into());
        }
        let sun_direction = sun_to_observer.map(|x| x / sun_distance);
        let sun_to_source: [f64; 3] = std::array::from_fn(|j| sun_to_observer[j] + relative[j]);
        let sun_source_distance = norm(&sun_to_source);
        let source_direction = if sun_source_distance > MIN_SUN_SOURCE_DISTANCE_AU * AU_TO_KM {
            sun_to_source.map(|x| x / sun_source_distance)
        } else {
            direction
        };
        let natural = ld(
            1.0,
            direction,
            source_direction,
            sun_direction,
            sun_distance / AU_TO_KM,
            SOLAR_DEFLECTION_LIMIT,
        );
        let proper = ab(
            &natural,
            &beta,
            sun_distance / AU_TO_KM,
            (1.0 - beta_squared).sqrt(),
        );
        for j in 0..3 {
            out[[i, j]] = proper[j] * distance;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(v: [f64; 3]) -> [f64; 3] {
        let r = norm(&v);
        v.map(|x| x / r)
    }

    /// Angle (mas) subtended by the difference of two vectors at the first.
    fn offset_mas(a: [f64; 3], b: [f64; 3]) -> f64 {
        (norm(&std::array::from_fn(|j| a[j] - b[j])) / norm(&a)).to_degrees() * 3.6e6
    }

    #[test]
    #[ignore] // Needs network access and a planetary kernel
    fn horizons_apparent_places_match_the_kernel() {
        use crate::utils::celestial::calculate_body_positions_spice_result;
        use chrono::TimeZone;
        // Bodies that both the kernel and Horizons hold.
        let bodies = [("5", 5), ("4", 4), ("199", 199), ("299", 299), ("301", 301)];
        let dates = [(2024, 1, 15), (2024, 4, 10), (2025, 8, 20), (2026, 10, 5)];
        // A site on the rotating Earth and a low orbit, as geocentric states.
        let observers: [(&str, [f64; 6]); 2] = [
            ("ground", [5290.0, 0.0, 3550.0, 0.0, 0.386, 0.0]),
            ("orbit", [4000.0, -4500.0, 3300.0, 5.2, 5.4, 1.1]),
        ];
        for (body, id) in bodies {
            let (mut source, mut place, mut correction): (f64, f64, f64) = (0.0, 0.0, 0.0);
            for (year, month, day) in dates {
                let start = Utc.with_ymd_and_hms(year, month, day, 3, 17, 41).unwrap();
                let times: Vec<_> = (0..4)
                    .map(|k| start + chrono::Duration::seconds(k * 16_231))
                    .collect();
                let table = query_horizons_table(&times, id).unwrap();
                let kernel =
                    calculate_body_positions_spice_result(&times, id, EARTH_NAIF_ID, None).unwrap();
                for (_, state) in observers {
                    let observer = Array2::from_shape_fn((times.len(), 6), |(_, j)| state[j]);
                    let seen =
                        apparent_body_positions(&times, &observer, body, None, None).unwrap();
                    let seen_horizons =
                        apparent_body_positions(&times, &observer, body, None, Some(&table))
                            .unwrap();
                    for (i, time) in times.iter().enumerate() {
                        let row =
                            |a: &Array2<f64>| -> [f64; 3] { std::array::from_fn(|j| a[[i, j]]) };
                        let there = table.position(chrono_to_epoch(time)).unwrap();
                        let geometric: [f64; 3] =
                            std::array::from_fn(|j| kernel[[i, j]] - state[j]);
                        let geometric_horizons: [f64; 3] =
                            std::array::from_fn(|j| there[j] - state[j]);
                        source = source.max(offset_mas(geometric, geometric_horizons));
                        place = place.max(offset_mas(row(&seen), row(&seen_horizons)));
                        // What the correction moved the body by, on each path.
                        let moved: [f64; 3] = std::array::from_fn(|j| seen[[i, j]] - geometric[j]);
                        let moved_horizons: [f64; 3] =
                            std::array::from_fn(|j| seen_horizons[[i, j]] - geometric_horizons[j]);
                        let difference: [f64; 3] =
                            std::array::from_fn(|j| moved[j] - moved_horizons[j] + geometric[j]);
                        correction = correction.max(offset_mas(geometric, difference));
                    }
                }
            }
            println!(
                "body {body}: sources differ by {source:.5} mas, apparent places by \
                 {place:.5} mas, corrections by {correction:.6} mas"
            );
            // The corrections agree far more closely than the two ephemerides
            // do: the Moon's differ by 2 m along its orbit (1.3 mas).
            assert!(
                correction < 0.001,
                "body {body}: corrections differ by {correction} mas"
            );
            assert!(
                place < if id == 301 { 2.0 } else { 0.1 },
                "body {body}: apparent places differ by {place} mas"
            );
        }
    }

    #[test]
    fn remove_inverts_apply() {
        let beta = [0.4e-4, -0.9e-4, 0.5e-4];
        let correction = ObserverAberration {
            beta,
            lorentz_inverse: (1.0 - beta.iter().map(|x| x * x).sum::<f64>()).sqrt(),
            sun_to_observer: unit([0.3, 0.8, -0.5]),
            sun_distance_au: 1.01,
        };
        let sunward = correction.sun_to_observer.map(|x| -x);
        // Over the sphere, and half a degree from the Sun where deflection peaks.
        let mut directions: Vec<[f64; 3]> = (0..200)
            .map(|k| {
                let z = -1.0 + 2.0 * (k as f64 + 0.5) / 200.0;
                let phi = k as f64 * 2.399_963_229_728_653;
                let r = (1.0 - z * z).sqrt();
                [r * phi.cos(), r * phi.sin(), z]
            })
            .collect();
        directions.push(unit([sunward[0] + 0.009, sunward[1], sunward[2]]));
        for catalogue in directions {
            let proper = correction.apply(catalogue);
            let moved = norm(&std::array::from_fn(|k| proper[k] - catalogue[k]));
            assert!(moved < 3e-4);
            let back = correction.remove(proper);
            let error = norm(&std::array::from_fn(|k| back[k] - catalogue[k]));
            assert!(error < 1e-14, "{error:e} rad after removing {moved:e} rad");
        }
        let (ra, dec) = correction.apply_radec_deg(123.4, -56.7);
        let (ra, dec) = correction.remove_radec_deg(ra, dec);
        assert!((ra - 123.4).abs() < 1e-11 && (dec + 56.7).abs() < 1e-11);
    }

    #[test]
    fn apparent_cosine_matches_corrected_dot_product() {
        // An observer at 1 au moving at 33 km/s: the Earth plus a fast spacecraft.
        let beta = [0.4e-4, -0.9e-4, 0.5e-4];
        let correction = ObserverAberration {
            beta,
            lorentz_inverse: (1.0 - beta.iter().map(|x| x * x).sum::<f64>()).sqrt(),
            sun_to_observer: unit([0.3, 0.8, -0.5]),
            sun_distance_au: 1.01,
        };
        // A deterministic spread of targets and bodies over the sphere, including
        // targets within a degree of the Sun, where the deflection is largest.
        let direction = |k: usize| {
            let z = -1.0 + 2.0 * (k as f64 + 0.5) / 400.0;
            let phi = k as f64 * 2.399_963_229_728_653;
            let r = (1.0 - z * z).sqrt();
            [r * phi.cos(), r * phi.sin(), z]
        };
        let sunward = correction.sun_to_observer.map(|x| -x);
        let mut worst: f64 = 0.0;
        for b in (0..400).step_by(37) {
            let body = direction(b);
            let apparent = correction.toward(body);
            let near_sun = (0..20).map(|k| {
                let d = direction(k * 20);
                unit(std::array::from_fn(|j| sunward[j] + 0.01 * d[j]))
            });
            for target in (0..400).map(direction).chain(near_sun) {
                let proper = correction.apply(target);
                let expected: f64 = (0..3).map(|j| proper[j] * body[j]).sum();
                let geometric: f64 = (0..3).map(|j| target[j] * body[j]).sum();
                worst = worst.max((apparent.cosine(target, geometric) - expected).abs());
            }
        }
        // 1e-12 in the cosine is under a microarcsecond away from 0 and 180 degrees.
        assert!(worst < 1e-12, "worst cosine difference {worst:e}");
    }
}
