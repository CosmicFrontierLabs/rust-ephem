"""
Test suite for MoonAltitudeConstraint.
"""

from datetime import datetime, timezone

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import ValidationError

import rust_ephem
from rust_ephem import Constraint
from rust_ephem.constraints import DaytimeConstraint, MoonAltitudeConstraint

LATITUDE, LONGITUDE, HEIGHT = 34.0, -118.0, 100.0


@pytest.fixture
def day_ephemeris(ensure_planetary_data: None) -> rust_ephem.GroundEphemeris:
    """One day at a ground site, long enough to hold a moonrise and a moonset."""
    return rust_ephem.GroundEphemeris(
        latitude=LATITUDE,
        longitude=LONGITUDE,
        height=HEIGHT,
        begin=datetime(2024, 1, 1, tzinfo=timezone.utc),
        end=datetime(2024, 1, 2, tzinfo=timezone.utc),
        step_size=600,
    )


@pytest.fixture
def moon_altitude(
    day_ephemeris: rust_ephem.GroundEphemeris,
) -> npt.NDArray[np.float64]:
    """Moon altitude in degrees at each time, from astropy without refraction."""
    from astropy import units as u  # type: ignore[import-untyped]
    from astropy.coordinates import (  # type: ignore[import-untyped]
        AltAz,
        EarthLocation,
        get_body,
    )
    from astropy.time import Time  # type: ignore[import-untyped]

    times = Time(day_ephemeris.timestamp)
    site = EarthLocation(
        lat=LATITUDE * u.deg, lon=LONGITUDE * u.deg, height=HEIGHT * u.m
    )
    moon = get_body("moon", times, site).transform_to(
        AltAz(obstime=times, location=site)
    )
    return np.asarray(moon.alt.deg, dtype=np.float64)


class TestConfiguration:
    def test_bounds_are_stored(self) -> None:
        constraint = MoonAltitudeConstraint(min_altitude=-5.0, max_altitude=30.0)
        assert constraint.type == "moon_altitude"
        assert constraint.min_altitude == -5.0
        assert constraint.max_altitude == 30.0

    def test_a_bound_is_required(self) -> None:
        with pytest.raises(ValidationError, match="at least one"):
            MoonAltitudeConstraint()
        with pytest.raises(ValueError, match="at least one"):
            Constraint.moon_altitude()
        with pytest.raises(ValueError, match="at least one"):
            Constraint.from_json('{"type": "moon_altitude"}')

    def test_bounds_outside_range_are_rejected(self) -> None:
        with pytest.raises(ValidationError):
            MoonAltitudeConstraint(max_altitude=91.0)
        with pytest.raises(ValidationError):
            MoonAltitudeConstraint(min_altitude=-91.0)
        with pytest.raises(ValueError, match="between -90 and 90"):
            Constraint.moon_altitude(max_altitude=91.0)

    def test_max_below_min_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="max_altitude must be >="):
            MoonAltitudeConstraint(min_altitude=10.0, max_altitude=5.0)
        with pytest.raises(ValueError, match="max_altitude must be >="):
            Constraint.moon_altitude(min_altitude=10.0, max_altitude=5.0)

    def test_json_round_trip(self) -> None:
        constraint = MoonAltitudeConstraint(max_altitude=0.0)
        restored = MoonAltitudeConstraint.model_validate_json(
            constraint.model_dump_json()
        )
        assert restored == constraint
        native = Constraint.from_json(constraint.model_dump_json())
        assert Constraint.from_json(native.to_json()).to_json() == native.to_json()


class TestEvaluation:
    def test_reported_altitude_matches_astropy(
        self,
        day_ephemeris: rust_ephem.GroundEphemeris,
        moon_altitude: npt.NDArray[np.float64],
    ) -> None:
        result = MoonAltitudeConstraint(max_altitude=0.0).evaluate(
            day_ephemeris, 0.0, 0.0
        )
        (key,) = result.constraint_values
        assert key.endswith("moon_altitude_deg")
        reported = np.asarray(result.constraint_values[key])
        assert np.max(np.abs(reported - moon_altitude)) < 0.05

    def test_max_altitude_is_violated_while_the_moon_is_up(
        self,
        day_ephemeris: rust_ephem.GroundEphemeris,
        moon_altitude: npt.NDArray[np.float64],
    ) -> None:
        # The day holds both states, and samples within 0.1 degrees of the
        # bound are left out so the comparison does not depend on the small
        # difference between the two altitude calculations.
        assert np.any(moon_altitude > 1.0) and np.any(moon_altitude < -1.0)
        clear_of_bound = np.abs(moon_altitude) > 0.1
        result = MoonAltitudeConstraint(max_altitude=0.0).evaluate(
            day_ephemeris, 0.0, 0.0
        )
        violated = np.asarray(result.constraint_array, dtype=bool)
        assert np.array_equal(
            violated[clear_of_bound], (moon_altitude > 0.0)[clear_of_bound]
        )

    def test_min_altitude_is_violated_while_the_moon_is_low(
        self,
        day_ephemeris: rust_ephem.GroundEphemeris,
        moon_altitude: npt.NDArray[np.float64],
    ) -> None:
        clear_of_bound = np.abs(moon_altitude - 10.0) > 0.1
        result = MoonAltitudeConstraint(min_altitude=10.0).evaluate(
            day_ephemeris, 0.0, 0.0
        )
        violated = np.asarray(result.constraint_array, dtype=bool)
        assert np.any(violated) and not np.all(violated)
        assert np.array_equal(
            violated[clear_of_bound], (moon_altitude < 10.0)[clear_of_bound]
        )

    def test_batch_is_the_same_for_every_target(
        self, day_ephemeris: rust_ephem.GroundEphemeris
    ) -> None:
        constraint = MoonAltitudeConstraint(max_altitude=0.0)
        single = np.asarray(
            constraint.evaluate(day_ephemeris, 10.0, 20.0).constraint_array, dtype=bool
        )
        batch = constraint.in_constraint_batch(
            day_ephemeris, [10.0, 200.0, 310.0], [20.0, -45.0, 80.0]
        )
        assert batch.shape == (3, len(single))
        assert np.array_equal(batch, np.tile(single, (3, 1)))

    def test_selected_times_match_the_full_evaluation(
        self, day_ephemeris: rust_ephem.GroundEphemeris
    ) -> None:
        constraint = MoonAltitudeConstraint(max_altitude=0.0)
        full = np.asarray(
            constraint.evaluate(day_ephemeris, 0.0, 0.0).constraint_array, dtype=bool
        )
        indices = [0, 30, 60, 90, 120]
        subset = constraint.evaluate(day_ephemeris, 0.0, 0.0, indices=indices)
        assert np.array_equal(
            np.asarray(subset.constraint_array, dtype=bool), full[indices]
        )

    def test_native_constraint_matches_the_model(
        self, day_ephemeris: rust_ephem.GroundEphemeris
    ) -> None:
        model = MoonAltitudeConstraint(min_altitude=-5.0, max_altitude=30.0)
        native = Constraint.moon_altitude(min_altitude=-5.0, max_altitude=30.0)
        assert np.array_equal(
            model.in_constraint_batch(day_ephemeris, [0.0], [0.0]),
            native.in_constraint_batch(day_ephemeris, [0.0], [0.0]),
        )

    def test_combines_with_other_constraints(
        self, day_ephemeris: rust_ephem.GroundEphemeris
    ) -> None:
        moon = MoonAltitudeConstraint(max_altitude=0.0)
        daytime = DaytimeConstraint(twilight="astronomical")
        combined = (moon | daytime).in_constraint_batch(day_ephemeris, [0.0], [0.0])
        expected = moon.in_constraint_batch(
            day_ephemeris, [0.0], [0.0]
        ) | daytime.in_constraint_batch(day_ephemeris, [0.0], [0.0])
        assert np.array_equal(combined, expected)
