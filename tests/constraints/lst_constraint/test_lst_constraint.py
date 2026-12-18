"""
Test suite for LSTConstraint.
"""

import json
from datetime import datetime, timezone

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import ValidationError

import rust_ephem
from rust_ephem import Constraint, LSTConstraint, SunConstraint
from rust_ephem.constraints import CombinedConstraintConfig

# Meeus, "Astronomical Algorithms", example 12.a: at 1987 April 10, 0h UT the
# apparent sidereal time at Greenwich is 13h 10m 46.1351s.
MEEUS_TIME = datetime(1987, 4, 10, 0, 0, 0, tzinfo=timezone.utc)
MEEUS_GAST_HOURS = 13.0 + 10.0 / 60.0 + 46.1351 / 3600.0
# UT1 and UTC differ by under 0.9 s, which bounds the comparison.
ONE_SECOND_IN_HOURS = 1.0 / 3600.0


def _site(
    longitude: float,
    begin: datetime,
    end: datetime,
    step_size: int = 600,
) -> rust_ephem.GroundEphemeris:
    return rust_ephem.GroundEphemeris(
        latitude=34.0,
        longitude=longitude,
        height=100.0,
        begin=begin,
        end=end,
        step_size=step_size,
    )


@pytest.fixture
def sidereal_day_site(ensure_planetary_data: None) -> rust_ephem.GroundEphemeris:
    """A site sampled every 2 minutes over a little more than a sidereal day."""
    return _site(
        -118.0,
        datetime(2024, 3, 20, 3, 0, 0, tzinfo=timezone.utc),
        datetime(2024, 3, 21, 4, 0, 0, tzinfo=timezone.utc),
        step_size=120,
    )


def _lst_hours(
    ephemeris: rust_ephem.GroundEphemeris,
) -> npt.NDArray[np.float64]:
    result = LSTConstraint(start_hours=0.0, end_hours=24.0).evaluate(
        ephemeris, target_ra=0.0, target_dec=0.0
    )
    return np.asarray(result.constraint_values["lst_hours"], dtype=np.float64)


class TestLSTConstraintModel:
    def test_creation(self) -> None:
        constraint = LSTConstraint(start_hours=22.0, end_hours=2.0)
        assert constraint.type == "lst"
        assert constraint.start_hours == 22.0
        assert constraint.end_hours == 2.0

    @pytest.mark.parametrize(
        ("start", "end"),
        [(-0.1, 2.0), (2.0, 24.1), (25.0, 2.0), (float("nan"), 2.0)],
    )
    def test_rejects_out_of_range(self, start: float, end: float) -> None:
        with pytest.raises(ValidationError):
            LSTConstraint(start_hours=start, end_hours=end)

    @pytest.mark.parametrize(
        ("start", "end"), [(5.0, 5.0), (0.0, 0.0), (24.0, 24.0), (24.0, 0.0)]
    )
    def test_rejects_equal_endpoints(self, start: float, end: float) -> None:
        with pytest.raises(ValidationError, match="zero width"):
            LSTConstraint(start_hours=start, end_hours=end)
        with pytest.raises(ValueError, match="zero width"):
            Constraint.lst(start, end)
        with pytest.raises(ValueError, match="zero width"):
            Constraint.from_json(
                json.dumps({"type": "lst", "start_hours": start, "end_hours": end})
            )

    def test_accepts_whole_day(self) -> None:
        constraint = LSTConstraint(start_hours=0.0, end_hours=24.0)
        assert (constraint.start_hours, constraint.end_hours) == (0.0, 24.0)

    def test_model_json_round_trip(self) -> None:
        constraint = LSTConstraint(start_hours=22.0, end_hours=2.0)
        payload = json.loads(constraint.model_dump_json())
        assert payload == {
            "status": "required",
            "type": "lst",
            "start_hours": 22.0,
            "end_hours": 2.0,
        }
        restored = CombinedConstraintConfig.validate_json(constraint.model_dump_json())
        assert isinstance(restored, LSTConstraint)
        assert restored == constraint

    def test_native_json_round_trip(self) -> None:
        native = Constraint.from_json(
            '{"type": "lst", "start_hours": 22.0, "end_hours": 2.0}'
        )
        payload = json.loads(native.to_json())
        assert payload == {"type": "lst", "start_hours": 22.0, "end_hours": 2.0}
        assert json.loads(Constraint.lst(22.0, 2.0).to_json()) == payload

    def test_native_rejects_out_of_range(self) -> None:
        with pytest.raises(ValueError, match="start_hours"):
            Constraint.lst(-1.0, 2.0)
        with pytest.raises(ValueError, match="end_hours"):
            Constraint.from_json('{"type": "lst", "start_hours": 1.0, "end_hours": 30}')

    def test_composes_with_other_constraints(self) -> None:
        combined = LSTConstraint(start_hours=22.0, end_hours=2.0) | SunConstraint(
            min_angle=45.0
        )
        restored = CombinedConstraintConfig.validate_json(combined.model_dump_json())
        assert restored == combined


class TestLSTConversion:
    """The conversion from time and longitude to local sidereal time."""

    def test_known_lst_at_greenwich(self, ensure_planetary_data: None) -> None:
        site = _site(
            0.0, MEEUS_TIME, datetime(1987, 4, 10, 1, 0, 0, tzinfo=timezone.utc)
        )
        lst = _lst_hours(site)
        assert lst[0] == pytest.approx(MEEUS_GAST_HOURS, abs=ONE_SECOND_IN_HOURS)

    @pytest.mark.parametrize(
        ("longitude", "expected_hours"),
        [
            # 75 degrees west is 5 sidereal hours behind Greenwich.
            (-75.0, MEEUS_GAST_HOURS - 5.0),
            # 120 degrees east is 8 sidereal hours ahead.
            (120.0, MEEUS_GAST_HOURS + 8.0),
            # 165 degrees east is 11 hours ahead, which wraps past 24 h.
            (165.0, MEEUS_GAST_HOURS + 11.0 - 24.0),
        ],
    )
    def test_known_lst_with_east_positive_longitude(
        self, ensure_planetary_data: None, longitude: float, expected_hours: float
    ) -> None:
        site = _site(
            longitude, MEEUS_TIME, datetime(1987, 4, 10, 1, 0, 0, tzinfo=timezone.utc)
        )
        lst = _lst_hours(site)
        assert lst[0] == pytest.approx(expected_hours, abs=ONE_SECOND_IN_HOURS)

    def test_window_around_known_lst(self, ensure_planetary_data: None) -> None:
        """A narrow window either side of the known LST decides the result."""
        site = _site(
            0.0, MEEUS_TIME, datetime(1987, 4, 10, 1, 0, 0, tzinfo=timezone.utc)
        )
        containing = LSTConstraint(start_hours=13.1, end_hours=13.3)
        before = LSTConstraint(start_hours=12.9, end_hours=13.1)
        after = LSTConstraint(start_hours=13.3, end_hours=13.5)
        assert containing.evaluate(site, 0.0, 0.0, indices=[0]).all_satisfied
        assert not before.evaluate(site, 0.0, 0.0, indices=[0]).all_satisfied
        assert not after.evaluate(site, 0.0, 0.0, indices=[0]).all_satisfied

    @pytest.mark.requires_astropy
    def test_matches_astropy_apparent_sidereal_time(
        self, sidereal_day_site: rust_ephem.GroundEphemeris
    ) -> None:
        import astropy.units as u  # type: ignore[import-untyped]
        from astropy.time import Time  # type: ignore[import-untyped]

        lst = _lst_hours(sidereal_day_site)
        reference = (
            Time(list(sidereal_day_site.timestamp), scale="utc")
            .sidereal_time("apparent", longitude=-118.0 * u.deg)
            .hour
        )
        difference = (lst - reference + 12.0) % 24.0 - 12.0
        assert np.abs(difference).max() < 0.1 * ONE_SECOND_IN_HOURS

    def test_lst_stays_in_range_and_advances(
        self, sidereal_day_site: rust_ephem.GroundEphemeris
    ) -> None:
        lst = _lst_hours(sidereal_day_site)
        assert lst.min() >= 0.0 and lst.max() < 24.0
        # 120 s of UTC is 120.3286 s of sidereal time.
        step = np.diff(lst) % 24.0
        np.testing.assert_allclose(step * 3600.0, 120.0 * 1.00273790935, atol=1e-3)


class TestLSTInterval:
    """The interval comparison, using each sample's own LST as an endpoint."""

    def test_ordinary_interval(
        self, sidereal_day_site: rust_ephem.GroundEphemeris
    ) -> None:
        lst = _lst_hours(sidereal_day_site)
        result = LSTConstraint(start_hours=2.0, end_hours=6.0).evaluate(
            sidereal_day_site, target_ra=0.0, target_dec=0.0
        )
        violated = np.asarray(result.constraint_array, dtype=bool)
        np.testing.assert_array_equal(violated, ~((lst >= 2.0) & (lst <= 6.0)))
        assert violated.any() and (~violated).any()

    def test_wraparound_interval(
        self, sidereal_day_site: rust_ephem.GroundEphemeris
    ) -> None:
        """22 h to 2 h admits 23 h, 0 h and 1 h and excludes 12 h."""
        lst = _lst_hours(sidereal_day_site)
        result = LSTConstraint(start_hours=22.0, end_hours=2.0).evaluate(
            sidereal_day_site, target_ra=0.0, target_dec=0.0
        )
        violated = np.asarray(result.constraint_array, dtype=bool)
        np.testing.assert_array_equal(violated, ~((lst >= 22.0) | (lst <= 2.0)))

        def nearest(hours: float) -> int:
            return int(np.argmin(np.abs((lst - hours + 12.0) % 24.0 - 12.0)))

        for admitted in (23.0, 0.0, 1.0):
            assert not violated[nearest(admitted)]
        assert violated[nearest(12.0)]

        # The window is four sidereal hours of a 24-hour turn.
        one_day = slice(0, round(86164.0905 / 120.0))
        assert (~violated[one_day]).mean() == pytest.approx(4.0 / 24.0, abs=0.01)

    @pytest.mark.parametrize("wraps", [False, True])
    def test_boundaries_are_inclusive(
        self, sidereal_day_site: rust_ephem.GroundEphemeris, wraps: bool
    ) -> None:
        """A sample exactly on either endpoint passes; a hair beyond fails."""
        lst = _lst_hours(sidereal_day_site)
        if wraps:
            # Start late and end early, so the window crosses 0 h.
            start_index = int(np.argmin(np.abs(lst - 22.0)))
            end_index = int(np.argmin(np.abs(lst - 2.0)))
        else:
            start_index = int(np.argmin(np.abs(lst - 2.0)))
            end_index = int(np.argmin(np.abs(lst - 6.0)))
        start, end = float(lst[start_index]), float(lst[end_index])
        assert (start > end) == wraps

        def violated(start_hours: float, end_hours: float, index: int) -> bool:
            result = LSTConstraint(
                start_hours=start_hours, end_hours=end_hours
            ).evaluate(sidereal_day_site, 0.0, 0.0, indices=[index])
            return bool(result.constraint_array[0])

        # On the endpoints.
        assert not violated(start, end, start_index)
        assert not violated(start, end, end_index)
        # The window starts just after the start sample, or ends just before
        # the end sample.
        assert violated(float(np.nextafter(start, np.inf)), end, start_index)
        assert violated(start, float(np.nextafter(end, -np.inf)), end_index)

    def test_whole_day_is_never_violated(
        self, sidereal_day_site: rust_ephem.GroundEphemeris
    ) -> None:
        result = LSTConstraint(start_hours=0.0, end_hours=24.0).evaluate(
            sidereal_day_site, target_ra=0.0, target_dec=0.0
        )
        assert result.all_satisfied
        assert result.violations == []

    def test_twenty_four_is_zero(
        self, sidereal_day_site: rust_ephem.GroundEphemeris
    ) -> None:
        def mask(start: float, end: float) -> npt.NDArray[np.bool_]:
            return LSTConstraint(start_hours=start, end_hours=end).in_constraint_batch(
                sidereal_day_site, [0.0], [0.0]
            )

        np.testing.assert_array_equal(mask(22.0, 24.0), mask(22.0, 0.0))
        np.testing.assert_array_equal(mask(24.0, 2.0), mask(0.0, 2.0))

    def test_independent_of_target(
        self, sidereal_day_site: rust_ephem.GroundEphemeris
    ) -> None:
        constraint = LSTConstraint(start_hours=22.0, end_hours=2.0)
        batch = constraint.in_constraint_batch(
            sidereal_day_site, [0.0, 123.0, 301.5], [0.0, -45.0, 88.0]
        )
        single = constraint.evaluate(sidereal_day_site, 10.0, 20.0)
        for row in batch:
            np.testing.assert_array_equal(row, single.constraint_array)

    def test_depends_on_longitude(self, ensure_planetary_data: None) -> None:
        """Sites 90 degrees apart see the window six sidereal hours apart."""
        begin = datetime(2024, 3, 20, 3, 0, 0, tzinfo=timezone.utc)
        end = datetime(2024, 3, 21, 4, 0, 0, tzinfo=timezone.utc)
        west = _lst_hours(_site(-118.0, begin, end))
        east = _lst_hours(_site(-28.0, begin, end))
        np.testing.assert_allclose((east - west) % 24.0, 6.0, atol=1e-6)

    def test_violation_intervals_agree_with_mask(
        self, sidereal_day_site: rust_ephem.GroundEphemeris
    ) -> None:
        constraint = LSTConstraint(start_hours=22.0, end_hours=2.0)
        result = constraint.evaluate(sidereal_day_site, 0.0, 0.0)
        mask = np.asarray(result.constraint_array, dtype=bool)
        from_intervals = np.array(
            [
                any(v.start_time <= t <= v.end_time for v in result.violations)
                for t in result.timestamps
            ]
        )
        np.testing.assert_array_equal(from_intervals, mask)

    def test_native_matches_model(
        self, sidereal_day_site: rust_ephem.GroundEphemeris
    ) -> None:
        model = LSTConstraint(start_hours=22.0, end_hours=2.0).in_constraint_batch(
            sidereal_day_site, [0.0], [0.0]
        )
        native = Constraint.lst(22.0, 2.0).in_constraint_batch(
            sidereal_day_site, [0.0], [0.0]
        )
        np.testing.assert_array_equal(native, model)

    def test_combined_with_target_constraint(
        self, sidereal_day_site: rust_ephem.GroundEphemeris
    ) -> None:
        window = LSTConstraint(start_hours=22.0, end_hours=2.0)
        sun = SunConstraint(min_angle=45.0)
        ras, decs = [0.0, 180.0], [0.0, 30.0]
        combined = (window | sun).in_constraint_batch(sidereal_day_site, ras, decs)
        expected = window.in_constraint_batch(
            sidereal_day_site, ras, decs
        ) | sun.in_constraint_batch(sidereal_day_site, ras, decs)
        np.testing.assert_array_equal(combined, expected)
