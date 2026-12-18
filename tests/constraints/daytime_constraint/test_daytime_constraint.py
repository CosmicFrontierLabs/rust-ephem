"""
Test suite for DaytimeConstraint.
"""

import json
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import ValidationError

import rust_ephem as rust_ephem_runtime
from rust_ephem import Constraint
from rust_ephem.constraints import CombinedConstraintConfig, DaytimeConstraint

if TYPE_CHECKING:
    import rust_ephem


class TestDaytimeConstraint:
    """Test DaytimeConstraint functionality."""

    def test_daytime_constraint_creation_default(self) -> None:
        """Test creating daytime constraint with default."""
        constraint = DaytimeConstraint()
        assert constraint.twilight == "civil"

    def test_daytime_constraint_creation_nautical(self) -> None:
        """Test creating daytime constraint with nautical."""
        constraint = DaytimeConstraint(twilight="nautical")
        assert constraint.twilight == "nautical"

    def test_daytime_constraint_creation_astronomical(self) -> None:
        """Test creating daytime constraint with astronomical."""
        constraint = DaytimeConstraint(twilight="astronomical")
        assert constraint.twilight == "astronomical"

    def test_daytime_constraint_creation_none(self) -> None:
        """Test creating daytime constraint with none."""
        constraint = DaytimeConstraint(twilight="none")
        assert constraint.twilight == "none"

    def test_daytime_constraint_validation_civil(self) -> None:
        """Test daytime constraint parameter validation with civil."""
        DaytimeConstraint(twilight="civil")

    def test_daytime_constraint_validation_nautical(self) -> None:
        """Test daytime constraint parameter validation with nautical."""
        DaytimeConstraint(twilight="nautical")

    def test_daytime_constraint_validation_astronomical(self) -> None:
        """Test daytime constraint parameter validation with astronomical."""
        DaytimeConstraint(twilight="astronomical")

    def test_daytime_constraint_validation_none(self) -> None:
        """Test daytime constraint parameter validation with none."""
        DaytimeConstraint(twilight="none")

    def test_daytime_constraint_validation_invalid(self) -> None:
        """Test daytime constraint parameter validation with invalid."""
        with pytest.raises(ValueError):
            DaytimeConstraint(twilight="invalid")  # type: ignore[arg-type]

    def test_daytime_constraint_evaluation_type(
        self, ground_ephemeris: "rust_ephem.GroundEphemeris"
    ) -> None:
        """Test daytime constraint evaluation returns bool."""
        constraint = DaytimeConstraint()
        daytime_result = constraint.evaluate(
            ground_ephemeris, target_ra=0.0, target_dec=0.0
        )
        assert isinstance(daytime_result.all_satisfied, bool)

    def test_daytime_constraint_batch_shape(
        self, ground_ephemeris: "rust_ephem.GroundEphemeris"
    ) -> None:
        """Test batch daytime constraint evaluation shape."""
        constraint = DaytimeConstraint()
        target_ras = [0.0, 120.0, 240.0]
        target_decs = [0.0, 0.0, 0.0]
        result = constraint.in_constraint_batch(
            ground_ephemeris, target_ras, target_decs
        )
        assert result.shape == (3, len(ground_ephemeris.timestamp))

    def test_daytime_constraint_batch_dtype(
        self, ground_ephemeris: "rust_ephem.GroundEphemeris"
    ) -> None:
        """Test batch daytime constraint evaluation dtype."""
        constraint = DaytimeConstraint()
        target_ras = [0.0, 120.0, 240.0]
        target_decs = [0.0, 0.0, 0.0]
        result = constraint.in_constraint_batch(
            ground_ephemeris, target_ras, target_decs
        )
        assert result.dtype == bool

    def test_daytime_batch_matches_single(
        self, ground_ephemeris: "rust_ephem.GroundEphemeris"
    ) -> None:
        """Test that batch constraint evaluation matches single-target evaluations."""
        constraint = DaytimeConstraint(twilight="civil")

        # Test with multiple targets
        target_ras = [0.0, 60.0, 120.0, 180.0, 300.0]
        target_decs = [0.0, 45.0, -45.0, 90.0, -30.0]

        # Get batch results
        batch_result = constraint.in_constraint_batch(
            ground_ephemeris, target_ras, target_decs
        )

        # Verify shape
        assert batch_result.shape == (len(target_ras), len(ground_ephemeris.timestamp))

        # Compare each row with single evaluation
        for i in range(len(target_ras)):
            single_result = constraint.evaluate(
                ground_ephemeris, target_ras[i], target_decs[i]
            )

            # Single result's constraint_array should match batch row
            np.testing.assert_array_equal(
                batch_result[i, :],
                single_result.constraint_array,
                err_msg=f"Batch result row {i} doesn't match single evaluation for "
                f"target (RA={target_ras[i]}, Dec={target_decs[i]})",
            )


@pytest.fixture
def full_day_ephemeris(ensure_planetary_data: None) -> "rust_ephem.GroundEphemeris":
    """A mid-latitude site over 24 hours, so it holds a dusk and a dawn."""
    return rust_ephem_runtime.GroundEphemeris(
        latitude=34.0,
        longitude=-118.0,
        height=100.0,
        begin=datetime(2024, 3, 20, tzinfo=timezone.utc),
        end=datetime(2024, 3, 21, tzinfo=timezone.utc),
        step_size=120,
    )


def _sun_altitudes(
    ephemeris: "rust_ephem.GroundEphemeris",
) -> npt.NDArray[np.float64]:
    result = DaytimeConstraint().evaluate(ephemeris, target_ra=0.0, target_dec=0.0)
    return np.asarray(result.constraint_values["sun_altitude_deg"], dtype=np.float64)


class TestDaytimeSolarAltitudeThreshold:
    """A numeric maximum solar altitude in place of a twilight preset."""

    def test_default_has_no_threshold(self) -> None:
        constraint = DaytimeConstraint()
        assert constraint.max_sun_altitude is None
        assert constraint.twilight == "civil"

    @pytest.mark.parametrize("threshold", [-90.0, -18.0, -10.0, 0.0, 5.5, 90.0])
    def test_model_accepts_valid_range(self, threshold: float) -> None:
        assert (
            DaytimeConstraint(max_sun_altitude=threshold).max_sun_altitude == threshold
        )

    @pytest.mark.parametrize(
        "threshold", [-90.5, 90.5, float("nan"), float("inf"), float("-inf")]
    )
    def test_model_rejects_out_of_range(self, threshold: float) -> None:
        with pytest.raises(ValidationError):
            DaytimeConstraint(max_sun_altitude=threshold)

    @pytest.mark.parametrize("threshold", [-90.5, 90.5])
    def test_native_rejects_out_of_range(self, threshold: float) -> None:
        with pytest.raises(ValueError, match="max_sun_altitude"):
            Constraint.daytime(max_sun_altitude=threshold)
        with pytest.raises(ValueError, match="max_sun_altitude"):
            Constraint.from_json(
                json.dumps({"type": "daytime", "max_sun_altitude": threshold})
            )

    def test_model_json_round_trip(self) -> None:
        constraint = DaytimeConstraint(max_sun_altitude=-10.0)
        payload = json.loads(constraint.model_dump_json())
        assert payload == {
            "status": "required",
            "type": "daytime",
            "twilight": "civil",
            "max_sun_altitude": -10.0,
        }
        restored = CombinedConstraintConfig.validate_json(constraint.model_dump_json())
        assert restored == constraint

    def test_model_json_round_trip_with_preset(self) -> None:
        constraint = DaytimeConstraint(twilight="nautical", max_sun_altitude=-10.0)
        restored = CombinedConstraintConfig.validate_json(constraint.model_dump_json())
        assert isinstance(restored, DaytimeConstraint)
        assert restored.twilight == "nautical"
        assert restored.max_sun_altitude == -10.0

    def test_model_reads_payload_without_threshold(self) -> None:
        restored = CombinedConstraintConfig.validate_json(
            '{"type": "daytime", "twilight": "nautical"}'
        )
        assert isinstance(restored, DaytimeConstraint)
        assert restored.max_sun_altitude is None

    def test_native_json_round_trip(self) -> None:
        native = Constraint.from_json('{"type": "daytime", "max_sun_altitude": -10.0}')
        payload = json.loads(native.to_json())
        assert payload["max_sun_altitude"] == -10.0
        again = Constraint.from_json(native.to_json())
        assert json.loads(again.to_json()) == payload

    def test_native_constructor_json(self) -> None:
        assert json.loads(Constraint.daytime(max_sun_altitude=-10.0).to_json()) == {
            "type": "daytime",
            "twilight": "civil",
            "max_sun_altitude": -10.0,
        }
        assert json.loads(Constraint.daytime("nautical").to_json()) == {
            "type": "daytime",
            "twilight": "nautical",
        }

    def test_toml_round_trip(self) -> None:
        from rust_ephem.constraint_toml import parse_constraint_toml

        constraint = DaytimeConstraint(max_sun_altitude=-10.0)
        assert parse_constraint_toml(constraint.to_toml()) == constraint

    def test_threshold_matches_sun_altitude(
        self, full_day_ephemeris: "rust_ephem.GroundEphemeris"
    ) -> None:
        """Violated exactly where the Sun is above -10 degrees."""
        altitudes = _sun_altitudes(full_day_ephemeris)
        assert altitudes.min() < -11.0 and altitudes.max() > -9.0
        result = DaytimeConstraint(max_sun_altitude=-10.0).evaluate(
            full_day_ephemeris, target_ra=0.0, target_dec=0.0
        )
        violated = np.asarray(result.constraint_array, dtype=bool)
        np.testing.assert_array_equal(violated, altitudes > -10.0)
        assert not violated[altitudes <= -11.0].any()
        assert violated[altitudes >= -9.0].all()

    def test_equality_at_threshold_passes(
        self, full_day_ephemeris: "rust_ephem.GroundEphemeris"
    ) -> None:
        """A Sun exactly at the threshold is allowed; a hair above is not."""
        altitudes = _sun_altitudes(full_day_ephemeris)
        # A sample in twilight whose altitude is a valid threshold.
        sample = int(np.argmin(np.abs(altitudes + 10.0)))
        exact = float(altitudes[sample])
        just_below = float(np.nextafter(exact, -np.inf))

        at_threshold = DaytimeConstraint(max_sun_altitude=exact).evaluate(
            full_day_ephemeris, 0.0, 0.0, indices=[sample]
        )
        assert at_threshold.all_satisfied
        assert not at_threshold.constraint_array[0]

        above_threshold = DaytimeConstraint(max_sun_altitude=just_below).evaluate(
            full_day_ephemeris, 0.0, 0.0, indices=[sample]
        )
        assert not above_threshold.all_satisfied
        assert above_threshold.constraint_array[0]

        batch = DaytimeConstraint(max_sun_altitude=exact).in_constraint_batch(
            full_day_ephemeris, [0.0], [0.0]
        )
        assert not batch[0, sample]

    def test_crossings_in_both_directions(
        self, full_day_ephemeris: "rust_ephem.GroundEphemeris"
    ) -> None:
        """Dusk ends a violation and dawn starts one, at the same altitude."""
        altitudes = _sun_altitudes(full_day_ephemeris)
        result = DaytimeConstraint(max_sun_altitude=-10.0).evaluate(
            full_day_ephemeris, target_ra=0.0, target_dec=0.0
        )
        violated = np.asarray(result.constraint_array, dtype=bool)
        change = np.diff(violated.astype(np.int8))
        dusk = np.flatnonzero(change == -1)
        dawn = np.flatnonzero(change == 1)
        assert len(dusk) == 1 and len(dawn) == 1

        # Dusk: the Sun sets through the threshold.
        assert altitudes[dusk[0]] > -10.0 >= altitudes[dusk[0] + 1]
        # Dawn: the Sun rises through the threshold.
        assert altitudes[dawn[0]] <= -10.0 < altitudes[dawn[0] + 1]

    def test_violation_intervals_agree_with_mask(
        self, full_day_ephemeris: "rust_ephem.GroundEphemeris"
    ) -> None:
        constraint = DaytimeConstraint(max_sun_altitude=-10.0)
        result = constraint.evaluate(full_day_ephemeris, target_ra=0.0, target_dec=0.0)
        mask = np.asarray(result.constraint_array, dtype=bool)
        assert len(result.violations) == 2

        from_intervals = np.array(
            [
                any(v.start_time <= t <= v.end_time for v in result.violations)
                for t in result.timestamps
            ]
        )
        np.testing.assert_array_equal(from_intervals, mask)

        batch = constraint.in_constraint_batch(
            full_day_ephemeris, [0.0, 123.0], [0.0, -45.0]
        )
        np.testing.assert_array_equal(batch[0], mask)
        np.testing.assert_array_equal(batch[1], mask)

    @pytest.mark.parametrize(
        ("preset", "threshold"),
        [("civil", -6.0), ("nautical", -12.0), ("astronomical", -18.0)],
    )
    def test_threshold_reproduces_preset(
        self,
        full_day_ephemeris: "rust_ephem.GroundEphemeris",
        preset: str,
        threshold: float,
    ) -> None:
        by_preset = DaytimeConstraint(twilight=preset).evaluate(  # type: ignore[arg-type]
            full_day_ephemeris, target_ra=0.0, target_dec=0.0
        )
        by_threshold = DaytimeConstraint(max_sun_altitude=threshold).evaluate(
            full_day_ephemeris, target_ra=0.0, target_dec=0.0
        )
        np.testing.assert_array_equal(
            by_threshold.constraint_array, by_preset.constraint_array
        )
        assert [(v.start_time, v.end_time) for v in by_threshold.violations] == [
            (v.start_time, v.end_time) for v in by_preset.violations
        ]
        assert not by_preset.all_satisfied

    def test_threshold_overrides_preset(
        self, full_day_ephemeris: "rust_ephem.GroundEphemeris"
    ) -> None:
        alone = DaytimeConstraint(max_sun_altitude=-10.0)
        with_preset = DaytimeConstraint(twilight="astronomical", max_sun_altitude=-10.0)
        astronomical = DaytimeConstraint(twilight="astronomical")
        masks = [
            c.in_constraint_batch(full_day_ephemeris, [0.0], [0.0])
            for c in (alone, with_preset, astronomical)
        ]
        np.testing.assert_array_equal(masks[0], masks[1])
        assert not np.array_equal(masks[1], masks[2])

    def test_native_matches_model(
        self, full_day_ephemeris: "rust_ephem.GroundEphemeris"
    ) -> None:
        model = DaytimeConstraint(max_sun_altitude=-10.0).in_constraint_batch(
            full_day_ephemeris, [0.0], [0.0]
        )
        native = Constraint.daytime(max_sun_altitude=-10.0).in_constraint_batch(
            full_day_ephemeris, [0.0], [0.0]
        )
        from_json = Constraint.from_json(
            '{"type": "daytime", "max_sun_altitude": -10.0}'
        ).in_constraint_batch(full_day_ephemeris, [0.0], [0.0])
        np.testing.assert_array_equal(native, model)
        np.testing.assert_array_equal(from_json, model)

    def test_default_preset_unchanged(
        self, full_day_ephemeris: "rust_ephem.GroundEphemeris"
    ) -> None:
        altitudes = _sun_altitudes(full_day_ephemeris)
        legacy = Constraint.from_json('{"type": "daytime"}').in_constraint_batch(
            full_day_ephemeris, [0.0], [0.0]
        )
        np.testing.assert_array_equal(legacy[0], altitudes > -6.0)
