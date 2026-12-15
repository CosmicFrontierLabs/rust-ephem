"""
Test suite for SkyBackgroundConstraint: sky-brightness limits in mag/arcsec²
and relative to zodiacal light.
"""

import json
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import ValidationError

import rust_ephem
from rust_ephem import (
    Constraint,
    SkyBackgroundConstraint,
    SkyBrightness,
    SunConstraint,
)
from rust_ephem.constraints import CombinedConstraintConfig, ConstraintResult

NIGHT_START = datetime(2024, 3, 20, 3, 0, 0, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)
UNIT = "MJy/sr"
ZODI = 0.1


@pytest.fixture
def night(ensure_planetary_data: None) -> rust_ephem.GroundEphemeris:
    """Four hours of one night, sampled every 10 minutes (25 samples)."""
    return rust_ephem.GroundEphemeris(
        latitude=34.0,
        longitude=-118.0,
        height=100.0,
        begin=NIGHT_START,
        end=NIGHT_START + 4 * HOUR,
        step_size=600,
    )


def _sample(
    start_hours: float = -1.0,
    end_hours: float = 6.0,
    band: str = "V",
    **values: object,
) -> SkyBrightness:
    return SkyBrightness(
        valid_from=NIGHT_START + start_hours * HOUR,
        valid_until=NIGHT_START + end_hours * HOUR,
        band=band,
        **values,  # type: ignore[arg-type]
    )


def _limits(
    samples: Sequence[SkyBrightness], **limits: object
) -> SkyBackgroundConstraint:
    """Limits with the sky brightness they are evaluated against attached."""
    constraint = SkyBackgroundConstraint(**limits)  # type: ignore[arg-type]
    return constraint.with_sky_brightness(samples)


def _samples_json(samples: Sequence[SkyBrightness]) -> str:
    """Samples as the JSON array the native constraint takes."""
    return json.dumps(
        [sample.model_dump(mode="json", exclude_none=True) for sample in samples]
    )


def _native(constraint: SkyBackgroundConstraint) -> Constraint:
    """The native constraint with the model's samples attached."""
    return Constraint.from_json(constraint.model_dump_json()).with_sky_brightness(
        _samples_json(constraint.samples)
    )


def _mag_limit(*samples: SkyBrightness) -> SkyBackgroundConstraint:
    return _limits(band="V", min_sky_mag_arcsec2=21.0, samples=list(samples))


def _ratio_limit(*samples: SkyBrightness) -> SkyBackgroundConstraint:
    return _limits(
        band="V", max_zodi_ratio=2.0, brightness_unit=UNIT, samples=list(samples)
    )


def _evaluate(
    constraint: SkyBackgroundConstraint,
    ephemeris: rust_ephem.GroundEphemeris,
    ra: float = 10.0,
    dec: float = 20.0,
) -> ConstraintResult:
    return constraint.evaluate(ephemeris, target_ra=ra, target_dec=dec)


def _value(result: ConstraintResult, name: str) -> npt.NDArray[np.float64]:
    return np.asarray(result.constraint_values[name], dtype=np.float64)


def _hours(result: ConstraintResult) -> npt.NDArray[np.float64]:
    return np.array(
        [(t - NIGHT_START).total_seconds() / 3600.0 for t in result.timestamps]
    )


class TestModel:
    def test_requires_a_band(self) -> None:
        with pytest.raises(ValidationError):
            SkyBackgroundConstraint(min_sky_mag_arcsec2=21.0)  # type: ignore[call-arg]
        with pytest.raises(ValidationError):
            SkyBackgroundConstraint(band=" ", min_sky_mag_arcsec2=21.0)

    def test_requires_a_limit(self) -> None:
        with pytest.raises(ValidationError, match="at least one"):
            SkyBackgroundConstraint(band="V")

    def test_ratio_requires_a_unit(self) -> None:
        with pytest.raises(ValidationError, match="brightness_unit"):
            SkyBackgroundConstraint(band="V", max_zodi_ratio=2.0)

    def test_constant_reference_requires_a_value(self) -> None:
        with pytest.raises(ValidationError, match="zodi_reference_brightness"):
            SkyBackgroundConstraint(
                band="V",
                max_zodi_ratio=2.0,
                brightness_unit=UNIT,
                zodi_reference="constant",
            )

    @pytest.mark.parametrize(
        "limits",
        [
            {"max_zodi_ratio": 0.0, "brightness_unit": UNIT},
            {"max_zodi_ratio": -2.0, "brightness_unit": UNIT},
            {"min_sky_mag_arcsec2": float("nan")},
            {"min_sky_mag_arcsec2": float("inf")},
            {"min_sky_mag_arcsec2": 21.0, "zodi_reference": "table"},
            {"min_sky_mag_arcsec2": 21.0, "zodi_reference_brightness": -1.0},
        ],
    )
    def test_rejects_bad_limits(self, limits: dict[str, object]) -> None:
        with pytest.raises(ValidationError):
            SkyBackgroundConstraint(band="V", **limits)  # type: ignore[arg-type]

    def test_sample_needs_a_value(self) -> None:
        with pytest.raises(ValidationError, match="at least one"):
            _sample()

    def test_sample_needs_positive_validity(self) -> None:
        with pytest.raises(ValidationError, match="valid_until"):
            _sample(2.0, 1.0, sky_mag_arcsec2=21.5)

    def test_sample_validity_is_compared_as_instants_across_a_clock_change(
        self,
    ) -> None:
        """01:45 EDT comes before 01:15 EST on the night the clocks go back."""
        zone = ZoneInfo("America/New_York")
        before = datetime(2026, 11, 1, 1, 45, tzinfo=zone, fold=0)
        after = datetime(2026, 11, 1, 1, 15, tzinfo=zone, fold=1)
        assert before.astimezone(timezone.utc) == datetime(
            2026, 11, 1, 5, 45, tzinfo=timezone.utc
        )
        assert after.astimezone(timezone.utc) == datetime(
            2026, 11, 1, 6, 15, tzinfo=timezone.utc
        )

        sample = SkyBrightness(
            valid_from=before, valid_until=after, band="V", sky_mag_arcsec2=21.5
        )
        with pytest.raises(ValidationError, match="valid_until"):
            SkyBrightness(
                valid_from=after, valid_until=before, band="V", sky_mag_arcsec2=21.5
            )

        # The native validator agrees in both orders.
        native = Constraint.from_json(_mag_limit().model_dump_json())
        stored = sample.model_dump(mode="json", exclude_none=True)
        native.with_sky_brightness(json.dumps([stored]))
        stored["valid_from"], stored["valid_until"] = (
            stored["valid_until"],
            stored["valid_from"],
        )
        with pytest.raises(ValueError, match="valid_until"):
            native.with_sky_brightness(json.dumps([stored]))

    def test_sample_across_a_clock_change_covers_its_utc_period(
        self, ensure_planetary_data: None
    ) -> None:
        zone = ZoneInfo("America/New_York")
        sample = SkyBrightness(
            valid_from=datetime(2026, 11, 1, 1, 45, tzinfo=zone, fold=0),
            valid_until=datetime(2026, 11, 1, 1, 15, tzinfo=zone, fold=1),
            band="V",
            sky_mag_arcsec2=21.5,
        )
        ephemeris = rust_ephem.GroundEphemeris(
            latitude=34.0,
            longitude=-118.0,
            height=100.0,
            begin=datetime(2026, 11, 1, 5, 30, tzinfo=timezone.utc),
            end=datetime(2026, 11, 1, 6, 30, tzinfo=timezone.utc),
            step_size=900,
        )
        # Times at 05:30, 05:45, 06:00, 06:15 and 06:30 UTC; the period is
        # 05:45 (inclusive) to 06:15 (exclusive).
        limits = _mag_limit(sample)
        assert limits.evaluate(ephemeris, 10.0, 20.0, indices=[1, 2]).all_satisfied
        for uncovered in (0, 3, 4):
            with pytest.raises(ValueError, match="no valid V sample"):
                limits.evaluate(ephemeris, 10.0, 20.0, indices=[uncovered])

    def test_sample_needs_timezone(self) -> None:
        with pytest.raises(ValidationError):
            SkyBrightness(
                valid_from=datetime(2024, 3, 20, 3),
                valid_until=datetime(2024, 3, 20, 4),
                band="V",
                sky_mag_arcsec2=21.5,
            )

    def test_sample_direction_is_all_or_nothing(self) -> None:
        with pytest.raises(ValidationError, match="given together"):
            _sample(sky_mag_arcsec2=21.5, ra_deg=10.0)
        with pytest.raises(ValidationError):
            _sample(sky_mag_arcsec2=21.5, ra_deg=10.0, dec_deg=95.0, radius_deg=1.0)

    @pytest.mark.parametrize("field", ["sky_brightness", "zodi_brightness"])
    def test_sample_rejects_negative_brightness(self, field: str) -> None:
        values: dict[str, object] = {field: -0.1}
        with pytest.raises(ValidationError):
            SkyBrightness.model_validate(
                {
                    "valid_from": NIGHT_START,
                    "valid_until": NIGHT_START + HOUR,
                    "band": "V",
                    **values,
                }
            )

    def test_native_rejects_bad_payloads(self) -> None:
        for payload in (
            {"type": "sky_background", "band": "V"},
            {"type": "sky_background", "min_sky_mag_arcsec2": 21.0},
            {"type": "sky_background", "band": "V", "max_zodi_ratio": 2.0},
            {
                "type": "sky_background",
                "band": "V",
                "max_zodi_ratio": 2.0,
                "brightness_unit": UNIT,
                "zodi_reference": "constant",
            },
        ):
            with pytest.raises(ValueError, match="sky_background|constraint JSON"):
                Constraint.from_json(json.dumps(payload))


class TestRoundTrip:
    def test_magnitude_limit(self) -> None:
        constraint = _mag_limit(_sample(sky_mag_arcsec2=21.6, source="measured"))
        payload = json.loads(constraint.model_dump_json())
        assert payload["type"] == "sky_background"
        assert payload["band"] == "V"
        # The unit is part of the field name.
        assert payload["min_sky_mag_arcsec2"] == 21.0
        # The limits are what is stored; the sky comes at evaluation time.
        assert '"samples"' not in payload
        limits = _mag_limit()

        restored = CombinedConstraintConfig.validate_json(constraint.model_dump_json())
        assert isinstance(restored, SkyBackgroundConstraint)
        assert restored == limits

        native = Constraint.from_json(constraint.model_dump_json())
        again = Constraint.from_json(native.to_json())
        assert CombinedConstraintConfig.validate_json(again.to_json()) == limits

    def test_ratio_limit_with_sample_reference(self) -> None:
        constraint = _ratio_limit(
            _sample(
                sky_brightness=0.15,
                zodi_brightness=ZODI,
                ra_deg=10.0,
                dec_deg=20.0,
                radius_deg=5.0,
                source="model",
            )
        )
        payload = json.loads(constraint.model_dump_json())
        assert payload["max_zodi_ratio"] == 2.0
        assert payload["zodi_reference"] == "sample"
        assert payload["brightness_unit"] == UNIT
        assert payload["band"] == "V"

        assert '"samples"' not in payload
        limits = _ratio_limit()

        restored = CombinedConstraintConfig.validate_json(constraint.model_dump_json())
        assert isinstance(restored, SkyBackgroundConstraint)
        assert restored == limits
        assert restored.brightness_unit == UNIT
        assert restored.zodi_reference == "sample"

        native = Constraint.from_json(constraint.model_dump_json())
        assert CombinedConstraintConfig.validate_json(native.to_json()) == limits

    def test_ratio_limit_with_constant_reference(self) -> None:
        constraint = SkyBackgroundConstraint(
            band="F184",
            max_zodi_ratio=2.0,
            zodi_reference="constant",
            zodi_reference_brightness=ZODI,
            brightness_unit=UNIT,
        )
        payload = json.loads(constraint.model_dump_json())
        assert payload["zodi_reference"] == "constant"
        assert payload["zodi_reference_brightness"] == ZODI
        assert payload["brightness_unit"] == UNIT
        assert payload["band"] == "F184"
        restored = CombinedConstraintConfig.validate_json(constraint.model_dump_json())
        assert restored == constraint
        native = Constraint.from_json(constraint.model_dump_json())
        assert CombinedConstraintConfig.validate_json(native.to_json()) == constraint

    def test_both_limits_and_toml(self) -> None:
        from rust_ephem.constraint_toml import parse_constraint_toml

        constraint = SkyBackgroundConstraint(
            band="V",
            min_sky_mag_arcsec2=21.0,
            max_zodi_ratio=2.0,
            brightness_unit=UNIT,
        )
        restored = CombinedConstraintConfig.validate_json(constraint.model_dump_json())
        assert restored == constraint
        assert parse_constraint_toml(constraint.to_toml()) == constraint
        combined = constraint | SunConstraint(min_angle=45.0)
        assert parse_constraint_toml(combined.to_toml()) == combined


class TestMagnitudeLimit:
    """Sky no brighter than 21 mag/arcsec² in the band."""

    @pytest.mark.parametrize(
        ("magnitude", "passes"), [(21.0, True), (22.0, True), (20.0, False)]
    )
    def test_example(
        self, night: rust_ephem.GroundEphemeris, magnitude: float, passes: bool
    ) -> None:
        result = _evaluate(_mag_limit(_sample(sky_mag_arcsec2=magnitude)), night)
        assert result.all_satisfied is passes
        np.testing.assert_array_equal(_value(result, "sky_mag_arcsec2"), magnitude)

    def test_changes_through_the_night(self, night: rust_ephem.GroundEphemeris) -> None:
        """The Moon rises at the two-hour mark and the sky brightens."""
        constraint = _mag_limit(
            _sample(0.0, 2.0, sky_mag_arcsec2=21.8),
            _sample(2.0, 5.0, sky_mag_arcsec2=19.5),
        )
        result = _evaluate(constraint, night)
        hours = _hours(result)
        np.testing.assert_array_equal(
            np.asarray(result.constraint_array, dtype=bool), hours >= 2.0
        )
        np.testing.assert_array_equal(
            _value(result, "sky_mag_arcsec2"), np.where(hours < 2.0, 21.8, 19.5)
        )


class TestZodiacalRatio:
    """Sky at most twice the reference zodiacal brightness in the band."""

    @pytest.mark.parametrize(
        ("ratio", "passes"), [(1.5, True), (2.0, True), (2.5, False)]
    )
    def test_example_with_sample_reference(
        self, night: rust_ephem.GroundEphemeris, ratio: float, passes: bool
    ) -> None:
        # 0.5 is exact in binary, so each ratio is exactly the stated one.
        sample = _sample(sky_brightness=ratio * 0.5, zodi_brightness=0.5)
        result = _evaluate(_ratio_limit(sample), night)
        assert result.all_satisfied is passes
        np.testing.assert_array_equal(_value(result, "sky_zodi_ratio"), ratio)
        np.testing.assert_array_equal(_value(result, "zodi_brightness"), 0.5)

    @pytest.mark.parametrize(
        ("ratio", "passes"), [(1.5, True), (2.0, True), (2.5, False)]
    )
    def test_example_with_constant_reference(
        self, night: rust_ephem.GroundEphemeris, ratio: float, passes: bool
    ) -> None:
        constraint = _limits(
            band="V",
            max_zodi_ratio=2.0,
            zodi_reference="constant",
            zodi_reference_brightness=0.5,
            brightness_unit=UNIT,
            # A sample's own zodi value is not the reference here.
            samples=[_sample(sky_brightness=ratio * 0.5, zodi_brightness=99.0)],
        )
        result = _evaluate(constraint, night)
        assert result.all_satisfied is passes
        np.testing.assert_array_equal(_value(result, "sky_zodi_ratio"), ratio)

    def test_purely_zodiacal_sky_has_ratio_one(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        """The numerator is the total sky, zodiacal light included."""
        sample = _sample(sky_brightness=ZODI, zodi_brightness=ZODI)
        result = _evaluate(_ratio_limit(sample), night)
        np.testing.assert_array_equal(_value(result, "sky_zodi_ratio"), 1.0)
        assert result.all_satisfied

    def test_reference_follows_direction_and_time(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        """The same sky is acceptable where the zodiacal light is brighter."""
        constraint = _ratio_limit(
            # Near the ecliptic the reference is bright.
            _sample(
                sky_brightness=0.5,
                zodi_brightness=0.5,
                ra_deg=10.0,
                dec_deg=5.0,
                radius_deg=3.0,
            ),
            # Towards the pole it is faint, so the same sky is 4 times it.
            _sample(
                sky_brightness=0.5,
                zodi_brightness=0.125,
                ra_deg=10.0,
                dec_deg=80.0,
                radius_deg=3.0,
            ),
            # Later the low field's reference fades as the geometry changes.
            _sample(
                2.0,
                6.0,
                sky_brightness=0.5,
                zodi_brightness=0.125,
                ra_deg=10.0,
                dec_deg=5.0,
                radius_deg=3.0,
            ),
        )
        mask = constraint.in_constraint_batch(night, [10.0, 10.0], [5.0, 80.0])
        hours = _hours(_evaluate(constraint, night, 10.0, 5.0))
        np.testing.assert_array_equal(mask[0], hours >= 2.0)
        assert mask[1].all()
        ratio = _value(_evaluate(constraint, night, 10.0, 5.0), "sky_zodi_ratio")
        np.testing.assert_array_equal(ratio, np.where(hours < 2.0, 1.0, 4.0))


class TestCannotBeEvaluated:
    """Evaluating where a limit has no usable sample is an error, not a violation."""

    COVERED = tuple(range(6, 12))  # 04:00 to 04:50, inside a 04:00-05:00 sample
    NOTHING = "no sky brightness was supplied"

    def test_no_samples_is_an_error(self, night: rust_ephem.GroundEphemeris) -> None:
        with pytest.raises(ValueError, match=self.NOTHING) as e:
            _evaluate(_mag_limit(), night)
        message = str(e.value)
        assert "SkyBackgroundConstraint(band=V, min_sky_mag=21mag/arcsec2)" in message
        assert "no valid V sample provides sky_mag_arcsec2" in message
        assert "at 25 of 25 evaluated times" in message
        assert "first 2024-03-20T03:00:00Z, last 2024-03-20T07:00:00Z" in message
        assert "with_sky_brightness(samples)" in message

        with pytest.raises(
            ValueError, match="provides sky_brightness, zodi_brightness"
        ):
            _evaluate(_ratio_limit(), night)

    def test_every_evaluation_path_raises(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        limits = _mag_limit()
        native = Constraint.from_json(limits.model_dump_json())
        with pytest.raises(ValueError, match=self.NOTHING):
            limits.evaluate(night, 10.0, 20.0)
        with pytest.raises(ValueError, match=self.NOTHING):
            limits.in_constraint_batch(night, [0.0, 10.0], [0.0, 5.0])
        with pytest.raises(ValueError, match=self.NOTHING):
            limits.evaluate_batch(night, [0.0, 10.0], [0.0, 5.0])
        with pytest.raises(ValueError, match=self.NOTHING):
            limits.in_constraint(NIGHT_START + HOUR, night, 10.0, 20.0)
        with pytest.raises(ValueError, match=self.NOTHING):
            native.evaluate(night, 10.0, 20.0)
        with pytest.raises(ValueError, match=self.NOTHING):
            native.in_constraint_batch(night, [10.0], [20.0])

    def test_a_combination_raises_too(self, night: rust_ephem.GroundEphemeris) -> None:
        """Another term cannot hide that the sky brightness was not supplied."""
        limits = _mag_limit()
        sun = SunConstraint(min_angle=45.0)
        for tree in (limits | sun, limits & sun, sun | limits, sun & limits, ~limits):
            with pytest.raises(ValueError, match=self.NOTHING):
                tree.in_constraint_batch(night, [0.0, 180.0], [0.0, 30.0])
            with pytest.raises(ValueError, match=self.NOTHING):
                tree.evaluate(night, 180.0, 30.0)

    def test_missing_band_measurement(self, night: rust_ephem.GroundEphemeris) -> None:
        """A measurement in another band does not establish the V limit."""
        other_band = _mag_limit(_sample(band="R", sky_mag_arcsec2=22.0))
        with pytest.raises(ValueError, match="no valid V sample") as e:
            _evaluate(other_band, night)
        assert "the 1 supplied sample(s) do not cover them" in str(e.value)

        same_band = _evaluate(
            _mag_limit(_sample(band="V", sky_mag_arcsec2=22.0)), night
        )
        assert same_band.all_satisfied

    def test_band_match_is_exact(self, night: rust_ephem.GroundEphemeris) -> None:
        with pytest.raises(ValueError, match="no valid V sample"):
            _evaluate(_mag_limit(_sample(band="v", sky_mag_arcsec2=22.0)), night)

    def test_zero_reference(self, night: rust_ephem.GroundEphemeris) -> None:
        sample = _sample(sky_brightness=0.2, zodi_brightness=0.0)
        with pytest.raises(ValueError, match="the V zodiacal reference is zero") as e:
            _evaluate(_ratio_limit(sample), night)
        assert "provides" not in str(e.value)

    def test_zero_constant_reference(self, night: rust_ephem.GroundEphemeris) -> None:
        constraint = _limits(
            band="V",
            max_zodi_ratio=2.0,
            zodi_reference="constant",
            zodi_reference_brightness=0.0,
            brightness_unit=UNIT,
            samples=[_sample(sky_brightness=0.2)],
        )
        with pytest.raises(ValueError, match="the V zodiacal reference is zero"):
            _evaluate(constraint, night)

    def test_missing_reference(self, night: rust_ephem.GroundEphemeris) -> None:
        with pytest.raises(ValueError, match="provides zodi_brightness at") as e:
            _evaluate(_ratio_limit(_sample(sky_brightness=0.2)), night)
        assert "sky_brightness," not in str(e.value)

    def test_missing_numerator(self, night: rust_ephem.GroundEphemeris) -> None:
        with pytest.raises(ValueError, match="provides sky_brightness at"):
            _evaluate(_ratio_limit(_sample(zodi_brightness=ZODI)), night)

    def test_magnitude_does_not_stand_in_for_linear_brightness(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        """Each limit needs its own input; nothing is converted between them."""
        constraint = _limits(
            band="V",
            min_sky_mag_arcsec2=21.0,
            max_zodi_ratio=2.0,
            brightness_unit=UNIT,
            samples=[_sample(sky_mag_arcsec2=22.0)],
        )
        with pytest.raises(
            ValueError, match="provides sky_brightness, zodi_brightness"
        ) as e:
            _evaluate(constraint, night)
        assert "sky_mag_arcsec2" not in str(e.value)

    def test_outside_validity_period(self, night: rust_ephem.GroundEphemeris) -> None:
        """Validity is half-open: the start is included and the end is not."""
        constraint = _mag_limit(_sample(1.0, 2.0, sky_mag_arcsec2=22.0))
        with pytest.raises(ValueError, match="at 19 of 25 evaluated times") as e:
            _evaluate(constraint, night)
        assert "first 2024-03-20T03:00:00Z, last 2024-03-20T07:00:00Z" in str(e.value)

        # The times the sample covers evaluate.
        inside = constraint.evaluate(night, 10.0, 20.0, indices=list(self.COVERED))
        assert inside.all_satisfied
        np.testing.assert_array_equal(_value(inside, "sky_mag_arcsec2"), 22.0)
        assert not constraint.in_constraint_batch(
            night, [10.0], [20.0], indices=list(self.COVERED)
        ).any()
        # The instant before the start and the end itself are not covered.
        for index in (5, 12):
            with pytest.raises(ValueError, match="at 1 of 1 evaluated times"):
                constraint.evaluate(night, 10.0, 20.0, indices=[index])

    def test_outside_a_sample_direction(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        constraint = _mag_limit(
            _sample(sky_mag_arcsec2=22.0, ra_deg=10.0, dec_deg=20.0, radius_deg=5.0)
        )
        assert _evaluate(constraint, night, 10.0, 20.0).all_satisfied
        assert _evaluate(constraint, night, 10.0, 24.0).all_satisfied
        with pytest.raises(ValueError, match="at ra=10, dec=26"):
            _evaluate(constraint, night, 10.0, 26.0)
        # One uncovered target among several is enough.
        with pytest.raises(
            ValueError, match="25 of 75 evaluated target and time pairs"
        ):
            constraint.in_constraint_batch(
                night, [10.0, 10.0, 10.0], [20.0, 26.0, 24.0]
            )
        assert not constraint.in_constraint_batch(
            night, [10.0, 10.0], [20.0, 24.0]
        ).any()

    def test_a_bright_sky_is_a_violation_not_an_error(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        result = _evaluate(_mag_limit(_sample(sky_mag_arcsec2=19.0)), night)
        assert not result.all_satisfied
        assert np.asarray(result.constraint_array, dtype=bool).all()
        np.testing.assert_array_equal(_value(result, "sky_mag_arcsec2"), 19.0)

    def test_a_quantity_no_limit_needs_takes_no_sample(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        result = _evaluate(_mag_limit(_sample(sky_mag_arcsec2=22.0)), night)
        assert result.all_satisfied
        assert set(result.constraint_values) == {
            "sky_mag_arcsec2",
            "sky_brightness",
            "zodi_brightness",
            "sky_zodi_ratio",
            "sky_background_bypassed",
        }
        assert not _value(result, "sky_background_bypassed").any()
        assert np.isnan(_value(result, "sky_brightness")).all()
        assert np.isnan(_value(result, "sky_zodi_ratio")).all()

    def test_a_baseline_sample_supplies_an_assumed_sky(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        """An assumed sky for the period, overridden by what is measured."""
        baseline = _sample(sky_mag_arcsec2=21.5, source="model")
        measured = _sample(
            1.0,
            2.0,
            sky_mag_arcsec2=19.5,
            ra_deg=10.0,
            dec_deg=20.0,
            radius_deg=5.0,
            source="measured",
        )
        assert _evaluate(_mag_limit(baseline), night).all_satisfied

        constraint = _mag_limit(baseline, measured)
        result = _evaluate(constraint, night)
        hours = _hours(result)
        measured_hour = (hours >= 1.0) & (hours < 2.0)
        np.testing.assert_array_equal(
            np.asarray(result.constraint_array, dtype=bool), measured_hour
        )
        np.testing.assert_array_equal(
            _value(result, "sky_mag_arcsec2"), np.where(measured_hour, 19.5, 21.5)
        )
        # A target away from the measured patch keeps the assumed sky.
        assert _evaluate(constraint, night, 200.0, -30.0).all_satisfied


class TestCurrentSky:
    """The simple use: one undated value, passed on its own."""

    def test_a_single_value_is_accepted(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        limits = SkyBackgroundConstraint(band="V", min_sky_mag_arcsec2=21.0)
        now = SkyBrightness(band="V", sky_mag_arcsec2=21.6)
        attached = limits.with_sky_brightness(now)
        assert attached.samples == (now,)
        assert attached.samples == limits.with_sky_brightness([now]).samples
        result = _evaluate(attached, night)
        assert result.all_satisfied
        np.testing.assert_array_equal(_value(result, "sky_mag_arcsec2"), 21.6)

        bright = SkyBrightness(band="V", sky_mag_arcsec2=20.0)
        assert not _evaluate(limits.with_sky_brightness(bright), night).all_satisfied

    def test_the_documented_ratio(self, night: rust_ephem.GroundEphemeris) -> None:
        low_background = SkyBackgroundConstraint(
            band="F184", max_zodi_ratio=2.0, brightness_unit=UNIT
        )
        now = SkyBrightness(band="F184", sky_brightness=0.18, zodi_brightness=0.12)
        result = low_background.with_sky_brightness(now).evaluate(night, 150.1, 2.2)
        assert result.all_satisfied
        np.testing.assert_allclose(_value(result, "sky_zodi_ratio"), 1.5)

    def test_a_single_value_reaches_a_combination(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        sun = SunConstraint(min_angle=45.0)
        tree = SkyBackgroundConstraint(band="V", min_sky_mag_arcsec2=21.0) | sun
        ras, decs = [0.0, 180.0], [0.0, 30.0]
        np.testing.assert_array_equal(
            tree.with_sky_brightness(
                SkyBrightness(band="V", sky_mag_arcsec2=21.6)
            ).in_constraint_batch(night, ras, decs),
            sun.in_constraint_batch(night, ras, decs),
        )
        assert (
            tree.with_sky_brightness(SkyBrightness(band="V", sky_mag_arcsec2=20.0))
            .in_constraint_batch(night, ras, decs)
            .all()
        )


class TestBaselineThatCannotExpire:
    """A sample with no validity period or direction holds everywhere, always."""

    def _baseline(self) -> SkyBrightness:
        return SkyBrightness(band="V", sky_mag_arcsec2=21.5, source="model")

    def test_bounds_are_optional(self) -> None:
        baseline = self._baseline()
        assert baseline.valid_from is None and baseline.valid_until is None
        assert baseline.model_dump(mode="json", exclude_none=True) == {
            "band": "V",
            "sky_mag_arcsec2": 21.5,
            "source": "model",
        }
        # A value is still required, and a bound given must still be aware.
        with pytest.raises(ValidationError):
            SkyBrightness(band="V")
        with pytest.raises(ValidationError):
            SkyBrightness(
                band="V", valid_from=datetime(2024, 3, 20, 3), sky_mag_arcsec2=21.5
            )

    def test_covers_any_time_and_target(self, ensure_planetary_data: None) -> None:
        constraint = _mag_limit(self._baseline())
        for year in (1995, 2024, 2060):
            begin = datetime(year, 6, 1, 3, tzinfo=timezone.utc)
            ephemeris = rust_ephem.GroundEphemeris(
                latitude=34.0,
                longitude=-118.0,
                height=100.0,
                begin=begin,
                end=begin + HOUR,
                step_size=600,
            )
            for ra, dec in ((10.0, 20.0), (200.0, -60.0)):
                result = _evaluate(constraint, ephemeris, ra, dec)
                assert result.all_satisfied
                np.testing.assert_array_equal(_value(result, "sky_mag_arcsec2"), 21.5)
                assert not _value(result, "sky_background_bypassed").any()

    def test_any_dated_sample_overrides_it(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        measured = _sample(
            1.0,
            2.0,
            sky_mag_arcsec2=19.5,
            ra_deg=10.0,
            dec_deg=20.0,
            radius_deg=5.0,
            source="measured",
        )
        hours = np.arange(25) / 6.0
        measured_hour = (hours >= 1.0) & (hours < 2.0)
        # The order the samples are listed in does not matter.
        for samples in ([self._baseline(), measured], [measured, self._baseline()]):
            constraint = _mag_limit(*samples)
            result = _evaluate(constraint, night)
            np.testing.assert_array_equal(
                np.asarray(result.constraint_array, dtype=bool), measured_hour
            )
            np.testing.assert_array_equal(
                _value(result, "sky_mag_arcsec2"), np.where(measured_hour, 19.5, 21.5)
            )
            # A target away from the measured patch keeps the baseline.
            assert _evaluate(constraint, night, 200.0, -30.0).all_satisfied

    def test_a_sample_from_long_ago_still_overrides_it(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        old = SkyBrightness(
            valid_from=datetime(1990, 1, 1, tzinfo=timezone.utc),
            valid_until=NIGHT_START + 6 * HOUR,
            band="V",
            sky_mag_arcsec2=19.0,
        )
        result = _evaluate(_mag_limit(self._baseline(), old), night)
        np.testing.assert_array_equal(_value(result, "sky_mag_arcsec2"), 19.0)

    def test_two_baselines_the_later_listed_wins(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        dark = SkyBrightness(band="V", sky_mag_arcsec2=22.0)
        bright = SkyBrightness(band="V", sky_mag_arcsec2=19.0)
        assert not _evaluate(_mag_limit(dark, bright), night).all_satisfied
        assert _evaluate(_mag_limit(bright, dark), night).all_satisfied

    def test_one_open_end(self, night: rust_ephem.GroundEphemeris) -> None:
        from_now_on = SkyBrightness(
            valid_from=NIGHT_START + HOUR, band="V", sky_mag_arcsec2=22.0
        )
        with pytest.raises(ValueError, match="at 6 of 25 evaluated times"):
            _evaluate(_mag_limit(from_now_on), night)
        until_then = SkyBrightness(
            valid_until=NIGHT_START + HOUR, band="V", sky_mag_arcsec2=22.0
        )
        with pytest.raises(ValueError, match="at 19 of 25 evaluated times"):
            _evaluate(_mag_limit(until_then), night)
        # Together they cover the night.
        assert _evaluate(_mag_limit(until_then, from_now_on), night).all_satisfied

    def test_a_value_the_baseline_leaves_out_still_raises(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        with pytest.raises(
            ValueError, match="provides sky_brightness, zodi_brightness"
        ):
            _evaluate(_ratio_limit(self._baseline()), night)

    def test_a_baseline_in_another_band_is_ignored(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        red = SkyBrightness(band="R", sky_mag_arcsec2=22.0)
        with pytest.raises(ValueError, match="no valid V sample"):
            _evaluate(_mag_limit(red), night)

    def test_a_directional_baseline_covers_only_its_field(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        field = SkyBrightness(
            band="V", sky_mag_arcsec2=22.0, ra_deg=10.0, dec_deg=20.0, radius_deg=5.0
        )
        assert _evaluate(_mag_limit(field), night, 10.0, 20.0).all_satisfied
        with pytest.raises(ValueError, match="at ra=200, dec=-30"):
            _evaluate(_mag_limit(field), night, 200.0, -30.0)

    def test_a_baseline_counts_as_samples_supplied(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        """With a baseline the limits are judged, never bypassed."""
        limits = SkyBackgroundConstraint(
            band="V", min_sky_mag_arcsec2=21.0, without_samples="pass"
        )
        bright = limits.with_sky_brightness(
            [SkyBrightness(band="V", sky_mag_arcsec2=19.0)]
        )
        result = _evaluate(bright, night)
        assert not result.all_satisfied
        assert not _value(result, "sky_background_bypassed").any()

    def test_native_takes_a_baseline(self, night: rust_ephem.GroundEphemeris) -> None:
        native = Constraint.from_json(_mag_limit().model_dump_json())
        dark = native.with_sky_brightness(
            json.dumps([{"band": "V", "sky_mag_arcsec2": 22.0}])
        )
        assert not dark.in_constraint_batch(night, [10.0], [20.0]).any()
        same = native.with_sky_brightness(_samples_json([self._baseline()]))
        assert not same.in_constraint_batch(night, [10.0], [20.0]).any()


class TestBypassWithoutSamples:
    """without_samples="pass" skips the limits when nothing was supplied."""

    RAS, DECS = [0.0, 180.0], [0.0, 30.0]

    def _limits(self) -> SkyBackgroundConstraint:
        return SkyBackgroundConstraint(
            band="V",
            min_sky_mag_arcsec2=21.0,
            max_zodi_ratio=2.0,
            brightness_unit=UNIT,
            without_samples="pass",
        )

    def test_default_is_to_raise(self) -> None:
        assert _mag_limit().without_samples == "raise"
        with pytest.raises(ValidationError):
            SkyBackgroundConstraint(
                band="V",
                min_sky_mag_arcsec2=21.0,
                without_samples="ignore",  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="expected `raise` or `pass`"):
            Constraint.from_json(
                json.dumps(
                    {
                        "type": "sky_background",
                        "band": "V",
                        "min_sky_mag_arcsec2": 21.0,
                        "without_samples": "ignore",
                    }
                )
            )

    def test_the_error_names_the_option(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        with pytest.raises(ValueError, match='without_samples="pass"'):
            _evaluate(_mag_limit(), night)

    def test_passes_everywhere_without_samples(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        limits = self._limits()
        result = _evaluate(limits, night)
        assert result.all_satisfied
        assert result.violations == []
        assert not np.asarray(result.constraint_array, dtype=bool).any()
        # The result says the limits were not judged.
        assert _value(result, "sky_background_bypassed").all()
        assert np.isnan(_value(result, "sky_mag_arcsec2")).all()
        assert np.isnan(_value(result, "sky_zodi_ratio")).all()
        assert "without_samples=pass" in result.constraint_name

        assert not limits.in_constraint_batch(night, self.RAS, self.DECS).any()
        assert all(
            r.all_satisfied for r in limits.evaluate_batch(night, [10.0], [20.0])
        )
        assert not limits.in_constraint(NIGHT_START + HOUR, night, 10.0, 20.0)
        native = Constraint.from_json(limits.model_dump_json())
        assert not native.in_constraint_batch(night, self.RAS, self.DECS).any()

    def test_a_zero_constant_reference_is_bypassed_too(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        limits = SkyBackgroundConstraint(
            band="V",
            max_zodi_ratio=2.0,
            zodi_reference="constant",
            zodi_reference_brightness=0.0,
            brightness_unit=UNIT,
            without_samples="pass",
        )
        assert _evaluate(limits, night).all_satisfied
        with pytest.raises(ValueError, match="zodiacal reference is zero"):
            _evaluate(limits.with_sky_brightness([_sample(sky_brightness=0.2)]), night)

    def test_a_combination_is_left_with_its_other_terms(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        sun = SunConstraint(min_angle=45.0)
        sun_mask = sun.in_constraint_batch(night, self.RAS, self.DECS)
        assert sun_mask.any() and not sun_mask.all()
        np.testing.assert_array_equal(
            (self._limits() | sun).in_constraint_batch(night, self.RAS, self.DECS),
            sun_mask,
        )
        result = (self._limits() | sun).evaluate(night, self.RAS[0], self.DECS[0])
        assert _value(result, "sky_background.sky_background_bypassed").all()

    def test_supplied_samples_are_judged_as_usual(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        limits = self._limits()
        bright = limits.with_sky_brightness(
            [_sample(sky_mag_arcsec2=19.0, sky_brightness=0.15, zodi_brightness=ZODI)]
        )
        result = _evaluate(bright, night)
        assert not result.all_satisfied
        assert not _value(result, "sky_background_bypassed").any()
        dark = limits.with_sky_brightness(
            [_sample(sky_mag_arcsec2=22.0, sky_brightness=0.15, zodi_brightness=ZODI)]
        )
        assert _evaluate(dark, night).all_satisfied

    def test_samples_that_fall_short_still_raise(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        """The bypass is for nothing supplied, not for samples that stop."""
        limits = SkyBackgroundConstraint(
            band="V", min_sky_mag_arcsec2=21.0, without_samples="pass"
        )
        expired = limits.with_sky_brightness([_sample(0.0, 2.0, sky_mag_arcsec2=22.0)])
        with pytest.raises(ValueError, match="at 13 of 25 evaluated times"):
            _evaluate(expired, night)
        other_band = limits.with_sky_brightness(
            [_sample(band="R", sky_mag_arcsec2=22.0)]
        )
        with pytest.raises(ValueError, match="no valid V sample"):
            _evaluate(other_band, night)
        elsewhere = limits.with_sky_brightness(
            [_sample(sky_mag_arcsec2=22.0, ra_deg=200.0, dec_deg=-30.0, radius_deg=5.0)]
        )
        with pytest.raises(ValueError, match="at ra=10, dec=20"):
            _evaluate(elsewhere, night)
        # Clearing the samples brings the bypass back.
        assert _evaluate(expired.with_sky_brightness([]), night).all_satisfied

    def test_the_option_is_stored_with_the_limits(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        from rust_ephem.constraint_toml import parse_constraint_toml

        written = self._limits() | SunConstraint(min_angle=45.0)
        assert json.loads(self._limits().model_dump_json())["without_samples"] == "pass"
        from_json = CombinedConstraintConfig.validate_json(written.model_dump_json())
        from_toml = parse_constraint_toml(written.to_toml())
        assert from_json == written and from_toml == written
        native = Constraint.from_json(written.model_dump_json())
        assert json.loads(native.to_json()) == json.loads(written.model_dump_json())
        for loaded in (from_json, from_toml):
            np.testing.assert_array_equal(
                loaded.in_constraint_batch(night, self.RAS, self.DECS),
                SunConstraint(min_angle=45.0).in_constraint_batch(
                    night, self.RAS, self.DECS
                ),
            )
        # Attaching sky brightness keeps the option.
        attached = from_json.with_sky_brightness(
            [_sample(sky_mag_arcsec2=22.0, sky_brightness=0.15, zodi_brightness=ZODI)]
        )
        assert attached.model_dump() == written.model_dump()

    def test_each_limit_in_a_tree_chooses_for_itself(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        with pytest.raises(ValueError, match="no sky brightness was supplied"):
            (self._limits() | _mag_limit()).in_constraint_batch(
                night, self.RAS, self.DECS
            )


class TestEvaluationPaths:
    def _constraint(self) -> SkyBackgroundConstraint:
        return _mag_limit(
            _sample(0.0, 2.0, sky_mag_arcsec2=21.8),
            _sample(2.0, 5.0, sky_mag_arcsec2=19.5),
        )

    def test_new_sky_brightness_keeps_the_limits(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        limits = SkyBackgroundConstraint(
            band="V",
            max_zodi_ratio=2.0,
            zodi_reference="constant",
            zodi_reference_brightness=0.5,
            brightness_unit=UNIT,
        )
        dark = limits.with_sky_brightness([_sample(sky_brightness=0.75)])
        bright = limits.with_sky_brightness([_sample(sky_brightness=1.25)])
        assert limits.samples == ()
        assert dark.brightness_unit == UNIT and dark.zodi_reference == "constant"
        assert _evaluate(dark, night).all_satisfied
        assert not _evaluate(bright, night).all_satisfied

    def test_attaching_sky_brightness_keeps_every_field(self) -> None:
        """The copy is the same model with the same fields, a subclass's too."""

        class Annotated(SkyBackgroundConstraint):
            note: str = ""

        limits = Annotated(
            band="V",
            min_sky_mag_arcsec2=21.0,
            max_zodi_ratio=2.0,
            zodi_reference="constant",
            zodi_reference_brightness=0.5,
            brightness_unit=UNIT,
            note="programme A",
        )
        samples = [_sample(sky_mag_arcsec2=21.5, sky_brightness=0.75)]
        refreshed = limits.with_sky_brightness(samples)
        assert isinstance(refreshed, Annotated)
        assert refreshed.note == "programme A"
        assert refreshed.model_dump() == limits.model_dump()
        assert refreshed.samples == tuple(samples)
        assert limits.samples == ()

    def test_new_sky_brightness_after_evaluation_uses_fresh_native_state(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        bright = _mag_limit(_sample(sky_mag_arcsec2=19.5))
        assert not _evaluate(bright, night).all_satisfied
        assert bright.in_constraint_batch(night, [10.0], [20.0]).all()

        dark = bright.with_sky_brightness([_sample(sky_mag_arcsec2=21.8)])
        assert _evaluate(dark, night).all_satisfied
        assert not dark.in_constraint_batch(night, [10.0], [20.0]).any()
        # The original is unchanged.
        assert not _evaluate(bright, night).all_satisfied

    def test_attaching_sky_brightness_keeps_a_preferred_status(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        """A preferred limit stays preferred when its sky brightness is replaced."""
        as_preferred = getattr(SkyBackgroundConstraint, "as_preferred", None)
        if as_preferred is None:
            pytest.skip("constraints carry no status in this build")
        bright = _mag_limit(_sample(sky_mag_arcsec2=19.5))
        assert not _evaluate(bright, night).all_satisfied
        preferred = as_preferred(bright)
        assert not _evaluate(preferred, night).all_satisfied

        dark = preferred.with_sky_brightness([_sample(sky_mag_arcsec2=21.8)])
        assert dark.model_dump()["status"] == "preferred"
        assert json.loads(dark.model_dump_json())["status"] == "preferred"
        assert _evaluate(dark, night).all_satisfied
        assert not dark.in_constraint_batch(night, [10.0], [20.0]).any()
        assert not _evaluate(preferred, night).all_satisfied

    def test_most_recent_valid_sample_wins(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        constraint = _mag_limit(
            _sample(0.0, 5.0, sky_mag_arcsec2=21.8),
            _sample(1.0, 2.0, sky_mag_arcsec2=19.0),
        )
        result = _evaluate(constraint, night)
        hours = _hours(result)
        np.testing.assert_array_equal(
            np.asarray(result.constraint_array, dtype=bool),
            (hours >= 1.0) & (hours < 2.0),
        )

    def test_batch_matches_single(self, night: rust_ephem.GroundEphemeris) -> None:
        constraint = self._constraint()
        single = np.asarray(_evaluate(constraint, night).constraint_array, dtype=bool)
        batch = constraint.in_constraint_batch(night, [10.0, 123.0], [20.0, -45.0])
        np.testing.assert_array_equal(batch[0], single)
        np.testing.assert_array_equal(batch[1], single)

    def test_batch_repeats_one_row_for_many_targets(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        """Without directional samples every target gets the same row."""
        constraint = self._constraint()
        single = np.asarray(_evaluate(constraint, night).constraint_array, dtype=bool)
        assert single.any() and not single.all()
        ras = [float(ra) for ra in np.linspace(0.0, 359.0, 500)]
        decs = [float(dec) for dec in np.linspace(-89.0, 89.0, 500)]
        batch = constraint.in_constraint_batch(night, ras, decs)
        assert batch.shape == (500, single.size)
        np.testing.assert_array_equal(batch, np.tile(single, (500, 1)))
        assert constraint.in_constraint_batch(night, [], []).shape == (0, single.size)

    def test_batch_matches_single_with_directional_samples(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        """Each target's row follows the samples that cover its direction."""
        constraint = _mag_limit(
            _sample(0.0, 5.0, sky_mag_arcsec2=21.8),
            _sample(
                1.0,
                2.0,
                sky_mag_arcsec2=19.5,
                ra_deg=10.0,
                dec_deg=20.0,
                radius_deg=5.0,
            ),
            _sample(
                2.0,
                3.0,
                sky_mag_arcsec2=19.0,
                ra_deg=200.0,
                dec_deg=-30.0,
                radius_deg=5.0,
            ),
        )
        ras = [10.0, 12.0, 200.0, 90.0]
        decs = [20.0, 21.0, -30.0, 0.0]
        batch = constraint.in_constraint_batch(night, ras, decs)
        rows = [
            np.asarray(
                _evaluate(constraint, night, ra, dec).constraint_array, dtype=bool
            )
            for ra, dec in zip(ras, decs)
        ]
        np.testing.assert_array_equal(batch, np.array(rows))
        # The rows differ: two targets in the first patch, one in the second,
        # one in neither.
        np.testing.assert_array_equal(batch[0], batch[1])
        assert batch[0].any() and batch[2].any() and not batch[3].any()
        assert not np.array_equal(batch[0], batch[2])
        np.testing.assert_array_equal(
            _native(constraint).in_constraint_batch(night, ras, decs), batch
        )

    def test_native_matches_model(self, night: rust_ephem.GroundEphemeris) -> None:
        constraint = self._constraint()
        bare = Constraint.from_json(constraint.model_dump_json())
        # Without sky brightness it cannot be evaluated, natively as in the model.
        with pytest.raises(ValueError, match="no sky brightness was supplied"):
            bare.in_constraint_batch(night, [10.0], [20.0])
        np.testing.assert_array_equal(
            _native(constraint).in_constraint_batch(night, [10.0], [20.0]),
            constraint.in_constraint_batch(night, [10.0], [20.0]),
        )

    def test_violation_intervals_agree_with_mask(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        result = _evaluate(self._constraint(), night)
        mask = np.asarray(result.constraint_array, dtype=bool)
        from_intervals = np.array(
            [
                any(v.start_time <= t <= v.end_time for v in result.violations)
                for t in result.timestamps
            ]
        )
        np.testing.assert_array_equal(from_intervals, mask)

    def test_combines_with_a_target_constraint(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        sky = self._constraint()
        sun = SunConstraint(min_angle=45.0)
        ras, decs = [0.0, 180.0], [0.0, 30.0]
        combined = (sky | sun).in_constraint_batch(night, ras, decs)
        expected = sky.in_constraint_batch(night, ras, decs) | sun.in_constraint_batch(
            night, ras, decs
        )
        np.testing.assert_array_equal(combined, expected)


class TestSkyBrightnessAtEvaluationTime:
    """Limits are stored on their own; the sky arrives when evaluating."""

    RAS, DECS = [0.0, 180.0], [0.0, 30.0]

    def _samples(self) -> list[SkyBrightness]:
        return [
            _sample(0.0, 2.0, sky_mag_arcsec2=21.8),
            _sample(2.0, 5.0, sky_mag_arcsec2=19.5),
        ]

    def _sky_mask(self, night: rust_ephem.GroundEphemeris) -> npt.NDArray[np.bool_]:
        """The sky is dark enough for the first two hours only."""
        hours = np.arange(25) / 6.0
        mask: npt.NDArray[np.bool_] = hours >= 2.0
        np.testing.assert_array_equal(
            np.asarray(
                _evaluate(_mag_limit(*self._samples()), night).constraint_array,
                dtype=bool,
            ),
            mask,
        )
        return mask

    def test_samples_are_not_a_field(self) -> None:
        assert '"samples"' not in SkyBackgroundConstraint.model_fields
        sample = _sample(sky_mag_arcsec2=21.6)
        with pytest.raises(ValidationError, match="with_sky_brightness"):
            SkyBackgroundConstraint(
                band="V",
                min_sky_mag_arcsec2=21.0,
                samples=[sample],  # type: ignore[call-arg]
            )
        payload = {
            "type": "sky_background",
            "band": "V",
            "min_sky_mag_arcsec2": 21.0,
            "samples": [sample.model_dump(mode="json", exclude_none=True)],
        }
        with pytest.raises(ValidationError, match="with_sky_brightness"):
            CombinedConstraintConfig.validate_json(json.dumps(payload))
        with pytest.raises(ValueError, match="with_sky_brightness"):
            Constraint.from_json(json.dumps(payload))
        nested = {
            "type": "or",
            "constraints": [payload, {"type": "sun", "min_angle": 45.0}],
        }
        with pytest.raises(ValueError, match="with_sky_brightness"):
            Constraint.from_json(json.dumps(nested))

    def test_attached_samples_are_never_serialized(self) -> None:
        from rust_ephem.constraint_toml import parse_constraint_toml

        limits = _mag_limit()
        attached = limits.with_sky_brightness(self._samples())
        assert attached.samples == tuple(self._samples())
        assert attached != limits

        assert attached.model_dump() == limits.model_dump()
        assert attached.model_dump_json() == limits.model_dump_json()
        assert '"samples"' not in attached.model_dump_json()
        assert attached.to_toml() == limits.to_toml()
        assert parse_constraint_toml(attached.to_toml()) == limits
        assert CombinedConstraintConfig.validate_json(attached.model_dump_json()) == (
            limits
        )

        combined = attached | SunConstraint(min_angle=45.0)
        assert '"samples"' not in combined.model_dump_json()
        assert parse_constraint_toml(combined.to_toml()) == (
            limits | SunConstraint(min_angle=45.0)
        )

    @pytest.mark.parametrize("through", ["json", "toml"])
    def test_stored_combination_takes_sky_brightness_when_evaluated(
        self, night: rust_ephem.GroundEphemeris, through: str
    ) -> None:
        """The use case: store limits | sun, load it, then supply the night."""
        from rust_ephem.constraint_toml import parse_constraint_toml

        sun = SunConstraint(min_angle=45.0)
        written = _mag_limit() | sun
        loaded = (
            CombinedConstraintConfig.validate_json(written.model_dump_json())
            if through == "json"
            else parse_constraint_toml(written.to_toml())
        )
        assert loaded == written

        sun_mask = sun.in_constraint_batch(night, self.RAS, self.DECS)
        assert not sun_mask.all()
        # No sky brightness yet: the stored constraint cannot be evaluated.
        with pytest.raises(ValueError, match="no sky brightness was supplied"):
            loaded.in_constraint_batch(night, self.RAS, self.DECS)

        tonight = loaded.with_sky_brightness(self._samples())
        np.testing.assert_array_equal(
            tonight.in_constraint_batch(night, self.RAS, self.DECS),
            sun_mask | self._sky_mask(night),
        )
        single = tonight.evaluate(night, self.RAS[1], self.DECS[1])
        np.testing.assert_array_equal(
            np.asarray(single.constraint_array, dtype=bool),
            sun_mask[1] | self._sky_mask(night),
        )
        # The stored constraint is untouched and can take another night.
        assert loaded == written
        with pytest.raises(ValueError, match="no sky brightness was supplied"):
            loaded.in_constraint_batch(night, self.RAS, self.DECS)
        dark = loaded.with_sky_brightness([_sample(sky_mag_arcsec2=22.0)])
        np.testing.assert_array_equal(
            dark.in_constraint_batch(night, self.RAS, self.DECS), sun_mask
        )

    def test_sky_brightness_reaches_every_sky_limit_in_a_tree(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        from rust_ephem import AtLeastConstraint, BoresightOffsetConstraint

        mag = _mag_limit()
        ratio = _ratio_limit()
        sun = SunConstraint(min_angle=45.0)
        tree = AtLeastConstraint(
            min_violated=1,
            constraints=[
                ~(~mag),
                BoresightOffsetConstraint(constraint=ratio & sun, yaw_deg=0.0),
                sun | (mag & ratio),
            ],
        )
        samples = [
            _sample(sky_mag_arcsec2=22.0, sky_brightness=0.15, zodi_brightness=ZODI)
        ]
        attached = tree.with_sky_brightness(samples)

        def sky_limits(node: object) -> list[SkyBackgroundConstraint]:
            if isinstance(node, SkyBackgroundConstraint):
                return [node]
            children: list[object] = list(getattr(node, "constraints", []))
            child = getattr(node, "constraint", None)
            if child is not None:
                children.append(child)
            return [found for item in children for found in sky_limits(item)]

        found = sky_limits(attached)
        assert len(found) == 4
        assert all(limit.samples == tuple(samples) for limit in found)
        # The tree it was made from is unchanged.
        assert all(limit.samples == () for limit in sky_limits(tree))
        assert attached.model_dump() == tree.model_dump()

        # With every limit met, only the Sun term is left.
        np.testing.assert_array_equal(
            (mag | ratio | sun)
            .with_sky_brightness(samples)
            .in_constraint_batch(night, self.RAS, self.DECS),
            sun.in_constraint_batch(night, self.RAS, self.DECS),
        )

    def test_new_sky_brightness_replaces_the_old(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        tree = _mag_limit() | SunConstraint(min_angle=0.0)
        bright = tree.with_sky_brightness([_sample(sky_mag_arcsec2=19.0)])
        assert bright.in_constraint_batch(night, [0.0], [0.0]).all()
        dark = bright.with_sky_brightness([_sample(sky_mag_arcsec2=22.0)])
        assert not dark.in_constraint_batch(night, [0.0], [0.0]).any()
        assert bright.in_constraint_batch(night, [0.0], [0.0]).all()
        cleared = dark.with_sky_brightness([])
        assert cleared == tree
        with pytest.raises(ValueError, match="no sky brightness was supplied"):
            cleared.in_constraint_batch(night, [0.0], [0.0])

    def test_sky_brightness_attached_before_combining_is_kept(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        attached = _mag_limit(*self._samples())
        sun = SunConstraint(min_angle=45.0)
        np.testing.assert_array_equal(
            (attached | sun).in_constraint_batch(night, self.RAS, self.DECS),
            sun.in_constraint_batch(night, self.RAS, self.DECS) | self._sky_mask(night),
        )

    def test_a_constraint_without_sky_limits_is_unchanged(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        sun = SunConstraint(min_angle=45.0) & SunConstraint(min_angle=30.0)
        attached = sun.with_sky_brightness(self._samples())
        assert attached == sun and attached is not sun
        np.testing.assert_array_equal(
            attached.in_constraint_batch(night, self.RAS, self.DECS),
            sun.in_constraint_batch(night, self.RAS, self.DECS),
        )
        native = Constraint.from_json(sun.model_dump_json())
        assert json.loads(
            native.with_sky_brightness(_samples_json(self._samples())).to_json()
        ) == json.loads(native.to_json())

    def test_native_constraint_takes_sky_brightness_when_evaluated(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        sun = SunConstraint(min_angle=45.0)
        stored = (_mag_limit() | sun).model_dump_json()
        native = Constraint.from_json(stored)
        with pytest.raises(ValueError, match="no sky brightness was supplied"):
            native.in_constraint_batch(night, self.RAS, self.DECS)

        tonight = native.with_sky_brightness(_samples_json(self._samples()))
        expected = sun.in_constraint_batch(night, self.RAS, self.DECS) | self._sky_mask(
            night
        )
        np.testing.assert_array_equal(
            tonight.in_constraint_batch(night, self.RAS, self.DECS), expected
        )
        # Its JSON is still the stored constraint, with no samples.
        assert json.loads(tonight.to_json()) == json.loads(stored)
        assert tonight.to_dict() == json.loads(stored)
        assert '"samples"' not in tonight.to_json()
        # The sky brightness survives a native combination made afterwards.
        both = Constraint.and_(tonight, tonight)
        np.testing.assert_array_equal(
            both.in_constraint_batch(night, self.RAS, self.DECS), expected
        )
        assert '"samples"' not in both.to_json()
        # The original is untouched.
        with pytest.raises(ValueError, match="no sky brightness was supplied"):
            native.in_constraint_batch(night, self.RAS, self.DECS)

    def test_native_rejects_bad_samples(self) -> None:
        native = Constraint.from_json(_mag_limit().model_dump_json())
        reversed_period = {
            "valid_from": "2024-03-20T04:00:00Z",
            "valid_until": "2024-03-20T03:00:00Z",
            "band": "V",
            "sky_mag_arcsec2": 21.5,
        }
        with pytest.raises(ValueError, match="valid_until"):
            native.with_sky_brightness(json.dumps([reversed_period]))
        with pytest.raises(ValueError, match="array"):
            native.with_sky_brightness(json.dumps(reversed_period))
        with pytest.raises(ValueError, match="Invalid JSON"):
            native.with_sky_brightness("not json")

    def test_thresholds_survive_attaching_sky_brightness_exactly(self) -> None:
        limit = 21.130000000000099
        native = Constraint.from_json(
            json.dumps(
                {"type": "sky_background", "band": "V", "min_sky_mag_arcsec2": limit}
            )
        )
        attached = native.with_sky_brightness(
            _samples_json([_sample(sky_mag_arcsec2=limit)])
        )
        assert json.loads(attached.to_json())["min_sky_mag_arcsec2"] == limit
