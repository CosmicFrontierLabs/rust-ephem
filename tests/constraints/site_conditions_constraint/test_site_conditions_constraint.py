"""
Test suite for SiteConditionsConstraint: seeing, transparency and PWV limits.
"""

import json
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import ValidationError

import rust_ephem
from rust_ephem import (
    Constraint,
    SiteConditionSample,
    SiteConditionsConstraint,
    SunConstraint,
)
from rust_ephem.constraints import CombinedConstraintConfig, ConstraintResult

NIGHT_START = datetime(2024, 3, 20, 3, 0, 0, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)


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
    start_hours: float,
    end_hours: float,
    **quantities: object,
) -> SiteConditionSample:
    return SiteConditionSample(
        valid_from=NIGHT_START + start_hours * HOUR,
        valid_until=NIGHT_START + end_hours * HOUR,
        **quantities,  # type: ignore[arg-type]
    )


def _whole_night(**quantities: object) -> SiteConditionSample:
    return _sample(-1.0, 6.0, **quantities)


def _evaluate(
    constraint: SiteConditionsConstraint, ephemeris: rust_ephem.GroundEphemeris
) -> ConstraintResult:
    return constraint.evaluate(ephemeris, target_ra=0.0, target_dec=0.0)


def _mask(
    constraint: SiteConditionsConstraint, ephemeris: rust_ephem.GroundEphemeris
) -> npt.NDArray[np.bool_]:
    return np.asarray(_evaluate(constraint, ephemeris).constraint_array, dtype=bool)


def _value(result: ConstraintResult, name: str) -> npt.NDArray[np.float64]:
    return np.asarray(result.constraint_values[name], dtype=np.float64)


class TestModel:
    def test_requires_at_least_one_limit(self) -> None:
        with pytest.raises(ValidationError, match="at least one"):
            SiteConditionsConstraint()

    @pytest.mark.parametrize(
        "limits",
        [
            {"max_seeing_arcsec": 0.0},
            {"max_seeing_arcsec": -0.8},
            {"max_seeing_arcsec": float("nan")},
            {"max_pwv_mm": -1.0},
            {"max_pwv_mm": float("inf")},
            {"min_transparency": "hazy"},
        ],
    )
    def test_rejects_bad_limits(self, limits: dict[str, object]) -> None:
        with pytest.raises(ValidationError):
            SiteConditionsConstraint(**limits)  # type: ignore[arg-type]

    def test_sample_needs_a_quantity(self) -> None:
        with pytest.raises(ValidationError, match="at least one"):
            _sample(0.0, 1.0)

    def test_sample_needs_positive_validity(self) -> None:
        with pytest.raises(ValidationError, match="valid_until"):
            _sample(1.0, 1.0, seeing_arcsec=0.7)
        with pytest.raises(ValidationError, match="valid_until"):
            _sample(2.0, 1.0, seeing_arcsec=0.7)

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

        sample = SiteConditionSample(
            valid_from=before, valid_until=after, seeing_arcsec=0.7
        )
        with pytest.raises(ValidationError, match="valid_until"):
            SiteConditionSample(valid_from=after, valid_until=before, seeing_arcsec=0.7)

        # The native validator agrees in both orders.
        limits = SiteConditionsConstraint(max_seeing_arcsec=0.8, samples=[sample])
        payload = json.loads(limits.model_dump_json())
        Constraint.from_json(json.dumps(payload))
        stored = payload["samples"][0]
        stored["valid_from"], stored["valid_until"] = (
            stored["valid_until"],
            stored["valid_from"],
        )
        with pytest.raises(ValueError, match="valid_until"):
            Constraint.from_json(json.dumps(payload))

    def test_sample_across_a_clock_change_covers_its_utc_period(
        self, ensure_planetary_data: None
    ) -> None:
        zone = ZoneInfo("America/New_York")
        sample = SiteConditionSample(
            valid_from=datetime(2026, 11, 1, 1, 45, tzinfo=zone, fold=0),
            valid_until=datetime(2026, 11, 1, 1, 15, tzinfo=zone, fold=1),
            seeing_arcsec=0.7,
        )
        ephemeris = rust_ephem.GroundEphemeris(
            latitude=34.0,
            longitude=-118.0,
            height=100.0,
            begin=datetime(2026, 11, 1, 5, 30, tzinfo=timezone.utc),
            end=datetime(2026, 11, 1, 6, 30, tzinfo=timezone.utc),
            step_size=900,
        )
        limits = SiteConditionsConstraint(max_seeing_arcsec=0.8, samples=[sample])
        # Samples at 05:30, 05:45, 06:00, 06:15 and 06:30 UTC; the period is
        # 05:45 (inclusive) to 06:15 (exclusive).
        np.testing.assert_array_equal(
            _mask(limits, ephemeris), [True, False, False, True, True]
        )

    def test_sample_needs_timezone(self) -> None:
        with pytest.raises(ValidationError):
            SiteConditionSample(
                valid_from=datetime(2024, 3, 20, 3, 0, 0),
                valid_until=datetime(2024, 3, 20, 4, 0, 0),
                seeing_arcsec=0.7,
            )

    @pytest.mark.parametrize(
        "quantities",
        [{"seeing_arcsec": 0.0}, {"seeing_arcsec": -1.0}, {"pwv_mm": -0.1}],
    )
    def test_sample_rejects_bad_values(self, quantities: dict[str, float]) -> None:
        with pytest.raises(ValidationError):
            _sample(0.0, 1.0, **quantities)

    def test_native_rejects_bad_payloads(self) -> None:
        for payload in (
            {"type": "site_conditions"},
            {"type": "site_conditions", "max_seeing_arcsec": 0.0},
            {"type": "site_conditions", "min_transparency": "hazy"},
            {
                "type": "site_conditions",
                "max_pwv_mm": 2.0,
                "samples": [
                    {
                        "valid_from": "2024-03-20T04:00:00Z",
                        "valid_until": "2024-03-20T03:00:00Z",
                        "pwv_mm": 1.0,
                    }
                ],
            },
        ):
            with pytest.raises(ValueError, match="site_conditions|constraint JSON"):
                Constraint.from_json(json.dumps(payload))


class TestRoundTrip:
    """Units are part of each field name, so they travel with the thresholds."""

    @pytest.mark.parametrize(
        ("limits", "expected"),
        [
            ({"max_seeing_arcsec": 0.8}, {"max_seeing_arcsec": 0.8}),
            ({"min_transparency": "clear"}, {"min_transparency": "clear"}),
            ({"max_pwv_mm": 2.0}, {"max_pwv_mm": 2.0}),
        ],
    )
    def test_single_limit(
        self, limits: dict[str, object], expected: dict[str, object]
    ) -> None:
        constraint = SiteConditionsConstraint(**limits)  # type: ignore[arg-type]
        payload = json.loads(constraint.model_dump_json())
        assert payload["type"] == "site_conditions"
        for name in ("max_seeing_arcsec", "min_transparency", "max_pwv_mm"):
            assert payload[name] == expected.get(name)

        restored = CombinedConstraintConfig.validate_json(constraint.model_dump_json())
        assert isinstance(restored, SiteConditionsConstraint)
        assert restored == constraint

        native = Constraint.from_json(constraint.model_dump_json())
        assert CombinedConstraintConfig.validate_json(native.to_json()) == constraint

    def test_combination_of_limits_with_samples(self) -> None:
        constraint = SiteConditionsConstraint(
            max_seeing_arcsec=0.8,
            min_transparency="clear",
            max_pwv_mm=2.0,
            site="cerro-example",
            samples=[
                _sample(
                    0.0,
                    2.0,
                    seeing_arcsec=0.7,
                    transparency="photometric",
                    pwv_mm=1.5,
                    site="cerro-example",
                    source="measured",
                ),
                _sample(2.0, 4.0, seeing_arcsec=0.9, source="forecast"),
            ],
        )
        payload = json.loads(constraint.model_dump_json())
        assert payload["max_seeing_arcsec"] == 0.8
        assert payload["min_transparency"] == "clear"
        assert payload["max_pwv_mm"] == 2.0
        assert payload["site"] == "cerro-example"
        assert payload["samples"][0]["valid_from"] == "2024-03-20T03:00:00Z"
        assert payload["samples"][0]["valid_until"] == "2024-03-20T05:00:00Z"
        assert payload["samples"][0]["source"] == "measured"
        assert payload["samples"][1]["seeing_arcsec"] == 0.9

        restored = CombinedConstraintConfig.validate_json(constraint.model_dump_json())
        assert restored == constraint

        native = Constraint.from_json(constraint.model_dump_json())
        again = Constraint.from_json(native.to_json())
        assert CombinedConstraintConfig.validate_json(again.to_json()) == constraint

    def test_combination_as_separate_constraints(self) -> None:
        """Independent limits can also be combined with operators."""
        seeing = SiteConditionsConstraint(max_seeing_arcsec=0.8)
        pwv = SiteConditionsConstraint(max_pwv_mm=2.0)
        combined = seeing | pwv
        restored = CombinedConstraintConfig.validate_json(combined.model_dump_json())
        assert restored == combined

    def test_toml_round_trip(self) -> None:
        from rust_ephem.constraint_toml import parse_constraint_toml

        constraint = SiteConditionsConstraint(
            max_seeing_arcsec=0.8,
            max_pwv_mm=2.0,
            site="cerro-example",
            samples=[
                _sample(0.0, 2.0, seeing_arcsec=0.7, source="measured"),
                _sample(1.0, 2.0, pwv_mm=1.5),
            ],
        )
        assert parse_constraint_toml(constraint.to_toml()) == constraint
        combined = constraint | SunConstraint(min_angle=45.0)
        assert parse_constraint_toml(combined.to_toml()) == combined

    def test_offset_timezone_names_the_same_instant(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        plus_two = timezone(timedelta(hours=2))
        utc = SiteConditionsConstraint(
            max_seeing_arcsec=0.8, samples=[_sample(1.0, 2.0, seeing_arcsec=0.7)]
        )
        offset = SiteConditionsConstraint(
            max_seeing_arcsec=0.8,
            samples=[
                SiteConditionSample(
                    valid_from=(NIGHT_START + HOUR).astimezone(plus_two),
                    valid_until=(NIGHT_START + 2 * HOUR).astimezone(plus_two),
                    seeing_arcsec=0.7,
                )
            ],
        )
        np.testing.assert_array_equal(_mask(utc, night), _mask(offset, night))


class TestLimits:
    """The examples from the requirement table."""

    @pytest.mark.parametrize(
        ("seeing", "passes"), [(0.5, True), (0.8, True), (0.9, False)]
    )
    def test_seeing(
        self, night: rust_ephem.GroundEphemeris, seeing: float, passes: bool
    ) -> None:
        constraint = SiteConditionsConstraint(
            max_seeing_arcsec=0.8, samples=[_whole_night(seeing_arcsec=seeing)]
        )
        result = _evaluate(constraint, night)
        assert result.all_satisfied is passes
        np.testing.assert_array_equal(_value(result, "seeing_arcsec"), seeing)
        assert not _value(result, "seeing_missing").any()

    @pytest.mark.parametrize(
        ("transparency", "passes"),
        [("thin_cloud", False), ("clear", True), ("photometric", True)],
    )
    def test_transparency(
        self, night: rust_ephem.GroundEphemeris, transparency: str, passes: bool
    ) -> None:
        constraint = SiteConditionsConstraint(
            min_transparency="clear",
            samples=[_whole_night(transparency=transparency)],
        )
        assert _evaluate(constraint, night).all_satisfied is passes

    def test_transparency_scale_order(self, night: rust_ephem.GroundEphemeris) -> None:
        ranks = []
        for level in ("thin_cloud", "clear", "photometric"):
            constraint = SiteConditionsConstraint(
                min_transparency="thin_cloud",
                samples=[_whole_night(transparency=level)],
            )
            result = _evaluate(constraint, night)
            assert result.all_satisfied
            ranks.append(float(_value(result, "transparency_rank")[0]))
        assert ranks == [0.0, 1.0, 2.0]

        photometric_only = SiteConditionsConstraint(
            min_transparency="photometric", samples=[_whole_night(transparency="clear")]
        )
        assert not _evaluate(photometric_only, night).all_satisfied

    @pytest.mark.parametrize(
        ("pwv", "passes"), [(1.0, True), (2.0, True), (2.1, False)]
    )
    def test_pwv(
        self, night: rust_ephem.GroundEphemeris, pwv: float, passes: bool
    ) -> None:
        constraint = SiteConditionsConstraint(
            max_pwv_mm=2.0, samples=[_whole_night(pwv_mm=pwv)]
        )
        result = _evaluate(constraint, night)
        assert result.all_satisfied is passes
        np.testing.assert_array_equal(_value(result, "pwv_mm"), pwv)

    def test_combined_limits_need_every_limit_met(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        limits = SiteConditionsConstraint(
            max_seeing_arcsec=0.8, min_transparency="clear", max_pwv_mm=2.0
        )
        good = {"seeing_arcsec": 0.8, "transparency": "clear", "pwv_mm": 2.0}
        assert _evaluate(
            limits.with_samples([_whole_night(**good)]), night
        ).all_satisfied
        for worse in (
            {"seeing_arcsec": 0.9},
            {"transparency": "thin_cloud"},
            {"pwv_mm": 2.1},
        ):
            sample = _whole_night(**{**good, **worse})
            assert not _evaluate(limits.with_samples([sample]), night).all_satisfied

    def test_unlimited_quantities_are_not_checked(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        """A photometric calibration accepts poor seeing."""
        constraint = SiteConditionsConstraint(
            min_transparency="photometric",
            samples=[_whole_night(seeing_arcsec=2.5, transparency="photometric")],
        )
        assert _evaluate(constraint, night).all_satisfied


class TestConditionsChangeOverANight:
    def test_two_samples_give_different_results(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        """Good seeing for the first two hours, poor seeing afterwards."""
        constraint = SiteConditionsConstraint(
            max_seeing_arcsec=0.8,
            site="cerro-example",
            samples=[
                _sample(0.0, 2.0, seeing_arcsec=0.7, site="cerro-example"),
                _sample(2.0, 5.0, seeing_arcsec=1.1, site="cerro-example"),
            ],
        )
        result = _evaluate(constraint, night)
        violated = np.asarray(result.constraint_array, dtype=bool)
        hours = np.array(
            [(t - NIGHT_START).total_seconds() / 3600.0 for t in result.timestamps]
        )
        np.testing.assert_array_equal(violated, hours >= 2.0)
        np.testing.assert_array_equal(
            _value(result, "seeing_arcsec"), np.where(hours < 2.0, 0.7, 1.1)
        )
        assert len(result.violations) == 1
        assert result.violations[0].start_time == NIGHT_START + 2 * HOUR

        early = constraint.evaluate(night, 0.0, 0.0, times=NIGHT_START + HOUR)
        late = constraint.evaluate(night, 0.0, 0.0, times=NIGHT_START + 3 * HOUR)
        assert early.all_satisfied and not late.all_satisfied

    def test_with_samples_re_evaluates_the_same_limits(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        limits = SiteConditionsConstraint(max_pwv_mm=2.0, site="cerro-example")
        dry = limits.with_samples([_whole_night(pwv_mm=1.2)])
        wet = limits.with_samples([_whole_night(pwv_mm=3.4)])
        assert dry.max_pwv_mm == wet.max_pwv_mm == 2.0
        assert dry.site == "cerro-example"
        assert limits.samples == []
        assert _evaluate(dry, night).all_satisfied
        assert not _evaluate(wet, night).all_satisfied

    def test_with_samples_keeps_every_other_field(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        """Fields are carried over by the model, not from a fixed list."""

        class Annotated(SiteConditionsConstraint):
            note: str = ""

        limits = Annotated(
            max_seeing_arcsec=0.8,
            min_transparency="clear",
            max_pwv_mm=2.0,
            site="cerro-example",
            note="programme A",
        )
        samples = [_whole_night(seeing_arcsec=0.7, transparency="clear", pwv_mm=1.2)]
        refreshed = limits.with_samples(samples)
        assert isinstance(refreshed, Annotated)
        assert refreshed.note == "programme A"
        assert refreshed.model_dump(exclude={"samples"}) == limits.model_dump(
            exclude={"samples"}
        )
        assert refreshed.samples == samples

    def test_with_samples_after_evaluation_uses_fresh_native_state(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        wet = SiteConditionsConstraint(
            max_pwv_mm=2.0, samples=[_whole_night(pwv_mm=3.4)]
        )
        assert not _evaluate(wet, night).all_satisfied
        assert _mask(wet, night).all()

        dry = wet.with_samples([_whole_night(pwv_mm=1.2)])
        assert _evaluate(dry, night).all_satisfied
        assert not _mask(dry, night).any()
        # The original is unchanged.
        assert not _evaluate(wet, night).all_satisfied

    def test_with_samples_keeps_a_preferred_status(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        """A preferred limit stays preferred when its samples are refreshed."""
        as_preferred = getattr(SiteConditionsConstraint, "as_preferred", None)
        if as_preferred is None:
            pytest.skip("constraints carry no status in this build")
        wet = SiteConditionsConstraint(
            max_pwv_mm=2.0, samples=[_whole_night(pwv_mm=3.4)]
        )
        assert not _evaluate(wet, night).all_satisfied
        preferred = as_preferred(wet)
        assert not _evaluate(preferred, night).all_satisfied

        dry = preferred.with_samples([_whole_night(pwv_mm=1.2)])
        assert dry.model_dump()["status"] == "preferred"
        assert json.loads(dry.model_dump_json())["status"] == "preferred"
        assert _evaluate(dry, night).all_satisfied
        assert not _mask(dry, night).any()
        assert not _evaluate(preferred, night).all_satisfied

    def test_most_recent_valid_sample_wins(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        constraint = SiteConditionsConstraint(
            max_seeing_arcsec=0.8,
            samples=[
                _sample(0.0, 5.0, seeing_arcsec=0.7),
                # A newer measurement supersedes the older one while it is valid.
                _sample(1.0, 2.0, seeing_arcsec=1.5),
            ],
        )
        result = _evaluate(constraint, night)
        hours = np.array(
            [(t - NIGHT_START).total_seconds() / 3600.0 for t in result.timestamps]
        )
        np.testing.assert_array_equal(
            np.asarray(result.constraint_array, dtype=bool),
            (hours >= 1.0) & (hours < 2.0),
        )

    def test_quantities_come_from_different_samples(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        constraint = SiteConditionsConstraint(
            max_seeing_arcsec=0.8,
            max_pwv_mm=2.0,
            samples=[
                _whole_night(seeing_arcsec=0.7, source="measured"),
                _whole_night(pwv_mm=1.5, source="forecast"),
            ],
        )
        assert _evaluate(constraint, night).all_satisfied


class TestMissingSamples:
    def test_no_samples_cannot_establish_the_limit(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        result = _evaluate(SiteConditionsConstraint(max_seeing_arcsec=0.8), night)
        assert not result.all_satisfied
        assert np.asarray(result.constraint_array, dtype=bool).all()
        assert _value(result, "seeing_missing").all()
        assert _value(result, "site_conditions_missing").all()
        assert np.isnan(_value(result, "seeing_arcsec")).all()

    def test_seeing_alone_cannot_satisfy_seeing_and_pwv(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        constraint = SiteConditionsConstraint(
            max_seeing_arcsec=0.8,
            max_pwv_mm=2.0,
            samples=[_whole_night(seeing_arcsec=0.7)],
        )
        result = _evaluate(constraint, night)
        assert not result.all_satisfied
        # The report says which quantity is missing, and that seeing is fine.
        assert not _value(result, "seeing_missing").any()
        assert _value(result, "pwv_missing").all()
        assert _value(result, "site_conditions_missing").all()
        np.testing.assert_array_equal(_value(result, "seeing_arcsec"), 0.7)
        assert np.isnan(_value(result, "pwv_mm")).all()

        # The same seeing sample does satisfy a seeing-only requirement.
        seeing_only = SiteConditionsConstraint(
            max_seeing_arcsec=0.8, samples=[_whole_night(seeing_arcsec=0.7)]
        )
        assert _evaluate(seeing_only, night).all_satisfied

    def test_outside_validity_period(self, night: rust_ephem.GroundEphemeris) -> None:
        """Validity is half-open: the start is included and the end is not."""
        constraint = SiteConditionsConstraint(
            max_seeing_arcsec=0.8, samples=[_sample(1.0, 2.0, seeing_arcsec=0.7)]
        )
        result = _evaluate(constraint, night)
        hours = np.array(
            [(t - NIGHT_START).total_seconds() / 3600.0 for t in result.timestamps]
        )
        valid = (hours >= 1.0) & (hours < 2.0)
        violated = np.asarray(result.constraint_array, dtype=bool)
        np.testing.assert_array_equal(violated, ~valid)
        np.testing.assert_array_equal(_value(result, "seeing_missing"), ~valid)
        assert np.isnan(_value(result, "seeing_arcsec")[~valid]).all()
        # Before, during and after the validity period.
        assert len(result.violations) == 2
        assert result.violations[0].end_time == NIGHT_START + 50 * timedelta(minutes=1)
        assert result.violations[1].start_time == NIGHT_START + 2 * HOUR

    def test_missing_is_distinguished_from_exceeded(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        constraint = SiteConditionsConstraint(
            max_seeing_arcsec=0.8, samples=[_sample(0.0, 2.0, seeing_arcsec=1.2)]
        )
        result = _evaluate(constraint, night)
        hours = np.array(
            [(t - NIGHT_START).total_seconds() / 3600.0 for t in result.timestamps]
        )
        assert np.asarray(result.constraint_array, dtype=bool).all()
        missing = _value(result, "seeing_missing").astype(bool)
        np.testing.assert_array_equal(missing, hours >= 2.0)
        np.testing.assert_array_equal(_value(result, "seeing_arcsec")[~missing], 1.2)

    def test_sample_for_another_site_is_ignored(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        limits = SiteConditionsConstraint(max_seeing_arcsec=0.8, site="north")
        other = limits.with_samples([_whole_night(seeing_arcsec=0.7, site="south")])
        same = limits.with_samples([_whole_night(seeing_arcsec=0.7, site="north")])
        unnamed = limits.with_samples([_whole_night(seeing_arcsec=0.7)])
        other_result = _evaluate(other, night)
        assert not other_result.all_satisfied
        assert _value(other_result, "seeing_missing").all()
        assert _evaluate(same, night).all_satisfied
        assert _evaluate(unnamed, night).all_satisfied

    def test_unlimited_quantity_is_never_reported_missing(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        constraint = SiteConditionsConstraint(
            max_seeing_arcsec=0.8, samples=[_whole_night(seeing_arcsec=0.7)]
        )
        result = _evaluate(constraint, night)
        assert not _value(result, "pwv_missing").any()
        assert not _value(result, "transparency_missing").any()
        assert not _value(result, "site_conditions_missing").any()


class TestEvaluationPaths:
    def _constraint(self) -> SiteConditionsConstraint:
        return SiteConditionsConstraint(
            max_seeing_arcsec=0.8,
            samples=[
                _sample(0.0, 2.0, seeing_arcsec=0.7),
                _sample(2.0, 3.0, seeing_arcsec=1.1),
            ],
        )

    def test_batch_matches_single_and_ignores_target(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        constraint = self._constraint()
        mask = _mask(constraint, night)
        batch = constraint.in_constraint_batch(night, [0.0, 123.0], [0.0, -45.0])
        np.testing.assert_array_equal(batch[0], mask)
        np.testing.assert_array_equal(batch[1], mask)

    def test_native_matches_model(self, night: rust_ephem.GroundEphemeris) -> None:
        constraint = self._constraint()
        native = Constraint.from_json(constraint.model_dump_json())
        np.testing.assert_array_equal(
            native.in_constraint_batch(night, [0.0], [0.0])[0], _mask(constraint, night)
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
        conditions = self._constraint()
        sun = SunConstraint(min_angle=45.0)
        ras, decs = [0.0, 180.0], [0.0, 30.0]
        combined = (conditions | sun).in_constraint_batch(night, ras, decs)
        expected = conditions.in_constraint_batch(
            night, ras, decs
        ) | sun.in_constraint_batch(night, ras, decs)
        np.testing.assert_array_equal(combined, expected)
