"""
Test suite for SiteConditionsConstraint: seeing, transparency and PWV limits.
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
    SiteCondition,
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
) -> SiteCondition:
    return SiteCondition(
        valid_from=NIGHT_START + start_hours * HOUR,
        valid_until=NIGHT_START + end_hours * HOUR,
        **quantities,  # type: ignore[arg-type]
    )


def _whole_night(**quantities: object) -> SiteCondition:
    return _sample(-1.0, 6.0, **quantities)


def _limits(
    samples: Sequence[SiteCondition], **limits: object
) -> SiteConditionsConstraint:
    """Limits with the conditions they are evaluated against attached."""
    constraint = SiteConditionsConstraint(**limits)  # type: ignore[arg-type]
    return constraint.with_site_conditions(samples)


def _samples_json(samples: Sequence[SiteCondition]) -> str:
    """Samples as the JSON array the native constraint takes."""
    return json.dumps(
        [sample.model_dump(mode="json", exclude_none=True) for sample in samples]
    )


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

        sample = SiteCondition(valid_from=before, valid_until=after, seeing_arcsec=0.7)
        with pytest.raises(ValidationError, match="valid_until"):
            SiteCondition(valid_from=after, valid_until=before, seeing_arcsec=0.7)

        # The native validator agrees in both orders.
        native = Constraint.from_json(
            SiteConditionsConstraint(max_seeing_arcsec=0.8).model_dump_json()
        )
        stored = sample.model_dump(mode="json", exclude_none=True)
        native.with_site_conditions(json.dumps([stored]))
        stored["valid_from"], stored["valid_until"] = (
            stored["valid_until"],
            stored["valid_from"],
        )
        with pytest.raises(ValueError, match="valid_until"):
            native.with_site_conditions(json.dumps([stored]))

    def test_sample_across_a_clock_change_covers_its_utc_period(
        self, ensure_planetary_data: None
    ) -> None:
        zone = ZoneInfo("America/New_York")
        sample = SiteCondition(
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
        limits = _limits(max_seeing_arcsec=0.8, samples=[sample])
        # Times at 05:30, 05:45, 06:00, 06:15 and 06:30 UTC; the period is
        # 05:45 (inclusive) to 06:15 (exclusive).
        assert limits.evaluate(ephemeris, 0.0, 0.0, indices=[1, 2]).all_satisfied
        for uncovered in (0, 3, 4):
            with pytest.raises(ValueError, match="no valid sample"):
                limits.evaluate(ephemeris, 0.0, 0.0, indices=[uncovered])

    def test_sample_needs_timezone(self) -> None:
        with pytest.raises(ValidationError):
            SiteCondition(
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
        ):
            with pytest.raises(ValueError, match="site_conditions|constraint JSON"):
                Constraint.from_json(json.dumps(payload))

    def test_native_rejects_bad_samples(self) -> None:
        native = Constraint.from_json(
            json.dumps({"type": "site_conditions", "max_pwv_mm": 2.0})
        )
        reversed_period = {
            "valid_from": "2024-03-20T04:00:00Z",
            "valid_until": "2024-03-20T03:00:00Z",
            "pwv_mm": 1.0,
        }
        no_quantity = {
            "valid_from": "2024-03-20T03:00:00Z",
            "valid_until": "2024-03-20T04:00:00Z",
        }
        for samples, message in (
            ([reversed_period], "valid_until"),
            ([no_quantity], "at least one"),
            ({"pwv_mm": 1.0}, "array"),
        ):
            with pytest.raises(ValueError, match=message):
                native.with_site_conditions(json.dumps(samples))
        with pytest.raises(ValueError, match="Invalid JSON"):
            native.with_site_conditions("not json")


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

    def test_combination_of_limits(self) -> None:
        constraint = SiteConditionsConstraint(
            max_seeing_arcsec=0.8,
            min_transparency="clear",
            max_pwv_mm=2.0,
            site="cerro-example",
        )
        payload = json.loads(constraint.model_dump_json())
        assert payload == {
            "status": "required",
            "type": "site_conditions",
            "max_seeing_arcsec": 0.8,
            "min_transparency": "clear",
            "max_pwv_mm": 2.0,
            "site": "cerro-example",
            "without_samples": "raise",
        }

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
            max_seeing_arcsec=0.8, max_pwv_mm=2.0, site="cerro-example"
        )
        assert parse_constraint_toml(constraint.to_toml()) == constraint
        combined = constraint | SunConstraint(min_angle=45.0)
        assert parse_constraint_toml(combined.to_toml()) == combined

    def test_offset_timezone_names_the_same_instant(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        plus_two = timezone(timedelta(hours=2))
        poor = _whole_night(seeing_arcsec=1.5)
        utc = _limits(
            max_seeing_arcsec=0.8, samples=[poor, _sample(1.0, 2.0, seeing_arcsec=0.7)]
        )
        offset = _limits(
            max_seeing_arcsec=0.8,
            samples=[
                poor,
                SiteCondition(
                    valid_from=(NIGHT_START + HOUR).astimezone(plus_two),
                    valid_until=(NIGHT_START + 2 * HOUR).astimezone(plus_two),
                    seeing_arcsec=0.7,
                ),
            ],
        )
        hours = np.arange(25) / 6.0
        np.testing.assert_array_equal(_mask(utc, night), (hours < 1.0) | (hours >= 2.0))
        np.testing.assert_array_equal(_mask(utc, night), _mask(offset, night))


class TestLimits:
    """The examples from the requirement table."""

    @pytest.mark.parametrize(
        ("seeing", "passes"), [(0.5, True), (0.8, True), (0.9, False)]
    )
    def test_seeing(
        self, night: rust_ephem.GroundEphemeris, seeing: float, passes: bool
    ) -> None:
        constraint = _limits(
            max_seeing_arcsec=0.8, samples=[_whole_night(seeing_arcsec=seeing)]
        )
        result = _evaluate(constraint, night)
        assert result.all_satisfied is passes
        np.testing.assert_array_equal(_value(result, "seeing_arcsec"), seeing)

    @pytest.mark.parametrize(
        ("transparency", "passes"),
        [("thin_cloud", False), ("clear", True), ("photometric", True)],
    )
    def test_transparency(
        self, night: rust_ephem.GroundEphemeris, transparency: str, passes: bool
    ) -> None:
        constraint = _limits(
            min_transparency="clear",
            samples=[_whole_night(transparency=transparency)],
        )
        assert _evaluate(constraint, night).all_satisfied is passes

    def test_transparency_scale_order(self, night: rust_ephem.GroundEphemeris) -> None:
        ranks = []
        for level in ("thin_cloud", "clear", "photometric"):
            constraint = _limits(
                min_transparency="thin_cloud",
                samples=[_whole_night(transparency=level)],
            )
            result = _evaluate(constraint, night)
            assert result.all_satisfied
            ranks.append(float(_value(result, "transparency_rank")[0]))
        assert ranks == [0.0, 1.0, 2.0]

        photometric_only = _limits(
            min_transparency="photometric", samples=[_whole_night(transparency="clear")]
        )
        assert not _evaluate(photometric_only, night).all_satisfied

    @pytest.mark.parametrize(
        ("pwv", "passes"), [(1.0, True), (2.0, True), (2.1, False)]
    )
    def test_pwv(
        self, night: rust_ephem.GroundEphemeris, pwv: float, passes: bool
    ) -> None:
        constraint = _limits(max_pwv_mm=2.0, samples=[_whole_night(pwv_mm=pwv)])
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
            limits.with_site_conditions([_whole_night(**good)]), night
        ).all_satisfied
        for worse in (
            {"seeing_arcsec": 0.9},
            {"transparency": "thin_cloud"},
            {"pwv_mm": 2.1},
        ):
            sample = _whole_night(**{**good, **worse})
            assert not _evaluate(
                limits.with_site_conditions([sample]), night
            ).all_satisfied

    def test_unlimited_quantities_are_not_checked(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        """A photometric calibration accepts poor seeing."""
        constraint = _limits(
            min_transparency="photometric",
            samples=[_whole_night(seeing_arcsec=2.5, transparency="photometric")],
        )
        assert _evaluate(constraint, night).all_satisfied


class TestConditionsChangeOverANight:
    def test_two_samples_give_different_results(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        """Good seeing for the first two hours, poor seeing afterwards."""
        constraint = _limits(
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

    def test_new_conditions_re_evaluate_the_same_limits(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        limits = SiteConditionsConstraint(max_pwv_mm=2.0, site="cerro-example")
        dry = limits.with_site_conditions([_whole_night(pwv_mm=1.2)])
        wet = limits.with_site_conditions([_whole_night(pwv_mm=3.4)])
        assert dry.max_pwv_mm == wet.max_pwv_mm == 2.0
        assert dry.site == "cerro-example"
        assert limits.samples == ()
        assert _evaluate(dry, night).all_satisfied
        assert not _evaluate(wet, night).all_satisfied

    def test_attaching_conditions_keeps_every_field(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        """The copy is the same model with the same fields, a subclass's too."""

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
        refreshed = limits.with_site_conditions(samples)
        assert isinstance(refreshed, Annotated)
        assert refreshed.note == "programme A"
        assert refreshed.model_dump() == limits.model_dump()
        assert refreshed.samples == tuple(samples)
        assert limits.samples == ()

    def test_new_conditions_after_evaluation_use_fresh_native_state(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        wet = _limits(max_pwv_mm=2.0, samples=[_whole_night(pwv_mm=3.4)])
        assert not _evaluate(wet, night).all_satisfied
        assert _mask(wet, night).all()

        dry = wet.with_site_conditions([_whole_night(pwv_mm=1.2)])
        assert _evaluate(dry, night).all_satisfied
        assert not _mask(dry, night).any()
        # The original is unchanged.
        assert not _evaluate(wet, night).all_satisfied

    def test_attaching_conditions_keeps_a_preferred_status(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        """A preferred limit stays preferred when its conditions are replaced."""
        as_preferred = getattr(SiteConditionsConstraint, "as_preferred", None)
        if as_preferred is None:
            pytest.skip("constraints carry no status in this build")
        wet = _limits(max_pwv_mm=2.0, samples=[_whole_night(pwv_mm=3.4)])
        assert not _evaluate(wet, night).all_satisfied
        preferred = as_preferred(wet)
        assert not _evaluate(preferred, night).all_satisfied

        dry = preferred.with_site_conditions([_whole_night(pwv_mm=1.2)])
        assert dry.model_dump()["status"] == "preferred"
        assert json.loads(dry.model_dump_json())["status"] == "preferred"
        assert _evaluate(dry, night).all_satisfied
        assert not _mask(dry, night).any()
        assert not _evaluate(preferred, night).all_satisfied

    def test_most_recent_valid_sample_wins(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        constraint = _limits(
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
        constraint = _limits(
            max_seeing_arcsec=0.8,
            max_pwv_mm=2.0,
            samples=[
                _whole_night(seeing_arcsec=0.7, source="measured"),
                _whole_night(pwv_mm=1.5, source="forecast"),
            ],
        )
        assert _evaluate(constraint, night).all_satisfied


class TestMissingSamples:
    """Evaluating a time no valid sample covers is an error, not a violation."""

    COVERED = tuple(range(6, 12))  # 04:00 to 04:50, inside a 04:00-05:00 sample

    def test_no_samples_is_an_error(self, night: rust_ephem.GroundEphemeris) -> None:
        limits = SiteConditionsConstraint(max_seeing_arcsec=0.8)
        with pytest.raises(ValueError, match="no site conditions were supplied") as e:
            _evaluate(limits, night)
        message = str(e.value)
        assert "SiteConditionsConstraint(max_seeing=0.8arcsec)" in message
        assert "provides seeing_arcsec at 25 of 25 evaluated times" in message
        assert "first 2024-03-20T03:00:00Z, last 2024-03-20T07:00:00Z" in message
        assert "with_site_conditions(samples)" in message

    def test_every_evaluation_path_raises(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        limits = SiteConditionsConstraint(max_seeing_arcsec=0.8)
        native = Constraint.from_json(limits.model_dump_json())
        match = "no site conditions were supplied"
        with pytest.raises(ValueError, match=match):
            limits.evaluate(night, 0.0, 0.0)
        with pytest.raises(ValueError, match=match):
            limits.in_constraint_batch(night, [0.0, 10.0], [0.0, 5.0])
        with pytest.raises(ValueError, match=match):
            limits.evaluate_batch(night, [0.0, 10.0], [0.0, 5.0])
        with pytest.raises(ValueError, match=match):
            limits.in_constraint(NIGHT_START + HOUR, night, 0.0, 0.0)
        with pytest.raises(ValueError, match=match):
            native.evaluate(night, 0.0, 0.0)
        with pytest.raises(ValueError, match=match):
            native.in_constraint_batch(night, [0.0], [0.0])

    def test_a_combination_raises_too(self, night: rust_ephem.GroundEphemeris) -> None:
        """Another term cannot hide that the conditions were not supplied."""
        limits = SiteConditionsConstraint(max_seeing_arcsec=0.8)
        sun = SunConstraint(min_angle=45.0)
        for tree in (limits | sun, limits & sun, sun | limits, sun & limits, ~limits):
            with pytest.raises(ValueError, match="no site conditions were supplied"):
                tree.in_constraint_batch(night, [0.0, 180.0], [0.0, 30.0])
            with pytest.raises(ValueError, match="no site conditions were supplied"):
                tree.evaluate(night, 180.0, 30.0)

    def test_seeing_alone_cannot_satisfy_seeing_and_pwv(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        constraint = _limits(
            max_seeing_arcsec=0.8,
            max_pwv_mm=2.0,
            samples=[_whole_night(seeing_arcsec=0.7)],
        )
        # The error names the quantity that is missing, and only that one.
        with pytest.raises(ValueError, match="provides pwv_mm at 25 of 25") as e:
            _evaluate(constraint, night)
        assert "seeing_arcsec" not in str(e.value)
        assert "the 1 supplied sample(s) do not cover them" in str(e.value)

        # The same seeing sample does satisfy a seeing-only requirement.
        seeing_only = _limits(
            max_seeing_arcsec=0.8, samples=[_whole_night(seeing_arcsec=0.7)]
        )
        assert _evaluate(seeing_only, night).all_satisfied

    def test_outside_validity_period(self, night: rust_ephem.GroundEphemeris) -> None:
        """Validity is half-open: the start is included and the end is not."""
        constraint = _limits(
            max_seeing_arcsec=0.8, samples=[_sample(1.0, 2.0, seeing_arcsec=0.7)]
        )
        with pytest.raises(ValueError, match="at 19 of 25 evaluated times") as e:
            _evaluate(constraint, night)
        assert "first 2024-03-20T03:00:00Z, last 2024-03-20T07:00:00Z" in str(e.value)

        # The times the sample covers evaluate.
        inside = constraint.evaluate(night, 0.0, 0.0, indices=list(self.COVERED))
        assert inside.all_satisfied
        np.testing.assert_array_equal(_value(inside, "seeing_arcsec"), 0.7)
        assert not constraint.in_constraint_batch(
            night, [0.0], [0.0], indices=list(self.COVERED)
        ).any()
        # The instant before the start and the end itself are not covered.
        for index in (5, 12):
            with pytest.raises(ValueError, match="at 1 of 1 evaluated times"):
                constraint.evaluate(night, 0.0, 0.0, indices=[index])

    def test_a_gap_between_samples_is_an_error(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        constraint = _limits(
            max_seeing_arcsec=0.8,
            samples=[
                _sample(-1.0, 1.0, seeing_arcsec=0.7),
                _sample(2.0, 6.0, seeing_arcsec=0.7),
            ],
        )
        with pytest.raises(ValueError, match="at 6 of 25 evaluated times") as e:
            _evaluate(constraint, night)
        assert "first 2024-03-20T04:00:00Z, last 2024-03-20T04:50:00Z" in str(e.value)
        assert "the 2 supplied sample(s) do not cover them" in str(e.value)

    def test_poor_conditions_are_a_violation_not_an_error(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        constraint = _limits(
            max_seeing_arcsec=0.8, samples=[_whole_night(seeing_arcsec=1.2)]
        )
        result = _evaluate(constraint, night)
        assert not result.all_satisfied
        assert np.asarray(result.constraint_array, dtype=bool).all()
        np.testing.assert_array_equal(_value(result, "seeing_arcsec"), 1.2)

    def test_sample_for_another_site_is_ignored(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        limits = SiteConditionsConstraint(max_seeing_arcsec=0.8, site="north")
        other = limits.with_site_conditions(
            [_whole_night(seeing_arcsec=0.7, site="south")]
        )
        same = limits.with_site_conditions(
            [_whole_night(seeing_arcsec=0.7, site="north")]
        )
        unnamed = limits.with_site_conditions([_whole_night(seeing_arcsec=0.7)])
        with pytest.raises(ValueError, match="no valid sample for site 'north'"):
            _evaluate(other, night)
        assert _evaluate(same, night).all_satisfied
        assert _evaluate(unnamed, night).all_satisfied

    def test_a_quantity_without_a_limit_needs_no_sample(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        constraint = _limits(
            max_seeing_arcsec=0.8, samples=[_whole_night(seeing_arcsec=0.7)]
        )
        result = _evaluate(constraint, night)
        assert result.all_satisfied
        assert set(result.constraint_values) == {
            "seeing_arcsec",
            "transparency_rank",
            "pwv_mm",
            "site_conditions_bypassed",
        }
        assert not _value(result, "site_conditions_bypassed").any()
        assert np.isnan(_value(result, "pwv_mm")).all()
        assert np.isnan(_value(result, "transparency_rank")).all()

    def test_a_baseline_sample_supplies_assumed_conditions(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        """Assumed conditions for the period, overridden by what is measured."""
        baseline = _whole_night(
            seeing_arcsec=0.8, transparency="clear", pwv_mm=1.8, source="forecast"
        )
        measured = _sample(1.0, 2.0, seeing_arcsec=1.3, source="measured")
        limits = SiteConditionsConstraint(
            max_seeing_arcsec=0.8, min_transparency="clear", max_pwv_mm=2.0
        )
        assert _evaluate(limits.with_site_conditions([baseline]), night).all_satisfied

        result = _evaluate(limits.with_site_conditions([baseline, measured]), night)
        hours = np.arange(25) / 6.0
        measured_hour = (hours >= 1.0) & (hours < 2.0)
        np.testing.assert_array_equal(
            np.asarray(result.constraint_array, dtype=bool), measured_hour
        )
        np.testing.assert_array_equal(
            _value(result, "seeing_arcsec"), np.where(measured_hour, 1.3, 0.8)
        )
        # The quantities the measurement lacks still come from the baseline.
        np.testing.assert_array_equal(_value(result, "pwv_mm"), 1.8)
        np.testing.assert_array_equal(_value(result, "transparency_rank"), 1.0)


class TestCurrentConditions:
    """The simple use: one undated condition, passed on its own."""

    def test_a_single_condition_is_accepted(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        limits = SiteConditionsConstraint(max_seeing_arcsec=0.8, max_pwv_mm=2.0)
        now = SiteCondition(seeing_arcsec=0.7, pwv_mm=1.5)
        attached = limits.with_site_conditions(now)
        assert attached.samples == (now,)
        assert attached.samples == limits.with_site_conditions([now]).samples
        result = _evaluate(attached, night)
        assert result.all_satisfied
        np.testing.assert_array_equal(_value(result, "seeing_arcsec"), 0.7)
        np.testing.assert_array_equal(_value(result, "pwv_mm"), 1.5)

        poor = SiteCondition(seeing_arcsec=1.2, pwv_mm=1.5)
        assert not _evaluate(limits.with_site_conditions(poor), night).all_satisfied

    def test_a_single_condition_reaches_a_combination(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        sun = SunConstraint(min_angle=45.0)
        tree = SiteConditionsConstraint(max_seeing_arcsec=0.8) | sun
        ras, decs = [0.0, 180.0], [0.0, 30.0]
        np.testing.assert_array_equal(
            tree.with_site_conditions(
                SiteCondition(seeing_arcsec=0.7)
            ).in_constraint_batch(night, ras, decs),
            sun.in_constraint_batch(night, ras, decs),
        )
        assert (
            tree.with_site_conditions(SiteCondition(seeing_arcsec=1.2))
            .in_constraint_batch(night, ras, decs)
            .all()
        )

    def test_a_missing_quantity_raises(self, night: rust_ephem.GroundEphemeris) -> None:
        limits = SiteConditionsConstraint(max_seeing_arcsec=0.8, max_pwv_mm=2.0)
        with pytest.raises(ValueError, match="provides pwv_mm"):
            _evaluate(
                limits.with_site_conditions(SiteCondition(seeing_arcsec=0.7)), night
            )


class TestBaselineThatCannotExpire:
    """A sample with no validity period holds at every time."""

    def _limits(self) -> SiteConditionsConstraint:
        return SiteConditionsConstraint(
            max_seeing_arcsec=0.8, min_transparency="clear", max_pwv_mm=2.0
        )

    def _baseline(self) -> SiteCondition:
        return SiteCondition(
            seeing_arcsec=0.8, transparency="clear", pwv_mm=1.8, source="forecast"
        )

    def test_bounds_are_optional(self) -> None:
        baseline = self._baseline()
        assert baseline.valid_from is None and baseline.valid_until is None
        assert baseline.model_dump(mode="json", exclude_none=True) == {
            "seeing_arcsec": 0.8,
            "transparency": "clear",
            "pwv_mm": 1.8,
            "source": "forecast",
        }
        # A quantity is still required, and a bound given must still be aware.
        with pytest.raises(ValidationError, match="at least one"):
            SiteCondition()
        with pytest.raises(ValidationError):
            SiteCondition(valid_from=datetime(2024, 3, 20, 3), seeing_arcsec=0.7)

    def test_covers_any_time(self, ensure_planetary_data: None) -> None:
        constraint = self._limits().with_site_conditions([self._baseline()])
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
            result = _evaluate(constraint, ephemeris)
            assert result.all_satisfied
            np.testing.assert_array_equal(_value(result, "seeing_arcsec"), 0.8)
            assert not _value(result, "site_conditions_bypassed").any()

    def test_any_dated_sample_overrides_it(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        measured = _sample(1.0, 2.0, seeing_arcsec=1.3, source="measured")
        hours = np.arange(25) / 6.0
        measured_hour = (hours >= 1.0) & (hours < 2.0)
        # The order the samples are listed in does not matter.
        for samples in ([self._baseline(), measured], [measured, self._baseline()]):
            result = _evaluate(self._limits().with_site_conditions(samples), night)
            np.testing.assert_array_equal(
                np.asarray(result.constraint_array, dtype=bool), measured_hour
            )
            np.testing.assert_array_equal(
                _value(result, "seeing_arcsec"), np.where(measured_hour, 1.3, 0.8)
            )
            # The quantities the measurement lacks still come from the baseline.
            np.testing.assert_array_equal(_value(result, "pwv_mm"), 1.8)

    def test_a_sample_from_long_ago_still_overrides_it(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        old = SiteCondition(
            valid_from=datetime(1990, 1, 1, tzinfo=timezone.utc),
            valid_until=NIGHT_START + 6 * HOUR,
            seeing_arcsec=1.3,
        )
        result = _evaluate(
            self._limits().with_site_conditions([self._baseline(), old]), night
        )
        np.testing.assert_array_equal(_value(result, "seeing_arcsec"), 1.3)

    def test_two_baselines_the_later_listed_wins(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        first = SiteCondition(seeing_arcsec=0.5)
        second = SiteCondition(seeing_arcsec=1.5)
        limits = SiteConditionsConstraint(max_seeing_arcsec=0.8)
        assert not _evaluate(
            limits.with_site_conditions([first, second]), night
        ).all_satisfied
        assert _evaluate(
            limits.with_site_conditions([second, first]), night
        ).all_satisfied

    def test_one_open_end(self, night: rust_ephem.GroundEphemeris) -> None:
        limits = SiteConditionsConstraint(max_seeing_arcsec=0.8)
        from_now_on = SiteCondition(valid_from=NIGHT_START + HOUR, seeing_arcsec=0.7)
        with pytest.raises(ValueError, match="at 6 of 25 evaluated times"):
            _evaluate(limits.with_site_conditions([from_now_on]), night)
        assert (
            limits.with_site_conditions([from_now_on])
            .evaluate(night, 0.0, 0.0, indices=list(range(6, 25)))
            .all_satisfied
        )

        until_then = SiteCondition(valid_until=NIGHT_START + HOUR, seeing_arcsec=0.7)
        with pytest.raises(ValueError, match="at 19 of 25 evaluated times"):
            _evaluate(limits.with_site_conditions([until_then]), night)
        # Together they cover the night.
        assert _evaluate(
            limits.with_site_conditions([until_then, from_now_on]), night
        ).all_satisfied

    def test_a_quantity_the_baseline_leaves_out_still_raises(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        seeing_only = SiteCondition(seeing_arcsec=0.7)
        with pytest.raises(ValueError, match="provides transparency, pwv_mm"):
            _evaluate(self._limits().with_site_conditions([seeing_only]), night)

    def test_a_baseline_for_another_site_is_ignored(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        limits = SiteConditionsConstraint(max_seeing_arcsec=0.8, site="north")
        south = SiteCondition(seeing_arcsec=0.7, site="south")
        with pytest.raises(ValueError, match="for site 'north'"):
            _evaluate(limits.with_site_conditions([south]), night)

    def test_a_baseline_counts_as_samples_supplied(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        """With a baseline the limits are judged, never bypassed."""
        limits = SiteConditionsConstraint(max_seeing_arcsec=0.8, without_samples="pass")
        poor = limits.with_site_conditions([SiteCondition(seeing_arcsec=1.5)])
        result = _evaluate(poor, night)
        assert not result.all_satisfied
        assert not _value(result, "site_conditions_bypassed").any()

    def test_native_takes_a_baseline(self, night: rust_ephem.GroundEphemeris) -> None:
        native = Constraint.from_json(
            SiteConditionsConstraint(max_seeing_arcsec=0.8).model_dump_json()
        )
        good = native.with_site_conditions(json.dumps([{"seeing_arcsec": 0.7}]))
        assert not good.in_constraint_batch(night, [0.0], [0.0]).any()
        poor = native.with_site_conditions(_samples_json([self._baseline()]))
        assert not poor.in_constraint_batch(night, [0.0], [0.0]).any()
        with pytest.raises(ValueError, match="at least one of"):
            native.with_site_conditions(json.dumps([{}]))


class TestBypassWithoutSamples:
    """without_samples="pass" skips the limits when nothing was supplied."""

    RAS, DECS = [0.0, 180.0], [0.0, 30.0]

    def _limits(self) -> SiteConditionsConstraint:
        return SiteConditionsConstraint(
            max_seeing_arcsec=0.8, max_pwv_mm=2.0, without_samples="pass"
        )

    def test_default_is_to_raise(self) -> None:
        assert SiteConditionsConstraint(max_seeing_arcsec=0.8).without_samples == (
            "raise"
        )
        with pytest.raises(ValidationError):
            SiteConditionsConstraint(
                max_seeing_arcsec=0.8,
                without_samples="ignore",  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="expected `raise` or `pass`"):
            Constraint.from_json(
                json.dumps(
                    {
                        "type": "site_conditions",
                        "max_seeing_arcsec": 0.8,
                        "without_samples": "ignore",
                    }
                )
            )

    def test_the_error_names_the_option(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        with pytest.raises(ValueError, match='without_samples="pass"'):
            _evaluate(SiteConditionsConstraint(max_seeing_arcsec=0.8), night)

    def test_passes_everywhere_without_samples(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        limits = self._limits()
        result = _evaluate(limits, night)
        assert result.all_satisfied
        assert result.violations == []
        assert not np.asarray(result.constraint_array, dtype=bool).any()
        # The result says the limits were not judged.
        assert _value(result, "site_conditions_bypassed").all()
        assert np.isnan(_value(result, "seeing_arcsec")).all()
        assert np.isnan(_value(result, "pwv_mm")).all()
        assert "without_samples=pass" in result.constraint_name

        assert not limits.in_constraint_batch(night, self.RAS, self.DECS).any()
        assert all(r.all_satisfied for r in limits.evaluate_batch(night, [0.0], [0.0]))
        assert not limits.in_constraint(NIGHT_START + HOUR, night, 0.0, 0.0)
        native = Constraint.from_json(limits.model_dump_json())
        assert not native.in_constraint_batch(night, self.RAS, self.DECS).any()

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
        assert _value(result, "site_conditions.site_conditions_bypassed").all()

    def test_supplied_samples_are_judged_as_usual(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        limits = self._limits()
        poor = limits.with_site_conditions(
            [_whole_night(seeing_arcsec=1.5, pwv_mm=1.0)]
        )
        result = _evaluate(poor, night)
        assert not result.all_satisfied
        assert not _value(result, "site_conditions_bypassed").any()
        good = limits.with_site_conditions(
            [_whole_night(seeing_arcsec=0.5, pwv_mm=1.0)]
        )
        assert _evaluate(good, night).all_satisfied

    def test_samples_that_fall_short_still_raise(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        """The bypass is for nothing supplied, not for a feed that stops."""
        limits = self._limits()
        expired = limits.with_site_conditions(
            [_sample(0.0, 2.0, seeing_arcsec=0.7, pwv_mm=1.0)]
        )
        with pytest.raises(ValueError, match="at 13 of 25 evaluated times"):
            _evaluate(expired, night)
        seeing_only = limits.with_site_conditions([_whole_night(seeing_arcsec=0.7)])
        with pytest.raises(ValueError, match="provides pwv_mm"):
            _evaluate(seeing_only, night)
        other_site = SiteConditionsConstraint(
            max_seeing_arcsec=0.8, site="north", without_samples="pass"
        ).with_site_conditions([_whole_night(seeing_arcsec=0.7, site="south")])
        with pytest.raises(ValueError, match="for site 'north'"):
            _evaluate(other_site, night)
        # Clearing the samples brings the bypass back.
        assert _evaluate(expired.with_site_conditions([]), night).all_satisfied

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
        # Attaching conditions keeps the option.
        attached = from_json.with_site_conditions(
            [_whole_night(seeing_arcsec=0.5, pwv_mm=1.0)]
        )
        assert attached.model_dump() == written.model_dump()

    def test_each_limit_in_a_tree_chooses_for_itself(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        strict = SiteConditionsConstraint(max_seeing_arcsec=0.8)
        with pytest.raises(ValueError, match="no site conditions were supplied"):
            (self._limits() | strict).in_constraint_batch(night, self.RAS, self.DECS)


class TestEvaluationPaths:
    def _constraint(self) -> SiteConditionsConstraint:
        return _limits(
            max_seeing_arcsec=0.8,
            samples=[
                _sample(0.0, 2.0, seeing_arcsec=0.7),
                _sample(2.0, 5.0, seeing_arcsec=1.1),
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
        # Without conditions it cannot be evaluated, natively as in the model.
        with pytest.raises(ValueError, match="no site conditions were supplied"):
            native.in_constraint_batch(night, [0.0], [0.0])
        attached = native.with_site_conditions(_samples_json(constraint.samples))
        np.testing.assert_array_equal(
            attached.in_constraint_batch(night, [0.0], [0.0])[0],
            _mask(constraint, night),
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


class TestConditionsAtEvaluationTime:
    """Limits are stored on their own; conditions arrive when evaluating."""

    GOOD = (0.0, 2.0)
    RAS, DECS = [0.0, 180.0], [0.0, 30.0]

    def _samples(self) -> list[SiteCondition]:
        return [
            _sample(0.0, 2.0, seeing_arcsec=0.7),
            _sample(2.0, 5.0, seeing_arcsec=1.1),
        ]

    def _site_mask(self, night: rust_ephem.GroundEphemeris) -> npt.NDArray[np.bool_]:
        """Seeing is within the limit for the first two hours only."""
        hours = np.arange(25) / 6.0
        mask: npt.NDArray[np.bool_] = hours >= 2.0
        np.testing.assert_array_equal(
            _mask(_limits(self._samples(), max_seeing_arcsec=0.8), night), mask
        )
        return mask

    def test_samples_are_not_a_field(self) -> None:
        assert '"samples"' not in SiteConditionsConstraint.model_fields
        sample = _whole_night(seeing_arcsec=0.7)
        with pytest.raises(ValidationError, match="with_site_conditions"):
            SiteConditionsConstraint(
                max_seeing_arcsec=0.8,
                samples=[sample],  # type: ignore[call-arg]
            )
        payload = {
            "type": "site_conditions",
            "max_seeing_arcsec": 0.8,
            "samples": [sample.model_dump(mode="json", exclude_none=True)],
        }
        with pytest.raises(ValidationError, match="with_site_conditions"):
            CombinedConstraintConfig.validate_json(json.dumps(payload))
        with pytest.raises(ValueError, match="with_site_conditions"):
            Constraint.from_json(json.dumps(payload))
        nested = {
            "type": "or",
            "constraints": [payload, {"type": "sun", "min_angle": 45.0}],
        }
        with pytest.raises(ValueError, match="with_site_conditions"):
            Constraint.from_json(json.dumps(nested))

    def test_attached_samples_are_never_serialized(self) -> None:
        from rust_ephem.constraint_toml import parse_constraint_toml

        limits = SiteConditionsConstraint(max_seeing_arcsec=0.8, site="cerro-example")
        attached = limits.with_site_conditions(self._samples())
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
    def test_stored_combination_takes_conditions_when_evaluated(
        self, night: rust_ephem.GroundEphemeris, through: str
    ) -> None:
        """The use case: store limits | sun, load it, then supply the night."""
        from rust_ephem.constraint_toml import parse_constraint_toml

        sun = SunConstraint(min_angle=45.0)
        written = SiteConditionsConstraint(max_seeing_arcsec=0.8) | sun
        loaded = (
            CombinedConstraintConfig.validate_json(written.model_dump_json())
            if through == "json"
            else parse_constraint_toml(written.to_toml())
        )
        assert loaded == written

        sun_mask = sun.in_constraint_batch(night, self.RAS, self.DECS)
        assert not sun_mask.all()
        # No conditions yet: the stored constraint cannot be evaluated.
        with pytest.raises(ValueError, match="no site conditions were supplied"):
            loaded.in_constraint_batch(night, self.RAS, self.DECS)

        tonight = loaded.with_site_conditions(self._samples())
        np.testing.assert_array_equal(
            tonight.in_constraint_batch(night, self.RAS, self.DECS),
            sun_mask | self._site_mask(night),
        )
        single = tonight.evaluate(night, self.RAS[1], self.DECS[1])
        np.testing.assert_array_equal(
            np.asarray(single.constraint_array, dtype=bool),
            sun_mask[1] | self._site_mask(night),
        )
        # The stored constraint is untouched and can take another night.
        assert loaded == written
        with pytest.raises(ValueError, match="no site conditions were supplied"):
            loaded.in_constraint_batch(night, self.RAS, self.DECS)
        clear = loaded.with_site_conditions([_whole_night(seeing_arcsec=0.5)])
        np.testing.assert_array_equal(
            clear.in_constraint_batch(night, self.RAS, self.DECS), sun_mask
        )

    def test_conditions_reach_every_site_limit_in_a_tree(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        from rust_ephem import AtLeastConstraint, BoresightOffsetConstraint

        seeing = SiteConditionsConstraint(max_seeing_arcsec=0.8)
        pwv = SiteConditionsConstraint(max_pwv_mm=2.0)
        sun = SunConstraint(min_angle=45.0)
        tree = AtLeastConstraint(
            min_violated=1,
            constraints=[
                ~(~seeing),
                BoresightOffsetConstraint(constraint=pwv & sun, yaw_deg=0.0),
                sun | (seeing & pwv),
            ],
        )
        samples = [_whole_night(seeing_arcsec=0.7, pwv_mm=1.5)]
        attached = tree.with_site_conditions(samples)

        def site_limits(node: object) -> list[SiteConditionsConstraint]:
            if isinstance(node, SiteConditionsConstraint):
                return [node]
            children: list[object] = list(getattr(node, "constraints", []))
            child = getattr(node, "constraint", None)
            if child is not None:
                children.append(child)
            return [found for item in children for found in site_limits(item)]

        found = site_limits(attached)
        assert len(found) == 4
        assert all(limit.samples == tuple(samples) for limit in found)
        # The tree it was made from is unchanged.
        assert all(limit.samples == () for limit in site_limits(tree))
        assert attached.model_dump() == tree.model_dump()

        # With every limit met, only the Sun term is left.
        np.testing.assert_array_equal(
            (seeing | pwv | sun)
            .with_site_conditions(samples)
            .in_constraint_batch(night, self.RAS, self.DECS),
            sun.in_constraint_batch(night, self.RAS, self.DECS),
        )

    def test_new_conditions_replace_the_old(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        tree = SiteConditionsConstraint(max_seeing_arcsec=0.8) | SunConstraint(
            min_angle=0.0
        )
        poor = tree.with_site_conditions([_whole_night(seeing_arcsec=1.5)])
        assert poor.in_constraint_batch(night, [0.0], [0.0]).all()
        good = poor.with_site_conditions([_whole_night(seeing_arcsec=0.5)])
        assert not good.in_constraint_batch(night, [0.0], [0.0]).any()
        assert poor.in_constraint_batch(night, [0.0], [0.0]).all()
        cleared = good.with_site_conditions([])
        assert cleared == tree
        with pytest.raises(ValueError, match="no site conditions were supplied"):
            cleared.in_constraint_batch(night, [0.0], [0.0])

    def test_conditions_attached_before_combining_are_kept(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        attached = SiteConditionsConstraint(max_seeing_arcsec=0.8).with_site_conditions(
            self._samples()
        )
        sun = SunConstraint(min_angle=45.0)
        np.testing.assert_array_equal(
            (attached | sun).in_constraint_batch(night, self.RAS, self.DECS),
            sun.in_constraint_batch(night, self.RAS, self.DECS)
            | self._site_mask(night),
        )

    def test_a_constraint_without_site_limits_is_unchanged(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        sun = SunConstraint(min_angle=45.0) & SunConstraint(min_angle=30.0)
        attached = sun.with_site_conditions(self._samples())
        assert attached == sun and attached is not sun
        np.testing.assert_array_equal(
            attached.in_constraint_batch(night, self.RAS, self.DECS),
            sun.in_constraint_batch(night, self.RAS, self.DECS),
        )
        native = Constraint.from_json(sun.model_dump_json())
        assert json.loads(
            native.with_site_conditions(_samples_json(self._samples())).to_json()
        ) == json.loads(native.to_json())

    def test_native_constraint_takes_conditions_when_evaluated(
        self, night: rust_ephem.GroundEphemeris
    ) -> None:
        sun = SunConstraint(min_angle=45.0)
        written = SiteConditionsConstraint(max_seeing_arcsec=0.8) | sun
        stored = written.model_dump_json()
        native = Constraint.from_json(stored)
        with pytest.raises(ValueError, match="no site conditions were supplied"):
            native.in_constraint_batch(night, self.RAS, self.DECS)

        tonight = native.with_site_conditions(_samples_json(self._samples()))
        expected = sun.in_constraint_batch(
            night, self.RAS, self.DECS
        ) | self._site_mask(night)
        np.testing.assert_array_equal(
            tonight.in_constraint_batch(night, self.RAS, self.DECS), expected
        )
        # Its JSON is still the stored constraint, with no samples.
        assert json.loads(tonight.to_json()) == json.loads(stored)
        assert tonight.to_dict() == json.loads(stored)
        assert '"samples"' not in tonight.to_json()
        # The conditions survive a native combination made afterwards.
        both = Constraint.and_(tonight, tonight)
        np.testing.assert_array_equal(
            both.in_constraint_batch(night, self.RAS, self.DECS), expected
        )
        assert '"samples"' not in both.to_json()
        # The original is untouched.
        with pytest.raises(ValueError, match="no site conditions were supplied"):
            native.in_constraint_batch(night, self.RAS, self.DECS)

    def test_thresholds_survive_attaching_conditions_exactly(self) -> None:
        limit = 1.1300000000000099
        native = Constraint.from_json(
            json.dumps({"type": "site_conditions", "max_seeing_arcsec": limit})
        )
        attached = native.with_site_conditions(
            _samples_json([_whole_night(seeing_arcsec=limit)])
        )
        assert json.loads(attached.to_json())["max_seeing_arcsec"] == limit
