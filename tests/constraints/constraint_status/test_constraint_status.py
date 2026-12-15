"""
Required versus preferred status on constraints, through JSON round trips.
"""

import json
from datetime import datetime, timezone
from typing import Literal

import numpy as np
import pytest
from pydantic import ValidationError

import rust_ephem
from rust_ephem import (
    AndConstraint,
    BoresightOffsetConstraint,
    Constraint,
    ConstraintListConfig,
    MoonConstraint,
    NotConstraint,
    OrConstraint,
    SunConstraint,
)
from rust_ephem.constraints import CombinedConstraintConfig, ConstraintConfig

# The observation requires 45 degrees of Sun separation and prefers 60.
REQUIRED_ANGLE = 45.0
PREFERRED_ANGLE = 60.0
# Separation -> (required constraint passes, preferred constraint passes).
EXPECTED = {40.0: (False, False), 50.0: (True, False), 65.0: (True, True)}


@pytest.fixture
def site(ensure_planetary_data: None) -> rust_ephem.GroundEphemeris:
    return rust_ephem.GroundEphemeris(
        latitude=34.0,
        longitude=-118.0,
        height=100.0,
        begin=datetime(2024, 3, 20, 3, 0, 0, tzinfo=timezone.utc),
        end=datetime(2024, 3, 20, 4, 0, 0, tzinfo=timezone.utc),
        step_size=600,
    )


def _target_at_sun_separation(
    ephemeris: rust_ephem.GroundEphemeris, separation_deg: float
) -> tuple[float, float]:
    """A direction the given angle from the Sun at the first sample.

    Moving along the Sun's hour circle changes the separation by exactly the
    change in declination.
    """
    sun_ra, sun_dec = ephemeris.sun_ra_dec_deg[0]
    return float(sun_ra), float(sun_dec) + separation_deg


def _passes(
    constraint: ConstraintConfig | Constraint,
    ephemeris: rust_ephem.GroundEphemeris,
    separation_deg: float,
) -> bool:
    ra, dec = _target_at_sun_separation(ephemeris, separation_deg)
    result = constraint.evaluate(ephemeris, ra, dec, indices=[0])
    return bool(result.all_satisfied)


class TestStatusField:
    def test_default_is_required(self) -> None:
        constraint = SunConstraint(min_angle=REQUIRED_ANGLE)
        assert constraint.status == "required"
        assert constraint.is_required and not constraint.is_preferred

    def test_preferred(self) -> None:
        constraint = SunConstraint(min_angle=PREFERRED_ANGLE, status="preferred")
        assert constraint.status == "preferred"
        assert constraint.is_preferred and not constraint.is_required

    def test_rejects_unknown_status(self) -> None:
        with pytest.raises(ValidationError):
            SunConstraint(min_angle=45.0, status="optional")  # type: ignore[arg-type]

    def test_as_preferred_returns_copy(self) -> None:
        required = SunConstraint(min_angle=PREFERRED_ANGLE)
        preferred = required.as_preferred()
        assert required.status == "required"
        assert preferred.status == "preferred"
        assert preferred.min_angle == PREFERRED_ANGLE
        assert preferred.as_required() == required

    def test_copy_does_not_share_native_constraint(
        self, site: rust_ephem.GroundEphemeris
    ) -> None:
        required = SunConstraint(min_angle=PREFERRED_ANGLE)
        required.evaluate(site, 0.0, 0.0)  # builds the cached native constraint
        assert getattr(required, "_rust_constraint", None) is not None
        preferred = required.as_preferred()
        assert getattr(preferred, "_rust_constraint", None) is None
        assert preferred.evaluate(site, 0.0, 0.0).all_satisfied == (
            required.evaluate(site, 0.0, 0.0).all_satisfied
        )

    def test_status_is_serialized(self) -> None:
        payload = json.loads(
            SunConstraint(min_angle=45.0, status="preferred").model_dump_json()
        )
        assert payload["status"] == "preferred"
        assert json.loads(SunConstraint(min_angle=45.0).model_dump_json())[
            "status"
        ] == ("required")


class TestExampleRoundTrip:
    """Require 45 degrees of Sun separation and prefer 60."""

    def _pair(self) -> list[ConstraintConfig]:
        return [
            SunConstraint(min_angle=REQUIRED_ANGLE, status="required"),
            SunConstraint(min_angle=PREFERRED_ANGLE, status="preferred"),
        ]

    def test_targets_have_the_intended_separation(
        self, site: rust_ephem.GroundEphemeris
    ) -> None:
        for separation in EXPECTED:
            ra, dec = _target_at_sun_separation(site, separation)
            result = SunConstraint(min_angle=0.0).evaluate(site, ra, dec, indices=[0])
            assert result.constraint_values["sun_angle_deg"][0] == pytest.approx(
                separation, abs=0.01
            )

    def test_python_model_round_trip(self, site: rust_ephem.GroundEphemeris) -> None:
        text = ConstraintListConfig.dump_json(self._pair()).decode()

        # A different process sees only the text.
        restored = ConstraintListConfig.validate_json(text)
        assert restored == self._pair()

        required = [c for c in restored if c.status == "required"]
        preferred = [c for c in restored if c.status == "preferred"]
        assert len(required) == 1 and len(preferred) == 1
        assert isinstance(required[0], SunConstraint)
        assert isinstance(preferred[0], SunConstraint)
        # The required threshold is the one that decides eligibility.
        assert required[0].min_angle == REQUIRED_ANGLE
        assert preferred[0].min_angle == PREFERRED_ANGLE

        for separation, (eligible, preference_met) in EXPECTED.items():
            assert _passes(required[0], site, separation) is eligible
            assert _passes(preferred[0], site, separation) is preference_met

    def test_native_round_trip(self, site: rust_ephem.GroundEphemeris) -> None:
        texts = [c.model_dump_json() for c in self._pair()]

        natives = [Constraint.from_json(text) for text in texts]
        # Through the native interface's own JSON and back again.
        natives = [Constraint.from_json(native.to_json()) for native in natives]

        by_status = {native.status: native for native in natives}
        assert set(by_status) == {"required", "preferred"}
        assert json.loads(by_status["required"].to_json())["min_angle"] == 45.0
        assert json.loads(by_status["preferred"].to_json())["min_angle"] == 60.0
        assert json.loads(by_status["preferred"].to_json())["status"] == "preferred"

        for separation, (eligible, preference_met) in EXPECTED.items():
            assert _passes(by_status["required"], site, separation) is eligible
            assert _passes(by_status["preferred"], site, separation) is preference_met

    def test_native_json_read_back_by_the_model(self) -> None:
        native = Constraint.sun_proximity(PREFERRED_ANGLE).with_status("preferred")
        restored = CombinedConstraintConfig.validate_json(native.to_json())
        assert isinstance(restored, SunConstraint)
        assert restored.status == "preferred"
        assert restored.min_angle == PREFERRED_ANGLE

    def test_status_does_not_change_evaluation(
        self, site: rust_ephem.GroundEphemeris
    ) -> None:
        ras = [0.0, 90.0, 180.0, 270.0]
        decs = [0.0, 30.0, -30.0, 60.0]
        as_required = SunConstraint(min_angle=PREFERRED_ANGLE)
        as_preferred = as_required.as_preferred()
        np.testing.assert_array_equal(
            as_required.in_constraint_batch(site, ras, decs),
            as_preferred.in_constraint_batch(site, ras, decs),
        )
        for ra, dec in zip(ras, decs):
            a = as_required.evaluate(site, ra, dec)
            b = as_preferred.evaluate(site, ra, dec)
            assert a.all_satisfied == b.all_satisfied
            np.testing.assert_array_equal(a.constraint_array, b.constraint_array)


class TestNativeStatus:
    def test_default_is_required(self) -> None:
        assert Constraint.sun_proximity(45.0).status == "required"
        assert Constraint.from_json('{"type": "sun", "min_angle": 45}').status == (
            "required"
        )

    def test_null_status_is_required(self) -> None:
        native = Constraint.from_json(
            '{"type": "sun", "min_angle": 45, "status": null}'
        )
        assert native.status == "required"

    def test_with_status(self) -> None:
        required = Constraint.sun_proximity(60.0)
        preferred = required.with_status("preferred")
        assert required.status == "required"
        assert preferred.status == "preferred"
        assert json.loads(preferred.to_json()) == {
            "type": "sun",
            "min_angle": 60.0,
            "status": "preferred",
        }
        assert preferred.with_status("required").status == "required"

    @pytest.mark.parametrize("status", ["optional", "", "Required"])
    def test_rejects_unknown_status(self, status: str) -> None:
        with pytest.raises(ValueError, match="status"):
            Constraint.sun_proximity(45.0).with_status(status)
        with pytest.raises(ValueError, match="status"):
            Constraint.from_json(
                json.dumps({"type": "sun", "min_angle": 45, "status": status})
            )

    def test_rejects_non_string_status(self) -> None:
        with pytest.raises(ValueError, match="status"):
            Constraint.from_json('{"type": "sun", "min_angle": 45, "status": 1}')

    def test_rejects_unknown_status_on_a_child(self) -> None:
        payload = {
            "type": "and",
            "constraints": [{"type": "sun", "min_angle": 45, "status": "maybe"}],
        }
        with pytest.raises(ValueError, match="status"):
            Constraint.from_json(json.dumps(payload))


class TestCompoundStatus:
    """A preference on a whole expression: "prefer A or B".

    Combinators work on violations, so the expression that passes when either
    child passes is ``AndConstraint``: it is violated only when every child is.
    """

    def _prefer_either(self) -> AndConstraint:
        # A: at least 60 degrees from the Sun.  B: within 45 degrees of the Sun.
        a = SunConstraint(min_angle=PREFERRED_ANGLE)
        b = SunConstraint(min_angle=0.0, max_angle=REQUIRED_ANGLE)
        return (a & b).as_preferred()

    def test_status_applies_to_whole_expression(self) -> None:
        expression = self._prefer_either()
        assert expression.status == "preferred"
        assert [child.status for child in expression.constraints] == [
            "required",
            "required",
        ]

    def test_python_round_trip(self) -> None:
        expression = self._prefer_either()
        payload = json.loads(expression.model_dump_json())
        assert payload["type"] == "and"
        assert payload["status"] == "preferred"
        restored = CombinedConstraintConfig.validate_json(expression.model_dump_json())
        assert isinstance(restored, AndConstraint)
        assert restored.status == "preferred"
        assert restored == expression

    def test_native_round_trip(self) -> None:
        expression = self._prefer_either()
        native = Constraint.from_json(expression.model_dump_json())
        assert native.status == "preferred"
        again = Constraint.from_json(native.to_json())
        assert again.status == "preferred"
        payload = json.loads(again.to_json())
        assert payload["type"] == "and" and payload["status"] == "preferred"

    def test_satisfied_when_either_child_passes(
        self, site: rust_ephem.GroundEphemeris
    ) -> None:
        expression = self._prefer_either()
        native = Constraint.from_json(expression.model_dump_json())
        # 40: B passes.  50: neither passes.  65: A passes.
        for separation, met in {40.0: True, 50.0: False, 65.0: True}.items():
            assert _passes(expression, site, separation) is met
            assert _passes(native, site, separation) is met

    def test_children_can_carry_their_own_status(self) -> None:
        expression = AndConstraint(
            status="preferred",
            constraints=[
                SunConstraint(min_angle=60.0, status="required"),
                MoonConstraint(min_angle=20.0, status="preferred"),
            ],
        )
        restored = CombinedConstraintConfig.validate_json(expression.model_dump_json())
        assert isinstance(restored, AndConstraint)
        assert restored.status == "preferred"
        assert [c.status for c in restored.constraints] == ["required", "preferred"]

        native = Constraint.from_json(expression.model_dump_json())
        children = json.loads(native.to_json())["constraints"]
        assert [c["status"] for c in children] == ["required", "preferred"]

    def test_child_status_does_not_change_parent_evaluation(
        self, site: rust_ephem.GroundEphemeris
    ) -> None:
        plain = SunConstraint(min_angle=60.0) | MoonConstraint(min_angle=20.0)
        mixed = OrConstraint(
            constraints=[
                SunConstraint(min_angle=60.0, status="preferred"),
                MoonConstraint(min_angle=20.0),
            ]
        )
        ras, decs = [0.0, 90.0, 180.0, 270.0], [0.0, 30.0, -30.0, 60.0]
        np.testing.assert_array_equal(
            plain.in_constraint_batch(site, ras, decs),
            mixed.in_constraint_batch(site, ras, decs),
        )

    def test_native_combinators_keep_child_status(self) -> None:
        preferred = Constraint.sun_proximity(60.0).with_status("preferred")
        combined = Constraint.and_(preferred, Constraint.moon_proximity(20.0))
        assert combined.status == "required"
        children = json.loads(combined.to_json())["constraints"]
        assert children[0]["status"] == "preferred"
        assert "status" not in children[1]
        assert combined.with_status("preferred").status == "preferred"

    def test_status_on_wrapping_constraints(self) -> None:
        negated = NotConstraint(
            constraint=SunConstraint(min_angle=45.0), status="preferred"
        )
        offset = BoresightOffsetConstraint(
            constraint=SunConstraint(min_angle=45.0, status="preferred"), yaw_deg=1.0
        )
        for model in (negated, offset):
            restored = CombinedConstraintConfig.validate_json(model.model_dump_json())
            assert restored == model
            native = Constraint.from_json(model.model_dump_json())
            assert native.status == model.status


class TestExistingPayloads:
    """Payloads written before the status existed."""

    LEGACY = '{"type": "sun", "min_angle": 45.0, "max_angle": null}'

    def test_model_reads_legacy_payload_as_required(self) -> None:
        restored = CombinedConstraintConfig.validate_json(self.LEGACY)
        assert isinstance(restored, SunConstraint)
        assert restored.status == "required"

    def test_legacy_payload_evaluates_as_before(
        self, site: rust_ephem.GroundEphemeris
    ) -> None:
        legacy_native = Constraint.from_json(self.LEGACY)
        legacy_model = CombinedConstraintConfig.validate_json(self.LEGACY)
        current = SunConstraint(min_angle=45.0)
        ras, decs = [0.0, 90.0, 180.0, 270.0], [0.0, 30.0, -30.0, 60.0]
        expected = current.in_constraint_batch(site, ras, decs)
        np.testing.assert_array_equal(
            legacy_native.in_constraint_batch(site, ras, decs), expected
        )
        np.testing.assert_array_equal(
            legacy_model.in_constraint_batch(site, ras, decs), expected
        )
        for separation, (eligible, _) in EXPECTED.items():
            assert _passes(legacy_native, site, separation) is eligible

    def test_legacy_compound_payload(self) -> None:
        payload = {
            "type": "or",
            "constraints": [
                {"type": "sun", "min_angle": 45.0},
                {"type": "moon", "min_angle": 10.0},
            ],
        }
        restored = CombinedConstraintConfig.validate_json(json.dumps(payload))
        assert restored.status == "required"
        assert isinstance(restored, OrConstraint)
        assert all(child.status == "required" for child in restored.constraints)
        assert Constraint.from_json(json.dumps(payload)).status == "required"

    def test_toml_round_trip_keeps_status(self) -> None:
        from rust_ephem.constraint_toml import parse_constraint_toml

        sun = SunConstraint(min_angle=60.0)
        moon = MoonConstraint(min_angle=5.0)
        for constraint in (
            sun.as_preferred(),
            (sun & moon).as_preferred(),
            (~sun).as_preferred(),
            sun.as_preferred() | moon,
            BoresightOffsetConstraint(constraint=sun.as_preferred(), yaw_deg=1.0),
        ):
            assert parse_constraint_toml(constraint.to_toml()) == constraint

    def test_toml_omits_status_of_a_required_expression(self) -> None:
        text = (SunConstraint(min_angle=60.0) & MoonConstraint(min_angle=5.0)).to_toml()
        top_level = text.split("[definitions", 1)[0]
        assert "status" not in top_level

    def test_toml_refuses_a_status_it_cannot_represent(self) -> None:
        sun = SunConstraint(min_angle=60.0)
        moon = MoonConstraint(min_angle=5.0)
        nested = (sun & moon).as_preferred() | SunConstraint(min_angle=10.0)
        with pytest.raises(ValueError, match="nested"):
            nested.to_toml()
        wrapped = BoresightOffsetConstraint(
            constraint=(sun & moon).as_preferred(), yaw_deg=1.0
        )
        with pytest.raises(ValueError, match="nested"):
            wrapped.to_toml()

    @pytest.mark.parametrize("combinator", [AndConstraint, OrConstraint])
    @pytest.mark.parametrize(
        ("parent_status", "child_status"),
        [("preferred", "required"), ("required", "preferred")],
    )
    def test_toml_refuses_a_one_child_combinator_with_a_different_status(
        self,
        combinator: "type[AndConstraint | OrConstraint]",
        parent_status: Literal["required", "preferred"],
        child_status: Literal["required", "preferred"],
    ) -> None:
        """Written as the child alone, the file could keep only one status."""
        child = SunConstraint(min_angle=45.0, status=child_status)
        single = combinator(constraints=[child], status=parent_status)
        with pytest.raises(ValueError, match="one-child"):
            single.to_toml()
        # The same tree one level down, and inside a boresight offset.
        with pytest.raises(ValueError, match="one-child|nested"):
            (single | MoonConstraint(min_angle=5.0)).to_toml()
        with pytest.raises(ValueError, match="one-child|nested"):
            BoresightOffsetConstraint(constraint=single, yaw_deg=1.0).to_toml()

    @pytest.mark.parametrize("combinator", [AndConstraint, OrConstraint])
    @pytest.mark.parametrize("status", ["required", "preferred"])
    def test_toml_one_child_combinator_round_trip_keeps_the_shared_status(
        self,
        combinator: "type[AndConstraint | OrConstraint]",
        status: Literal["required", "preferred"],
    ) -> None:
        from rust_ephem.constraint_toml import parse_constraint_toml

        child = SunConstraint(min_angle=45.0, status=status)
        single = combinator(constraints=[child], status=status)
        restored = parse_constraint_toml(single.to_toml())
        assert restored == child
        assert restored.status == status

    @pytest.mark.parametrize("status", ["required", "preferred"])
    def test_with_status_changes_no_other_field(self, status: str) -> None:
        """A threshold with 17 significant digits survives the copy exactly."""
        angle = 1.1300000000000099
        original = Constraint.sun_proximity(angle)
        copy = original.with_status(status)
        before = json.loads(original.to_json())
        after = json.loads(copy.to_json())
        assert after.pop("status") == status
        before.pop("status", None)
        assert after == before
        assert after["min_angle"] == angle

        nested = Constraint.and_(
            Constraint.sun_proximity(angle), Constraint.moon_proximity(angle)
        ).with_status(status)
        children = json.loads(nested.to_json())["constraints"]
        assert [child["min_angle"] for child in children] == [angle, angle]
        assert json.loads(Constraint.from_json(nested.to_json()).to_json()) == (
            json.loads(nested.to_json())
        )
