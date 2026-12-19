"""
Pydantic models for constraint configuration

This module provides type-safe configuration models for constraints
using Pydantic. These models can be serialized to/from JSON and used
to configure the Rust constraint evaluators.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, SupportsFloat, cast

import numpy as np
import numpy.typing as npt
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    field_validator,
    model_serializer,
    model_validator,
)
from typing_extensions import Self

import rust_ephem

from ._rust_ephem import ConstraintResult as _RustConstraintResult
from ._rust_ephem import ElementwiseResult, GridResult, RouteResult
from .ephemeris import Ephemeris

if TYPE_CHECKING:
    from astropy.time import Time  # type: ignore[import-untyped]

#: Default number of roll-angle samples used when sweeping spacecraft roll in
#: :meth:`~RustConstraintMixin.instantaneous_field_of_regard` when ``target_roll``
#: is not specified.  360 samples gives 1° resolution.
DEFAULT_N_ROLL_SAMPLES: int = 360

#: Default number of Fibonacci-sphere sky samples used by
#: :meth:`~RustConstraintMixin.instantaneous_field_of_regard`.
DEFAULT_N_POINTS: int = 20_000


class ConstraintViolation(BaseModel):
    """A time window where a constraint was violated."""

    start_time: datetime = Field(..., description="Start time of violation window")
    end_time: datetime = Field(..., description="End time of violation window")
    max_severity: float = Field(
        ..., description="Maximum severity of violation in this window"
    )
    description: str = Field(
        ..., description="Human-readable description of the violation"
    )


class ConstraintResult(BaseModel):
    """Result of constraint evaluation containing all violations."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    violations: list[ConstraintViolation] = Field(
        default_factory=list, description="List of violation windows"
    )
    all_satisfied: bool = Field(
        ..., description="Whether constraint was satisfied for entire time range"
    )
    constraint_name: str = Field(..., description="Name/description of the constraint")

    # Backing store for lazy access to timestamps/constraint_array/visibility.
    # Set via the _from_rust_result factory below, not through __init__: pydantic
    # (via PEP 681 dataclass_transform) synthesizes ConstraintResult's __init__
    # signature from declared fields only, so mypy will always reject private-attr
    # names passed as constructor kwargs regardless of any validator that accepts
    # them at runtime.
    _rust_result_ref: _RustConstraintResult | None = PrivateAttr(default=None)

    @classmethod
    def _from_rust_result(cls, rust_result: _RustConstraintResult) -> ConstraintResult:
        """Wrap a single-evaluation Rust ``ConstraintResult``.

        Keeps a lazy reference to it for timestamps/constraint_array/visibility
        instead of eagerly copying those (potentially large) arrays into Python.
        """
        # The values come from the Rust result, already of the declared types.
        # Running them through pydantic (``__init__`` or ``model_construct``)
        # costs a few microseconds per result, which dominated a many-target
        # ``evaluate_batch``; the instance state pydantic would have produced
        # is set directly instead.
        all_satisfied = rust_result.all_satisfied
        result = object.__new__(cls)
        object.__setattr__(
            result,
            "__dict__",
            {
                "violations": []
                if all_satisfied
                else [
                    ConstraintViolation(
                        start_time=v.start_time,
                        end_time=v.end_time,
                        max_severity=v.max_severity,
                        description=v.description,
                    )
                    for v in rust_result.violations
                ],
                "all_satisfied": all_satisfied,
                "constraint_name": rust_result.constraint_name,
            },
        )
        object.__setattr__(
            result,
            "__pydantic_fields_set__",
            {"violations", "all_satisfied", "constraint_name"},
        )
        object.__setattr__(result, "__pydantic_extra__", None)
        object.__setattr__(
            result, "__pydantic_private__", {"_rust_result_ref": rust_result}
        )
        return result

    @property
    def timestamps(self) -> npt.NDArray[np.datetime64] | list[datetime]:
        """Evaluation timestamps (lazily accessed from Rust result)."""
        if self._rust_result_ref is not None:
            return self._rust_result_ref.timestamp
        return []

    @property
    def constraint_array(self) -> list[bool]:
        """
        Boolean array indicating constraint violations (lazily accessed from Rust result).

        Returns
        -------
        numpy.ndarray or list of bool
            Boolean array where True indicates the constraint is violated at that time,
            and False indicates the constraint is satisfied.
        """
        if self._rust_result_ref is not None:
            return self._rust_result_ref.constraint_array
        return []

    @property
    def constraint_values(self) -> dict[str, npt.NDArray[np.float64]]:
        """Named continuous values computed during evaluation (e.g. ``sun_angle_deg``).

        One read-only NumPy array per key, aligned with ``timestamps``. The
        arrays are built on first access and shared by later ones. Empty for
        constraints that don't expose a natural scalar (e.g. polygon-based
        constraints).
        """
        if self._rust_result_ref is not None:
            return self._rust_result_ref.constraint_values
        return {}

    @property
    def cause_value_keys(self) -> dict[str, list[str]]:
        """Map from a ``VisibilityWindow.start_cause``/``end_cause`` tag to the
        ``constraint_values`` key(s) it corresponds to.

        The two namespaces use different prefixing conventions - cause tags are
        flat and stable regardless of nesting depth (e.g. ``"sun"``, ``"not.sun"``),
        while ``constraint_values`` keys are hierarchical and encode the full
        nesting path (e.g. ``"or.sun_2.sun_angle_deg"``) - so a cause tag's
        corresponding value key(s) cannot be found by string-matching a prefix.
        Use this mapping instead of guessing.
        """
        if self._rust_result_ref is not None:
            return self._rust_result_ref.cause_value_keys
        return {}

    @property
    def visibility(self) -> list[rust_ephem.VisibilityWindow]:
        """Visibility windows when the constraint is satisfied (target visible)."""
        if self._rust_result_ref is not None:
            return self._rust_result_ref.visibility
        return []

    def total_violation_duration(self) -> float:
        """Get the total duration of violations in seconds."""
        total_seconds = 0.0
        for violation in self.violations:
            total_seconds += (violation.end_time - violation.start_time).total_seconds()
        return total_seconds

    def in_constraint(self, time: datetime) -> bool:
        """Check if target is in-constraint at a given time.

        This method operates on timestamps from the evaluate() call.
        The given time must exist in the evaluated timestamps.

        Args:
            time: The datetime to check (must be in evaluated timestamps)

        Returns:
            True if the constraint is violated at this time (target is in-constraint),
            False if the constraint is satisfied (target is out-of-constraint).

        Raises:
            ValueError: If the time is not found in evaluated timestamps
        """
        if self._rust_result_ref is not None:
            return self._rust_result_ref.in_constraint(time)
        raise ValueError(
            "ConstraintResult has no evaluated timestamps (was not created from evaluate())"
        )

    def __repr__(self) -> str:
        return f"ConstraintResult(constraint='{self.constraint_name}', violations={len(self.violations)}, all_satisfied={self.all_satisfied})"


class RollReference(str, Enum):
    """Roll-zero reference axis for boresight offsets."""

    SUN = "sun"
    NORTH = "north"


def _coordinates(
    values: Sequence[SupportsFloat] | npt.ArrayLike, name: str
) -> npt.NDArray[np.float64]:
    """Target coordinates as floats, by the rule of the batch and grid
    methods: booleans, integers and floats, and numbers held as Python objects
    (``Decimal``, ``Fraction``); text is a ``TypeError``, as are ``None`` and
    any other dtype."""
    given = np.asarray(values)
    if given.dtype.kind == "O":
        if given.ndim != 1:
            raise ValueError(
                f"{name} must be a 1-D sequence of numbers: it is not one-dimensional"
            )
        numbers = np.empty(len(given), dtype=np.float64)
        for i, item in enumerate(given):
            try:
                if isinstance(item, (str, bytes)):
                    raise TypeError
                numbers[i] = float(item)
            except (TypeError, ValueError):
                raise TypeError(
                    f"{name} must be a 1-D sequence of numbers: "
                    f"{name}[{i}] is a {type(item).__name__}"
                ) from None
        return numbers
    if given.dtype.kind not in "biuf":
        raise TypeError(
            f"{name} must be a 1-D sequence of numbers, not of dtype {given.dtype}"
        )
    return given.astype(np.float64)


def _roll(value: SupportsFloat, index: int) -> float:
    """One entry of ``target_rolls`` as a float. Text is a ``TypeError``, as it
    is in the batch and grid methods, and so is anything else that is not a
    number."""
    try:
        if isinstance(value, (str, bytes)):
            raise TypeError
        return float(value)
    except (TypeError, ValueError):
        raise TypeError(
            f"target_rolls[{index}] must be a number, not a {type(value).__name__}"
        ) from None


ConstraintStatus = Literal["required", "preferred"]
"""How a scheduler should treat a violation of a constraint.

``"required"``: a violation makes the observation ineligible.
``"preferred"``: a violation leaves the observation eligible; the constraint
only records that a preference was not met.
"""

#: Serialization context under which a sampled constraint writes the samples
#: attached to it. Used only to hand a constraint to the native evaluator.
_WITH_SAMPLES = {"rust_ephem_with_samples": True}


def _native_constraint(config_json: str) -> Any:
    """The native constraint for a model's JSON, attached samples included.

    ``Constraint.from_json`` takes a constraint as it is serialized, which
    never holds samples; only JSON that carries some needs the other door. Text
    that merely contains the word is served by it just as well.
    """
    from rust_ephem import Constraint

    if '"samples"' in config_json:
        return Constraint._from_json_with_samples(config_json)
    return Constraint.from_json(config_json)


class RustConstraintMixin(BaseModel):
    """Base class for Rust constraint configurations.

    All constraints use right-handed spacecraft roll in degrees about the
    boresight for ``target_roll`` and ``target_rolls``. In the north reference
    frame, positive roll turns +Y (polygon +u) from east toward north and
    +Z (polygon +v) from north toward west.

    Every constraint, leaf or combinator, carries a ``status`` of
    ``"required"`` (the default) or ``"preferred"``. The status is metadata for
    whoever interprets the result. It never changes how a constraint is
    evaluated: the violations, masks and values are identical either way.

    * ``"required"``: a violation makes the observation ineligible.
    * ``"preferred"``: a violation leaves the observation eligible and records
      only that the preference was not met.

    A payload that omits ``status`` reads back as ``"required"``, which is how
    every constraint was interpreted before the field existed.

    On a combinator the status describes the result of the whole expression.
    Children keep any status of their own through serialization, but a child's
    status is not consulted when its parent is evaluated: the parent combines
    the children's pass/fail results exactly as it would without statuses. To
    have a required term and a preferred term interpreted separately, keep them
    as separate constraints rather than children of one combinator.
    """

    status: ConstraintStatus = Field(
        default="required",
        description="How to treat a violation: 'required' makes the observation "
        "ineligible, 'preferred' leaves it eligible with the preference unmet",
    )

    @property
    def is_required(self) -> bool:
        """Whether a violation of this constraint makes an observation ineligible."""
        return self.status == "required"

    @property
    def is_preferred(self) -> bool:
        """Whether this constraint is a preference rather than a requirement."""
        return self.status == "preferred"

    def _with_status(self, status: ConstraintStatus) -> Self:
        updated = self.model_copy(update={"status": status})
        # The copy must not reuse a native constraint built from the old JSON.
        updated._rust_constraint = None
        updated._rust_sweep_constraint = None
        return updated

    def as_required(self) -> Self:
        """Return a copy of this constraint marked ``"required"``."""
        return self._with_status("required")

    def as_preferred(self) -> Self:
        """Return a copy of this constraint marked ``"preferred"``.

        On a combinator the preference applies to the whole expression; the
        children keep whatever status they already had.
        """
        return self._with_status("preferred")

    def with_site_conditions(
        self, conditions: SiteCondition | Sequence[SiteCondition]
    ) -> Self:
        """Return a copy of this constraint evaluated against ``conditions``.

        .. code-block:: python

            now = SiteCondition(seeing_arcsec=0.7, pwv_mm=1.5)
            constraint.with_site_conditions(now).in_constraint_batch(
                ephemeris, ras, decs
            )

        Every :class:`SiteConditionsConstraint` in the constraint, at any depth
        of a combination, is judged against the conditions; they replace any
        attached before. A constraint with no site-condition limits is
        returned as an unchanged copy.

        The conditions are used for evaluation only. They are not fields of
        the constraint and are never serialized, so limits can be stored and
        loaded on their own and the conditions supplied when evaluating.

        Args:
            conditions: One :class:`SiteCondition`, or several when the
                conditions change over the evaluated period.
        """
        if isinstance(conditions, SiteCondition):
            conditions = [conditions]
        return self._attach_samples("site_conditions", tuple(conditions))

    def with_sky_brightness(self, sky: SkyBrightness | Sequence[SkyBrightness]) -> Self:
        """Return a copy of this constraint evaluated against ``sky``.

        .. code-block:: python

            now = SkyBrightness(band="V", sky_mag_arcsec2=21.6)
            constraint.with_sky_brightness(now).in_constraint_batch(
                ephemeris, ras, decs
            )

        Every :class:`SkyBackgroundConstraint` in the constraint, at any depth
        of a combination, is judged against the sky brightness; it replaces
        any attached before. A constraint with no sky-background limits is
        returned as an unchanged copy.

        The sky brightness is used for evaluation only. It is not a field of
        the constraint and is never serialized, so limits can be stored and
        loaded on their own and the sky supplied when evaluating.

        Args:
            sky: One :class:`SkyBrightness`, or several when the sky differs
                between fields or changes over the evaluated period.
        """
        if isinstance(sky, SkyBrightness):
            sky = [sky]
        return self._attach_samples("sky_background", tuple(sky))

    def _attach_samples(self, kind: str, samples: tuple[object, ...]) -> Self:
        """A copy of the tree in which constraints of type ``kind`` hold ``samples``."""
        update: dict[str, object] = {}
        for name in type(self).model_fields:
            value = getattr(self, name)
            if isinstance(value, RustConstraintMixin):
                update[name] = value._attach_samples(kind, samples)
            elif isinstance(value, list) and any(
                isinstance(item, RustConstraintMixin) for item in value
            ):
                update[name] = [
                    item._attach_samples(kind, samples)
                    if isinstance(item, RustConstraintMixin)
                    else item
                    for item in value
                ]
        copy = self.model_copy(update=update)
        # The copy must not reuse a native constraint built with other samples.
        copy._rust_constraint = None
        copy._rust_sweep_constraint = None
        copy._take_samples(kind, samples)
        return copy

    def _take_samples(self, kind: str, samples: tuple[object, ...]) -> None:
        """Hold ``samples`` if this constraint is of type ``kind``."""

    def to_toml(self) -> str:
        """Serialize this constraint config to an annotated TOML string.

        Every field is preceded by a comment drawn from its Pydantic
        ``description``/validation bounds, and unset optional fields are kept
        as commented-out documentation rather than omitted, so the result is a
        self-describing, hand-editable config file. See
        :func:`rust_ephem.constraint_toml.parse_constraint_toml` /
        :func:`~rust_ephem.constraint_toml.load_constraint_toml` for the
        reverse direction.
        """
        from .constraint_toml import constraint_to_toml_string

        return constraint_to_toml_string(self)

    def to_toml_file(self, path: str | Path) -> None:
        """Write this constraint config to *path* as annotated TOML."""
        from .constraint_toml import write_constraint_toml

        write_constraint_toml(self, path)

    @staticmethod
    def _normalize_target_rolls(
        target_ras: list[float],
        target_decs: list[float],
        target_rolls: Sequence[float | None] | None,
    ) -> list[float | None] | None:
        """Validate per-target roll inputs for batch APIs."""
        if len(target_ras) != len(target_decs):
            raise ValueError("target_ras and target_decs must have the same length")
        if target_rolls is None:
            return None
        if len(target_rolls) != len(target_ras):
            raise ValueError(
                "target_rolls must have the same length as target_ras and target_decs"
            )
        return list(target_rolls)

    def _evaluate_batch_uniform(
        self,
        ephemeris: Ephemeris,
        target_ras: list[float],
        target_decs: list[float],
        times: datetime
        | list[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = None,
        indices: int | list[int] | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
    ) -> list[ConstraintResult]:
        """Evaluate a batch where all targets share the same roll semantics."""
        rust_constraint = self._resolve_evaluation_constraint(None)

        rust_results = rust_constraint.evaluate_batch(
            ephemeris,
            target_ras,
            target_decs,
            times,
            indices,
            n_roll_samples=n_roll_samples,
            apparent=apparent,
        )
        return [
            ConstraintResult._from_rust_result(rust_result)
            for rust_result in rust_results
        ]

    def _in_constraint_batch_uniform(
        self,
        ephemeris: Ephemeris,
        target_ras: list[float],
        target_decs: list[float],
        times: datetime
        | list[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = None,
        indices: int | list[int] | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
    ) -> npt.NDArray[np.bool_]:
        """Evaluate a batch where all targets share the same roll semantics."""
        # When target_roll is None and the tree is roll-dependent the Rust backend
        # performs the coordinated roll sweep internally (combinators hoist
        # roll-independent siblings out of the loop, BrightStar caches its gnomonic
        # projections, SolarRoll computes the optimal roll once per cell).  Delegate
        # to it directly instead of looping in Python and rebuilding a fresh Rust
        # constraint per roll step.
        rust_constraint = self._resolve_evaluation_constraint(None)

        return cast(
            npt.NDArray[np.bool_],
            rust_constraint.in_constraint_batch(
                ephemeris,
                target_ras,
                target_decs,
                times,
                indices,
                n_roll_samples=n_roll_samples,
                apparent=apparent,
            ),
        )

    def _get_cached_rust_constraint(self) -> Any:
        """Return lazily cached Rust backend constraint for definition-only config."""
        if getattr(self, "_rust_constraint", None) is None:
            self._rust_constraint = _native_constraint(
                self.model_dump_json(context=_WITH_SAMPLES)
            )
        return self._rust_constraint

    def _get_cached_sweep_constraint(self) -> Any:
        """Return the lazily cached Rust backend constraint for free-roll evaluation.

        Differs from :meth:`_get_cached_rust_constraint` only in that boresight
        offsets with non-zero pitch/yaw are flagged ``roll_free``, which is how
        the Rust layer is told the spacecraft roll is free and must be swept.
        Without the flag every node carries a concrete ``roll_deg`` (the Pydantic
        field defaults to ``0.0``), so the Rust sweep would see a roll-independent
        tree and quietly return the fixed roll-0 answer.

        ``roll_deg`` is preserved as each instrument's mounting angle and the
        swept candidate is added to it, so several instruments hold their relative
        geometry as the spacecraft rolls.
        """
        if getattr(self, "_rust_sweep_constraint", None) is None:
            self._rust_sweep_constraint = self._to_rust_constraint(sweep_roll=True)
        return self._rust_sweep_constraint

    def _resolve_rust_constraint(
        self,
        target_roll: float | None,
    ) -> Any:
        """Use cached backend unless evaluation-time roll is explicitly provided."""
        if target_roll is None:
            return self._get_cached_rust_constraint()
        return self._to_rust_constraint(
            target_roll=target_roll,
        )

    def _resolve_evaluation_constraint(self, target_roll: float | None) -> Any:
        """Pick the Rust backend constraint matching this call's roll semantics.

        ``target_roll=None`` on a roll-dependent tree means "any spacecraft
        orientation is allowed", which the Rust layer evaluates as a coordinated
        sweep over the free-roll constraint; anything else is a fixed orientation
        and passes that roll to the cached definition-only backend.
        """
        if target_roll is None and self._is_roll_dependent():
            return self._get_cached_sweep_constraint()
        return self._get_cached_rust_constraint()

    def _to_rust_constraint(
        self,
        target_roll: float | None = None,
        *,
        sweep_roll: bool = False,
    ) -> Any:
        """Build a Rust Constraint, injecting evaluation-time roll if needed.

        Args:
            target_roll: Spacecraft roll (degrees) added on top of each boresight
                instrument offset.  ``None`` means no spacecraft roll is applied.
            sweep_roll: When ``True`` (used internally by
                :meth:`instantaneous_field_of_regard`), boresight-offset nodes
                with non-zero pitch/yaw have their ``roll_deg`` set to ``null`` so
                the Rust layer sweeps all spacecraft rolls for FoR computation.
        """

        config = self.model_dump(mode="json", context=_WITH_SAMPLES)

        def apply_eval_roll(node: Any) -> None:
            if not isinstance(node, dict):
                return

            node_type = node.get("type")

            if node_type == "boresight_offset":
                pitch = float(node.get("pitch_deg", 0.0) or 0.0)
                yaw = float(node.get("yaw_deg", 0.0) or 0.0)
                has_offset = abs(pitch) > 1.0e-12 or abs(yaw) > 1.0e-12

                base_roll = float(node.get("roll_deg") or 0.0)
                base_clockwise = bool(node.get("roll_clockwise", False))
                base_reference = str(
                    node.get("roll_reference", "north") or "north"
                ).lower()
                if base_reference not in {"sun", "north"}:
                    raise ValueError("roll_reference must be either 'sun' or 'north'")
                # Mirrors coordinated_roll_ccw_deg() in
                # src/constraints/constraint_wrapper/roll_convention.rs — the same
                # mounting-angle/candidate-roll composition, kept as a separate
                # implementation only because it runs on the Python side of the
                # PyO3 boundary. Keep the two in sync.
                base_ccw = -base_roll if base_clockwise else base_roll

                if sweep_roll and has_offset:
                    # Signal the Rust layer to sweep all spacecraft rolls.  The
                    # instrument's own mounting angle stays in ``roll_deg`` and each
                    # swept candidate is added to it, so a tree with several
                    # instruments keeps their relative mounting angles as the
                    # spacecraft rolls.
                    node["roll_free"] = True
                    node["roll_deg"] = base_roll
                    node["roll_clockwise"] = base_clockwise
                    node["roll_reference"] = base_reference
                elif target_roll is not None:
                    # target_roll is a coordinated *spacecraft*-frame roll, shared
                    # unchanged by every boresight node in the tree, expressed in
                    # one fixed physical convention (the same one
                    # ``roll_clockwise=False`` uses) — NOT reinterpreted through
                    # each node's own ``base_clockwise``. Only the instrument's own
                    # mounting angle (``base_roll``) goes through its own
                    # convention (via ``base_ccw``). Re-signing target_roll per
                    # node here would shift the relative orientation between a CW-
                    # and a CCW-convention node by twice target_roll as it varies,
                    # defeating the "coordinated spacecraft roll" this path models.
                    total_ccw = base_ccw + float(target_roll)
                    node["roll_deg"] = total_ccw
                    node["roll_clockwise"] = False
                    node["roll_reference"] = base_reference
                else:
                    # No spacecraft roll — preserve instrument offset unchanged.
                    node["roll_deg"] = base_roll
                    node["roll_clockwise"] = base_clockwise
                    node["roll_reference"] = base_reference

                inner = node.get("constraint")
                if isinstance(inner, dict):
                    apply_eval_roll(inner)
                return

            if node_type == "solar_roll":
                # Inject the spacecraft roll directly so the evaluator can compare
                # it to the solar-optimal roll.  Only inject when a roll is known
                # (not during a sweep_roll pass, which doesn't apply here).
                if target_roll is not None and not sweep_roll:
                    node["roll_deg"] = float(target_roll)
                return

            if node_type in {"bright_star", "body"}:
                # Polygon-FoV bright_star/body nodes rotate their own polygon
                # directly by roll_deg — there is no separate mounting angle to
                # compose, so target_roll simply overwrites it. A circular FoV
                # (no fov_polygon) or a plain body proximity check ignores roll
                # and is left untouched.
                if (
                    node.get("fov_polygon") is not None
                    and target_roll is not None
                    and not sweep_roll
                ):
                    node["roll_deg"] = float(target_roll)
                return

            if node_type in {"and", "or", "xor", "at_least"}:
                for child in node.get("constraints", []):
                    apply_eval_roll(child)
                return

            if node_type == "not":
                apply_eval_roll(node.get("constraint"))

        apply_eval_roll(config)
        return _native_constraint(json.dumps(config))

    def _is_roll_dependent(self) -> bool:
        """Return True if this constraint tree has a boresight offset with non-zero pitch/yaw."""
        config = self.model_dump(mode="json")

        def check(node: Any) -> bool:
            if not isinstance(node, dict):
                return False
            node_type = node.get("type")
            if node_type == "solar_roll":
                return True
            if node_type == "boresight_offset":
                pitch = float(node.get("pitch_deg", 0.0) or 0.0)
                yaw = float(node.get("yaw_deg", 0.0) or 0.0)
                if abs(pitch) > 1.0e-12 or abs(yaw) > 1.0e-12:
                    return True
                return check(node.get("constraint"))
            if node_type in {"and", "or", "xor", "at_least"}:
                return any(check(c) for c in node.get("constraints", []))
            if node_type == "not":
                return bool(check(node.get("constraint")))
            return False

        return check(config)

    def evaluate(
        self,
        ephemeris: Ephemeris,
        target_ra: float,
        target_dec: float,
        times: datetime
        | list[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = None,
        indices: int | list[int] | None = None,
        target_roll: float | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
    ) -> ConstraintResult:
        """
        Evaluate the constraint using the Rust backend.

        This method lazily creates the corresponding Rust constraint
        object on first use.

        Args:
            ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, or OEMEphemeris
            target_ra: Target right ascension in degrees (ICRS/J2000)
            target_dec: Target declination in degrees (ICRS/J2000)
            times: Optional time(s) within the ephemeris range; between stored
                samples, geometry is interpolated at the requested time.
            indices: Optional specific time index/indices to evaluate
            target_roll: Right-handed spacecraft roll about +X (degrees). When
                ``None`` (default) and the constraint is roll-dependent, sweeps
                ``n_roll_samples`` roll angles and returns violations only at
                timestamps where the target is blocked at **every** possible roll (i.e.
                no valid spacecraft orientation exists).  Pass an explicit roll value to
                evaluate at a fixed spacecraft roll.
            n_roll_samples: Number of roll angles to sweep when ``target_roll`` is ``None``
                and the constraint is roll-dependent.  Uniformly spaced over [0°, 360°).
                Default :data:`DEFAULT_N_ROLL_SAMPLES` (360 ≈ 1° resolution).
            apparent: Measure angles as the observer sees them (see
                :meth:`in_constraint_elementwise`). Default ``False``.

        Returns:
            ConstraintResult containing violation windows
        """
        if n_roll_samples <= 0:
            raise ValueError("n_roll_samples must be a positive integer")

        # A free-roll evaluation is a single Rust call, not a Python loop over
        # roll angles: the sweep has to stay inside Rust for the result to carry
        # visibility windows and their start_cause/end_cause, which are derived
        # from per-leaf state at the roll the sweep actually selected.
        rust_constraint = self._resolve_evaluation_constraint(target_roll)

        roll_kwargs = {} if target_roll is None else {"target_roll": target_roll}
        rust_result = rust_constraint.evaluate(
            ephemeris,
            target_ra,
            target_dec,
            times,
            indices,
            n_roll_samples=n_roll_samples,
            apparent=apparent,
            **roll_kwargs,
        )

        # Convert to Pydantic model - Rust now returns datetime objects directly
        return ConstraintResult._from_rust_result(rust_result)

    def evaluate_batch(
        self,
        ephemeris: Ephemeris,
        target_ras: list[float],
        target_decs: list[float],
        times: datetime
        | list[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = None,
        indices: int | list[int] | None = None,
        target_rolls: Sequence[float | None] | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
    ) -> list[ConstraintResult]:
        """Evaluate the constraint for multiple targets and return one result per target.

        Requested times use the same bounded interpolation as :meth:`in_constraint`.

        Args:
            target_rolls: Optional per-target spacecraft roll angles (degrees). Must have
                the same length as ``target_ras`` and ``target_decs``. Each entry may be
                ``None`` to sweep all rolls for that target, or a float for a fixed roll.
                Pass ``None`` (not a list) to sweep rolls for all targets uniformly.
        """
        if n_roll_samples <= 0:
            raise ValueError("n_roll_samples must be a positive integer")
        normalized_target_rolls = self._normalize_target_rolls(
            target_ras,
            target_decs,
            target_rolls,
        )

        if normalized_target_rolls is None:
            return self._evaluate_batch_uniform(
                ephemeris,
                target_ras,
                target_decs,
                times=times,
                indices=indices,
                n_roll_samples=n_roll_samples,
                apparent=apparent,
            )

        if any(roll is None for roll in normalized_target_rolls):
            free = [i for i, roll in enumerate(normalized_target_rolls) if roll is None]
            fixed = [
                i for i, roll in enumerate(normalized_target_rolls) if roll is not None
            ]
            free_results = self._evaluate_batch_uniform(
                ephemeris,
                [target_ras[i] for i in free],
                [target_decs[i] for i in free],
                times=times,
                indices=indices,
                n_roll_samples=n_roll_samples,
                apparent=apparent,
            )
            if not fixed:
                return free_results
            fixed_results = self.evaluate_batch(
                ephemeris,
                [target_ras[i] for i in fixed],
                [target_decs[i] for i in fixed],
                times=times,
                indices=indices,
                target_rolls=[normalized_target_rolls[i] for i in fixed],
                n_roll_samples=n_roll_samples,
                apparent=apparent,
            )
            ordered = dict(zip(free + fixed, free_results + fixed_results, strict=True))
            return [ordered[i] for i in range(len(target_ras))]

        rust_results = self._get_cached_rust_constraint().evaluate_batch(
            ephemeris,
            target_ras,
            target_decs,
            times,
            indices,
            target_rolls=cast(list[float], normalized_target_rolls),
            n_roll_samples=n_roll_samples,
            apparent=apparent,
        )
        return [ConstraintResult._from_rust_result(result) for result in rust_results]

    def in_constraint_batch(
        self,
        ephemeris: Ephemeris,
        target_ras: list[float],
        target_decs: list[float],
        times: datetime
        | list[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = None,
        indices: int | list[int] | None = None,
        target_rolls: Sequence[float | None] | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
    ) -> npt.NDArray[np.bool_]:
        """
        Check if targets are in-constraint for multiple RA/Dec positions (vectorized).

        This method lazily creates the corresponding Rust constraint
        object on first use and evaluates it for multiple RA/Dec positions.

        Args:
            ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, or OEMEphemeris
            target_ras: List of target right ascensions in degrees (ICRS/J2000)
            target_decs: List of target declinations in degrees (ICRS/J2000)
            times: Optional time(s) within the ephemeris range; between stored
                samples, geometry is interpolated at the requested time.
            indices: Optional specific time index/indices to evaluate
            target_rolls: Optional per-target spacecraft roll angles (degrees), one
                value per target. Each entry may be ``None`` to evaluate that target
                without a fixed spacecraft roll, using only the target coordinates.
                When an entry is ``None`` and the constraint has a boresight offset with
                non-zero pitch/yaw, sweeps ``n_roll_samples`` roll angles and returns
                ``True`` (violated) only if violated at **every** possible roll.
                Must have the same length as ``target_ras`` and ``target_decs``.
                If you want to sweep rolls for all targets, pass ``None`` instead.
            n_roll_samples: Number of roll angles to sweep when ``target_roll`` is ``None``
                and the constraint is roll-dependent.  Uniformly spaced over [0°, 360°).
                Default :data:`DEFAULT_N_ROLL_SAMPLES` (360 ≈ 1° resolution).
            apparent: Measure angles as the observer sees them rather than
                geometrically. The Earth, Sun and Moon are placed where their light
                arrives from (reception light time, solar deflection and the
                aberration of the observer's barycentric velocity) and each target
                is aberrated for the same velocity. Needs a planetary SPICE kernel
                (``ensure_planetary_ephemeris()``). The default, ``False``, keeps
                the geometric convention. See "Geometric and apparent angles" in
                the constraints documentation for what is and is not corrected.

        Returns:
            2D numpy array of shape (n_targets, n_times) with boolean violation status
        """
        if n_roll_samples <= 0:
            raise ValueError("n_roll_samples must be a positive integer")
        normalized_target_rolls = self._normalize_target_rolls(
            target_ras,
            target_decs,
            target_rolls,
        )

        if normalized_target_rolls is None:
            return self._in_constraint_batch_uniform(
                ephemeris,
                target_ras,
                target_decs,
                times=times,
                indices=indices,
                n_roll_samples=n_roll_samples,
                apparent=apparent,
            )

        if any(roll is None for roll in normalized_target_rolls):
            free = [i for i, roll in enumerate(normalized_target_rolls) if roll is None]
            fixed = [
                i for i, roll in enumerate(normalized_target_rolls) if roll is not None
            ]
            free_mask = self._in_constraint_batch_uniform(
                ephemeris,
                [target_ras[i] for i in free],
                [target_decs[i] for i in free],
                times=times,
                indices=indices,
                n_roll_samples=n_roll_samples,
                apparent=apparent,
            )
            if not fixed:
                return free_mask
            result = np.empty((len(target_ras), free_mask.shape[1]), dtype=np.bool_)
            result[free] = free_mask
            result[fixed] = self.in_constraint_batch(
                ephemeris,
                [target_ras[i] for i in fixed],
                [target_decs[i] for i in fixed],
                times=times,
                indices=indices,
                target_rolls=[normalized_target_rolls[i] for i in fixed],
                n_roll_samples=n_roll_samples,
                apparent=apparent,
            )
            return result

        return cast(
            npt.NDArray[np.bool_],
            self._get_cached_rust_constraint().in_constraint_batch(
                ephemeris,
                target_ras,
                target_decs,
                times,
                indices,
                target_rolls=cast(list[float], normalized_target_rolls),
                n_roll_samples=n_roll_samples,
                apparent=apparent,
            ),
        )

    def _roll_groups(
        self,
        target_ras: Sequence[float] | npt.ArrayLike,
        target_decs: Sequence[float] | npt.ArrayLike,
        target_rolls: Sequence[float | None] | None,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        list[tuple[npt.NDArray[np.intp], Any, list[float] | None]],
    ]:
        """Split targets as :meth:`in_constraint_batch` does: those without a
        roll go to the backend that leaves the roll free, the others to the
        fixed-roll backend with their rolls. Returns the coordinates and, for
        each group, its target indices, backend and rolls."""
        ras = _coordinates(target_ras, "target_ras")
        decs = _coordinates(target_decs, "target_decs")
        if ras.ndim != 1 or ras.shape != decs.shape:
            raise ValueError("target_ras and target_decs must have the same length")
        if target_rolls is None:
            everything = np.arange(len(ras))
            return (
                ras,
                decs,
                [(everything, self._resolve_evaluation_constraint(None), None)],
            )
        if len(target_rolls) != len(ras):
            raise ValueError(
                "target_rolls must have the same length as target_ras and target_decs"
            )
        free = np.array(
            [i for i, roll in enumerate(target_rolls) if roll is None], dtype=np.intp
        )
        fixed = np.array(
            [i for i, roll in enumerate(target_rolls) if roll is not None],
            dtype=np.intp,
        )
        groups: list[tuple[npt.NDArray[np.intp], Any, list[float] | None]] = []
        if len(free):
            groups.append((free, self._resolve_evaluation_constraint(None), None))
        if len(fixed):
            # By position, as the groups above are: indexing a pandas Series
            # looks its label up, which is another row once a table is sorted.
            rolls = [
                _roll(roll, i)
                for i, roll in enumerate(target_rolls)
                if roll is not None
            ]
            groups.append((fixed, self._get_cached_rust_constraint(), rolls))
        return ras, decs, groups

    def violated_count(
        self,
        ephemeris: Ephemeris,
        target_ras: Sequence[float] | npt.ArrayLike,
        target_decs: Sequence[float] | npt.ArrayLike,
        times: datetime | Sequence[datetime] | npt.NDArray[Any] | Time | None = None,
        indices: int | list[int] | None = None,
        target_rolls: Sequence[float | None] | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
        fraction: bool = False,
    ) -> npt.NDArray[np.int64] | npt.NDArray[np.float64]:
        """Count the times at which each target is in-constraint.

        The row sums of :meth:`in_constraint_batch`, for the same arguments,
        without the ``(n_targets, n_times)`` mask: targets are evaluated a
        block at a time and only each one's count is kept, so memory does not
        grow with the number of targets.

        Args:
            fraction: Return the violated fraction of the times instead of the
                count (NaN when no time is evaluated). The visible fraction is
                one minus it.

        The other arguments are those of :meth:`in_constraint_batch`.

        Returns:
            int64 array of shape ``(n_targets,)``, the number of times at which
            each target violates the constraint; or, with ``fraction=True``, a
            float array of that number divided by the number of times.
        """
        if n_roll_samples <= 0:
            raise ValueError("n_roll_samples must be a positive integer")
        ras, decs, groups = self._roll_groups(target_ras, target_decs, target_rolls)
        counts = np.zeros(len(ras), dtype=np.int64)
        n_times = 0
        for members, backend, rolls in groups:
            counts[members], n_times = backend.violated_count(
                ephemeris,
                ras[members],
                decs[members],
                self._elementwise_times(times),
                indices,
                target_rolls=rolls,
                n_roll_samples=n_roll_samples,
                apparent=apparent,
            )
        if not fraction:
            return counts
        if n_times == 0:
            return np.full(len(ras), np.nan)
        return counts / float(n_times)

    def visibility_windows(
        self,
        ephemeris: Ephemeris,
        target_ras: Sequence[float] | npt.ArrayLike,
        target_decs: Sequence[float] | npt.ArrayLike,
        times: datetime | Sequence[datetime] | npt.NDArray[Any] | Time | None = None,
        indices: int | list[int] | None = None,
        target_rolls: Sequence[float | None] | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
    ) -> list[npt.NDArray[np.int64]]:
        """Find the visibility windows of each target.

        A window is a run of consecutive evaluated times at which the target
        does not violate the constraint: a run of ``False`` in the target's row
        of :meth:`in_constraint_batch`, for the same arguments. The mask itself
        is not built: targets are evaluated a block at a time and only the
        bounds of each one's runs are kept.

        The arguments are those of :meth:`in_constraint_batch`.

        Returns:
            One int64 array per target, of shape ``(n_windows, 2)``: the index
            of the first and of the last time of each window, in time order.
            Both are inclusive, and index the evaluated times (``times``,
            ``indices``, or every ephemeris timestamp), so ``times[w[:, 0]]``
            and ``times[w[:, 1]]`` are the window starts and ends. A target
            that is never visible has an array of shape ``(0, 2)``.
        """
        if n_roll_samples <= 0:
            raise ValueError("n_roll_samples must be a positive integer")
        ras, decs, groups = self._roll_groups(target_ras, target_decs, target_rolls)
        # Every target of a group is assigned below. The shared empty array
        # only stands in for a target that belongs to no group.
        no_windows: npt.NDArray[np.int64] = np.empty((0, 2), dtype=np.int64)
        windows: list[npt.NDArray[np.int64]] = [no_windows] * len(ras)
        for members, backend, rolls in groups:
            counts, bounds, _ = backend.visibility_windows(
                ephemeris,
                ras[members],
                decs[members],
                self._elementwise_times(times),
                indices,
                target_rolls=rolls,
                n_roll_samples=n_roll_samples,
                apparent=apparent,
            )
            if len(members) == 0:
                continue
            # Each target's windows are a view of its rows of `bounds`.
            stops = np.cumsum(counts)
            starts = stops - counts
            for member, start, stop in zip(
                members.tolist(), starts.tolist(), stops.tolist(), strict=True
            ):
                windows[member] = bounds[start:stop]
        return windows

    @staticmethod
    def _elementwise_times(
        times: datetime | Sequence[datetime] | npt.NDArray[Any] | Time | None,
    ) -> datetime | list[datetime] | npt.NDArray[np.datetime64] | Time | None:
        """Normalise elementwise ``times``. A ``datetime64`` array or an astropy
        ``Time`` is passed through as it is: the Rust side reads it directly,
        without a Python ``datetime`` per element."""
        if isinstance(times, np.ndarray) and np.issubdtype(times.dtype, np.datetime64):
            return cast(npt.NDArray[np.datetime64], times)
        if times is None or isinstance(times, datetime) or hasattr(times, "jd1"):
            return times
        return list(times)

    def _elementwise_backend(
        self,
        target_rolls: Sequence[float | None] | None,
        roll_offsets: Sequence[float | None] | None = None,
    ) -> tuple[Any, list[float | None] | None, list[float | None] | None]:
        """Pick the Rust constraint with the same roll semantics as the batch APIs.

        Free-roll entries on a roll-dependent tree need the sweep backend; a fully
        fixed-roll call uses the definition-only backend, as ``in_constraint_batch``
        does. Fixed rolls evaluate identically on either backend. An offset from
        the nominal roll fixes the roll of its element as an explicit roll does.
        """
        if target_rolls is not None and roll_offsets is not None:
            raise ValueError("Cannot specify both 'target_rolls' and 'roll_offsets'")
        rolls = None if target_rolls is None else list(target_rolls)
        offsets = None if roll_offsets is None else list(roll_offsets)
        given = rolls if offsets is None else offsets
        if given is not None and all(roll is not None for roll in given):
            return self._get_cached_rust_constraint(), rolls, offsets
        return self._resolve_evaluation_constraint(None), rolls, offsets

    def in_constraint_elementwise(
        self,
        ephemeris: Ephemeris,
        target_ras: Sequence[SupportsFloat] | npt.ArrayLike,
        target_decs: Sequence[SupportsFloat] | npt.ArrayLike,
        times: datetime | Sequence[datetime] | npt.NDArray[Any] | Time | None = None,
        target_rolls: Sequence[float | None] | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
        roll_offsets: Sequence[float | None] | None = None,
    ) -> npt.NDArray[np.bool_]:
        """Check targets paired elementwise with times (no target x time grid).

        Element ``i`` is the target ``(target_ras[i], target_decs[i])`` at
        ``times[i]``. The result equals the diagonal of
        :meth:`in_constraint_batch` evaluated over every target and time, but
        costs O(N) instead of O(N^2).

        Args:
            ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris,
                OEMEphemeris, FileEphemeris, or ParquetEphemeris
            target_ras: Right ascensions in degrees (ICRS/J2000), length N
            target_decs: Declinations in degrees (ICRS/J2000), length N
            times: One time per element (length N; a list of datetimes or a
                ``datetime64`` array). Times may be unsorted, duplicated, and
                between ephemeris samples (geometry is interpolated, as in
                :meth:`in_constraint`), but must lie within the ephemeris range.
                ``None`` pairs element ``i`` with ephemeris timestamp ``i`` (N must
                equal the ephemeris length).
            target_rolls: Optional per-element spacecraft roll (degrees); ``None``
                entries sweep ``n_roll_samples`` rolls for roll-dependent
                constraints, as in :meth:`in_constraint_batch`.
            n_roll_samples: Roll angles swept in the free-roll case.
            apparent: Measure angles as the observer sees them rather than
                geometrically. The Earth, Sun and Moon are placed where their light
                arrives from (reception light time, solar deflection and the
                aberration of the observer's barycentric velocity) and each target
                is aberrated for the same velocity. Needs a planetary SPICE kernel
                (``ensure_planetary_ephemeris()``). The default, ``False``, keeps
                the geometric convention. See "Geometric and apparent angles" in
                the constraints documentation for what is and is not corrected.
            roll_offsets: Optional per-element spacecraft roll, in degrees from
                the nominal roll of that element, in place of ``target_rolls``
                (the two cannot be combined). The nominal roll is the one that
                turns body +Y toward the Sun, the solar-optimal roll of a +Y
                panel, for the element's own target and time; with
                ``apparent=True`` it is taken from the apparent directions.
                Element ``i`` is evaluated at ``nominal_i + roll_offsets[i]``
                exactly as if that roll had been passed in ``target_rolls``, so
                one call replaces a call to read the nominal roll and a second
                to apply the offset. ``None`` entries are elements without a
                roll. For a :class:`StrayLightConstraint` an entry takes the
                place of ``roll_offset_deg`` for its element.

        Returns:
            1D boolean array of shape (N,), ``True`` where the constraint is
            violated.

        Raises:
            ValueError: On length mismatches or times outside the ephemeris range.
        """
        backend, rolls, offsets = self._elementwise_backend(target_rolls, roll_offsets)
        return cast(
            npt.NDArray[np.bool_],
            backend.in_constraint_elementwise(
                ephemeris,
                target_ras,
                target_decs,
                self._elementwise_times(times),
                target_rolls=rolls,
                n_roll_samples=n_roll_samples,
                apparent=apparent,
                roll_offsets=offsets,
            ),
        )

    def evaluate_elementwise(
        self,
        ephemeris: Ephemeris,
        target_ras: Sequence[SupportsFloat] | npt.ArrayLike,
        target_decs: Sequence[SupportsFloat] | npt.ArrayLike,
        times: datetime | Sequence[datetime] | npt.NDArray[Any] | Time | None = None,
        target_rolls: Sequence[float | None] | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
        roll_offsets: Sequence[float | None] | None = None,
    ) -> ElementwiseResult:
        """Evaluate targets paired elementwise with times, with per-element values.

        Same pairing, time handling, roll semantics (``target_rolls`` or
        ``roll_offsets``), ``apparent`` option and polarity as
        :meth:`in_constraint_elementwise`. With ``apparent=True`` the
        ``constraint_values`` are the apparent angles; ``ras`` and ``decs`` remain
        the catalogue coordinates passed in.

        Returns:
            :class:`~rust_ephem.ElementwiseResult` with ``constraint_array``
            (N,) bool (``True`` = violated), ``visibility_flags``,
            ``constraint_values`` (dict of (N,) float arrays with the same keys
            :meth:`evaluate_batch` reports, e.g. ``sun.sun_angle_deg`` inside a
            combinator), ``component_violated``, ``component_order`` (its keys
            in the order the rules were written), ``first_violated`` ((N,) str
            array: the first rule in that order violated where the constraint
            is, ``""`` where it is satisfied), ``cause_value_keys``,
            ``timestamp``, ``ras`` and ``decs``.
        """
        backend, rolls, offsets = self._elementwise_backend(target_rolls, roll_offsets)
        return cast(
            ElementwiseResult,
            backend.evaluate_elementwise(
                ephemeris,
                target_ras,
                target_decs,
                self._elementwise_times(times),
                target_rolls=rolls,
                n_roll_samples=n_roll_samples,
                apparent=apparent,
                roll_offsets=offsets,
            ),
        )

    def evaluate_grid(
        self,
        ephemeris: Ephemeris,
        target_ras: Sequence[SupportsFloat] | npt.ArrayLike,
        target_decs: Sequence[SupportsFloat] | npt.ArrayLike,
        times: datetime
        | Sequence[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = None,
        indices: int | list[int] | None = None,
        target_rolls: Sequence[float | None] | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
    ) -> GridResult:
        """Evaluate every target at every time and return the grid as arrays.

        Same arguments, time handling, roll semantics, ``apparent`` option and
        polarity as :meth:`evaluate_batch`, but without building one result per
        target: the mask, the named values and the per-rule masks come back as
        ``(n_targets, n_times)`` arrays. Use it when the values of the whole
        grid are wanted; use :meth:`in_constraint_batch` for the mask alone and
        :meth:`evaluate_batch` when every target's violation windows are.

        Args:
            ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris,
                OEMEphemeris, FileEphemeris, or ParquetEphemeris
            target_ras: Right ascensions in degrees (ICRS/J2000), length M
            target_decs: Declinations in degrees (ICRS/J2000), length M
            times: Optional time(s) within the ephemeris range; between stored
                samples, geometry is interpolated at the requested time.
            indices: Optional specific time index/indices to evaluate
            target_rolls: Optional per-target spacecraft roll (degrees); ``None``
                entries (or ``target_rolls=None``) sweep ``n_roll_samples`` rolls
                for roll-dependent constraints, as in :meth:`in_constraint_batch`.
            n_roll_samples: Roll angles swept in the free-roll case.
            apparent: Measure angles as the observer sees them rather than
                geometrically (see :meth:`in_constraint_batch`).

        Returns:
            :class:`~rust_ephem.GridResult` with ``constraint_array``
            ``(M, N)`` bool (``True`` = violated; equal to
            :meth:`in_constraint_batch`), ``visibility_flags``,
            ``constraint_values`` (dict of ``(M, N)`` float arrays with the keys
            :meth:`evaluate_batch` reports), ``component_violated`` (dict of
            ``(M, N)`` bool arrays keyed by cause tag), ``component_order``
            (its keys in the order the rules were written), ``first_violated``
            (``(M, N)`` str array: the first rule in that order violated where
            the constraint is, ``""`` where it is satisfied),
            ``cause_value_keys``, ``constraint_name``, ``timestamp`` (length N),
            ``ras`` and ``decs`` (length M). ``result.target(i)`` builds the
            :class:`ConstraintResult`-like result of one target, with its
            violation and visibility windows, on demand. The grid arrays
            and ``timestamp`` are read-only; ``ras`` and ``decs`` are copies.
        """
        if n_roll_samples <= 0:
            raise ValueError("n_roll_samples must be a positive integer")
        backend, rolls, _ = self._elementwise_backend(target_rolls)
        grid_times = self._elementwise_times(times)
        return cast(
            GridResult,
            backend.evaluate_grid(
                ephemeris,
                target_ras,
                target_decs,
                grid_times,
                indices,
                target_rolls=rolls,
                n_roll_samples=n_roll_samples,
                apparent=apparent,
            ),
        )

    def in_constraint(
        self,
        time: datetime | list[datetime] | npt.NDArray[np.datetime64] | Time,
        ephemeris: Ephemeris,
        target_ra: float,
        target_dec: float,
        target_roll: float | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
    ) -> bool | list[bool]:
        """Check if target is in-constraint at given time(s).

        This method performs full constraint evaluation for the given times.
        Use this to check constraint status without pre-computing evaluate().
        Between stored samples, Cartesian position/velocity states use cubic
        Hermite interpolation, then angles and constraint results are recomputed.
        Exact timestamps use the original samples. Times outside the sampled
        range raise ValueError; there is no extrapolation. Accuracy depends on
        the source sample spacing and state-vector accuracy; interpolation does
        not add orbit information or detect unsampled constraint crossings.

        **API Note:** This differs from ConstraintResult.in_constraint() which
        operates on pre-evaluated timestamps. Use this method when you need
        to check arbitrary times, and use ConstraintResult.in_constraint()
        only for times already evaluated via evaluate().

        Args:
            time: The time(s) to check, within the ephemeris range. Can be a single datetime,
                  list of datetimes, or numpy array of datetimes.
            ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, or OEMEphemeris
            target_ra: Target right ascension in degrees (ICRS/J2000)
            target_dec: Target declination in degrees (ICRS/J2000)
            target_roll: Right-handed spacecraft roll about +X (degrees). When
                ``None`` (default) and the constraint is roll-dependent, sweeps
                ``n_roll_samples`` roll angles and returns ``True`` (violated)
                only if violated at **every** possible roll (i.e. no valid roll exists).
            n_roll_samples: Number of roll angles to sweep when ``target_roll`` is ``None``
                and the constraint is roll-dependent.  Uniformly spaced over [0°, 360°).
                Default :data:`DEFAULT_N_ROLL_SAMPLES` (360 ≈ 1° resolution).
            apparent: Measure angles as the observer sees them rather than
                geometrically (see :meth:`in_constraint_batch`). Needs a planetary
                SPICE kernel. Default ``False``.

        Returns:
            True if constraint is violated at the given time(s) (in-constraint).
            False if constraint is satisfied (out-of-constraint).
            Returns a single bool for a single time, or a list of bools for multiple times.
        """
        if n_roll_samples <= 0:
            raise ValueError("n_roll_samples must be a positive integer")

        # As in evaluate(): the roll sweep runs inside Rust, which searches for a
        # single orientation clearing the whole tree rather than combining
        # per-roll answers after the fact.
        rust_constraint = self._resolve_evaluation_constraint(target_roll)
        return cast(
            bool | list[bool],
            rust_constraint.in_constraint(
                time,
                ephemeris,
                target_ra,
                target_dec,
                target_roll,
                n_roll_samples,
                apparent,
            ),
        )

    def roll_range(
        self,
        time: datetime,
        ephemeris: Ephemeris,
        target_ra: float,
        target_dec: float,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
    ) -> list[tuple[float, float]]:
        """Return contiguous roll-angle intervals (degrees) where the constraint is satisfied.

        Sweeps ``n_roll_samples`` uniformly-spaced spacecraft roll angles over [0°, 360°),
        identifies those where the constraint is ``False`` (not violated), and collapses
        adjacent valid samples into ``(min_deg, max_deg)`` intervals.

        Args:
            time: A single datetime within the ephemeris range (inclusive).
            ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, or OEMEphemeris
            target_ra: Target right ascension in degrees (ICRS/J2000)
            target_dec: Target declination in degrees (ICRS/J2000)
            n_roll_samples: Number of uniformly-spaced roll angles to test over [0°, 360°).
                Default 360 (1° resolution).

        Returns:
            List of ``(min_deg, max_deg)`` tuples, one per contiguous valid interval.
            Empty list if no roll is valid.
        """
        if n_roll_samples <= 0:
            raise ValueError("n_roll_samples must be a positive integer")
        return cast(
            list[tuple[float, float]],
            self._get_cached_rust_constraint().roll_range(
                time, ephemeris, target_ra, target_dec, n_roll_samples
            ),
        )

    def route_around(
        self,
        ephemeris: Ephemeris,
        start_ra: float,
        start_dec: float,
        end_ra: float,
        end_dec: float,
        time: datetime | float | None = None,
        index: int | None = None,
        target_roll: float | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        samples: int = 50,
        margin_deg: float = 5.0,
        grow_margin: bool = True,
        apparent: bool = False,
    ) -> RouteResult:
        """Find a single waypoint around a sampled constraint crossing.

        Pointings are ICRS degrees. Supply exactly one of ``time`` (UTC datetime
        or Unix seconds) or ``index``. Time selects the ephemeris sample at or
        before it; all checks use that one sample. Times outside the ephemeris
        range are rejected. Naive datetimes mean UTC.
        With ``target_roll=None``, each point is blocked only if every sampled
        spacecraft roll violates the combined constraint.

        By default, candidates are offset perpendicular to the arc plane,
        starting at ``margin_deg`` and doubling up to 90 degrees. Set
        ``grow_margin=False`` to reproduce coast-sim's legacy candidate geometry
        for regression comparisons. ``margin_deg`` must be in (0, 90]. It is an
        initial offset from the first blocked sample, not a clearance from the
        boundary.

        ``samples`` (at least 1) divides each arc into equal fractions: the
        direct arc includes endpoints, and validation legs exclude endpoints.
        Returned routes are clear on that grid; undersampling can miss hazards.
        A blocked endpoint prevents a waypoint. ``first_violation`` always
        records the first blocked direct sample. ``detour_deg`` is the total
        length of both legs, not the extra distance. A violated result without
        a waypoint means no candidate validated. Antipodal arcs use a stable,
        deterministic plane; negligible slews do not produce waypoints.

        With ``apparent=True`` the route is found in the sky as the observer
        sees it (apparent Earth, Sun and Moon; end points taken to their proper
        directions, as in :meth:`in_constraint_batch`). The waypoint is still
        returned in catalogue (ICRS) coordinates. Needs a planetary SPICE kernel.
        """
        constraint = cast(
            rust_ephem.Constraint, self._resolve_evaluation_constraint(target_roll)
        )
        return constraint.route_around(
            ephemeris,
            start_ra,
            start_dec,
            end_ra,
            end_dec,
            time=time,
            index=index,
            target_roll=target_roll,
            n_roll_samples=n_roll_samples,
            samples=samples,
            margin_deg=margin_deg,
            grow_margin=grow_margin,
            apparent=apparent,
        )

    def instantaneous_field_of_regard(
        self,
        ephemeris: Ephemeris,
        time: datetime | None = None,
        index: int | None = None,
        n_points: int = DEFAULT_N_POINTS,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        target_roll: float | None = None,
        apparent: bool = False,
    ) -> float:
        """Compute instantaneous field of regard in steradians.

        Field of regard is the visible solid angle at a single timestamp,
        where visibility is defined by constraint not violated (False).

        When ``target_roll`` is not specified, boresight-offset constraints with
        non-zero pitch/yaw are evaluated by sweeping ``n_roll_samples`` spacecraft
        roll angles uniformly over [0°, 360°) and counting a sky direction as
        accessible if *any* roll satisfies the inner constraint.  This gives the
        maximum accessible sky over all possible spacecraft orientations.

        To evaluate at a specific spacecraft roll angle, pass ``target_roll``.

        Args:
            ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, or OEMEphemeris
            time: Specific datetime to evaluate (must exist in ephemeris)
            index: Specific time index to evaluate
            n_points: Number of Fibonacci-sphere samples for sky integration
            n_roll_samples: Number of spacecraft roll angles to sweep when
                ``target_roll`` is not specified and boresight pitch/yaw offsets
                are present (uniformly spaced over [0°, 360°)).  Ignored when
                ``target_roll`` is given or no pitch/yaw offset is defined.
                Default :data:`DEFAULT_N_ROLL_SAMPLES` (360 ≈ 1° resolution).
                Can be reduced (e.g., 72 for 5° resolution) for faster evaluation.
            target_roll: Spacecraft roll angle (degrees) about the boresight +X axis.
                When ``None`` (default), FoR sweeps all possible roll angles for
                boresight-offset constraints with non-zero pitch/yaw.
            apparent: Place the Earth, Sun and Moon where the observer sees them
                (light time, solar deflection, aberration), so the result is the
                clear solid angle of the apparent sky. Needs a planetary SPICE
                kernel. Default ``False`` (geometric).

        Returns:
            Visible solid angle in steradians (range [0, 4π])

        Raises:
            ValueError: If exactly one of time/index is not provided
        """
        if target_roll is None:
            rust_constraint_any = cast(Any, self._get_cached_sweep_constraint())
        else:
            rust_constraint_any = cast(
                Any, self._resolve_rust_constraint(target_roll=target_roll)
            )
        return float(
            rust_constraint_any.instantaneous_field_of_regard(
                ephemeris,
                time=time,
                index=index,
                n_points=n_points,
                n_roll_samples=n_roll_samples,
                apparent=apparent,
            )
        )

    def evaluate_moving_body(
        self,
        ephemeris: Ephemeris,
        target_ras: list[float] | npt.ArrayLike | None = None,
        target_decs: list[float] | npt.ArrayLike | None = None,
        times: datetime
        | list[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = None,
        body: str | int | None = None,
        use_horizons: bool = False,
        spice_kernel: str | None = None,
        target_roll: float | None = None,
        apparent: bool = False,
    ) -> MovingVisibilityResult:
        """Evaluate constraint for a moving body (varying RA/Dec over time).

        This method evaluates the constraint for a body whose position changes over time,
        such as a comet, asteroid, or planet. It returns detailed results including
        per-timestamp violation status, visibility windows, and the body's coordinates.

        There are two ways to specify the body's position:
        1. Explicit coordinates: Provide `target_ras`, `target_decs`, and optionally `times`
        2. Body lookup: Provide `body` name/ID and optionally `use_horizons` to query positions

        Args:
            ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, or OEMEphemeris
            target_ras: Array of right ascensions in degrees (ICRS/J2000)
            target_decs: Array of declinations in degrees (ICRS/J2000)
            times: Timestamps matching the ras/decs length. Exact ephemeris times
                select the matching rows. Off-grid tracks retain positional
                pairing with the first N ephemeris rows and the supplied labels;
                no interpolation is performed. Off-grid tracks cannot exceed the
                ephemeris length.
            body: Body identifier (NAIF ID or name like "Jupiter", "90004910")
            use_horizons: If True, query JPL Horizons for body positions (default: False)
            spice_kernel: Path or URL to a SPICE kernel file for body positions.
                Can be a local path or URL (e.g., from JPL Horizons SPK files).
            apparent: Measure angles as the observer sees them. The Earth, Sun
                and Moon are apparent, as in :meth:`in_constraint_batch`. A
                ``body`` is placed where its light arrives from (light time,
                solar deflection, aberration) and the returned ``ras``/``decs``
                are those apparent coordinates; this needs the body in a SPICE
                kernel and cannot be combined with ``use_horizons``. A supplied
                track is corrected for deflection and aberration only (it should
                already allow for light time) and is returned as supplied.
                Default ``False`` (geometric).

        Returns:
            MovingVisibilityResult with per-timestamp violation flags, visibility flags,
            RA/Dec coordinates, and merged visibility windows.

        Example:
            >>> # Using body name (queries SPICE or Horizons for positions)
            >>> result = constraint.evaluate_moving_body(ephem, body="Jupiter")
            >>> # Using explicit coordinates for a comet
            >>> result = constraint.evaluate_moving_body(ephem, target_ras=ras, target_decs=decs)
            >>> # Using a SPICE kernel for an asteroid
            >>> result = constraint.evaluate_moving_body(
            ...     ephem, body="2000001", spice_kernel="/path/to/ceres.bsp"
            ... )
        """
        rust_constraint = self._resolve_rust_constraint(
            target_roll=target_roll,
        )

        # Convert array-like to lists of floats if needed
        ras_list: list[float] | None = None
        decs_list: list[float] | None = None
        if target_ras is not None:
            ras_list = np.asarray(target_ras, dtype=float).tolist()
        if target_decs is not None:
            decs_list = np.asarray(target_decs, dtype=float).tolist()
        body_str = str(body) if body is not None else None

        # Call Rust implementation - returns MovingBodyResult object
        rust_result = rust_constraint.evaluate_moving_body(
            ephemeris,
            ras_list,
            decs_list,
            times,
            body_str,
            use_horizons,
            spice_kernel,
            apparent,
        )

        # Convert Rust VisibilityWindow objects to VisibilityWindowResult
        visibility_windows = [
            VisibilityWindowResult(
                start_time=w.start_time,
                end_time=w.end_time,
                duration_seconds=w.duration_seconds,
                start_cause=w.start_cause,
                end_cause=w.end_cause,
            )
            for w in rust_result.visibility
        ]

        # Convert constraint_array (violations) to visibility_flags (satisfied)
        visibility_flags = [not v for v in rust_result.constraint_array]

        return MovingVisibilityResult(
            timestamps=rust_result.timestamp,
            ras=rust_result.ras,
            decs=rust_result.decs,
            constraint_array=rust_result.constraint_array,
            visibility_flags=visibility_flags,
            visibility=visibility_windows,
            all_satisfied=rust_result.all_satisfied,
            constraint_name=rust_result.constraint_name,
            constraint_values=rust_result.constraint_values,
            cause_value_keys=rust_result.cause_value_keys,
        )

    def and_(self, other: ConstraintConfig) -> AndConstraint:
        """Combine this constraint with another using logical AND

        Args:
            other: Another constraint

        Returns:
            AndConstraint combining both constraints
        """
        return AndConstraint(constraints=[cast("ConstraintConfig", self), other])

    def or_(self, other: ConstraintConfig) -> OrConstraint:
        """Combine this constraint with another using logical OR

        Args:
            other: Another constraint

        Returns:
            OrConstraint combining both constraints
        """
        return OrConstraint(constraints=[cast("ConstraintConfig", self), other])

    def xor_(self, other: ConstraintConfig) -> XorConstraint:
        """Combine this constraint with another using logical XOR

        Args:
            other: Another constraint

        Returns:
            XorConstraint combining both constraints (violation when exactly one is violated)
        """
        return XorConstraint(constraints=[cast("ConstraintConfig", self), other])

    def at_least(
        self, min_violated: int, *others: ConstraintConfig
    ) -> AtLeastConstraint:
        """Combine this constraint with others using k-of-n violation logic.

        Args:
            min_violated: Minimum number of violated sub-constraints required
                to mark the combined constraint as violated.
            *others: Additional constraints to include with this constraint.

        Returns:
            AtLeastConstraint combining all constraints with threshold logic.
        """
        constraints = [cast("ConstraintConfig", self), *others]
        return AtLeastConstraint(
            min_violated=min_violated,
            constraints=constraints,
        )

    def not_(self) -> NotConstraint:
        """Negate this constraint using logical NOT

        Returns:
            NotConstraint negating this constraint
        """
        return NotConstraint(constraint=cast("ConstraintConfig", self))

    def __and__(self, other: ConstraintConfig) -> AndConstraint:
        """Combine constraints using & operator (logical AND)

        Args:
            other: Another constraint

        Returns:
            AndConstraint combining both constraints

        Example:
            >>> sun = SunConstraint(min_angle=45.0)
            >>> moon = MoonConstraint(min_angle=30.0)
            >>> combined = sun & moon
        """
        return self.and_(other)

    def __or__(self, other: ConstraintConfig) -> OrConstraint:
        """Combine constraints using | operator (logical OR)

        Args:
            other: Another constraint

        Returns:
            OrConstraint combining both constraints

        Example:
            >>> sun = SunConstraint(min_angle=45.0)
            >>> moon = MoonConstraint(min_angle=30.0)
            >>> combined = sun | moon
        """
        return self.or_(other)

    def __xor__(self, other: ConstraintConfig) -> XorConstraint:
        """Combine constraints using ^ operator (logical XOR)

        Args:
            other: Another constraint

        Returns:
            XorConstraint combining both constraints

        Example:
            >>> sun = SunConstraint(min_angle=45.0)
            >>> moon = MoonConstraint(min_angle=30.0)
            >>> exclusive = sun ^ moon
        """
        return self.xor_(other)

    def __invert__(self) -> NotConstraint:
        """Negate constraint using ~ operator (logical NOT)

        Returns:
            NotConstraint negating this constraint

        Example:
            >>> sun = SunConstraint(min_angle=45.0)
            >>> not_sun = ~sun
        """
        return self.not_()

    def boresight_offset(
        self,
        roll_deg: float = 0.0,
        roll_clockwise: bool = False,
        roll_reference: RollReference = RollReference.NORTH,
        pitch_deg: float = 0.0,
        yaw_deg: float = 0.0,
    ) -> BoresightOffsetConstraint:
        """Wrap this constraint with a fixed boresight Euler-angle offset.

        This is useful for shared-axis multi-instrument systems where a secondary
        instrument is physically offset from the primary pointing direction.

        Args:
            roll_deg: Fixed instrument roll offset about the boresight +X axis,
                in degrees, relative to the spacecraft's nominal roll frame.
                Default 0.0 (instrument aligned with spacecraft frame).
            roll_clockwise: If True, positive roll is clockwise looking along +X.
            roll_reference: Roll-zero reference axis. ``"north"`` (default) sets
                roll=0 where +Z is celestial-north projected in the boresight-
                normal plane. ``"sun"`` sets roll=0 where +Z is Sun-projected in
                that plane.
            pitch_deg: Pitch angle about +Y in degrees
            yaw_deg: Yaw angle about +Z in degrees

        Returns:
            BoresightOffsetConstraint wrapping this constraint
        """
        return BoresightOffsetConstraint(
            constraint=cast("ConstraintConfig", self),
            roll_deg=roll_deg,
            roll_clockwise=roll_clockwise,
            roll_reference=roll_reference,
            pitch_deg=pitch_deg,
            yaw_deg=yaw_deg,
        )


class SunConstraint(RustConstraintMixin):
    """Sun proximity constraint

    Ensures target maintains minimum angular separation from Sun.

    Attributes:
        type: Always "sun"
        min_angle: Minimum allowed angular separation in degrees (0-180)
        max_angle: Maximum allowed angular separation in degrees (0-180), optional
    """

    type: Literal["sun"] = "sun"
    min_angle: float = Field(
        ..., ge=0.0, le=180.0, description="Minimum angle from Sun in degrees"
    )
    max_angle: float | None = Field(
        default=None, ge=0.0, le=180.0, description="Maximum angle from Sun in degrees"
    )


class EarthLimbConstraint(RustConstraintMixin):
    """Earth limb avoidance constraint

    Ensures target maintains minimum angular separation from Earth's limb.
    For ground observers, optionally accounts for geometric horizon dip and atmospheric refraction.

    Attributes:
        type: Always "earth_limb"
        min_angle: Minimum allowed angular separation in degrees (0-180)
        max_angle: Maximum allowed angular separation in degrees (0-180), optional
        include_refraction: Include atmospheric refraction correction (~0.57°) for ground observers (default: False)
        horizon_dip: Include geometric horizon dip correction for ground observers (default: False)
    """

    type: Literal["earth_limb"] = "earth_limb"
    min_angle: float = Field(
        ..., ge=0.0, le=180.0, description="Minimum angle from Earth's limb in degrees"
    )
    max_angle: float | None = Field(
        default=None,
        ge=0.0,
        le=180.0,
        description="Maximum angle from Earth's limb in degrees",
    )
    include_refraction: bool = Field(
        default=False,
        description="Include atmospheric refraction correction for ground observers",
    )
    horizon_dip: bool = Field(
        default=False,
        description="Include geometric horizon dip correction for ground observers",
    )


class BodyConstraint(RustConstraintMixin):
    """Solar system body proximity constraint

    Ensures the body does not enter the specified exclusion zone. The zone may be
    defined as a circular angular separation (min_angle) or as a polygon in the
    instrument frame (fov_polygon). These are mutually exclusive.

    Attributes:
        type: Always "body"
        body: Name of the solar system body (e.g., "Mars", "Jupiter")
        min_angle: Minimum allowed angular separation in degrees (0-180). Circle mode.
        max_angle: Maximum allowed angular separation in degrees (0-180). Circle mode only.
        fov_polygon: Polygon FoV vertices in instrument frame (u_deg, v_deg). At roll=0,
            +u points east and +v points north on the sky. Mutually exclusive with min_angle.
        roll_deg: Right-handed spacecraft roll in degrees (+u turns east to north).
            Only applicable with fov_polygon. None (default) sweeps all roll angles.
    """

    type: Literal["body"] = "body"
    body: str = Field(..., description="Name of the solar system body")
    min_angle: float | None = Field(
        default=None,
        ge=0.0,
        le=180.0,
        description="Minimum angle from body in degrees (circle mode)",
    )
    max_angle: float | None = Field(
        default=None,
        ge=0.0,
        le=180.0,
        description="Maximum angle from body in degrees (circle mode only)",
    )
    fov_polygon: list[tuple[float, float]] | None = Field(
        default=None,
        description="Polygon FoV vertices in instrument frame (u_deg, v_deg)",
    )
    roll_deg: float | None = Field(
        default=None,
        description="Spacecraft roll in degrees (+u turns east to north). None sweeps all rolls.",
    )

    @model_validator(mode="after")
    def check_fov(self) -> BodyConstraint:
        has_angle = self.min_angle is not None
        has_polygon = self.fov_polygon is not None
        if not has_angle and not has_polygon:
            raise ValueError("either min_angle or fov_polygon must be specified")
        if has_angle and has_polygon:
            raise ValueError("min_angle and fov_polygon are mutually exclusive")
        if has_polygon and self.fov_polygon is not None and len(self.fov_polygon) < 3:
            raise ValueError("fov_polygon must have at least 3 vertices")
        if has_angle and self.roll_deg is not None:
            raise ValueError("roll_deg has no effect with min_angle")
        if has_polygon and self.max_angle is not None:
            raise ValueError("max_angle has no effect with fov_polygon")
        return self


class MoonConstraint(RustConstraintMixin):
    """Moon proximity constraint

    Ensures target maintains minimum angular separation from Moon.

    By default angles are measured from the Moon's centre. With
    ``from_limb=True`` they are measured from the Moon's limb instead: the
    Moon's apparent angular radius (asin(R_moon / distance), evaluated at each
    time step from the observer's distance to the Moon) is added to
    ``min_angle`` and ``max_angle``. This matters most for observers far from
    Earth (e.g. cislunar spacecraft), where the Moon's disc can be large.

    Attributes:
        type: Always "moon"
        min_angle: Minimum allowed angular separation in degrees (0-180)
        max_angle: Maximum allowed angular separation in degrees (0-180), optional
        from_limb: Measure angles from the Moon's limb rather than its centre
    """

    type: Literal["moon"] = "moon"
    min_angle: float = Field(
        ..., ge=0.0, le=180.0, description="Minimum angle from Moon in degrees"
    )
    max_angle: float | None = Field(
        default=None, ge=0.0, le=180.0, description="Maximum angle from Moon in degrees"
    )
    from_limb: bool = Field(
        default=False,
        description="Measure angles from the Moon's limb (adds the Moon's apparent "
        "angular radius to min_angle/max_angle) instead of its centre",
    )


class MoonLimbConstraint(RustConstraintMixin):
    """Moon limb avoidance constraint

    Ensures target maintains minimum angular separation from the Moon's limb.
    Equivalent to ``MoonConstraint(..., from_limb=True)``: the Moon's apparent
    angular radius (asin(R_moon / distance), evaluated at each time step from
    the observer's distance to the Moon) is added to ``min_angle`` and
    ``max_angle``.

    Attributes:
        type: Always "moon_limb"
        min_angle: Minimum allowed angular separation from the Moon's limb in degrees (0-180)
        max_angle: Maximum allowed angular separation from the Moon's limb in degrees (0-180), optional
    """

    type: Literal["moon_limb"] = "moon_limb"
    min_angle: float = Field(
        ..., ge=0.0, le=180.0, description="Minimum angle from Moon's limb in degrees"
    )
    max_angle: float | None = Field(
        default=None,
        ge=0.0,
        le=180.0,
        description="Maximum angle from Moon's limb in degrees",
    )


class EclipseConstraint(RustConstraintMixin):
    """Eclipse constraint

    Checks if observer is in Earth's shadow (umbra and/or penumbra).
    Assumes Earth-centered ephemerides (Earth at the origin); results are
    undefined for other centers.

    Attributes:
        type: Always "eclipse"
        umbra_only: If True, only umbra counts. If False, includes penumbra.
    """

    type: Literal["eclipse"] = "eclipse"
    umbra_only: bool = Field(
        default=True, description="Count only umbra (True) or include penumbra (False)"
    )


class AndConstraint(RustConstraintMixin):
    """Logical AND constraint combinator

    Satisfied only if ALL sub-constraints are satisfied.

    Attributes:
        type: Always "and"
        constraints: List of constraints to combine with AND
    """

    type: Literal["and"] = "and"
    constraints: list[ConstraintConfig] = Field(
        ..., min_length=1, description="Constraints to AND together"
    )


class OrConstraint(RustConstraintMixin):
    """Logical OR constraint combinator

    Satisfied if ANY sub-constraint is satisfied.

    Attributes:
        type: Always "or"
        constraints: List of constraints to combine with OR
    """

    type: Literal["or"] = "or"
    constraints: list[ConstraintConfig] = Field(
        ..., min_length=1, description="Constraints to OR together"
    )


class XorConstraint(RustConstraintMixin):
    """Logical XOR constraint combinator

    Satisfied if EXACTLY ONE sub-constraint is satisfied.

    Attributes:
        type: Always "xor"
        constraints: List of constraints to combine with XOR (minimum 2)
    """

    type: Literal["xor"] = "xor"
    constraints: list[ConstraintConfig] = Field(
        ...,
        min_length=2,
        description="Constraints to XOR together (exactly one satisfied)",
    )


class AtLeastConstraint(RustConstraintMixin):
    """Threshold combinator (k-of-n violation logic).

    The combined constraint is violated when at least ``min_violated`` of
    the sub-constraints are violated.

    Attributes:
        type: Always "at_least"
        min_violated: Threshold k (must be >= 1 and <= number of constraints)
        constraints: List of constraints to evaluate
    """

    type: Literal["at_least"] = "at_least"
    min_violated: int = Field(
        ..., ge=1, description="Minimum violated sub-constraints required (k)"
    )
    constraints: list[ConstraintConfig] = Field(
        ..., min_length=1, description="Constraints in threshold combinator"
    )

    @model_validator(mode="after")
    def validate_min_violated(self) -> AtLeastConstraint:
        if self.min_violated > len(self.constraints):
            raise ValueError(
                "min_violated cannot exceed number of constraints "
                f"({self.min_violated} > {len(self.constraints)})"
            )
        return self


class NotConstraint(RustConstraintMixin):
    """Logical NOT constraint combinator

    Inverts a constraint - satisfied when inner constraint is violated.

    Attributes:
        type: Always "not"
        constraint: Constraint to negate
    """

    type: Literal["not"] = "not"
    constraint: ConstraintConfig = Field(..., description="Constraint to negate")


class BoresightOffsetConstraint(RustConstraintMixin):
    """Boresight offset wrapper for shared-axis multi-instrument constraints.

    Wraps another constraint and evaluates it at a direction rotated by fixed
    Euler angles from the primary pointing direction.

    Attributes:
        type: Always "boresight_offset"
        constraint: Inner constraint evaluated at offset direction
        roll_deg: Fixed instrument roll offset about the boresight +X axis in
            degrees, relative to the spacecraft's nominal roll frame.  Represents
            the physical mounting angle of the instrument.  Default ``0.0``
            (instrument aligned with spacecraft frame).
        roll_clockwise: If True, positive roll is clockwise looking along +X.
        roll_reference: Roll-zero reference axis ("sun" or "north")
        pitch_deg: Pitch angle about +Y in degrees
        yaw_deg: Yaw angle about +Z in degrees
    """

    type: Literal["boresight_offset"] = "boresight_offset"
    constraint: ConstraintConfig = Field(
        ..., description="Inner constraint evaluated at boresight-offset direction"
    )
    roll_deg: float = Field(
        default=0.0,
        description="Fixed instrument roll offset about boresight +X in degrees relative to spacecraft frame",
    )
    roll_clockwise: bool = Field(
        default=False,
        description="Interpret positive fixed boresight roll as clockwise looking along +X",
    )
    roll_reference: RollReference = Field(
        default=RollReference.NORTH,
        description="Roll-zero reference axis: 'sun' or 'north'",
    )
    pitch_deg: float = Field(default=0.0, description="Pitch angle about +Y in degrees")
    yaw_deg: float = Field(default=0.0, description="Yaw angle about +Z in degrees")


class DaytimeConstraint(RustConstraintMixin):
    """Daytime visibility constraint

    Prevents observations during daytime hours. The boundary between day and
    night is a solar altitude, given either as a twilight preset or as a
    numeric threshold.

    The constraint is violated while the Sun's altitude is strictly greater
    than the threshold, so a Sun exactly at the threshold is allowed. The same
    comparison applies at dawn and at dusk.

    Attributes:
        type: Always "daytime"
        twilight: Twilight preset: "civil" (-6°), "nautical" (-12°),
            "astronomical" (-18°) or "none" (-0.8333°, the Sun's upper limb on
            the horizon). Ignored when ``max_sun_altitude`` is set.
        max_sun_altitude: Largest solar altitude at which observing is allowed,
            in degrees from -90 to 90. Positive is above the horizon and
            negative below it. Optional; when given it takes precedence over
            ``twilight``, whose value is then kept in the serialized form but
            does not affect evaluation.
    """

    type: Literal["daytime"] = "daytime"
    twilight: Literal["civil", "nautical", "astronomical", "none"] = Field(
        default="civil", description="Twilight definition for daytime boundary"
    )
    max_sun_altitude: float | None = Field(
        default=None,
        ge=-90.0,
        le=90.0,
        description="Largest solar altitude in degrees at which observing is "
        "allowed (negative is below the horizon); overrides twilight when set",
    )


class LSTConstraint(RustConstraintMixin):
    """Local sidereal time (LST) interval constraint

    Satisfied while the local sidereal time at the observing site lies inside a
    window, and violated otherwise. The window repeats every sidereal day, so
    one constraint expresses "the same range of right ascensions is crossing
    the meridian" across many nights without a UTC window per date.

    The constraint depends only on the observer's longitude and the time. It is
    independent of the target coordinates.

    Conventions:

    * **Interval.** The window is closed: it runs forward in sidereal time from
      ``start_hours`` to ``end_hours`` and includes both endpoints. If
      ``end_hours`` is less than ``start_hours`` the window wraps through 0 h,
      so ``start_hours=22, end_hours=2`` spans four sidereal hours and admits
      23 h, 0 h and 1 h while excluding 12 h.
    * **0 h and 24 h.** Both name the same instant, and either is accepted for
      an endpoint: ``22 -> 24`` is the same window as ``22 -> 0``. The one
      special pair is ``start_hours=0, end_hours=24``, which is the whole
      sidereal day and is never violated.
    * **Equal endpoints.** Any other pair naming a single instant (``5 -> 5``,
      ``0 -> 0``, ``24 -> 24``, ``24 -> 0``) describes a window of zero width
      and is rejected.
    * **Mean or apparent.** LST is *apparent*: Greenwich apparent sidereal time
      (IAU 2006 precession with IAU 2000A nutation, from UT1) plus the
      observer's longitude. It differs from mean sidereal time by the equation
      of the equinoxes, at most about 1.2 s.
    * **Longitude.** Geodetic longitude in degrees, positive east of Greenwich.
      It is taken from the ephemeris at each time: for a ``GroundEphemeris``
      it is the site longitude, and for any other ephemeris it is the
      longitude of the point beneath the observer. Polar motion is neglected.

    The per-sample LST is reported in sidereal hours, in [0, 24), as
    ``lst_hours``.

    Attributes:
        type: Always "lst"
        start_hours: Start of the allowed window in sidereal hours (0-24)
        end_hours: End of the allowed window in sidereal hours (0-24)
    """

    type: Literal["lst"] = "lst"
    start_hours: float = Field(
        ...,
        ge=0.0,
        le=24.0,
        description="Start of the allowed LST window in sidereal hours (inclusive)",
    )
    end_hours: float = Field(
        ...,
        ge=0.0,
        le=24.0,
        description="End of the allowed LST window in sidereal hours (inclusive); "
        "less than start_hours wraps through 0 h",
    )

    @model_validator(mode="after")
    def validate_window(self) -> LSTConstraint:
        full_day = self.start_hours == 0.0 and self.end_hours == 24.0
        if not full_day and self.start_hours % 24.0 == self.end_hours % 24.0:
            raise ValueError(
                "start_hours and end_hours name the same instant, which leaves a "
                "window of zero width; use start_hours=0 and end_hours=24 for the "
                "whole sidereal day"
            )
        return self


class MoonAltitudeConstraint(RustConstraintMixin):
    """Moon altitude constraint

    Violated while the Moon's center is below ``min_altitude`` or above
    ``max_altitude``, as seen by the observer. The altitude is measured from
    the observer's horizon without atmospheric refraction. The result does
    not depend on the target.

    Attributes:
        type: Always "moon_altitude"
        min_altitude: Minimum allowed Moon altitude in degrees (-90 to 90), optional
        max_altitude: Maximum allowed Moon altitude in degrees (-90 to 90), optional
    """

    type: Literal["moon_altitude"] = "moon_altitude"
    min_altitude: float | None = Field(
        default=None,
        ge=-90.0,
        le=90.0,
        description="Minimum allowed Moon altitude in degrees",
    )
    max_altitude: float | None = Field(
        default=None,
        ge=-90.0,
        le=90.0,
        description="Maximum allowed Moon altitude in degrees",
    )

    @model_validator(mode="after")
    def validate_moon_altitude_bounds(self) -> MoonAltitudeConstraint:
        if self.min_altitude is None and self.max_altitude is None:
            raise ValueError(
                "at least one of min_altitude and max_altitude is required"
            )
        if (
            self.min_altitude is not None
            and self.max_altitude is not None
            and self.max_altitude < self.min_altitude
        ):
            raise ValueError("max_altitude must be >= min_altitude")
        return self


class AirmassConstraint(RustConstraintMixin):
    """Airmass constraint

    Limits observations based on atmospheric airmass (secant of zenith angle).
    Lower airmass values indicate better observing conditions.

    Attributes:
        type: Always "airmass"
        min_airmass: Minimum allowed airmass (≥1.0), optional
        max_airmass: Maximum allowed airmass (>0.0)
    """

    type: Literal["airmass"] = "airmass"
    min_airmass: float | None = Field(
        default=None, ge=1.0, description="Minimum allowed airmass"
    )
    max_airmass: float = Field(..., ge=1.0, description="Maximum allowed airmass")

    @model_validator(mode="after")
    def validate_airmass_values(self) -> AirmassConstraint:
        if self.min_airmass is not None and self.max_airmass < self.min_airmass:
            raise ValueError("max_airmass must be >= min_airmass")
        return self


class MoonPhaseConstraint(RustConstraintMixin):
    """Moon phase constraint

    Limits observations based on Moon illumination fraction and distance.

    Attributes:
        type: Always "moon_phase"
        min_illumination: Minimum allowed illumination fraction (0.0-1.0), optional
        max_illumination: Maximum allowed illumination fraction (0.0-1.0)
        min_distance: Minimum allowed Moon distance in degrees from target, optional
        max_distance: Maximum allowed Moon distance in degrees from target, optional
        enforce_when_below_horizon: Whether to enforce constraint when Moon is below horizon
        moon_visibility: Moon visibility requirement ("full" or "partial")
        horizon_altitude: Altitude in degrees (-90 to 90) treated as the horizon for the Moon
    """

    type: Literal["moon_phase"] = "moon_phase"
    min_illumination: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Minimum allowed illumination fraction",
    )
    max_illumination: float = Field(
        ..., ge=0.0, le=1.0, description="Maximum allowed illumination fraction"
    )
    min_distance: float | None = Field(
        default=None,
        ge=0.0,
        description="Minimum allowed Moon distance in degrees from target",
    )
    max_distance: float | None = Field(
        default=None,
        ge=0.0,
        description="Maximum allowed Moon distance in degrees from target",
    )
    enforce_when_below_horizon: bool = Field(
        default=False,
        description="Whether to enforce constraint when Moon is below horizon",
    )
    moon_visibility: Literal["full", "partial"] = Field(
        default="full",
        description="Moon visibility requirement: 'full' (only when fully above horizon) or 'partial' (when any part visible)",
    )
    horizon_altitude: float = Field(
        default=0.0,
        ge=-90.0,
        le=90.0,
        description="Altitude in degrees treated as the horizon for the Moon",
    )

    @model_validator(mode="after")
    def validate_moon_phase_values(self) -> MoonPhaseConstraint:
        if (
            self.min_illumination is not None
            and self.max_illumination < self.min_illumination
        ):
            raise ValueError("max_illumination must be >= min_illumination")
        if (
            self.min_distance is not None
            and self.max_distance is not None
            and self.max_distance < self.min_distance
        ):
            raise ValueError("max_distance must be >= min_distance")
        return self


class SAAConstraint(RustConstraintMixin):
    """South Atlantic Anomaly constraint

    Limits observations based on whether the spacecraft is within a defined
    geographic region (typically the South Atlantic Anomaly).

    Attributes:
        type: Always "saa"
        polygon: List of (longitude, latitude) pairs defining the region boundary
    """

    type: Literal["saa"] = "saa"
    polygon: list[tuple[float, float]] = Field(
        ...,
        min_length=3,
        description="List of (longitude, latitude) pairs defining the region boundary in degrees",
    )


TransparencyLevel = Literal["thin_cloud", "clear", "photometric"]
"""Sky transparency, ordered from worst to best.

``"thin_cloud"``: thin cloud is present; extinction is variable.
``"clear"``: no visible cloud, but extinction is not guaranteed stable.
``"photometric"``: clear with stable extinction, fit for absolute photometry.
"""


class SiteCondition(BaseModel):
    """Atmospheric conditions at a site: seeing, transparency and water vapour.

    Give any of the three quantities and pass the result to
    :meth:`~RustConstraintMixin.with_site_conditions` to evaluate a constraint
    against it:

    .. code-block:: python

        now = SiteCondition(seeing_arcsec=0.7, transparency="clear", pwv_mm=1.5)

    With no ``valid_from`` or ``valid_until`` the condition holds at every
    evaluated time, which is what evaluating against the current conditions
    needs.

    **Conditions that change over time.** ``valid_from`` and ``valid_until``
    limit a condition to the half-open interval
    ``valid_from <= t < valid_until``, so several can describe one night and
    consecutive ones can share an endpoint. Either bound may be given alone.
    Where more than one condition provides a quantity at a time, the one
    whose ``valid_from`` is latest is used, and one with no ``valid_from``
    yields to any that has one; that makes an undated condition a baseline
    that dated measurements override while they are valid.

    Attributes:
        seeing_arcsec: Seeing as image full width at half maximum, in arcseconds
        transparency: Sky transparency: "thin_cloud", "clear" or "photometric"
        pwv_mm: Precipitable water vapour as column depth, in millimetres
        site: Identifier of the site the condition belongs to, optional. A
            condition naming a different site from the constraint is ignored;
            one naming no site applies to any site.
        source: "measured" or "forecast", optional. Carried for the caller; it
            does not affect evaluation.
        valid_from: Start of validity (inclusive), optional. Must be
            timezone-aware.
        valid_until: End of validity (exclusive), optional. Must be
            timezone-aware and later than ``valid_from``.
    """

    valid_from: AwareDatetime | None = Field(
        default=None,
        description="Start of validity (inclusive), timezone-aware; "
        "omitted, the sample has always been valid",
    )
    valid_until: AwareDatetime | None = Field(
        default=None,
        description="End of validity (exclusive), timezone-aware; "
        "omitted, the sample never expires",
    )
    seeing_arcsec: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description="Seeing as image FWHM in arcseconds",
    )
    transparency: TransparencyLevel | None = Field(
        default=None,
        description="Sky transparency: thin_cloud, clear or photometric",
    )
    pwv_mm: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Precipitable water vapour column depth in millimetres",
    )
    site: str | None = Field(
        default=None, description="Identifier of the site the sample belongs to"
    )
    source: Literal["measured", "forecast"] | None = Field(
        default=None, description="Whether the sample was measured or forecast"
    )

    @model_validator(mode="after")
    def validate_sample(self) -> SiteCondition:
        # Compared as instants. Two datetimes that share a tzinfo object are
        # compared by Python on their wall-clock fields, ignoring ``fold``, so
        # a period across the end of daylight saving time would otherwise look
        # reversed (and a reversed one valid).
        if (
            self.valid_from is not None
            and self.valid_until is not None
            and self.valid_until.astimezone(timezone.utc)
            <= self.valid_from.astimezone(timezone.utc)
        ):
            raise ValueError("valid_until must be later than valid_from")
        if (
            self.seeing_arcsec is None
            and self.transparency is None
            and self.pwv_mm is None
        ):
            raise ValueError(
                "at least one of seeing_arcsec, transparency or pwv_mm is required"
            )
        return self


class SiteConditionsConstraint(RustConstraintMixin):
    """Site-condition constraint: seeing, transparency and water vapour

    Limits a ground-based observation by atmospheric conditions. Any
    combination of the three limits can be set; each is checked independently
    and the constraint is satisfied only when every limit that is set is met.

    * Seeing: ``max_seeing_arcsec``, image full width at half maximum in
      arcseconds. Satisfied when the seeing is at or below the limit.
    * Transparency: ``min_transparency``, on a three-level scale. Satisfied
      when the level is at or better than the limit.
    * PWV: ``max_pwv_mm``, precipitable water vapour as column depth in
      millimetres. Satisfied when the depth is at or below the limit.

    All limits are inclusive: with a 0.8 arcsec seeing limit, 0.8 passes and
    0.9 fails. The transparency scale runs ``thin_cloud`` < ``clear`` <
    ``photometric``, so a limit of ``clear`` admits clear and photometric and
    rejects thin cloud.

    **Supplying the conditions.** The constraint holds limits only. Give it
    the conditions to judge them against with :meth:`with_site_conditions`:

    .. code-block:: python

        limits = SiteConditionsConstraint(max_seeing_arcsec=0.8, max_pwv_mm=2.0)
        now = SiteCondition(seeing_arcsec=0.7, pwv_mm=1.5)
        limits.with_site_conditions(now).evaluate(ephemeris, ra, dec)

    The method is available on every constraint, so the limits can be one
    part of a combination, stored and loaded as JSON or TOML, and given the
    conditions afterwards: ``(limits | sun).with_site_conditions(now)``. The
    conditions are never serialized.

    **A limit with no condition.** If a limit is set and no condition
    provides that quantity at an evaluated time, evaluating raises
    ``ValueError`` naming what is missing. A violation therefore always means
    the conditions were supplied and were not good enough. Set
    ``without_samples="pass"`` to have the constraint pass instead when no
    conditions at all were supplied; ``site_conditions_bypassed`` in
    ``constraint_values`` is then 1.

    **Reported values.** ``constraint_values`` on a result holds the
    conditions that were used: ``seeing_arcsec``, ``transparency_rank``
    (0 thin cloud, 1 clear, 2 photometric) and ``pwv_mm`` at each time, NaN
    for a quantity that has no limit and no condition.

    Conditions that change over a night, baselines and sites are described on
    :class:`SiteCondition`. The constraint depends only on time, not on the
    target.

    Attributes:
        type: Always "site_conditions"
        max_seeing_arcsec: Largest acceptable seeing FWHM in arcseconds, optional
        min_transparency: Worst acceptable transparency, optional
        max_pwv_mm: Largest acceptable precipitable water vapour in mm, optional
        site: Identifier of the site the limits apply to, optional. A
            condition naming a different site is ignored.
        without_samples: ``"raise"`` (default) or ``"pass"``: what evaluating
            does when no conditions at all were supplied
    """

    type: Literal["site_conditions"] = "site_conditions"
    max_seeing_arcsec: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description="Largest acceptable seeing FWHM in arcseconds (inclusive)",
    )
    min_transparency: TransparencyLevel | None = Field(
        default=None,
        description="Worst acceptable transparency (inclusive) on the scale "
        "thin_cloud < clear < photometric",
    )
    max_pwv_mm: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Largest acceptable precipitable water vapour in millimetres "
        "(inclusive)",
    )
    site: str | None = Field(
        default=None, description="Identifier of the site the limits apply to"
    )
    without_samples: Literal["raise", "pass"] = Field(
        default="raise",
        description="What evaluating does when no samples at all were supplied: "
        "'raise' an error, or 'pass' to bypass the limits",
    )
    # Conditions attached by with_site_conditions. Not a field: they are
    # supplied when evaluating and never serialized.
    _samples: tuple[SiteCondition, ...] = PrivateAttr(default=())

    @property
    def samples(self) -> tuple[SiteCondition, ...]:
        """The conditions attached for evaluation; empty until
        :meth:`with_site_conditions` supplies them. Not serialized."""
        return self._samples

    def _take_samples(self, kind: str, samples: tuple[object, ...]) -> None:
        if kind == "site_conditions":
            self._samples = tuple(
                SiteCondition.model_validate(sample) for sample in samples
            )

    @model_validator(mode="before")
    @classmethod
    def reject_stored_samples(cls, data: object) -> object:
        if isinstance(data, dict) and "samples" in data:
            raise ValueError(
                "samples are not part of the constraint: supply measured or "
                "forecast conditions when evaluating, with "
                "with_site_conditions(samples)"
            )
        return data

    @model_serializer(mode="wrap")
    def _serialize(
        self, handler: SerializerFunctionWrapHandler, info: SerializationInfo
    ) -> dict[str, object]:
        data: dict[str, object] = handler(self)
        # Only the hand-off to the native evaluator carries the samples.
        if info.context is not None and info.context.get("rust_ephem_with_samples"):
            data["samples"] = [
                sample.model_dump(mode="json", exclude_none=True)
                for sample in self._samples
            ]
        return data

    @model_validator(mode="after")
    def validate_limits(self) -> SiteConditionsConstraint:
        if (
            self.max_seeing_arcsec is None
            and self.min_transparency is None
            and self.max_pwv_mm is None
        ):
            raise ValueError(
                "at least one of max_seeing_arcsec, min_transparency or "
                "max_pwv_mm is required"
            )
        return self


class AltAzConstraint(RustConstraintMixin):
    """Altitude/Azimuth constraint

    Limits observations based on target's altitude and azimuth angles
    from the observer's location. Can use simple min/max ranges or a
    custom polygon defining an allowed region.

    Attributes:
        type: Always "alt_az"
        min_altitude: Minimum allowed altitude in degrees (-90 to 90), optional.
            Negative values admit directions below the local horizontal
            plane, as seen from an elevated site whose visible horizon is
            depressed. The bound is inclusive.
        max_altitude: Maximum allowed altitude in degrees (0-90), optional.
            The bound is inclusive and must exceed ``min_altitude``.
        min_azimuth: Minimum allowed azimuth in degrees (0-360), optional
        max_azimuth: Maximum allowed azimuth in degrees (0-360), optional
        polygon: List of (altitude, azimuth) pairs defining allowed region, optional
    """

    type: Literal["alt_az"] = "alt_az"
    min_altitude: float | None = Field(
        default=None,
        ge=-90.0,
        le=90.0,
        description="Minimum allowed altitude in degrees; negative is below the "
        "local horizontal plane",
    )
    max_altitude: float | None = Field(
        default=None, ge=0.0, le=90.0, description="Maximum allowed altitude in degrees"
    )
    min_azimuth: float | None = Field(
        default=None, ge=0.0, le=360.0, description="Minimum allowed azimuth in degrees"
    )
    max_azimuth: float | None = Field(
        default=None, ge=0.0, le=360.0, description="Maximum allowed azimuth in degrees"
    )
    polygon: list[tuple[float, float]] | None = Field(
        default=None,
        description="List of (altitude, azimuth) pairs in degrees defining allowed region",
    )

    @model_validator(mode="after")
    def validate_altitude_bounds(self) -> AltAzConstraint:
        if (
            self.min_altitude is not None
            and self.max_altitude is not None
            and self.max_altitude <= self.min_altitude
        ):
            raise ValueError("max_altitude must be greater than min_altitude")
        return self


class SolarRollConstraint(RustConstraintMixin):
    """Solar roll constraint.

    Violated when the spacecraft's roll deviates from the solar-optimal roll
    (the roll that maximises solar illumination of the specified panel) by more
    than ``tolerance_deg`` degrees.

    The optimal roll is computed from the sun direction in the north-referenced
    spacecraft body frame.

    When ``target_roll`` is not provided (the default), the constraint always
    reports "not violated" — it is only active when a specific roll angle is
    evaluated.  Use :meth:`~RustConstraintMixin.roll_range` to obtain the valid
    roll windows for a given pointing.

    Attributes:
        type: Always "solar_roll"
        tolerance_deg: Half-width of the allowed roll window around the solar-optimal
            roll (degrees).  A target roll within ``[opt - tolerance_deg, opt + tolerance_deg]``
            is considered valid.
        panel_normal: Body-frame unit vector normal to the solar panel surface
            (x = boresight, y = cross-track, z = north-aligned).  Default
            ``(0, 1, 0)`` is the standard orientation for a nadir-pointing
            spacecraft with panels on the ±Y faces.  Adjust for panels mounted
            at a different angle.
        roll_deg: Spacecraft roll angle (degrees) at evaluation time.  Injected
            automatically when evaluating with a fixed roll; leave as ``None``
            in configuration.
    """

    type: Literal["solar_roll"] = "solar_roll"
    tolerance_deg: float = Field(
        ...,
        ge=0.0,
        le=180.0,
        description="Half-width of valid roll window around solar-optimal (degrees)",
    )
    panel_normal: tuple[float, float, float] = Field(
        default=(0.0, 1.0, 0.0),
        description=(
            "Body-frame normal vector of the solar panel "
            "(x=boresight, y=cross-track, z=north). "
            "Defaults to (0, 1, 0) (+Y body axis)."
        ),
    )
    roll_deg: float | None = Field(
        default=None,
        description="Evaluation-time spacecraft roll (degrees). Injected automatically; leave None in config.",
    )

    @model_validator(mode="after")
    def validate_panel_normal(self) -> SolarRollConstraint:
        vec = np.asarray(self.panel_normal, dtype=float)
        if not np.all(np.isfinite(vec)):
            raise ValueError("panel_normal must contain only finite values")
        if np.linalg.norm(vec) == 0.0:
            raise ValueError("panel_normal must be a non-zero vector")
        if vec[1] == 0.0 and vec[2] == 0.0:
            raise ValueError(
                "panel_normal must have a non-zero Y or Z component for the solar roll constraint to be meaningful"
            )
        return self


class SkyBrightness(BaseModel):
    """The surface brightness of the sky in one band.

    Give the band and the values a constraint's limits need, and pass the
    result to :meth:`~RustConstraintMixin.with_sky_brightness` to evaluate a
    constraint against it:

    .. code-block:: python

        now = SkyBrightness(band="V", sky_mag_arcsec2=21.6)

    With no validity period and no direction it holds for every evaluated
    time and target, which is what evaluating against the current sky needs.

    **A sky that differs between fields or changes over time.** ``ra_deg``,
    ``dec_deg`` and ``radius_deg`` limit a value to targets within that
    radius of the direction. ``valid_from`` and ``valid_until`` limit it to
    the half-open interval ``valid_from <= t < valid_until``; either may be
    given alone. Where more than one value applies, the one whose
    ``valid_from`` is latest is used, and one with no ``valid_from`` yields to
    any that has one; that makes an undated value a baseline that dated
    measurements override while they are valid.

    Attributes:
        band: Observing band the values are in. Compared exactly with the
            constraint's ``band``; a value in another band is ignored.
        sky_mag_arcsec2: Total sky surface brightness in mag/arcsec². Used by
            the ``min_sky_mag_arcsec2`` limit.
        sky_brightness: Total sky surface brightness in the constraint's
            ``brightness_unit``. The numerator of the zodiacal ratio.
        zodi_brightness: Zodiacal-light surface brightness in the constraint's
            ``brightness_unit``. The denominator of the zodiacal ratio when the
            constraint's ``zodi_reference`` is ``"sample"``.
        ra_deg: Right ascension of the direction the value describes (ICRS
            degrees), optional
        dec_deg: Declination of that direction (ICRS degrees), optional
        radius_deg: Angular radius within which the value applies, optional.
            ``ra_deg``, ``dec_deg`` and ``radius_deg`` are given together;
            without them the value applies to every direction.
        source: "measured", "forecast" or "model", optional. Carried for the
            caller; it does not affect evaluation.
        valid_from: Start of validity (inclusive), optional. Must be
            timezone-aware.
        valid_until: End of validity (exclusive), optional. Must be
            timezone-aware and later than ``valid_from``.
    """

    valid_from: AwareDatetime | None = Field(
        default=None,
        description="Start of validity (inclusive), timezone-aware; "
        "omitted, the sample has always been valid",
    )
    valid_until: AwareDatetime | None = Field(
        default=None,
        description="End of validity (exclusive), timezone-aware; "
        "omitted, the sample never expires",
    )
    band: str = Field(..., min_length=1, description="Observing band of the values")
    sky_mag_arcsec2: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="Total sky surface brightness in mag/arcsec^2",
    )
    sky_brightness: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Total sky surface brightness in the constraint's brightness_unit",
    )
    zodi_brightness: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Zodiacal-light surface brightness in the constraint's "
        "brightness_unit",
    )
    ra_deg: float | None = Field(
        default=None,
        ge=0.0,
        le=360.0,
        description="Right ascension of the sampled direction in degrees",
    )
    dec_deg: float | None = Field(
        default=None,
        ge=-90.0,
        le=90.0,
        description="Declination of the sampled direction in degrees",
    )
    radius_deg: float | None = Field(
        default=None,
        gt=0.0,
        le=180.0,
        description="Angular radius in degrees within which the sample applies",
    )
    source: Literal["measured", "forecast", "model"] | None = Field(
        default=None,
        description="Whether the sample was measured, forecast or modelled",
    )

    @model_validator(mode="after")
    def validate_sample(self) -> SkyBrightness:
        if not self.band.strip():
            raise ValueError("band must not be empty")
        # Compared as instants. Two datetimes that share a tzinfo object are
        # compared by Python on their wall-clock fields, ignoring ``fold``, so
        # a period across the end of daylight saving time would otherwise look
        # reversed (and a reversed one valid).
        if (
            self.valid_from is not None
            and self.valid_until is not None
            and self.valid_until.astimezone(timezone.utc)
            <= self.valid_from.astimezone(timezone.utc)
        ):
            raise ValueError("valid_until must be later than valid_from")
        if (
            self.sky_mag_arcsec2 is None
            and self.sky_brightness is None
            and self.zodi_brightness is None
        ):
            raise ValueError(
                "at least one of sky_mag_arcsec2, sky_brightness or "
                "zodi_brightness is required"
            )
        direction = (self.ra_deg, self.dec_deg, self.radius_deg)
        if any(v is not None for v in direction) and any(v is None for v in direction):
            raise ValueError("ra_deg, dec_deg and radius_deg must be given together")
        return self


class SkyBackgroundConstraint(RustConstraintMixin):
    """Sky-background constraint: a maximum tolerable sky brightness

    Limits an observation by the surface brightness of the sky in one band.
    Two kinds of limit are supported, alone or together:

    * ``min_sky_mag_arcsec2``: the sky may be no brighter than this many
      mag/arcsec². Larger magnitudes are fainter, so the limit is met when the
      sky's magnitude is **greater than or equal to** it: with a limit of 21,
      skies of 21 and 22 mag/arcsec² pass and 20 fails.
    * ``max_zodi_ratio``: the sky may be at most this multiple of a zodiacal
      reference. The limit is met when the ratio is **less than or equal to**
      it: with a limit of 2, ratios of 1.5 and 2.0 pass and 2.5 fails.

    The two inequalities run in opposite directions because magnitudes
    decrease as brightness increases.

    **Supplying the sky brightness.** The constraint holds limits only. Give
    it the sky to judge them against with :meth:`with_sky_brightness`:

    .. code-block:: python

        limits = SkyBackgroundConstraint(band="V", min_sky_mag_arcsec2=21.0)
        now = SkyBrightness(band="V", sky_mag_arcsec2=21.6)
        limits.with_sky_brightness(now).evaluate(ephemeris, ra, dec)

    The method is available on every constraint, so the limits can be one
    part of a combination, stored and loaded as JSON or TOML, and given the
    sky afterwards: ``(limits | sun).with_sky_brightness(now)``. The sky
    brightness is never serialized. The library does not model sky brightness
    here; for a library-calculated scattered-light to zodiacal ratio see
    :class:`StrayLightConstraint`.

    **The ratio.** ``ratio = sky_brightness / zodiacal reference``, a ratio of
    linear surface brightnesses in the same band and the same unit.

    * *Numerator*: ``sky_brightness``. It is the total sky surface brightness
      in the band from every contribution the caller measured or modelled,
      the zodiacal light itself included, so the ratio is 1 when the sky is
      purely zodiacal.
    * *Denominator*: set by ``zodi_reference``. ``"sample"`` (the default)
      takes ``zodi_brightness`` from the supplied :class:`SkyBrightness`, so
      the reference can follow direction and time. ``"constant"`` uses
      ``zodi_reference_brightness`` for every direction and time.
    * *Unit*: ``brightness_unit`` names the linear unit shared by
      ``sky_brightness``, ``zodi_brightness`` and ``zodi_reference_brightness``,
      for example ``"MJy/sr"``. It is required with ``max_zodi_ratio``, is
      carried through serialization, and is not converted: the caller keeps
      the three values in that one unit.

    Nothing is converted between the two limits either: the magnitude limit
    reads ``sky_mag_arcsec2`` and the ratio reads the linear values.

    **A limit with no value.** If a limit is set and, for an evaluated target
    and time, no supplied value in the band provides what it needs, or the
    zodiacal reference is zero, evaluating raises ``ValueError`` naming what
    is missing. A violation therefore always means the sky brightness was
    supplied and was too bright. Set ``without_samples="pass"`` to have the
    constraint pass instead when no sky brightness at all was supplied;
    ``sky_background_bypassed`` in ``constraint_values`` is then 1.

    **Reported values.** ``constraint_values`` on a result holds the values
    that were used: ``sky_mag_arcsec2``, ``sky_brightness``,
    ``zodi_brightness`` and ``sky_zodi_ratio``, NaN for a value that no limit
    needs and nothing supplies.

    A sky that differs between fields or changes over a night, and baselines,
    are described on :class:`SkyBrightness`. The constraint depends on the
    target only when a supplied value carries a direction.

    Attributes:
        type: Always "sky_background"
        band: Observing band the limits are stated in
        min_sky_mag_arcsec2: Sky no brighter than this, in mag/arcsec², optional
        max_zodi_ratio: Largest sky / zodiacal-reference ratio, optional
        zodi_reference: "sample" or "constant": where the denominator comes from
        zodi_reference_brightness: The constant reference, in ``brightness_unit``
        brightness_unit: Linear surface-brightness unit of the ratio's inputs
        without_samples: ``"raise"`` (default) or ``"pass"``: what evaluating
            does when no sky brightness at all was supplied
    """

    type: Literal["sky_background"] = "sky_background"
    band: str = Field(
        ..., min_length=1, description="Observing band the limits are stated in"
    )
    min_sky_mag_arcsec2: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="Sky no brighter than this many mag/arcsec^2: met when the "
        "sky magnitude is greater than or equal to it",
    )
    max_zodi_ratio: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description="Largest allowed ratio of sky brightness to the zodiacal "
        "reference (inclusive)",
    )
    zodi_reference: Literal["sample", "constant"] = Field(
        default="sample",
        description="Zodiacal reference: 'sample' takes zodi_brightness from the "
        "sample in force, 'constant' uses zodi_reference_brightness",
    )
    zodi_reference_brightness: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Constant zodiacal reference brightness in brightness_unit",
    )
    brightness_unit: str | None = Field(
        default=None,
        description="Linear surface-brightness unit of sky_brightness, "
        "zodi_brightness and zodi_reference_brightness, e.g. 'MJy/sr'",
    )
    without_samples: Literal["raise", "pass"] = Field(
        default="raise",
        description="What evaluating does when no samples at all were supplied: "
        "'raise' an error, or 'pass' to bypass the limits",
    )
    # Sky brightness attached by with_sky_brightness. Not a field: it is
    # supplied when evaluating and never serialized.
    _samples: tuple[SkyBrightness, ...] = PrivateAttr(default=())

    @property
    def samples(self) -> tuple[SkyBrightness, ...]:
        """The sky brightness attached for evaluation; empty until
        :meth:`with_sky_brightness` supplies it. Not serialized."""
        return self._samples

    def _take_samples(self, kind: str, samples: tuple[object, ...]) -> None:
        if kind == "sky_background":
            self._samples = tuple(
                SkyBrightness.model_validate(sample) for sample in samples
            )

    @model_validator(mode="before")
    @classmethod
    def reject_stored_samples(cls, data: object) -> object:
        if isinstance(data, dict) and "samples" in data:
            raise ValueError(
                "samples are not part of the constraint: supply measured or "
                "modelled sky brightness when evaluating, with "
                "with_sky_brightness(samples)"
            )
        return data

    @model_serializer(mode="wrap")
    def _serialize(
        self, handler: SerializerFunctionWrapHandler, info: SerializationInfo
    ) -> dict[str, object]:
        data: dict[str, object] = handler(self)
        # Only the hand-off to the native evaluator carries the samples.
        if info.context is not None and info.context.get("rust_ephem_with_samples"):
            data["samples"] = [
                sample.model_dump(mode="json", exclude_none=True)
                for sample in self._samples
            ]
        return data

    @model_validator(mode="after")
    def validate_limits(self) -> SkyBackgroundConstraint:
        if not self.band.strip():
            raise ValueError("band must not be empty")
        if self.min_sky_mag_arcsec2 is None and self.max_zodi_ratio is None:
            raise ValueError(
                "at least one of min_sky_mag_arcsec2 or max_zodi_ratio is required"
            )
        if self.max_zodi_ratio is not None:
            if self.brightness_unit is None or not self.brightness_unit.strip():
                raise ValueError("brightness_unit is required with max_zodi_ratio")
            if (
                self.zodi_reference == "constant"
                and self.zodi_reference_brightness is None
            ):
                raise ValueError(
                    "zodi_reference_brightness is required when zodi_reference "
                    "is 'constant'"
                )
        return self


class OrbitRamConstraint(RustConstraintMixin):
    """Orbit RAM direction constraint

    Ensures target maintains minimum angular separation from the spacecraft's
    velocity vector (RAM direction). Useful for avoiding pointing
    directions that may cause contamination.

    Attributes:
        type: Always "orbit_ram"
        min_angle: Minimum allowed angular separation from RAM direction in degrees (0-180)
        max_angle: Maximum allowed angular separation from RAM direction in degrees (0-180), optional
    """

    type: Literal["orbit_ram"] = "orbit_ram"
    min_angle: float = Field(
        ..., ge=0.0, le=180.0, description="Minimum angle from RAM direction in degrees"
    )
    max_angle: float | None = Field(
        default=None,
        ge=0.0,
        le=180.0,
        description="Maximum angle from RAM direction in degrees",
    )


class OrbitPoleConstraint(RustConstraintMixin):
    """Orbit pole direction constraint

    Ensures target maintains minimum angular separation from both the north and south
    orbital poles (directions perpendicular to the orbital plane). Useful for maintaining
    specific orientations relative to the spacecraft's orbit.

    Attributes:
        type: Always "orbit_pole"
        min_angle: Minimum allowed angular separation from both orbital poles in degrees (0-180)
        max_angle: Maximum allowed angular separation from both orbital poles in degrees (0-180), optional
        earth_limb_pole: If True, pole avoidance angle is earth_radius_deg + min_angle - 90.
                        Used for NASA's Neil Gehrels Swift Observatory where the pole is an emergent
                        property of Earth size plus Earth limb avoidance angle > 90°.
    """

    type: Literal["orbit_pole"] = "orbit_pole"
    min_angle: float = Field(
        ...,
        ge=0.0,
        le=180.0,
        description="Minimum angle from both orbital poles in degrees",
    )
    max_angle: float | None = Field(
        default=None,
        ge=0.0,
        le=180.0,
        description="Maximum angle from both orbital poles in degrees",
    )
    earth_limb_pole: bool = Field(
        default=False,
        description="If True, pole avoidance angle is earth_radius_deg + min_angle - 90",
    )


class BrightStarConstraint(RustConstraintMixin):
    """Bright star avoidance constraint

    Violated when any star from the supplied catalog falls within the telescope
    field of view.  The FoV is defined either as a circle (radius around boresight)
    or as a polygon in instrument frame coordinates that rotates with spacecraft roll.

    Attributes:
        type: Always "bright_star"
        stars: List of (ra_deg, dec_deg) pairs for stars to avoid.
        fov_radius: Circular FoV radius in degrees. Mutually exclusive with fov_polygon.
        fov_polygon: Polygon FoV as a list of (u_deg, v_deg) vertices in the instrument
            frame. At roll=0, +u points east and +v points north on the sky.
            Mutually exclusive with fov_radius.
        roll_deg: Right-handed spacecraft roll in degrees (+u turns east to north).
            Only applicable with fov_polygon. None (default) means sweep all roll
            angles: the constraint is violated only when every roll has a star inside
            the FoV.
    """

    type: Literal["bright_star"] = "bright_star"
    stars: list[tuple[float, float]] = Field(
        ..., description="Stars to avoid as (ra_deg, dec_deg) pairs"
    )
    fov_radius: float | None = Field(
        default=None, ge=0.0, le=180.0, description="Circular FoV radius in degrees"
    )
    fov_polygon: list[tuple[float, float]] | None = Field(
        default=None,
        description="Polygon FoV vertices in instrument frame (u_deg, v_deg)",
    )
    roll_deg: float | None = Field(
        default=None,
        description="Spacecraft roll in degrees (+u turns east to north). None sweeps all rolls.",
    )

    @model_validator(mode="after")
    def check_fov(self) -> BrightStarConstraint:
        has_radius = self.fov_radius is not None
        has_polygon = self.fov_polygon is not None
        if not has_radius and not has_polygon:
            raise ValueError("either fov_radius or fov_polygon must be specified")
        if has_radius and has_polygon:
            raise ValueError("fov_radius and fov_polygon are mutually exclusive")
        if has_polygon and self.fov_polygon is not None and len(self.fov_polygon) < 3:
            raise ValueError("fov_polygon must have at least 3 vertices")
        if has_radius and self.roll_deg is not None:
            raise ValueError("roll_deg has no effect with fov_radius")
        return self


class PointSourceTransmittance(BaseModel):
    """A telescope's point-source transmittance (PST) table.

    ``PST(theta, phi) = E_focal / E_aperture``: the mean focal-plane irradiance
    produced by a collimated source of unit irradiance arriving from off-axis
    angle ``theta`` and azimuth ``phi`` about the boresight. The table holds
    ``log10(PST)`` and is interpolated bilinearly in the logarithm.

    Lookups outside the table:

    * Beyond the last off-axis angle, and in cells given as ``None`` or NaN,
      the PST is the lowest value in the table (the floor of the raytrace).
    * Below the first off-axis angle the first row is used.
    * With ``azimuth_symmetric=True`` (the default) the response is taken to be
      mirror symmetric about its azimuth-zero plane: the columns cover part or
      all of 0-180 degrees and any azimuth is folded onto that range. With
      ``False`` the columns span a full turn and wrap around.

    Use :meth:`from_pst` to build one from linear PST values.

    Attributes:
        off_axis_deg: Off-axis angles of the rows (degrees), strictly
            increasing, within [0, 180]. At least two.
        azimuth_deg: Azimuths of the columns (degrees), strictly increasing. A
            single column describes a PST that does not depend on azimuth.
        log10_pst: ``log10(PST)``, shape ``(len(off_axis_deg), len(azimuth_deg))``.
        azimuth_symmetric: Fold azimuths onto 0-180 degrees (see above).
    """

    off_axis_deg: list[float] = Field(
        ..., description="Off-axis angles of the rows (degrees), strictly increasing"
    )
    azimuth_deg: list[float] = Field(
        ..., description="Azimuths of the columns (degrees), strictly increasing"
    )
    log10_pst: list[list[float | None]] = Field(
        ...,
        description="log10(PST), one row per off-axis angle; None for an empty cell",
    )
    azimuth_symmetric: bool = Field(
        default=True,
        description="Fold azimuths onto 0-180 degrees (mirror-symmetric response)",
    )

    @field_validator("off_axis_deg", "azimuth_deg", mode="before")
    @classmethod
    def _axis_to_list(cls, value: Any) -> Any:
        return np.asarray(value, dtype=float).tolist()

    @field_validator("log10_pst", mode="before")
    @classmethod
    def _grid_to_list(cls, value: Any) -> Any:
        grid = np.asarray(
            [[np.nan if cell is None else cell for cell in row] for row in value],
            dtype=float,
        )
        if grid.ndim != 2:
            raise ValueError("log10_pst must be a 2-D table")
        return [
            [float(cell) if np.isfinite(cell) else None for cell in row] for row in grid
        ]

    @model_validator(mode="after")
    def _check_table(self) -> PointSourceTransmittance:
        def increasing(axis: list[float]) -> bool:
            return bool(np.all(np.isfinite(axis)) and np.all(np.diff(axis) > 0))

        if len(self.off_axis_deg) < 2 or not increasing(self.off_axis_deg):
            raise ValueError(
                "off_axis_deg must hold at least two finite, strictly increasing angles"
            )
        if self.off_axis_deg[0] < 0.0 or self.off_axis_deg[-1] > 180.0:
            raise ValueError("off_axis_deg must lie within [0, 180] degrees")
        if len(self.azimuth_deg) < 1 or not increasing(self.azimuth_deg):
            raise ValueError(
                "azimuth_deg must hold at least one finite, strictly increasing angle"
            )
        if self.azimuth_symmetric and (
            self.azimuth_deg[0] < 0.0 or self.azimuth_deg[-1] > 180.0
        ):
            raise ValueError(
                "azimuth_deg must lie within [0, 180] degrees for a symmetric table"
            )
        if (
            not self.azimuth_symmetric
            and self.azimuth_deg[-1] - self.azimuth_deg[0] >= 360.0
        ):
            raise ValueError("azimuth_deg must span less than 360 degrees")
        shape = (len(self.off_axis_deg), len(self.azimuth_deg))
        if len(self.log10_pst) != shape[0] or any(
            len(row) != shape[1] for row in self.log10_pst
        ):
            raise ValueError(
                f"log10_pst must have shape {shape}: one row per off-axis angle, "
                "one column per azimuth"
            )
        if all(cell is None for row in self.log10_pst for cell in row):
            raise ValueError("log10_pst holds no finite value")
        return self

    @classmethod
    def from_pst(
        cls,
        off_axis_deg: npt.ArrayLike,
        azimuth_deg: npt.ArrayLike,
        pst: npt.ArrayLike,
        azimuth_symmetric: bool = True,
    ) -> PointSourceTransmittance:
        """Build a table from linear PST values.

        Args:
            off_axis_deg: Off-axis angles of the rows (degrees).
            azimuth_deg: Azimuths of the columns (degrees).
            pst: PST values, shape ``(len(off_axis_deg), len(azimuth_deg))``.
                Zero, negative and NaN entries are treated as empty cells.
            azimuth_symmetric: See the class documentation.
        """
        values = np.asarray(pst, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            log = np.where(values > 0.0, np.log10(values), np.nan)
        return cls(
            off_axis_deg=np.asarray(off_axis_deg, dtype=float).tolist(),
            azimuth_deg=np.asarray(azimuth_deg, dtype=float).tolist(),
            log10_pst=log.tolist(),
            azimuth_symmetric=azimuth_symmetric,
        )


class StrayLightStatus(int, Enum):
    """Why a body has, or has not, a stray-light prediction: the meaning of the
    ``sun_status``, ``earth_status`` and ``moon_status`` values of
    :class:`StrayLightConstraint`."""

    #: A converged prediction, or an upper bound where the integral over the
    #: body did not converge.
    OK = 0
    #: No sunlit surface is visible. The body contributes nothing; it counts
    #: as a prediction.
    DARK = 1
    #: The nearest limb is within ``in_field_deg`` of the boresight.
    IN_FIELD = 2
    #: The nearest limb is inside the first off-axis cell of the table.
    FIRST_CELL = 3
    #: The integral over the body did not converge and no upper bound could be
    #: given.
    UNCONVERGED = 4
    #: The Earth hides the whole body. It contributes nothing; it counts as a
    #: prediction.
    OCCULTED = 5

    @property
    def is_valid(self) -> bool:
        """Whether the body's contribution is a usable prediction."""
        return self in (
            StrayLightStatus.OK,
            StrayLightStatus.DARK,
            StrayLightStatus.OCCULTED,
        )

    @property
    def label(self) -> str:
        """The lower-case name of this status, e.g. ``"in_field"``."""
        return self.name.lower()

    @classmethod
    def labels(cls, values: npt.ArrayLike) -> npt.NDArray[np.str_]:
        """Name every entry of an array of status values.

        ``values`` is a ``sun_status``, ``earth_status`` or ``moon_status``
        array of any shape, as ``constraint_values`` reports it. Returns a
        string array of the same shape holding each entry's :attr:`label`
        (``"ok"``, ``"dark"``, ``"in_field"``, ``"first_cell"``,
        ``"unconverged"`` or ``"occulted"``), and an empty string for an
        entry that is not a status (NaN, for instance).
        """
        codes = np.asarray(values, dtype=np.float64)
        names = np.array([status.label for status in cls] + [""])
        place = np.full(codes.shape, len(cls), dtype=np.intp)
        for position, status in enumerate(cls):
            place[codes == status.value] = position
        return cast(npt.NDArray[np.str_], names[place])


class StrayLightConstraint(RustConstraintMixin):
    """Stray-light constraint: scattered light against the zodiacal background.

    Violated when out-of-field light from the Sun, Earth and Moon, scattered
    onto the focal plane, exceeds ``max_ratio`` times the zodiacal background,
    or when the model cannot make a prediction for the pointing.

    For each body the model sums radiance times the telescope's point-source
    transmittance over the sky directions its sunlit surface is seen in, and
    reports the sum as two factors: the body's V magnitude at the observer
    (distance and phase) and the brightness-weighted mean of the PST over it.
    The Sun is a uniform disk. The Earth is a Lambert sphere whose radiance is
    summed over the sky as it is seen, with no factor for the inclination of
    a ray to the Earth's direction, so the result holds from low orbit, where
    the Earth spans about 136 degrees. The Moon follows Allen's phase law.
    The three are added, and ``conversion_factor`` turns the total into the
    surface brightness of the uniform sky that would put the same light on
    the focal plane, which is compared with the zodi.

    **Occultation.** A part of the Sun or Moon whose line of sight meets the
    Earth first contributes nothing: a body wholly behind the Earth has status
    ``OCCULTED``, and one crossing the limb contributes in proportion to the
    part in view, however little of it shows. The Earth is a sphere with no
    atmosphere.

    **Attitude.** Without a roll, the attitude is tied to the Sun: at the
    nominal attitude the Sun's direction, projected perpendicular to the
    boresight, lies at table azimuth ``sun_azimuth_deg``, and
    ``roll_offset_deg`` rolls the spacecraft right-handed about the boresight
    from there, which adds to the Sun's azimuth.

    A ``target_roll`` (or a ``target_rolls`` entry) passed to an evaluation
    method is the absolute spacecraft roll for that row, in the convention of
    :class:`SolarRollConstraint` and :class:`BoresightOffsetConstraint`:
    counter-clockwise about the boresight, with body +Y to the east and body
    +Z to the north at roll zero. It replaces the nominal attitude, and
    ``roll_offset_deg`` is not applied to that row. Rows whose roll is
    ``None`` keep the nominal attitude. The table's azimuth-zero axis is body
    +Y turned by ``sun_azimuth_deg``, and the nominal attitude is the
    solar-optimal roll of a +Y panel plus ``roll_offset_deg``.

    The roll actually used is reported as ``roll_deg`` in
    ``constraint_values``, so the two descriptions convert through it: passing
    it back as ``target_roll`` reproduces the result, and ``roll_deg + x``
    reproduces ``roll_offset_deg=x``. :meth:`roll_range` returns the rolls at
    which the constraint is satisfied.

    **Free roll.** With no roll given, this constraint alone, or with rules
    that do not depend on the roll, is evaluated at its nominal attitude. In
    a tree with a rule that needs a roll (:class:`SolarRollConstraint`, a
    boresight offset with pitch or yaw, a polygon field of view) the tree is
    swept over ``n_roll_samples`` rolls and this constraint is evaluated at
    each candidate with the others: the tree is satisfied where some roll
    satisfies all of it, as :meth:`roll_range` reports. ``constraint_values``
    still describe the nominal attitude in that case.

    **Validity.** There is no prediction, and the constraint is violated, when
    a body's nearest limb is within ``in_field_deg`` of the boresight (direct
    light), when that limb lies inside the first off-axis cell of the table,
    when a body's integral fails to converge and no upper bound is available,
    or when the tabulated zodi has no entry for the pointing.
    ``constraint_values`` are NaN in those
    cases. A body showing no sunlit surface, or wholly hidden by the Earth, is
    a valid prediction of zero.

    **Values.** ``constraint_values`` holds everything the model works out, so
    nothing has to be recomputed outside it:

    * ``stray_light_ratio`` (scattered light over zodi) and the parts of it due
      to each body, ``sun_stray_light_ratio``, ``earth_stray_light_ratio`` and
      ``moon_stray_light_ratio`` (each NaN only when that body has no
      prediction), and ``zodi_v_mag_arcsec2``, the zodi they are taken against;
    * for the pointing: ``roll_deg`` (the spacecraft roll used, 0-360, in the
      convention of ``target_roll``), ``helio_ecliptic_longitude_deg`` (ecliptic
      longitude from the Sun, 0-360), ``ecliptic_latitude_deg`` and
      ``zodi_table_v_mag_arcsec2`` (the tabulated zodi there, whichever zodi the
      ratio uses);
    * for each body, with the prefix ``sun_``, ``earth_`` or ``moon_`` (for
      example ``earth_v_mag``): ``v_mag``; ``phase_deg`` (NaN for the Sun);
      ``distance_km``; ``angular_radius_deg``; ``separation_deg`` and
      ``limb_deg`` (boresight to the centre and to the nearest limb);
      ``azimuth_deg`` (table azimuth of the centre, -180 to 180);
      ``pst_center`` and ``pst_mean`` (PST toward the centre and its
      brightness-weighted mean over the body, hidden parts counting as zero);
      ``lit_fraction`` (the part of the disk that is sunlit and in view);
      ``quadrature_error``; and ``status`` (a :class:`StrayLightStatus` value).

    Each body's ``flux_is_upper_bound`` is 1 when its flux and stray-light
    ratio use a conservative bound and 0 otherwise. In that case ``pst_mean``
    is the PST used for the bound. Both ``lit_fraction`` and
    ``quadrature_error`` describe the original visible-disk integral.

    The per-body values are filled in even where the body has no prediction. A
    body's scattered flux in V = 0 sources is ``10**(-0.4 * v_mag) * pst_mean``.

    **Conversion factor.** The two sides of the ratio start in different
    units. The scattered light is an irradiance on the focal plane,
    ``sum(flux * <PST>)``, with each body's flux in units of a V = 0 source.
    The zodi is a surface brightness: V = 0 sources per square arcsecond of
    sky. ``conversion_factor`` is the surface brightness of the uniform sky
    that produces one unit of focal-plane irradiance, and it is a property of
    the telescope:

    * A uniform sky of radiance ``L`` per steradian puts an irradiance of
      ``L * pi / (4 N**2)`` on the focal plane of a telescope of focal ratio
      ``N`` (a faster telescope concentrates the sky more).
    * A surface brightness ``S`` per square arcsecond is a radiance of
      ``S * A**2`` per steradian, where ``A = 3600 * 180 / pi = 206264.8`` is
      the number of arcseconds in a radian, so ``A**2`` is the number of square
      arcseconds in a steradian.
    * If the sky's light passes through optics the PST does not already
      include (or the reverse), the ratio of the two throughputs enters too.

    Setting the sky's irradiance equal to one unit and solving for ``S``::

        arcsec_per_radian = 3600 * 180 / pi
        conversion_factor = (
            4 * N**2 / (pi * arcsec_per_radian**2)
            * scatter_throughput / sky_throughput
        )

    For an f/10 telescope with equal throughputs this is about 3.0e-9. For a
    grey PST and solar-colour sources a bandpass scales both sides by the same
    constants, so this one number is all the radiometry the constraint needs.

    Attributes:
        type: Always "stray_light"
        pst: The telescope's point-source transmittance table.
        conversion_factor: Equivalent sky surface brightness (V = 0 sources per
            square arcsecond) per unit of PST-weighted flux (V = 0 sources).
        max_ratio: Largest allowed scattered light / zodi ratio (default 3).
        roll_offset_deg: Roll about the boresight from the nominal attitude
            (degrees, default 0).
        sun_azimuth_deg: Table azimuth of the Sun at the nominal attitude
            (degrees, default 0).
        zodi: ``"constant"`` (default) compares with ``zodi_v_mag_arcsec2``
            everywhere; ``"table"`` uses the zodiacal light of Leinert et al.
            (1998) against ecliptic position relative to the Sun, which has no
            entry within about 60 degrees of the Sun near the ecliptic.
        zodi_v_mag_arcsec2: Surface brightness of the constant zodi, V mag per
            square arcsecond (default 22.5).
        in_field_deg: A body whose nearest limb is closer to the boresight than
            this is in the field (degrees, default 0.3).
        earth_albedo: Geometric albedo of the Earth in V (default 0.24).
        sun_v_mag_1au: V magnitude of the Sun at 1 au (default -26.74).
        moon_v_mag_full: V magnitude of the full Moon at 384,400 km
            (default -12.73).
    """

    type: Literal["stray_light"] = "stray_light"
    pst: PointSourceTransmittance = Field(
        ..., description="Point-source transmittance table of the telescope"
    )
    conversion_factor: float = Field(
        ...,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Equivalent sky surface brightness (V = 0 sources per arcsec^2) per "
            "unit of PST-weighted flux (V = 0 sources)"
        ),
    )
    max_ratio: float = Field(
        default=3.0,
        gt=0.0,
        allow_inf_nan=False,
        description="Largest allowed scattered light / zodi ratio",
    )
    roll_offset_deg: float = Field(
        default=0.0,
        allow_inf_nan=False,
        description="Roll about the boresight from the nominal attitude (degrees)",
    )
    sun_azimuth_deg: float = Field(
        default=0.0,
        allow_inf_nan=False,
        description="Table azimuth of the Sun at the nominal attitude (degrees)",
    )
    zodi: Literal["constant", "table"] = Field(
        default="constant",
        description="Zodiacal reference: a constant, or tabulated against the Sun",
    )
    zodi_v_mag_arcsec2: float = Field(
        default=22.5,
        allow_inf_nan=False,
        description="Surface brightness of the constant zodi (V mag per arcsec^2)",
    )
    in_field_deg: float = Field(
        default=0.3,
        ge=0.0,
        le=180.0,
        description="Limb distance from the boresight below which a body is in the field (degrees)",
    )
    earth_albedo: float = Field(
        default=0.24,
        gt=0.0,
        allow_inf_nan=False,
        description="Geometric albedo of the Earth in V",
    )
    sun_v_mag_1au: float = Field(
        default=-26.74,
        allow_inf_nan=False,
        description="V magnitude of the Sun at 1 au",
    )
    moon_v_mag_full: float = Field(
        default=-12.73,
        allow_inf_nan=False,
        description="V magnitude of the full Moon at 384,400 km",
    )


# Union type for all constraints
ConstraintConfig = (
    SunConstraint
    | MoonConstraint
    | MoonLimbConstraint
    | EclipseConstraint
    | EarthLimbConstraint
    | BodyConstraint
    | DaytimeConstraint
    | LSTConstraint
    | MoonAltitudeConstraint
    | AirmassConstraint
    | MoonPhaseConstraint
    | SolarRollConstraint
    | StrayLightConstraint
    | OrbitRamConstraint
    | SkyBackgroundConstraint
    | OrbitPoleConstraint
    | SAAConstraint
    | SiteConditionsConstraint
    | AltAzConstraint
    | BrightStarConstraint
    | AndConstraint
    | OrConstraint
    | XorConstraint
    | AtLeastConstraint
    | NotConstraint
    | BoresightOffsetConstraint
)


# Update forward references after ConstraintConfig is defined
AndConstraint.model_rebuild()
OrConstraint.model_rebuild()
XorConstraint.model_rebuild()
AtLeastConstraint.model_rebuild()
NotConstraint.model_rebuild()
BoresightOffsetConstraint.model_rebuild()


# Type adapter for ConstraintConfig union
CombinedConstraintConfig: TypeAdapter[ConstraintConfig] = TypeAdapter(ConstraintConfig)

# Type adapter for a list of constraints, such as one required and one
# preferred constraint that a scheduler interprets separately.
ConstraintListConfig: TypeAdapter[list[ConstraintConfig]] = TypeAdapter(
    list[ConstraintConfig]
)


class VisibilityWindowResult(BaseModel):
    """Visibility window for a moving target."""

    start_time: datetime
    end_time: datetime
    duration_seconds: float
    start_cause: list[str] | None = None
    end_cause: list[str] | None = None


class MovingVisibilityResult(BaseModel):
    """Result for moving target visibility evaluation."""

    timestamps: list[datetime]
    ras: list[float]  # Right ascension in degrees for each timestamp
    decs: list[float]  # Declination in degrees for each timestamp
    constraint_array: list[bool]
    visibility_flags: list[bool]
    visibility: list[VisibilityWindowResult]
    all_satisfied: bool
    constraint_name: str
    constraint_values: dict[str, list[float]] = Field(default_factory=dict)
    cause_value_keys: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Map from a VisibilityWindowResult start_cause/end_cause tag "
        "to the constraint_values key(s) it corresponds to. See "
        "ConstraintResult.cause_value_keys for why this can't be derived by "
        "string-matching a prefix.",
    )
