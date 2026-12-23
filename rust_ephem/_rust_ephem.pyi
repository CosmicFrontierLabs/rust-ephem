"""Type stubs for the Rust extension module _rust_ephem"""

from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import (
    Any,
    Literal,
    Protocol,
    TypeAlias,
    TypedDict,
    overload,
    runtime_checkable,
)

import numpy as np
import numpy.typing as npt
from astropy.time import Time  # type: ignore[import-untyped]

from .constraints import DEFAULT_N_POINTS, DEFAULT_N_ROLL_SAMPLES
from .ephemeris import Ephemeris
from .tle import TLERecord

class EopProviderUnavailable(TypedDict):
    available: Literal[False]

class EopProviderAvailable(TypedDict):
    available: Literal[True]
    source_url: str
    sha256: str
    loaded_from: Literal["download", "fresh_cache", "stale_cache"]
    stale: bool

EopProviderProvenance: TypeAlias = EopProviderUnavailable | EopProviderAvailable

class EopProvenance(TypedDict):
    ut1: EopProviderProvenance
    polar_motion: EopProviderProvenance

@runtime_checkable
class TLELike(Protocol):
    """Protocol for objects that can be used as TLE data (e.g., TLERecord)."""

    @property
    def line1(self) -> str:
        """First line of TLE."""

    @property
    def line2(self) -> str:
        """Second line of TLE."""

    @property
    def epoch(self) -> datetime:
        """TLE epoch."""

class PositionVelocityData:
    """Position and velocity data container"""

    @property
    def position(self) -> npt.NDArray[np.float64]:
        """Position array (N x 3) in kilometers"""

    @property
    def velocity(self) -> npt.NDArray[np.float64]:
        """Velocity array (N x 3) in km/s"""

    @property
    def ra_deg(self) -> npt.NDArray[np.float64]:
        """Right ascension of each position vector in degrees (N,), 0 to 360"""

    @property
    def dec_deg(self) -> npt.NDArray[np.float64]:
        """Declination of each position vector in degrees (N,)"""

    @property
    def distance(self) -> npt.NDArray[np.float64]:
        """Length of each position vector in kilometers (N,)"""

    @property
    def position_unit(self) -> str:
        """Unit for position (always 'km')"""

    @property
    def velocity_unit(self) -> str:
        """Unit for velocity (always 'km/s')"""

class VisibilityWindow:
    """A time window when the target is not constrained (visible)"""

    start_time: datetime
    end_time: datetime
    start_cause: list[str] | None
    """Tag(s) of the leaf constraint(s) (namespaced like ``ConstraintResult.constraint_values``
    keys, e.g. "sun", "moon") whose own pass/fail state changed between the sample immediately
    before this window started and the window's first sample. This reports *that* a leaf's own
    state flipped, not the direction of the flip relative to the overall (possibly negated)
    result — e.g. under a ``NOT`` wrapper, a ``"not.sun"`` entry means the underlying ``sun``
    leaf's own state changed, which is the opposite transition to the ``NOT`` result's own
    violated/satisfied transition. ``None`` if the window starts at the first evaluated sample
    (no prior sample to compare against).

    Under a free-roll evaluation (``target_roll=None`` on a roll-dependent tree) each leaf's
    state is taken at that sample's *witness roll* - the orientation the sweep selected. Both
    samples either side of a boundary then describe orientations the spacecraft could actually
    hold, but not necessarily the *same* orientation: a window can open because the spacecraft
    would have to roll elsewhere, not because a leaf changed at a fixed attitude."""
    end_cause: list[str] | None
    """Tag(s) of the leaf constraint(s) whose own pass/fail state changed between this window's
    last sample and the sample immediately after this window ended. See ``start_cause`` for why
    no flip direction is implied. ``None`` if the window ends at the last evaluated sample."""

    @property
    def duration_seconds(self) -> float:
        """Duration of the visibility window in seconds"""

class ConstraintViolation:
    """A time window when a constraint was violated."""

    start_time: datetime
    end_time: datetime
    max_severity: float
    description: str

    @property
    def duration_seconds(self) -> float:
        """Duration of the violation window in seconds."""

class ConstraintResult:
    """Result of constraint evaluation containing all violations."""

    @property
    def violations(self) -> list[ConstraintViolation]:
        """List of time windows when constraint was violated."""

    @property
    def all_satisfied(self) -> bool:
        """True if constraint was satisfied at all timestamps."""

    @property
    def constraint_name(self) -> str:
        """Name/description of the constraint."""

    @property
    def timestamp(self) -> list[datetime]:
        """List of timestamps that were evaluated."""

    @property
    def constraint_array(self) -> list[bool]:
        """Boolean array where True indicates constraint violation at that timestamp."""

    @property
    def constraint_values(self) -> dict[str, npt.NDArray[np.float64]]:
        """Named continuous values computed during evaluation (e.g. ``sun_angle_deg``).

        One read-only NumPy array per key, aligned with ``timestamp``, built on
        first access and shared by later ones. Empty for constraints that don't
        expose a natural scalar (e.g. polygon-based constraints).
        """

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

    @property
    def visibility(self) -> list[VisibilityWindow]:
        """List of time windows when constraint was satisfied (target was visible)."""

    def in_constraint(self, time: datetime) -> bool:
        """Check if constraint was violated at a specific time.

        Args:
            time: The time to check (must exist in timestamps).

        Returns:
            True if constraint was violated at the given time.

        Raises:
            ValueError: If time is not found in timestamps.
        """

    def total_violation_duration(self) -> float:
        """Get total duration of all constraint violations in seconds.

        Returns:
            Sum of all violation window durations in seconds.
        """

class MovingBodyResult:
    """Result from evaluating a constraint against a moving body.

    Contains the constraint evaluation results along with the body's
    RA/Dec coordinates at each timestamp.
    """

    @property
    def violations(self) -> list[ConstraintViolation]:
        """List of time windows when constraint was violated."""

    @property
    def all_satisfied(self) -> bool:
        """True if constraint was satisfied at all timestamps."""

    @property
    def constraint_name(self) -> str:
        """Name/description of the constraint."""

    @property
    def timestamp(self) -> list[datetime]:
        """List of timestamps that were evaluated."""

    @property
    def ras(self) -> list[float]:
        """Right ascensions in degrees at each timestamp."""

    @property
    def decs(self) -> list[float]:
        """Declinations in degrees at each timestamp."""

    @property
    def constraint_array(self) -> list[bool]:
        """Boolean array where True indicates constraint violation at that timestamp."""

    @property
    def constraint_values(self) -> dict[str, list[float]]:
        """Named continuous values computed during evaluation (e.g. ``sun_angle_deg``).

        One array per key, aligned with ``timestamp``. Empty for constraints that
        don't expose a natural scalar (e.g. polygon-based constraints).
        """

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

    @property
    def visibility(self) -> list[VisibilityWindow]:
        """List of time windows when constraint was satisfied (target was visible)."""

    def in_constraint(self, time: datetime) -> bool:
        """Check if constraint was violated at a specific time.

        Args:
            time: The time to check (must exist in timestamps).

        Returns:
            True if constraint was violated at the given time.

        Raises:
            ValueError: If time is not found in timestamps.
        """

    def total_violation_duration(self) -> float:
        """Get total duration of all constraint violations in seconds.

        Returns:
            Sum of all violation window durations in seconds.
        """

class GridResult:
    """Result of :meth:`Constraint.evaluate_grid`.

    Every target at every time, as ``(n_targets, n_times)`` arrays. The arrays
    are read-only: each is built on first access and shared by later ones.
    """

    @property
    def shape(self) -> tuple[int, int]:
        """``(n_targets, n_times)``."""

    @property
    def constraint_name(self) -> str:
        """Name/description of the constraint."""

    @property
    def constraint_array(self) -> npt.NDArray[np.bool_]:
        """(n_targets, n_times) bool array; True where the constraint is violated."""

    @property
    def visibility_flags(self) -> npt.NDArray[np.bool_]:
        """(n_targets, n_times) bool array; True where the target is visible."""

    @property
    def constraint_values(self) -> dict[str, npt.NDArray[np.float64]]:
        """Named continuous values, one (n_targets, n_times) float array per key.

        Keys are exactly those ``evaluate_batch`` reports for this constraint
        (e.g. ``sun_angle_deg``, or ``sun.sun_angle_deg`` inside a combinator).
        """

    @property
    def component_violated(self) -> dict[str, npt.NDArray[np.bool_]]:
        """Per-leaf violation masks, keyed by cause tag (e.g. ``sun``, ``not.moon``)."""

    @property
    def component_order(self) -> list[str]:
        """The ``component_violated`` tags in the order the rules were written."""

    @property
    def first_violated(self) -> npt.NDArray[np.str_]:
        """(n_targets, n_times) str array: the tag of the first rule, in ``component_order``,
        that is violated where the constraint is. An empty string where the
        constraint is satisfied, or where it is violated with no rule flagged
        (a negated rule that is itself satisfied, for instance)."""

    @property
    def cause_value_keys(self) -> dict[str, list[str]]:
        """Map from a ``component_violated`` cause tag to its ``constraint_values`` key(s)."""

    @property
    def timestamp(self) -> npt.NDArray[np.object_]:
        """(n_times,) object array of the UTC datetimes evaluated."""

    @property
    def ras(self) -> npt.NDArray[np.float64]:
        """(n_targets,) target right ascensions in degrees."""

    @property
    def decs(self) -> npt.NDArray[np.float64]:
        """(n_targets,) target declinations in degrees."""

    def target(self, index: int) -> ConstraintResult:
        """The result of one target, with its violation and visibility windows,
        built on demand from row ``index``."""

class ElementwiseResult:
    """Result of :meth:`Constraint.evaluate_elementwise`.

    One entry per input element ``(target_ras[i], target_decs[i], times[i])``,
    in input order.
    """

    @property
    def constraint_name(self) -> str:
        """Name/description of the constraint."""

    @property
    def constraint_array(self) -> npt.NDArray[np.bool_]:
        """(N,) bool array; True where the constraint is violated."""

    @property
    def visibility_flags(self) -> npt.NDArray[np.bool_]:
        """(N,) bool array; True where the target is visible (``~constraint_array``)."""

    @property
    def constraint_values(self) -> dict[str, npt.NDArray[np.float64]]:
        """Named continuous values, one (N,) float array per key.

        Keys are exactly those ``evaluate`` / ``evaluate_batch`` report for this
        constraint (e.g. ``sun_angle_deg``, or ``sun.sun_angle_deg`` inside a
        combinator).
        """

    @property
    def component_violated(self) -> dict[str, npt.NDArray[np.bool_]]:
        """Per-leaf violation masks, keyed by cause tag (e.g. ``sun``, ``not.moon``)."""

    @property
    def component_order(self) -> list[str]:
        """The ``component_violated`` tags in the order the rules were written."""

    @property
    def first_violated(self) -> npt.NDArray[np.str_]:
        """(N,) str array: the tag of the first rule, in ``component_order``,
        that is violated where the constraint is. An empty string where the
        constraint is satisfied, or where it is violated with no rule flagged
        (a negated rule that is itself satisfied, for instance)."""

    @property
    def cause_value_keys(self) -> dict[str, list[str]]:
        """Map from a ``component_violated`` cause tag to its ``constraint_values`` key(s)."""

    @property
    def timestamp(self) -> npt.NDArray[np.object_]:
        """(N,) object array of the UTC datetime each element was evaluated at."""

    @property
    def ras(self) -> npt.NDArray[np.float64]:
        """(N,) target right ascensions in degrees."""

    @property
    def decs(self) -> npt.NDArray[np.float64]:
        """(N,) target declinations in degrees."""

    def __len__(self) -> int: ...

class Constraint:
    """Wrapper for constraint evaluation with ephemeris data"""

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
    ) -> RouteResult: ...
    @staticmethod
    def sun_proximity(min_angle: float, max_angle: float | None = None) -> Constraint:
        """
        Create a Sun proximity constraint.

        Args:
            min_angle: Minimum allowed angular separation from Sun in degrees (0-180)
            max_angle: Maximum allowed angular separation from Sun in degrees (optional)

        Returns:
            A new Constraint instance

        Raises:
            ValueError: If angles are out of valid range
        """

    @staticmethod
    def moon_proximity(
        min_angle: float, max_angle: float | None = None, from_limb: bool = False
    ) -> Constraint:
        """
        Create a Moon proximity constraint.

        Args:
            min_angle: Minimum allowed angular separation from Moon in degrees (0-180)
            max_angle: Maximum allowed angular separation from Moon in degrees (optional)
            from_limb: Measure angles from the Moon's limb rather than its centre, i.e.
                add the Moon's apparent angular radius at each time step to
                min_angle/max_angle (default: False)

        Returns:
            A new Constraint instance

        Raises:
            ValueError: If angles are out of valid range
        """

    @staticmethod
    def earth_limb(min_angle: float, max_angle: float | None = None) -> Constraint:
        """
        Create an Earth limb avoidance constraint.

        Args:
            min_angle: Additional margin beyond Earth's apparent angular radius (degrees)
            max_angle: Maximum allowed angular separation from Earth limb (degrees, optional)

        Returns:
            A new Constraint instance

        Raises:
            ValueError: If angles are out of valid range
        """

    @staticmethod
    def body_proximity(
        body: str,
        min_angle: float | None = None,
        max_angle: float | None = None,
        fov_polygon: list[tuple[float, float]] | None = None,
        roll_deg: float | None = None,
    ) -> Constraint:
        """
        Create a generic solar system body avoidance constraint.

        The exclusion zone is defined either as a circular angular separation
        (min_angle) or as a polygon in the instrument frame (fov_polygon).
        These are mutually exclusive.

        Args:
            body: Body identifier - NAIF ID or name (e.g., "Jupiter", "499", "Mars")
            min_angle: Minimum allowed angular separation in degrees (circle mode)
            max_angle: Maximum allowed angular separation in degrees (circle mode only)
            fov_polygon: Polygon FoV as (u_deg, v_deg) vertices in the instrument frame.
                At roll=0, +u points east and +v points north. Mutually exclusive with min_angle.
            roll_deg: Position angle of instrument +v from north (degrees east of north).
                Only used with fov_polygon. None sweeps all roll angles: violated only when
                every roll has the body inside the polygon.

        Returns:
            A new Constraint instance

        Raises:
            ValueError: If the configuration is invalid

        Note:
            Supported bodies depend on the ephemeris type and loaded kernels.
        """

    @staticmethod
    def bright_star(
        stars: list[tuple[float, float]],
        fov_radius: float | None = None,
        fov_polygon: list[tuple[float, float]] | None = None,
        roll_deg: float | None = None,
    ) -> Constraint:
        """
        Create a bright star avoidance constraint.

        Violated when any catalog star falls within the telescope field of view.

        Args:
            stars: Stars to avoid as (ra_deg, dec_deg) pairs.
            fov_radius: Circular FoV radius in degrees. Mutually exclusive with fov_polygon.
            fov_polygon: Polygon FoV vertices in instrument frame (u_deg, v_deg).
                At roll=0, +u points east and +v points north. Mutually exclusive
                with fov_radius.
            roll_deg: Position angle (degrees east of north) of the instrument +v axis.
                Only valid with fov_polygon. When None (default), all roll angles are
                swept and the constraint is violated only if every roll has a star inside
                the FoV.

        Returns:
            A new Constraint instance

        Raises:
            ValueError: If arguments are invalid or inconsistent.
        """

    @staticmethod
    def eclipse(umbra_only: bool = True) -> Constraint:
        """
        Create an eclipse constraint.

        Args:
            umbra_only: If True, only umbra counts as eclipse. If False, penumbra also counts.

        Returns:
            A new Constraint instance
        """

    @staticmethod
    def daytime(twilight: str = "civil") -> Constraint:
        """
        Create a daytime visibility constraint.

        Args:
            twilight: Twilight definition ("civil", "nautical", "astronomical", "none")

        Returns:
            A new Constraint instance
        """

    @staticmethod
    def airmass(
        min_airmass: float | None = None, max_airmass: float | None = None
    ) -> Constraint:
        """
        Create an airmass constraint.

        Args:
            min_airmass: Minimum allowed airmass (≥1.0), optional
            max_airmass: Maximum allowed airmass (>0.0)

        Returns:
            A new Constraint instance

        Raises:
            ValueError: If airmass values are invalid
        """

    @staticmethod
    def moon_phase(
        min_illumination: float | None = None,
        max_illumination: float | None = None,
        min_distance: float | None = None,
        max_distance: float | None = None,
        enforce_when_below_horizon: bool = False,
        moon_visibility: str = "full",
    ) -> Constraint:
        """
        Create a Moon phase constraint.

        Args:
            min_illumination: Minimum allowed illumination fraction (0.0-1.0), optional
            max_illumination: Maximum allowed illumination fraction (0.0-1.0)
            min_distance: Minimum allowed Moon distance in degrees from target, optional
            max_distance: Maximum allowed Moon distance in degrees from target, optional
            enforce_when_below_horizon: Whether to enforce constraint when Moon is below horizon
            moon_visibility: Moon visibility requirement ("full" or "partial")

        Returns:
            A new Constraint instance

        Raises:
            ValueError: If illumination or distance values are invalid
        """

    @staticmethod
    def saa(polygon: list[tuple[float, float]]) -> Constraint:
        """
        Create a South Atlantic Anomaly (SAA) constraint.

        Args:
            polygon: List of (longitude, latitude) pairs defining the region boundary in degrees

        Returns:
            A new Constraint instance

        Raises:
            ValueError: If polygon has fewer than 3 vertices
        """

    @staticmethod
    def alt_az(
        min_altitude: float | None = None,
        max_altitude: float | None = None,
        min_azimuth: float | None = None,
        max_azimuth: float | None = None,
        polygon: list[tuple[float, float]] | None = None,
    ) -> Constraint:
        """
        Create an altitude/azimuth constraint.

        Args:
            min_altitude: Minimum allowed altitude in degrees (0-90), optional
            max_altitude: Maximum allowed altitude in degrees (0-90), optional
            min_azimuth: Minimum allowed azimuth in degrees (0-360), optional
            max_azimuth: Maximum allowed azimuth in degrees (0-360), optional
            polygon: List of (altitude, azimuth) pairs in degrees defining allowed region, optional.
                     If provided, the target must be inside this polygon to satisfy the constraint.

        Returns:
            A new Constraint instance

        Raises:
            ValueError: If angles are out of valid range or polygon has fewer than 3 vertices
        """

    @staticmethod
    def orbit_ram(min_angle: float, max_angle: float | None = None) -> Constraint:
        """
        Create an orbit RAM direction constraint.

        Args:
            min_angle: Minimum allowed angular separation from spacecraft velocity vector in degrees (0-180)
            max_angle: Maximum allowed angular separation from spacecraft velocity vector in degrees (optional)

        Returns:
            A new Constraint instance

        Raises:
            ValueError: If angles are out of valid range
        """

    @staticmethod
    def orbit_pole(
        min_angle: float, max_angle: float | None = None, earth_limb_pole: bool = False
    ) -> Constraint:
        """
        Create an orbit pole direction constraint.

        Args:
            min_angle: Minimum allowed angular separation from orbital poles in degrees (0-180)
            max_angle: Maximum allowed angular separation from orbital poles in degrees (optional)
            earth_limb_pole: If True, pole avoidance angle is earth_radius_deg + min_angle - 90

        Returns:
            A new Constraint instance

        Raises:
            ValueError: If angles are out of valid range
        """

    @staticmethod
    def and_(*constraints: Constraint) -> Constraint:
        """
        Combine constraints with logical AND.

        Args:
            *constraints: Variable number of Constraint objects

        Returns:
            A new Constraint that is satisfied only if all input constraints are satisfied

        Raises:
            ValueError: If no constraints provided
        """

    @staticmethod
    def or_(*constraints: Constraint) -> Constraint:
        """
        Combine constraints with logical OR.

        Args:
            *constraints: Variable number of Constraint objects

        Returns:
            A new Constraint that is satisfied if any input constraint is satisfied

        Raises:
            ValueError: If no constraints provided
        """

    @staticmethod
    def xor_(*constraints: Constraint) -> Constraint:
        """
        Combine constraints with logical XOR.

        Args:
            *constraints: Variable number of Constraint objects (minimum 2)

        Returns:
            A new Constraint that is violated when EXACTLY ONE input constraint is violated.

        Raises:
            ValueError: If fewer than two constraints are provided
        """

    @staticmethod
    def at_least(min_violated: int, constraints: list[Constraint]) -> Constraint:
        """
        Combine constraints with threshold k-of-n violation logic.

        Args:
            min_violated: Minimum number of violated sub-constraints required.
            constraints: List of sub-constraints to combine.

        Returns:
            A new Constraint that is violated when at least `min_violated`
            sub-constraints are violated.

        Raises:
            ValueError: If `constraints` is empty, `min_violated < 1`, or
                `min_violated > len(constraints)`
        """

    @staticmethod
    def not_(constraint: Constraint) -> Constraint:
        """
        Negate a constraint with logical NOT.

        Args:
            constraint: Constraint to negate

        Returns:
            A new Constraint that is satisfied when the input is violated
        """

    @staticmethod
    def boresight_offset(
        constraint: Constraint,
        roll_deg: float = 0.0,
        roll_clockwise: bool = False,
        roll_reference: Literal["sun", "north"] = "north",
        pitch_deg: float = 0.0,
        yaw_deg: float = 0.0,
    ) -> Constraint:
        """
        Wrap a constraint with a fixed boresight Euler-angle offset.

        ``roll_deg`` is the fixed mechanical roll of the instrument relative to the
        spacecraft coordinate frame (default ``0.0``).
        Spacecraft roll at observation time is applied separately via ``target_roll``
        on the evaluation methods.

        Args:
            constraint: Inner constraint to evaluate at the offset direction
            roll_deg: Fixed instrument roll offset about boresight +X relative to
                spacecraft frame, in degrees. Default 0.0.
            roll_clockwise: If True, positive roll is clockwise looking along +X.
            roll_reference: Roll-zero reference axis: "north" or "sun".
            pitch_deg: Pitch angle about +Y in degrees
            yaw_deg: Yaw angle about +Z in degrees

        Returns:
            A new offset-wrapped Constraint
        """

    @staticmethod
    def from_json(json_str: str) -> Constraint:
        """
        Create a constraint from a JSON string.

        Args:
            json_str: JSON representation of the constraint configuration

        Returns:
            A new Constraint instance

        Raises:
            ValueError: If JSON is invalid or contains unknown constraint type

        Example JSON formats:
            {"type": "sun", "min_angle": 45.0}
            {"type": "moon", "min_angle": 10.0}
            {"type": "eclipse", "umbra_only": true}
            {"type": "earth_limb", "min_angle": 10.0}
            {"type": "body", "body": "Mars", "min_angle": 45.0}
            {"type": "daytime", "twilight": "civil"}
            {"type": "airmass", "max_airmass": 2.0}
            {"type": "moon_phase", "max_illumination": 0.5}
            {"type": "saa", "polygon": [[-60, -20], [-30, -60], [0, -60], [0, -20]]}
            {"type": "alt_az", "min_altitude": 10.0}
            {"type": "and", "constraints": [ ... ]}
            {"type": "or", "constraints": [ ... ]}
            {"type": "xor", "constraints": [ ... ]}
            {"type": "at_least", "min_violated": 2, "constraints": [ ... ]}
            {"type": "not", "constraint": { ... }}
            {"type": "boresight_offset", "constraint": { ... }, "roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 1.0}
        """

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
        Evaluate constraint against ephemeris data.

        Args:
            ephemeris: One of TLEEphemeris, SPICEEphemeris, or GroundEphemeris
            target_ra: Target right ascension in degrees (ICRS/J2000)
            target_dec: Target declination in degrees (ICRS/J2000)
            times: Optional specific time(s) to evaluate. Can be a single datetime
                   or list of datetimes. If provided, only these times will be
                   evaluated (must exist in the ephemeris).
            indices: Optional specific time index/indices to evaluate. Can be a
                     single index or list of indices into the ephemeris timestamp array.
            target_roll: Optional fixed spacecraft roll angle about +X in degrees,
                applied at evaluation time.  When omitted and the constraint is
                roll-dependent, every roll is swept and a timestamp counts as
                violated only if no orientation clears it.
            n_roll_samples: Number of roll angles swept uniformly over [0°, 360°) in
                that free-roll case.  Ignored when ``target_roll`` is given or the
                constraint does not depend on roll.

        Returns:
            ConstraintResult containing violation windows

        Raises:
            ValueError: If both times and indices are provided, or if times/indices
                       are not found in the ephemeris
            TypeError: If ephemeris type is not supported

        Note:
            Only one of `times` or `indices` should be provided. If neither is
            provided, all ephemeris times are evaluated.
        """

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
        target_rolls: list[float] | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
    ) -> list[ConstraintResult]:
        """
        Evaluate constraint against multiple targets and return one result per target.

        Args:
            ephemeris: One of TLEEphemeris, SPICEEphemeris, OEMEphemeris, or GroundEphemeris
            target_ras: List of target right ascensions in degrees (ICRS/J2000)
            target_decs: List of target declinations in degrees (ICRS/J2000)
            times: Optional specific time(s) to evaluate. Can be a single datetime
                   or list of datetimes. If provided, only these times will be
                   evaluated (must exist in the ephemeris).
            indices: Optional specific time index/indices to evaluate. Can be a
                     single index or list of indices into the ephemeris timestamp array.
            target_rolls: Optional per-target spacecraft roll angles in degrees.
                         List of length equal to target_ras.  Targets left without a
                         fixed roll sweep every roll and count as violated only where
                         no orientation clears the constraint.
            n_roll_samples: Number of roll angles swept uniformly over [0°, 360°) for
                those targets.

        Returns:
            List of ConstraintResult objects, one per input target.
        """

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
        target_rolls: list[float] | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
    ) -> npt.NDArray[np.bool_]:
        """
        Check if targets are in-constraint for multiple RA/Dec positions (vectorized).

        This method is more efficient than calling in_constraint() multiple times
        when you need to check many target positions.

        Args:
            ephemeris: One of TLEEphemeris, SPICEEphemeris, OEMEphemeris, or GroundEphemeris
            target_ras: List of target right ascensions in degrees (ICRS/J2000)
            target_decs: List of target declinations in degrees (ICRS/J2000)
            times: Optional specific time(s) to evaluate. Can be a single datetime
                   or list of datetimes. If provided, only these times will be
                   evaluated (must exist in the ephemeris).
            indices: Optional specific time index/indices to evaluate. Can be a
                     single index or list of indices into the ephemeris timestamp array.
            target_rolls: Optional per-target spacecraft roll angles in degrees.
                         List of length equal to target_ras.

        Returns:
            2D numpy boolean array of shape (n_targets, n_times) where True indicates
            constraint violation at that target/time combination.

        Raises:
            ValueError: If target_ras and target_decs have different lengths,
                       or if both times and indices are provided, or if times/indices
                       are not found in the ephemeris
            TypeError: If ephemeris type is not supported

        Note:
            Only one of `times` or `indices` should be provided. If neither is
            provided, all ephemeris times are evaluated.
        """

    def violated_count(
        self,
        ephemeris: Ephemeris,
        target_ras: npt.ArrayLike,
        target_decs: npt.ArrayLike,
        times: datetime
        | list[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = None,
        indices: int | list[int] | None = None,
        target_rolls: list[float] | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
    ) -> tuple[npt.NDArray[np.int64], int]:
        """Number of times at which each target violates the constraint.

        The row sums of ``in_constraint_batch`` for the same arguments, without
        the (n_targets, n_times) mask: targets are evaluated a block at a time.

        Returns:
            The (n_targets,) int64 counts, and the number of times evaluated.
        """

    def visibility_windows(
        self,
        ephemeris: Ephemeris,
        target_ras: npt.ArrayLike,
        target_decs: npt.ArrayLike,
        times: datetime
        | list[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = None,
        indices: int | list[int] | None = None,
        target_rolls: list[float] | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], int]:
        """Runs of consecutive times at which each target does not violate the
        constraint: the visibility windows of every row of
        ``in_constraint_batch``, without the (n_targets, n_times) mask.

        Returns:
            The (n_targets,) int64 number of windows of each target; the
            (n_windows, 2) int64 first and last time index of each window, the
            windows of target 0 first; and the number of times evaluated.
        """

    def in_constraint_elementwise(
        self,
        ephemeris: Ephemeris,
        target_ras: npt.ArrayLike,
        target_decs: npt.ArrayLike,
        times: datetime
        | list[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = None,
        target_rolls: list[float | None] | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
        roll_offsets: list[float | None] | None = None,
    ) -> npt.NDArray[np.bool_]:
        """Check targets paired elementwise with times (no target x time grid).

        Element ``i`` is ``(target_ras[i], target_decs[i])`` at ``times[i]``; the
        result equals the diagonal of ``in_constraint_batch`` over all targets and
        times, at O(N) cost.

        Args:
            ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris,
                OEMEphemeris, FileEphemeris, or ParquetEphemeris
            target_ras: Right ascensions in degrees (ICRS/J2000), length N
            target_decs: Declinations in degrees (ICRS/J2000), length N
            times: One time per element (length N). May be unsorted, duplicated
                and off-grid (interpolated), but must lie within the ephemeris
                range. ``None`` pairs element ``i`` with ephemeris timestamp ``i``.
            target_rolls: Optional per-element spacecraft roll in degrees; ``None``
                entries sweep rolls for roll-dependent constraints.
            n_roll_samples: Roll angles swept in the free-roll case.
            roll_offsets: Optional per-element spacecraft roll in degrees from
                the element's nominal roll (body +Y toward the Sun), in place
                of ``target_rolls``; ``None`` entries are elements without a
                roll.

        Returns:
            (N,) bool array, True where the constraint is violated.

        Raises:
            ValueError: On length mismatches or times outside the ephemeris range.
        """

    def evaluate_grid(
        self,
        ephemeris: Ephemeris,
        target_ras: npt.ArrayLike,
        target_decs: npt.ArrayLike,
        times: datetime
        | list[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = None,
        indices: int | list[int] | None = None,
        target_rolls: list[float | None] | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
    ) -> GridResult:
        """Like :meth:`evaluate_batch`, returning the grid as arrays."""

    def evaluate_elementwise(
        self,
        ephemeris: Ephemeris,
        target_ras: npt.ArrayLike,
        target_decs: npt.ArrayLike,
        times: datetime
        | list[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = None,
        target_rolls: list[float | None] | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
        roll_offsets: list[float | None] | None = None,
    ) -> ElementwiseResult:
        """Like :meth:`in_constraint_elementwise`, plus per-element ``constraint_values``."""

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
        """
        Check if the target is in-constraint at given time(s).

        Args:
            time: Time(s) within the ephemeris range; intermediate geometry is interpolated.
                  Can be a single datetime, list of datetimes, or numpy array of datetimes.
            ephemeris: One of TLEEphemeris, SPICEEphemeris, or GroundEphemeris
            target_ra: Target right ascension in degrees (ICRS/J2000)
            target_dec: Target declination in degrees (ICRS/J2000)
            target_roll: Optional spacecraft roll angle about +X in degrees,
                        applied at evaluation time.

        Returns:
            True if constraint is violated at the given time(s). Returns a single bool
            for a single time, or a list of bools for multiple times.

        Raises:
            ValueError: If time is not found in ephemeris timestamps
            TypeError: If ephemeris type is not supported
        """

    def roll_range(
        self,
        time: datetime,
        ephemeris: Ephemeris,
        target_ra: float,
        target_dec: float,
        n_roll_samples: int = 360,
    ) -> list[tuple[float, float]]:
        """Return contiguous roll-angle intervals where the constraint is satisfied.

        Sweeps ``n_roll_samples`` uniformly-spaced spacecraft roll angles over [0°, 360°),
        identifies those where the constraint is *not* violated, and collapses adjacent
        valid samples into ``(min_deg, max_deg)`` intervals.

        The swept angles, and the returned interval bounds, are always expressed in the
        fixed physical CCW-positive spacecraft convention (the one ``roll_clockwise=False``
        uses on a ``boresight_offset`` node) — independent of any ``roll_clockwise``
        setting configured on boresight nodes in this constraint. A node's own
        ``roll_clockwise`` only affects how its fixed instrument mounting angle combines
        with the swept spacecraft roll; it does not change the convention of the roll
        values returned here.

        Args:
            time: Timestamp within the ephemeris range; intermediate geometry is interpolated.
            ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, or OEMEphemeris
            target_ra: Target right ascension in degrees (ICRS/J2000)
            target_dec: Target declination in degrees (ICRS/J2000)
            n_roll_samples: Number of uniformly-spaced roll angles to test over [0°, 360°).
                Default 360 (1° resolution).

        Returns:
            List of (min_deg, max_deg) tuples for each contiguous valid roll interval.
            Empty list if no roll is valid.

        Raises:
            ValueError: If time is not found in the ephemeris.
            TypeError: If ephemeris type is not supported.
        """

    def instantaneous_field_of_regard(
        self,
        ephemeris: Ephemeris,
        time: datetime | None = None,
        index: int | None = None,
        n_points: int = DEFAULT_N_POINTS,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
    ) -> float:
        """Compute instantaneous visible solid angle in steradians.

        Exactly one of ``time`` or ``index`` must be provided. With
        ``apparent=True`` the Earth, Sun and Moon are placed where the observer
        sees them and the result is the clear solid angle of that apparent sky.
        """

    def evaluate_moving_body(
        self,
        ephemeris: Ephemeris,
        target_ras: list[float] | None = None,
        target_decs: list[float] | None = None,
        times: datetime
        | list[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = None,
        body: str | None = None,
        use_horizons: bool = False,
        spice_kernel: str | None = None,
        apparent: bool = False,
    ) -> MovingBodyResult:
        """
        Evaluate constraint for a moving body (varying RA/Dec over time).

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
            times: Specific times to evaluate (must match ras/decs length)
            body: Body identifier (NAIF ID or name like "Jupiter", "90004910")
            use_horizons: If True, query JPL Horizons for body positions (default: False)
            spice_kernel: Path or URL to a SPICE kernel file for body positions.

        Returns:
            MovingBodyResult containing:
                - violations: List of ConstraintViolation windows
                - all_satisfied: bool indicating if constraint was never violated
                - constraint_name: string name of the constraint
                - timestamp: list of datetime objects
                - ras: list of right ascensions in degrees
                - decs: list of declinations in degrees
                - constraint_array: list of bools (True = violated)
                - visibility: list of VisibilityWindow objects

        Performance:
            The constraint evaluation itself is highly optimized (~0.3 µs per timestamp).
            However, when using `body=`, each call fetches positions from SPICE which can
            take ~80ms for 10,000 timestamps. For best performance when evaluating multiple
            constraints against the same body, pre-fetch the coordinates once::

                # FAST: Pre-fetch coordinates once, reuse for multiple constraints
                skycoord = ephem.get_body("Jupiter")
                ras, decs = list(skycoord.ra.deg), list(skycoord.dec.deg)
                result1 = sun_constraint.evaluate_moving_body(ephem, target_ras=ras, target_decs=decs)
                result2 = moon_constraint.evaluate_moving_body(ephem, target_ras=ras, target_decs=decs)

                # SLOWER: Each call re-fetches positions from SPICE
                result1 = sun_constraint.evaluate_moving_body(ephem, body="Jupiter")
                result2 = moon_constraint.evaluate_moving_body(ephem, body="Jupiter")

        Raises:
            ValueError: If neither body nor target_ras/target_decs are provided
            TypeError: If ephemeris type is not supported
        """

    def to_json(self) -> str:
        """
        Get constraint configuration as JSON string.

        Returns:
            JSON string representation of the constraint
        """

    def to_dict(self) -> dict[str, Any]:
        """
        Get constraint configuration as Python dictionary.

        Returns:
            Dictionary representation of the constraint
        """

class TLEEphemeris(Ephemeris):
    """Ephemeris calculator using Two-Line Element (TLE) data"""

    def __init__(
        self,
        tle1: str | None = None,
        tle2: str | None = None,
        begin: datetime | None = None,
        end: datetime | None = None,
        step_size: int = 60,
        *,
        polar_motion: bool = False,
        tle: str | TLELike | None = None,
        norad_id: int | None = None,
        norad_name: str | None = None,
        spacetrack_username: str | None = None,
        spacetrack_password: str | None = None,
        epoch_tolerance_days: float | None = None,
    ) -> None:
        """
        Initialize TLE ephemeris from various TLE sources.

        Args:
            tle1: First line of TLE (legacy method, use with tle2)
            tle2: Second line of TLE (legacy method, use with tle1)
            tle: Path to TLE file, URL to download TLE from, or a TLERecord object.
                When passing a TLERecord (or any object with line1, line2, and epoch
                attributes), it will be used directly without fetching.
            norad_id: NORAD catalog ID to fetch TLE. If Space-Track.org credentials
                are available (via parameters, environment variables, or .env file),
                Space-Track.org is tried first with automatic failover to Celestrak.
                Otherwise, Celestrak is used directly.
            norad_name: Satellite name to fetch TLE from Celestrak
            spacetrack_username: Space-Track.org username (or set SPACETRACK_USERNAME env var)
            spacetrack_password: Space-Track.org password (or set SPACETRACK_PASSWORD env var)
            epoch_tolerance_days: For Space-Track cache: how many days TLE epoch can differ
                from target epoch (default: 4.0 days)
            begin: Start time (naive datetime treated as UTC, required)
            end: End time (naive datetime treated as UTC, required)
            step_size: Time step in seconds (default: 60)
            polar_motion: Whether to apply polar motion correction (default: False)

        Note:
            Must provide exactly one of: (tle1, tle2), tle, norad_id, or norad_name.
            begin and end parameters are required.

            When using norad_id with Space-Track.org credentials available:
            - Credentials can be provided via parameters, environment variables
              (SPACETRACK_USERNAME, SPACETRACK_PASSWORD), or a .env file
            - Space-Track will fetch a TLE with epoch closest to the begin time
            - If Space-Track fails, automatically falls back to Celestrak
            - Results are cached; cache is used if TLE epoch is within
              epoch_tolerance_days of the requested begin time

        Example:
            >>> # Using fetch_tle to get TLE, then pass to TLEEphemeris
            >>> from rust_ephem import fetch_tle, TLEEphemeris
            >>> tle_record = fetch_tle(norad_id=25544)
            >>> ephem = TLEEphemeris(tle=tle_record, begin=begin, end=end, step_size=60)
        """

    @property
    def tle1(self) -> str:
        """First line of the TLE"""

    @property
    def tle2(self) -> str:
        """Second line of the TLE"""

    @property
    def propagator(self) -> Literal["SGP4"]:
        """Propagation model used for TLE states"""

    @property
    def gravity_model(self) -> Literal["WGS-72"]:
        """Geopotential model used by SGP4"""

    @property
    def sgp4_operation_mode(self) -> Literal["improved"]:
        """SGP4 operation mode"""

    @property
    def begin(self) -> datetime:
        """Start time of the ephemeris"""

    @property
    def end(self) -> datetime:
        """End time of the ephemeris"""

    @property
    def step_size(self) -> int:
        """Time step in seconds"""

    @property
    def polar_motion(self) -> bool:
        """Whether polar motion correction is applied"""

    @property
    def tle_epoch(self) -> datetime:
        """Epoch timestamp extracted from the TLE (UTC datetime)"""

    @property
    def tle_record(self) -> TLERecord:
        """TLERecord used to construct this ephemeris"""

    @property
    def teme_pv(self) -> PositionVelocityData:
        """Position and velocity data in TEME frame"""

    @property
    def itrs_pv(self) -> PositionVelocityData:
        """Position and velocity data in ITRS (Earth-fixed) frame"""

    @property
    def itrs(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord object in ITRS frame"""

    @property
    def gcrs(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord object in GCRS frame"""

    @property
    def earth(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord object for Earth position relative to satellite"""

    @property
    def latitude(self) -> Any:  # Returns astropy.units.Quantity
        """Geodetic latitude as an astropy Quantity array (degrees), one per timestamp"""

    @property
    def latitude_deg(self) -> npt.NDArray[np.float64]:
        """Geodetic latitude in degrees as a raw NumPy array (one per timestamp)"""

    @property
    def latitude_rad(self) -> npt.NDArray[np.float64]:
        """Geodetic latitude in radians as a raw NumPy array (one per timestamp)"""

    @property
    def longitude(self) -> Any:  # Returns astropy.units.Quantity
        """Geodetic longitude as an astropy Quantity array (degrees), one per timestamp"""

    @property
    def longitude_deg(self) -> npt.NDArray[np.float64]:
        """Geodetic longitude in degrees as a raw NumPy array (one per timestamp)"""

    @property
    def longitude_rad(self) -> npt.NDArray[np.float64]:
        """Geodetic longitude in radians as a raw NumPy array (one per timestamp)"""

    @property
    def height(self) -> Any:  # Returns astropy.units.Quantity
        """Geodetic height above the WGS84 ellipsoid as an astropy Quantity array (meters), one per timestamp"""

    @property
    def height_m(self) -> npt.NDArray[np.float64]:
        """Geodetic height above the WGS84 ellipsoid as a raw NumPy array in meters (one per timestamp)"""

    @property
    def height_km(self) -> npt.NDArray[np.float64]:
        """Geodetic height above the WGS84 ellipsoid as a raw NumPy array in kilometers (one per timestamp)"""

    @property
    def sun(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord object for Sun position relative to satellite"""

    @property
    def moon(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord object for Moon position relative to satellite"""

    @property
    def gcrs_pv(self) -> PositionVelocityData:
        """Position and velocity data in GCRS frame"""

    @property
    def sun_pv(self) -> PositionVelocityData:
        """Sun position and velocity in GCRS frame"""

    @property
    def moon_pv(self) -> PositionVelocityData:
        """Moon position and velocity in GCRS frame"""

    def gcrs_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData:
        """Observer position/velocity in GCRS (km, km/s) at arbitrary time(s).

        Times on the ephemeris grid return the ``gcrs_pv`` rows unchanged;
        times between grid points use the same cubic Hermite interpolation
        (position + velocity over the bracketing pair) as constraint
        evaluation with ``times=``. Rows follow input order; unsorted and
        duplicate times are allowed.

        Raises:
            ValueError: If any time is outside the ephemeris span.
        """

    def itrs_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData:
        """Observer position/velocity in ITRS (km, km/s) at arbitrary time(s); see ``gcrs_pv_at``."""

    def sun_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData:
        """Sun position/velocity in GCRS (km, km/s) at arbitrary time(s), interpolated from ``sun_pv``; see ``gcrs_pv_at``."""

    def moon_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData:
        """Moon position/velocity in GCRS (km, km/s) at arbitrary time(s), interpolated from ``moon_pv``; see ``gcrs_pv_at``."""

    def apparent_target_at(
        self,
        ras: float | Sequence[float] | npt.NDArray[np.float64],
        decs: float | Sequence[float] | npt.NDArray[np.float64],
        times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time,
        *,
        epoch: float | None = None,
        pm_ra_cosdec_mas_yr: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
        pm_dec_mas_yr: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        parallax_mas: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        radial_velocity_km_s: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
    ) -> npt.NDArray[np.float64]:
        """Directions in which catalogue targets are seen at arbitrary time(s).

        Applies the correction constraints apply to targets with
        ``apparent=True``: solar light deflection, then the aberration of the
        observer's barycentric velocity. The angle between a row of the result
        and ``get_body_pv(body, times=times, apparent=True).position`` is the
        angle a constraint reports for that body with ``apparent=True``.

        ``ras``, ``decs`` and ``times`` are paired row by row; any of them may
        be a single value used for every row.

        With ``epoch`` the targets are catalogue entries at that epoch: they
        are first moved to each time and displaced by parallax as
        ``astrometric_target_at`` does, then corrected.

        Args:
            ras: Catalogue (ICRS) right ascension(s) in degrees: a value or
                a one-dimensional sequence.
            decs: Catalogue (ICRS) declination(s) in degrees, from -90 to 90:
                a value or a one-dimensional sequence.
            times: A datetime, an iterable of datetimes or a one-dimensional
                ``datetime64`` array (read as UTC).
            epoch: Julian epoch (TT) of the catalogue positions, such as
                ``2016.0``. Required when any of the following is given.
            pm_ra_cosdec_mas_yr: Proper motion in right ascension, including
                the ``cos(dec)`` factor, in mas/yr; see
                ``astrometric_target_at``.
            pm_dec_mas_yr: Proper motion in declination in mas/yr.
            parallax_mas: Parallax in mas.
            radial_velocity_km_s: Radial velocity in km/s.

        Returns:
            ``(N, 3)`` array of unit vectors, GCRS axes, rows in input order.

        Raises:
            ValueError: If a time is outside the ephemeris span, the lengths do
                not match, an argument has more than one dimension, a
                coordinate is not finite or a declination is outside -90 to
                90, a motion is given without ``epoch``, SOFA rejects the
                velocity or fails to converge, or no planetary kernel
                covers the times.
        """

    def astrometric_target_at(
        self,
        ras: float | Sequence[float] | npt.NDArray[np.float64],
        decs: float | Sequence[float] | npt.NDArray[np.float64],
        times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time,
        *,
        epoch: float,
        pm_ra_cosdec_mas_yr: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
        pm_dec_mas_yr: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        parallax_mas: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        radial_velocity_km_s: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Where catalogue stars are at arbitrary time(s), before light bending and aberration.

        Moves each catalogue position from ``epoch`` to the time along a
        straight line at constant velocity (proper motion, and with a parallax
        the perspective effect of the radial velocity), then displaces it by
        the parallax for the observer's barycentric position at that time. The
        result is the ICRS direction from the observer to the star: pass it to
        constraint evaluation with ``apparent=True``, or to
        ``apparent_target_at``, to add light deflection and aberration.

        ``ras``, ``decs``, ``times`` and the motions are paired row by row; any
        of them may be a single value used for every row. A motion left as
        ``None`` is zero. A star with no (or a non-positive) parallax gets no
        parallax displacement and its radial velocity has no effect.

        Args:
            ras: Catalogue (ICRS) right ascension(s) at ``epoch`` in degrees:
                a value or a one-dimensional sequence.
            decs: Catalogue (ICRS) declination(s) at ``epoch`` in degrees,
                from -90 to 90: a value or a one-dimensional sequence.
            times: A datetime, an iterable of datetimes or a one-dimensional
                ``datetime64`` array (read as UTC).
            epoch: Julian epoch (TT) of the catalogue positions, such as
                ``2016.0``.
            pm_ra_cosdec_mas_yr: Proper motion in right ascension, including
                the ``cos(dec)`` factor, in mas/yr.
            pm_dec_mas_yr: Proper motion in declination in mas/yr.
            parallax_mas: Parallax in mas.
            radial_velocity_km_s: Radial velocity in km/s, positive receding.

        Returns:
            ``(ra, dec)``: two ``(N,)`` arrays in degrees (ICRS), rows in
            input order; right ascension in [0, 360).

        Raises:
            ValueError: If a time is outside the ephemeris span, the lengths do
                not match, an argument has more than one dimension, a value is
                not finite, a declination is outside -90 to 90, SOFA rejects
                the velocity or fails to converge, or a parallax is given
                and no planetary kernel covers the times.
        """

    @property
    def timestamp(self) -> npt.NDArray[np.datetime64]:
        """
        Array of timestamps for the ephemeris.

        Returns a NumPy array of datetime objects (not a list) for efficient indexing.
        This property is cached for performance - repeated access is ~90x faster.
        """

    @property
    def sun_radius(self) -> Any:  # Returns astropy.units.Quantity
        """
        Angular radius of the Sun with astropy units (degrees).

        Returns an astropy Quantity with units of degrees.
        This property is cached for performance.
        """

    @property
    def sun_radius_deg(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Sun as seen from the spacecraft (in degrees).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.
        """

    @property
    def moon_radius(self) -> Any:  # Returns astropy.units.Quantity
        """
        Angular radius of the Moon with astropy units (degrees).

        Returns an astropy Quantity with units of degrees.
        This property is cached for performance.
        """

    @property
    def moon_radius_deg(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Moon as seen from the spacecraft (in degrees).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.
        """

    @property
    def earth_radius(self) -> Any:  # Returns astropy.units.Quantity
        """
        Angular radius of the Earth with astropy units (degrees).

        Returns an astropy Quantity with units of degrees.
        This property is cached for performance.
        """

    @property
    def earth_radius_deg(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Earth as seen from the spacecraft (in degrees).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.
        """

    @property
    def sun_radius_rad(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Sun as seen from the spacecraft (in radians).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.
        """

    @property
    def moon_radius_rad(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Moon as seen from the spacecraft (in radians).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.
        """

    @property
    def earth_radius_rad(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Earth as seen from the spacecraft (in radians).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.
        """

    @property
    def sun_ra_dec_deg(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Sun in degrees.

        Convenient property that extracts RA/Dec from the sun SkyCoord and combines
        them into a single Nx2 NumPy array for efficient numerical operations.

        Returns:
            Nx2 NumPy array where:
                - Column 0: Right Ascension in degrees [0, 360)
                - Column 1: Declination in degrees [-90, 90]
                - N is the number of timestamps in the ephemeris

        Note:
            This property is cached for performance. The coordinates are in the
            GCRS (Geocentric Celestial Reference System) frame relative to the
            spacecraft position.

        Example:
            >>> eph = TLEEphemeris(...)
            >>> sun_coords = eph.sun_ra_dec_deg
            >>> sun_ra = sun_coords[:, 0]   # All RA values
            >>> sun_dec = sun_coords[:, 1]  # All Dec values
            >>> # Find when Sun is above horizon (Dec > 0)
            >>> above_horizon = sun_dec > 0
        """

    @property
    def moon_ra_dec_deg(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Moon in degrees.

        Convenient property that extracts RA/Dec from the moon SkyCoord and combines
        them into a single Nx2 NumPy array for efficient numerical operations.

        Returns:
            Nx2 NumPy array where:
                - Column 0: Right Ascension in degrees [0, 360)
                - Column 1: Declination in degrees [-90, 90]
                - N is the number of timestamps in the ephemeris

        Note:
            This property is cached for performance. The coordinates are in the
            GCRS (Geocentric Celestial Reference System) frame relative to the
            spacecraft position.

        Example:
            >>> eph = TLEEphemeris(...)
            >>> moon_coords = eph.moon_ra_dec_deg
            >>> moon_ra = moon_coords[:, 0]   # All RA values
            >>> moon_dec = moon_coords[:, 1]  # All Dec values
        """

    @property
    def earth_ra_dec_deg(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Earth in degrees.

        Convenient property that extracts RA/Dec from the earth SkyCoord and combines
        them into a single Nx2 NumPy array for efficient numerical operations.

        Returns:
            Nx2 NumPy array where:
                - Column 0: Right Ascension in degrees [0, 360)
                - Column 1: Declination in degrees [-90, 90]
                - N is the number of timestamps in the ephemeris

        Note:
            This property is cached for performance. The coordinates are in the
            GCRS (Geocentric Celestial Reference System) frame and represent
            Earth's position relative to the spacecraft.

        Example:
            >>> eph = TLEEphemeris(...)
            >>> earth_coords = eph.earth_ra_dec_deg
            >>> earth_ra = earth_coords[:, 0]   # All RA values
            >>> earth_dec = earth_coords[:, 1]  # All Dec values
        """

    @property
    def sun_ra_dec_rad(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Sun in radians.

        Convenient property that extracts RA/Dec from the sun SkyCoord and combines
        them into a single Nx2 NumPy array for efficient numerical operations.

        Returns:
            Nx2 NumPy array where:
                - Column 0: Right Ascension in radians [0, 2π)
                - Column 1: Declination in radians [-π/2, π/2]
                - N is the number of timestamps in the ephemeris

        Note:
            This property is cached for performance. The coordinates are in the
            GCRS (Geocentric Celestial Reference System) frame relative to the
            spacecraft position.

        Example:
            >>> import numpy as np
            >>> eph = TLEEphemeris(...)
            >>> sun_coords = eph.sun_ra_dec_rad
            >>> sun_ra = sun_coords[:, 0]   # All RA values in radians
            >>> sun_dec = sun_coords[:, 1]  # All Dec values in radians
            >>> # Convert to degrees if needed
            >>> sun_ra_deg = np.degrees(sun_ra)
        """

    @property
    def moon_ra_dec_rad(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Moon in radians.

        Convenient property that extracts RA/Dec from the moon SkyCoord and combines
        them into a single Nx2 NumPy array for efficient numerical operations.

        Returns:
            Nx2 NumPy array where:
                - Column 0: Right Ascension in radians [0, 2π)
                - Column 1: Declination in radians [-π/2, π/2]
                - N is the number of timestamps in the ephemeris

        Note:
            This property is cached for performance. The coordinates are in the
            GCRS (Geocentric Celestial Reference System) frame relative to the
            spacecraft position.

        Example:
            >>> eph = TLEEphemeris(...)
            >>> moon_coords = eph.moon_ra_dec_rad
            >>> moon_ra = moon_coords[:, 0]   # All RA values in radians
            >>> moon_dec = moon_coords[:, 1]  # All Dec values in radians
        """

    @property
    def earth_ra_dec_rad(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Earth in radians.

        Convenient property that extracts RA/Dec from the earth SkyCoord and combines
        them into a single Nx2 NumPy array for efficient numerical operations.

        Returns:
            Nx2 NumPy array where:
                - Column 0: Right Ascension in radians [0, 2π)
                - Column 1: Declination in radians [-π/2, π/2]
                - N is the number of timestamps in the ephemeris

        Note:
            This property is cached for performance. The coordinates are in the
            GCRS (Geocentric Celestial Reference System) frame and represent
            Earth's position relative to the spacecraft.

        Example:
            >>> eph = TLEEphemeris(...)
            >>> earth_coords = eph.earth_ra_dec_rad
            >>> earth_ra = earth_coords[:, 0]   # All RA values in radians
            >>> earth_dec = earth_coords[:, 1]  # All Dec values in radians
        """

    @property
    def sun_ra_deg(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Sun in degrees. Extracts column 0 from sun_ra_dec_deg."""

    @property
    def sun_dec_deg(self) -> npt.NDArray[np.float64]:
        """Declination of the Sun in degrees. Extracts column 1 from sun_ra_dec_deg."""

    @property
    def moon_ra_deg(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Moon in degrees. Extracts column 0 from moon_ra_dec_deg."""

    @property
    def moon_dec_deg(self) -> npt.NDArray[np.float64]:
        """Declination of the Moon in degrees. Extracts column 1 from moon_ra_dec_deg."""

    @property
    def earth_ra_deg(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Earth in degrees. Extracts column 0 from earth_ra_dec_deg."""

    @property
    def earth_dec_deg(self) -> npt.NDArray[np.float64]:
        """Declination of the Earth in degrees. Extracts column 1 from earth_ra_dec_deg."""

    @property
    def sun_ra_rad(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Sun in radians. Extracts column 0 from sun_ra_dec_rad."""

    @property
    def sun_dec_rad(self) -> npt.NDArray[np.float64]:
        """Declination of the Sun in radians. Extracts column 1 from sun_ra_dec_rad."""

    @property
    def moon_ra_rad(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Moon in radians. Extracts column 0 from moon_ra_dec_rad."""

    @property
    def moon_dec_rad(self) -> npt.NDArray[np.float64]:
        """Declination of the Moon in radians. Extracts column 1 from moon_ra_dec_rad."""

    @property
    def earth_ra_rad(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Earth in radians. Extracts column 0 from earth_ra_dec_rad."""

    @property
    def earth_dec_rad(self) -> npt.NDArray[np.float64]:
        """Declination of the Earth in radians. Extracts column 1 from earth_ra_dec_rad."""

    @overload
    def get_body_pv(
        self,
        body: list[str] | tuple[str, ...],
        spice_kernel: str | None = ...,
        use_horizons: bool = ...,
        *,
        times: datetime
        | Iterable[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = ...,
        apparent: bool = ...,
    ) -> dict[str, PositionVelocityData]: ...
    @overload
    def get_body_pv(
        self,
        body: str,
        spice_kernel: str | None = ...,
        use_horizons: bool = ...,
        *,
        times: datetime
        | Iterable[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = ...,
        apparent: bool = ...,
    ) -> PositionVelocityData:
        """
        Get position and velocity of a celestial body relative to the observer.

        Args:
            body: Body name or NAIF ID (e.g., 'sun', 'moon', 'earth', '499'),
                or a list or tuple of them. Several bodies are worked out
                from one sampling of the ephemeris, and each result is what
                asking for that body alone returns.
            spice_kernel: Optional path to SPICE kernel
            use_horizons: Geometric queries only: fall back to the JPL
                Horizons API when SPICE fails.
            times: Time(s) to evaluate at instead of the ephemeris grid: a
                datetime, an iterable of datetimes or a one-dimensional
                ``datetime64`` array (read as UTC). Times between grid points
                interpolate the observer as ``gcrs_pv_at`` does; rows follow
                input order.
            apparent: Return the body as it is seen: reception light time,
                solar light deflection and the aberration of the observer's
                barycentric velocity. The directions are those constraints
                use with ``apparent=True``.

        Returns:
            Position (km) and velocity (km/s) in GCRS axes, centred on the
            observer; ``ra_deg``, ``dec_deg`` and ``distance`` give the same
            position as angles and a length. For a list or tuple of bodies, a
            dict of these keyed by the names as they were given.

            With ``apparent=False`` they are geometric. With ``times`` given,
            the Sun, Moon and Earth come from the states the ephemeris holds,
            so the Sun's position is ``sun_pv_at(t).position -
            gcrs_pv_at(t).position``.

            With ``times`` or ``apparent=True``, and no ``spice_kernel``, the
            Sun and Moon are the states computed when the ephemeris was
            built, as for constraints. If no planetary kernel was loaded then
            they are analytic, and stay so after one is loaded: a
            ``UserWarning`` reports it. Rebuild the ephemeris, or pass
            ``spice_kernel``, to read the kernel.

            With ``apparent=True`` the position points where the body's light
            arrives from and its length is the light-time distance: from the
            observer at the requested time to the body where it was when the
            light left it. The velocity is the rate of change of that apparent
            position, which is not the geometric velocity: the aberration
            shift turns with the observer's velocity (several km/s for the Sun
            seen from low orbit). It is a finite difference over half a second
            and takes the observer's acceleration from the interpolated
            ephemeris. Where the stored velocities are the derivative of the
            stored positions, that gives about 2 m/s for the Sun and 2 cm/s
            for the Moon and Earth on a one-minute step in low orbit, less on
            a finer step and more for a more distant body. SGP4 velocities
            are not that derivative, so a ``TLEEphemeris`` does worse and a
            finer step does not help: see the TLE ephemeris guide. It is NaN
            if the ephemeris spans less than a second.

        Raises:
            ValueError: If a time is outside the ephemeris span, the body is
                unknown, or ``apparent=True`` and no planetary kernel covers
                the times.
        """

    def get_body(
        self,
        body: str,
        spice_kernel: str | None = ...,
        use_horizons: bool = ...,
        *,
        apparent: bool = ...,
    ) -> Any:  # Returns astropy.coordinates.SkyCoord
        """
        Get SkyCoord for a celestial body.

        Args:
            body: Name of the body (e.g., 'sun', 'moon', 'earth')
            spice_kernel: Optional path to SPICE kernel
            use_horizons: Geometric queries only: fall back to JPL Horizons.
            apparent: Apply reception light time, solar deflection and observer
                aberration using SPICE. Returns positions without differentials.
                Default False preserves geometric positions.

        Returns:
            astropy.coordinates.SkyCoord object
        """

    def index(self, time: datetime) -> int:
        """
        Find the index of the closest timestamp to the given datetime.

        Returns the index in the ephemeris timestamp array that is closest to the provided time.
        This can be used to index into any of the ephemeris arrays (positions, velocities, etc.)

        Args:
            time: Python datetime object to find the closest match for

        Returns:
            Index of the closest timestamp

        Raises:
            ValueError: If no timestamps are available in the ephemeris

        Example:
            >>> from datetime import datetime
            >>> eph = TLEEphemeris(...)
            >>> target_time = datetime(2024, 1, 15, 12, 0, 0)
            >>> idx = eph.index(target_time)
            >>> position = eph.gcrs_pv.position[idx]
        """

    def moon_illumination(self, time_indices: list[int] | None = None) -> list[float]:
        """
        Calculate Moon illumination fraction for all ephemeris times.

        Returns the fraction of the Moon's illuminated surface as seen from the
        spacecraft observer (0.0 = new moon, 1.0 = full moon).

        Args:
            time_indices: Optional indices into ephemeris times (default: all times)

        Returns:
            List of Moon illumination fractions
        """

    @property
    def obsgeoloc(
        self,
    ) -> npt.NDArray[np.float64]:  # Returns NumPy array or None if unavailable
        """
        Observer geocentric location (GCRS position).

        Returns position in km, compatible with astropy's GCRS frame obsgeoloc parameter.
        """

    @property
    def obsgeovel(self) -> npt.NDArray[np.float64]:  # Returns astropy quantity array
        """Observer geocentric velocity (alias for GCRS velocity)"""

    def radec_to_altaz(
        self,
        ra_deg: float,
        dec_deg: float,
        time_indices: list[int] | None = None,
    ) -> npt.NDArray[np.float64]:
        """Topocentric altitude/azimuth for given RA/Dec (deg) at selected times."""

    def calculate_airmass(
        self,
        ra_deg: float,
        dec_deg: float,
        time_indices: list[int] | None = None,
    ) -> list[float]:
        """Calculate airmass for given RA/Dec (deg) at selected times.

        Returns airmass values (1.0 at zenith, ~2.0 at 30° altitude, infinity below horizon).
        Accounts for observer height using atmospheric scale height correction.
        """

class SPICEEphemeris(Ephemeris):
    """Ephemeris calculator using SPICE kernels"""

    def __init__(
        self,
        spk_path: str,
        naif_id: int,
        begin: datetime,
        end: datetime,
        step_size: int = 60,
        center_id: int = 399,
        *,
        polar_motion: bool = False,
    ) -> None:
        """
        Initialize SPICE ephemeris for a celestial body.

        Args:
            spk_path: Path to SPICE SPK kernel file
            naif_id: NAIF ID of the target body
            begin: Start time (naive datetime treated as UTC)
            end: End time (naive datetime treated as UTC)
            step_size: Time step in seconds (default: 60)
            center_id: NAIF ID of the observer/center (default: 399 = Earth)
            polar_motion: Whether to apply polar motion correction (default: False)
        """

    @property
    def spk_path(self) -> str:
        """Path to SPICE SPK kernel file"""

    @property
    def naif_id(self) -> int:
        """NAIF ID of the target body"""

    @property
    def center_id(self) -> int:
        """NAIF ID of the observer/center body"""

    @property
    def begin(self) -> datetime:
        """Start time of the ephemeris"""

    @property
    def end(self) -> datetime:
        """End time of the ephemeris"""

    @property
    def step_size(self) -> int:
        """Time step in seconds"""

    @property
    def polar_motion(self) -> bool:
        """Whether polar motion correction is applied"""

    @property
    def gcrs_pv(self) -> PositionVelocityData:
        """Position and velocity data in GCRS frame"""

    @property
    def itrs_pv(self) -> PositionVelocityData:
        """Position and velocity data in ITRS (Earth-fixed) frame"""

    @property
    def itrs(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord object in ITRS frame"""

    @property
    def gcrs(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord object in GCRS frame"""

    @property
    def earth(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord object for Earth position relative to body"""

    @property
    def latitude(self) -> Any:  # Returns astropy.units.Quantity
        """Geodetic latitude as an astropy Quantity array (degrees), one per timestamp"""

    @property
    def latitude_deg(self) -> npt.NDArray[np.float64]:
        """Geodetic latitude in degrees as a raw NumPy array (one per timestamp)"""

    @property
    def latitude_rad(self) -> npt.NDArray[np.float64]:
        """Geodetic latitude in radians as a raw NumPy array (one per timestamp)"""

    @property
    def longitude(self) -> Any:  # Returns astropy.units.Quantity
        """Geodetic longitude as an astropy Quantity array (degrees), one per timestamp"""

    @property
    def longitude_deg(self) -> npt.NDArray[np.float64]:
        """Geodetic longitude in degrees as a raw NumPy array (one per timestamp)"""

    @property
    def longitude_rad(self) -> npt.NDArray[np.float64]:
        """Geodetic longitude in radians as a raw NumPy array (one per timestamp)"""

    @property
    def height(self) -> Any:  # Returns astropy.units.Quantity
        """Height above the WGS84 ellipsoid as an astropy Quantity array (meters), one per timestamp"""

    @property
    def height_m(self) -> npt.NDArray[np.float64]:
        """Height above the WGS84 ellipsoid as a raw NumPy array in meters (one per timestamp)"""

    @property
    def height_km(self) -> npt.NDArray[np.float64]:
        """Height above the WGS84 ellipsoid as a raw NumPy array in kilometers (one per timestamp)"""

    @property
    def sun(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord object for Sun position relative to body"""

    @property
    def moon(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord object for Moon position relative to body"""

    @property
    def timestamp(self) -> npt.NDArray[np.datetime64]:
        """
        Array of timestamps for the ephemeris.

        Returns a NumPy array of datetime objects (not a list) for efficient indexing.
        This property is cached for performance - repeated access is ~90x faster.
        """

    @property
    def sun_pv(self) -> PositionVelocityData:
        """Sun position and velocity in GCRS frame"""

    @property
    def moon_pv(self) -> PositionVelocityData:
        """Moon position and velocity in GCRS frame"""

    def gcrs_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData:
        """Observer position/velocity in GCRS (km, km/s) at arbitrary time(s).

        Times on the ephemeris grid return the ``gcrs_pv`` rows unchanged;
        times between grid points use the same cubic Hermite interpolation
        (position + velocity over the bracketing pair) as constraint
        evaluation with ``times=``. Rows follow input order; unsorted and
        duplicate times are allowed.

        Raises:
            ValueError: If any time is outside the ephemeris span.
        """

    def itrs_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData:
        """Observer position/velocity in ITRS (km, km/s) at arbitrary time(s); see ``gcrs_pv_at``."""

    def sun_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData:
        """Sun position/velocity in GCRS (km, km/s) at arbitrary time(s), interpolated from ``sun_pv``; see ``gcrs_pv_at``."""

    def moon_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData:
        """Moon position/velocity in GCRS (km, km/s) at arbitrary time(s), interpolated from ``moon_pv``; see ``gcrs_pv_at``."""

    def apparent_target_at(
        self,
        ras: float | Sequence[float] | npt.NDArray[np.float64],
        decs: float | Sequence[float] | npt.NDArray[np.float64],
        times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time,
        *,
        epoch: float | None = None,
        pm_ra_cosdec_mas_yr: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
        pm_dec_mas_yr: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        parallax_mas: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        radial_velocity_km_s: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
    ) -> npt.NDArray[np.float64]:
        """Directions in which catalogue targets are seen at arbitrary time(s).

        Applies the correction constraints apply to targets with
        ``apparent=True``: solar light deflection, then the aberration of the
        observer's barycentric velocity. The angle between a row of the result
        and ``get_body_pv(body, times=times, apparent=True).position`` is the
        angle a constraint reports for that body with ``apparent=True``.

        ``ras``, ``decs`` and ``times`` are paired row by row; any of them may
        be a single value used for every row.

        With ``epoch`` the targets are catalogue entries at that epoch: they
        are first moved to each time and displaced by parallax as
        ``astrometric_target_at`` does, then corrected.

        Args:
            ras: Catalogue (ICRS) right ascension(s) in degrees: a value or
                a one-dimensional sequence.
            decs: Catalogue (ICRS) declination(s) in degrees, from -90 to 90:
                a value or a one-dimensional sequence.
            times: A datetime, an iterable of datetimes or a one-dimensional
                ``datetime64`` array (read as UTC).
            epoch: Julian epoch (TT) of the catalogue positions, such as
                ``2016.0``. Required when any of the following is given.
            pm_ra_cosdec_mas_yr: Proper motion in right ascension, including
                the ``cos(dec)`` factor, in mas/yr; see
                ``astrometric_target_at``.
            pm_dec_mas_yr: Proper motion in declination in mas/yr.
            parallax_mas: Parallax in mas.
            radial_velocity_km_s: Radial velocity in km/s.

        Returns:
            ``(N, 3)`` array of unit vectors, GCRS axes, rows in input order.

        Raises:
            ValueError: If a time is outside the ephemeris span, the lengths do
                not match, an argument has more than one dimension, a
                coordinate is not finite or a declination is outside -90 to
                90, a motion is given without ``epoch``, SOFA rejects the
                velocity or fails to converge, or no planetary kernel
                covers the times.
        """

    def astrometric_target_at(
        self,
        ras: float | Sequence[float] | npt.NDArray[np.float64],
        decs: float | Sequence[float] | npt.NDArray[np.float64],
        times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time,
        *,
        epoch: float,
        pm_ra_cosdec_mas_yr: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
        pm_dec_mas_yr: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        parallax_mas: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        radial_velocity_km_s: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Where catalogue stars are at arbitrary time(s), before light bending and aberration.

        Moves each catalogue position from ``epoch`` to the time along a
        straight line at constant velocity (proper motion, and with a parallax
        the perspective effect of the radial velocity), then displaces it by
        the parallax for the observer's barycentric position at that time. The
        result is the ICRS direction from the observer to the star: pass it to
        constraint evaluation with ``apparent=True``, or to
        ``apparent_target_at``, to add light deflection and aberration.

        ``ras``, ``decs``, ``times`` and the motions are paired row by row; any
        of them may be a single value used for every row. A motion left as
        ``None`` is zero. A star with no (or a non-positive) parallax gets no
        parallax displacement and its radial velocity has no effect.

        Args:
            ras: Catalogue (ICRS) right ascension(s) at ``epoch`` in degrees:
                a value or a one-dimensional sequence.
            decs: Catalogue (ICRS) declination(s) at ``epoch`` in degrees,
                from -90 to 90: a value or a one-dimensional sequence.
            times: A datetime, an iterable of datetimes or a one-dimensional
                ``datetime64`` array (read as UTC).
            epoch: Julian epoch (TT) of the catalogue positions, such as
                ``2016.0``.
            pm_ra_cosdec_mas_yr: Proper motion in right ascension, including
                the ``cos(dec)`` factor, in mas/yr.
            pm_dec_mas_yr: Proper motion in declination in mas/yr.
            parallax_mas: Parallax in mas.
            radial_velocity_km_s: Radial velocity in km/s, positive receding.

        Returns:
            ``(ra, dec)``: two ``(N,)`` arrays in degrees (ICRS), rows in
            input order; right ascension in [0, 360).

        Raises:
            ValueError: If a time is outside the ephemeris span, the lengths do
                not match, an argument has more than one dimension, a value is
                not finite, a declination is outside -90 to 90, SOFA rejects
                the velocity or fails to converge, or a parallax is given
                and no planetary kernel covers the times.
        """

    @property
    def obsgeoloc(self) -> npt.NDArray[np.float64]:
        """
        Observer geocentric location (GCRS position).

        Returns position in km, compatible with astropy's GCRS frame obsgeoloc parameter.
        Shape: (N, 3) where N is the number of timestamps.
        """

    @property
    def obsgeovel(self) -> npt.NDArray[np.float64]:
        """
        Observer geocentric velocity (GCRS velocity).

        Returns velocity in km/s, compatible with astropy's GCRS frame obsgeovel parameter.
        Shape: (N, 3) where N is the number of timestamps.
        """

    def radec_to_altaz(
        self,
        ra_deg: float,
        dec_deg: float,
        time_indices: list[int] | None = None,
    ) -> npt.NDArray[np.float64]:
        """Topocentric altitude/azimuth for given RA/Dec (deg) at selected times."""

    def calculate_airmass(
        self,
        ra_deg: float,
        dec_deg: float,
        time_indices: list[int] | None = None,
    ) -> list[float]:
        """Calculate airmass for given RA/Dec (deg) at selected times.

        Returns airmass values (1.0 at zenith, ~2.0 at 30° altitude, infinity below horizon).
        Accounts for observer height using atmospheric scale height correction.
        """

    @property
    def sun_radius(self) -> Any:  # Returns astropy.units.Quantity
        """
        Angular radius of the Sun with astropy units (degrees).

        Returns an astropy Quantity with units of degrees.
        This property is cached for performance.
        """

    @property
    def sun_radius_deg(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Sun as seen from the observer (in degrees).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.
        """

    @property
    def moon_radius(self) -> Any:  # Returns astropy.units.Quantity
        """
        Angular radius of the Moon with astropy units (degrees).

        Returns an astropy Quantity with units of degrees.
        This property is cached for performance.
        """

    @property
    def moon_radius_deg(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Moon as seen from the observer (in degrees).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.
        """

    @property
    def earth_radius(self) -> Any:  # Returns astropy.units.Quantity
        """
        Angular radius of the Earth with astropy units (degrees).

        Returns an astropy Quantity with units of degrees.
        This property is cached for performance.
        """

    @property
    def earth_radius_deg(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Earth as seen from the observer (in degrees).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.
        """

    @property
    def sun_radius_rad(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Sun as seen from the observer (in radians).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.
        """

    @property
    def moon_radius_rad(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Moon as seen from the observer (in radians).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.
        """

    @property
    def earth_radius_rad(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Earth as seen from the observer (in radians).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.
        """

    @property
    def sun_ra_dec_deg(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Sun in degrees.

        Returns an Nx2 NumPy array where column 0 is RA and column 1 is Dec.
        This property is cached for performance.
        """

    @property
    def moon_ra_dec_deg(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Moon in degrees.

        Returns an Nx2 NumPy array where column 0 is RA and column 1 is Dec.
        This property is cached for performance.
        """

    @property
    def earth_ra_dec_deg(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Earth in degrees.

        Returns an Nx2 NumPy array where column 0 is RA and column 1 is Dec.
        This property is cached for performance.
        """

    @property
    def sun_ra_dec_rad(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Sun in radians.

        Returns an Nx2 NumPy array where column 0 is RA and column 1 is Dec.
        This property is cached for performance.
        """

    @property
    def moon_ra_dec_rad(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Moon in radians.

        Returns an Nx2 NumPy array where column 0 is RA and column 1 is Dec.
        This property is cached for performance.
        """

    @property
    def earth_ra_dec_rad(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Earth in radians.

        Returns an Nx2 NumPy array where column 0 is RA and column 1 is Dec.
        This property is cached for performance.
        """

    @property
    def sun_ra_deg(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Sun in degrees. Extracts column 0 from sun_ra_dec_deg."""

    @property
    def sun_dec_deg(self) -> npt.NDArray[np.float64]:
        """Declination of the Sun in degrees. Extracts column 1 from sun_ra_dec_deg."""

    @property
    def moon_ra_deg(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Moon in degrees. Extracts column 0 from moon_ra_dec_deg."""

    @property
    def moon_dec_deg(self) -> npt.NDArray[np.float64]:
        """Declination of the Moon in degrees. Extracts column 1 from moon_ra_dec_deg."""

    @property
    def earth_ra_deg(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Earth in degrees. Extracts column 0 from earth_ra_dec_deg."""

    @property
    def earth_dec_deg(self) -> npt.NDArray[np.float64]:
        """Declination of the Earth in degrees. Extracts column 1 from earth_ra_dec_deg."""

    @property
    def sun_ra_rad(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Sun in radians. Extracts column 0 from sun_ra_dec_rad."""

    @property
    def sun_dec_rad(self) -> npt.NDArray[np.float64]:
        """Declination of the Sun in radians. Extracts column 1 from sun_ra_dec_rad."""

    @property
    def moon_ra_rad(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Moon in radians. Extracts column 0 from moon_ra_dec_rad."""

    @property
    def moon_dec_rad(self) -> npt.NDArray[np.float64]:
        """Declination of the Moon in radians. Extracts column 1 from moon_ra_dec_rad."""

    @property
    def earth_ra_rad(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Earth in radians. Extracts column 0 from earth_ra_dec_rad."""

    @property
    def earth_dec_rad(self) -> npt.NDArray[np.float64]:
        """Declination of the Earth in radians. Extracts column 1 from earth_ra_dec_rad."""

    def index(self, time: datetime) -> int:
        """
        Find the index of the closest timestamp to the given datetime.

        Returns the index in the ephemeris timestamp array that is closest to the provided time.
        This can be used to index into any of the ephemeris arrays (positions, velocities, etc.)

        Args:
            time: Python datetime object to find the closest match for

        Returns:
            Index of the closest timestamp

        Raises:
            ValueError: If no timestamps are available in the ephemeris

        Example:
            >>> from datetime import datetime
            >>> eph = SPICEEphemeris(...)
            >>> target_time = datetime(2024, 1, 15, 12, 0, 0)
            >>> idx = eph.index(target_time)
            >>> position = eph.gcrs_pv.position[idx]
        """

    def moon_illumination(self, time_indices: list[int] | None = None) -> list[float]:
        """
        Calculate Moon illumination fraction for all ephemeris times.

        Returns the fraction of the Moon's illuminated surface as seen from the
        spacecraft observer (0.0 = new moon, 1.0 = full moon).

        Args:
            time_indices: Optional indices into ephemeris times (default: all times)

        Returns:
            List of Moon illumination fractions
        """

    @overload
    def get_body_pv(
        self,
        body: list[str] | tuple[str, ...],
        spice_kernel: str | None = ...,
        use_horizons: bool = ...,
        *,
        times: datetime
        | Iterable[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = ...,
        apparent: bool = ...,
    ) -> dict[str, PositionVelocityData]: ...
    @overload
    def get_body_pv(
        self,
        body: str,
        spice_kernel: str | None = ...,
        use_horizons: bool = ...,
        *,
        times: datetime
        | Iterable[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = ...,
        apparent: bool = ...,
    ) -> PositionVelocityData:
        """
        Get position and velocity of a celestial body relative to the observer.

        Args:
            body: Body name or NAIF ID (e.g., 'sun', 'moon', 'earth', '499'),
                or a list or tuple of them. Several bodies are worked out
                from one sampling of the ephemeris, and each result is what
                asking for that body alone returns.
            spice_kernel: Optional path to SPICE kernel
            use_horizons: Geometric queries only: fall back to the JPL
                Horizons API when SPICE fails.
            times: Time(s) to evaluate at instead of the ephemeris grid: a
                datetime, an iterable of datetimes or a one-dimensional
                ``datetime64`` array (read as UTC). Times between grid points
                interpolate the observer as ``gcrs_pv_at`` does; rows follow
                input order.
            apparent: Return the body as it is seen: reception light time,
                solar light deflection and the aberration of the observer's
                barycentric velocity. The directions are those constraints
                use with ``apparent=True``.

        Returns:
            Position (km) and velocity (km/s) in GCRS axes, centred on the
            observer; ``ra_deg``, ``dec_deg`` and ``distance`` give the same
            position as angles and a length. For a list or tuple of bodies, a
            dict of these keyed by the names as they were given.

            With ``apparent=False`` they are geometric. With ``times`` given,
            the Sun, Moon and Earth come from the states the ephemeris holds,
            so the Sun's position is ``sun_pv_at(t).position -
            gcrs_pv_at(t).position``.

            With ``times`` or ``apparent=True``, and no ``spice_kernel``, the
            Sun and Moon are the states computed when the ephemeris was
            built, as for constraints. If no planetary kernel was loaded then
            they are analytic, and stay so after one is loaded: a
            ``UserWarning`` reports it. Rebuild the ephemeris, or pass
            ``spice_kernel``, to read the kernel.

            With ``apparent=True`` the position points where the body's light
            arrives from and its length is the light-time distance: from the
            observer at the requested time to the body where it was when the
            light left it. The velocity is the rate of change of that apparent
            position, which is not the geometric velocity: the aberration
            shift turns with the observer's velocity (several km/s for the Sun
            seen from low orbit). It is a finite difference over half a second
            and takes the observer's acceleration from the interpolated
            ephemeris. Where the stored velocities are the derivative of the
            stored positions, that gives about 2 m/s for the Sun and 2 cm/s
            for the Moon and Earth on a one-minute step in low orbit, less on
            a finer step and more for a more distant body. SGP4 velocities
            are not that derivative, so a ``TLEEphemeris`` does worse and a
            finer step does not help: see the TLE ephemeris guide. It is NaN
            if the ephemeris spans less than a second.

        Raises:
            ValueError: If a time is outside the ephemeris span, the body is
                unknown, or ``apparent=True`` and no planetary kernel covers
                the times.
        """

    def get_body(
        self,
        body: str,
        spice_kernel: str | None = ...,
        use_horizons: bool = ...,
        *,
        apparent: bool = ...,
    ) -> Any:  # Returns astropy.coordinates.SkyCoord
        """
        Get SkyCoord for a celestial body.

        Args:
            body: Name of the body (e.g., 'sun', 'moon', 'earth')
            spice_kernel: Optional path to SPICE kernel
            use_horizons: Geometric queries only: fall back to JPL Horizons.
            apparent: Apply reception light time, solar deflection and observer
                aberration using SPICE. Returns positions without differentials.
                Default False preserves geometric positions.

        Returns:
            astropy.coordinates.SkyCoord object
        """

class OEMEphemeris(Ephemeris):
    """
    Ephemeris calculator using CCSDS Orbit Ephemeris Messages (OEM).

    The OEM file must specify a reference frame that is compatible with GCRS
    (Geocentric Celestial Reference System). Compatible frames include:
    - J2000 / EME2000 (Earth Mean Equator and Equinox of J2000.0)
    - GCRF (Geocentric Celestial Reference Frame)
    - ICRF (International Celestial Reference Frame)

    OEM files using Earth-fixed frames (e.g., ITRF) or other incompatible frames
    will be rejected with a ValueError.
    """

    def __init__(
        self,
        oem_path: str,
        begin: datetime,
        end: datetime,
        step_size: int = 60,
        *,
        polar_motion: bool = False,
    ) -> None:
        """
        Initialize CCSDS OEM ephemeris from an OEM file.

        Args:
            oem_path: Path to CCSDS OEM file
            begin: Start time (naive datetime treated as UTC)
            end: End time (naive datetime treated as UTC)
            step_size: Time step in seconds (default: 60)
            polar_motion: Whether to apply polar motion correction (default: False)

        Raises:
            ValueError: If OEM file cannot be parsed, time range exceeds available data,
                       reference frame is missing, or reference frame is incompatible with GCRS
        """

    @property
    def oem_path(self) -> str:
        """Path to the CCSDS OEM file"""

    @property
    def begin(self) -> datetime:
        """Start time of ephemeris"""

    @property
    def end(self) -> datetime:
        """End time of ephemeris"""

    @property
    def step_size(self) -> int:
        """Time step in seconds"""

    @property
    def polar_motion(self) -> bool:
        """Whether polar motion correction is applied"""

    @property
    def gcrs_pv(self) -> PositionVelocityData:
        """Position and velocity data in GCRS frame (interpolated)"""

    @property
    def itrs_pv(self) -> PositionVelocityData:
        """Position and velocity data in ITRS (Earth-fixed) frame"""

    @property
    def itrs(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord object in ITRS frame"""

    @property
    def gcrs(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord object in GCRS frame"""

    @property
    def earth(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord object for Earth position relative to spacecraft"""

    @property
    def latitude(self) -> Any:  # Returns astropy.units.Quantity
        """Geodetic latitude as an astropy Quantity array (degrees), one per timestamp"""

    @property
    def latitude_deg(self) -> npt.NDArray[np.float64]:
        """Geodetic latitude in degrees as a raw NumPy array (one per timestamp)"""

    @property
    def latitude_rad(self) -> npt.NDArray[np.float64]:
        """Geodetic latitude in radians as a raw NumPy array (one per timestamp)"""

    @property
    def longitude(self) -> Any:  # Returns astropy.units.Quantity
        """Geodetic longitude as an astropy Quantity array (degrees), one per timestamp"""

    @property
    def longitude_deg(self) -> npt.NDArray[np.float64]:
        """Geodetic longitude in degrees as a raw NumPy array (one per timestamp)"""

    @property
    def longitude_rad(self) -> npt.NDArray[np.float64]:
        """Geodetic longitude in radians as a raw NumPy array (one per timestamp)"""

    @property
    def height(self) -> Any:  # Returns astropy.units.Quantity
        """Height above the WGS84 ellipsoid as an astropy Quantity array (meters), one per timestamp"""

    @property
    def height_m(self) -> npt.NDArray[np.float64]:
        """Height above the WGS84 ellipsoid as a raw NumPy array in meters (one per timestamp)"""

    @property
    def height_km(self) -> npt.NDArray[np.float64]:
        """Height above the WGS84 ellipsoid as a raw NumPy array in kilometers (one per timestamp)"""

    @property
    def sun(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord object for Sun position relative to spacecraft"""

    @property
    def moon(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord object for Moon position relative to spacecraft"""

    @property
    def timestamp(self) -> npt.NDArray[np.datetime64]:
        """
        Array of timestamps for the ephemeris.

        Returns a NumPy array of datetime objects (not a list) for efficient indexing.
        This property is cached for performance - repeated access is ~90x faster.
        """

    @property
    def oem_pv(self) -> PositionVelocityData:
        """
        Raw OEM position and velocity data without interpolation.

        Returns the original state vectors from the OEM file.
        """

    @property
    def oem_timestamp(self) -> list[datetime]:
        """
        Raw OEM timestamps without interpolation.

        Returns the original timestamps from the OEM file as UTC datetime objects.
        """

    @property
    def sun_pv(self) -> PositionVelocityData:
        """Sun position and velocity in GCRS frame"""

    @property
    def moon_pv(self) -> PositionVelocityData:
        """Moon position and velocity in GCRS frame"""

    def gcrs_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData:
        """Observer position/velocity in GCRS (km, km/s) at arbitrary time(s).

        Times on the ephemeris grid return the ``gcrs_pv`` rows unchanged;
        times between grid points use the same cubic Hermite interpolation
        (position + velocity over the bracketing pair) as constraint
        evaluation with ``times=``. Rows follow input order; unsorted and
        duplicate times are allowed.

        Raises:
            ValueError: If any time is outside the ephemeris span.
        """

    def itrs_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData:
        """Observer position/velocity in ITRS (km, km/s) at arbitrary time(s); see ``gcrs_pv_at``."""

    def sun_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData:
        """Sun position/velocity in GCRS (km, km/s) at arbitrary time(s), interpolated from ``sun_pv``; see ``gcrs_pv_at``."""

    def moon_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData:
        """Moon position/velocity in GCRS (km, km/s) at arbitrary time(s), interpolated from ``moon_pv``; see ``gcrs_pv_at``."""

    def apparent_target_at(
        self,
        ras: float | Sequence[float] | npt.NDArray[np.float64],
        decs: float | Sequence[float] | npt.NDArray[np.float64],
        times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time,
        *,
        epoch: float | None = None,
        pm_ra_cosdec_mas_yr: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
        pm_dec_mas_yr: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        parallax_mas: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        radial_velocity_km_s: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
    ) -> npt.NDArray[np.float64]:
        """Directions in which catalogue targets are seen at arbitrary time(s).

        Applies the correction constraints apply to targets with
        ``apparent=True``: solar light deflection, then the aberration of the
        observer's barycentric velocity. The angle between a row of the result
        and ``get_body_pv(body, times=times, apparent=True).position`` is the
        angle a constraint reports for that body with ``apparent=True``.

        ``ras``, ``decs`` and ``times`` are paired row by row; any of them may
        be a single value used for every row.

        With ``epoch`` the targets are catalogue entries at that epoch: they
        are first moved to each time and displaced by parallax as
        ``astrometric_target_at`` does, then corrected.

        Args:
            ras: Catalogue (ICRS) right ascension(s) in degrees: a value or
                a one-dimensional sequence.
            decs: Catalogue (ICRS) declination(s) in degrees, from -90 to 90:
                a value or a one-dimensional sequence.
            times: A datetime, an iterable of datetimes or a one-dimensional
                ``datetime64`` array (read as UTC).
            epoch: Julian epoch (TT) of the catalogue positions, such as
                ``2016.0``. Required when any of the following is given.
            pm_ra_cosdec_mas_yr: Proper motion in right ascension, including
                the ``cos(dec)`` factor, in mas/yr; see
                ``astrometric_target_at``.
            pm_dec_mas_yr: Proper motion in declination in mas/yr.
            parallax_mas: Parallax in mas.
            radial_velocity_km_s: Radial velocity in km/s.

        Returns:
            ``(N, 3)`` array of unit vectors, GCRS axes, rows in input order.

        Raises:
            ValueError: If a time is outside the ephemeris span, the lengths do
                not match, an argument has more than one dimension, a
                coordinate is not finite or a declination is outside -90 to
                90, a motion is given without ``epoch``, SOFA rejects the
                velocity or fails to converge, or no planetary kernel
                covers the times.
        """

    def astrometric_target_at(
        self,
        ras: float | Sequence[float] | npt.NDArray[np.float64],
        decs: float | Sequence[float] | npt.NDArray[np.float64],
        times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time,
        *,
        epoch: float,
        pm_ra_cosdec_mas_yr: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
        pm_dec_mas_yr: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        parallax_mas: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        radial_velocity_km_s: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Where catalogue stars are at arbitrary time(s), before light bending and aberration.

        Moves each catalogue position from ``epoch`` to the time along a
        straight line at constant velocity (proper motion, and with a parallax
        the perspective effect of the radial velocity), then displaces it by
        the parallax for the observer's barycentric position at that time. The
        result is the ICRS direction from the observer to the star: pass it to
        constraint evaluation with ``apparent=True``, or to
        ``apparent_target_at``, to add light deflection and aberration.

        ``ras``, ``decs``, ``times`` and the motions are paired row by row; any
        of them may be a single value used for every row. A motion left as
        ``None`` is zero. A star with no (or a non-positive) parallax gets no
        parallax displacement and its radial velocity has no effect.

        Args:
            ras: Catalogue (ICRS) right ascension(s) at ``epoch`` in degrees:
                a value or a one-dimensional sequence.
            decs: Catalogue (ICRS) declination(s) at ``epoch`` in degrees,
                from -90 to 90: a value or a one-dimensional sequence.
            times: A datetime, an iterable of datetimes or a one-dimensional
                ``datetime64`` array (read as UTC).
            epoch: Julian epoch (TT) of the catalogue positions, such as
                ``2016.0``.
            pm_ra_cosdec_mas_yr: Proper motion in right ascension, including
                the ``cos(dec)`` factor, in mas/yr.
            pm_dec_mas_yr: Proper motion in declination in mas/yr.
            parallax_mas: Parallax in mas.
            radial_velocity_km_s: Radial velocity in km/s, positive receding.

        Returns:
            ``(ra, dec)``: two ``(N,)`` arrays in degrees (ICRS), rows in
            input order; right ascension in [0, 360).

        Raises:
            ValueError: If a time is outside the ephemeris span, the lengths do
                not match, an argument has more than one dimension, a value is
                not finite, a declination is outside -90 to 90, SOFA rejects
                the velocity or fails to converge, or a parallax is given
                and no planetary kernel covers the times.
        """

    @property
    def obsgeoloc(self) -> npt.NDArray[np.float64]:
        """
        Observer geocentric location (GCRS position).

        Returns position in km, compatible with astropy's GCRS frame obsgeoloc parameter.
        Shape: (N, 3) where N is the number of timestamps.
        """

    @property
    def obsgeovel(self) -> npt.NDArray[np.float64]:
        """
        Observer geocentric velocity (GCRS velocity).

        Returns velocity in km/s, compatible with astropy's GCRS frame obsgeovel parameter.
        Shape: (N, 3) where N is the number of timestamps.
        """

    def radec_to_altaz(
        self,
        ra_deg: float,
        dec_deg: float,
        time_indices: list[int] | None = None,
    ) -> npt.NDArray[np.float64]:
        """Topocentric altitude/azimuth for given RA/Dec (deg) at selected times."""

    def calculate_airmass(
        self,
        ra_deg: float,
        dec_deg: float,
        time_indices: list[int] | None = None,
    ) -> list[float]:
        """Calculate airmass for given RA/Dec (deg) at selected times.

        Returns airmass values (1.0 at zenith, ~2.0 at 30° altitude, infinity below horizon).
        Accounts for observer height using atmospheric scale height correction.
        """

    @property
    def sun_radius(self) -> Any:  # Returns astropy.units.Quantity
        """
        Angular radius of the Sun with astropy units (degrees).

        Returns an astropy Quantity with units of degrees.
        This property is cached for performance.
        """

    @property
    def sun_radius_deg(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Sun as seen from the spacecraft (in degrees).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.
        """

    @property
    def moon_radius(self) -> Any:  # Returns astropy.units.Quantity
        """
        Angular radius of the Moon with astropy units (degrees).

        Returns an astropy Quantity with units of degrees.
        This property is cached for performance.
        """

    @property
    def moon_radius_deg(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Moon as seen from the spacecraft (in degrees).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.
        """

    @property
    def earth_radius(self) -> Any:  # Returns astropy.units.Quantity
        """
        Angular radius of the Earth with astropy units (degrees).

        Returns an astropy Quantity with units of degrees.
        This property is cached for performance.
        """

    @property
    def earth_radius_deg(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Earth as seen from the spacecraft (in degrees).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.
        """

    @property
    def sun_radius_rad(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Sun as seen from the spacecraft (in radians).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.
        """

    @property
    def moon_radius_rad(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Moon as seen from the spacecraft (in radians).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.
        """

    @property
    def earth_radius_rad(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Earth as seen from the spacecraft (in radians).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.
        """

    @property
    def sun_ra_dec_deg(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Sun in degrees.

        Returns an Nx2 NumPy array where column 0 is RA and column 1 is Dec.
        This property is cached for performance.
        """

    @property
    def moon_ra_dec_deg(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Moon in degrees.

        Returns an Nx2 NumPy array where column 0 is RA and column 1 is Dec.
        This property is cached for performance.
        """

    @property
    def earth_ra_dec_deg(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Earth in degrees.

        Returns an Nx2 NumPy array where column 0 is RA and column 1 is Dec.
        This property is cached for performance.
        """

    @property
    def sun_ra_dec_rad(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Sun in radians.

        Returns an Nx2 NumPy array where column 0 is RA and column 1 is Dec.
        This property is cached for performance.
        """

    @property
    def moon_ra_dec_rad(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Moon in radians.

        Returns an Nx2 NumPy array where column 0 is RA and column 1 is Dec.
        This property is cached for performance.
        """

    @property
    def earth_ra_dec_rad(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Earth in radians.

        Returns an Nx2 NumPy array where column 0 is RA and column 1 is Dec.
        This property is cached for performance.
        """

    @property
    def sun_ra_deg(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Sun in degrees. Extracts column 0 from sun_ra_dec_deg."""

    @property
    def sun_dec_deg(self) -> npt.NDArray[np.float64]:
        """Declination of the Sun in degrees. Extracts column 1 from sun_ra_dec_deg."""

    @property
    def moon_ra_deg(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Moon in degrees. Extracts column 0 from moon_ra_dec_deg."""

    @property
    def moon_dec_deg(self) -> npt.NDArray[np.float64]:
        """Declination of the Moon in degrees. Extracts column 1 from moon_ra_dec_deg."""

    @property
    def earth_ra_deg(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Earth in degrees. Extracts column 0 from earth_ra_dec_deg."""

    @property
    def earth_dec_deg(self) -> npt.NDArray[np.float64]:
        """Declination of the Earth in degrees. Extracts column 1 from earth_ra_dec_deg."""

    @property
    def sun_ra_rad(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Sun in radians. Extracts column 0 from sun_ra_dec_rad."""

    @property
    def sun_dec_rad(self) -> npt.NDArray[np.float64]:
        """Declination of the Sun in radians. Extracts column 1 from sun_ra_dec_rad."""

    @property
    def moon_ra_rad(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Moon in radians. Extracts column 0 from moon_ra_dec_rad."""

    @property
    def moon_dec_rad(self) -> npt.NDArray[np.float64]:
        """Declination of the Moon in radians. Extracts column 1 from moon_ra_dec_rad."""

    @property
    def earth_ra_rad(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Earth in radians. Extracts column 0 from earth_ra_dec_rad."""

    @property
    def earth_dec_rad(self) -> npt.NDArray[np.float64]:
        """Declination of the Earth in radians. Extracts column 1 from earth_ra_dec_rad."""

    def index(self, time: datetime) -> int:
        """
        Find the index of the closest timestamp to the given datetime.

        Returns the index in the ephemeris timestamp array that is closest to the provided time.
        This can be used to index into any of the ephemeris arrays (positions, velocities, etc.)

        Args:
            time: Python datetime object to find the closest match for

        Returns:
            Index of the closest timestamp

        Raises:
            ValueError: If no timestamps are available in the ephemeris

        Example:
            >>> from datetime import datetime
            >>> eph = OEMEphemeris("spacecraft.oem", ...)
            >>> target_time = datetime(2024, 1, 15, 12, 0, 0)
            >>> idx = eph.index(target_time)
            >>> position = eph.gcrs_pv.position[idx]
        """

    def moon_illumination(self, time_indices: list[int] | None = None) -> list[float]:
        """
        Calculate Moon illumination fraction for all ephemeris times.

        Returns the fraction of the Moon's illuminated surface as seen from the
        spacecraft observer (0.0 = new moon, 1.0 = full moon).

        Args:
            time_indices: Optional indices into ephemeris times (default: all times)

        Returns:
            List of Moon illumination fractions
        """

    @overload
    def get_body_pv(
        self,
        body: list[str] | tuple[str, ...],
        spice_kernel: str | None = ...,
        use_horizons: bool = ...,
        *,
        times: datetime
        | Iterable[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = ...,
        apparent: bool = ...,
    ) -> dict[str, PositionVelocityData]: ...
    @overload
    def get_body_pv(
        self,
        body: str,
        spice_kernel: str | None = ...,
        use_horizons: bool = ...,
        *,
        times: datetime
        | Iterable[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = ...,
        apparent: bool = ...,
    ) -> PositionVelocityData:
        """
        Get position and velocity of a celestial body relative to the observer.

        Args:
            body: Body name or NAIF ID (e.g., 'sun', 'moon', 'earth', '499'),
                or a list or tuple of them. Several bodies are worked out
                from one sampling of the ephemeris, and each result is what
                asking for that body alone returns.
            spice_kernel: Optional path to SPICE kernel
            use_horizons: Geometric queries only: fall back to the JPL
                Horizons API when SPICE fails.
            times: Time(s) to evaluate at instead of the ephemeris grid: a
                datetime, an iterable of datetimes or a one-dimensional
                ``datetime64`` array (read as UTC). Times between grid points
                interpolate the observer as ``gcrs_pv_at`` does; rows follow
                input order.
            apparent: Return the body as it is seen: reception light time,
                solar light deflection and the aberration of the observer's
                barycentric velocity. The directions are those constraints
                use with ``apparent=True``.

        Returns:
            Position (km) and velocity (km/s) in GCRS axes, centred on the
            observer; ``ra_deg``, ``dec_deg`` and ``distance`` give the same
            position as angles and a length. For a list or tuple of bodies, a
            dict of these keyed by the names as they were given.

            With ``apparent=False`` they are geometric. With ``times`` given,
            the Sun, Moon and Earth come from the states the ephemeris holds,
            so the Sun's position is ``sun_pv_at(t).position -
            gcrs_pv_at(t).position``.

            With ``times`` or ``apparent=True``, and no ``spice_kernel``, the
            Sun and Moon are the states computed when the ephemeris was
            built, as for constraints. If no planetary kernel was loaded then
            they are analytic, and stay so after one is loaded: a
            ``UserWarning`` reports it. Rebuild the ephemeris, or pass
            ``spice_kernel``, to read the kernel.

            With ``apparent=True`` the position points where the body's light
            arrives from and its length is the light-time distance: from the
            observer at the requested time to the body where it was when the
            light left it. The velocity is the rate of change of that apparent
            position, which is not the geometric velocity: the aberration
            shift turns with the observer's velocity (several km/s for the Sun
            seen from low orbit). It is a finite difference over half a second
            and takes the observer's acceleration from the interpolated
            ephemeris. Where the stored velocities are the derivative of the
            stored positions, that gives about 2 m/s for the Sun and 2 cm/s
            for the Moon and Earth on a one-minute step in low orbit, less on
            a finer step and more for a more distant body. SGP4 velocities
            are not that derivative, so a ``TLEEphemeris`` does worse and a
            finer step does not help: see the TLE ephemeris guide. It is NaN
            if the ephemeris spans less than a second.

        Raises:
            ValueError: If a time is outside the ephemeris span, the body is
                unknown, or ``apparent=True`` and no planetary kernel covers
                the times.
        """

    def get_body(
        self,
        body: str,
        spice_kernel: str | None = ...,
        use_horizons: bool = ...,
        *,
        apparent: bool = ...,
    ) -> Any:  # Returns astropy.coordinates.SkyCoord
        """
        Get SkyCoord for a celestial body.

        Args:
            body: Name of the body (e.g., 'sun', 'moon', 'earth')
            spice_kernel: Optional path to SPICE kernel
            use_horizons: Geometric queries only: fall back to JPL Horizons.
            apparent: Apply reception light time, solar deflection and observer
                aberration using SPICE. Returns positions without differentials.
                Default False preserves geometric positions.

        Returns:
            astropy.coordinates.SkyCoord object
        """

class FileEphemeris(Ephemeris):
    """
    Ephemeris that reads pre-computed state vectors from a file.

    Each row of the data section must contain at least 7 whitespace-separated
    values: a timestamp (or numeric offset) followed by x, y, z, vx, vy, vz.

    Supported timestamp formats
    ---------------------------
    * **Numeric offset** (default / ``time_format="seconds"``): seconds elapsed
      since a reference epoch.  The epoch is read from file header keys such as
      ``ScenarioEpoch``, ``Epoch``, or ``T0``, or may be supplied via ``epoch``.
    * ``time_format="days"``: same as above but the offset is in days.
    * ``time_format="iso8601"``: absolute UTC datetime in ISO 8601 format.
    * ``time_format="auto"`` (default): try numeric offset first, then ISO 8601 /
      STK natural-language date strings.

    Supported coordinate frames
    ---------------------------
    Auto-detected from the ``CoordinateSystem`` / ``ref_frame`` header key,
    or overridden via the ``frame`` parameter.

    * **GCRS-compatible**: J2000, EME2000, GCRF, GCRS, ICRF — data are treated
      as inertial and transformed to ITRS.
    * **Earth-fixed**: ITRS, ECEF, ECF, FIXED, TERRESTRIAL — data are treated as
      Earth-fixed and transformed to GCRS.

    Units
    -----
    Defaults are km / km/s.  Use ``position_unit`` and ``velocity_unit`` to
    specify different units (``"m"`` / ``"m/s"``, ``"cm"`` / ``"cm/s"``).
    """

    def __init__(
        self,
        file_path: str,
        begin: datetime,
        end: datetime,
        step_size: int = 60,
        *,
        polar_motion: bool = False,
        position_unit: str | None = None,
        velocity_unit: str | None = None,
        frame: str | None = None,
        epoch: datetime | None = None,
        time_format: str | None = None,
    ) -> None:
        """
        Initialise a FileEphemeris from a state-vector file.

        Args:
            file_path: Path to the ephemeris file.
            begin: Start of the output time grid (UTC).
            end: End of the output time grid (UTC).
            step_size: Output time step in seconds (default 60).
            polar_motion: Apply polar motion correction (default False).
            position_unit: Override detected position unit.
                Supported: ``"km"`` (default), ``"m"``, ``"cm"``.
            velocity_unit: Override detected velocity unit.
                Supported: ``"km/s"``, ``"m/s"``, ``"cm/s"``. When neither given
                nor stated in the file, it follows the position unit.
            frame: Override detected coordinate frame.
                GCRS-compatible: ``"J2000"``, ``"EME2000"``, ``"GCRF"``, ``"GCRS"``,
                ``"ICRF"``.  Earth-fixed: ``"ITRS"``, ``"ECEF"``, ``"ECF"``,
                ``"FIXED"``, ``"TERRESTRIAL"``.
            epoch: Reference epoch (T0) for numeric time offsets.  Overrides any
                epoch found in the file header.
            time_format: How to interpret the time column.
                ``"auto"`` (default), ``"seconds"``, ``"days"``, ``"iso8601"``.

        Raises:
            IOError: If the file cannot be opened or read.
            ValueError: If no state vectors are found, the requested time range
                exceeds the file's data range, units are unrecognised, or the
                frame is unsupported.
        """

    @staticmethod
    def from_arrays(
        times: Sequence[datetime] | npt.NDArray[np.datetime64],
        positions: npt.ArrayLike,
        velocities: npt.ArrayLike | None = None,
        begin: datetime | None = None,
        end: datetime | None = None,
        step_size: int = 60,
        *,
        polar_motion: bool = False,
        position_unit: str = "km",
        velocity_unit: str | None = None,
        frame: str = "J2000",
    ) -> FileEphemeris:
        """
        Build a FileEphemeris from in-memory state vectors instead of a file.

        The samples go through the same pipeline as the file constructor:
        unit conversion, range validation, Hermite resampling onto the
        ``begin``/``end``/``step_size`` grid, frame transforms and Sun/Moon
        positions.  :attr:`file_path` is ``None`` for the result.

        Args:
            times: Sample times, strictly increasing.  A sequence of
                ``datetime`` (naive values are UTC) or a NumPy ``datetime64``
                array (interpreted as UTC, microsecond resolution).
            positions: ``(N, 3)`` array-like of positions in ``position_unit``.
            velocities: ``(N, 3)`` array-like of velocities in
                ``velocity_unit``, which the Hermite interpolation uses.  If
                omitted, they are derived from the positions: the derivative
                of the cubic spline through each coordinate (continuous first
                and second derivatives, "not-a-knot" ends, as
                ``scipy.interpolate.CubicSpline``), in the position unit per
                second.  The error grows as the cube of the sample spacing
                and is largest at the first and last samples: for a low
                Earth orbit sampled every 60 s, typically about 1 mm/s inside
                the span, 0.1 m/s at the second sample and 0.4 m/s at the ends
                (2 mm/s at the ends every 10 s); for a geostationary orbit,
                under 0.1 mm/s.  Positions interpolated between the first two
                or last two samples carry the end error (up to about 4 m at
                60 s for that orbit).  Supply velocities when they are known.
            begin: Start of the output time grid (default: ``times[0]``).
            end: End of the output time grid (default: ``times[-1]``).
            step_size: Output time step in seconds (default 60).
            polar_motion: Apply polar motion correction (default False).
            position_unit: ``"km"`` (default), ``"m"`` or ``"cm"``.
            velocity_unit: ``"km/s"``, ``"m/s"`` or ``"cm/s"``.  Default: the
                position unit per second.
            frame: Frame of the input vectors.  GCRS-compatible: ``"J2000"``
                (default), ``"EME2000"``, ``"GCRF"``, ``"GCRS"``, ``"ICRF"``.
                Earth-fixed: ``"ITRS"``, ``"ECEF"``, ``"ECF"``, ``"FIXED"``,
                ``"TERRESTRIAL"``.

        Raises:
            TypeError: If ``times`` is not a sequence of datetimes or a
                ``datetime64`` array.
            ValueError: If shapes are not ``(N, 3)``, lengths differ, fewer than
                two samples are given, values are non-finite, times are not
                strictly increasing, the requested range lies outside the
                samples, a unit/frame is unrecognised, or ``velocity_unit``
                is given without ``velocities``.
        """

    @property
    def file_path(self) -> str | None:
        """Path to the source file, or ``None`` if built with :meth:`from_arrays`."""

    @property
    def polar_motion(self) -> bool:
        """Whether polar motion correction is applied."""

    @property
    def source_position_unit(self) -> str:
        """Position unit as found in / specified for the file (before km conversion)."""

    @property
    def source_velocity_unit(self) -> str:
        """Velocity unit as found in / specified for the file (before km/s conversion)."""

    @property
    def source_frame(self) -> str:
        """Coordinate frame as found in / specified for the file."""

    @property
    def file_pv(self) -> PositionVelocityData:
        """Raw position/velocity from the file (in km, km/s) before resampling."""

    @property
    def file_timestamp(self) -> list[datetime]:
        """Raw timestamps from the file before resampling."""

    @property
    def begin(self) -> datetime:
        """Start time of the output ephemeris grid."""

    @property
    def end(self) -> datetime:
        """End time of the output ephemeris grid."""

    @property
    def step_size(self) -> int:
        """Output time step in seconds."""

    @property
    def gcrs_pv(self) -> PositionVelocityData:
        """Position and velocity in GCRS frame (interpolated to the output grid)."""

    @property
    def itrs_pv(self) -> PositionVelocityData:
        """Position and velocity in ITRS (Earth-fixed) frame."""

    @property
    def itrs(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord in ITRS frame."""

    @property
    def gcrs(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord in GCRS frame."""

    @property
    def earth(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord for the Earth position relative to the spacecraft."""

    @property
    def sun(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord for the Sun."""

    @property
    def moon(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord for the Moon."""

    @property
    def timestamp(self) -> npt.NDArray[np.datetime64]:
        """Output grid timestamps."""

    @property
    def sun_pv(self) -> PositionVelocityData:
        """Sun position/velocity in GCRS frame."""

    @property
    def moon_pv(self) -> PositionVelocityData:
        """Moon position/velocity in GCRS frame."""

    def gcrs_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData:
        """Observer position/velocity in GCRS (km, km/s) at arbitrary time(s).

        Times on the ephemeris grid return the ``gcrs_pv`` rows unchanged;
        times between grid points use the same cubic Hermite interpolation
        (position + velocity over the bracketing pair) as constraint
        evaluation with ``times=``. Rows follow input order; unsorted and
        duplicate times are allowed.

        Raises:
            ValueError: If any time is outside the ephemeris span.
        """

    def itrs_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData:
        """Observer position/velocity in ITRS (km, km/s) at arbitrary time(s); see ``gcrs_pv_at``."""

    def sun_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData:
        """Sun position/velocity in GCRS (km, km/s) at arbitrary time(s), interpolated from ``sun_pv``; see ``gcrs_pv_at``."""

    def moon_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData:
        """Moon position/velocity in GCRS (km, km/s) at arbitrary time(s), interpolated from ``moon_pv``; see ``gcrs_pv_at``."""

    def apparent_target_at(
        self,
        ras: float | Sequence[float] | npt.NDArray[np.float64],
        decs: float | Sequence[float] | npt.NDArray[np.float64],
        times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time,
        *,
        epoch: float | None = None,
        pm_ra_cosdec_mas_yr: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
        pm_dec_mas_yr: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        parallax_mas: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        radial_velocity_km_s: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
    ) -> npt.NDArray[np.float64]:
        """Directions in which catalogue targets are seen at arbitrary time(s).

        Applies the correction constraints apply to targets with
        ``apparent=True``: solar light deflection, then the aberration of the
        observer's barycentric velocity. The angle between a row of the result
        and ``get_body_pv(body, times=times, apparent=True).position`` is the
        angle a constraint reports for that body with ``apparent=True``.

        ``ras``, ``decs`` and ``times`` are paired row by row; any of them may
        be a single value used for every row.

        With ``epoch`` the targets are catalogue entries at that epoch: they
        are first moved to each time and displaced by parallax as
        ``astrometric_target_at`` does, then corrected.

        Args:
            ras: Catalogue (ICRS) right ascension(s) in degrees: a value or
                a one-dimensional sequence.
            decs: Catalogue (ICRS) declination(s) in degrees, from -90 to 90:
                a value or a one-dimensional sequence.
            times: A datetime, an iterable of datetimes or a one-dimensional
                ``datetime64`` array (read as UTC).
            epoch: Julian epoch (TT) of the catalogue positions, such as
                ``2016.0``. Required when any of the following is given.
            pm_ra_cosdec_mas_yr: Proper motion in right ascension, including
                the ``cos(dec)`` factor, in mas/yr; see
                ``astrometric_target_at``.
            pm_dec_mas_yr: Proper motion in declination in mas/yr.
            parallax_mas: Parallax in mas.
            radial_velocity_km_s: Radial velocity in km/s.

        Returns:
            ``(N, 3)`` array of unit vectors, GCRS axes, rows in input order.

        Raises:
            ValueError: If a time is outside the ephemeris span, the lengths do
                not match, an argument has more than one dimension, a
                coordinate is not finite or a declination is outside -90 to
                90, a motion is given without ``epoch``, SOFA rejects the
                velocity or fails to converge, or no planetary kernel
                covers the times.
        """

    def astrometric_target_at(
        self,
        ras: float | Sequence[float] | npt.NDArray[np.float64],
        decs: float | Sequence[float] | npt.NDArray[np.float64],
        times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time,
        *,
        epoch: float,
        pm_ra_cosdec_mas_yr: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
        pm_dec_mas_yr: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        parallax_mas: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        radial_velocity_km_s: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Where catalogue stars are at arbitrary time(s), before light bending and aberration.

        Moves each catalogue position from ``epoch`` to the time along a
        straight line at constant velocity (proper motion, and with a parallax
        the perspective effect of the radial velocity), then displaces it by
        the parallax for the observer's barycentric position at that time. The
        result is the ICRS direction from the observer to the star: pass it to
        constraint evaluation with ``apparent=True``, or to
        ``apparent_target_at``, to add light deflection and aberration.

        ``ras``, ``decs``, ``times`` and the motions are paired row by row; any
        of them may be a single value used for every row. A motion left as
        ``None`` is zero. A star with no (or a non-positive) parallax gets no
        parallax displacement and its radial velocity has no effect.

        Args:
            ras: Catalogue (ICRS) right ascension(s) at ``epoch`` in degrees:
                a value or a one-dimensional sequence.
            decs: Catalogue (ICRS) declination(s) at ``epoch`` in degrees,
                from -90 to 90: a value or a one-dimensional sequence.
            times: A datetime, an iterable of datetimes or a one-dimensional
                ``datetime64`` array (read as UTC).
            epoch: Julian epoch (TT) of the catalogue positions, such as
                ``2016.0``.
            pm_ra_cosdec_mas_yr: Proper motion in right ascension, including
                the ``cos(dec)`` factor, in mas/yr.
            pm_dec_mas_yr: Proper motion in declination in mas/yr.
            parallax_mas: Parallax in mas.
            radial_velocity_km_s: Radial velocity in km/s, positive receding.

        Returns:
            ``(ra, dec)``: two ``(N,)`` arrays in degrees (ICRS), rows in
            input order; right ascension in [0, 360).

        Raises:
            ValueError: If a time is outside the ephemeris span, the lengths do
                not match, an argument has more than one dimension, a value is
                not finite, a declination is outside -90 to 90, SOFA rejects
                the velocity or fails to converge, or a parallax is given
                and no planetary kernel covers the times.
        """

    @property
    def obsgeoloc(self) -> Any:
        """Observer geocentric location."""

    @property
    def obsgeovel(self) -> Any:
        """Observer geocentric velocity."""

    @property
    def latitude(self) -> Any:  # Returns astropy.units.Quantity
        """Geodetic latitude as an astropy Quantity array (degrees)."""

    @property
    def latitude_deg(self) -> npt.NDArray[np.float64]:
        """Geodetic latitude in degrees."""

    @property
    def latitude_rad(self) -> npt.NDArray[np.float64]:
        """Geodetic latitude in radians."""

    @property
    def longitude(self) -> Any:  # Returns astropy.units.Quantity
        """Geodetic longitude as an astropy Quantity array (degrees)."""

    @property
    def longitude_deg(self) -> npt.NDArray[np.float64]:
        """Geodetic longitude in degrees."""

    @property
    def longitude_rad(self) -> npt.NDArray[np.float64]:
        """Geodetic longitude in radians."""

    @property
    def height(self) -> Any:  # Returns astropy.units.Quantity
        """Geodetic height above WGS84 ellipsoid."""

    @property
    def height_m(self) -> npt.NDArray[np.float64]:
        """Geodetic height in metres."""

    @property
    def height_km(self) -> npt.NDArray[np.float64]:
        """Geodetic height in kilometres."""

    @property
    def sun_radius(self) -> Any:
        """Angular radius of the Sun as an astropy Quantity (degrees)."""

    @property
    def sun_radius_deg(self) -> npt.NDArray[np.float64]:
        """Angular radius of the Sun in degrees."""

    @property
    def sun_radius_rad(self) -> npt.NDArray[np.float64]:
        """Angular radius of the Sun in radians."""

    @property
    def moon_radius(self) -> Any:
        """Angular radius of the Moon as an astropy Quantity (degrees)."""

    @property
    def moon_radius_deg(self) -> npt.NDArray[np.float64]:
        """Angular radius of the Moon in degrees."""

    @property
    def moon_radius_rad(self) -> npt.NDArray[np.float64]:
        """Angular radius of the Moon in radians."""

    @property
    def earth_radius(self) -> Any:
        """Angular radius of the Earth as an astropy Quantity (degrees)."""

    @property
    def earth_radius_deg(self) -> npt.NDArray[np.float64]:
        """Angular radius of the Earth in degrees."""

    @property
    def earth_radius_rad(self) -> npt.NDArray[np.float64]:
        """Angular radius of the Earth in radians."""

    @property
    def sun_ra_dec_deg(self) -> npt.NDArray[np.float64]:
        """Sun RA/Dec in degrees (N×2 array: RA, Dec)."""

    @property
    def moon_ra_dec_deg(self) -> npt.NDArray[np.float64]:
        """Moon RA/Dec in degrees (N×2 array: RA, Dec)."""

    @property
    def earth_ra_dec_deg(self) -> npt.NDArray[np.float64]:
        """Earth RA/Dec in degrees (N×2 array: RA, Dec)."""

    @property
    def sun_ra_dec_rad(self) -> npt.NDArray[np.float64]:
        """Sun RA/Dec in radians (N×2 array: RA, Dec)."""

    @property
    def moon_ra_dec_rad(self) -> npt.NDArray[np.float64]:
        """Moon RA/Dec in radians (N×2 array: RA, Dec)."""

    @property
    def earth_ra_dec_rad(self) -> npt.NDArray[np.float64]:
        """Earth RA/Dec in radians (N×2 array: RA, Dec)."""

    @property
    def sun_ra_deg(self) -> npt.NDArray[np.float64]:
        """Sun right ascension in degrees."""

    @property
    def sun_dec_deg(self) -> npt.NDArray[np.float64]:
        """Sun declination in degrees."""

    @property
    def moon_ra_deg(self) -> npt.NDArray[np.float64]:
        """Moon right ascension in degrees."""

    @property
    def moon_dec_deg(self) -> npt.NDArray[np.float64]:
        """Moon declination in degrees."""

    @property
    def earth_ra_deg(self) -> npt.NDArray[np.float64]:
        """Earth right ascension in degrees."""

    @property
    def earth_dec_deg(self) -> npt.NDArray[np.float64]:
        """Earth declination in degrees."""

    @property
    def sun_ra_rad(self) -> npt.NDArray[np.float64]:
        """Sun right ascension in radians."""

    @property
    def sun_dec_rad(self) -> npt.NDArray[np.float64]:
        """Sun declination in radians."""

    @property
    def moon_ra_rad(self) -> npt.NDArray[np.float64]:
        """Moon right ascension in radians."""

    @property
    def moon_dec_rad(self) -> npt.NDArray[np.float64]:
        """Moon declination in radians."""

    @property
    def earth_ra_rad(self) -> npt.NDArray[np.float64]:
        """Earth right ascension in radians."""

    @property
    def earth_dec_rad(self) -> npt.NDArray[np.float64]:
        """Earth declination in radians."""

    def index(self, time: datetime) -> int:
        """Find the index of the closest timestamp to the given datetime."""

    def moon_illumination(self, time_indices: list[int] | None = None) -> list[float]:
        """Calculate Moon illumination fraction for all (or selected) ephemeris times."""

    @overload
    def get_body_pv(
        self,
        body: list[str] | tuple[str, ...],
        spice_kernel: str | None = ...,
        use_horizons: bool = ...,
        *,
        times: datetime
        | Iterable[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = ...,
        apparent: bool = ...,
    ) -> dict[str, PositionVelocityData]: ...
    @overload
    def get_body_pv(
        self,
        body: str,
        spice_kernel: str | None = ...,
        use_horizons: bool = ...,
        *,
        times: datetime
        | Iterable[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = ...,
        apparent: bool = ...,
    ) -> PositionVelocityData:
        """
        Get position and velocity of a celestial body relative to the observer.

        Args:
            body: Body name or NAIF ID (e.g., 'sun', 'moon', 'earth', '499'),
                or a list or tuple of them. Several bodies are worked out
                from one sampling of the ephemeris, and each result is what
                asking for that body alone returns.
            spice_kernel: Optional path to SPICE kernel
            use_horizons: Geometric queries only: fall back to the JPL
                Horizons API when SPICE fails.
            times: Time(s) to evaluate at instead of the ephemeris grid: a
                datetime, an iterable of datetimes or a one-dimensional
                ``datetime64`` array (read as UTC). Times between grid points
                interpolate the observer as ``gcrs_pv_at`` does; rows follow
                input order.
            apparent: Return the body as it is seen: reception light time,
                solar light deflection and the aberration of the observer's
                barycentric velocity. The directions are those constraints
                use with ``apparent=True``.

        Returns:
            Position (km) and velocity (km/s) in GCRS axes, centred on the
            observer; ``ra_deg``, ``dec_deg`` and ``distance`` give the same
            position as angles and a length. For a list or tuple of bodies, a
            dict of these keyed by the names as they were given.

            With ``apparent=False`` they are geometric. With ``times`` given,
            the Sun, Moon and Earth come from the states the ephemeris holds,
            so the Sun's position is ``sun_pv_at(t).position -
            gcrs_pv_at(t).position``.

            With ``times`` or ``apparent=True``, and no ``spice_kernel``, the
            Sun and Moon are the states computed when the ephemeris was
            built, as for constraints. If no planetary kernel was loaded then
            they are analytic, and stay so after one is loaded: a
            ``UserWarning`` reports it. Rebuild the ephemeris, or pass
            ``spice_kernel``, to read the kernel.

            With ``apparent=True`` the position points where the body's light
            arrives from and its length is the light-time distance: from the
            observer at the requested time to the body where it was when the
            light left it. The velocity is the rate of change of that apparent
            position, which is not the geometric velocity: the aberration
            shift turns with the observer's velocity (several km/s for the Sun
            seen from low orbit). It is a finite difference over half a second
            and takes the observer's acceleration from the interpolated
            ephemeris. Where the stored velocities are the derivative of the
            stored positions, that gives about 2 m/s for the Sun and 2 cm/s
            for the Moon and Earth on a one-minute step in low orbit, less on
            a finer step and more for a more distant body. SGP4 velocities
            are not that derivative, so a ``TLEEphemeris`` does worse and a
            finer step does not help: see the TLE ephemeris guide. It is NaN
            if the ephemeris spans less than a second.

        Raises:
            ValueError: If a time is outside the ephemeris span, the body is
                unknown, or ``apparent=True`` and no planetary kernel covers
                the times.
        """

    def get_body(
        self,
        body: str,
        spice_kernel: str | None = ...,
        use_horizons: bool = ...,
        *,
        apparent: bool = ...,
    ) -> Any:  # Returns astropy.coordinates.SkyCoord
        """Get a body SkyCoord. apparent=True applies light time, solar deflection
        and observer aberration using SPICE, returning positions only.
        The default is geometric.
        """

    def radec_to_altaz(
        self,
        ra_deg: float,
        dec_deg: float,
        time_indices: list[int] | None = None,
    ) -> npt.NDArray[np.float64]:
        """Convert RA/Dec to Altitude/Azimuth. Returns (N, 2) array: [alt_deg, az_deg]."""

    def calculate_airmass(
        self,
        ra_deg: float,
        dec_deg: float,
        time_indices: list[int] | None = None,
    ) -> list[float]:
        """Calculate airmass for a target at the given RA/Dec."""

class ParquetEphemeris(Ephemeris):
    """
    Ephemeris that reads pre-computed state vectors from a Parquet file via DuckDB.

    Sources
    -------
    - Local files: ``"path/to/file.parquet"`` or globs (``"data/sat_*.parquet"``).
    - S3: ``"s3://bucket/key.parquet"``.
    - DigitalOcean Spaces / other S3-compatibles: pass ``s3_endpoint=...``.
    - HTTP(S): ``"https://host/path.parquet"`` (public buckets / CDNs).

    Schema
    ------
    The Parquet file must have at minimum a timestamp column and three position
    + three velocity columns. Defaults: ``time``, ``x/y/z``, ``vx/vy/vz``.
    Override via ``time_col``, ``pos_cols``, ``vel_cols``.

    The timestamp column must be castable to ``TIMESTAMP`` (DuckDB-compatible:
    a TIMESTAMP/TIMESTAMPTZ column or a string in ISO 8601 format).

    Units default to ``km`` / ``km/s``. Pass ``position_unit="m"`` (or ``"cm"``)
    and optionally ``velocity_unit="m/s"`` to override; if only ``position_unit``
    is given, velocity is assumed to be ``position_unit/s``.

    Authentication
    --------------
    Cloud access uses DuckDB's ``credential_chain`` provider, which picks up
    the standard AWS environment variables: ``AWS_ACCESS_KEY_ID``,
    ``AWS_SECRET_ACCESS_KEY``, ``AWS_REGION``, ``AWS_SESSION_TOKEN``. For
    DigitalOcean Spaces, additionally pass ``s3_endpoint``
    (e.g. ``"nyc3.digitaloceanspaces.com"``).

    Reads with the ``duckdb`` Python package. Without it, local files, globs
    and directories are read with ``pyarrow``; remote sources and
    ``where_clause`` need ``duckdb``.

    Example
    -------
    >>> from datetime import datetime, timezone
    >>> begin = datetime(2026, 1, 1, tzinfo=timezone.utc)
    >>> end = datetime(2026, 1, 2, tzinfo=timezone.utc)
    >>> ephem = ParquetEphemeris(
    ...     "s3://my-bucket/sat42.parquet",
    ...     begin, end, step_size=60,
    ...     time_col="timestamp", pos_cols=("rx", "ry", "rz"),
    ...     vel_cols=("vx", "vy", "vz"),
    ...     frame="GCRS",
    ... )
    """

    def __init__(
        self,
        source: str,
        begin: datetime | None = None,
        end: datetime | None = None,
        step_size: int = 60,
        *,
        polar_motion: bool = False,
        time_col: str | None = None,
        pos_cols: tuple[str, str, str] | None = None,
        vel_cols: tuple[str, str, str] | None = None,
        position_unit: str | None = None,
        velocity_unit: str | None = None,
        frame: str | None = None,
        s3_endpoint: str | None = None,
        s3_region: str | None = None,
        where_clause: str | None = None,
    ) -> None:
        """
        Initialise a ParquetEphemeris.

        Args:
            source: Path or URI to the Parquet file. Supports local paths,
                ``s3://``, ``gcs://``, ``r2://``, and ``http(s)://``.
            begin: Start of the output time grid (UTC). Default: the first
                row of the data.
            end: End of the output time grid (UTC). Default: the last row of
                the data.
            step_size: Output time step in seconds (default 60).
            polar_motion: Apply polar motion correction (default False).
            time_col: Name of the timestamp column. Default ``"time"``.
            pos_cols: Names of the three position columns.
                Default ``("x", "y", "z")``.
            vel_cols: Names of the three velocity columns.
                Default ``("vx", "vy", "vz")``.
            position_unit: Position unit of the source data. Supported:
                ``"km"`` (default), ``"m"``, ``"cm"``.
            velocity_unit: Velocity unit of the source data. Supported:
                ``"km/s"`` (default), ``"m/s"``, ``"cm/s"``. If omitted,
                defaults to ``position_unit + "/s"``.
            frame: Coordinate frame of the source data. Default ``"GCRS"``.
                GCRS-compatible: ``"J2000"``, ``"EME2000"``, ``"GCRF"``,
                ``"GCRS"``, ``"ICRF"``. Earth-fixed: ``"ITRS"``, ``"ECEF"``,
                ``"ECF"``, ``"FIXED"``, ``"TERRESTRIAL"``.
            s3_endpoint: Custom S3 endpoint for S3-compatible services.
                Example: ``"nyc3.digitaloceanspaces.com"`` for DigitalOcean
                Spaces.
            s3_region: Override S3 region. Falls back to ``AWS_REGION`` env var.
            where_clause: Extra SQL ``WHERE`` predicate to apply to the
                Parquet (e.g. ``"sat_id = 42"``). Combined via ``AND`` with
                the time-range filter.

        Raises:
            ImportError: If the ``duckdb`` package is not installed.
            ValueError: If column names are not safe identifiers, the
                requested time range exceeds the Parquet's data range,
                unit is unrecognised, or the frame is unsupported.
        """

    @property
    def source(self) -> str:
        """Source path or URI for the Parquet data."""

    @property
    def file_path(self) -> str:
        """Alias for ``source``."""

    @property
    def polar_motion(self) -> bool:
        """Whether polar motion correction is applied."""

    @property
    def source_position_unit(self) -> str:
        """Position unit of the source data (e.g. ``"km"``, ``"m"``, ``"cm"``)."""

    @property
    def source_velocity_unit(self) -> str:
        """Velocity unit of the source data (e.g. ``"km/s"``, ``"m/s"``, ``"cm/s"``)."""

    @property
    def source_frame(self) -> str:
        """Coordinate frame as specified for the source."""

    @property
    def file_pv(self) -> PositionVelocityData:
        """Raw position/velocity from the Parquet (in km, km/s) before resampling."""

    @property
    def file_timestamp(self) -> list[datetime]:
        """Raw timestamps from the Parquet before resampling."""

    @property
    def begin(self) -> datetime:
        """Start time of the output ephemeris grid."""

    @property
    def end(self) -> datetime:
        """End time of the output ephemeris grid."""

    @property
    def step_size(self) -> int:
        """Output time step in seconds."""

    @property
    def gcrs_pv(self) -> PositionVelocityData:
        """Position and velocity in GCRS frame (interpolated to the output grid)."""

    @property
    def itrs_pv(self) -> PositionVelocityData:
        """Position and velocity in ITRS (Earth-fixed) frame."""

    @property
    def itrs(self) -> Any: ...
    @property
    def gcrs(self) -> Any: ...
    @property
    def earth(self) -> Any: ...
    @property
    def sun(self) -> Any: ...
    @property
    def moon(self) -> Any: ...
    @property
    def timestamp(self) -> npt.NDArray[np.datetime64]: ...
    @property
    def sun_pv(self) -> PositionVelocityData: ...
    @property
    def moon_pv(self) -> PositionVelocityData: ...
    def gcrs_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData: ...
    def itrs_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData: ...
    def sun_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData: ...
    def moon_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData: ...
    def apparent_target_at(
        self,
        ras: float | Sequence[float] | npt.NDArray[np.float64],
        decs: float | Sequence[float] | npt.NDArray[np.float64],
        times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time,
        *,
        epoch: float | None = None,
        pm_ra_cosdec_mas_yr: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
        pm_dec_mas_yr: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        parallax_mas: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        radial_velocity_km_s: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
    ) -> npt.NDArray[np.float64]: ...
    def astrometric_target_at(
        self,
        ras: float | Sequence[float] | npt.NDArray[np.float64],
        decs: float | Sequence[float] | npt.NDArray[np.float64],
        times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time,
        *,
        epoch: float,
        pm_ra_cosdec_mas_yr: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
        pm_dec_mas_yr: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        parallax_mas: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        radial_velocity_km_s: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
    @property
    def obsgeoloc(self) -> Any: ...
    @property
    def obsgeovel(self) -> Any: ...
    @property
    def latitude(self) -> Any: ...
    @property
    def latitude_deg(self) -> npt.NDArray[np.float64]: ...
    @property
    def latitude_rad(self) -> npt.NDArray[np.float64]: ...
    @property
    def longitude(self) -> Any: ...
    @property
    def longitude_deg(self) -> npt.NDArray[np.float64]: ...
    @property
    def longitude_rad(self) -> npt.NDArray[np.float64]: ...
    @property
    def height(self) -> Any: ...
    @property
    def height_m(self) -> npt.NDArray[np.float64]: ...
    @property
    def height_km(self) -> npt.NDArray[np.float64]: ...
    @property
    def sun_radius(self) -> Any: ...
    @property
    def sun_radius_deg(self) -> npt.NDArray[np.float64]: ...
    @property
    def sun_radius_rad(self) -> npt.NDArray[np.float64]: ...
    @property
    def moon_radius(self) -> Any: ...
    @property
    def moon_radius_deg(self) -> npt.NDArray[np.float64]: ...
    @property
    def moon_radius_rad(self) -> npt.NDArray[np.float64]: ...
    @property
    def earth_radius(self) -> Any: ...
    @property
    def earth_radius_deg(self) -> npt.NDArray[np.float64]: ...
    @property
    def earth_radius_rad(self) -> npt.NDArray[np.float64]: ...
    @property
    def sun_ra_dec_deg(self) -> npt.NDArray[np.float64]: ...
    @property
    def moon_ra_dec_deg(self) -> npt.NDArray[np.float64]: ...
    @property
    def earth_ra_dec_deg(self) -> npt.NDArray[np.float64]: ...
    @property
    def sun_ra_dec_rad(self) -> npt.NDArray[np.float64]: ...
    @property
    def moon_ra_dec_rad(self) -> npt.NDArray[np.float64]: ...
    @property
    def earth_ra_dec_rad(self) -> npt.NDArray[np.float64]: ...
    @property
    def sun_ra_deg(self) -> npt.NDArray[np.float64]: ...
    @property
    def sun_dec_deg(self) -> npt.NDArray[np.float64]: ...
    @property
    def moon_ra_deg(self) -> npt.NDArray[np.float64]: ...
    @property
    def moon_dec_deg(self) -> npt.NDArray[np.float64]: ...
    @property
    def earth_ra_deg(self) -> npt.NDArray[np.float64]: ...
    @property
    def earth_dec_deg(self) -> npt.NDArray[np.float64]: ...
    @property
    def sun_ra_rad(self) -> npt.NDArray[np.float64]: ...
    @property
    def sun_dec_rad(self) -> npt.NDArray[np.float64]: ...
    @property
    def moon_ra_rad(self) -> npt.NDArray[np.float64]: ...
    @property
    def moon_dec_rad(self) -> npt.NDArray[np.float64]: ...
    @property
    def earth_ra_rad(self) -> npt.NDArray[np.float64]: ...
    @property
    def earth_dec_rad(self) -> npt.NDArray[np.float64]: ...
    def index(self, time: datetime) -> int: ...
    def moon_illumination(
        self, time_indices: list[int] | None = None
    ) -> list[float]: ...
    def get_body_pv(
        self,
        body: str,
        spice_kernel: str | None = ...,
        use_horizons: bool = ...,
        *,
        times: datetime
        | Iterable[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = ...,
        apparent: bool = ...,
    ) -> PositionVelocityData: ...
    def get_body(
        self,
        body: str,
        spice_kernel: str | None = ...,
        use_horizons: bool = ...,
        *,
        apparent: bool = ...,
    ) -> Any: ...
    def radec_to_altaz(
        self,
        ra_deg: float,
        dec_deg: float,
        time_indices: list[int] | None = None,
    ) -> npt.NDArray[np.float64]: ...
    def calculate_airmass(
        self,
        ra_deg: float,
        dec_deg: float,
        time_indices: list[int] | None = None,
    ) -> list[float]: ...

class GroundEphemeris(Ephemeris):
    """Ephemeris for a fixed ground location"""

    def __init__(
        self,
        latitude: float,
        longitude: float,
        height: float,
        begin: datetime,
        end: datetime,
        step_size: int = 60,
        *,
        polar_motion: bool = False,
    ) -> None:
        """
        Initialize ground ephemeris for a fixed location.

        Args:
            latitude: Geodetic latitude in degrees (-90 to 90)
            longitude: Geodetic longitude in degrees (-180 to 180)
            height: Altitude in meters above WGS84 ellipsoid
            begin: Start time (naive datetime treated as UTC)
            end: End time (naive datetime treated as UTC)
            step_size: Time step in seconds (default: 60)
            polar_motion: Whether to apply polar motion correction (default: False)
        """

    @property
    def input_latitude(self) -> float:
        """Input geodetic latitude in degrees"""

    @property
    def input_longitude(self) -> float:
        """Input geodetic longitude in degrees"""

    @property
    def input_height(self) -> float:
        """Input altitude in meters above WGS84 ellipsoid"""

    @property
    def begin(self) -> datetime:
        """Start time of ephemeris"""

    @property
    def end(self) -> datetime:
        """End time of ephemeris"""

    @property
    def step_size(self) -> int:
        """Time step in seconds"""

    @property
    def polar_motion(self) -> bool:
        """Whether polar motion correction is applied"""

    @property
    def gcrs_pv(self) -> PositionVelocityData:
        """Position and velocity data in GCRS frame"""

    @property
    def itrs_pv(self) -> PositionVelocityData:
        """Position and velocity data in ITRS (Earth-fixed) frame"""

    @property
    def itrs(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord object in ITRS frame for ground location"""

    @property
    def gcrs(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord object in GCRS frame for ground location"""

    def radec_to_altaz(
        self,
        ra_deg: float,
        dec_deg: float,
        time_indices: list[int] | None = None,
    ) -> npt.NDArray[np.float64]:
        """Topocentric altitude/azimuth for given RA/Dec (deg) at selected times."""

    def calculate_airmass(
        self,
        ra_deg: float,
        dec_deg: float,
        time_indices: list[int] | None = None,
    ) -> list[float]:
        """Calculate airmass for given RA/Dec (deg) at selected times.

        Returns airmass values (1.0 at zenith, ~2.0 at 30° altitude, infinity below horizon).
        Accounts for observer height using atmospheric scale height correction.
        """

    @property
    def earth(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord object for Earth (same as ground location)"""

    @property
    def sun(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord object for Sun position relative to ground location"""

    @property
    def moon(self) -> Any:  # Returns astropy.coordinates.SkyCoord
        """SkyCoord object for Moon position relative to ground location"""

    @property
    def sun_pv(self) -> PositionVelocityData:
        """Position and velocity data for Sun"""

    @property
    def moon_pv(self) -> PositionVelocityData:
        """Position and velocity data for Moon"""

    def gcrs_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData:
        """Observer position/velocity in GCRS (km, km/s) at arbitrary time(s).

        Times on the ephemeris grid return the ``gcrs_pv`` rows unchanged;
        times between grid points use the same cubic Hermite interpolation
        (position + velocity over the bracketing pair) as constraint
        evaluation with ``times=``. Rows follow input order; unsorted and
        duplicate times are allowed.

        Raises:
            ValueError: If any time is outside the ephemeris span.
        """

    def itrs_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData:
        """Observer position/velocity in ITRS (km, km/s) at arbitrary time(s); see ``gcrs_pv_at``."""

    def sun_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData:
        """Sun position/velocity in GCRS (km, km/s) at arbitrary time(s), interpolated from ``sun_pv``; see ``gcrs_pv_at``."""

    def moon_pv_at(
        self, times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time
    ) -> PositionVelocityData:
        """Moon position/velocity in GCRS (km, km/s) at arbitrary time(s), interpolated from ``moon_pv``; see ``gcrs_pv_at``."""

    def apparent_target_at(
        self,
        ras: float | Sequence[float] | npt.NDArray[np.float64],
        decs: float | Sequence[float] | npt.NDArray[np.float64],
        times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time,
        *,
        epoch: float | None = None,
        pm_ra_cosdec_mas_yr: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
        pm_dec_mas_yr: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        parallax_mas: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        radial_velocity_km_s: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
    ) -> npt.NDArray[np.float64]:
        """Directions in which catalogue targets are seen at arbitrary time(s).

        Applies the correction constraints apply to targets with
        ``apparent=True``: solar light deflection, then the aberration of the
        observer's barycentric velocity. The angle between a row of the result
        and ``get_body_pv(body, times=times, apparent=True).position`` is the
        angle a constraint reports for that body with ``apparent=True``.

        ``ras``, ``decs`` and ``times`` are paired row by row; any of them may
        be a single value used for every row.

        With ``epoch`` the targets are catalogue entries at that epoch: they
        are first moved to each time and displaced by parallax as
        ``astrometric_target_at`` does, then corrected.

        Args:
            ras: Catalogue (ICRS) right ascension(s) in degrees: a value or
                a one-dimensional sequence.
            decs: Catalogue (ICRS) declination(s) in degrees, from -90 to 90:
                a value or a one-dimensional sequence.
            times: A datetime, an iterable of datetimes or a one-dimensional
                ``datetime64`` array (read as UTC).
            epoch: Julian epoch (TT) of the catalogue positions, such as
                ``2016.0``. Required when any of the following is given.
            pm_ra_cosdec_mas_yr: Proper motion in right ascension, including
                the ``cos(dec)`` factor, in mas/yr; see
                ``astrometric_target_at``.
            pm_dec_mas_yr: Proper motion in declination in mas/yr.
            parallax_mas: Parallax in mas.
            radial_velocity_km_s: Radial velocity in km/s.

        Returns:
            ``(N, 3)`` array of unit vectors, GCRS axes, rows in input order.

        Raises:
            ValueError: If a time is outside the ephemeris span, the lengths do
                not match, an argument has more than one dimension, a
                coordinate is not finite or a declination is outside -90 to
                90, a motion is given without ``epoch``, SOFA rejects the
                velocity or fails to converge, or no planetary kernel
                covers the times.
        """

    def astrometric_target_at(
        self,
        ras: float | Sequence[float] | npt.NDArray[np.float64],
        decs: float | Sequence[float] | npt.NDArray[np.float64],
        times: datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time,
        *,
        epoch: float,
        pm_ra_cosdec_mas_yr: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
        pm_dec_mas_yr: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        parallax_mas: float | Sequence[float] | npt.NDArray[np.float64] | None = None,
        radial_velocity_km_s: float
        | Sequence[float]
        | npt.NDArray[np.float64]
        | None = None,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Where catalogue stars are at arbitrary time(s), before light bending and aberration.

        Moves each catalogue position from ``epoch`` to the time along a
        straight line at constant velocity (proper motion, and with a parallax
        the perspective effect of the radial velocity), then displaces it by
        the parallax for the observer's barycentric position at that time. The
        result is the ICRS direction from the observer to the star: pass it to
        constraint evaluation with ``apparent=True``, or to
        ``apparent_target_at``, to add light deflection and aberration.

        ``ras``, ``decs``, ``times`` and the motions are paired row by row; any
        of them may be a single value used for every row. A motion left as
        ``None`` is zero. A star with no (or a non-positive) parallax gets no
        parallax displacement and its radial velocity has no effect.

        Args:
            ras: Catalogue (ICRS) right ascension(s) at ``epoch`` in degrees:
                a value or a one-dimensional sequence.
            decs: Catalogue (ICRS) declination(s) at ``epoch`` in degrees,
                from -90 to 90: a value or a one-dimensional sequence.
            times: A datetime, an iterable of datetimes or a one-dimensional
                ``datetime64`` array (read as UTC).
            epoch: Julian epoch (TT) of the catalogue positions, such as
                ``2016.0``.
            pm_ra_cosdec_mas_yr: Proper motion in right ascension, including
                the ``cos(dec)`` factor, in mas/yr.
            pm_dec_mas_yr: Proper motion in declination in mas/yr.
            parallax_mas: Parallax in mas.
            radial_velocity_km_s: Radial velocity in km/s, positive receding.

        Returns:
            ``(ra, dec)``: two ``(N,)`` arrays in degrees (ICRS), rows in
            input order; right ascension in [0, 360).

        Raises:
            ValueError: If a time is outside the ephemeris span, the lengths do
                not match, an argument has more than one dimension, a value is
                not finite, a declination is outside -90 to 90, SOFA rejects
                the velocity or fails to converge, or a parallax is given
                and no planetary kernel covers the times.
        """

    @property
    def timestamp(self) -> npt.NDArray[np.datetime64]:
        """
        Array of timestamps for the ephemeris.

        Returns a NumPy array of datetime objects (not a list) for efficient indexing.
        This property is cached for performance - repeated access is ~90x faster.
        """

    @property
    def obsgeoloc(self) -> npt.NDArray[np.float64]:  # Returns astropy quantity array
        """Observatory geocentric location for astropy"""

    @property
    def obsgeovel(self) -> npt.NDArray[np.float64]:  # Returns astropy quantity array
        """Observatory geocentric velocity for astropy"""

    @property
    def latitude(self) -> Any:  # Returns astropy.units.Quantity
        """Geodetic latitude as an astropy Quantity array (degrees), one per timestamp"""

    @property
    def latitude_deg(self) -> npt.NDArray[np.float64]:
        """Geodetic latitude in degrees as a raw NumPy array (one per timestamp)"""

    @property
    def latitude_rad(self) -> npt.NDArray[np.float64]:
        """Geodetic latitude in radians as a raw NumPy array (one per timestamp)"""

    @property
    def longitude(self) -> Any:  # Returns astropy.units.Quantity
        """Geodetic longitude as an astropy Quantity array (degrees), one per timestamp"""

    @property
    def longitude_deg(self) -> npt.NDArray[np.float64]:
        """Geodetic longitude in degrees as a raw NumPy array (one per timestamp)"""

    @property
    def longitude_rad(self) -> npt.NDArray[np.float64]:
        """Geodetic longitude in radians as a raw NumPy array (one per timestamp)"""

    @property
    def height(self) -> Any:  # Returns astropy.units.Quantity
        """Geodetic height above the WGS84 ellipsoid as an astropy Quantity array (meters), one per timestamp"""

    @property
    def height_m(self) -> npt.NDArray[np.float64]:
        """Geodetic height above the WGS84 ellipsoid as a raw NumPy array in meters (one per timestamp)"""

    @property
    def height_km(self) -> npt.NDArray[np.float64]:
        """Geodetic height above the WGS84 ellipsoid as a raw NumPy array in kilometers (one per timestamp)"""

    @property
    def sun_radius(self) -> Any:  # Returns astropy.units.Quantity
        """
        Angular radius of the Sun with astropy units (degrees).

        Returns an astropy Quantity with units of degrees.
        This property is cached for performance.

        Returns:
            astropy Quantity array with units of degrees
        """

    @property
    def sun_radius_deg(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Sun as seen from the ground station (in degrees).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.

        Returns:
            NumPy array of angular radii in degrees
        """

    @property
    def moon_radius(self) -> Any:  # Returns astropy.units.Quantity
        """
        Angular radius of the Moon with astropy units (degrees).

        Returns an astropy Quantity with units of degrees.
        This property is cached for performance.

        Returns:
            astropy Quantity array with units of degrees
        """

    @property
    def moon_radius_deg(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Moon as seen from the ground station (in degrees).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.

        Returns:
            NumPy array of angular radii in degrees
        """

    @property
    def earth_radius(self) -> Any:  # Returns astropy.units.Quantity
        """
        Angular radius of the Earth with astropy units (degrees).

        Returns an astropy Quantity with units of degrees.
        This property is cached for performance.

        Returns:
            astropy Quantity array with units of degrees
        """

    @property
    def earth_radius_deg(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Earth as seen from the ground station (in degrees).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.

        Returns:
            NumPy array of angular radii in degrees
        """

    @property
    def sun_radius_rad(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Sun as seen from the ground station (in radians).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.

        Returns:
            NumPy array of angular radii in radians
        """

    @property
    def moon_radius_rad(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Moon as seen from the ground station (in radians).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.

        Returns:
            NumPy array of angular radii in radians
        """

    @property
    def earth_radius_rad(self) -> npt.NDArray[np.float64]:
        """
        Angular radius of the Earth as seen from the ground station (in radians).

        Returns a NumPy array of angular radii for each timestamp.
        Angular radius = arcsin(physical_radius / distance)
        This property is cached for performance.

        Returns:
            NumPy array of angular radii in radians
        """

    @property
    def sun_ra_dec_deg(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Sun in degrees.

        Returns an Nx2 NumPy array where column 0 is RA and column 1 is Dec.
        This property is cached for performance.
        """

    @property
    def moon_ra_dec_deg(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Moon in degrees.

        Returns an Nx2 NumPy array where column 0 is RA and column 1 is Dec.
        This property is cached for performance.
        """

    @property
    def earth_ra_dec_deg(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Earth in degrees.

        Returns an Nx2 NumPy array where column 0 is RA and column 1 is Dec.
        This property is cached for performance.
        """

    @property
    def sun_ra_dec_rad(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Sun in radians.

        Returns an Nx2 NumPy array where column 0 is RA and column 1 is Dec.
        This property is cached for performance.
        """

    @property
    def moon_ra_dec_rad(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Moon in radians.

        Returns an Nx2 NumPy array where column 0 is RA and column 1 is Dec.
        This property is cached for performance.
        """

    @property
    def earth_ra_dec_rad(self) -> npt.NDArray[np.float64]:
        """
        Right Ascension and Declination of the Earth in radians.

        Returns an Nx2 NumPy array where column 0 is RA and column 1 is Dec.
        This property is cached for performance.
        """

    @property
    def sun_ra_deg(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Sun in degrees. Extracts column 0 from sun_ra_dec_deg."""

    @property
    def sun_dec_deg(self) -> npt.NDArray[np.float64]:
        """Declination of the Sun in degrees. Extracts column 1 from sun_ra_dec_deg."""

    @property
    def moon_ra_deg(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Moon in degrees. Extracts column 0 from moon_ra_dec_deg."""

    @property
    def moon_dec_deg(self) -> npt.NDArray[np.float64]:
        """Declination of the Moon in degrees. Extracts column 1 from moon_ra_dec_deg."""

    @property
    def earth_ra_deg(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Earth in degrees. Extracts column 0 from earth_ra_dec_deg."""

    @property
    def earth_dec_deg(self) -> npt.NDArray[np.float64]:
        """Declination of the Earth in degrees. Extracts column 1 from earth_ra_dec_deg."""

    @property
    def sun_ra_rad(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Sun in radians. Extracts column 0 from sun_ra_dec_rad."""

    @property
    def sun_dec_rad(self) -> npt.NDArray[np.float64]:
        """Declination of the Sun in radians. Extracts column 1 from sun_ra_dec_rad."""

    @property
    def moon_ra_rad(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Moon in radians. Extracts column 0 from moon_ra_dec_rad."""

    @property
    def moon_dec_rad(self) -> npt.NDArray[np.float64]:
        """Declination of the Moon in radians. Extracts column 1 from moon_ra_dec_rad."""

    @property
    def earth_ra_rad(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Earth in radians. Extracts column 0 from earth_ra_dec_rad."""

    @property
    def earth_dec_rad(self) -> npt.NDArray[np.float64]:
        """Declination of the Earth in radians. Extracts column 1 from earth_ra_dec_rad."""

    def index(self, time: datetime) -> int:
        """
        Find the index of the closest timestamp to the given datetime.

        Returns the index in the ephemeris timestamp array that is closest to the provided time.
        This can be used to index into any of the ephemeris arrays (positions, velocities, etc.)

        Args:
            time: Python datetime object to find the closest match for

        Returns:
            Index of the closest timestamp

        Raises:
            ValueError: If no timestamps are available in the ephemeris

        Example:
            >>> from datetime import datetime
            >>> eph = GroundEphemeris(...)
            >>> target_time = datetime(2024, 1, 15, 12, 0, 0)
            >>> idx = eph.index(target_time)
            >>> sun_position = eph.sun_pv.position[idx]
        """

    def moon_illumination(self, time_indices: list[int] | None = None) -> list[float]:
        """
        Calculate Moon illumination fraction for all ephemeris times.

        Returns the fraction of the Moon's illuminated surface as seen from the
        spacecraft observer (0.0 = new moon, 1.0 = full moon).

        Args:
            time_indices: Optional indices into ephemeris times (default: all times)

        Returns:
            List of Moon illumination fractions
        """

    @overload
    def get_body_pv(
        self,
        body: list[str] | tuple[str, ...],
        spice_kernel: str | None = ...,
        use_horizons: bool = ...,
        *,
        times: datetime
        | Iterable[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = ...,
        apparent: bool = ...,
    ) -> dict[str, PositionVelocityData]: ...
    @overload
    def get_body_pv(
        self,
        body: str,
        spice_kernel: str | None = ...,
        use_horizons: bool = ...,
        *,
        times: datetime
        | Iterable[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = ...,
        apparent: bool = ...,
    ) -> PositionVelocityData:
        """
        Get position and velocity of a celestial body relative to the observer.

        Args:
            body: Body name or NAIF ID (e.g., 'sun', 'moon', 'earth', '499'),
                or a list or tuple of them. Several bodies are worked out
                from one sampling of the ephemeris, and each result is what
                asking for that body alone returns.
            spice_kernel: Optional path to SPICE kernel
            use_horizons: Geometric queries only: fall back to the JPL
                Horizons API when SPICE fails.
            times: Time(s) to evaluate at instead of the ephemeris grid: a
                datetime, an iterable of datetimes or a one-dimensional
                ``datetime64`` array (read as UTC). Times between grid points
                interpolate the observer as ``gcrs_pv_at`` does; rows follow
                input order.
            apparent: Return the body as it is seen: reception light time,
                solar light deflection and the aberration of the observer's
                barycentric velocity. The directions are those constraints
                use with ``apparent=True``.

        Returns:
            Position (km) and velocity (km/s) in GCRS axes, centred on the
            observer; ``ra_deg``, ``dec_deg`` and ``distance`` give the same
            position as angles and a length. For a list or tuple of bodies, a
            dict of these keyed by the names as they were given.

            With ``apparent=False`` they are geometric. With ``times`` given,
            the Sun, Moon and Earth come from the states the ephemeris holds,
            so the Sun's position is ``sun_pv_at(t).position -
            gcrs_pv_at(t).position``.

            With ``times`` or ``apparent=True``, and no ``spice_kernel``, the
            Sun and Moon are the states computed when the ephemeris was
            built, as for constraints. If no planetary kernel was loaded then
            they are analytic, and stay so after one is loaded: a
            ``UserWarning`` reports it. Rebuild the ephemeris, or pass
            ``spice_kernel``, to read the kernel.

            With ``apparent=True`` the position points where the body's light
            arrives from and its length is the light-time distance: from the
            observer at the requested time to the body where it was when the
            light left it. The velocity is the rate of change of that apparent
            position, which is not the geometric velocity: the aberration
            shift turns with the observer's velocity (several km/s for the Sun
            seen from low orbit). It is a finite difference over half a second
            and takes the observer's acceleration from the interpolated
            ephemeris. Where the stored velocities are the derivative of the
            stored positions, that gives about 2 m/s for the Sun and 2 cm/s
            for the Moon and Earth on a one-minute step in low orbit, less on
            a finer step and more for a more distant body. SGP4 velocities
            are not that derivative, so a ``TLEEphemeris`` does worse and a
            finer step does not help: see the TLE ephemeris guide. It is NaN
            if the ephemeris spans less than a second.

        Raises:
            ValueError: If a time is outside the ephemeris span, the body is
                unknown, or ``apparent=True`` and no planetary kernel covers
                the times.
        """

    def get_body(
        self,
        body: str,
        spice_kernel: str | None = ...,
        use_horizons: bool = ...,
        *,
        apparent: bool = ...,
    ) -> Any:  # Returns astropy.coordinates.SkyCoord
        """
        Get SkyCoord for a celestial body.

        Args:
            body: Name of the body (e.g., 'sun', 'moon', 'earth')
            spice_kernel: Optional path to SPICE kernel
            use_horizons: Geometric queries only: fall back to JPL Horizons.
            apparent: Apply reception light time, solar deflection and observer
                aberration using SPICE. Returns positions without differentials.
                Default False preserves geometric positions.

        Returns:
            astropy.coordinates.SkyCoord object
        """

def init_planetary_ephemeris(
    py_path: str,
) -> None:
    """
    Initialize SPICE planetary ephemeris kernels from file.

    Args:
        py_path: Path to the planetary ephemeris kernel file (SPK)

    Raises:
        RuntimeError: If initialization fails
    """

def download_planetary_ephemeris(
    url: str,
    dest: str,
) -> None:
    """
    Download planetary ephemeris kernel from URL to destination.

    Args:
        url: URL to download the kernel from
        dest: Destination file path

    Raises:
        RuntimeError: If download fails
    """

def ensure_planetary_ephemeris(
    py_path: str | None = None,
    download_if_missing: bool = True,
    spk_url: str | None = None,
    prefer_full: bool = False,
) -> None:
    """
    Ensure planetary ephemeris is available, downloading if necessary.

    Args:
        py_path: Optional explicit path to kernel file
        download_if_missing: If True, download if file not found
        spk_url: Optional custom URL for download
        prefer_full: If True, prefer full DE440 over slim DE440S

    Raises:
        FileNotFoundError: If file not found and download_if_missing=False
        RuntimeError: If download or initialization fails
    """

def is_planetary_ephemeris_initialized() -> bool:
    """
    Check if planetary ephemeris has been initialized.

    Returns:
        True if ephemeris is initialized and ready to use
    """

def get_tai_utc_offset(py_datetime: datetime) -> float | None:
    """
    Get TAI-UTC offset (leap seconds) at the given time.

    Args:
        py_datetime: UTC datetime (naive datetime treated as UTC)

    Returns:
        TAI-UTC offset in seconds, or None if not available
    """

def get_tt_utc_offset(py_datetime: datetime) -> float:
    """
    Get TT-UTC offset (TAI-UTC plus 32.184 s) at the given time.

    Args:
        py_datetime: UTC datetime (naive datetime treated as UTC)

    Returns:
        TT-UTC offset in seconds
    """

def julian_epoch(py_datetime: datetime) -> float:
    """
    Get the Julian epoch in TT at the given time, as a year number.

    Args:
        py_datetime: UTC datetime (naive datetime treated as UTC)

    Returns:
        Julian epoch, e.g. 2016.0 for J2016.0
    """

def get_ut1_utc_offset(py_datetime: datetime) -> float:
    """
    Get UT1-UTC offset at the given time.

    Args:
        py_datetime: UTC datetime (naive datetime treated as UTC)

    Returns:
        UT1-UTC offset in seconds

    Raises:
        RuntimeError: If UT1 provider is not initialized
    """

def is_ut1_available() -> bool:
    """
    Check if UT1 data is available.

    Returns:
        True if UT1 provider is initialized
    """

def init_ut1_provider() -> bool:
    """
    Initialize UT1 provider with IERS data.

    Returns:
        True if initialization succeeded
    """

def get_polar_motion(py_datetime: datetime) -> tuple[float, float]:
    """
    Get polar motion (x, y) at the given time.

    Args:
        py_datetime: UTC datetime (naive datetime treated as UTC)

    Returns:
        Tuple of (x, y) polar motion in arcseconds

    Raises:
        RuntimeError: If EOP provider is not initialized
    """

def is_eop_available() -> bool:
    """
    Check if Earth Orientation Parameters (EOP) data is available.

    Returns:
        True if EOP provider is initialized
    """

def init_eop_provider() -> bool:
    """
    Initialize EOP provider with IERS data.

    Returns:
        True if initialization succeeded
    """

def get_eop_provenance() -> EopProvenance:
    """Return provenance for the exact EOP2 data loaded by each provider."""

def get_cache_dir() -> str:
    """
    Get the cache directory used for storing ephemeris data.

    Returns:
        String path to the cache directory
    """

def fetch_tle(
    *,
    tle: str | None = None,
    norad_id: int | None = None,
    norad_name: str | None = None,
    epoch: datetime | None = None,
    spacetrack_username: str | None = None,
    spacetrack_password: str | None = None,
    epoch_tolerance_days: float | None = None,
    enforce_source: str | None = None,
) -> dict[str, Any]:
    """
    Fetch a TLE from various sources (file, URL, Celestrak, Space-Track.org).

    This is the low-level Rust function. For a higher-level API with Pydantic
    models, use `rust_ephem.fetch_tle()` which returns a `TLERecord` object.

    Args:
        tle: Path to TLE file or URL to download TLE from
        norad_id: NORAD catalog ID to fetch TLE. If Space-Track credentials
            are available, Space-Track is tried first with failover to Celestrak.
        norad_name: Satellite name to fetch TLE from Celestrak
        epoch: Target epoch for Space-Track queries. If not specified,
            current time is used. Space-Track will fetch the TLE with epoch
            closest to this time.
        spacetrack_username: Space-Track.org username (or use SPACETRACK_USERNAME env var)
        spacetrack_password: Space-Track.org password (or use SPACETRACK_PASSWORD env var)
        epoch_tolerance_days: For Space-Track cache: how many days TLE epoch can
            differ from target epoch (default: 4.0 days)
        enforce_source: Enforce use of specific source without failover.
            Must be "celestrak", "spacetrack", or None (default behavior with failover)

    Returns:
        Dict with keys: line1, line2, name (optional), epoch (datetime), source

    Raises:
        ValueError: If no valid TLE source is specified or fetching fails
    """

class RouteResult:
    @property
    def violated(self) -> bool: ...
    @property
    def first_violation(self) -> float | None: ...
    @property
    def waypoint(self) -> tuple[float, float] | None: ...
    @property
    def detour_deg(self) -> float | None: ...
