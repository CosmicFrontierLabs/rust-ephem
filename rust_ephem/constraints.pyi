"""
Pydantic models for constraint configuration

This module provides type-safe configuration models for constraints
using Pydantic. These models can be serialized to/from JSON and used
to configure the Rust constraint evaluators.
"""

from collections.abc import Sequence
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Literal, SupportsFloat, TypeAlias, overload

import numpy as np
import numpy.typing as npt
from astropy.time import Time  # type: ignore[import-untyped]
from pydantic import BaseModel, TypeAdapter
from typing_extensions import Self

from ._rust_ephem import ElementwiseResult as ElementwiseResult
from ._rust_ephem import GridResult as GridResult
from ._rust_ephem import RouteResult as RouteResult
from .ephemeris import Ephemeris

DEFAULT_N_POINTS: int
DEFAULT_N_ROLL_SAMPLES: int

from rust_ephem import VisibilityWindow

class RollReference(str, Enum):
    SUN = "sun"
    NORTH = "north"

class ConstraintViolation(BaseModel):
    """A time window where a constraint was violated."""

    start_time: datetime
    end_time: datetime
    max_severity: float
    description: str

class ConstraintResult(BaseModel):
    """Result of constraint evaluation containing all violations."""

    violations: list[ConstraintViolation]
    all_satisfied: bool
    constraint_name: str

    @property
    def timestamps(self) -> npt.NDArray[np.datetime64] | list[datetime]: ...
    @property
    def constraint_array(self) -> list[bool]: ...
    @property
    def constraint_values(self) -> dict[str, npt.NDArray[np.float64]]: ...
    @property
    def cause_value_keys(self) -> dict[str, list[str]]: ...
    @property
    def visibility(self) -> list[VisibilityWindow]: ...
    def total_violation_duration(self) -> float: ...
    def in_constraint(self, time: datetime) -> bool: ...

class VisibilityWindowResult(BaseModel):
    start_time: datetime
    end_time: datetime
    duration_seconds: float
    start_cause: list[str] | None = None
    end_cause: list[str] | None = None

class MovingVisibilityResult(BaseModel):
    timestamps: list[datetime]
    ras: list[float]
    decs: list[float]
    constraint_array: list[bool]
    visibility_flags: list[bool]
    visibility: list[VisibilityWindowResult]
    all_satisfied: bool
    constraint_name: str
    constraint_values: dict[str, list[float]] = ...
    cause_value_keys: dict[str, list[str]] = ...

ConstraintStatus: TypeAlias = Literal["required", "preferred"]

class RustConstraintMixin(BaseModel):
    """Base class for Rust constraint configurations"""

    status: ConstraintStatus = "required"
    @property
    def is_required(self) -> bool: ...
    @property
    def is_preferred(self) -> bool: ...
    def as_required(self) -> Self: ...
    def as_preferred(self) -> Self: ...
    def with_site_conditions(
        self, conditions: SiteCondition | Sequence[SiteCondition]
    ) -> Self: ...
    def with_sky_brightness(
        self, sky: SkyBrightness | Sequence[SkyBrightness]
    ) -> Self: ...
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
    def to_toml(self) -> str: ...
    def to_toml_file(self, path: str | Path) -> None: ...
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
    ) -> ConstraintResult: ...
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
    ) -> list[ConstraintResult]: ...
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
    ) -> npt.NDArray[np.bool_]: ...
    @overload
    def violated_count(
        self,
        ephemeris: Ephemeris,
        target_ras: Sequence[float] | npt.ArrayLike,
        target_decs: Sequence[float] | npt.ArrayLike,
        times: datetime
        | Sequence[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = None,
        indices: int | list[int] | None = None,
        target_rolls: Sequence[float | None] | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
        fraction: Literal[False] = False,
    ) -> npt.NDArray[np.int64]: ...
    @overload
    def violated_count(
        self,
        ephemeris: Ephemeris,
        target_ras: Sequence[float] | npt.ArrayLike,
        target_decs: Sequence[float] | npt.ArrayLike,
        times: datetime
        | Sequence[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = None,
        indices: int | list[int] | None = None,
        target_rolls: Sequence[float | None] | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
        *,
        fraction: Literal[True],
    ) -> npt.NDArray[np.float64]: ...
    def visibility_windows(
        self,
        ephemeris: Ephemeris,
        target_ras: Sequence[float] | npt.ArrayLike,
        target_decs: Sequence[float] | npt.ArrayLike,
        times: datetime
        | Sequence[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = None,
        indices: int | list[int] | None = None,
        target_rolls: Sequence[float | None] | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
    ) -> list[npt.NDArray[np.int64]]: ...
    def in_constraint_elementwise(
        self,
        ephemeris: Ephemeris,
        target_ras: Sequence[SupportsFloat] | npt.ArrayLike,
        target_decs: Sequence[SupportsFloat] | npt.ArrayLike,
        times: datetime
        | Sequence[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = None,
        target_rolls: Sequence[float | None] | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
        roll_offsets: Sequence[float | None] | None = None,
    ) -> npt.NDArray[np.bool_]: ...
    def evaluate_elementwise(
        self,
        ephemeris: Ephemeris,
        target_ras: Sequence[SupportsFloat] | npt.ArrayLike,
        target_decs: Sequence[SupportsFloat] | npt.ArrayLike,
        times: datetime
        | Sequence[datetime]
        | npt.NDArray[np.datetime64]
        | Time
        | None = None,
        target_rolls: Sequence[float | None] | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
        roll_offsets: Sequence[float | None] | None = None,
    ) -> ElementwiseResult: ...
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
    ) -> GridResult: ...
    def in_constraint(
        self,
        time: datetime | list[datetime] | npt.NDArray[np.datetime64] | Time,
        ephemeris: Ephemeris,
        target_ra: float,
        target_dec: float,
        target_roll: float | None = None,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        apparent: bool = False,
    ) -> bool | list[bool]: ...
    def roll_range(
        self,
        time: datetime,
        ephemeris: Ephemeris,
        target_ra: float,
        target_dec: float,
        n_roll_samples: int = 360,
    ) -> list[tuple[float, float]]: ...
    def instantaneous_field_of_regard(
        self,
        ephemeris: Ephemeris,
        time: datetime | None = None,
        index: int | None = None,
        n_points: int = DEFAULT_N_POINTS,
        n_roll_samples: int = DEFAULT_N_ROLL_SAMPLES,
        target_roll: float | None = None,
        apparent: bool = False,
    ) -> float: ...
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
        """
        Evaluate constraint for a moving body (varying RA/Dec over time).

        Performance:
            The constraint evaluation itself is highly optimized (~0.3 µs per timestamp).
            When using `body=`, each call fetches positions from SPICE (~80ms for 10k timestamps).
            For best performance with multiple constraints, pre-fetch coordinates once::

                # FAST: Pre-fetch once
                skycoord = ephem.get_body("Jupiter")
                ras, decs = list(skycoord.ra.deg), list(skycoord.dec.deg)
                result1 = sun_c.evaluate_moving_body(ephem, target_ras=ras, target_decs=decs)
                result2 = moon_c.evaluate_moving_body(ephem, target_ras=ras, target_decs=decs)

                # SLOWER: Re-fetches each call
                result1 = sun_c.evaluate_moving_body(ephem, body="Jupiter")
                result2 = moon_c.evaluate_moving_body(ephem, body="Jupiter")
        """
    def and_(self, other: ConstraintConfig) -> AndConstraint: ...
    def or_(self, other: ConstraintConfig) -> OrConstraint: ...
    def xor_(self, other: ConstraintConfig) -> XorConstraint: ...
    def at_least(
        self, min_violated: int, *others: ConstraintConfig
    ) -> AtLeastConstraint: ...
    def not_(self) -> NotConstraint: ...
    def boresight_offset(
        self,
        roll_deg: float = 0.0,
        roll_clockwise: bool = False,
        roll_reference: RollReference = RollReference.NORTH,
        pitch_deg: float = 0.0,
        yaw_deg: float = 0.0,
        twist_deg: float = 0.0,
    ) -> BoresightOffsetConstraint: ...
    def __and__(self, other: ConstraintConfig) -> AndConstraint: ...
    def __or__(self, other: ConstraintConfig) -> OrConstraint: ...
    def __xor__(self, other: ConstraintConfig) -> XorConstraint: ...
    def __invert__(self) -> NotConstraint: ...

class SunConstraint(RustConstraintMixin):
    type: Literal["sun"] = "sun"
    min_angle: float
    max_angle: float | None = None

class EarthLimbConstraint(RustConstraintMixin):
    type: Literal["earth_limb"] = "earth_limb"
    min_angle: float
    max_angle: float | None = None
    include_refraction: bool = False
    horizon_dip: bool = False

class BodyConstraint(RustConstraintMixin):
    type: Literal["body"] = "body"
    body: str
    min_angle: float | None = None
    max_angle: float | None = None
    fov_polygon: list[tuple[float, float]] | None = None
    roll_deg: float | None = None

class MoonConstraint(RustConstraintMixin):
    type: Literal["moon"] = "moon"
    min_angle: float
    max_angle: float | None = None
    from_limb: bool = False

class MoonLimbConstraint(RustConstraintMixin):
    type: Literal["moon_limb"] = "moon_limb"
    min_angle: float
    max_angle: float | None = None

class EclipseConstraint(RustConstraintMixin):
    type: Literal["eclipse"] = "eclipse"
    umbra_only: bool = True

class DaytimeConstraint(RustConstraintMixin):
    type: Literal["daytime"] = "daytime"
    twilight: Literal["civil", "nautical", "astronomical", "none"] = "civil"
    max_sun_altitude: float | None = None

class LSTConstraint(RustConstraintMixin):
    type: Literal["lst"] = "lst"
    start_hours: float
    end_hours: float

class MoonAltitudeConstraint(RustConstraintMixin):
    type: Literal["moon_altitude"] = "moon_altitude"
    min_altitude: float | None = None
    max_altitude: float | None = None

class AirmassConstraint(RustConstraintMixin):
    type: Literal["airmass"] = "airmass"
    min_airmass: float | None = None
    max_airmass: float

class MoonPhaseConstraint(RustConstraintMixin):
    type: Literal["moon_phase"] = "moon_phase"
    min_illumination: float | None = None
    max_illumination: float
    min_distance: float | None = None
    max_distance: float | None = None
    enforce_when_below_horizon: bool = False
    moon_visibility: Literal["full", "partial"] = "full"
    horizon_altitude: float = 0.0

class SAAConstraint(RustConstraintMixin):
    type: Literal["saa"] = "saa"
    polygon: list[tuple[float, float]]

TransparencyLevel: TypeAlias = Literal["thin_cloud", "clear", "photometric"]

class SiteCondition(BaseModel):
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    seeing_arcsec: float | None = None
    transparency: TransparencyLevel | None = None
    pwv_mm: float | None = None
    site: str | None = None
    source: Literal["measured", "forecast"] | None = None

class SiteConditionsConstraint(RustConstraintMixin):
    type: Literal["site_conditions"] = "site_conditions"
    max_seeing_arcsec: float | None = None
    min_transparency: TransparencyLevel | None = None
    max_pwv_mm: float | None = None
    site: str | None = None
    without_samples: Literal["raise", "pass"] = "raise"
    @property
    def samples(self) -> tuple[SiteCondition, ...]: ...

class AltAzConstraint(RustConstraintMixin):
    type: Literal["alt_az"] = "alt_az"
    min_altitude: float | None = None
    max_altitude: float | None = None
    min_azimuth: float | None = None
    max_azimuth: float | None = None
    polygon: list[tuple[float, float]] | None = None

class SolarRollConstraint(RustConstraintMixin):
    type: Literal["solar_roll"] = "solar_roll"
    tolerance_deg: float
    panel_normal: tuple[float, float, float] = (0.0, 1.0, 0.0)
    roll_deg: float | None = None

class SkyBrightness(BaseModel):
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    band: str
    sky_mag_arcsec2: float | None = None
    sky_brightness: float | None = None
    zodi_brightness: float | None = None
    ra_deg: float | None = None
    dec_deg: float | None = None
    radius_deg: float | None = None
    source: Literal["measured", "forecast", "model"] | None = None

class SkyBackgroundConstraint(RustConstraintMixin):
    type: Literal["sky_background"] = "sky_background"
    band: str
    min_sky_mag_arcsec2: float | None = None
    max_zodi_ratio: float | None = None
    zodi_reference: Literal["sample", "constant"] = "sample"
    zodi_reference_brightness: float | None = None
    brightness_unit: str | None = None
    without_samples: Literal["raise", "pass"] = "raise"
    @property
    def samples(self) -> tuple[SkyBrightness, ...]: ...

class OrbitRamConstraint(RustConstraintMixin):
    type: Literal["orbit_ram"] = "orbit_ram"
    min_angle: float
    max_angle: float | None = None

class OrbitPoleConstraint(RustConstraintMixin):
    type: Literal["orbit_pole"] = "orbit_pole"
    min_angle: float
    max_angle: float | None = None
    earth_limb_pole: bool = False

class AndConstraint(RustConstraintMixin):
    type: Literal["and"] = "and"
    constraints: list[ConstraintConfig]

class OrConstraint(RustConstraintMixin):
    type: Literal["or"] = "or"
    constraints: list[ConstraintConfig]

class XorConstraint(RustConstraintMixin):
    type: Literal["xor"] = "xor"
    constraints: list[ConstraintConfig]

class AtLeastConstraint(RustConstraintMixin):
    type: Literal["at_least"] = "at_least"
    min_violated: int
    constraints: list[ConstraintConfig]

class NotConstraint(RustConstraintMixin):
    type: Literal["not"] = "not"
    constraint: ConstraintConfig

class BoresightOffsetConstraint(RustConstraintMixin):
    type: Literal["boresight_offset"] = "boresight_offset"
    constraint: ConstraintConfig
    roll_deg: float = 0.0
    roll_clockwise: bool = False
    roll_reference: RollReference = ...
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    twist_deg: float = 0.0

class BrightStarConstraint(RustConstraintMixin):
    type: Literal["bright_star"] = "bright_star"
    stars: list[tuple[float, float]]
    fov_radius: float | None = None
    fov_polygon: list[tuple[float, float]] | None = None
    roll_deg: float | None = None

class PointSourceTransmittance(BaseModel):
    off_axis_deg: list[float]
    azimuth_deg: list[float]
    log10_pst: list[list[float | None]]
    azimuth_symmetric: bool = True
    @classmethod
    def from_pst(
        cls,
        off_axis_deg: npt.ArrayLike,
        azimuth_deg: npt.ArrayLike,
        pst: npt.ArrayLike,
        azimuth_symmetric: bool = True,
    ) -> PointSourceTransmittance: ...

class StrayLightStatus(int, Enum):
    OK = 0
    DARK = 1
    IN_FIELD = 2
    FIRST_CELL = 3
    UNCONVERGED = 4
    OCCULTED = 5
    @property
    def is_valid(self) -> bool: ...
    @property
    def label(self) -> str: ...
    @classmethod
    def labels(cls, values: npt.ArrayLike) -> npt.NDArray[np.str_]: ...

class StrayLightConstraint(RustConstraintMixin):
    type: Literal["stray_light"] = "stray_light"
    pst: PointSourceTransmittance
    conversion_factor: float
    max_ratio: float = 3.0
    roll_offset_deg: float = 0.0
    sun_azimuth_deg: float = 0.0
    zodi: Literal["constant", "table"] = "constant"
    zodi_v_mag_arcsec2: float = 22.5
    in_field_deg: float = 0.3
    earth_albedo: float = 0.24
    sun_v_mag_1au: float = -26.74
    moon_v_mag_full: float = -12.73

ConstraintConfig: TypeAlias = (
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
    | SAAConstraint
    | SiteConditionsConstraint
    | AltAzConstraint
    | OrbitRamConstraint
    | SkyBackgroundConstraint
    | OrbitPoleConstraint
    | AndConstraint
    | OrConstraint
    | XorConstraint
    | AtLeastConstraint
    | NotConstraint
    | BoresightOffsetConstraint
    | BrightStarConstraint
)
CombinedConstraintConfig: TypeAdapter[ConstraintConfig]
ConstraintListConfig: TypeAdapter[list[ConstraintConfig]]
