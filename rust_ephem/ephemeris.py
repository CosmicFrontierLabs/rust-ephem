# Create a type alias that supports isinstance checks
import abc
from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, overload

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from astropy.coordinates import SkyCoord  # type: ignore[import-untyped]
    from astropy.time import Time  # type: ignore[import-untyped]
    from astropy.units import Quantity  # type: ignore[import-untyped]

from ._rust_ephem import (
    FileEphemeris,
    GroundEphemeris,
    OEMEphemeris,
    ParquetEphemeris,
    PositionVelocityData,
    SPICEEphemeris,
    TLEEphemeris,
)


class Ephemeris(abc.ABC):
    """Abstract base class for all Ephemeris types that supports isinstance checks."""

    # Abstract properties that all ephemeris types must have
    @property
    @abc.abstractmethod
    def timestamp(self) -> npt.NDArray[np.datetime64]:
        """Array of timestamps for the ephemeris."""
        ...

    @property
    @abc.abstractmethod
    def gcrs_pv(self) -> PositionVelocityData:
        """Position and velocity data in GCRS frame."""
        ...

    @property
    @abc.abstractmethod
    def itrs_pv(self) -> PositionVelocityData:
        """Position and velocity data in ITRS (Earth-fixed) frame."""
        ...

    @property
    @abc.abstractmethod
    def itrs(self) -> "SkyCoord":
        """SkyCoord object in ITRS frame."""
        ...

    @property
    @abc.abstractmethod
    def gcrs(self) -> "SkyCoord":
        """SkyCoord object in GCRS frame."""
        ...

    @property
    @abc.abstractmethod
    def earth(self) -> "SkyCoord":
        """SkyCoord object for Earth position relative to observer."""
        ...

    @property
    @abc.abstractmethod
    def sun(self) -> "SkyCoord":
        """SkyCoord object for Sun position relative to observer."""
        ...

    @property
    @abc.abstractmethod
    def moon(self) -> "SkyCoord":
        """SkyCoord object for Moon position relative to observer."""
        ...

    @property
    @abc.abstractmethod
    def sun_pv(self) -> PositionVelocityData:
        """Sun position and velocity in GCRS frame."""
        ...

    @property
    @abc.abstractmethod
    def moon_pv(self) -> PositionVelocityData:
        """Moon position and velocity in GCRS frame."""
        ...

    @abc.abstractmethod
    def gcrs_pv_at(
        self, times: "datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time"
    ) -> PositionVelocityData:
        """Observer GCRS position/velocity at arbitrary time(s).

        Grid times return the ``gcrs_pv`` rows unchanged; times between grid
        points use the same cubic Hermite interpolation as constraint
        evaluation. Rows follow input order. Raises ``ValueError`` for times
        outside the ephemeris span.
        """
        ...

    @abc.abstractmethod
    def itrs_pv_at(
        self, times: "datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time"
    ) -> PositionVelocityData:
        """Observer ITRS position/velocity at arbitrary time(s); see ``gcrs_pv_at``."""
        ...

    @abc.abstractmethod
    def sun_pv_at(
        self, times: "datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time"
    ) -> PositionVelocityData:
        """Sun GCRS position/velocity at arbitrary time(s); see ``gcrs_pv_at``."""
        ...

    @abc.abstractmethod
    def moon_pv_at(
        self, times: "datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time"
    ) -> PositionVelocityData:
        """Moon GCRS position/velocity at arbitrary time(s); see ``gcrs_pv_at``."""
        ...

    @overload
    def get_body_pv(
        self,
        body: str,
        spice_kernel: str | None = None,
        use_horizons: bool = False,
        *,
        times: "datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time | None" = None,
        apparent: bool = False,
    ) -> PositionVelocityData: ...

    @overload
    def get_body_pv(
        self,
        body: list[str] | tuple[str, ...],
        spice_kernel: str | None = None,
        use_horizons: bool = False,
        *,
        times: "datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time | None" = None,
        apparent: bool = False,
    ) -> dict[str, PositionVelocityData]: ...

    @abc.abstractmethod
    def get_body_pv(
        self,
        body: str | list[str] | tuple[str, ...],
        spice_kernel: str | None = None,
        use_horizons: bool = False,
        *,
        times: "datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time | None" = None,
        apparent: bool = False,
    ) -> PositionVelocityData | dict[str, PositionVelocityData]:
        """Position (km) and velocity (km/s) of a body relative to the observer.

        GCRS axes. By default the states are geometric and on the ephemeris
        grid. ``times`` evaluates at arbitrary time(s) instead, interpolating
        the observer as ``gcrs_pv_at`` does. ``apparent=True`` returns the body
        as it is seen (reception light time, solar light deflection, observer
        aberration), in the directions constraints use with ``apparent=True``.

        Args:
            body: Body name or NAIF ID (``"sun"``, ``"moon"``, ``"earth"``,
                ``"499"``), or a list or tuple of these. Several bodies return
                a dictionary keyed by the supplied names or IDs.
            spice_kernel: Optional path to a SPICE kernel to read the body from.
            use_horizons: Geometric queries only: fall back to the JPL Horizons
                API when SPICE fails.
            times: A datetime, an iterable of datetimes or a one-dimensional
                ``datetime64`` array (read as UTC), or an astropy ``Time``.
            apparent: Return the apparent state.

        Raises:
            ValueError: If a time is outside the ephemeris span or the body is
                unknown.
        """
        ...

    @abc.abstractmethod
    def apparent_target_at(
        self,
        ras: float | Sequence[float] | npt.NDArray[np.float64],
        decs: float | Sequence[float] | npt.NDArray[np.float64],
        times: "datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time",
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
        ...

    @abc.abstractmethod
    def astrometric_target_at(
        self,
        ras: float | Sequence[float] | npt.NDArray[np.float64],
        decs: float | Sequence[float] | npt.NDArray[np.float64],
        times: "datetime | Iterable[datetime] | npt.NDArray[np.datetime64] | Time",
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
        ...

    @property
    @abc.abstractmethod
    def obsgeoloc(self) -> npt.NDArray[np.float64]:
        """Observer geocentric location (GCRS position)."""
        ...

    @property
    @abc.abstractmethod
    def obsgeovel(self) -> npt.NDArray[np.float64]:
        """Observer geocentric velocity (GCRS velocity)."""
        ...

    @property
    @abc.abstractmethod
    def latitude(self) -> "Quantity":
        """Geodetic latitude as an astropy Quantity array (degrees)."""
        ...

    @property
    @abc.abstractmethod
    def latitude_deg(self) -> npt.NDArray[np.float64]:
        """Geodetic latitude in degrees as a raw NumPy array."""
        ...

    @property
    @abc.abstractmethod
    def latitude_rad(self) -> npt.NDArray[np.float64]:
        """Geodetic latitude in radians as a raw NumPy array."""
        ...

    @property
    @abc.abstractmethod
    def longitude(self) -> "Quantity":
        """Geodetic longitude as an astropy Quantity array (degrees)."""
        ...

    @property
    @abc.abstractmethod
    def longitude_deg(self) -> npt.NDArray[np.float64]:
        """Geodetic longitude in degrees as a raw NumPy array."""
        ...

    @property
    @abc.abstractmethod
    def longitude_rad(self) -> npt.NDArray[np.float64]:
        """Geodetic longitude in radians as a raw NumPy array."""
        ...

    @property
    @abc.abstractmethod
    def height(self) -> "Quantity":
        """Geodetic height above the WGS84 ellipsoid as an astropy Quantity array (meters)."""
        ...

    @property
    @abc.abstractmethod
    def height_m(self) -> npt.NDArray[np.float64]:
        """Geodetic height above the WGS84 ellipsoid as a raw NumPy array in meters."""
        ...

    @property
    @abc.abstractmethod
    def height_km(self) -> npt.NDArray[np.float64]:
        """Geodetic height above the WGS84 ellipsoid as a raw NumPy array in kilometers."""
        ...

    @property
    @abc.abstractmethod
    def sun_radius(self) -> "Quantity":
        """Angular radius of the Sun with astropy units (degrees)."""
        ...

    @property
    @abc.abstractmethod
    def sun_radius_deg(self) -> npt.NDArray[np.float64]:
        """Angular radius of the Sun as seen from the observer (in degrees)."""
        ...

    @property
    @abc.abstractmethod
    def moon_radius(self) -> "Quantity":
        """Angular radius of the Moon with astropy units (degrees)."""
        ...

    @property
    @abc.abstractmethod
    def moon_radius_deg(self) -> npt.NDArray[np.float64]:
        """Angular radius of the Moon as seen from the observer (in degrees)."""
        ...

    @property
    @abc.abstractmethod
    def earth_radius(self) -> "Quantity":
        """Angular radius of the Earth with astropy units (degrees)."""
        ...

    @property
    @abc.abstractmethod
    def earth_radius_deg(self) -> npt.NDArray[np.float64]:
        """Angular radius of the Earth as seen from the observer (in degrees)."""
        ...

    @property
    @abc.abstractmethod
    def sun_radius_rad(self) -> npt.NDArray[np.float64]:
        """Angular radius of the Sun as seen from the observer (in radians)."""
        ...

    @property
    @abc.abstractmethod
    def moon_radius_rad(self) -> npt.NDArray[np.float64]:
        """Angular radius of the Moon as seen from the observer (in radians)."""
        ...

    @property
    @abc.abstractmethod
    def earth_radius_rad(self) -> npt.NDArray[np.float64]:
        """Angular radius of the Earth as seen from the observer (in radians)."""
        ...

    @abc.abstractmethod
    def index(self, time: datetime) -> int:
        """Find the index of the closest timestamp to the given datetime."""
        ...

    @property
    @abc.abstractmethod
    def begin(self) -> datetime:
        """Start time of the ephemeris."""
        ...

    @property
    @abc.abstractmethod
    def end(self) -> datetime:
        """End time of the ephemeris."""
        ...

    @property
    @abc.abstractmethod
    def step_size(self) -> int:
        """Time step size in seconds between ephemeris points."""
        ...

    @property
    @abc.abstractmethod
    def polar_motion(self) -> bool:
        """Whether polar motion corrections are applied."""
        ...

    @property
    @abc.abstractmethod
    def sun_ra_dec_deg(self) -> npt.NDArray[np.float64]:
        """Right Ascension and Declination of the Sun in degrees.

        Provides a convenient Nx2 NumPy array with celestial coordinates of the Sun
        relative to the observer (spacecraft or ground station) in the GCRS frame.

        Returns:
            Nx2 NumPy array where:
                - Column 0: Right Ascension in degrees [0, 360)
                - Column 1: Declination in degrees [-90, 90]
                - N is the number of timestamps in the ephemeris

        Note:
            This property is cached for performance. Subsequent accesses return
            the same array without recomputation.

        Example:
            >>> ra_dec = ephem.sun_ra_dec_deg
            >>> ra = ra_dec[:, 0]   # All RA values
            >>> dec = ra_dec[:, 1]  # All Dec values
        """
        ...

    @property
    @abc.abstractmethod
    def moon_ra_dec_deg(self) -> npt.NDArray[np.float64]:
        """Right Ascension and Declination of the Moon in degrees.

        Provides a convenient Nx2 NumPy array with celestial coordinates of the Moon
        relative to the observer (spacecraft or ground station) in the GCRS frame.

        Returns:
            Nx2 NumPy array where:
                - Column 0: Right Ascension in degrees [0, 360)
                - Column 1: Declination in degrees [-90, 90]
                - N is the number of timestamps in the ephemeris

        Note:
            This property is cached for performance. Subsequent accesses return
            the same array without recomputation.

        Example:
            >>> ra_dec = ephem.moon_ra_dec_deg
            >>> ra = ra_dec[:, 0]   # All RA values
            >>> dec = ra_dec[:, 1]  # All Dec values
        """
        ...

    @property
    @abc.abstractmethod
    def earth_ra_dec_deg(self) -> npt.NDArray[np.float64]:
        """Right Ascension and Declination of the Earth in degrees.

        Provides a convenient Nx2 NumPy array with celestial coordinates of the Earth
        relative to the observer (spacecraft). For GroundEphemeris, this represents
        the ground station's own position.

        Returns:
            Nx2 NumPy array where:
                - Column 0: Right Ascension in degrees [0, 360)
                - Column 1: Declination in degrees [-90, 90]
                - N is the number of timestamps in the ephemeris

        Note:
            This property is cached for performance. Subsequent accesses return
            the same array without recomputation.

        Example:
            >>> ra_dec = ephem.earth_ra_dec_deg
            >>> ra = ra_dec[:, 0]   # All RA values
            >>> dec = ra_dec[:, 1]  # All Dec values
        """
        ...

    @property
    @abc.abstractmethod
    def sun_ra_dec_rad(self) -> npt.NDArray[np.float64]:
        """Right Ascension and Declination of the Sun in radians.

        Provides a convenient Nx2 NumPy array with celestial coordinates of the Sun
        relative to the observer (spacecraft or ground station) in the GCRS frame.

        Returns:
            Nx2 NumPy array where:
                - Column 0: Right Ascension in radians [0, 2π)
                - Column 1: Declination in radians [-π/2, π/2]
                - N is the number of timestamps in the ephemeris

        Note:
            This property is cached for performance. Subsequent accesses return
            the same array without recomputation.

        Example:
            >>> ra_dec = ephem.sun_ra_dec_rad
            >>> ra = ra_dec[:, 0]   # All RA values
            >>> dec = ra_dec[:, 1]  # All Dec values
        """
        ...

    @property
    @abc.abstractmethod
    def moon_ra_dec_rad(self) -> npt.NDArray[np.float64]:
        """Right Ascension and Declination of the Moon in radians.

        Provides a convenient Nx2 NumPy array with celestial coordinates of the Moon
        relative to the observer (spacecraft or ground station) in the GCRS frame.

        Returns:
            Nx2 NumPy array where:
                - Column 0: Right Ascension in radians [0, 2π)
                - Column 1: Declination in radians [-π/2, π/2]
                - N is the number of timestamps in the ephemeris

        Note:
            This property is cached for performance. Subsequent accesses return
            the same array without recomputation.

        Example:
            >>> ra_dec = ephem.moon_ra_dec_rad
            >>> ra = ra_dec[:, 0]   # All RA values
            >>> dec = ra_dec[:, 1]  # All Dec values
        """
        ...

    @property
    @abc.abstractmethod
    def earth_ra_dec_rad(self) -> npt.NDArray[np.float64]:
        """Right Ascension and Declination of the Earth in radians.

        Provides a convenient Nx2 NumPy array with celestial coordinates of the Earth
        relative to the observer (spacecraft). For GroundEphemeris, this represents
        the ground station's own position.

        Returns:
            Nx2 NumPy array where:
                - Column 0: Right Ascension in radians [0, 2π)
                - Column 1: Declination in radians [-π/2, π/2]
                - N is the number of timestamps in the ephemeris

        Note:
            This property is cached for performance. Subsequent accesses return
            the same array without recomputation.

        Example:
            >>> ra_dec = ephem.earth_ra_dec_rad
            >>> ra = ra_dec[:, 0]   # All RA values
            >>> dec = ra_dec[:, 1]  # All Dec values
        """
        ...

    @property
    @abc.abstractmethod
    def sun_ra_deg(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Sun in degrees.

        Convenience property that extracts just the RA column from sun_ra_dec_deg.

        Returns:
            1D NumPy array of Right Ascension values in degrees [0, 360)
        """
        ...

    @property
    @abc.abstractmethod
    def sun_dec_deg(self) -> npt.NDArray[np.float64]:
        """Declination of the Sun in degrees.

        Convenience property that extracts just the Dec column from sun_ra_dec_deg.

        Returns:
            1D NumPy array of Declination values in degrees [-90, 90]
        """
        ...

    @property
    @abc.abstractmethod
    def moon_ra_deg(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Moon in degrees.

        Convenience property that extracts just the RA column from moon_ra_dec_deg.

        Returns:
            1D NumPy array of Right Ascension values in degrees [0, 360)
        """
        ...

    @property
    @abc.abstractmethod
    def moon_dec_deg(self) -> npt.NDArray[np.float64]:
        """Declination of the Moon in degrees.

        Convenience property that extracts just the Dec column from moon_ra_dec_deg.

        Returns:
            1D NumPy array of Declination values in degrees [-90, 90]
        """
        ...

    @property
    @abc.abstractmethod
    def earth_ra_deg(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Earth in degrees.

        Convenience property that extracts just the RA column from earth_ra_dec_deg.

        Returns:
            1D NumPy array of Right Ascension values in degrees [0, 360)
        """
        ...

    @property
    @abc.abstractmethod
    def earth_dec_deg(self) -> npt.NDArray[np.float64]:
        """Declination of the Earth in degrees.

        Convenience property that extracts just the Dec column from earth_ra_dec_deg.

        Returns:
            1D NumPy array of Declination values in degrees [-90, 90]
        """
        ...

    @property
    @abc.abstractmethod
    def sun_ra_rad(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Sun in radians.

        Convenience property that extracts just the RA column from sun_ra_dec_rad.

        Returns:
            1D NumPy array of Right Ascension values in radians [0, 2π)
        """
        ...

    @property
    @abc.abstractmethod
    def sun_dec_rad(self) -> npt.NDArray[np.float64]:
        """Declination of the Sun in radians.

        Convenience property that extracts just the Dec column from sun_ra_dec_rad.

        Returns:
            1D NumPy array of Declination values in radians [-π/2, π/2]
        """
        ...

    @property
    @abc.abstractmethod
    def moon_ra_rad(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Moon in radians.

        Convenience property that extracts just the RA column from moon_ra_dec_rad.

        Returns:
            1D NumPy array of Right Ascension values in radians [0, 2π)
        """
        ...

    @property
    @abc.abstractmethod
    def moon_dec_rad(self) -> npt.NDArray[np.float64]:
        """Declination of the Moon in radians.

        Convenience property that extracts just the Dec column from moon_ra_dec_rad.

        Returns:
            1D NumPy array of Declination values in radians [-π/2, π/2]
        """
        ...

    @property
    @abc.abstractmethod
    def earth_ra_rad(self) -> npt.NDArray[np.float64]:
        """Right Ascension of the Earth in radians.

        Convenience property that extracts just the RA column from earth_ra_dec_rad.

        Returns:
            1D NumPy array of Right Ascension values in radians [0, 2π)
        """
        ...

    @property
    @abc.abstractmethod
    def earth_dec_rad(self) -> npt.NDArray[np.float64]:
        """Declination of the Earth in radians.

        Convenience property that extracts just the Dec column from earth_ra_dec_rad.

        Returns:
            1D NumPy array of Declination values in radians [-π/2, π/2]
        """
        ...


# Register all concrete ephemeris classes as virtual subclasses
Ephemeris.register(TLEEphemeris)
Ephemeris.register(SPICEEphemeris)
Ephemeris.register(OEMEphemeris)
Ephemeris.register(GroundEphemeris)
Ephemeris.register(FileEphemeris)
Ephemeris.register(ParquetEphemeris)


# Also create a Union type for type checking
EphemerisType = (
    TLEEphemeris
    | SPICEEphemeris
    | OEMEphemeris
    | GroundEphemeris
    | FileEphemeris
    | ParquetEphemeris
)
