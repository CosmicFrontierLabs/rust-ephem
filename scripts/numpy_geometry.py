"""NumPy reference calculations for benchmark_geometry.py. Angles are in degrees."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def _wrap_360(angle_deg: FloatArray) -> FloatArray:
    """Wrap angles into [0, 360)."""
    wrapped = np.mod(angle_deg, 360.0)
    # A tiny negative angle rounds up to exactly 360.
    return np.where(wrapped >= 360.0, 0.0, wrapped)


def _local_axes(
    ra_deg: npt.ArrayLike, dec_deg: npt.ArrayLike
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Unit vectors along the line of sight, local east and local north."""
    ra, dec = np.broadcast_arrays(
        np.radians(np.asarray(ra_deg, dtype=np.float64)),
        np.radians(np.asarray(dec_deg, dtype=np.float64)),
    )
    sin_ra, cos_ra = np.sin(ra), np.cos(ra)
    sin_dec, cos_dec = np.sin(dec), np.cos(dec)
    sight = np.stack([cos_dec * cos_ra, cos_dec * sin_ra, sin_dec], axis=-1)
    east = np.stack([-sin_ra, cos_ra, np.zeros_like(ra)], axis=-1)
    north = np.stack([-sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec], axis=-1)
    return sight, east, north


def radec_to_unit_vector(ra_deg: npt.ArrayLike, dec_deg: npt.ArrayLike) -> FloatArray:
    """Unit vectors, shape ``(..., 3)``, toward the given RA and Dec."""
    return _local_axes(ra_deg, dec_deg)[0]


def unit_vector_to_radec(vectors: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    """RA in [0, 360) and Dec of vectors of shape ``(..., 3)``.

    The vectors need not be normalised. RA is 0 at a pole.
    """
    v = np.asarray(vectors, dtype=np.float64)
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    equatorial = np.hypot(x, y)
    ra = np.where(equatorial == 0.0, 0.0, np.degrees(np.arctan2(y, x)))
    return _wrap_360(ra), np.degrees(np.arctan2(z, equatorial))


def angular_separation(
    ra1_deg: npt.ArrayLike,
    dec1_deg: npt.ArrayLike,
    ra2_deg: npt.ArrayLike,
    dec2_deg: npt.ArrayLike,
) -> FloatArray:
    """Angle on the sky between two directions, in [0, 180]."""
    dra = np.radians(
        np.asarray(ra2_deg, dtype=np.float64) - np.asarray(ra1_deg, dtype=np.float64)
    )
    dec1 = np.radians(np.asarray(dec1_deg, dtype=np.float64))
    dec2 = np.radians(np.asarray(dec2_deg, dtype=np.float64))
    # Vincenty form: accurate for both tiny and near-180 degree separations.
    cross = np.hypot(
        np.cos(dec2) * np.sin(dra),
        np.cos(dec1) * np.sin(dec2) - np.sin(dec1) * np.cos(dec2) * np.cos(dra),
    )
    dot = np.sin(dec1) * np.sin(dec2) + np.cos(dec1) * np.cos(dec2) * np.cos(dra)
    return np.asarray(np.degrees(np.arctan2(cross, dot)), dtype=np.float64)


def position_angle(
    ra1_deg: npt.ArrayLike,
    dec1_deg: npt.ArrayLike,
    ra2_deg: npt.ArrayLike,
    dec2_deg: npt.ArrayLike,
) -> FloatArray:
    """Position angle in [0, 360) of point 2 seen from point 1, east of north."""
    dra = np.radians(
        np.asarray(ra2_deg, dtype=np.float64) - np.asarray(ra1_deg, dtype=np.float64)
    )
    dec1 = np.radians(np.asarray(dec1_deg, dtype=np.float64))
    dec2 = np.radians(np.asarray(dec2_deg, dtype=np.float64))
    east = np.cos(dec2) * np.sin(dra)
    north = np.cos(dec1) * np.sin(dec2) - np.sin(dec1) * np.cos(dec2) * np.cos(dra)
    return _wrap_360(np.degrees(np.arctan2(east, north)))


def attitude_matrix(
    ra_deg: npt.ArrayLike, dec_deg: npt.ArrayLike, roll_deg: npt.ArrayLike
) -> FloatArray:
    """Rotation matrices, shape ``(..., 3, 3)``, of the given attitudes.

    The columns are the body +X, +Y and +Z axes as unit vectors in the
    ICRS/GCRS axes, so ``matrix @ v`` takes a body-frame vector to the sky.
    """
    ra, dec, roll = np.broadcast_arrays(
        np.asarray(ra_deg, dtype=np.float64),
        np.asarray(dec_deg, dtype=np.float64),
        np.radians(np.asarray(roll_deg, dtype=np.float64)),
    )
    sight, east, north = _local_axes(ra, dec)
    sin_roll, cos_roll = np.sin(roll)[..., None], np.cos(roll)[..., None]
    y_axis = cos_roll * east + sin_roll * north
    z_axis = cos_roll * north - sin_roll * east
    return np.stack([sight, y_axis, z_axis], axis=-1)


def attitude_from_matrix(
    matrix: npt.ArrayLike,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """RA, Dec and roll of attitude matrices of shape ``(..., 3, 3)``.

    The inverse of :func:`attitude_matrix`. RA and roll are in [0, 360). RA is
    0 when the boresight is at a pole, and the roll is measured from the east
    and north of that RA.
    """
    m = np.asarray(matrix, dtype=np.float64)
    ra, dec = unit_vector_to_radec(m[..., 0])
    _, east, north = _local_axes(ra, dec)
    y_axis = m[..., 1]
    roll = np.arctan2(np.sum(y_axis * north, axis=-1), np.sum(y_axis * east, axis=-1))
    return ra, dec, _wrap_360(np.degrees(roll))
