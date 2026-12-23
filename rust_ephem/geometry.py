"""Sky direction and attitude helpers.

All angles are in degrees. Inputs may be scalars or arrays and follow numpy
broadcasting. Vectors and matrices are expressed in the ICRS/GCRS axes.
Batch inputs and results default to float64. Use the keyword argument
``dtype=np.float32`` for single-precision inputs and results.

An attitude is ``(ra_deg, dec_deg, roll_deg)`` in the convention used by the
constraints: body +X is the boresight at (RA, Dec); at zero roll body +Y
points to local east and body +Z to local north; roll is a right-handed
rotation about +X, so a positive roll turns +Y from east toward north and +Z
from north toward west.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ._rust_ephem import (
    angular_separation,
    attitude_from_matrix,
    attitude_matrix,
    instrument_attitude,
    position_angle,
    radec_to_unit_vector,
    unit_vector_to_radec,
)

FloatArray = npt.NDArray[np.float64]

__all__ = [
    "FloatArray",
    "angular_separation",
    "attitude_from_matrix",
    "attitude_matrix",
    "instrument_attitude",
    "position_angle",
    "radec_to_unit_vector",
    "unit_vector_to_radec",
]
