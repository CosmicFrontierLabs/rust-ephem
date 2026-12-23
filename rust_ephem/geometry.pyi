from typing import TypeAlias

import numpy as np
import numpy.typing as npt

from ._rust_ephem import angular_separation as angular_separation
from ._rust_ephem import attitude_from_matrix as attitude_from_matrix
from ._rust_ephem import attitude_matrix as attitude_matrix
from ._rust_ephem import instrument_attitude as instrument_attitude
from ._rust_ephem import position_angle as position_angle
from ._rust_ephem import radec_to_unit_vector as radec_to_unit_vector
from ._rust_ephem import unit_vector_to_radec as unit_vector_to_radec

FloatArray: TypeAlias = npt.NDArray[np.float64]
