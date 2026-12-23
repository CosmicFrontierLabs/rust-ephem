"""An offset built from a mounting matrix evaluates its leaf at the instrument attitude."""

from collections.abc import Iterator
from datetime import datetime

import numpy as np
import numpy.typing as npt
import pytest

import rust_ephem as re
from rust_ephem.constraints import ConstraintConfig, RollReference

Matrix = npt.NDArray[np.float64]
# Angle in degrees by which each case sits inside or outside its leaf's boundary.
MARGIN = 0.02


def rotation(axis: npt.ArrayLike, angle_deg: float) -> Matrix:
    """Right-handed rotation about an axis (Rodrigues' formula)."""
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    cross = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    angle = np.radians(angle_deg)
    turn = np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * cross @ cross
    return np.asarray(turn, dtype=np.float64)


def mountings() -> list[Matrix]:
    """Small and large random tilts, pure rolls and boresights along the body axes."""
    rng = np.random.default_rng(11)
    matrices = [np.eye(3), rotation([1, 0, 0], 37.0), rotation([1, 0, 0], -120.0)]
    for limit in (0.5, 5.0, 60.0, 180.0):
        matrices += [
            rotation(rng.normal(size=3), rng.uniform(0.0, limit)) for _ in range(12)
        ]
    # Instrument boresight along body +Z, -Z, +Y, -Y and -X.
    for axis, angle in [([0, 1, 0], -90.0), ([0, 1, 0], 90.0), ([0, 0, 1], 90.0)]:
        matrices += [rotation(axis, angle) @ rotation([1, 0, 0], 50.0)]
    matrices += [rotation([0, 0, 1], -90.0), rotation([0, 0, 1], 180.0)]
    return matrices


def sun_direction(ephem: re.TLEEphemeris, index: int) -> Matrix:
    sun = ephem.sun_pv.position[index] - ephem.gcrs_pv.position[index]
    return np.asarray(sun / np.linalg.norm(sun), dtype=np.float64)


def instrument_attitudes(seed: int) -> Iterator[Matrix]:
    """Random instrument attitudes, some of them close to a pole."""
    rng = np.random.default_rng(seed)
    while True:
        dec = rng.choice([rng.uniform(-80.0, 80.0), rng.uniform(86.0, 89.9)])
        yield re.attitude_matrix(rng.uniform(0.0, 360.0), dec, rng.uniform(0.0, 360.0))


def check(
    ephem: re.TLEEphemeris,
    leaf: ConstraintConfig,
    mounting: Matrix,
    instrument: Matrix,
    time: datetime,
    violated: bool,
) -> None:
    """The offset at the spacecraft attitude equals the leaf at the instrument's."""
    ra, dec, roll = (float(v) for v in re.attitude_from_matrix(instrument @ mounting.T))
    ra_i, dec_i, roll_i = (float(v) for v in re.attitude_from_matrix(instrument))
    wrapped = re.BoresightOffsetConstraint.from_matrix(leaf, mounting)
    expected = leaf.in_constraint_elementwise(
        ephem, [ra_i], [dec_i], [time], target_rolls=[roll_i]
    )
    assert expected[0] == violated
    actual = wrapped.in_constraint_elementwise(
        ephem, [ra], [dec], [time], target_rolls=[roll]
    )
    np.testing.assert_array_equal(actual, expected)
    assert wrapped.in_constraint(time, ephem, ra, dec, target_roll=roll) == violated


def test_sun_angle_at_the_instrument_boresight(tle_ephem: re.TLEEphemeris) -> None:
    """Boresights a hair inside and outside the Sun's exclusion cone."""
    leaf = re.SunConstraint(min_angle=45.0)
    sun = sun_direction(tle_ephem, 2)
    time = tle_ephem.timestamp[2]
    attitudes = instrument_attitudes(3)
    rng = np.random.default_rng(5)
    for mounting in mountings():
        for violated in (True, False):
            # Turn the Sun direction by just under or over the limit.
            away = np.cross(sun, rng.normal(size=3))
            angle = 45.0 - MARGIN if violated else 45.0 + MARGIN
            sight = rotation(away, angle) @ sun
            start = next(attitudes)
            # Keep the random roll but move the boresight onto ``sight``.
            turn = rotation(
                np.cross(start[:, 0], sight),
                float(np.degrees(np.arccos(np.clip(start[:, 0] @ sight, -1.0, 1.0)))),
            )
            check(tle_ephem, leaf, mounting, turn @ start, time, violated)


def test_polygon_field_at_the_instrument_attitude(tle_ephem: re.TLEEphemeris) -> None:
    """A star a hair inside and outside each edge of an off-axis polygon field."""
    time = tle_ephem.timestamp[1]
    field = [(2.8, 1.3), (3.2, 1.3), (3.2, 1.7), (2.8, 1.7)]
    inside = [(2.8 + MARGIN, 1.5), (3.2 - MARGIN, 1.4), (3.0, 1.3 + MARGIN)]
    outside = [(2.8 - MARGIN, 1.5), (3.2 + MARGIN, 1.4), (3.0, 1.7 + MARGIN)]
    attitudes = instrument_attitudes(4)
    for mounting in mountings():
        for violated, points in ((True, inside), (False, outside)):
            for u, v in points:
                instrument = next(attitudes)
                # Cancel the instrument roll at the polygon leaf. The full
                # mounting must recover that roll for the field to line up.
                ra, dec, roll = re.attitude_from_matrix(instrument)
                unrolled = re.attitude_matrix(ra, dec, 0.0)
                star = unrolled @ [1.0, np.tan(np.radians(u)), np.tan(np.radians(v))]
                star_ra, star_dec = re.unit_vector_to_radec(star)
                leaf = re.BrightStarConstraint(
                    stars=[(float(star_ra), float(star_dec))], fov_polygon=field
                ).boresight_offset(twist_deg=-float(roll))
                check(tle_ephem, leaf, mounting, instrument, time, violated)


def test_solar_roll_at_the_instrument_attitude(tle_ephem: re.TLEEphemeris) -> None:
    """Instrument +Y a hair inside and outside the allowed angle from the Sun."""
    leaf = re.SolarRollConstraint(tolerance_deg=15.0)
    sun = sun_direction(tle_ephem, 3)
    time = tle_ephem.timestamp[3]
    attitudes = instrument_attitudes(6)
    for mounting in mountings():
        for offset in (15.0 - MARGIN, 15.0 + MARGIN, -15.0 + MARGIN, -15.0 - MARGIN):
            start = next(attitudes)
            # Roll about the boresight until +Y is ``offset`` from the Sun.
            to_sun = np.degrees(np.arctan2(sun @ start[:, 2], sun @ start[:, 1]))
            instrument = rotation(start[:, 0], float(to_sun) - offset) @ start
            check(tle_ephem, leaf, mounting, instrument, time, abs(offset) > 15.0)


def test_identity_and_pure_roll_have_no_tilt() -> None:
    leaf = re.SunConstraint(min_angle=45.0)
    aligned = re.BoresightOffsetConstraint.from_matrix(leaf, np.eye(3))
    assert (aligned.roll_deg, aligned.pitch_deg, aligned.yaw_deg) == (0.0, 0.0, 0.0)
    assert aligned.twist_deg == 0.0
    assert aligned.roll_clockwise is False
    assert aligned.roll_reference == RollReference.NORTH
    rolled = re.BoresightOffsetConstraint.from_matrix(leaf, rotation([1, 0, 0], 25.0))
    assert (rolled.roll_deg, rolled.pitch_deg, rolled.yaw_deg) == (0.0, 0.0, 0.0)
    assert rolled.twist_deg == pytest.approx(25.0)


def test_float32_mounting_is_independent_of_container() -> None:
    matrix = re.attitude_matrix(13, -9, 31).astype(np.float32)
    expected = re.attitude_from_matrix(re.attitude_matrix(1, 2, 3) @ matrix)
    leaf = re.SunConstraint(min_angle=45)
    inputs: tuple[npt.ArrayLike, ...] = (
        matrix,
        matrix.tolist(),
        matrix.astype(np.float64),
    )
    for mounting in inputs:
        offset = re.BoresightOffsetConstraint.from_matrix(leaf, mounting)
        np.testing.assert_allclose(
            [offset.yaw_deg, offset.pitch_deg, offset.twist_deg],
            [13, 9, 31],
            atol=2e-6,
            rtol=0,
        )
        np.testing.assert_allclose(
            re.instrument_attitude(1, 2, 3, mounting), expected, atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            re.instrument_attitude(1, 2, 3, mounting, dtype=np.float32),
            expected,
            atol=4e-6,
            rtol=0,
        )


def test_matches_the_documented_euler_angles() -> None:
    """Yaw about +Z, pitch about the yawed +Y, then twist about the line of sight."""
    matrix = (
        rotation([0, 0, 1], 4.0) @ rotation([0, 1, 0], -3.0) @ rotation([1, 0, 0], 20.0)
    )
    offset = re.BoresightOffsetConstraint.from_matrix(
        re.SunConstraint(min_angle=45.0), matrix, roll_reference=RollReference.SUN
    )
    assert offset.yaw_deg == pytest.approx(4.0)
    assert offset.pitch_deg == pytest.approx(-3.0)
    assert offset.twist_deg == pytest.approx(20.0)
    assert offset.roll_deg == 0.0
    assert offset.roll_reference == RollReference.SUN


@pytest.mark.parametrize(
    "matrix",
    [
        np.diag([1.0, 1.0, -1.0]),  # a reflection
        2.0 * np.eye(3),
        np.array([[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        np.array([[1.0, 3e-7, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        np.eye(2),
        np.ones((3, 4)),
    ],
)
def test_rejects_a_matrix_that_is_not_a_rotation(matrix: Matrix) -> None:
    with pytest.raises(ValueError, match="rotation matrix"):
        re.BoresightOffsetConstraint.from_matrix(
            re.SunConstraint(min_angle=45.0), matrix
        )
    with pytest.raises(ValueError, match="rotation matrix"):
        re.instrument_attitude(1, 2, 3, matrix, dtype=np.float32)
