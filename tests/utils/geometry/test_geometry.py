"""Sky direction and attitude helpers, and the convention they share with constraints."""

from datetime import datetime, timezone

import numpy as np
import pytest

import rust_ephem as re
from rust_ephem.geometry import FloatArray


def random_attitudes(n: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    rng = np.random.default_rng(7)
    ra = rng.uniform(0.0, 360.0, n)
    dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n)))
    return ra, dec, rng.uniform(0.0, 360.0, n)


def test_unit_vectors_of_the_axes() -> None:
    vectors = re.radec_to_unit_vector([0.0, 90.0, 0.0], [0.0, 0.0, 90.0])
    np.testing.assert_allclose(vectors, np.eye(3), atol=1e-15)
    assert re.radec_to_unit_vector(10.0, 20.0).shape == (3,)
    assert re.radec_to_unit_vector([[10.0], [20.0]], [1.0, 2.0, 3.0]).shape == (2, 3, 3)


def test_radec_round_trip() -> None:
    ra, dec, _ = random_attitudes(500)
    # Unnormalised vectors give the same direction.
    back_ra, back_dec = re.unit_vector_to_radec(3.0 * re.radec_to_unit_vector(ra, dec))
    np.testing.assert_allclose(back_ra, ra, atol=1e-10)
    np.testing.assert_allclose(back_dec, dec, atol=1e-10)


def test_right_ascension_range_and_poles() -> None:
    vectors = [
        [1.0, -1e-17, 0.0],  # would wrap to exactly 360
        [-1.0, -0.0, 0.0],
        [0.0, 0.0, 2.0],
        [-0.0, -0.0, -2.0],
        [0.0, -1.0, 0.0],
    ]
    ra, dec = re.unit_vector_to_radec(vectors)
    np.testing.assert_array_equal(ra, [0.0, 180.0, 0.0, 0.0, 270.0])
    np.testing.assert_array_equal(dec, [0.0, 0.0, 90.0, -90.0, 0.0])
    assert np.all((ra >= 0.0) & (ra < 360.0))


def test_angular_separation_matches_the_dot_product() -> None:
    ra1, dec1, _ = random_attitudes(300)
    ra2, dec2 = ra1[::-1], dec1[::-1]
    dots = np.sum(
        re.radec_to_unit_vector(ra1, dec1) * re.radec_to_unit_vector(ra2, dec2), axis=-1
    )
    np.testing.assert_allclose(
        re.angular_separation(ra1, dec1, ra2, dec2),
        np.degrees(np.arccos(np.clip(dots, -1.0, 1.0))),
        atol=1e-6,
    )


def test_angular_separation_is_stable_at_the_extremes() -> None:
    tiny = 1e-9
    np.testing.assert_allclose(
        re.angular_separation(30.0, 40.0, 30.0, 40.0 + tiny), tiny, rtol=1e-4
    )
    np.testing.assert_allclose(
        re.angular_separation(30.0, 0.0, 30.0 + tiny, 0.0), tiny, rtol=1e-4
    )
    # The antipode, approached along a meridian.
    np.testing.assert_allclose(
        180.0 - re.angular_separation(30.0, 40.0, 210.0, -40.0 + 1e-7), 1e-7, rtol=1e-4
    )
    assert re.angular_separation(10.0, 20.0, 10.0, 20.0) == 0.0
    assert re.angular_separation(10.0, 20.0, 190.0, -20.0) == 180.0


def test_position_angle_cardinal_directions() -> None:
    step = 1e-5
    for dec in (-60.0, 0.0, 75.0):
        east = step / np.cos(np.radians(dec))
        np.testing.assert_allclose(
            re.position_angle(
                50.0,
                dec,
                [50.0, 50.0 + east, 50.0, 50.0 - east],
                [dec + step, dec, dec - step, dec],
            ),
            [0.0, 90.0, 180.0, 270.0],
            atol=1e-3,
        )
    angle = re.position_angle(50.0, 10.0, 50.0 - 1e-300, 20.0)
    assert 0.0 <= angle < 360.0


def test_position_angle_follows_the_body_axes() -> None:
    """A point toward body +Y from the boresight lies at position angle 90 - roll."""
    ra, dec, roll = random_attitudes(200)
    dec = np.clip(dec, -85.0, 85.0)
    toward_y = re.attitude_matrix(ra, dec, roll) @ np.array([1.0, 1e-3, 0.0])
    angle = re.position_angle(ra, dec, *re.unit_vector_to_radec(toward_y))
    np.testing.assert_allclose((angle + roll - 90.0 + 180.0) % 360.0, 180.0, atol=1e-6)


def test_attitude_matrix_axes() -> None:
    np.testing.assert_allclose(re.attitude_matrix(0.0, 0.0, 0.0), np.eye(3), atol=1e-15)
    # At +90 degrees of roll +Y points north and +Z points west.
    np.testing.assert_allclose(
        re.attitude_matrix(0.0, 0.0, 90.0),
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
        atol=1e-15,
    )
    ra, dec, roll = random_attitudes(200)
    matrix = re.attitude_matrix(ra, dec, roll)
    assert matrix.shape == (200, 3, 3)
    np.testing.assert_allclose(
        matrix @ matrix.transpose(0, 2, 1),
        np.broadcast_to(np.eye(3), (200, 3, 3)),
        atol=1e-14,
    )
    np.testing.assert_allclose(np.linalg.det(matrix), 1.0, atol=1e-14)
    np.testing.assert_allclose(
        matrix[..., 0], re.radec_to_unit_vector(ra, dec), atol=1e-15
    )
    assert re.attitude_matrix([[1.0], [2.0]], 3.0, [4.0, 5.0, 6.0]).shape == (
        2,
        3,
        3,
        3,
    )


def test_attitude_round_trip() -> None:
    ra, dec, roll = random_attitudes(500)
    back = re.attitude_from_matrix(re.attitude_matrix(ra, dec, roll))
    np.testing.assert_allclose(back[0], ra, atol=1e-9)
    np.testing.assert_allclose(back[1], dec, atol=1e-9)
    # Compare rolls on the circle.
    np.testing.assert_allclose((back[2] - roll + 180.0) % 360.0, 180.0, atol=1e-9)
    assert np.all((back[2] >= 0.0) & (back[2] < 360.0))


@pytest.mark.parametrize("dec", [90.0, -90.0])
def test_attitude_round_trip_at_the_poles(dec: float) -> None:
    roll = np.arange(0.0, 360.0, 7.5)
    ra, back_dec, back_roll = re.attitude_from_matrix(
        re.attitude_matrix(0.0, dec, roll)
    )
    np.testing.assert_allclose(ra, 0.0, atol=1e-9)
    np.testing.assert_allclose(back_dec, dec, atol=1e-9)
    np.testing.assert_allclose((back_roll - roll + 180.0) % 360.0, 180.0, atol=1e-9)


@pytest.mark.parametrize("pole", [1.0, -1.0])
def test_matrix_round_trip_at_an_exact_pole(pole: float) -> None:
    """A boresight exactly along the pole has RA 0 and a roll that rebuilds the matrix."""
    for angle in np.radians(np.arange(0.0, 360.0, 25.0)):
        y_axis = np.array([np.cos(angle), np.sin(angle), 0.0])
        x_axis = np.array([0.0, 0.0, pole])
        matrix = np.column_stack([x_axis, y_axis, np.cross(x_axis, y_axis)])
        ra, dec, roll = re.attitude_from_matrix(matrix)
        assert ra == 0.0 and dec == 90.0 * pole and 0.0 <= roll < 360.0
        np.testing.assert_allclose(
            re.attitude_matrix(ra, dec, roll), matrix, atol=1e-14
        )


def test_matrix_round_trip() -> None:
    matrix = re.attitude_matrix(*random_attitudes(300))
    np.testing.assert_allclose(
        re.attitude_matrix(*re.attitude_from_matrix(matrix)), matrix, atol=1e-12
    )


@pytest.fixture(scope="module")
def ephem() -> re.TLEEphemeris:
    tle1 = "1 28485U 04047A   25317.24527149  .00068512  00000+0  12522-2 0  9999"
    tle2 = "2 28485  20.5556  25.5469 0004740 206.7882 153.2316 15.47667717153136"
    begin = datetime(2025, 9, 23, 0, 0, 0, tzinfo=timezone.utc)
    end = datetime(2025, 9, 23, 1, 0, 0, tzinfo=timezone.utc)
    return re.TLEEphemeris(tle1, tle2, begin, end, 600)


# An off-axis field 0.4 degrees across, centred 2 degrees along +u and 1 along +v.
CENTRE = (2.0, 1.0)
FIELD = [(1.8, 0.8), (2.2, 0.8), (2.2, 1.2), (1.8, 1.2)]


def through_field(u_deg: float, v_deg: float) -> FloatArray:
    """Body-frame direction seen at tangent-plane field coordinates (u, v)."""
    return np.array([1.0, np.tan(np.radians(u_deg)), np.tan(np.radians(v_deg))])


@pytest.mark.parametrize("dec", [-89.0, -40.0, 0.0, 35.0, 80.0, 89.5])
@pytest.mark.parametrize("roll", [0.0, 30.0, 90.0, 135.0, 200.0, 315.0])
def test_attitude_matrix_matches_polygon_fields(
    ephem: re.TLEEphemeris, dec: float, roll: float
) -> None:
    """Project a rolled field onto the sky using the unrolled tangent plane."""
    ra, time = 123.0, ephem.timestamp[0]
    matrix = re.attitude_matrix(ra, dec, roll)

    # Rotate the corners independently so this checks the attitude matrix
    # without relying on a particular convention for polygon roll.
    c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
    corners = np.tan(np.radians(FIELD)) @ np.array([[c, s], [-s, c]])
    sky_field = [(float(u), float(v)) for u, v in np.degrees(np.arctan(corners))]

    def in_field(u_deg: float, v_deg: float) -> bool | list[bool]:
        star_ra, star_dec = re.unit_vector_to_radec(
            matrix @ through_field(u_deg, v_deg)
        )
        field = re.BrightStarConstraint(
            stars=[(float(star_ra), float(star_dec))], fov_polygon=sky_field
        )
        return field.in_constraint(time, ephem, ra, dec, target_roll=0.0)

    u, v = CENTRE
    assert in_field(u, v)
    # Mirrored across either axis, through the boresight, or with the axes swapped.
    for other in [(-u, v), (u, -v), (-u, -v), (v, u), (-v, u), (v, -u)]:
        assert not in_field(*other)
