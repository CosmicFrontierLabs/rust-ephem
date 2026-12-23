"""Broadcasting, shape checks and CubeCL dispatch for the native helpers."""

import os

import numpy as np
import pytest

import rust_ephem as re


def test_single_direction_preserves_numpy_scalar_types() -> None:
    matrix = re.attitude_matrix(24, -15, 63)
    ra, dec, roll = re.attitude_from_matrix(matrix)
    assert ra.shape == roll.shape == ()
    assert isinstance(dec, np.float64)
    assert isinstance(re.unit_vector_to_radec(matrix[:, 0])[1], np.float64)


def test_strided_and_empty_inputs() -> None:
    ra = np.arange(20, dtype=np.float32).reshape(4, 5)[::-1, 1::2]
    dec = np.array([[10], [20], [30], [40]])
    matrices = re.attitude_matrix(ra_deg=ra, dec_deg=dec, roll_deg=[10, 50])
    assert matrices.shape == (4, 2, 3, 3)
    assert matrices.dtype == np.float64
    back = re.attitude_from_matrix(matrices[::-1, ::-1])
    np.testing.assert_allclose(back[0], ra[::-1, ::-1])
    np.testing.assert_allclose(back[1], np.broadcast_to(dec[::-1], ra.shape))
    np.testing.assert_allclose(back[2], np.broadcast_to([50, 10], ra.shape))
    vectors = matrices[..., 0]
    np.testing.assert_allclose(re.unit_vector_to_radec(vectors)[0], ra)
    empty = re.attitude_matrix(np.empty((0, 1)), 2, [0, 1])
    assert empty.shape == (0, 2, 3, 3)
    assert all(a.shape == (0, 2) for a in re.attitude_from_matrix(empty))


def test_invalid_shapes() -> None:
    with pytest.raises(ValueError, match="broadcast"):
        re.radec_to_unit_vector([1, 2], [1, 2, 3])
    with pytest.raises(ValueError, match="trailing dimensions"):
        re.unit_vector_to_radec(np.zeros((3, 2)))
    with pytest.raises(ValueError, match="trailing dimensions"):
        re.attitude_from_matrix(np.zeros((9,)))


def test_gpu_threshold_uses_broadcast_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUST_EPHEM_GPU", "1")
    monkeypatch.setenv("RUST_EPHEM_CUBECL_BACKEND", "unknown")
    ra = np.zeros((1024, 1))
    assert re.radec_to_unit_vector(ra, np.zeros(127)).shape == (1024, 127, 3)
    with pytest.raises(
        RuntimeError, match="Unknown RUST_EPHEM_CUBECL_BACKEND|requires a build"
    ):
        re.radec_to_unit_vector(ra, np.zeros(128))


requires_cubecl = pytest.mark.skipif(
    os.environ.get("RUST_EPHEM_GPU") not in {"1", "cubecl"},
    reason="requires CubeCL",
)


@requires_cubecl
@pytest.mark.parametrize("count", [0, 4096, 4097, 131_072])
def test_cubecl_position_angle_corrections(
    monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    # Exercise the empty list, a full list and overflow. Spread close pairs
    # across workgroups so the order of the returned indices is immaterial.
    n = 131_072
    close = np.random.default_rng(31).permutation(n)[:count]
    ra = np.linspace(5.0, 200.0, n)
    other = ra + 40.0
    other[close] = ra[close] + 0.1
    with monkeypatch.context() as cpu:
        cpu.delenv("RUST_EPHEM_GPU")
        expected = re.position_angle(ra, 25.0, other, 25.0)
    actual = re.position_angle(ra, 25.0, other, 25.0)
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0)
    np.testing.assert_array_equal(actual[close], expected[close])
    if count > 4096:
        np.testing.assert_array_equal(actual, expected)


@requires_cubecl
def test_cubecl_corrections_across_tiles(monkeypatch: pytest.MonkeyPatch) -> None:
    n = 262_151
    ra = np.full(n, 20.0)
    dec = np.full(n, 33.0)
    # Include rows on both sides of the tile boundary and a value which
    # rounds back to the large-angle cutoff when packed as float32.
    special = [0, 51, 135, 262_143, 262_144, n - 1]
    ra[special] = [np.nan, np.inf, -1e12, 720.000001, 1e10, 34.0]
    dec[-1] = -89.999999
    with monkeypatch.context() as cpu:
        cpu.delenv("RUST_EPHEM_GPU")
        expected = re.attitude_matrix(ra[special], dec[special], 17.0)
    actual = re.attitude_matrix(ra, dec, 17.0)
    np.testing.assert_array_equal(actual[special], expected)


@requires_cubecl
def test_cubecl_geometry_matches_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    # More than a full tile, with a partial last workgroup.
    rng = np.random.default_rng(17)
    n = 262_151
    ra = rng.uniform(0, 360, n)
    dec = rng.uniform(-90, 90, n)
    roll = rng.uniform(0, 360, n)
    ra[:4] = [0, 360, 30, 210]
    dec[:4] = [90, -90, 40 + 1e-9, -40 + 1e-7]
    with monkeypatch.context() as cpu:
        cpu.delenv("RUST_EPHEM_GPU")
        vectors = re.radec_to_unit_vector(ra, dec)
        matrices = re.attitude_matrix(ra, dec, roll)
        angles = re.attitude_from_matrix(matrices)
        vectors[0] = [0, 0, 2]
        vectors[1] = [1, -1e-17, 0]
        coords = re.unit_vector_to_radec(vectors)
        separation = re.angular_separation(30, 40, ra, dec)
        pa = re.position_angle(30, 40, ra, dec)
    np.testing.assert_allclose(
        re.radec_to_unit_vector(ra, dec)[2:], vectors[2:], atol=1e-6, rtol=0
    )
    np.testing.assert_allclose(
        re.attitude_matrix(ra, dec, roll), matrices, atol=1e-6, rtol=0
    )
    np.testing.assert_allclose(
        re.attitude_from_matrix(matrices), angles, atol=1e-4, rtol=0
    )
    actual_coords = re.unit_vector_to_radec(vectors)
    np.testing.assert_allclose(actual_coords, coords, atol=1e-4, rtol=0)
    np.testing.assert_array_equal(actual_coords[0][:2], [0, 0])
    actual = re.angular_separation(30, 40, ra, dec)
    np.testing.assert_allclose(actual, separation, atol=1e-4, rtol=0)
    np.testing.assert_array_equal(actual[2:4], separation[2:4])
    actual_pa = re.position_angle(30, 40, ra, dec)
    np.testing.assert_allclose(actual_pa, pa, atol=1e-3, rtol=0)
    np.testing.assert_array_equal(actual_pa[2:4], pa[2:4])


def test_instrument_attitude_broadcast() -> None:
    ra = np.array([[17.0], [189.0]])
    dec = np.array([-71.0, 45.0, 90.0])
    mounting = re.attitude_matrix(13, 18, 29).T
    expected = re.attitude_from_matrix(re.attitude_matrix(ra, dec, 37) @ mounting)
    actual = re.instrument_attitude(ra, dec, 37, mounting)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    assert all(x.shape == (2, 3) for x in actual)
    assert all(x.shape == (0,) for x in re.instrument_attitude([], 0, 0, mounting))
    with pytest.raises(ValueError, match="rotation matrix"):
        re.instrument_attitude(0, 0, 0, np.diag([-1, 1, 1]))


def test_mounted_attitude_reconstructs_rotation_at_pole() -> None:
    # At a pole RA and roll are coupled. Roundoff in the matrix product
    # can change their individual values while preserving the orientation.
    ra = np.arange(0.0, 360.0)
    mounting = re.attitude_matrix(0, 20, 30)
    angles = re.instrument_attitude(ra, 70, 0, mounting)
    np.testing.assert_allclose(
        re.attitude_matrix(*angles),
        re.attitude_matrix(ra, 70, 0) @ mounting,
        atol=1e-14,
        rtol=0,
    )


def test_geometry_dtype_and_wrap() -> None:
    ra, dec = re.unit_vector_to_radec([1, -1e-8, 0], dtype=np.float32)
    assert ra.dtype == np.float32 and ra.shape == () and ra == 0
    assert np.asarray(dec).shape == () and dec.dtype == np.float32
    back_ra, back_dec, roll = re.attitude_from_matrix(
        re.attitude_matrix(-1e-6, 20, -1e-6), dtype="float32"
    )
    assert back_ra == roll == 0 and np.isclose(back_dec, 20)
    assert re.angular_separation(0, 0, 90, 0, dtype=np.float64).dtype == np.float64
    with pytest.raises(TypeError, match="float32 or float64"):
        re.attitude_matrix(1, 2, 3, dtype="int64")  # type: ignore[call-overload]


def test_geometry_dtype_conversion_and_output_views() -> None:
    ra = np.arange(24, dtype=np.float64).reshape(4, 6)[:, ::-2]
    dec = np.array([1, 2, 3], dtype=np.int32)
    matrix = re.attitude_matrix(ra, dec, 9, dtype=np.float32)
    assert matrix.dtype == np.float32
    back_ra, back_dec, back_roll = re.attitude_from_matrix(matrix)
    assert back_ra.dtype == np.float64
    np.testing.assert_allclose(back_ra, ra, atol=1e-5)
    back_ra[:] = 42
    np.testing.assert_allclose(back_dec, np.broadcast_to(dec, ra.shape), atol=1e-5)
    np.testing.assert_allclose(back_roll, 9, atol=1e-5)


@pytest.mark.parametrize("n", [23, 524_301])
def test_float32_geometry(monkeypatch: pytest.MonkeyPatch, n: int) -> None:
    rng = np.random.default_rng(140)
    ra = rng.uniform(1, 270, n).astype(np.float32)
    dec = rng.uniform(-50, 50, n).astype(np.float32)
    roll = rng.uniform(10, 80, n).astype(np.float32)
    mounting = re.attitude_matrix(11, -9, 8, dtype=np.float32)
    with monkeypatch.context() as cpu:
        cpu.delenv("RUST_EPHEM_GPU", raising=False)
        a, d, r = (x.astype(np.float64) for x in (ra, dec, roll))
        vectors = re.radec_to_unit_vector(a, d)
        matrices = re.attitude_matrix(a, d, r)
        instrument = re.attitude_from_matrix(matrices @ mounting)
        sep = re.angular_separation(a, d, a + 45, d)
        pa = re.position_angle(a, d, a + 45, d)
    v = re.radec_to_unit_vector(ra, dec, dtype=np.float32)
    m = re.attitude_matrix(ra, dec, roll, dtype=np.float32)
    for actual, expected, tolerance in [
        (v, vectors, 1e-6),
        (m, matrices, 1e-6),
        (re.unit_vector_to_radec(v, dtype=np.float32), (a, d), 1e-4),
        (re.attitude_from_matrix(m, dtype=np.float32), (a, d, r), 1e-4),
        (
            re.instrument_attitude(ra, dec, roll, mounting, dtype=np.float32),
            instrument,
            1e-4,
        ),
        (re.angular_separation(ra, dec, ra + 45, dec, dtype=np.float32), sep, 1e-4),
        (re.position_angle(ra, dec, ra + 45, dec, dtype=np.float32), pa, 1e-4),
    ]:
        assert np.asarray(actual).dtype == np.float32
        np.testing.assert_allclose(
            np.asarray(actual), np.asarray(expected), atol=tolerance, rtol=0
        )


@requires_cubecl
def test_mounted_poles_and_tile_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    # The first tile overflows the correction list, the next needs sparse
    # corrections, and the final partial tile has no corrections.
    ra = np.linspace(11.0, 121.0, 524_297)
    dec = np.full_like(ra, -10)
    dec[:262_145] = 70
    dec[524_287] = 70 - 1e-9
    mounting = re.attitude_matrix(0, 20, 30)
    with monkeypatch.context() as cpu:
        cpu.delenv("RUST_EPHEM_GPU")
        expected = re.instrument_attitude(ra, dec, 0, mounting)
    actual = re.instrument_attitude(ra, dec, 0, mounting)
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0)
    np.testing.assert_array_equal(
        np.asarray(actual)[:, dec > 69], np.asarray(expected)[:, dec > 69]
    )
