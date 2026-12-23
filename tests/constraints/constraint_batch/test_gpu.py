"""Exercise CubeCL dispatch through the Python API."""

import os
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

import rust_ephem as re

requires_gpu = pytest.mark.skipif(
    os.environ.get("RUST_EPHEM_GPU") not in {"1", "cubecl"},
    reason="requires GPU hardware",
)


@requires_gpu
def test_cubecl_masks_match_cpu(
    ground_ephemeris: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = os.environ["RUST_EPHEM_GPU"]
    # Cross the real dispatch threshold with duplicate and reordered epochs.
    indices = list(range(7, -1, -1)) * 128
    ra = np.linspace(0, 360, 4096, endpoint=False).tolist()
    dec = np.linspace(-90, 90, 4096).tolist()
    for rule in [
        re.SunConstraint(min_angle=40, max_angle=140),
        re.MoonConstraint(min_angle=25),
        re.MoonLimbConstraint(min_angle=30, max_angle=150),
        re.EarthLimbConstraint(min_angle=10, max_angle=75),
        re.OrbitRamConstraint(min_angle=30, max_angle=100),
        re.OrbitPoleConstraint(min_angle=30),
        re.OrbitPoleConstraint(min_angle=20, max_angle=70, earth_limb_pole=True),
        re.AirmassConstraint(min_airmass=1.1, max_airmass=2.5),
        re.AirmassConstraint(max_airmass=40),
        re.MoonPhaseConstraint(
            max_illumination=1,
            min_distance=25,
            max_distance=140,
            enforce_when_below_horizon=True,
        ),
        re.SolarRollConstraint(roll_deg=37, tolerance_deg=35, panel_normal=(0, 1, 2)),
        re.SolarRollConstraint(roll_deg=-270, tolerance_deg=115),
        re.AltAzConstraint(
            min_altitude=10, max_altitude=70, min_azimuth=310, max_azimuth=40
        ),
        re.AltAzConstraint(min_azimuth=20, max_azimuth=310),
        re.AltAzConstraint(polygon=[(10, 20), (25, 80), (70, 35)]),
        re.BodyConstraint(
            body="Moon", fov_polygon=[(-20, -5), (10, -10), (5, 15)], roll_deg=45
        ),
        re.BodyConstraint(body="Moon", min_angle=35, max_angle=110),
    ]:
        monkeypatch.delenv("RUST_EPHEM_GPU")
        expected = rule.in_constraint_batch(ground_ephemeris, ra, dec, indices=indices)
        monkeypatch.setenv("RUST_EPHEM_GPU", backend)
        actual = rule.in_constraint_batch(ground_ephemeris, ra, dec, indices=indices)
        np.testing.assert_array_equal(actual, expected)


@requires_gpu
def test_cubecl_fused_combinations_match_cpu(
    ground_ephemeris: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = os.environ["RUST_EPHEM_GPU"]
    # Cross the dispatch threshold so the combination runs as one kernel.
    indices = list(range(7, -1, -1)) * 128
    ra = np.linspace(0, 360, 4096, endpoint=False).tolist()
    dec = np.linspace(-90, 90, 4096).tolist()
    sun = re.SunConstraint(min_angle=40, max_angle=140)
    moon = re.MoonLimbConstraint(min_angle=30, max_angle=150)
    earth = re.EarthLimbConstraint(min_angle=10, max_angle=75)
    pole = re.OrbitPoleConstraint(min_angle=30)
    body = re.BodyConstraint(body="Moon", min_angle=35, max_angle=110)
    # Wide exclusion zones overlap, so their AND has both outcomes.
    far_sun = re.SunConstraint(min_angle=120)
    far_moon = re.MoonConstraint(min_angle=120)
    far_pole = re.OrbitPoleConstraint(min_angle=60)
    for rule in [
        sun | moon | earth,
        far_sun & far_moon & far_pole,
        sun | pole | body | earth | moon,
        (far_sun & far_pole) | (moon & body),
    ]:
        monkeypatch.delenv("RUST_EPHEM_GPU")
        expected = rule.in_constraint_batch(ground_ephemeris, ra, dec, indices=indices)
        monkeypatch.setenv("RUST_EPHEM_GPU", backend)
        actual = rule.in_constraint_batch(ground_ephemeris, ra, dec, indices=indices)
        assert expected.any() and not expected.all()
        np.testing.assert_array_equal(actual, expected)


@requires_gpu
def test_cubecl_stray_light_mask_matches_cpu(
    tle_ephemeris: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = os.environ["RUST_EPHEM_GPU"]
    off_axis = [0.0, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0, 100.0, 140.0]
    azimuth = [0.0, 45.0, 90.0, 135.0, 180.0]
    table = re.PointSourceTransmittance(
        off_axis_deg=off_axis,
        azimuth_deg=azimuth,
        log10_pst=[
            [-2.0 - theta / 12.0 + 0.3 * np.cos(np.radians(phi)) for phi in azimuth]
            for theta in off_axis
        ],
        azimuth_symmetric=True,
    )
    # Enough target/time pairs for the Earth's integral to go to the device.
    rng = np.random.default_rng(3)
    ra = rng.uniform(0, 360, 2200).tolist()
    dec = np.degrees(np.arcsin(rng.uniform(-1, 1, 2200))).tolist()
    for factor in (1e-13, 1e-10):
        rule = re.StrayLightConstraint(pst=table, conversion_factor=factor)
        monkeypatch.delenv("RUST_EPHEM_GPU")
        expected = rule.in_constraint_batch(tle_ephemeris, ra, dec)
        monkeypatch.setenv("RUST_EPHEM_GPU", backend)
        actual = rule.in_constraint_batch(tle_ephemeris, ra, dec)
        assert expected.any() and not expected.all()
        np.testing.assert_array_equal(actual, expected)


@requires_gpu
def test_bright_star_catalogue_tiles(
    ground_ephemeris: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = os.environ["RUST_EPHEM_GPU"]
    # Include hits unique to either star tile, ties near the cone boundary,
    # and clear targets. The result repeats across the selected epochs.
    stars = [(0.0, 0.0)] * 32_768 + [(90.0, 0.0)]
    rule = re.BrightStarConstraint(stars=stars, fov_radius=0.05)
    ra = [0.0, 90.0, 90.049999, 90.050001, 180.0] * 420
    dec = [0.0] * len(ra)
    indices = [3, 1, 3]
    monkeypatch.delenv("RUST_EPHEM_GPU")
    expected = rule.in_constraint_batch(ground_ephemeris, ra, dec, indices=indices)
    np.testing.assert_array_equal(expected[:5, 0], [True, True, True, False, False])
    monkeypatch.setenv("RUST_EPHEM_GPU", backend)
    actual = rule.in_constraint_batch(ground_ephemeris, ra, dec, indices=indices)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("selector", ["1", "cubecl"])
def test_gpu_selector_uses_cubecl_runtime(
    selector: str, ground_ephemeris: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RUST_EPHEM_GPU", selector)
    monkeypatch.setenv("RUST_EPHEM_CUBECL_BACKEND", "unknown")
    rule = re.SunConstraint(min_angle=40)
    # A CPU-only build rejects the opt-in before runtime selection.
    with pytest.raises(
        RuntimeError,
        match="Unknown RUST_EPHEM_CUBECL_BACKEND|requires a build with the Cargo gpu or cubecl feature",
    ):
        rule.in_constraint_batch(
            ground_ephemeris, [0.0] * 4096, [0.0] * 4096, indices=[0] * 1024
        )


@requires_gpu
@pytest.mark.parametrize(
    "rule",
    [
        re.SunConstraint(min_angle=40, max_angle=140),
        re.MoonLimbConstraint(min_angle=45),
        re.EarthLimbConstraint(min_angle=25, max_angle=85),
    ],
)
def test_apparent_gpu_masks(
    rule: Any, ground_ephemeris: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    ra = np.linspace(0, 360, 4096, endpoint=False).tolist()
    dec = np.linspace(-90, 90, 4096).tolist()
    indices = [1, 4, 0, 3] * 256
    backend = os.environ["RUST_EPHEM_GPU"]
    monkeypatch.delenv("RUST_EPHEM_GPU")
    expected = rule.in_constraint_batch(
        ground_ephemeris, ra, dec, indices=indices, apparent=True
    )
    monkeypatch.setenv("RUST_EPHEM_GPU", backend)
    actual = rule.in_constraint_batch(
        ground_ephemeris, ra, dec, indices=indices, apparent=True
    )
    np.testing.assert_array_equal(actual, expected)


@requires_gpu
def test_nearest_star_values_across_tiles(
    ground_ephemeris: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # f32 cannot distinguish the two close candidates near RA=0. The
    # nearest one is in the last tile, and a target at 180 has a distant tie.
    stars = [(60.0, 0.0)] * 32767 + [(0.0002, 0.0), (0.0001, 0.0)]
    rule = re.BrightStarConstraint(stars=stars, fov_radius=1)
    ra = [0.0, 60.0, 180.0] * 683
    dec = [0.0] * len(ra)

    def nearest() -> npt.NDArray[np.float64]:
        grid = rule.evaluate_grid(ground_ephemeris, ra, dec, indices=[0])
        return grid.constraint_values["nearest_bright_star_angle_deg"]

    backend = os.environ["RUST_EPHEM_GPU"]
    monkeypatch.delenv("RUST_EPHEM_GPU")
    expected = nearest()
    monkeypatch.setenv("RUST_EPHEM_GPU", backend)
    np.testing.assert_array_equal(nearest(), expected)


@requires_gpu
def test_catalogue_readbacks_preserve_target_order(
    ground_ephemeris: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 16,384 stars give 8,192 targets per dispatch. Include two full
    # dispatches and a partial one with distinct hits on both boundaries.
    rng = np.random.default_rng(93)
    stars = list(
        zip(rng.uniform(0, 360, 16384).tolist(), rng.uniform(-80, 80, 16384).tolist())
    )
    rule = re.BrightStarConstraint(stars=stars, fov_radius=0.1)
    ra = rng.uniform(0, 360, 16_389).tolist()
    dec = rng.uniform(-80, 80, len(ra)).tolist()
    for i in [8191, 8192, 16383, 16384]:
        ra[i], dec[i] = stars[i % len(stars)]
    with monkeypatch.context() as cpu:
        cpu.setenv("RUST_EPHEM_GPU", "0")
        expected = rule.in_constraint_batch(ground_ephemeris, ra, dec, indices=[0])
        nearest = rule.evaluate_grid(ground_ephemeris, ra, dec, indices=[0])
    actual = rule.in_constraint_batch(ground_ephemeris, ra, dec, indices=[0])
    np.testing.assert_array_equal(actual, expected)
    grid = rule.evaluate_grid(ground_ephemeris, ra, dec, indices=[0])
    key = "nearest_bright_star_angle_deg"
    np.testing.assert_array_equal(
        grid.constraint_values[key], nearest.constraint_values[key]
    )
    # The same tile sizes with different star positions must invalidate
    # both the cached catalogue and the target search intervals.
    changed = re.BrightStarConstraint(stars=[(0.0, 0.0)] * len(stars), fov_radius=0.1)
    with monkeypatch.context() as cpu:
        cpu.setenv("RUST_EPHEM_GPU", "0")
        updated = changed.in_constraint_batch(ground_ephemeris, ra, dec, indices=[0])
    assert not np.array_equal(updated, expected)
    np.testing.assert_array_equal(
        changed.in_constraint_batch(ground_ephemeris, ra, dec, indices=[0]), updated
    )


@requires_gpu
def test_mask_epoch_tiles_and_partial_word(
    ground_ephemeris: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first tile occupies only part of each output row. The second
    # contains three epochs and must use the matching global epoch indices.
    indices = [3, 1, 0, 4] * 16_384 + [2, 4, 1]
    ra = np.linspace(0, 360, 65, endpoint=False).tolist()
    dec = np.linspace(-75, 75, len(ra)).tolist()
    rule = re.SunConstraint(min_angle=40) | re.MoonConstraint(min_angle=35)
    with monkeypatch.context() as cpu:
        cpu.setenv("RUST_EPHEM_GPU", "0")
        expected = rule.in_constraint_batch(ground_ephemeris, ra, dec, indices=indices)
    actual = rule.in_constraint_batch(ground_ephemeris, ra, dec, indices=indices)
    np.testing.assert_array_equal(actual, expected)


@requires_gpu
@pytest.mark.parametrize(("targets", "epochs"), [(4101, 1024), (257, 16_387)])
def test_sun_grid_readback_crosses_tiles(
    ground_ephemeris: Any, monkeypatch: pytest.MonkeyPatch, targets: int, epochs: int
) -> None:
    # The f64 grid dispatch holds at most 2**22 cells and 16,384 epochs.
    # Leave partial tiles along the target and epoch axes.
    indices = ([3, 1, 0, 4] * (epochs // 4 + 1))[:epochs]
    ra = np.linspace(0, 355, targets).tolist()
    dec = np.linspace(-75, 75, len(ra)).tolist()
    rule = re.SunConstraint(min_angle=40, max_angle=140)
    with monkeypatch.context() as cpu:
        cpu.setenv("RUST_EPHEM_GPU", "0")
        expected = rule.evaluate_grid(ground_ephemeris, ra, dec, indices=indices)
    actual = rule.evaluate_grid(ground_ephemeris, ra, dec, indices=indices)
    np.testing.assert_array_equal(actual.constraint_array, expected.constraint_array)
    np.testing.assert_allclose(
        actual.constraint_values["sun_angle_deg"],
        expected.constraint_values["sun_angle_deg"],
        rtol=0,
        atol=1e-9,
    )


@requires_gpu
@pytest.mark.parametrize("tolerance", [0.0, 90.0, 135.0, 179.999999])
def test_solar_roll_wedge_matches_native(
    ground_ephemeris: Any, monkeypatch: pytest.MonkeyPatch, tolerance: float
) -> None:
    rule = re.SolarRollConstraint(
        roll_deg=-23, tolerance_deg=tolerance, panel_normal=(1, -2, 3)
    )
    # 129 epochs exercises a partial packed word and crosses the trig dispatch threshold.
    indices = [0, 4, 1] * 43
    ra = np.linspace(0, 360, 1025).tolist()
    dec = np.linspace(-90, 90, 1025).tolist()
    monkeypatch.setenv("RUST_EPHEM_GPU", "0")
    expected = rule.in_constraint_batch(ground_ephemeris, ra, dec, indices=indices)
    monkeypatch.setenv("RUST_EPHEM_GPU", "1")
    actual = rule.in_constraint_batch(ground_ephemeris, ra, dec, indices=indices)
    np.testing.assert_array_equal(actual, expected)


@requires_gpu
def test_airmass_tie(ground_ephemeris: Any) -> None:
    rule = re.AirmassConstraint(max_airmass=2.5)
    value = rule.evaluate_grid(
        ground_ephemeris, [0.0], [0.0], indices=[0]
    ).constraint_values["airmass"][0, 0]
    assert 1 < value < 40
    ra = [0.0] * 4096
    indices = [0] * 1024
    for bound, expected in [(value, False), (np.nextafter(value, 0.0), True)]:
        result = re.AirmassConstraint(max_airmass=float(bound)).in_constraint_batch(
            ground_ephemeris, ra, ra, indices=indices
        )
        assert np.all(result == expected)


@pytest.mark.parametrize(
    "rule",
    [
        re.AirmassConstraint(max_airmass=2),
        re.AltAzConstraint(min_altitude=20),
        re.AltAzConstraint(polygon=[(10, 20), (25, 80), (70, 35)]),
        re.SolarRollConstraint(roll_deg=30, tolerance_deg=20),
        re.BodyConstraint(
            body="Moon", fov_polygon=[(-2, -2), (2, -2), (0, 2)], roll_deg=20
        ),
    ],
)
def test_trigonometric_dispatch_threshold(
    rule: Any, ground_ephemeris: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RUST_EPHEM_GPU", "1")
    monkeypatch.setenv("RUST_EPHEM_CUBECL_BACKEND", "unknown")
    ra = [10.0] * 1024
    dec = [20.0] * 1024
    rule.in_constraint_batch(ground_ephemeris, ra, dec, indices=[0] * 127)
    with pytest.raises(
        RuntimeError, match="Unknown RUST_EPHEM_CUBECL_BACKEND|requires a build"
    ):
        rule.in_constraint_batch(ground_ephemeris, ra, dec, indices=[0] * 128)


@requires_gpu
def test_direction_summaries_match_native(
    ground_ephemeris: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Partial workgroup and mask word. Alternate two epochs to force more
    # windows than the GPU record can hold for targets crossing a boundary.
    indices = [60, 0] * 512 + [60]
    ra = np.linspace(0, 360, 8193, endpoint=False).tolist()
    dec = np.linspace(-75, 75, len(ra)).tolist()
    angle = (
        re.SunConstraint(min_angle=40)
        .evaluate_grid(ground_ephemeris, ra[:1], dec[:1], indices=[60])
        .constraint_values["sun_angle_deg"][0, 0]
    )
    sun = re.SunConstraint(min_angle=float(angle))
    moon = re.MoonConstraint(min_angle=45, max_angle=140)
    pole = re.OrbitPoleConstraint(min_angle=30)
    earth = re.EarthLimbConstraint(min_angle=15, max_angle=80)
    for rule in (sun, earth, (sun | moon) & ~(pole | earth)):
        with monkeypatch.context() as cpu:
            cpu.setenv("RUST_EPHEM_GPU", "0")
            expected = rule.in_constraint_batch(
                ground_ephemeris, ra, dec, indices=indices
            )
            windows = rule.visibility_windows(
                ground_ephemeris, ra, dec, indices=indices
            )
        if rule is earth:
            assert max(map(len, windows)) > 32
        actual = rule.in_constraint_batch(ground_ephemeris, ra, dec, indices=indices)
        np.testing.assert_array_equal(actual, expected)
        counts = rule.violated_count(ground_ephemeris, ra, dec, indices=indices)
        np.testing.assert_array_equal(counts, expected.sum(axis=1))
        observed = rule.visibility_windows(ground_ephemeris, ra, dec, indices=indices)
        assert all(np.array_equal(a, b) for a, b in zip(observed, windows, strict=True))
        # Mutate inputs in place with the same shape between calls.
        ra.reverse()
        indices[0], indices[1] = indices[1], indices[0]


@requires_gpu
def test_auto_dispatch_uses_native_for_simple_masks(
    ground_ephemeris: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    indices = [0, 1] * 512
    ra, dec = [10.0] * 4096, [20.0] * 4096
    sun = re.SunConstraint(min_angle=45)
    monkeypatch.setenv("RUST_EPHEM_GPU", "0")
    expected = sun.in_constraint_batch(ground_ephemeris, ra, dec, indices=indices)
    monkeypatch.setenv("RUST_EPHEM_GPU", "auto")
    monkeypatch.setenv("RUST_EPHEM_CUBECL_BACKEND", "unknown")
    np.testing.assert_array_equal(
        sun.in_constraint_batch(ground_ephemeris, ra, dec, indices=indices), expected
    )
    with pytest.raises(RuntimeError, match="Unknown RUST_EPHEM_CUBECL_BACKEND"):
        (sun | re.MoonConstraint(min_angle=45)).in_constraint_batch(
            ground_ephemeris, ra, dec, indices=indices
        )
