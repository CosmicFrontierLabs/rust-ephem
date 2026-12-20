"""Compare offset constraints to the same leaves at independently rotated attitudes."""

import numpy as np
import pytest

import rust_ephem as re
from rust_ephem.constraints import RollReference


def yawed(ra: float, dec: float, roll: float, yaw: float) -> tuple[float, float, float]:
    """Rotate both +X and +Y about +Z, then read out the new local roll."""
    a, d, r, angle = np.radians([ra, dec, roll, yaw])
    x = np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
    east = np.array([-np.sin(a), np.cos(a), 0.0])
    y = np.cos(r) * east + np.sin(r) * np.cross(x, east)
    sight = np.cos(angle) * x + np.sin(angle) * y
    side = np.cos(angle) * y - np.sin(angle) * x
    a = np.arctan2(sight[1], sight[0])
    east = np.array([-np.sin(a), np.cos(a), 0.0])
    north = np.cross(sight, east)
    return (
        float(np.degrees(a) % 360),
        float(np.degrees(np.arcsin(sight[2]))),
        float(np.degrees(np.arctan2(side @ north, side @ east)) % 360),
    )


def test_high_declination_yaw(tle_ephem: re.TLEEphemeris) -> None:
    solar = re.SolarRollConstraint(tolerance_deg=15)
    wrapped = solar.boresight_offset(yaw_deg=4)
    ra = np.arange(0.0, 360.0, 5.0).tolist()
    dec = [85.0] * len(ra)
    rolls = [30.0] * len(ra)
    times = [tle_ephem.timestamp[1]] * len(ra)
    a, d, r = map(list, zip(*(yawed(t, 85, 30, 4) for t in ra)))
    expected = solar.in_constraint_elementwise(tle_ephem, a, d, times, target_rolls=r)
    unchanged = solar.in_constraint_elementwise(
        tle_ephem, a, d, times, target_rolls=rolls
    )
    assert np.any(np.asarray(expected) != unchanged)
    actual = wrapped.in_constraint_elementwise(
        tle_ephem, ra, dec, times, target_rolls=rolls
    )
    np.testing.assert_array_equal(actual, expected)
    batch = wrapped.in_constraint_batch(
        tle_ephem, ra, dec, indices=[1], target_rolls=rolls
    )
    np.testing.assert_array_equal(batch[:, 0], expected)
    results = wrapped.evaluate_batch(
        tle_ephem, ra, dec, indices=[1], target_rolls=rolls
    )
    np.testing.assert_array_equal(
        [item.constraint_array[0] for item in results], expected
    )
    track = wrapped.evaluate_moving_body(
        tle_ephem, ra, dec, times=times, target_roll=30
    )
    np.testing.assert_array_equal(track.constraint_array, expected)


def test_roll_range_and_sweep_use_instrument_roll(tle_ephem: re.TLEEphemeris) -> None:
    solar = re.SolarRollConstraint(tolerance_deg=12)
    wrapped = solar.boresight_offset(
        roll_deg=17, roll_clockwise=True, yaw_deg=4, twist_deg=28
    )
    rolls = np.arange(0.0, 360.0, 5.0)
    time = tle_ephem.timestamp[0]
    a, d, r = map(list, zip(*(yawed(40, 85, float(t) - 17, 4) for t in rolls)))
    expected = solar.in_constraint_elementwise(
        tle_ephem, a, d, [time] * len(r), target_rolls=[(t + 28) % 360 for t in r]
    )
    assert any(expected) and not all(expected)
    allowed = np.zeros(len(rolls), dtype=bool)
    for lo, hi in wrapped.roll_range(
        time, tle_ephem, 40, 85, n_roll_samples=len(rolls)
    ):
        allowed |= (lo <= rolls) & (rolls <= hi)
    np.testing.assert_array_equal(allowed, np.logical_not(expected))
    # A coarse sweep can miss the allowed interval entirely.
    for n in (1, 2, 4, 8, 72):
        want = all(expected[:: len(rolls) // n])
        assert wrapped.in_constraint(time, tle_ephem, 40, 85, n_roll_samples=n) == want
        assert (
            wrapped.evaluate(
                tle_ephem, 40, 85, indices=[0], n_roll_samples=n
            ).constraint_array[0]
            == want
        )


@pytest.mark.parametrize("reference", [RollReference.NORTH, RollReference.SUN])
def test_twist_after_pitch_and_yaw(
    tle_ephem: re.TLEEphemeris, reference: RollReference
) -> None:
    """Use a stray-light table to read out the absolute roll for each time."""
    table = re.PointSourceTransmittance(
        off_axis_deg=[0, 90, 180],
        azimuth_deg=[0, 90, 180],
        log10_pst=[[-5, -6, -7], [-8, -9, -10], [-11, -12, -13]],
    )
    stray = re.StrayLightConstraint(pst=table, conversion_factor=4e-9)
    wrapped = stray.boresight_offset(
        roll_reference=reference,
        pitch_deg=7,
        yaw_deg=4,
        twist_deg=20,
    )
    indices = [1, 7, 12]
    actual = wrapped.evaluate(tle_ephem, 0, 0, indices=indices, target_roll=30)
    expected_rolls = []
    for i in indices:
        # At (0, 0), +X points along ICRS X and east is ICRS Y.
        roll = 30.0
        if reference == RollReference.SUN:
            sun = tle_ephem.sun_pv.position[i] - tle_ephem.gcrs_pv.position[i]
            roll += float(np.degrees(np.arctan2(-sun[1], sun[2])))
        # Pitch about +Y equals yaw in a frame rolled by -90 degrees,
        # followed by restoring the +90 degrees about the new boresight.
        a, d, r = yawed(0, 0, roll, 4)
        a, d, r = yawed(a, d, r - 90, 7)
        expected_rolls.append((r + 90 + 20) % 360)
    np.testing.assert_allclose(
        actual.constraint_values["roll_deg"], expected_rolls, atol=1e-10, rtol=0
    )


def test_polygon_on_nested_instrument(tle_ephem: re.TLEEphemeris) -> None:
    # Cancel the final local roll so that +Y points east, independent of
    # the polygon leaf's roll sign convention. The star is 2 degrees east
    # of the final boresight. Passing on either parent roll misses it.
    a, d, r = yawed(40, 85, 30, 4)
    a, d, r = yawed(a, d, r + 15, 2)
    star_ra, star_dec, _ = yawed(a, d, 0, 2)
    rule = re.BrightStarConstraint(
        stars=[(star_ra, star_dec)],
        fov_polygon=[(1.8, -0.2), (2.2, -0.2), (2.2, 0.2), (1.8, 0.2)],
    )
    nested = rule.boresight_offset(yaw_deg=2, twist_deg=-r).boresight_offset(
        yaw_deg=4, twist_deg=15
    )
    time = tle_ephem.timestamp[0]
    assert rule.in_constraint(time, tle_ephem, a, d, target_roll=0)
    assert not rule.in_constraint(time, tle_ephem, a, d, target_roll=30)
    assert nested.in_constraint(time, tle_ephem, 40, 85, target_roll=30)
    assert nested.evaluate(
        tle_ephem, 40, 85, indices=[0], target_roll=30
    ).constraint_array[0]
    ranges = nested.roll_range(time, tle_ephem, 40, 85, n_roll_samples=36)
    assert ranges and all(not lo <= 30 <= hi for lo, hi in ranges)


def test_roll_only_and_twist_only(tle_ephem: re.TLEEphemeris) -> None:
    solar = re.SolarRollConstraint(tolerance_deg=10)
    ra = np.arange(0.0, 360.0, 5.0).tolist()
    dec = [15.0] * len(ra)
    expected = solar.in_constraint_batch(
        tle_ephem, ra, dec, indices=[0], target_rolls=[10.0] * len(ra)
    )
    assert expected.any() and not expected.all()
    native = re.Constraint.from_json(solar.model_dump_json())
    for wrapped in (
        solar.boresight_offset(roll_deg=20),
        solar.boresight_offset(twist_deg=20),
        re.Constraint.boresight_offset(native, twist_deg=20),
    ):
        actual = wrapped.in_constraint_batch(
            tle_ephem, ra, dec, indices=[0], target_rolls=[350.0] * len(ra)
        )
        np.testing.assert_array_equal(actual, expected)


def test_field_of_regard_uses_local_roll(tle_ephem: re.TLEEphemeris) -> None:
    """Count clear sky samples at each roll and across a coordinated sweep."""
    n = 128
    i = np.arange(n)
    ra = i * 180 * (3 - np.sqrt(5)) % 360
    dec = np.degrees(np.arcsin(1 - (2 * i + 1) / n))
    solar = re.SolarRollConstraint(tolerance_deg=18)
    wrapped = solar.boresight_offset(yaw_deg=12, twist_deg=15)
    clear = np.zeros(n, dtype=bool)
    for roll in range(0, 360, 60):
        a, d, r = map(list, zip(*(yawed(x, y, roll, 12) for x, y in zip(ra, dec))))
        masked = solar.in_constraint_batch(
            tle_ephem, a, d, indices=[0], target_rolls=[t + 15 for t in r]
        )
        visible = ~masked[:, 0]
        clear |= visible
        fixed = wrapped.instantaneous_field_of_regard(
            tle_ephem, index=0, n_points=n, target_roll=roll
        )
        assert fixed == pytest.approx(4 * np.pi * visible.mean())
    swept = wrapped.instantaneous_field_of_regard(
        tle_ephem, index=0, n_points=n, n_roll_samples=6
    )
    assert swept == pytest.approx(4 * np.pi * clear.mean())


def test_mixed_elementwise_rolls_keep_free_samples(tle_ephem: re.TLEEphemeris) -> None:
    rule = re.SunConstraint(min_angle=90).boresight_offset(yaw_deg=45)
    ra = np.arange(0.0, 360.0, 15.0).tolist()
    rolls: list[float | None] = [None, 30.0] * (len(ra) // 2)
    times = [tle_ephem.timestamp[1]] * len(ra)
    expected = [
        rule.in_constraint(times[0], tle_ephem, a, 10, target_roll=r, n_roll_samples=4)
        for a, r in zip(ra, rolls)
    ]
    mask = rule.in_constraint_elementwise(
        tle_ephem, ra, [10.0] * len(ra), times, target_rolls=rolls, n_roll_samples=4
    )
    result = rule.evaluate_elementwise(
        tle_ephem, ra, [10.0] * len(ra), times, target_rolls=rolls, n_roll_samples=4
    )
    np.testing.assert_array_equal(mask, expected)
    np.testing.assert_array_equal(result.constraint_array, expected)
