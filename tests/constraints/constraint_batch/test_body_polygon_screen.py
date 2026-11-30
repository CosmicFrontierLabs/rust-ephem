"""The screened body-polygon batch mask agrees with exact single-target results."""

from typing import Any

import numpy as np
import pytest

import rust_ephem as re

POLYGON = [(-20.0, -5.0), (10.0, -10.0), (5.0, 15.0)]


@pytest.mark.parametrize(
    ("roll_deg", "targets"),
    [
        (45.0, 600),
        (None, 600),
        # Enough target/time pairs for the multithreaded screening path.
        (45.0, 4_400),
    ],
)
def test_body_polygon_mask_matches_single_target_evaluation(
    ground_ephemeris: Any, roll_deg: float | None, targets: int
) -> None:
    rng = np.random.default_rng(5)
    sky_ra = rng.uniform(0, 360, 40_000)
    sky_dec = np.degrees(np.arcsin(rng.uniform(-1, 1, 40_000)))
    # Keep the directions near the Moon, where the polygon edge falls, and
    # fill the rest of the sample from the whole sky.
    near_moon = re.BodyConstraint(body="Moon", min_angle=30).in_constraint_batch(
        ground_ephemeris, sky_ra.tolist(), sky_dec.tolist()
    )
    near = np.flatnonzero(near_moon.any(axis=1))[: targets * 2 // 3]
    far = np.flatnonzero(~near_moon.any(axis=1))[: targets - near.size]
    chosen = np.concatenate([near, far])
    assert chosen.size == targets
    ras, decs = sky_ra[chosen].tolist(), sky_dec[chosen].tolist()

    rule = re.BodyConstraint(body="Moon", fov_polygon=POLYGON, roll_deg=roll_deg)
    mask = rule.in_constraint_batch(ground_ephemeris, ras, decs)
    expected = np.array(
        [
            rule.evaluate(ground_ephemeris, ra, dec).constraint_array
            for ra, dec in zip(ras, decs)
        ]
    )

    assert expected.any() and not expected.all()
    np.testing.assert_array_equal(mask, expected)
