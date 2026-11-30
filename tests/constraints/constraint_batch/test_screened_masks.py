"""Screened batch masks agree with exact single-target evaluation."""

from typing import Any

import numpy as np
import pytest

import rust_ephem as re

RULES: dict[str, re.ConstraintConfig] = {
    "sun": re.SunConstraint(min_angle=40, max_angle=140),
    "moon": re.MoonConstraint(min_angle=25, max_angle=140),
    "moon-limb": re.MoonLimbConstraint(min_angle=45),
    "earth-limb": re.EarthLimbConstraint(min_angle=25, max_angle=85),
    "orbit-ram": re.OrbitRamConstraint(min_angle=30, max_angle=120),
    "orbit-pole": re.OrbitPoleConstraint(min_angle=15, max_angle=65),
    "body-circle": re.BodyConstraint(body="Moon", min_angle=35, max_angle=110),
    "moon-phase-distance": re.MoonPhaseConstraint(
        max_illumination=1,
        min_distance=25,
        max_distance=140,
        enforce_when_below_horizon=True,
    ),
    "solar-roll": re.SolarRollConstraint(
        roll_deg=37, tolerance_deg=35, panel_normal=(0, 1, 2)
    ),
    "solar-roll-wide": re.SolarRollConstraint(roll_deg=-270, tolerance_deg=115),
    "altaz-limits": re.AltAzConstraint(
        min_altitude=10, max_altitude=70, min_azimuth=310, max_azimuth=40
    ),
    "altaz-azimuth-only": re.AltAzConstraint(min_azimuth=20, max_azimuth=310),
    "altaz-polygon": re.AltAzConstraint(polygon=[(10, 20), (25, 80), (70, 35)]),
}


def sky(count: int) -> tuple[list[float], list[float]]:
    rng = np.random.default_rng(13)
    ras = rng.uniform(0, 360, count)
    decs = np.degrees(np.arcsin(rng.uniform(-1, 1, count)))
    return ras.tolist(), decs.tolist()


def single_target_mask(
    rule: re.ConstraintConfig, ephemeris: Any, ras: list[float], decs: list[float]
) -> np.ndarray[Any, np.dtype[np.bool_]]:
    return np.array(
        [
            rule.evaluate(ephemeris, ra, dec).constraint_array
            for ra, dec in zip(ras, decs)
        ]
    )


@pytest.mark.parametrize("name", RULES)
@pytest.mark.parametrize("ephemeris_fixture", ["ground_ephemeris", "tle_ephemeris"])
def test_batch_mask_matches_single_target_evaluation(
    name: str, ephemeris_fixture: str, request: pytest.FixtureRequest
) -> None:
    ephemeris = request.getfixturevalue(ephemeris_fixture)
    ras, decs = sky(400)
    rule = RULES[name]

    mask = rule.in_constraint_batch(ephemeris, ras, decs)

    np.testing.assert_array_equal(mask, single_target_mask(rule, ephemeris, ras, decs))


@pytest.mark.parametrize("name", ["sun", "solar-roll"])
def test_multithreaded_mask_matches_single_target_evaluation(
    name: str, ground_ephemeris: Any
) -> None:
    # Enough target/time pairs for rows to be shared across threads.
    ras, decs = sky(4_400)
    rule = RULES[name]

    mask = rule.in_constraint_batch(ground_ephemeris, ras, decs)

    assert mask.any() and not mask.all()
    np.testing.assert_array_equal(
        mask, single_target_mask(rule, ground_ephemeris, ras, decs)
    )
