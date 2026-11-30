"""Combined batch masks equal the same combination of their children's masks."""

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

import rust_ephem as re

Mask = npt.NDArray[np.bool_]


def sky(count: int) -> tuple[list[float], list[float]]:
    rng = np.random.default_rng(17)
    ras = rng.uniform(0, 360, count)
    decs = np.degrees(np.arcsin(rng.uniform(-1, 1, count)))
    return ras.tolist(), decs.tolist()


# 4,400 targets over the fixture's epochs is enough cells for the combination
# to be shared across threads. 300 targets stay on the calling thread.
@pytest.mark.parametrize("targets", [300, 4_400])
def test_combinations_match_child_masks(ground_ephemeris: Any, targets: int) -> None:
    ras, decs = sky(targets)
    sun = re.SunConstraint(min_angle=40, max_angle=140)
    moon = re.MoonConstraint(min_angle=25)
    earth = re.EarthLimbConstraint(min_angle=25)
    airmass = re.AirmassConstraint(max_airmass=2.5)

    def mask(rule: re.ConstraintConfig) -> Mask:
        return rule.in_constraint_batch(ground_ephemeris, ras, decs)

    s, m, e, a = mask(sun), mask(moon), mask(earth), mask(airmass)
    count = s.astype(int) + m + e + a
    expected: dict[str, tuple[re.ConstraintConfig, Mask]] = {
        "or": (sun | moon | earth, s | m | e),
        "and": (sun & moon & earth, s & m & e),
        "not": (~sun, ~s),
        "xor": (sun ^ moon, s ^ m),
        "at least two": (sun.at_least(2, moon, earth, airmass), count >= 2),
        "nested": ((sun | moon) & ~earth, (s | m) & ~e),
    }
    for name, (rule, combined) in expected.items():
        np.testing.assert_array_equal(mask(rule), combined, err_msg=name)
    # Every operator has both outcomes somewhere, so none passes trivially.
    assert all(c.any() and not c.all() for _, c in expected.values())
