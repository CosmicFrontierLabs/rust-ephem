"""min_stars: the number of stars inside the field that gives a violation."""

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import ValidationError

import rust_ephem
from rust_ephem import BrightStarConstraint
from rust_ephem.constraints import AtLeastConstraint

_BEGIN = datetime(2030, 3, 1, tzinfo=timezone.utc)
_TIMES = [_BEGIN + timedelta(minutes=10 * n) for n in range(7)]
_HALF = 0.05
_POLYGON = [(-_HALF, -_HALF), (_HALF, -_HALF), (_HALF, 2 * _HALF), (-_HALF, 2 * _HALF)]
_FIELDS: dict[str, dict[str, Any]] = {
    "circle": {"fov_radius": 0.06},
    "polygon": {"fov_polygon": _POLYGON},
    "polygon_fixed_roll": {"fov_polygon": _POLYGON, "roll_deg": 40.0},
}


@pytest.fixture(scope="module")
def ephemeris() -> rust_ephem.FileEphemeris:
    position = np.tile([200000.0, 0.0, 0.0], (len(_TIMES), 1))
    return rust_ephem.FileEphemeris.from_arrays(_TIMES, position, position_unit="km")


def _stars_and_targets() -> tuple[list[tuple[float, float]], list[float], list[float]]:
    """Twelve stars in a square 0.3 degrees on a side, and targets on a grid in it."""
    rng = np.random.default_rng(5)
    stars = [(120.0 + e, 10.0 + n) for e, n in rng.uniform(-0.15, 0.15, (12, 2))]
    steps = np.linspace(-0.1, 0.1, 9)
    east, north = (grid.ravel() for grid in np.meshgrid(steps, steps))
    return stars, (120.0 + east).tolist(), (10.0 + north).tolist()


def _counted(
    stars: list[tuple[float, float]], count: int, field: dict[str, Any]
) -> AtLeastConstraint:
    """The same rule from one constraint for each star."""
    return AtLeastConstraint(
        min_violated=count,
        constraints=[BrightStarConstraint(stars=[star], **field) for star in stars],
    )


@pytest.mark.parametrize("field", _FIELDS)
@pytest.mark.parametrize("count", [1, 2, 3])
def test_batch_matches_a_count_of_single_star_constraints(
    ephemeris: rust_ephem.FileEphemeris, field: str, count: int
) -> None:
    stars, ras, decs = _stars_and_targets()
    single = BrightStarConstraint(stars=stars, min_stars=count, **_FIELDS[field])
    expected = np.asarray(
        _counted(stars, count, _FIELDS[field]).in_constraint_batch(ephemeris, ras, decs)
    )
    found = np.asarray(single.in_constraint_batch(ephemeris, ras, decs))
    assert found.shape == (len(ras), len(ephemeris.timestamp))
    assert (found == expected).all()
    if field != "polygon":
        # with a free roll few targets have enough stars at every roll
        assert found.any() and not found.all()


@pytest.mark.parametrize("field", ["circle", "polygon"])
@pytest.mark.parametrize("count", [1, 2, 3])
def test_given_rolls_match_a_count_of_single_star_constraints(
    ephemeris: rust_ephem.FileEphemeris, field: str, count: int
) -> None:
    stars, ras, decs = _stars_and_targets()
    rolls = np.linspace(0.0, 355.0, len(ras)).tolist()
    times = [ephemeris.timestamp[3]] * len(ras)
    single = BrightStarConstraint(stars=stars, min_stars=count, **_FIELDS[field])

    def run(constraint: Any) -> npt.NDArray[np.bool_]:
        return np.asarray(
            constraint.in_constraint_elementwise(
                ephemeris, ras, decs, times, target_rolls=rolls
            )
        )

    found = run(single)
    assert (found == run(_counted(stars, count, _FIELDS[field]))).all()
    assert found.any() and not found.all()


@pytest.mark.parametrize("field", _FIELDS)
def test_evaluate_counts_the_stars_in_the_field(
    ephemeris: rust_ephem.FileEphemeris, field: str
) -> None:
    # three stars at the target and one far from it
    stars = [(120.0, 10.0), (120.001, 10.0), (120.0, 10.001), (140.0, -20.0)]
    for count, violated in ((1, True), (3, True), (4, False)):
        constraint = BrightStarConstraint(
            stars=stars, min_stars=count, **_FIELDS[field]
        )
        result = constraint.evaluate(ephemeris, target_ra=120.0, target_dec=10.0)
        assert all(result.constraint_array) is violated
        assert any(result.constraint_array) is violated


def test_default_is_one_star(ephemeris: rust_ephem.FileEphemeris) -> None:
    stars, ras, decs = _stars_and_targets()
    default = BrightStarConstraint(stars=stars, fov_polygon=_POLYGON, roll_deg=0.0)
    one = default.model_copy(update={"min_stars": 1})
    assert default.min_stars == 1
    assert (
        np.asarray(default.in_constraint_batch(ephemeris, ras, decs))
        == np.asarray(one.in_constraint_batch(ephemeris, ras, decs))
    ).all()


def test_static_constructor_takes_min_stars(
    ephemeris: rust_ephem.FileEphemeris,
) -> None:
    stars = [(120.0, 10.0), (120.001, 10.0)]
    for count, violated in ((2, True), (3, False)):
        constraint = rust_ephem.Constraint.bright_star(
            stars=stars, fov_radius=0.06, min_stars=count
        )
        result = constraint.evaluate(
            ephemeris=ephemeris, target_ra=120.0, target_dec=10.0
        )
        assert any(result.constraint_array) is violated


def test_json_without_min_stars_needs_one_star(
    ephemeris: rust_ephem.FileEphemeris,
) -> None:
    constraint = rust_ephem.Constraint.from_json(
        '{"type": "bright_star", "stars": [[120.0, 10.0]], "fov_radius": 0.06}'
    )
    result = constraint.evaluate(ephemeris=ephemeris, target_ra=120.0, target_dec=10.0)
    assert all(result.constraint_array)


def test_min_stars_below_one_is_rejected() -> None:
    with pytest.raises(ValidationError):
        BrightStarConstraint(stars=[(0.0, 0.0)], fov_radius=1.0, min_stars=0)
    with pytest.raises(ValueError, match="min_stars"):
        rust_ephem.Constraint.bright_star(
            stars=[(0.0, 0.0)], fov_radius=1.0, min_stars=0
        )
    with pytest.raises(ValueError, match="min_stars"):
        rust_ephem.Constraint.from_json(
            '{"type": "bright_star", "stars": [[0.0, 0.0]], "fov_radius": 1.0, "min_stars": 0}'
        )


@pytest.mark.parametrize("field", ["circle", "polygon"])
@pytest.mark.parametrize("count", [1, 2, 3])
def test_count_holds_in_a_tree_with_a_roll_dependent_constraint(
    ephemeris: rust_ephem.FileEphemeris, field: str, count: int
) -> None:
    stars, ras, decs = _stars_and_targets()
    # depends on roll and is never violated, so the tree is swept in roll
    never = rust_ephem.SolarRollConstraint(tolerance_deg=180.0)
    single = BrightStarConstraint(stars=stars, min_stars=count, **_FIELDS[field])
    counted = _counted(stars, count, _FIELDS[field])
    for rolls in (None, np.linspace(0.0, 355.0, len(ras)).tolist()):
        found = (single | never).in_constraint_batch(
            ephemeris, ras, decs, target_rolls=rolls
        )
        expected = (counted | never).in_constraint_batch(
            ephemeris, ras, decs, target_rolls=rolls
        )
        assert (np.asarray(found) == np.asarray(expected)).all()
