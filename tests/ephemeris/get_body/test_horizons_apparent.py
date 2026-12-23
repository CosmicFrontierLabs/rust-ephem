"""Apparent places of bodies read from JPL Horizons.

These tests query Horizons, so they run only when RUST_EPHEM_NETWORK_TESTS is set.
"""

import os
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

import rust_ephem

pytestmark = pytest.mark.skipif(
    not os.environ.get("RUST_EPHEM_NETWORK_TESTS"),
    reason="queries JPL Horizons; set RUST_EPHEM_NETWORK_TESTS=1 to run",
)

CERES = "2000001"


def separation_arcsec(
    a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    a = a / np.linalg.norm(a, axis=1)[:, None]
    b = b / np.linalg.norm(b, axis=1)[:, None]
    sine = np.linalg.norm(np.cross(a, b), axis=1)
    return np.asarray(np.degrees(np.arcsin(sine)) * 3600.0)


@pytest.fixture(params=["ground_ephemeris", "tle_ephemeris"])
def ephemeris(request: pytest.FixtureRequest) -> Any:
    return request.getfixturevalue(request.param)


def test_jwst_near_launch(ensure_planetary_data: None) -> None:
    # JWST coverage starts partway through Dec 25. The usual padded query
    # starts before launch, but the light we receive on Dec 26 left after it.
    begin = datetime(2021, 12, 26, 12, tzinfo=timezone.utc)
    ground = rust_ephem.GroundEphemeris(
        0.0, 0.0, 0.0, begin, begin + timedelta(minutes=2), 60
    )
    state = ground.get_body_pv("-170", use_horizons=True, apparent=True)
    assert state.position.shape == (3, 3)
    assert np.isfinite(state.velocity).all()
    distance = np.linalg.norm(state.position, axis=1)
    assert np.all((distance > 200_000) & (distance < 250_000))


def test_horizons_times_in_any_order(ephemeris: Any) -> None:
    begin = ephemeris.timestamp[0]
    times = [begin + timedelta(minutes=m, seconds=7) for m in (40, 3, 40, 21)]
    for apparent in (False, True):
        state = ephemeris.get_body_pv(
            CERES, use_horizons=True, times=times, apparent=apparent
        )
        ordered = ephemeris.get_body_pv(
            CERES, use_horizons=True, times=sorted(set(times)), apparent=apparent
        )
        np.testing.assert_array_equal(state.position, ordered.position[[2, 0, 2, 1]])
        assert np.linalg.norm(ordered.position[2] - ordered.position[0]) > 1e4


def test_apparent_small_body(ephemeris: Any) -> None:
    geometric = ephemeris.get_body_pv(CERES, use_horizons=True)
    apparent = ephemeris.get_body_pv(CERES, use_horizons=True, apparent=True)
    # Light time and aberration move a main-belt body by tens of arcseconds.
    moved = separation_arcsec(apparent.position, geometric.position)
    assert np.all((moved > 5) & (moved < 60))
    # The velocity is the rate of change of the apparent position (checked
    # between stored rows, where the interpolated observer is smooth).
    begin = ephemeris.timestamp[0]
    times = [begin + timedelta(seconds=600 + k) for k in (-1, 0, 1)]
    state = ephemeris.get_body_pv(CERES, use_horizons=True, times=times, apparent=True)
    np.testing.assert_allclose(
        state.velocity[1],
        (state.position[2] - state.position[0]) / 2.0,
        rtol=0,
        atol=1e-4,
    )

    seen = ephemeris.get_body(CERES, use_horizons=True, apparent=True)
    np.testing.assert_allclose(seen.ra.deg, apparent.ra_deg, rtol=0, atol=1e-11)
    np.testing.assert_allclose(seen.dec.deg, apparent.dec_deg, rtol=0, atol=1e-11)

    result = rust_ephem.SunConstraint(min_angle=45).evaluate_moving_body(
        ephemeris, body=CERES, use_horizons=True, apparent=True
    )
    np.testing.assert_allclose(result.ras, apparent.ra_deg, rtol=0, atol=1e-11)
    np.testing.assert_allclose(result.decs, apparent.dec_deg, rtol=0, atol=1e-11)


def test_apparent_from_horizons_matches_the_kernel(ephemeris: Any) -> None:
    """Mars (Horizons only) is within a metre of its system barycentre (kernel)."""
    horizons = ephemeris.get_body_pv("499", use_horizons=True, apparent=True)
    kernel = ephemeris.get_body_pv("Mars barycenter", apparent=True)
    assert separation_arcsec(horizons.position, kernel.position).max() < 1e-4
    np.testing.assert_allclose(horizons.velocity, kernel.velocity, rtol=0, atol=1e-4)
