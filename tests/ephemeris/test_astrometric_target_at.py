"""Tests for ``astrometric_target_at`` and the catalogue motion arguments of
``apparent_target_at``: space motion and parallax of catalogue stars."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TypedDict

import astropy.units as u  # type: ignore[import-untyped]
import numpy as np
import numpy.typing as npt
import pytest
from astropy.coordinates import (  # type: ignore[import-untyped]
    CartesianRepresentation,
    SkyCoord,
    get_body_barycentric,
    solar_system_ephemeris,
)
from astropy.time import Time  # type: ignore[import-untyped]

import rust_ephem

KERNEL = Path(__file__).parents[1] / "test_data" / "de440s.bsp"

VALID_TLE1 = "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927"
VALID_TLE2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"

EPOCH = 2016.0
STEP = 60
# Thirty years either side of the catalogue epoch, and close to it.
YEARS = [1986, 2016, 2046]

Floats = npt.NDArray[np.float64]
Observer = (
    rust_ephem.TLEEphemeris | rust_ephem.GroundEphemeris | rust_ephem.FileEphemeris
)


class Star(TypedDict):
    ra: float
    dec: float
    pm_ra_cosdec_mas_yr: float
    pm_dec_mas_yr: float
    parallax_mas: float
    radial_velocity_km_s: float


def star(
    ra: float, dec: float, pm_ra: float, pm_dec: float, parallax: float, rv: float
) -> Star:
    return Star(
        ra=ra,
        dec=dec,
        pm_ra_cosdec_mas_yr=pm_ra,
        pm_dec_mas_yr=pm_dec,
        parallax_mas=parallax,
        radial_velocity_km_s=rv,
    )


STARS = {
    "barnard": star(269.44850252, 4.73942005, -801.551, 10362.394, 546.9759, -110.47),
    "proxima": star(217.39232147, -62.67607512, -3781.741, 769.465, 768.0665, -21.94),
    "61 cyg a": star(316.74847983, 38.76386239, 4164.209, 3249.614, 285.9949, -65.82),
    "polar": star(37.95456067, 89.26410897, 44.48, -11.85, 7.54, -17.4),
    "distant": star(10.0, -5.0, 5.0, -3.0, 1.2, 30.0),
    "ra wrap": star(359.99999, 20.0, 900.0, -100.0, 50.0, 80.0),
}


def begin_of(year: int) -> datetime:
    return datetime(year, 3, 1, tzinfo=timezone.utc)


def times_of(year: int) -> list[datetime]:
    """Between grid rows, on a grid row, and out of order."""
    begin = begin_of(year)
    return [begin + timedelta(seconds=s) for s in (1830.5, 120, 3600)]


def ground_at(year: int) -> rust_ephem.GroundEphemeris:
    begin = begin_of(year)
    return rust_ephem.GroundEphemeris(
        latitude=34.0,
        longitude=-118.0,
        height=100.0,
        begin=begin,
        end=begin + timedelta(hours=1),
        step_size=STEP,
    )


def distant_at(year: int, directory: Path) -> rust_ephem.FileEphemeris:
    """A spacecraft a million kilometres from the Earth, where the parallax of
    a nearby star differs from the geocentre's by milliarcseconds."""
    begin = begin_of(year)
    r = np.array([900000.0, -500000.0, 300000.0])
    v = np.array([0.2, 0.8, -0.4])
    lines = [f"ScenarioEpoch {begin.isoformat()}", "CoordinateSystem GCRS"]
    for seconds in (0, 3600):
        lines.append(f"{seconds} " + " ".join(map(str, [*(r + seconds * v), *v])))
    path = directory / f"observer{year}.txt"
    path.write_text("\n".join(lines) + "\n")
    return rust_ephem.FileEphemeris(
        str(path), begin=begin, end=begin + timedelta(hours=1), step_size=STEP
    )


@pytest.fixture
def ground(ensure_planetary_data: None) -> rust_ephem.GroundEphemeris:
    return ground_at(2046)


@pytest.fixture
def tle(ensure_planetary_data: None) -> rust_ephem.TLEEphemeris:
    begin = begin_of(2024)
    return rust_ephem.TLEEphemeris(
        VALID_TLE1, VALID_TLE2, begin, begin + timedelta(hours=1), STEP
    )


def motion_of(entry: Star) -> dict[str, float]:
    return {k: v for k, v in entry.items() if k not in ("ra", "dec")}  # type: ignore[misc]


def separation_mas(ra1: Floats, dec1: Floats, ra2: Floats, dec2: Floats) -> Floats:
    a = SkyCoord(ra1 * u.deg, dec1 * u.deg)
    b = SkyCoord(ra2 * u.deg, dec2 * u.deg)
    mas: Floats = a.separation(b).to_value(u.mas)
    return mas


def astropy_star(entry: Star, with_distance: bool) -> SkyCoord:
    distance = {}
    if with_distance:
        distance = {
            "distance": (entry["parallax_mas"] * u.mas).to(u.pc, u.parallax()),
            "radial_velocity": entry["radial_velocity_km_s"] * u.km / u.s,
        }
    return SkyCoord(
        ra=entry["ra"] * u.deg,
        dec=entry["dec"] * u.deg,
        pm_ra_cosdec=entry["pm_ra_cosdec_mas_yr"] * u.mas / u.yr,
        pm_dec=entry["pm_dec_mas_yr"] * u.mas / u.yr,
        obstime=Time(EPOCH, format="jyear", scale="tt"),
        **distance,
    )


def astropy_moved(
    entry: Star, times: list[datetime], with_distance: bool
) -> list[SkyCoord]:
    """The barycentric place at each time from astropy's space motion."""
    catalogue = astropy_star(entry, with_distance)
    return [
        catalogue.apply_space_motion(new_obstime=Time(time, scale="utc").tt)
        for time in times
    ]


def observer_barycentric_km(ephem: Observer, times: list[datetime]) -> Floats:
    """Barycentric position of the observer from astropy's reading of the kernel."""
    with solar_system_ephemeris.set(str(KERNEL)):
        earth = get_body_barycentric("earth", Time(times, scale="utc"))
    position: Floats = earth.xyz.to_value(u.km).T + ephem.gcrs_pv_at(times).position
    return position


@pytest.mark.parametrize(
    "cls",
    [
        rust_ephem.TLEEphemeris,
        rust_ephem.SPICEEphemeris,
        rust_ephem.OEMEphemeris,
        rust_ephem.GroundEphemeris,
        rust_ephem.FileEphemeris,
        rust_ephem.ParquetEphemeris,
    ],
)
def test_every_ephemeris_type_has_the_method(cls: type) -> None:
    assert hasattr(cls, "astrometric_target_at")


@pytest.mark.parametrize("year", YEARS)
@pytest.mark.parametrize("name", list(STARS))
def test_space_motion_matches_astropy(name: str, year: int) -> None:
    entry, times = STARS[name], times_of(year)
    ra, dec = ground_at(year).astrometric_target_at(
        entry["ra"],
        entry["dec"],
        times,
        epoch=EPOCH,
        pm_ra_cosdec_mas_yr=entry["pm_ra_cosdec_mas_yr"],
        pm_dec_mas_yr=entry["pm_dec_mas_yr"],
    )
    moved = astropy_moved(entry, times, with_distance=False)
    expected_ra = np.array([m.ra.deg for m in moved])
    expected_dec = np.array([m.dec.deg for m in moved])
    assert np.max(separation_mas(ra, dec, expected_ra, expected_dec)) < 0.01
    # The motion itself is far larger than the agreement asked for.
    if year != 2016:
        catalogue = np.full(3, entry["ra"]), np.full(3, entry["dec"])
        assert np.min(separation_mas(ra, dec, *catalogue)) > 100


@pytest.mark.parametrize("year", YEARS)
@pytest.mark.parametrize("observer", ["ground", "distant"])
@pytest.mark.parametrize("name", list(STARS))
def test_space_motion_and_parallax_match_astropy(
    name: str, observer: str, year: int, tmp_path: Path, ensure_planetary_data: None
) -> None:
    pytest.importorskip("jplephem")
    ephem: Observer = (
        ground_at(year) if observer == "ground" else distant_at(year, tmp_path)
    )
    entry, times = STARS[name], times_of(year)
    ra, dec = ephem.astrometric_target_at(
        entry["ra"], entry["dec"], times, epoch=EPOCH, **motion_of(entry)
    )
    # Independent of the library: astropy's space motion in three dimensions,
    # then the vector from the observer to the star.
    moved = astropy_moved(entry, times, with_distance=True)
    star_km = np.array([m.cartesian.xyz.to_value(u.km) for m in moved])
    from_observer = star_km - observer_barycentric_km(ephem, times)
    expected = SkyCoord(CartesianRepresentation(from_observer.T * u.km))
    assert np.max(separation_mas(ra, dec, expected.ra.deg, expected.dec.deg)) < 0.01


@pytest.mark.parametrize("observer", ["ground", "distant"])
def test_parallax_displacement_is_minus_parallax_times_observer_position(
    observer: str, tmp_path: Path, ensure_planetary_data: None
) -> None:
    pytest.importorskip("jplephem")
    ephem: Observer = (
        ground_at(2016) if observer == "ground" else distant_at(2016, tmp_path)
    )
    times = times_of(2016)
    ra0, dec0, parallax_mas = 269.44850252, 4.73942005, 546.9759
    ra, dec = ephem.astrometric_target_at(
        ra0, dec0, times, epoch=EPOCH, parallax_mas=parallax_mas
    )
    observer_au = observer_barycentric_km(ephem, times) / u.au.to(u.km)
    a, d = np.radians(ra0), np.radians(dec0)
    east = np.array([-np.sin(a), np.cos(a), 0.0])
    north = np.array([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)])
    # First order in the parallax: the neglected term is parallax squared, ~1e-3 mas.
    np.testing.assert_allclose(
        (ra - ra0) * np.cos(d) * 3.6e6, -parallax_mas * observer_au @ east, atol=5e-3
    )
    np.testing.assert_allclose(
        (dec - dec0) * 3.6e6, -parallax_mas * observer_au @ north, atol=5e-3
    )


def test_parallax_is_for_the_observer_not_the_geocentre(
    tmp_path: Path, ensure_planetary_data: None
) -> None:
    entry, times = STARS["proxima"], times_of(2016)
    args = (entry["ra"], entry["dec"], times)
    near = ground_at(2016).astrometric_target_at(*args, epoch=EPOCH, **motion_of(entry))
    far = distant_at(2016, tmp_path).astrometric_target_at(
        *args, epoch=EPOCH, **motion_of(entry)
    )
    # A million kilometres is 0.007 au: up to 5 mas of Proxima's 768 mas parallax.
    shift = separation_mas(*near, *far)
    assert np.all((shift > 0.5) & (shift < 6))


def test_a_star_with_no_motion_is_returned_unchanged(
    ground: rust_ephem.GroundEphemeris,
) -> None:
    ras, decs = np.array([10.0, 123.4, 279.5, 359.9]), np.array([5.0, -62.0, 88.0, 90])
    time = times_of(2046)[0]
    for motion in (
        {},
        {"pm_ra_cosdec_mas_yr": 0.0, "pm_dec_mas_yr": 0.0, "parallax_mas": 0.0},
        {"radial_velocity_km_s": 250.0},
    ):
        ra, dec = ground.astrometric_target_at(ras, decs, time, epoch=EPOCH, **motion)
        np.testing.assert_array_equal(ra, ras)
        np.testing.assert_array_equal(dec, decs)


def test_radial_velocity_needs_a_parallax_to_matter(
    ground: rust_ephem.GroundEphemeris,
) -> None:
    entry, times = STARS["barnard"], times_of(2046)
    proper = {
        "pm_ra_cosdec_mas_yr": entry["pm_ra_cosdec_mas_yr"],
        "pm_dec_mas_yr": entry["pm_dec_mas_yr"],
    }
    args = (entry["ra"], entry["dec"], times)
    without = ground.astrometric_target_at(*args, epoch=EPOCH, **proper)
    with_rv = ground.astrometric_target_at(
        *args, epoch=EPOCH, radial_velocity_km_s=-110.47, **proper
    )
    np.testing.assert_array_equal(with_rv[0], without[0])
    np.testing.assert_array_equal(with_rv[1], without[1])
    # With the parallax, thirty years of approach change the place by ~30 mas.
    full = ground.astrometric_target_at(*args, epoch=EPOCH, **motion_of(entry))
    no_rv = ground.astrometric_target_at(
        *args, epoch=EPOCH, parallax_mas=entry["parallax_mas"], **proper
    )
    assert np.all(separation_mas(*full, *no_rv) > 10)


def test_arrays_scalars_and_single_values_broadcast(
    ground: rust_ephem.GroundEphemeris,
) -> None:
    entries, times = list(STARS.values())[:3], times_of(2046)
    columns = {
        key: np.array([entry[key] for entry in entries])  # type: ignore[literal-required]
        for key in entries[0]
    }
    ras, decs = columns.pop("ra"), columns.pop("dec")
    paired = ground.astrometric_target_at(ras, decs, times, epoch=EPOCH, **columns)
    assert paired[0].shape == paired[1].shape == (3,)
    assert np.all((paired[0] >= 0) & (paired[0] < 360))
    for i, entry in enumerate(entries):
        # Each row is what that star alone at that time gives.
        one = ground.astrometric_target_at(
            entry["ra"], entry["dec"], times[i], epoch=EPOCH, **motion_of(entry)
        )
        assert one[0].shape == one[1].shape == (1,)
        np.testing.assert_allclose(one[0][0], paired[0][i], rtol=0, atol=1e-12)
        np.testing.assert_allclose(one[1][0], paired[1][i], rtol=0, atol=1e-12)
    # One star at several times, and several stars at one time.
    one_star = ground.astrometric_target_at(
        entries[1]["ra"], entries[1]["dec"], times, epoch=EPOCH, **motion_of(entries[1])
    )
    assert one_star[0].shape == (3,)
    np.testing.assert_allclose(one_star[0][1], paired[0][1], rtol=0, atol=1e-12)
    one_time = ground.astrometric_target_at(
        list(ras), list(decs), times[2], epoch=EPOCH, **columns
    )
    np.testing.assert_allclose(one_time[1][2], paired[1][2], rtol=0, atol=1e-12)
    # A single motion value applies to every star.
    shared = ground.astrometric_target_at(
        ras, decs, times, epoch=EPOCH, pm_dec_mas_yr=1000.0
    )
    listed = ground.astrometric_target_at(
        ras, decs, times, epoch=EPOCH, pm_dec_mas_yr=[1000.0] * 3
    )
    np.testing.assert_array_equal(shared[1], listed[1])
    np.testing.assert_allclose(shared[1] - decs, 30.16 / 3600, rtol=1e-3)


@pytest.mark.parametrize(("fixture", "year"), [("ground", 2046), ("tle", 2024)])
def test_apparent_with_motion_is_apparent_of_the_astrometric_place(
    fixture: str, year: int, request: pytest.FixtureRequest
) -> None:
    ephem: Observer = request.getfixturevalue(fixture)
    times = times_of(year)
    entries = list(STARS.values())[:3]
    ras = [entry["ra"] for entry in entries]
    decs = [entry["dec"] for entry in entries]
    motion = {
        key: [entry[key] for entry in entries]  # type: ignore[literal-required]
        for key in motion_of(entries[0])
    }
    ra, dec = ephem.astrometric_target_at(ras, decs, times, epoch=EPOCH, **motion)
    np.testing.assert_array_equal(
        ephem.apparent_target_at(ras, decs, times, epoch=EPOCH, **motion),
        ephem.apparent_target_at(ra, dec, times),
    )
    # An epoch alone moves nothing.
    np.testing.assert_array_equal(
        ephem.apparent_target_at(ras, decs, times, epoch=EPOCH),
        ephem.apparent_target_at(ras, decs, times),
    )


def test_time_range_without_parallax(ground: rust_ephem.GroundEphemeris) -> None:
    with pytest.raises(ValueError, match="outside ephemeris range"):
        ground.astrometric_target_at(
            10.0,
            5.0,
            [begin_of(2046), begin_of(2047)],
            epoch=EPOCH,
            pm_dec_mas_yr=100.0,
        )


@pytest.mark.parametrize("parallax", [1.0, 1e-5])
def test_excessive_space_velocity(
    ground: rust_ephem.GroundEphemeris, parallax: float
) -> None:
    # SOFA can also raise its small-parallax flag on the same row.
    with pytest.raises(ValueError, match="target 1.*velocity"):
        ground.astrometric_target_at(
            10.0,
            5.0,
            begin_of(2046),
            epoch=EPOCH,
            pm_dec_mas_yr=100.0,
            parallax_mas=parallax,
            radial_velocity_km_s=[20.0, 200_000.0],
        )


def test_velocity_correction_does_not_converge(
    ground: rust_ephem.GroundEphemeris,
) -> None:
    # One revolution per year at this distance gives a transverse speed just
    # below 0.5c and exhausts SOFA's velocity correction iterations (status 4).
    with pytest.raises(ValueError, match="target 0.*did not converge"):
        ground.astrometric_target_at(
            0.0,
            0.0,
            begin_of(2046),
            epoch=EPOCH,
            pm_dec_mas_yr=360.0 * 3_600_000,
            parallax_mas=41_000.0,
        )


def test_ra_wrap_with_and_without_motion(ground: rust_ephem.GroundEphemeris) -> None:
    ra, _ = ground.astrometric_target_at(
        [-10.0, -10.0, 720.0, -1e-15],
        5.0,
        begin_of(2046),
        epoch=EPOCH,
        pm_dec_mas_yr=[0.0, 100.0, 0.0, 0.0],
    )
    assert np.all((ra >= 0.0) & (ra < 360.0))
    np.testing.assert_allclose(ra, [350.0, 350.0, 0.0, 0.0], rtol=0, atol=1e-12)


def test_empty_catalogue(ground: rust_ephem.GroundEphemeris) -> None:
    ra, dec = ground.astrometric_target_at([], [], [], epoch=EPOCH)
    assert ra.shape == dec.shape == (0,)
    assert ground.apparent_target_at([], [], [], epoch=EPOCH).shape == (0, 3)
    assert ground.apparent_target_at([], [], []).shape == (0, 3)
    with pytest.raises(ValueError, match="pm_dec_mas_yr has 2 entries"):
        ground.astrometric_target_at([], [], [], epoch=EPOCH, pm_dec_mas_yr=[1.0, 2.0])


def test_invalid_requests(ground: rust_ephem.GroundEphemeris) -> None:
    times = times_of(2046)
    for name in (
        "pm_ra_cosdec_mas_yr",
        "pm_dec_mas_yr",
        "parallax_mas",
        "radial_velocity_km_s",
    ):
        with pytest.raises(ValueError, match=f"{name} needs the epoch"):
            ground.apparent_target_at(10.0, 5.0, times, **{name: 1.0})
        with pytest.raises(ValueError, match=rf"{name}\[1\] is NaN"):
            ground.astrometric_target_at(
                10.0, 5.0, times, epoch=EPOCH, **{name: [1.0, float("nan"), 2.0]}
            )
    with pytest.raises(TypeError):
        ground.astrometric_target_at(10.0, 5.0, times)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="epoch is NaN"):
        ground.astrometric_target_at(10.0, 5.0, times, epoch=float("nan"))
    with pytest.raises(ValueError, match="parallax_mas has 2 entries; expected 1 or 3"):
        ground.astrometric_target_at(
            10.0, 5.0, times, epoch=EPOCH, parallax_mas=[1.0, 2.0]
        )
    with pytest.raises(ValueError, match=r"decs\[0\] is 95"):
        ground.astrometric_target_at(10.0, 95.0, times, epoch=EPOCH)
    with pytest.raises(ValueError, match="outside ephemeris range"):
        ground.astrometric_target_at(
            10.0, 5.0, begin_of(2047), epoch=EPOCH, parallax_mas=100.0
        )
