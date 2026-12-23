"""Tests for ``get_tt_utc_offset`` and ``julian_epoch`` against astropy."""

from datetime import datetime, timedelta, timezone

import pytest
from astropy.time import Time  # type: ignore[import-untyped]

import rust_ephem

# Either side of the 2015 and 2016 leap seconds, and dates decades apart.
DATES = [
    datetime(1980, 3, 4, 5, 6, 7, 123456),
    datetime(2000, 1, 1, 11, 58, 55, 816000),
    datetime(2015, 6, 30, 23, 59, 59),
    datetime(2015, 7, 1, 0, 0, 0),
    datetime(2016, 12, 31, 23, 59, 59, 999999),
    datetime(2017, 1, 1, 0, 0, 0),
    datetime(2024, 1, 1),
    datetime(2046, 8, 15, 12, 30),
]


@pytest.mark.parametrize("date", DATES)
def test_julian_epoch_matches_astropy(date: datetime) -> None:
    expected = Time(date, scale="utc").tt.jyear
    assert abs(rust_ephem.julian_epoch(date) - expected) < 1e-10


@pytest.mark.parametrize("date", DATES)
def test_tt_utc_offset_matches_astropy(date: datetime) -> None:
    # The TT wall clock reads ahead of the UTC one by the offset.
    expected = (Time(date, scale="utc").tt.datetime - date).total_seconds()
    assert abs(rust_ephem.get_tt_utc_offset(date) - expected) < 2e-6


def test_tt_utc_offset_is_tai_utc_plus_32_184() -> None:
    date = datetime(2024, 1, 1, tzinfo=timezone.utc)
    tai_utc = rust_ephem.get_tai_utc_offset(date)
    assert tai_utc == 37.0
    assert rust_ephem.get_tt_utc_offset(date) == pytest.approx(69.184, abs=1e-9)


def test_tt_utc_offset_steps_at_a_leap_second() -> None:
    before = rust_ephem.get_tt_utc_offset(datetime(2016, 12, 31, 23, 59, 59))
    after = rust_ephem.get_tt_utc_offset(datetime(2017, 1, 1))
    assert before == pytest.approx(68.184, abs=1e-9)
    assert after == pytest.approx(69.184, abs=1e-9)


def test_julian_epoch_of_j2000_and_j2016() -> None:
    # J2000.0 is 2000-01-01 12:00 TT, which is 11:58:55.816 UTC.
    assert rust_ephem.julian_epoch(DATES[1]) == pytest.approx(2000.0, abs=1e-12)
    j2016 = DATES[1] + timedelta(days=16 * 365.25, seconds=-4)
    assert rust_ephem.julian_epoch(j2016) == pytest.approx(2016.0, abs=1e-12)


def test_naive_datetimes_are_utc_and_offsets_are_respected() -> None:
    naive = datetime(2024, 5, 6, 7, 8, 9)
    aware = naive.replace(tzinfo=timezone.utc)
    shifted = aware.astimezone(timezone(timedelta(hours=-7)))
    assert rust_ephem.julian_epoch(naive) == rust_ephem.julian_epoch(aware)
    assert rust_ephem.julian_epoch(shifted) == rust_ephem.julian_epoch(aware)
    assert rust_ephem.get_tt_utc_offset(naive) == rust_ephem.get_tt_utc_offset(shifted)
