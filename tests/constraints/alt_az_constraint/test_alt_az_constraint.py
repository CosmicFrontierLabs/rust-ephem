"""
Test suite for AltAzConstraint.
"""

import json
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import ValidationError

from rust_ephem import Constraint
from rust_ephem.constraints import AltAzConstraint, CombinedConstraintConfig

if TYPE_CHECKING:
    import rust_ephem


class TestAltAzConstraint:
    """Test AltAzConstraint functionality."""

    def test_alt_az_constraint_creation_basic(self) -> None:
        """Test creating alt-az constraint with basic parameters."""
        constraint = AltAzConstraint(min_altitude=10.0, max_altitude=80.0)
        assert constraint.min_altitude == 10.0
        assert constraint.max_altitude == 80.0

    def test_alt_az_constraint_creation_with_azimuth(self) -> None:
        """Test creating alt-az constraint with azimuth limits."""
        constraint = AltAzConstraint(
            min_altitude=20.0, max_altitude=70.0, min_azimuth=90.0, max_azimuth=270.0
        )
        assert constraint.min_azimuth == 90.0
        assert constraint.max_azimuth == 270.0

    def test_alt_az_constraint_creation_with_polygon(self) -> None:
        """Test creating alt-az constraint with polygon."""
        polygon = [(10.0, 0.0), (10.0, 90.0), (80.0, 90.0), (80.0, 0.0)]
        constraint = AltAzConstraint(polygon=polygon)
        assert constraint.polygon == polygon

    def test_alt_az_constraint_validation_valid_basic(self) -> None:
        """Test alt-az constraint parameter validation with valid basic."""
        AltAzConstraint(min_altitude=10.0, max_altitude=80.0)

    def test_alt_az_constraint_validation_invalid_altitude_low(self) -> None:
        """Test alt-az constraint parameter validation with invalid low altitude."""
        with pytest.raises(ValidationError):
            AltAzConstraint(min_altitude=-90.5)

    def test_alt_az_constraint_validation_invalid_altitude_high(self) -> None:
        """Test alt-az constraint parameter validation with invalid high altitude."""
        with pytest.raises(ValidationError):
            AltAzConstraint(max_altitude=100.0)

    def test_alt_az_constraint_validation_invalid_azimuth_low(self) -> None:
        """Test alt-az constraint parameter validation with invalid low azimuth."""
        with pytest.raises(ValidationError):
            AltAzConstraint(min_altitude=10.0, min_azimuth=-10.0)

    def test_alt_az_constraint_validation_invalid_azimuth_high(self) -> None:
        """Test alt-az constraint parameter validation with invalid high azimuth."""
        with pytest.raises(ValidationError):
            AltAzConstraint(min_altitude=10.0, max_azimuth=400.0)

    def test_alt_az_constraint_validation_invalid_polygon_few_points(self) -> None:
        """Test alt-az constraint with invalid polygon - should still create but may fail later."""
        # Pydantic doesn't validate polygon, so this should create the constraint
        constraint = AltAzConstraint(polygon=[(10.0, 0.0), (20.0, 0.0)])
        assert constraint.polygon == [(10.0, 0.0), (20.0, 0.0)]

    def test_alt_az_constraint_evaluation_type(
        self, ground_ephemeris: "rust_ephem.GroundEphemeris"
    ) -> None:
        """Test alt-az constraint evaluation returns bool."""
        constraint = AltAzConstraint(min_altitude=10.0, max_altitude=80.0)
        result = constraint.evaluate(ground_ephemeris, target_ra=0.0, target_dec=35.0)
        assert isinstance(result.all_satisfied, bool)

    def test_alt_az_constraint_batch_shape(
        self, ground_ephemeris: "rust_ephem.GroundEphemeris"
    ) -> None:
        """Test batch alt-az constraint evaluation shape."""
        constraint = AltAzConstraint(min_altitude=10.0, max_altitude=80.0)
        target_ras = [0.0, 90.0, 180.0]
        target_decs = [35.0, 35.0, -27.0]
        result = constraint.in_constraint_batch(
            ground_ephemeris, target_ras, target_decs
        )
        assert result.shape == (3, len(ground_ephemeris.timestamp))


def _sky_grid() -> tuple[list[float], list[float]]:
    """Targets spread over the whole sky, so many lie below the horizon."""
    ras = [float(ra) for ra in range(0, 360, 15) for _ in range(-80, 81, 10)]
    decs = [float(dec) for _ in range(0, 360, 15) for dec in range(-80, 81, 10)]
    return ras, decs


def _altaz(
    ephemeris: "rust_ephem.GroundEphemeris", ras: list[float], decs: list[float]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Altitude and azimuth of each target at each time, shape (targets, times)."""
    grids = [
        np.asarray(ephemeris.radec_to_altaz(ra, dec)) for ra, dec in zip(ras, decs)
    ]
    return (
        np.array([grid[:, 0] for grid in grids]),
        np.array([grid[:, 1] for grid in grids]),
    )


class TestSignedMinimumAltitude:
    """A lower altitude bound below the local horizontal plane."""

    @pytest.mark.parametrize("min_altitude", [-90.0, -5.0, -0.25, 0.0, 30.0, 90.0])
    def test_model_accepts_physical_range(self, min_altitude: float) -> None:
        assert AltAzConstraint(min_altitude=min_altitude).min_altitude == min_altitude

    @pytest.mark.parametrize("min_altitude", [-90.5, -180.0, 90.5, float("nan")])
    def test_model_rejects_out_of_range(self, min_altitude: float) -> None:
        with pytest.raises(ValidationError):
            AltAzConstraint(min_altitude=min_altitude)

    @pytest.mark.parametrize(
        ("min_altitude", "max_altitude"), [(20.0, 10.0), (10.0, 10.0)]
    )
    def test_model_rejects_inverted_bounds(
        self, min_altitude: float, max_altitude: float
    ) -> None:
        with pytest.raises(ValidationError, match="max_altitude must be greater"):
            AltAzConstraint(min_altitude=min_altitude, max_altitude=max_altitude)

    def test_model_rejects_negative_upper_bound(self) -> None:
        with pytest.raises(ValidationError):
            AltAzConstraint(min_altitude=-10.0, max_altitude=-5.0)

    def test_model_round_trip_preserves_sign(self) -> None:
        constraint = AltAzConstraint(min_altitude=-5.0, max_altitude=20.0)
        payload = json.loads(constraint.model_dump_json())
        assert payload["min_altitude"] == -5.0
        assert payload["max_altitude"] == 20.0
        restored = CombinedConstraintConfig.validate_json(constraint.model_dump_json())
        assert restored == constraint

    def test_model_round_trip_preserves_sign_without_upper_bound(self) -> None:
        constraint = AltAzConstraint(min_altitude=-5.0)
        payload = json.loads(constraint.model_dump_json())
        assert payload["min_altitude"] == -5.0
        assert payload["max_altitude"] is None
        restored = CombinedConstraintConfig.validate_json(constraint.model_dump_json())
        assert isinstance(restored, AltAzConstraint)
        assert restored.min_altitude == -5.0
        assert restored.max_altitude is None

    def test_native_json_round_trip_preserves_sign(self) -> None:
        native = Constraint.from_json(
            '{"type": "alt_az", "min_altitude": -5.0, "max_altitude": 20.0}'
        )
        payload = json.loads(native.to_json())
        assert payload["min_altitude"] == -5.0
        assert payload["max_altitude"] == 20.0

    def test_native_json_round_trip_preserves_sign_without_upper_bound(self) -> None:
        native = Constraint.from_json('{"type": "alt_az", "min_altitude": -5.0}')
        payload = json.loads(native.to_json())
        assert payload["min_altitude"] == -5.0
        assert payload.get("max_altitude") is None

    def test_native_constructor_preserves_sign(self) -> None:
        payload = json.loads(Constraint.alt_az(min_altitude=-5.0).to_json())
        assert payload == {"type": "alt_az", "min_altitude": -5.0}

    @pytest.mark.parametrize(
        "payload",
        [
            {"type": "alt_az", "min_altitude": -90.5},
            {"type": "alt_az", "min_altitude": 91.0},
            {"type": "alt_az", "max_altitude": -1.0},
            {"type": "alt_az", "min_altitude": 20.0, "max_altitude": -5.0},
            {"type": "alt_az", "min_altitude": 20.0, "max_altitude": 10.0},
        ],
    )
    def test_native_json_rejects_out_of_range_and_inverted(
        self, payload: dict[str, object]
    ) -> None:
        with pytest.raises(ValueError, match="alt_az"):
            Constraint.from_json(json.dumps(payload))

    @pytest.mark.parametrize(
        ("min_altitude", "max_altitude"),
        [(-90.5, None), (91.0, None), (20.0, 10.0), (None, -1.0)],
    )
    def test_native_constructor_rejects_out_of_range_and_inverted(
        self, min_altitude: float | None, max_altitude: float | None
    ) -> None:
        with pytest.raises(ValueError, match="altitude"):
            Constraint.alt_az(min_altitude=min_altitude, max_altitude=max_altitude)

    def test_range_through_zero_matches_altitudes(
        self, ground_ephemeris: "rust_ephem.GroundEphemeris"
    ) -> None:
        """Bounds of -5 and +20 admit exactly the altitudes in that interval."""
        ras, decs = _sky_grid()
        altitude, _ = _altaz(ground_ephemeris, ras, decs)
        constraint = AltAzConstraint(min_altitude=-5.0, max_altitude=20.0)
        violated = constraint.in_constraint_batch(ground_ephemeris, ras, decs)

        # Leave a hair around each bound for the two code paths' rounding.
        clear = (np.abs(altitude + 5.0) > 1e-6) & (np.abs(altitude - 20.0) > 1e-6)
        expected = (altitude < -5.0) | (altitude > 20.0)
        np.testing.assert_array_equal(violated[clear], expected[clear])

        # The example covers each side of zero and both violated regions.
        assert np.any((altitude > -5.0) & (altitude < 0.0) & ~violated)
        assert np.any((altitude > 0.0) & (altitude < 20.0) & ~violated)
        assert np.any((altitude < -6.0) & violated)
        assert np.any((altitude > 21.0) & violated)

    def test_computed_altitude_as_bound_is_inclusive_on_every_path(
        self, ground_ephemeris: "rust_ephem.GroundEphemeris"
    ) -> None:
        """A measured altitude used as the bound passes its own sample.

        The bound is the altitude exactly as computed, with all its digits, so
        this fails if any path (the native constructor, a native JSON round
        trip, or the model) moves the bound by even one unit in the last place.

        The whole grid and a single sample are checked against their own
        altitudes: frame rotations are interpolated between neighbouring
        samples, so a sample evaluated alone can differ from the same sample
        on the grid in the last digits (about 1e-14 degrees).
        """
        ra, dec = 270.0, 0.0
        on_grid = np.asarray(ground_ephemeris.radec_to_altaz(ra, dec))[:, 0]
        # Index 41 (about -1.9966 degrees) is a value that a parse which is
        # not exact moves upward; the rest widen the net.
        assert on_grid[41] < 0.0

        def grid_violated(
            constraint: "Constraint | AltAzConstraint", sample: int
        ) -> bool:
            batch = constraint.in_constraint_batch(ground_ephemeris, [ra], [dec])
            return bool(batch[0, sample])

        def alone_violated(
            constraint: "Constraint | AltAzConstraint", sample: int
        ) -> bool:
            single = constraint.evaluate(ground_ephemeris, ra, dec, indices=[sample])
            return bool(single.constraint_array[0])

        for sample in range(len(on_grid)):
            alone = ground_ephemeris.radec_to_altaz(ra, dec, time_indices=[sample])
            for value, violated in (
                (on_grid[sample], grid_violated),
                (np.asarray(alone)[0, 0], alone_violated),
            ):
                bound = float(value)
                native = Constraint.alt_az(min_altitude=bound)
                round_tripped = Constraint.from_json(native.to_json())
                assert json.loads(native.to_json())["min_altitude"] == bound
                assert json.loads(round_tripped.to_json())["min_altitude"] == bound
                assert not violated(native, sample), (sample, bound)
                assert not violated(round_tripped, sample), (sample, bound)
                assert not violated(AltAzConstraint(min_altitude=bound), sample)

                # The next float up is a bound the same sample falls below.
                above = float(np.nextafter(bound, np.inf))
                native_above = Constraint.alt_az(min_altitude=above)
                assert violated(Constraint.from_json(native_above.to_json()), sample)
                assert violated(AltAzConstraint(min_altitude=above), sample)

    def test_signed_bound_differs_from_horizontal_bound(
        self, ground_ephemeris: "rust_ephem.GroundEphemeris"
    ) -> None:
        """Directions between -5 and 0 pass only with the signed bound."""
        ras, decs = _sky_grid()
        altitude, _ = _altaz(ground_ephemeris, ras, decs)
        signed = AltAzConstraint(min_altitude=-5.0).in_constraint_batch(
            ground_ephemeris, ras, decs
        )
        horizontal = AltAzConstraint(min_altitude=0.0).in_constraint_batch(
            ground_ephemeris, ras, decs
        )
        band = (altitude > -4.9) & (altitude < -0.1)
        assert band.any()
        assert not signed[band].any()
        assert horizontal[band].all()

    def test_single_target_evaluate_agrees_with_batch(
        self, ground_ephemeris: "rust_ephem.GroundEphemeris"
    ) -> None:
        ras, decs = _sky_grid()
        constraint = AltAzConstraint(min_altitude=-5.0, max_altitude=20.0)
        batch = constraint.in_constraint_batch(ground_ephemeris, ras, decs)
        for i in range(0, len(ras), 37):
            result = constraint.evaluate(ground_ephemeris, ras[i], decs[i])
            np.testing.assert_array_equal(
                np.asarray(result.constraint_array, dtype=bool), batch[i]
            )

    def test_positive_limits_unchanged(
        self, ground_ephemeris: "rust_ephem.GroundEphemeris"
    ) -> None:
        ras, decs = _sky_grid()
        altitude, _ = _altaz(ground_ephemeris, ras, decs)
        violated = AltAzConstraint(
            min_altitude=10.0, max_altitude=80.0
        ).in_constraint_batch(ground_ephemeris, ras, decs)
        clear = (np.abs(altitude - 10.0) > 1e-6) & (np.abs(altitude - 80.0) > 1e-6)
        expected = (altitude < 10.0) | (altitude > 80.0)
        np.testing.assert_array_equal(violated[clear], expected[clear])

    def test_obstruction_excludes_direction_inside_altitude_interval(
        self, ground_ephemeris: "rust_ephem.GroundEphemeris"
    ) -> None:
        """An obstruction still excludes a direction the altitude limits admit."""
        ras, decs = _sky_grid()
        altitude, azimuth = _altaz(ground_ephemeris, ras, decs)
        limits = AltAzConstraint(min_altitude=-5.0, max_altitude=20.0)
        # A structure blocking the eastern sky: only azimuths 180-360 are open.
        obstruction = AltAzConstraint(min_azimuth=180.0, max_azimuth=360.0)
        combined = limits | obstruction

        limits_violated = limits.in_constraint_batch(ground_ephemeris, ras, decs)
        combined_violated = combined.in_constraint_batch(ground_ephemeris, ras, decs)

        inside = (altitude > -4.9) & (altitude < 19.9)
        blocked = inside & (azimuth > 1.0) & (azimuth < 179.0)
        open_sky = inside & (azimuth > 181.0) & (azimuth < 359.0)
        assert blocked.any() and open_sky.any()
        assert not limits_violated[blocked].any()
        assert combined_violated[blocked].all()
        assert not combined_violated[open_sky].any()
