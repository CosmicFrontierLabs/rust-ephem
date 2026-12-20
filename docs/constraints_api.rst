Constraints API Reference
=========================

This page provides complete API documentation for the constraint system in
``rust-ephem``. Constraints are used to evaluate observational restrictions
for satellite and astronomical observation planning.

.. contents:: Table of Contents
   :local:
   :depth: 3

Overview
--------

The constraint system provides two complementary APIs:

1. **Rust-backed Constraint class**: Low-level interface with factory methods
   for creating constraints directly in Rust. Faster for simple use cases.

2. **Pydantic configuration models**: Type-safe Python models that serialize
   to/from JSON and support operator-based composition. Recommended for most users.

Both APIs can be used interchangeably and produce identical results.

``route_around`` is available on both APIs for single-waypoint slew routing.
See :doc:`planning_constraints` for its faithful and growing-margin modes,
sample-grid semantics, and the ``RouteResult`` fields.

Quick Start
-----------

.. code-block:: python

   import rust_ephem
   from rust_ephem.constraints import SunConstraint, MoonConstraint
   from datetime import datetime, timezone

   # Ensure planetary ephemeris is loaded
   rust_ephem.ensure_planetary_ephemeris()

   # Create ephemeris
   ephem = rust_ephem.TLEEphemeris(
       norad_id=25544,  # ISS
       begin=datetime(2024, 1, 1, tzinfo=timezone.utc),
       end=datetime(2024, 1, 2, tzinfo=timezone.utc),
       step_size=300
   )

   # Create combined constraint using operators
   constraint = SunConstraint(min_angle=45.0) | MoonConstraint(min_angle=10.0)

   # Evaluate for a target (Crab Nebula)
   result = constraint.evaluate(ephem, target_ra=83.63, target_dec=22.01)

   print(f"All satisfied: {result.all_satisfied}")
   print(f"Violations: {len(result.violations)}")
   print(f"Visibility windows: {len(result.visibility)}")


.. _spacecraft-roll:

Spacecraft roll
---------------

Every constraint in a tree uses the same ``target_roll`` (or per-target
``target_rolls`` entry), measured in degrees right-handed about the boresight
(+X). In the default north reference frame, body +Y (polygon +u) points
east and body +Z (polygon +v) points north at zero roll. At +90°, +Y and
+u point north, while +Z and +v point west. The same convention applies
to each sample in a coordinated roll sweep and to fixed polygon ``roll_deg``.

.. _polygon-roll-migration:

Updating polygon rolls from 0.19.2 and earlier
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. warning::
   Older versions interpreted polygon roll as the position angle of +v,
   measured east of north. JSON and TOML files do not record the roll
   convention. Loading an old file leaves the numbers unchanged, so a
   polygon can cover a different part of the sky without a warning.

To preserve the previous orientation, find each ``bright_star`` or ``body``
constraint with ``fov_polygon``, including those inside combined constraints.
Replace its numeric ``roll_deg`` with ``(-old_roll_deg) % 360`` once.
For example, change 30 to 330 to keep +v pointing 30° east of north.
Leave missing or null rolls and all other constraint types unchanged.

An explicit ``target_roll`` or ``target_rolls`` entry overrides the saved
polygon roll. If you passed a position angle to a polygon alone, apply the
same conversion to that argument. If you previously negated the spacecraft
roll for a separate polygon check, remove that workaround and pass the
same spacecraft roll to all constraints.

Constraint Class (Rust Backend)
-------------------------------

The low-level ``Constraint`` class provides direct access to Rust constraint evaluation
for maximum performance. Single-target methods accept ``target_roll`` and batch
methods accept per-target ``target_rolls``. Omitting the roll uses a coordinated
sweep for roll-dependent constraints, controlled by ``n_roll_samples``.
The Pydantic models (``SunConstraint``, ``MoonConstraint``, etc.) provide typed
configuration and convenient composition around the same native evaluators.

Factory Methods
^^^^^^^^^^^^^^^

.. py:staticmethod:: Constraint.sun_proximity(min_angle, max_angle=None)

   Create a Sun proximity constraint.

   :param float min_angle: Minimum allowed angular separation from Sun in degrees (0-180)
   :param float max_angle: Maximum allowed angular separation from Sun in degrees (optional)
   :returns: A new Constraint instance
   :rtype: Constraint
   :raises ValueError: If angles are out of valid range

   **Example:**

   .. code-block:: python

      # Target must be at least 45° from Sun
      constraint = Constraint.sun_proximity(45.0)

      # Target must be between 30° and 120° from Sun
      constraint = Constraint.sun_proximity(30.0, 120.0)

.. py:staticmethod:: Constraint.moon_proximity(min_angle, max_angle=None, from_limb=False)

   Create a Moon proximity constraint.

   :param float min_angle: Minimum allowed angular separation from Moon in degrees (0-180)
   :param float max_angle: Maximum allowed angular separation from Moon in degrees (optional)
   :param bool from_limb: Measure angles from the Moon's limb rather than its centre
       (adds the Moon's apparent angular radius at each time step; default False)
   :returns: A new Constraint instance
   :rtype: Constraint
   :raises ValueError: If angles are out of valid range

   **Example:**

   .. code-block:: python

      # Target must be at least 10° from Moon
      constraint = Constraint.moon_proximity(10.0)

      # Target must be at least 10° from the Moon's limb
      constraint = Constraint.moon_proximity(10.0, from_limb=True)

.. py:staticmethod:: Constraint.earth_limb(min_angle, max_angle=None)

   Create an Earth limb avoidance constraint.

   For spacecraft, this ensures the target is sufficiently above Earth's limb
   as seen from the spacecraft position.

   :param float min_angle: Additional margin beyond Earth's apparent angular radius (degrees)
   :param float max_angle: Maximum allowed angular separation from Earth limb (degrees, optional)
   :returns: A new Constraint instance
   :rtype: Constraint
   :raises ValueError: If angles are out of valid range

   **Example:**

   .. code-block:: python

      # Target must be at least 28° above Earth's limb
      constraint = Constraint.earth_limb(28.0)

.. py:staticmethod:: Constraint.body_proximity(body, min_angle=None, max_angle=None, fov_polygon=None, roll_deg=None)

   Create a generic solar system body avoidance constraint.

   :param str body: Body identifier - NAIF ID or name (e.g., "Jupiter", "499", "Mars")
   :param float min_angle: Minimum angular separation in degrees (0–180). Required unless using ``fov_polygon``.
   :param float max_angle: Optional maximum angular separation in degrees for circular mode.
   :param list fov_polygon: Instrument-frame ``(u_deg, v_deg)`` vertices, mutually exclusive with ``min_angle``.
   :param float roll_deg: Fixed :ref:`spacecraft-roll` in degrees for a polygon. ``None`` sweeps all rolls.
   :returns: A new Constraint instance
   :rtype: Constraint
   :raises ValueError: If angles are out of valid range

   **Supported Bodies:**

   - Planet names: "Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"
   - Planet barycenters: "Jupiter barycenter", "5" (NAIF ID)
   - Other bodies: "Pluto", various moons (depending on loaded kernels)

   .. note::
      Body availability depends on the ephemeris type and loaded SPICE kernels.
      The default ``de440s.bsp`` includes Sun, Moon, Earth, and planetary barycenters.

   **Example:**

   .. code-block:: python

      # Target must be at least 15° from Mars
      constraint = Constraint.body_proximity("Mars", 15.0)

      # Using NAIF ID (5 = Jupiter barycenter)
      constraint = Constraint.body_proximity("5", 20.0)

.. py:staticmethod:: Constraint.eclipse(umbra_only=True)

   Create an eclipse constraint that detects when the observer is in Earth's shadow.

   :param bool umbra_only: If True, only umbra counts as eclipse. If False, penumbra also counts.
   :returns: A new Constraint instance
   :rtype: Constraint

   **Example:**

   .. code-block:: python

      # Constraint violated only in umbra (full shadow)
      constraint = Constraint.eclipse(umbra_only=True)

      # Constraint violated in both umbra and penumbra
      constraint = Constraint.eclipse(umbra_only=False)

.. py:staticmethod:: Constraint.airmass(max_airmass, min_airmass=None)

   Create an airmass constraint that limits observations based on atmospheric path length.

   :param float max_airmass: Maximum allowed airmass (> 1.0)
   :param float min_airmass: Minimum allowed airmass (≥ 1.0, optional)
   :returns: A new Constraint instance
   :rtype: Constraint
   :raises ValueError: If airmass values are out of valid range

   Airmass represents the optical path length through Earth's atmosphere:

   * Airmass = 1.0 at zenith (best observing conditions)
   * Airmass = 2.0 at ~30° altitude
   * Airmass = 3.0 at ~19° altitude
   * Higher airmass values indicate worse observing conditions

   **Example:**

   .. code-block:: python

      # Target must be at airmass ≤ 2.0 (altitude ≥ ~30°)
      constraint = Constraint.airmass(2.0)

      # Target must be between airmass 1.2 and 2.5
      constraint = Constraint.airmass(2.5, min_airmass=1.2)

.. py:staticmethod:: Constraint.daytime(twilight="civil", max_sun_altitude=None)

   Create a daytime constraint that prevents observations during daylight hours.

   :param str twilight: Twilight definition ("civil", "nautical", "astronomical", or "none")
   :param float max_sun_altitude: Largest solar altitude in degrees at which observing is allowed (-90 to 90), optional. Replaces the twilight preset when given.
   :returns: A new Constraint instance
   :rtype: Constraint
   :raises ValueError: If twilight type is invalid or max_sun_altitude is out of range

   Twilight definitions:

   * ``"civil"``: Civil twilight (-6° below horizon, default)
   * ``"nautical"``: Nautical twilight (-12° below horizon)
   * ``"astronomical"``: Astronomical twilight (-18° below horizon)
   * ``"none"``: Strict daytime only (Sun above horizon)

   **Numeric solar-altitude threshold:**

   ``max_sun_altitude`` gives the day/night boundary directly, as the largest solar
   altitude at which observing is allowed.

   * Units and sign: degrees, positive above the horizon and negative below it.
   * Valid range: -90 to 90 inclusive. Values outside it, and non-finite values,
     raise an error.
   * Comparison: the constraint is violated while the Sun's altitude is strictly
     greater than the threshold. With a threshold of -10° it passes at -11° and
     -10° and is violated at -9°. The same comparison applies at dawn and dusk.
   * With a twilight preset: the numeric threshold takes precedence and the preset
     is ignored. The preset is still carried in the serialized form, so a payload
     holding both evaluates on ``max_sun_altitude`` alone.
   * Equivalence: ``max_sun_altitude=-6``, ``-12`` and ``-18`` give the same
     violations as the ``"civil"``, ``"nautical"`` and ``"astronomical"`` presets.
   * Omitted or ``null``: the twilight preset applies, as before.

   The solar altitude is the geometric altitude of the Sun's centre at the
   observer, without refraction. It is reported per sample as ``sun_altitude_deg``.

   **Example:**

   .. code-block:: python

      # Prevent observations during civil twilight or daylight
      constraint = Constraint.daytime()

      # Use nautical twilight definition
      constraint = Constraint.daytime(twilight="nautical")

      # Observe only once the Sun is 10° or more below the horizon
      constraint = Constraint.daytime(max_sun_altitude=-10.0)

.. py:staticmethod:: Constraint.lst(start_hours, end_hours)

   Create a local sidereal time (LST) interval constraint. It is satisfied while
   the LST at the observing site lies inside the window and violated otherwise.
   Because the window repeats every sidereal day, one constraint covers many
   nights without a UTC window for each date.

   :param float start_hours: Start of the allowed window in sidereal hours (0-24)
   :param float end_hours: End of the allowed window in sidereal hours (0-24)
   :returns: A new Constraint instance
   :rtype: Constraint
   :raises ValueError: If an endpoint is outside 0-24 or the endpoints name the same instant

   **Conventions:**

   * **Interval.** The window is closed. It runs forward in sidereal time from
     ``start_hours`` to ``end_hours`` and includes both endpoints. If
     ``end_hours`` is less than ``start_hours`` the window wraps through 0 h:
     ``start_hours=22, end_hours=2`` spans four sidereal hours, admits 23 h, 0 h
     and 1 h, and excludes 12 h.
   * **0 h and 24 h.** Both name the same instant and either is accepted for an
     endpoint, so ``22 -> 24`` is the same window as ``22 -> 0``. The pair
     ``start_hours=0, end_hours=24`` is the whole sidereal day and is never
     violated.
   * **Equal endpoints.** Any other pair naming a single instant (``5 -> 5``,
     ``0 -> 0``, ``24 -> 24``, ``24 -> 0``) is a window of zero width and raises
     an error.
   * **Mean or apparent.** LST is apparent: Greenwich apparent sidereal time
     (IAU 2006 precession, IAU 2000A nutation, from UT1) plus the observer's
     longitude. It differs from mean sidereal time by the equation of the
     equinoxes, at most about 1.2 s.
   * **Longitude sign.** Geodetic longitude in degrees, positive east of
     Greenwich. It is read from the ephemeris at each time: the site longitude
     for a ``GroundEphemeris``, otherwise the longitude of the point beneath the
     observer. Polar motion is neglected.

   The constraint depends only on longitude and time, so every target gets the
   same result. The LST of each sample is reported in sidereal hours, in
   [0, 24), as ``lst_hours``.

   **Example:**

   .. code-block:: python

      # Observe while right ascensions of 22 h to 2 h cross the meridian
      constraint = Constraint.lst(22.0, 2.0)

      # The same window as JSON
      constraint = Constraint.from_json(
          '{"type": "lst", "start_hours": 22.0, "end_hours": 2.0}'
      )

.. py:staticmethod:: Constraint.moon_altitude(min_altitude=None, max_altitude=None)

   Create a Moon altitude constraint, violated while the Moon's center is
   below ``min_altitude`` or above ``max_altitude`` as seen by the observer.

   :param float min_altitude: Minimum allowed Moon altitude in degrees (-90 to 90, optional)
   :param float max_altitude: Maximum allowed Moon altitude in degrees (-90 to 90, optional)
   :returns: A new Constraint instance
   :rtype: Constraint
   :raises ValueError: If neither bound is given, a bound is outside -90 to 90, or ``max_altitude`` is below ``min_altitude``

   **Example:**

   .. code-block:: python

      # Violated while the Moon is above the horizon
      constraint = Constraint.moon_altitude(max_altitude=0.0)

.. py:staticmethod:: Constraint.moon_phase(max_illumination, min_illumination=None, min_distance=None, max_distance=None, enforce_when_below_horizon=False, moon_visibility="full", horizon_altitude=0.0)

   Create a Moon phase constraint with optional distance filtering.

   :param float max_illumination: Maximum allowed Moon illumination fraction (0.0-1.0)
   :param float min_illumination: Minimum allowed Moon illumination fraction (0.0-1.0, optional)
   :param float min_distance: Minimum allowed Moon distance in degrees from target (optional)
   :param float max_distance: Maximum allowed Moon distance in degrees from target (optional)
   :param bool enforce_when_below_horizon: Whether to enforce constraint when Moon is below horizon
   :param str moon_visibility: Moon visibility requirement ("full" or "partial")
   :param float horizon_altitude: Altitude in degrees treated as the horizon for the Moon (default: 0.0)
   :returns: A new Constraint instance
   :rtype: Constraint
   :raises ValueError: If parameters are out of valid range

   Moon illumination ranges from 0.0 (new moon) to 1.0 (full moon).

   **Example:**

   .. code-block:: python

      # Moon illumination must be ≤ 30%
      constraint = Constraint.moon_phase(0.3)

      # Moon illumination between 10% and 50%, keep Moon ≥ 30° away
      constraint = Constraint.moon_phase(0.5, min_illumination=0.1, min_distance=30.0)

.. py:staticmethod:: Constraint.saa(polygon)

   Create a South Atlantic Anomaly constraint.

   The South Atlantic Anomaly is a region of reduced magnetic field strength
   that increases radiation exposure for satellites.

   :param list polygon: List of (longitude, latitude) pairs defining the SAA region boundary
   :returns: A new Constraint instance
   :rtype: Constraint
   :raises ValueError: If polygon has fewer than 3 vertices

   The polygon should be defined as a list of (longitude, latitude) coordinate pairs
   in degrees, defining the boundary of the region. The polygon is assumed to be
   closed (first and last points are connected).

   **Example:**

   .. code-block:: python

      # Define SAA region as a polygon
      saa_polygon = [
          (-90.0, -50.0),   # Southwest corner
          (-40.0, -50.0),   # Southeast corner
          (-40.0, 0.0),     # Northeast corner
          (-90.0, 0.0),     # Northwest corner
      ]

      # Avoid SAA region
      constraint = Constraint.saa(saa_polygon)

      # To require being in SAA region, use NOT
      require_saa = ~Constraint.saa(saa_polygon)

.. py:staticmethod:: Constraint.alt_az(min_altitude, max_altitude=None, min_azimuth=None, max_azimuth=None, polygon=None)

   Create an altitude/azimuth constraint.

   Constrains observations based on target position in the observer's local horizon
   coordinate system. Can use simple altitude/azimuth ranges or define a custom
   polygon region in altitude/azimuth space.

   :param float min_altitude: Minimum allowed altitude in degrees (-90 to 90), optional
   :param float max_altitude: Maximum allowed altitude in degrees (0-90), optional
   :param float min_azimuth: Minimum allowed azimuth in degrees (0-360), optional
   :param float max_azimuth: Maximum allowed azimuth in degrees (0-360), optional
   :param list polygon: List of (altitude, azimuth) pairs defining allowed region, optional
   :returns: A new Constraint instance
   :rtype: Constraint
   :raises ValueError: If angles are out of valid range or polygon has fewer than 3 vertices

   **Coordinate System:**

   * Altitude: Angular distance from the local horizontal plane (0° = horizontal, 90° = zenith, negative = below horizontal)
   * Azimuth: Angular distance from North, measured eastward (0° = North, 90° = East, 180° = South, 270° = West)

   **Signed minimum altitude:**

   ``min_altitude`` is signed and spans [-90°, +90°]. On an elevated platform the
   visible horizon lies below the local horizontal plane, so a negative lower bound
   admits directions a few degrees below horizontal. Both altitude bounds are
   inclusive: with ``min_altitude=-5`` and ``max_altitude=20`` altitudes of -5°, 0°
   and +20° satisfy the limits, while -6° and +21° violate them. ``max_altitude``
   stays in [0°, 90°] and must be greater than ``min_altitude``; out-of-range and
   inverted bounds raise an error from the Pydantic model, from
   ``Constraint.alt_az`` and from ``Constraint.from_json``. The sign is kept when
   the constraint is serialized, with or without an upper bound.

   The altitude limits describe the pointing range only. They do not model terrain
   or structures: combine them with a separate obstruction constraint (for example
   an azimuth range or a polygon), which can still exclude a direction that lies
   inside the altitude interval.

   **Polygon Mode:**

   When a polygon is provided, the target must be inside the polygon to satisfy the constraint.
   The polygon is defined as a list of (altitude, azimuth) coordinate pairs forming a closed region.
   Uses the winding number algorithm for robust point-in-polygon testing.

   **Example:**

   .. code-block:: python

      # Simple altitude range constraint
      constraint = Constraint.alt_az(min_altitude=10.0, max_altitude=85.0)

      # Azimuth range constraint (e.g., avoid west, only observe east/south)
      constraint = Constraint.alt_az(min_altitude=5.0, min_azimuth=45.0, max_azimuth=225.0)

      # Define a custom observing region as a polygon
      # Observing window at altitude [30-70°] and azimuth [90-180°] (south to east)
      observing_region = [
          (30, 90),    # Southwest corner
          (30, 180),   # Southeast corner
          (70, 180),   # Northeast corner
          (70, 90),    # Northwest corner
      ]
      constraint = Constraint.alt_az(min_altitude=0.0, polygon=observing_region)

      # Combine polygon with additional altitude constraint
      constraint = Constraint.alt_az(min_altitude=35.0, polygon=observing_region)

      # Elevated site: admit pointings down to 5° below horizontal
      constraint = Constraint.alt_az(min_altitude=-5.0, max_altitude=20.0)

.. py:staticmethod:: Constraint.orbit_ram(min_angle, max_angle=None)

   Create an orbit RAM direction constraint.

   Ensures the target maintains minimum angular separation from the spacecraft's
   velocity vector (RAM direction).

   :param float min_angle: Minimum allowed angular separation from RAM direction in degrees (0-180)
   :param float max_angle: Maximum allowed angular separation from RAM direction in degrees (optional)
   :returns: A new Constraint instance
   :rtype: Constraint
   :raises ValueError: If angles are out of valid range

   **Requirements:**

   The ephemeris must contain velocity data (6 columns: position + velocity).

   **Example:**

   .. code-block:: python

      # Target must be at least 10° from RAM direction
      constraint = Constraint.orbit_ram(10.0)

      # Target must be between 5° and 45° from RAM direction
      constraint = Constraint.orbit_ram(5.0, 45.0)

.. py:staticmethod:: Constraint.orbit_pole(min_angle, max_angle=None)

   Create an orbit pole direction constraint.

   Ensures the target maintains minimum angular separation from the orbital pole
   (direction perpendicular to the orbital plane). Useful for maintaining
   specific orientations relative to the spacecraft's orbit.

   :param float min_angle: Minimum allowed angular separation from orbital pole in degrees (0-180)
   :param float max_angle: Maximum allowed angular separation from orbital pole in degrees (optional)
   :returns: A new Constraint instance
   :rtype: Constraint
   :raises ValueError: If angles are out of valid range

   **Requirements:**

   The ephemeris must contain velocity data (6 columns: position + velocity).

   **Example:**

   .. code-block:: python

      # Target must be at least 15° from orbital pole
      constraint = Constraint.orbit_pole(15.0)

      # Target must be between 10° and 80° from orbital pole
      constraint = Constraint.orbit_pole(10.0, 80.0)

Logical Combinators
^^^^^^^^^^^^^^^^^^^

.. py:staticmethod:: Constraint.and_(*constraints)

   Combine constraints with logical AND.

   :param constraints: Variable number of Constraint objects
   :returns: A new Constraint that is satisfied only if ALL input constraints are satisfied
   :rtype: Constraint
   :raises ValueError: If no constraints provided

   **Example:**

   .. code-block:: python

      sun = Constraint.sun_proximity(45.0)
      moon = Constraint.moon_proximity(10.0)
      combined = Constraint.and_(sun, moon)

.. py:staticmethod:: Constraint.or_(*constraints)

   Combine constraints with logical OR.

   :param constraints: Variable number of Constraint objects
   :returns: A new Constraint that is satisfied if ANY input constraint is satisfied
   :rtype: Constraint
   :raises ValueError: If no constraints provided

   **Example:**

   .. code-block:: python

      eclipse = Constraint.eclipse()
      earth_limb = Constraint.earth_limb(20.0)
      either = Constraint.or_(eclipse, earth_limb)

.. py:staticmethod:: Constraint.xor_(*constraints)

   Combine constraints with logical XOR.

   :param constraints: Variable number of Constraint objects (minimum 2)
   :returns: A new Constraint that is violated when EXACTLY ONE input constraint is violated
   :rtype: Constraint
   :raises ValueError: If fewer than two constraints are provided

   **Violation Semantics:**

   - XOR is violated when exactly one sub-constraint is violated
   - XOR is satisfied when zero or more than one sub-constraints are violated

   **Example:**

   .. code-block:: python

      sun = Constraint.sun_proximity(45.0)
      moon = Constraint.moon_proximity(10.0)
      exclusive = Constraint.xor_(sun, moon)

.. py:staticmethod:: Constraint.not_(constraint)

   Negate a constraint with logical NOT.

   :param Constraint constraint: Constraint to negate
   :returns: A new Constraint that is satisfied when the input is violated
   :rtype: Constraint

   **Example:**

   .. code-block:: python

      eclipse = Constraint.eclipse()
      not_eclipse = Constraint.not_(eclipse)  # Satisfied when NOT in eclipse

.. py:staticmethod:: Constraint.from_json(json_str)

   Create a constraint from a JSON string configuration.

   :param str json_str: JSON representation of the constraint configuration
   :returns: A new Constraint instance
   :rtype: Constraint
   :raises ValueError: If JSON is invalid or contains unknown constraint type

   **JSON Format Examples:**

   Simple constraints:

   .. code-block:: json

      {"type": "sun", "min_angle": 45.0}

   .. code-block:: json

      {"type": "moon", "min_angle": 10.0, "max_angle": 90.0}

   .. code-block:: json

      {"type": "eclipse", "umbra_only": true}

   .. code-block:: json

      {"type": "earth_limb", "min_angle": 28.0}

   .. code-block:: json

      {"type": "body", "body": "Mars", "min_angle": 15.0}

   .. code-block:: json

      {"type": "saa", "polygon": [[-90.0, -50.0], [-40.0, -50.0], [-40.0, 0.0], [-90.0, 0.0]]}

   Logical combinators:

   .. code-block:: json

      {"type": "and", "constraints": [{"type": "sun", "min_angle": 45.0}, {"type": "moon", "min_angle": 10.0}]}

   .. code-block:: json

      {"type": "not", "constraint": {"type": "eclipse", "umbra_only": true}}

   **Example:**

   .. code-block:: python

      json_config = '{"type": "sun", "min_angle": 45.0}'
      constraint = Constraint.from_json(json_config)

Evaluation Methods
^^^^^^^^^^^^^^^^^^

.. py:method:: Constraint.evaluate(ephemeris, target_ra, target_dec, times=None, indices=None, target_roll=None, apparent=False)

   Evaluate constraint against ephemeris data.

   :param ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, OEMEphemeris, FileEphemeris, or ParquetEphemeris
   :param float target_ra: Target right ascension in degrees (ICRS/J2000)
   :param float target_dec: Target declination in degrees (ICRS/J2000)
   :param times: Optional specific time(s) to evaluate (datetime or list of datetimes)
   :param indices: Optional specific time index/indices to evaluate (int or list of ints)
   :param target_roll: :ref:`spacecraft-roll` in degrees. When ``None`` (default) and the
      constraint is roll-dependent, sweeps
      :data:`DEFAULT_N_ROLL_SAMPLES` roll angles uniformly and marks a timestamp as
      violated only when **every** roll is blocked (no valid spacecraft orientation exists).
      Pass an explicit float to evaluate at a fixed roll.
   :type target_roll: float or None
   :returns: ConstraintResult containing violation windows and computed
      :ref:`constraint_values <constraint-values>`
   :rtype: ConstraintResult
   :raises ValueError: If both times and indices are provided, or if times/indices not found
   :raises TypeError: If ephemeris type is not supported

   **Example:**

   .. code-block:: python

      result = constraint.evaluate(ephem, target_ra=83.63, target_dec=22.01)

      # Evaluate at specific times
      from datetime import datetime, timezone
      times = [
          datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
          datetime(2024, 1, 1, 18, 0, 0, tzinfo=timezone.utc),
      ]
      result = constraint.evaluate(ephem, 83.63, 22.01, times=times)

      # Evaluate at specific indices
      result = constraint.evaluate(ephem, 83.63, 22.01, indices=[0, 10, 20])

.. py:method:: Constraint.in_constraint_batch(ephemeris, target_ras, target_decs, times=None, indices=None, target_rolls=None, apparent=False)

   Check if targets are in-constraint for multiple RA/Dec positions (vectorized).

   This low-level method evaluates the constraint against multiple target positions.
   **For roll-sweeping** (``n_roll_samples``), use the Pydantic constraint models
   (e.g., ``SunConstraint``) which wrap this API with
   ``RustConstraintMixin.in_constraint_batch()`` instead.

   :param ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, OEMEphemeris, FileEphemeris, or ParquetEphemeris
   :param list target_ras: List of target right ascensions in degrees (ICRS/J2000)
   :param list target_decs: List of target declinations in degrees (ICRS/J2000)
   :param times: Optional specific time(s) to evaluate
   :param indices: Optional specific time index/indices to evaluate
   :param target_rolls: Optional per-target spacecraft roll angles in degrees.
      Must be a list of the same length as ``target_ras``. Pass ``None`` to evaluate
      without any fixed spacecraft roll.
   :type target_rolls: list[float] or None
   :returns: 2D numpy boolean array of shape (n_targets, n_times)
   :rtype: numpy.ndarray

   **Return Value:**

   The returned array has shape ``(n_targets, n_times)`` where:

   - ``violations[i, j] = True`` means target ``i`` **violates** the constraint at time ``j``
   - ``violations[i, j] = False`` means target ``i`` **satisfies** the constraint at time ``j``

   **Example:**

   .. code-block:: python

      import numpy as np

      # Check 1000 random targets
      target_ras = np.random.uniform(0, 360, 1000)
      target_decs = np.random.uniform(-90, 90, 1000)

      violations = constraint.in_constraint_batch(ephem, target_ras, target_decs)

      print(f"Shape: {violations.shape}")  # (1000, n_times)

      # Count violations per target
      violation_counts = violations.sum(axis=1)

      # Find targets that never violate
      always_visible = np.where(violation_counts == 0)[0]

.. py:method:: Constraint.evaluate_batch(ephemeris, target_ras, target_decs, times=None, indices=None, target_rolls=None, apparent=False)

   Evaluate a constraint for multiple targets and return one :class:`ConstraintResult`
   per target.

   This low-level method evaluates the constraint against multiple target positions.
   The returned list has one result per target. **For roll-sweeping** (``n_roll_samples``),
   use the Pydantic constraint models (e.g., ``SunConstraint``) which wrap this API
   with ``RustConstraintMixin.evaluate_batch()`` instead.

   :param ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, OEMEphemeris, FileEphemeris, or ParquetEphemeris
   :param list target_ras: List of target right ascensions in degrees (ICRS/J2000)
   :param list target_decs: List of target declinations in degrees (ICRS/J2000)
   :param times: Optional specific time(s) to evaluate
   :param indices: Optional specific time index/indices to evaluate
   :param target_rolls: Optional per-target spacecraft roll angles in degrees.
      Must be a list of the same length as ``target_ras``. Pass ``None`` to evaluate
      without any fixed spacecraft roll.
   :type target_rolls: list[float] or None
   :returns: List of :class:`ConstraintResult` objects, one per input target, each with
      its own computed :ref:`constraint_values <constraint-values>`
   :rtype: list[ConstraintResult]

.. py:method:: Constraint.in_constraint_elementwise(ephemeris, target_ras, target_decs, times=None, target_rolls=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=False)

   Evaluate targets paired elementwise with times. Element ``i`` is the target
   ``(target_ras[i], target_decs[i])`` at ``times[i]``. The result equals the
   diagonal of :py:meth:`Constraint.in_constraint_batch` over every target and time,
   but costs O(N) rather than building an N x N grid. The Pydantic models expose
   the same method via ``RustConstraintMixin.in_constraint_elementwise()``.

   :param ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, OEMEphemeris, FileEphemeris, or ParquetEphemeris
   :param list target_ras: Target right ascensions in degrees (ICRS/J2000), length N
   :param list target_decs: Target declinations in degrees (ICRS/J2000), length N
   :param times: One datetime per element (length N). Times may be unsorted, duplicated,
      and between ephemeris samples; off-grid times are evaluated on geometry
      interpolated at that exact time (the same interpolation as
      :py:meth:`Constraint.in_constraint`). Times outside the ephemeris range raise
      ``ValueError``. ``None`` pairs element ``i`` with ephemeris timestamp ``i``, so N
      must equal the ephemeris length.
   :param target_rolls: Optional per-element spacecraft roll in degrees. ``None`` entries
      (or ``target_rolls=None``) sweep ``n_roll_samples`` rolls for roll-dependent
      constraints, exactly as :py:meth:`Constraint.in_constraint_batch`.
   :type target_rolls: list[float | None] or None
   :returns: 1D numpy boolean array of shape (N,), ``True`` where the constraint is violated
   :rtype: numpy.ndarray
   :raises ValueError: on length mismatches or times outside the ephemeris range

   .. code-block:: python

      # One pointing per row, each at its own (possibly off-grid) time
      blocked = constraint.in_constraint_elementwise(ephem, ras, decs, times)

.. py:method:: Constraint.evaluate_grid(ephemeris, target_ras, target_decs, times=None, indices=None, target_rolls=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=False)

   Evaluate every target at every time and return the grid as arrays.

   Same arguments, time handling, roll semantics, ``apparent`` option and
   polarity as ``evaluate_batch``, without building one result per target: the
   mask, the named values and the per-rule masks come back as
   ``(n_targets, n_times)`` arrays. Use it when the values of the whole grid are
   wanted; ``in_constraint_batch`` for the mask alone; ``evaluate_batch`` when
   every target's violation windows are.

   :param target_rolls: Per-target spacecraft roll in degrees; ``None`` entries
      (or ``target_rolls=None``) sweep ``n_roll_samples`` rolls for
      roll-dependent constraints
   :type target_rolls: list[float | None] or None
   :returns: The grid: ``constraint_array`` (equal to ``in_constraint_batch``),
      ``constraint_values``, ``component_violated`` and the rest
   :rtype: GridResult

.. py:method:: Constraint.evaluate_elementwise(ephemeris, target_ras, target_decs, times=None, target_rolls=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=False)

   Same pairing, time handling, roll semantics and polarity as
   :py:meth:`Constraint.in_constraint_elementwise`, returning an ``ElementwiseResult``
   with per-element :ref:`constraint_values <constraint-values>`.

   :returns: ``ElementwiseResult`` with ``constraint_array`` ((N,) bool, ``True`` =
      violated), ``visibility_flags``, ``constraint_values`` (dict of (N,) float arrays
      with exactly the keys :py:meth:`Constraint.evaluate_batch` reports, e.g.
      ``sun.sun_angle_deg`` inside a combinator), ``component_violated`` (per-leaf
      masks keyed by cause tag), ``cause_value_keys``, ``timestamp``, ``ras`` and ``decs``.

   .. code-block:: python

      result = (sun & moon).evaluate_elementwise(ephem, ras, decs, times)
      blocked = result.constraint_array
      sun_angle = result.constraint_values["sun.sun_angle_deg"]

.. py:method:: Constraint.in_constraint(time, ephemeris, target_ra, target_dec, target_roll=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=False)

   Check if the target satisfies the constraint at given time(s).

   This method accepts single times, lists of times, or numpy arrays of times.
   For multiple times, it efficiently uses batch evaluation internally.

   :param time: The time(s) to check (must exist in ephemeris timestamps).
                Can be a single datetime, list of datetimes, or numpy array of datetimes.
   :type time: datetime or list[datetime] or numpy.ndarray
   :param ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, OEMEphemeris, FileEphemeris, or ParquetEphemeris
   :param float target_ra: Target right ascension in degrees (ICRS/J2000)
   :param float target_dec: Target declination in degrees (ICRS/J2000)
   :param target_roll: :ref:`spacecraft-roll` in degrees. When ``None`` (default) and the
      constraint is roll-dependent, sweeps
      ``n_roll_samples`` roll angles and returns ``True`` only when
      **every** roll is blocked (no valid spacecraft orientation exists).  Pass an
      explicit float to evaluate at a fixed roll.
   :type target_roll: float or None
   :param int n_roll_samples: Number of roll angles to sweep when ``target_roll`` is ``None``
      and the constraint is roll-dependent.  Default :data:`DEFAULT_N_ROLL_SAMPLES`.
      Ignored when ``target_roll`` is given or the constraint is roll-independent.
   :returns: True if constraint is satisfied at the given time(s).
             Returns a single bool for a single time, or a list of bools for multiple times.
   :rtype: bool or list[bool]
   :raises ValueError: If time is not found in ephemeris timestamps

   **Examples:**

   .. code-block:: python

      import numpy as np
      from datetime import datetime, timezone

      time = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

      # Single time
      is_visible = constraint.in_constraint(time, ephem, 83.63, 22.01)
      # Returns: bool

      # Multiple times as list
      times = [time, time]
      results = constraint.in_constraint(times, ephem, 83.63, 22.01)
      # Returns: [bool, bool]

      # Multiple times as numpy array
      times_array = np.array([time, time, time])
      results = constraint.in_constraint(times_array, ephem, 83.63, 22.01)
      # Returns: [bool, bool, bool]

.. py:method:: Constraint.roll_range(time, ephemeris, target_ra, target_dec, n_roll_samples=360)

   Return contiguous roll-angle intervals where the constraint is satisfied (target visible).

   Sweeps ``n_roll_samples`` uniformly-spaced spacecraft roll angles over [0°, 360°),
   identifies those where the constraint is ``False`` (not violated), and collapses
   adjacent valid samples into ``(min_deg, max_deg)`` intervals.

   The swept angles, and the returned interval bounds, are always expressed in the
   fixed physical CCW-positive spacecraft convention (the one ``roll_clockwise=False``
   uses on a :py:meth:`boresight_offset` node) — independent of any ``roll_clockwise``
   setting configured on boresight nodes in this constraint. A node's own
   ``roll_clockwise`` only affects how its fixed instrument mounting angle combines
   with the swept spacecraft roll; it does not change the convention of the roll
   values returned here.

   :param time: A single datetime to evaluate (must exist in ephemeris).
   :type time: datetime
   :param ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, OEMEphemeris, FileEphemeris, or ParquetEphemeris
   :param float target_ra: Target right ascension in degrees (ICRS/J2000)
   :param float target_dec: Target declination in degrees (ICRS/J2000)
   :param int n_roll_samples: Number of uniformly-spaced roll angles to test over [0°, 360°).
      Default 360 (1° resolution).
   :returns: List of ``(min_deg, max_deg)`` tuples, one per contiguous valid interval.
      Empty list if no roll is valid.
   :rtype: list[tuple[float, float]]

   **Example:**

   .. code-block:: python

      ranges = constraint.roll_range(
          ephem.timestamp[0], ephem,
          target_ra=83.63, target_dec=22.01,
      )
      # e.g. [(12.0, 47.0), (193.0, 228.0)]
      for lo, hi in ranges:
          print(f"Valid rolls: {lo:.1f}° – {hi:.1f}°")

.. py:method:: Constraint.instantaneous_field_of_regard(ephemeris, time=None, index=None, n_points=DEFAULT_N_POINTS, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=False)

   Compute instantaneous field of regard in steradians.

   :param ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, OEMEphemeris, FileEphemeris, or ParquetEphemeris
   :param time: Optional datetime to evaluate (must exist in ephemeris)
   :type time: datetime or None
   :param index: Optional ephemeris index to evaluate
   :type index: int or None
   :param int n_points: Number of Fibonacci-sphere sky samples (default :data:`DEFAULT_N_POINTS`)
   :param int n_roll_samples: Spacecraft roll angles to sweep when computing FoR over all
      roll states for boresight-offset constraints with non-zero pitch/yaw
      (default :data:`DEFAULT_N_ROLL_SAMPLES`). Ignored when ``target_roll`` is specified
      or when no pitch/yaw offset is present.
   :returns: Visible solid angle in steradians, range ``[0, 4π]``
   :rtype: float
   :raises ValueError: If exactly one of ``time`` or ``index`` is not provided

Serialization Methods
^^^^^^^^^^^^^^^^^^^^^

.. py:method:: Constraint.to_json()

   Get constraint configuration as JSON string.

   :returns: JSON string representation of the constraint
   :rtype: str

.. py:method:: Constraint.to_dict()

   Get constraint configuration as Python dictionary.

   :returns: Dictionary representation of the constraint
   :rtype: dict

.. py:attribute:: Constraint.status

   How a violation of this constraint should be treated: ``"required"`` or
   ``"preferred"``. Read from the ``status`` key of the constraint's JSON, and
   ``"required"`` when that key is absent. See
   :ref:`required-and-preferred-constraints`.

   :type: str

.. py:method:: Constraint.with_status(status)

   Return a copy of this constraint with the given status. The copy evaluates
   identically and its JSON carries the status. Statuses on nested constraints are
   left unchanged.

   :param str status: ``"required"`` or ``"preferred"``
   :returns: A new Constraint instance
   :rtype: Constraint
   :raises ValueError: If status is not ``"required"`` or ``"preferred"``


Pydantic Configuration Models
-----------------------------

The ``rust_ephem.constraints`` module provides Pydantic models for type-safe
constraint configuration. These models support:

- JSON serialization/deserialization
- Validation of parameter ranges
- Python operator overloading for composition
- IDE autocompletion and type checking

Import all constraint models:

.. code-block:: python

   from rust_ephem.constraints import (
       SunConstraint,
       MoonConstraint,
       MoonLimbConstraint,
       EarthLimbConstraint,
       BodyConstraint,
       EclipseConstraint,
       AirmassConstraint,
       DaytimeConstraint,
       LSTConstraint,
       MoonAltitudeConstraint,
       MoonPhaseConstraint,
       SAAConstraint,
       SiteConditionsConstraint,
       SiteCondition,
       OrbitRamConstraint,
       SkyBackgroundConstraint,
       SkyBrightness,
       OrbitPoleConstraint,
       AndConstraint,
       OrConstraint,
       XorConstraint,
       NotConstraint,
       ConstraintConfig,
   )

.. _required-and-preferred-constraints:

Required and Preferred Constraints
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Every constraint model carries a ``status`` field that tells a scheduler what a
violation means:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - ``status``
     - Meaning of a violation
   * - ``"required"``
     - The observation is ineligible. This is the default.
   * - ``"preferred"``
     - The observation stays eligible; the preference is simply not met.

The status is metadata. It never changes how a constraint is evaluated: the
violations, masks and values are the same for either status. The caller reads the
status alongside the result to decide what the result means.

**Default.** A payload that omits ``status`` reads back as ``"required"``, in the
Pydantic models and in ``Constraint.from_json`` alike. That is how every
constraint was interpreted before the field existed, so existing payloads keep
both their evaluation and their meaning. The Pydantic models always write the
field; the native factory methods write it only once ``with_status`` has set it.

**Example.** An observation requires at least 45° of Sun separation and prefers
at least 60°. Both use the same angular calculation and differ only in status:

.. code-block:: python

   from rust_ephem import Constraint, ConstraintListConfig, SunConstraint

   constraints = [
       SunConstraint(min_angle=45.0, status="required"),
       SunConstraint(min_angle=60.0, status="preferred"),
   ]
   text = ConstraintListConfig.dump_json(constraints).decode()

   # In another process: Pydantic models ...
   restored = ConstraintListConfig.validate_json(text)
   required = [c for c in restored if c.is_required]
   preferred = [c for c in restored if c.is_preferred]

   # ... or native constraints, one JSON object each
   native = Constraint.from_json(constraints[1].model_dump_json())
   native.status  # "preferred"

   eligible = all(c.evaluate(ephem, ra, dec).all_satisfied for c in required)
   preference_met = all(c.evaluate(ephem, ra, dec).all_satisfied for c in preferred)

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Sun separation
     - Required (45°)
     - Preferred (60°)
     - Outcome
   * - 40°
     - violated
     - violated
     - ineligible
   * - 50°
     - satisfied
     - violated
     - eligible, preference unmet
   * - 65°
     - satisfied
     - satisfied
     - eligible, preference met

``as_required()`` and ``as_preferred()`` return a copy of a model with the status
changed, and ``is_required`` / ``is_preferred`` read it.

**Compound expressions.** On a combinator the status describes the result of the
whole expression. Combinators work on violations, so "prefer A or B", which is
met when either child passes, is the combinator that is violated only when every
child is violated:

.. code-block:: python

   prefer_either = (a & b).as_preferred()
   prefer_either.status                 # "preferred", for the whole expression
   prefer_either.constraints[0].status  # "required", the child's own status

**Children can also carry a status**, and it survives a round trip through the
models and through ``Constraint.from_json`` / ``to_json``. A child's status is not
consulted when its parent is evaluated, though: the parent combines its children's
pass/fail results exactly as it would without statuses. A preferred child of a
required parent therefore still makes the parent fail when the parent's logic says
so. To have a required term and a preferred term interpreted separately, keep them
as separate constraints, as in the example above, rather than as children of one
combinator.

**TOML.** A definition writes its own ``status``. The outermost combinator's
status is written as a top-level ``status`` key beside ``expression``, only when
it is ``"preferred"``. An expression string cannot hold the status of a combinator
nested deeper in the tree, so ``to_toml()`` raises ``ValueError`` for such a tree
instead of dropping the preference; use JSON for it. The same holds for an
``and`` or ``or`` combinator with a single child: it is written as the
child alone, so ``to_toml()`` raises ``ValueError`` when its status differs from
the child's, and otherwise the file reads back as the child with that status.

SunConstraint
^^^^^^^^^^^^^

Sun proximity constraint ensuring target maintains minimum angular separation from Sun.

.. py:class:: SunConstraint(min_angle, max_angle=None)

   :param float min_angle: Minimum allowed angular separation in degrees (0-180, required)
   :param float max_angle: Maximum allowed angular separation in degrees (0-180, optional)

   **Attributes:**

   - ``type``: Always ``"sun"`` (Literal)
   - ``min_angle``: Minimum angle from Sun in degrees
   - ``max_angle``: Maximum angle from Sun in degrees (or None)

   **Example:**

   .. code-block:: python

      from rust_ephem.constraints import SunConstraint

      # Simple minimum angle
      sun = SunConstraint(min_angle=45.0)

      # With maximum angle (target must be between 30° and 120° from Sun)
      sun = SunConstraint(min_angle=30.0, max_angle=120.0)

MoonConstraint
^^^^^^^^^^^^^^

Moon proximity constraint ensuring target maintains minimum angular separation from Moon.

.. py:class:: MoonConstraint(min_angle, max_angle=None, from_limb=False)

   :param float min_angle: Minimum allowed angular separation in degrees (0-180, required)
   :param float max_angle: Maximum allowed angular separation in degrees (0-180, optional)
   :param bool from_limb: Measure angles from the Moon's limb rather than its centre (default False)

   **Attributes:**

   - ``type``: Always ``"moon"`` (Literal)
   - ``min_angle``: Minimum angle from Moon in degrees
   - ``max_angle``: Maximum angle from Moon in degrees (or None)
   - ``from_limb``: If True, angles are measured from the Moon's limb

   **Moon limb avoidance:** with ``from_limb=True`` the Moon's apparent angular
   radius, ``asin(R_moon / d)`` where ``d`` is the observer–Moon distance at each
   time step, is added to ``min_angle`` and ``max_angle``. From low Earth orbit
   this is ~0.25°, but it grows substantially for cislunar observers.

   **Example:**

   .. code-block:: python

      from rust_ephem.constraints import MoonConstraint

      moon = MoonConstraint(min_angle=10.0)

      # Keep the boresight at least 10° from the Moon's limb
      # (equivalent to MoonLimbConstraint(min_angle=10.0))
      moon_limb = MoonConstraint(min_angle=10.0, from_limb=True)

MoonLimbConstraint
^^^^^^^^^^^^^^^^^^

Moon limb avoidance constraint ensuring target maintains minimum angular separation
from the Moon's limb. Equivalent to ``MoonConstraint(..., from_limb=True)``, provided
for consistency with :py:class:`EarthLimbConstraint`.

.. py:class:: MoonLimbConstraint(min_angle, max_angle=None)

   :param float min_angle: Minimum allowed angular separation from the Moon's limb in degrees (0-180, required)
   :param float max_angle: Maximum allowed angular separation from the Moon's limb in degrees (0-180, optional)

   **Attributes:**

   - ``type``: Always ``"moon_limb"`` (Literal)
   - ``min_angle``: Minimum angle from the Moon's limb in degrees
   - ``max_angle``: Maximum angle from the Moon's limb in degrees (or None)

   The Moon's apparent angular radius, ``asin(R_moon / d)`` where ``d`` is the
   observer–Moon distance at each time step, is added to ``min_angle`` and
   ``max_angle``. Reported values are ``moon_angle_deg`` (from centre) and
   ``moon_limb_angle_deg`` (from limb).

   **Example:**

   .. code-block:: python

      from rust_ephem.constraints import MoonLimbConstraint

      moon_limb = MoonLimbConstraint(min_angle=10.0)

EarthLimbConstraint
^^^^^^^^^^^^^^^^^^^

Earth limb avoidance constraint ensuring target is above Earth's horizon/limb.

.. py:class:: EarthLimbConstraint(min_angle, max_angle=None, include_refraction=False, horizon_dip=False)

   :param float min_angle: Minimum angular separation from Earth's limb in degrees (0-180, required)
   :param float max_angle: Maximum angular separation from Earth's limb in degrees (0-180, optional)
   :param bool include_refraction: Include atmospheric refraction correction (~0.57°) for ground observers (default: False)
   :param bool horizon_dip: Include geometric horizon dip correction for ground observers (default: False)

   **Attributes:**

   - ``type``: Always ``"earth_limb"`` (Literal)
   - ``min_angle``: Minimum angle from Earth's limb in degrees
   - ``max_angle``: Maximum angle from Earth's limb in degrees (or None)
   - ``include_refraction``: Whether to include atmospheric refraction
   - ``horizon_dip``: Whether to include geometric horizon dip

   **Example:**

   .. code-block:: python

      from rust_ephem.constraints import EarthLimbConstraint

      # For spacecraft: target must be 28° above Earth's limb
      earth_limb = EarthLimbConstraint(min_angle=28.0)

      # For ground observers: include atmospheric effects
      earth_limb = EarthLimbConstraint(
          min_angle=10.0,
          include_refraction=True,
          horizon_dip=True
      )

BodyConstraint
^^^^^^^^^^^^^^

Generic solar system body proximity constraint.

.. py:class:: BodyConstraint(body, min_angle=None, max_angle=None, fov_polygon=None, roll_deg=None)

   :param str body: Name of the solar system body (e.g., "Mars", "Jupiter")
   :param float min_angle: Minimum angular separation in degrees (0–180). Required unless using ``fov_polygon``.
   :param float max_angle: Optional maximum angular separation in degrees for circular mode.
   :param list fov_polygon: Instrument-frame ``(u_deg, v_deg)`` vertices, mutually exclusive with ``min_angle``.
   :param float roll_deg: Fixed :ref:`spacecraft-roll` in degrees for a polygon. ``None`` sweeps all rolls.

   **Attributes:**

   - ``type``: Always ``"body"`` (Literal)
   - ``body``: Name of the solar system body
   - ``min_angle``: Minimum angle from body in degrees
   - ``max_angle``: Maximum angle from body in degrees (or None)

   **Example:**

   .. code-block:: python

      from rust_ephem.constraints import BodyConstraint

      # Avoid Mars
      mars = BodyConstraint(body="Mars", min_angle=15.0)

      # Avoid Jupiter barycenter
      jupiter = BodyConstraint(body="Jupiter barycenter", min_angle=20.0)

EclipseConstraint
^^^^^^^^^^^^^^^^^

Eclipse constraint detecting when observer is in Earth's shadow.
This constraint assumes an Earth-centered ephemeris (Earth at the origin).
Results are undefined for other centers.

.. py:class:: EclipseConstraint(umbra_only=True)

   :param bool umbra_only: If True, only umbra counts as eclipse. If False, includes penumbra. (default: True)

   **Attributes:**

   - ``type``: Always ``"eclipse"`` (Literal)
   - ``umbra_only``: Whether only umbra counts as eclipse

   **Example:**

   .. code-block:: python

      from rust_ephem.constraints import EclipseConstraint

      # Only detect full shadow (umbra)
      eclipse = EclipseConstraint(umbra_only=True)

      # Detect both umbra and penumbra
      eclipse = EclipseConstraint(umbra_only=False)

AirmassConstraint
^^^^^^^^^^^^^^^^^

Airmass constraint limiting observations based on atmospheric path length.

.. py:class:: AirmassConstraint(max_airmass, min_airmass=None)

   :param float max_airmass: Maximum allowed airmass (> 1.0, required)
   :param float min_airmass: Minimum allowed airmass (≥ 1.0, optional)

   **Attributes:**

   - ``type``: Always ``"airmass"`` (Literal)
   - ``max_airmass``: Maximum allowed airmass
   - ``min_airmass``: Minimum allowed airmass (or None)

   Airmass represents the optical path length through Earth's atmosphere:

   * Airmass = 1.0 at zenith (best observing conditions)
   * Airmass = 2.0 at ~30° altitude
   * Airmass = 3.0 at ~19° altitude

   **Example:**

   .. code-block:: python

      from rust_ephem.constraints import AirmassConstraint

      # Target must be at airmass ≤ 2.0 (altitude ≥ ~30°)
      airmass = AirmassConstraint(max_airmass=2.0)

      # Target must be between airmass 1.2 and 2.5
      airmass = AirmassConstraint(max_airmass=2.5, min_airmass=1.2)

DaytimeConstraint
^^^^^^^^^^^^^^^^^

Daytime constraint preventing observations during daylight hours.

.. py:class:: DaytimeConstraint(twilight="civil", max_sun_altitude=None)

   :param str twilight: Twilight definition ("civil", "nautical", "astronomical", or "none", default: "civil")
   :param float max_sun_altitude: Largest solar altitude in degrees at which observing is allowed (-90 to 90), optional. Replaces the twilight preset when given.

   **Attributes:**

   - ``type``: Always ``"daytime"`` (Literal)
   - ``twilight``: Twilight definition
   - ``max_sun_altitude``: Numeric solar-altitude threshold in degrees (optional)

   Twilight definitions:

   * ``"civil"``: Civil twilight (-6° below horizon)
   * ``"nautical"``: Nautical twilight (-12° below horizon)
   * ``"astronomical"``: Astronomical twilight (-18° below horizon)
   * ``"none"``: Strict daytime only (Sun above horizon)

   **Numeric solar-altitude threshold:**

   ``max_sun_altitude`` gives the day/night boundary directly, as the largest solar
   altitude at which observing is allowed.

   * Units and sign: degrees, positive above the horizon and negative below it.
   * Valid range: -90 to 90 inclusive. Values outside it, and non-finite values,
     raise an error.
   * Comparison: the constraint is violated while the Sun's altitude is strictly
     greater than the threshold. With a threshold of -10° it passes at -11° and
     -10° and is violated at -9°. The same comparison applies at dawn and dusk.
   * With a twilight preset: the numeric threshold takes precedence and the preset
     is ignored. The preset is still carried in the serialized form, so a payload
     holding both evaluates on ``max_sun_altitude`` alone.
   * Equivalence: ``max_sun_altitude=-6``, ``-12`` and ``-18`` give the same
     violations as the ``"civil"``, ``"nautical"`` and ``"astronomical"`` presets.
   * Omitted or ``null``: the twilight preset applies, as before.

   The solar altitude is the geometric altitude of the Sun's centre at the
   observer, without refraction. It is reported per sample as ``sun_altitude_deg``.

   **Example:**

   .. code-block:: python

      from rust_ephem.constraints import DaytimeConstraint

      # Prevent observations during civil twilight or daylight
      daytime = DaytimeConstraint()

      # Use nautical twilight definition
      daytime = DaytimeConstraint(twilight="nautical")

      # Observe only once the Sun is 10° or more below the horizon
      daytime = DaytimeConstraint(max_sun_altitude=-10.0)

LSTConstraint
^^^^^^^^^^^^^

Local sidereal time interval constraint for the observing site.

.. py:class:: LSTConstraint(start_hours, end_hours)

   :param float start_hours: Start of the allowed window in sidereal hours (0-24)
   :param float end_hours: End of the allowed window in sidereal hours (0-24)

   **Attributes:**

   - ``type``: Always ``"lst"`` (Literal)
   - ``start_hours``: Start of the allowed window in sidereal hours
   - ``end_hours``: End of the allowed window in sidereal hours

   **Conventions:**

   * **Interval.** The window is closed. It runs forward in sidereal time from
     ``start_hours`` to ``end_hours`` and includes both endpoints. If
     ``end_hours`` is less than ``start_hours`` the window wraps through 0 h:
     ``start_hours=22, end_hours=2`` spans four sidereal hours, admits 23 h, 0 h
     and 1 h, and excludes 12 h.
   * **0 h and 24 h.** Both name the same instant and either is accepted for an
     endpoint, so ``22 -> 24`` is the same window as ``22 -> 0``. The pair
     ``start_hours=0, end_hours=24`` is the whole sidereal day and is never
     violated.
   * **Equal endpoints.** Any other pair naming a single instant (``5 -> 5``,
     ``0 -> 0``, ``24 -> 24``, ``24 -> 0``) is a window of zero width and raises
     an error.
   * **Mean or apparent.** LST is apparent: Greenwich apparent sidereal time
     (IAU 2006 precession, IAU 2000A nutation, from UT1) plus the observer's
     longitude. It differs from mean sidereal time by the equation of the
     equinoxes, at most about 1.2 s.
   * **Longitude sign.** Geodetic longitude in degrees, positive east of
     Greenwich. It is read from the ephemeris at each time: the site longitude
     for a ``GroundEphemeris``, otherwise the longitude of the point beneath the
     observer. Polar motion is neglected.

   The constraint depends only on longitude and time, so every target gets the
   same result. The LST of each sample is reported in sidereal hours, in
   [0, 24), as ``lst_hours``.

   **Example:**

   .. code-block:: python

      from rust_ephem.constraints import LSTConstraint, SunConstraint

      # Observe while right ascensions of 22 h to 2 h cross the meridian
      window = LSTConstraint(start_hours=22.0, end_hours=2.0)

      # {"status": "required", "type": "lst", "start_hours": 22.0, "end_hours": 2.0}
      json_str = window.model_dump_json()

      # Combine with a target-dependent constraint
      combined = window | SunConstraint(min_angle=45.0)

MoonAltitudeConstraint
^^^^^^^^^^^^^^^^^^^^^^

Moon altitude constraint, violated while the Moon's center is below
``min_altitude`` or above ``max_altitude`` as seen by the observer. The
altitude is measured from the observer's horizon without atmospheric
refraction, and the result does not depend on the target.

.. py:class:: MoonAltitudeConstraint(min_altitude=None, max_altitude=None)

   :param float min_altitude: Minimum allowed Moon altitude in degrees (-90 to 90, optional)
   :param float max_altitude: Maximum allowed Moon altitude in degrees (-90 to 90, optional)

   At least one of the two bounds is required.

   **Attributes:**

   - ``type``: Always ``"moon_altitude"`` (Literal)
   - ``min_altitude``: Minimum allowed Moon altitude in degrees (or None)
   - ``max_altitude``: Maximum allowed Moon altitude in degrees (or None)

   The constraint reports the Moon's altitude as ``moon_altitude_deg``.

   **Example:**

   .. code-block:: python

      from rust_ephem.constraints import MoonAltitudeConstraint

      # Violated while the Moon is above the horizon
      moon_down = MoonAltitudeConstraint(max_altitude=0.0)

      # Violated while the Moon is lower than 10 degrees
      moon_up = MoonAltitudeConstraint(min_altitude=10.0)

MoonPhaseConstraint
^^^^^^^^^^^^^^^^^^^

Moon phase constraint with optional distance filtering.

.. py:class:: MoonPhaseConstraint(max_illumination, min_illumination=None, min_distance=None, max_distance=None, enforce_when_below_horizon=False, moon_visibility="full", horizon_altitude=0.0)

   :param float max_illumination: Maximum allowed Moon illumination fraction (0.0-1.0, required)
   :param float min_illumination: Minimum allowed Moon illumination fraction (0.0-1.0, optional)
   :param float min_distance: Minimum allowed Moon distance in degrees from target (optional)
   :param float max_distance: Maximum allowed Moon distance in degrees from target (optional)
   :param bool enforce_when_below_horizon: Whether to enforce constraint when Moon is below horizon (default: False)
   :param str moon_visibility: Moon visibility requirement ("full" or "partial", default: "full")
   :param float horizon_altitude: Altitude in degrees treated as the horizon for the Moon (default: 0.0)

   **Attributes:**

   - ``type``: Always ``"moon_phase"`` (Literal)
   - ``max_illumination``: Maximum allowed Moon illumination
   - ``min_illumination``: Minimum allowed Moon illumination (or None)
   - ``min_distance``: Minimum Moon distance from target (or None)
   - ``max_distance``: Maximum Moon distance from target (or None)
   - ``enforce_when_below_horizon``: Whether to enforce when Moon is below horizon
   - ``moon_visibility``: Moon visibility requirement
   - ``horizon_altitude``: Altitude treated as the horizon for the Moon

   Moon illumination ranges from 0.0 (new moon) to 1.0 (full moon).

   **Example:**

   .. code-block:: python

      from rust_ephem.constraints import MoonPhaseConstraint

      # Moon illumination must be ≤ 30%
      moon_phase = MoonPhaseConstraint(max_illumination=0.3)

      # Moon illumination between 10% and 50%, keep Moon ≥ 30° away
      moon_phase = MoonPhaseConstraint(
          max_illumination=0.5,
          min_illumination=0.1,
          min_distance=30.0
      )

SAAConstraint
^^^^^^^^^^^^^

South Atlantic Anomaly constraint with polygon-defined region.

.. py:class:: SAAConstraint(polygon)

   :param list polygon: List of (longitude, latitude) pairs defining the region boundary (minimum 3 vertices)

   **Attributes:**

   - ``type``: Always ``"saa"`` (Literal)
   - ``polygon``: List of (longitude, latitude) pairs defining the region boundary

   The polygon should be defined as a list of (longitude, latitude) coordinate pairs
   in degrees, defining the boundary of the region. The polygon is assumed to be
   closed (first and last points are connected). Uses ray casting algorithm to
   determine if a point is inside the polygon.

   **Example:**

   .. code-block:: python

      from rust_ephem.constraints import SAAConstraint

      # Define SAA region as a polygon
      saa_polygon = [
          (-90.0, -50.0),   # Southwest corner
          (-40.0, -50.0),   # Southeast corner
          (-40.0, 0.0),     # Northeast corner
          (-90.0, 0.0),     # Northwest corner
      ]

      # Avoid SAA region
      saa_constraint = SAAConstraint(polygon=saa_polygon)

      # To require being in SAA region, use NOT
      require_saa = ~SAAConstraint(polygon=saa_polygon)

SiteConditionsConstraint
^^^^^^^^^^^^^^^^^^^^^^^^

Site-condition constraint limiting a ground-based observation by seeing,
transparency and precipitable water vapour (PWV). The limits are independent: set
one, or any combination. The constraint holds the limits; the conditions to judge
them against are supplied when evaluating, as a ``SiteCondition``:

.. code-block:: python

   from rust_ephem import SiteCondition, SiteConditionsConstraint

   limits = SiteConditionsConstraint(max_seeing_arcsec=0.8, max_pwv_mm=2.0)

   now = SiteCondition(seeing_arcsec=0.7, pwv_mm=1.5)
   result = limits.with_site_conditions(now).evaluate(ephem, target_ra, target_dec)
   result.all_satisfied                       # True: 0.7 <= 0.8 and 1.5 <= 2.0
   result.constraint_values["seeing_arcsec"]  # 0.7 at every time

.. py:class:: SiteConditionsConstraint(max_seeing_arcsec=None, min_transparency=None, max_pwv_mm=None, site=None, without_samples="raise")

   :param float max_seeing_arcsec: Largest acceptable seeing, as image full width at half maximum in arcseconds, optional
   :param str min_transparency: Worst acceptable transparency: ``"thin_cloud"``, ``"clear"`` or ``"photometric"``, optional
   :param float max_pwv_mm: Largest acceptable PWV, as column depth in millimetres, optional
   :param str site: Identifier of the site the limits apply to, optional
   :param str without_samples: What evaluating does when no conditions at all were supplied: ``"raise"`` (default) an error, or ``"pass"`` to skip the limits

   At least one limit is required. The constraint is satisfied at a time only when
   every limit that is set is met.

   .. list-table::
      :header-rows: 1
      :widths: 20 25 15 40

      * - Condition
        - Field
        - Units
        - Example
      * - Seeing (FWHM)
        - ``max_seeing_arcsec``
        - arcsec
        - Limit 0.8: 0.8 passes, 0.9 fails
      * - Transparency
        - ``min_transparency``
        - scale
        - Limit ``clear``: clear and photometric pass, thin cloud fails
      * - PWV
        - ``max_pwv_mm``
        - mm
        - Limit 2: 2.0 passes, 2.1 fails

   All limits are inclusive. The units are part of each field name, so they
   travel with the thresholds through JSON.

   **Transparency scale**, from worst to best:

   * ``"thin_cloud"``: thin cloud is present and extinction is variable
   * ``"clear"``: no visible cloud, but extinction is not guaranteed stable
   * ``"photometric"``: clear with stable extinction, fit for absolute photometry

.. py:class:: SiteCondition(seeing_arcsec=None, transparency=None, pwv_mm=None, site=None, source=None, valid_from=None, valid_until=None)

   :param float seeing_arcsec: Seeing FWHM in arcseconds, optional
   :param str transparency: ``"thin_cloud"``, ``"clear"`` or ``"photometric"``, optional
   :param float pwv_mm: PWV column depth in millimetres, optional
   :param str site: Identifier of the site the condition belongs to, optional
   :param str source: ``"measured"`` or ``"forecast"``, optional. Does not affect evaluation.
   :param datetime valid_from: Start of validity, optional. See `Conditions that change over time`_.
   :param datetime valid_until: End of validity, optional. See `Conditions that change over time`_.

   The conditions at a site. At least one of the three quantities is required. As
   written above, with no validity period, a condition holds at every evaluated
   time.

**Supplying the conditions**

The library does not measure or forecast the atmosphere. Pass the conditions to
``with_site_conditions``, which returns a copy of the constraint that is judged
against them. The method exists on every constraint, so the limits can be one part
of a combination:

.. code-block:: python

   constraints = limits | SunConstraint(min_angle=45.0)
   constraints.with_site_conditions(now).in_constraint_batch(ephem, ras, decs)

The conditions are not part of the constraint. They are never written to JSON or
TOML, so a constraint can be stored, loaded, and given the conditions afterwards:

.. code-block:: python

   stored = constraints.model_dump_json()

   loaded = CombinedConstraintConfig.validate_json(stored)
   loaded.with_site_conditions(now).in_constraint_batch(ephem, ras, decs)

Calling ``with_site_conditions`` again replaces the conditions given before.
``constraint.samples`` on a ``SiteConditionsConstraint`` reads what is attached.

**A limit with no condition**

A limit can only be judged against a condition. If a limit is set and nothing
provides that quantity, evaluating raises ``ValueError`` naming what is missing.
With a seeing and a PWV limit, ``SiteCondition(seeing_arcsec=0.7)`` alone raises,
naming ``pwv_mm``. A violation therefore always means the conditions were
supplied and were not good enough. A quantity with no limit needs no condition.

To let a constraint be evaluated before any conditions exist, set
``without_samples="pass"``. With no conditions at all supplied, the constraint
then passes at every time, and in a combination the other terms decide:

.. code-block:: python

   limits = SiteConditionsConstraint(max_seeing_arcsec=0.8, without_samples="pass")
   constraints = limits | SunConstraint(min_angle=45.0)

   constraints.in_constraint_batch(ephem, ras, decs)   # the Sun term alone
   constraints.with_site_conditions(now)               # judged against now

The option is stored with the limits. A skipped evaluation says so:
``site_conditions_bypassed`` is 1 in ``constraint_values`` and the constraint's
name carries ``without_samples=pass``.

**Reported values**

``constraint_values`` on a result reports the conditions that were used:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Value
     - Meaning
   * - ``seeing_arcsec``, ``pwv_mm``
     - The value in force
   * - ``transparency_rank``
     - 0 thin cloud, 1 clear, 2 photometric
   * - ``site_conditions_bypassed``
     - 1 where the limits were skipped for want of any conditions, else 0

A quantity that has no limit and no condition is NaN. The constraint depends only
on time, so every target gets the same result.

Conditions that change over time
""""""""""""""""""""""""""""""""

Everything above evaluates against one set of conditions. To describe a night in
which they change, or to mix assumed and measured values, give each condition a
period of validity and pass a list.

**Validity.** ``valid_from`` and ``valid_until`` are timezone-aware datetimes. A
condition is valid over the half-open interval ``valid_from <= t < valid_until``,
so consecutive conditions can share an endpoint. Either may be given alone: with
only ``valid_from`` the condition holds from then on, and with only
``valid_until`` it holds until then.

.. code-block:: python

   from datetime import datetime, timezone

   utc = timezone.utc
   night = limits.with_site_conditions([
       SiteCondition(
           valid_from=datetime(2024, 3, 20, 3, tzinfo=utc),
           valid_until=datetime(2024, 3, 20, 5, tzinfo=utc),
           seeing_arcsec=0.7, pwv_mm=1.5, source="measured",
       ),
       SiteCondition(
           valid_from=datetime(2024, 3, 20, 5, tzinfo=utc),
           valid_until=datetime(2024, 3, 20, 8, tzinfo=utc),
           seeing_arcsec=1.1, pwv_mm=1.6, source="forecast",
       ),
   ])

   result = night.evaluate(ephem, target_ra, target_dec)
   result.constraint_array                    # False until 05:00, then True
   result.constraint_values["seeing_arcsec"]  # 0.7 until 05:00, then 1.1

**Which condition is used.** At each evaluated time, each quantity is taken from
the condition that provides it and is valid then. If several qualify, the one
whose ``valid_from`` is latest wins, and a tie goes to the later one in the list.
The three quantities are resolved independently, so seeing can come from one
condition and PWV from another.

**Baselines.** A condition with no ``valid_from`` yields to any that has one. An
undated condition is therefore a baseline: it never expires, and dated
measurements override it while they are valid, for the quantities they carry.

.. code-block:: python

   baseline = SiteCondition(seeing_arcsec=0.8, transparency="clear", pwv_mm=3.0)
   tonight = constraints.with_site_conditions([baseline, *measurements])

**Times that nothing covers.** Once validity periods are in use, a time can fall
outside all of them. Evaluating such a time raises, as for any limit with no
condition; the error gives how many of the evaluated times are uncovered and the
first and last of them. Validity is half-open, so an ephemeris ending exactly at
the last ``valid_until`` is uncovered at its final step. To evaluate part of a
period, pass ``times`` or ``indices`` that the conditions cover. A baseline
avoids the question, since it covers every time.

``without_samples="pass"`` does not excuse this. It applies only when no
conditions at all were supplied, so conditions that stop part-way through a night
are not mistaken for good ones.

**Sites.** ``site`` on the constraint names the site its limits apply to. A
condition whose ``site`` differs is ignored. A condition without a ``site``, or a
constraint without one, matches anything. The identifier is the caller's own and
is not compared with the ephemeris location.

**Native constraint.** There is no ``Constraint.site_conditions`` factory. Build
the native constraint with ``Constraint.from_json`` and attach conditions with
``Constraint.with_site_conditions(conditions_json)``, which takes a JSON array of
conditions. ``to_json`` and ``to_dict`` leave them out, and JSON that carries
``samples`` on a ``site_conditions`` constraint is rejected.

**JSON form**, the limits only, with or without conditions attached:

.. code-block:: python

   # {"status": "required", "type": "site_conditions", "max_seeing_arcsec": 0.8,
   #  "min_transparency": null, "max_pwv_mm": 2.0, "site": "cerro-example",
   #  "without_samples": "raise"}
   json_str = limits.model_dump_json()

AltAzConstraint
^^^^^^^^^^^^^^^

Altitude/Azimuth constraint restricting observations based on local horizon coordinates.

.. py:class:: AltAzConstraint(min_altitude, max_altitude=None, min_azimuth=None, max_azimuth=None, polygon=None)

   :param float min_altitude: Minimum allowed altitude in degrees (-90 to 90), optional
   :param float max_altitude: Maximum allowed altitude in degrees (0-90), optional
   :param float min_azimuth: Minimum allowed azimuth in degrees (0-360), optional
   :param float max_azimuth: Maximum allowed azimuth in degrees (0-360), optional
   :param list polygon: List of (altitude, azimuth) pairs defining allowed region, optional

   **Attributes:**

   - ``type``: Always ``"alt_az"`` (Literal)
   - ``min_altitude``: Minimum allowed altitude in degrees, signed (optional)
   - ``max_altitude``: Maximum allowed altitude in degrees (optional)
   - ``min_azimuth``: Minimum allowed azimuth in degrees (optional)
   - ``max_azimuth``: Maximum allowed azimuth in degrees (optional)
   - ``polygon``: List of (altitude, azimuth) pairs defining allowed region (optional)

   **Coordinate System:**

   * Altitude: Angular distance from the local horizontal plane (0° = horizontal, 90° = zenith, negative = below horizontal)
   * Azimuth: Angular distance from North, measured eastward (0° = North, 90° = East, 180° = South, 270° = West)

   **Signed minimum altitude:**

   ``min_altitude`` is signed and spans [-90°, +90°]. On an elevated platform the
   visible horizon lies below the local horizontal plane, so a negative lower bound
   admits directions a few degrees below horizontal. Both altitude bounds are
   inclusive: with ``min_altitude=-5`` and ``max_altitude=20`` altitudes of -5°, 0°
   and +20° satisfy the limits, while -6° and +21° violate them. ``max_altitude``
   stays in [0°, 90°] and must be greater than ``min_altitude``; out-of-range and
   inverted bounds raise an error from the Pydantic model, from
   ``Constraint.alt_az`` and from ``Constraint.from_json``. The sign is kept when
   the constraint is serialized, with or without an upper bound.

   The altitude limits describe the pointing range only. They do not model terrain
   or structures: combine them with a separate obstruction constraint (for example
   an azimuth range or a polygon), which can still exclude a direction that lies
   inside the altitude interval.

   **Polygon Mode:**

   When a polygon is provided, it defines an allowed region in altitude/azimuth space.
   The target must be inside this polygon to satisfy the constraint. Uses the winding
   number algorithm for robust point-in-polygon testing.

   **Example:**

   .. code-block:: python

      from rust_ephem.constraints import AltAzConstraint

      # Simple altitude constraint (target above 10° elevation)
      alt_az = AltAzConstraint(min_altitude=10.0)

      # Altitude and azimuth range constraint
      alt_az = AltAzConstraint(
          min_altitude=10.0,
          max_altitude=85.0,
          min_azimuth=45.0,   # Only observe east/south
          max_azimuth=225.0
      )

      # Define custom observing region with polygon
      observing_window = [
          (30, 90),    # Southwest corner (alt=30°, az=90°=East)
          (30, 180),   # Southeast corner (alt=30°, az=180°=South)
          (70, 180),   # Northeast corner (alt=70°, az=180°=South)
          (70, 90),    # Northwest corner (alt=70°, az=90°=East)
      ]
      alt_az = AltAzConstraint(min_altitude=0.0, polygon=observing_window)

      # Combine polygon with additional altitude constraint
      alt_az = AltAzConstraint(min_altitude=35.0, polygon=observing_window)

      # Elevated site: admit pointings down to 5° below horizontal, and
      # separately exclude an obstruction covering the eastern sky
      limits = AltAzConstraint(min_altitude=-5.0, max_altitude=20.0)
      obstruction = AltAzConstraint(min_azimuth=180.0, max_azimuth=360.0)
      alt_az = limits | obstruction

SkyBackgroundConstraint
^^^^^^^^^^^^^^^^^^^^^^^

Sky-background constraint giving the maximum tolerable sky surface brightness in
one band, as a surface brightness in mag/arcsec², as a multiple of a zodiacal-light
reference, or both. The constraint holds the limits; the sky brightness to judge
them against is supplied when evaluating, as a ``SkyBrightness``:

.. code-block:: python

   from rust_ephem import SkyBackgroundConstraint, SkyBrightness

   # Sky no brighter than 21 mag/arcsec² in V
   limits = SkyBackgroundConstraint(band="V", min_sky_mag_arcsec2=21.0)

   now = SkyBrightness(band="V", sky_mag_arcsec2=21.6)
   result = limits.with_sky_brightness(now).evaluate(ephem, target_ra, target_dec)
   result.all_satisfied                         # True: 21.6 is fainter than 21
   result.constraint_values["sky_mag_arcsec2"]  # 21.6 at every time

.. py:class:: SkyBackgroundConstraint(band, min_sky_mag_arcsec2=None, max_zodi_ratio=None, zodi_reference="sample", zodi_reference_brightness=None, brightness_unit=None, without_samples="raise")

   :param str band: Observing band the limits are stated in
   :param float min_sky_mag_arcsec2: Sky no brighter than this many mag/arcsec², optional
   :param float max_zodi_ratio: Largest ratio of sky brightness to the zodiacal reference, optional
   :param str zodi_reference: ``"sample"`` (default) or ``"constant"``: how the reference is obtained
   :param float zodi_reference_brightness: The constant reference, in ``brightness_unit``
   :param str brightness_unit: Linear surface-brightness unit of the ratio's inputs, for example ``"MJy/sr"``. Required with ``max_zodi_ratio``.
   :param str without_samples: What evaluating does when no sky brightness at all was supplied: ``"raise"`` (default) an error, or ``"pass"`` to skip the limits

   At least one limit is required.

   .. list-table::
      :header-rows: 1
      :widths: 34 22 22 22

      * - Limit
        - Met when
        - Passes
        - Fails
      * - ``min_sky_mag_arcsec2=21``
        - sky magnitude ``>=`` limit
        - 21 and 22 mag/arcsec²
        - 20 mag/arcsec²
      * - ``max_zodi_ratio=2``
        - ratio ``<=`` limit
        - ratios of 1.5 and 2.0
        - ratio of 2.5

   The inequalities run in opposite directions because larger magnitudes denote
   fainter skies.

.. py:class:: SkyBrightness(band, sky_mag_arcsec2=None, sky_brightness=None, zodi_brightness=None, ra_deg=None, dec_deg=None, radius_deg=None, source=None, valid_from=None, valid_until=None)

   :param str band: Observing band the values are in
   :param float sky_mag_arcsec2: Total sky surface brightness in mag/arcsec², optional
   :param float sky_brightness: Total sky surface brightness in the constraint's ``brightness_unit``, optional
   :param float zodi_brightness: Zodiacal-light surface brightness in the constraint's ``brightness_unit``, optional
   :param float ra_deg: Right ascension of the direction the value describes (ICRS degrees), optional. See `A sky that differs between fields or changes over time`_.
   :param float dec_deg: Declination of that direction (ICRS degrees), optional
   :param float radius_deg: Angular radius within which the value applies, optional
   :param str source: ``"measured"``, ``"forecast"`` or ``"model"``, optional. Does not affect evaluation.
   :param datetime valid_from: Start of validity, optional. See `A sky that differs between fields or changes over time`_.
   :param datetime valid_until: End of validity, optional

   The sky brightness in one band. At least one brightness value is required. As
   written above, with no direction and no validity period, it holds for every
   evaluated target and time.

**Supplying the sky brightness**

The library does not model sky brightness here. The caller supplies every
brightness value and the zodiacal reference; the library selects which value
applies to each target and time and calculates the ratio and the comparisons.
Pass the sky brightness to ``with_sky_brightness``, which returns a copy of the
constraint that is judged against it. The method exists on every constraint, so the limits can be one part
of a combination:

.. code-block:: python

   constraints = limits | SunConstraint(min_angle=45.0)
   constraints.with_sky_brightness(now).in_constraint_batch(ephem, ras, decs)

The sky brightness is not part of the constraint. It is never written to JSON or
TOML, so a constraint can be stored, loaded, and given the sky afterwards:

.. code-block:: python

   stored = constraints.model_dump_json()

   loaded = CombinedConstraintConfig.validate_json(stored)
   loaded.with_sky_brightness(now).in_constraint_batch(ephem, ras, decs)

Calling ``with_sky_brightness`` again replaces what was given before.
``constraint.samples`` on a ``SkyBackgroundConstraint`` reads what is attached.
For a library-calculated scattered-light to zodiacal ratio, see
:py:class:`StrayLightConstraint`.

**The zodiacal ratio**

``max_zodi_ratio`` limits ``sky_brightness / zodiacal reference``, a ratio of
linear surface brightnesses in the same band and the same unit.

.. code-block:: python

   # Sky at most twice the zodiacal light in the band
   low_background = SkyBackgroundConstraint(
       band="F184", max_zodi_ratio=2.0, brightness_unit="MJy/sr"
   )
   now = SkyBrightness(band="F184", sky_brightness=0.18, zodi_brightness=0.12)

   result = low_background.with_sky_brightness(now).evaluate(ephem, 150.1, 2.2)
   result.constraint_values["sky_zodi_ratio"]   # 1.5

* **Numerator.** ``sky_brightness``: the total sky surface brightness in the band
  from every contribution the caller measured or modelled, the zodiacal light
  included. A purely zodiacal sky has a ratio of 1.
* **Denominator.** With ``zodi_reference="sample"`` it is ``zodi_brightness`` from
  the supplied ``SkyBrightness``. With ``zodi_reference="constant"`` it is
  ``zodi_reference_brightness`` on the constraint, for every direction and time.
* **Unit.** ``brightness_unit`` names the linear unit shared by
  ``sky_brightness``, ``zodi_brightness`` and ``zodi_reference_brightness``. It
  is carried through serialization and never converted.

Nothing is converted between the two limits either: the magnitude limit reads
``sky_mag_arcsec2`` and the ratio reads the linear values.

**A limit with no value**

A limit can only be judged from supplied values. Evaluating raises ``ValueError``,
naming what is missing, if a limit is set and

* nothing in the band provides the value it needs: ``sky_mag_arcsec2`` for the
  magnitude limit, ``sky_brightness`` and (with a sample reference)
  ``zodi_brightness`` for the ratio limit; or
* the zodiacal reference is zero, which leaves no ratio to compare.

A violation therefore always means the sky brightness was supplied and was too
bright. A value that no limit needs does not have to be supplied.

To let a constraint be evaluated before any sky brightness exists, set
``without_samples="pass"``. With no sky brightness at all supplied, the
constraint then passes for every target and time, and in a combination the other
terms decide:

.. code-block:: python

   limits = SkyBackgroundConstraint(
       band="V", min_sky_mag_arcsec2=21.0, without_samples="pass"
   )
   constraints = limits | SunConstraint(min_angle=45.0)

   constraints.in_constraint_batch(ephem, ras, decs)   # the Sun term alone
   constraints.with_sky_brightness(now)                # judged against now

The option is stored with the limits. A skipped evaluation says so:
``sky_background_bypassed`` is 1 in ``constraint_values`` and the constraint's
name carries ``without_samples=pass``.

**Reported values**

``constraint_values`` on a result reports the values that were used:
``sky_mag_arcsec2``, ``sky_brightness``, ``zodi_brightness`` and
``sky_zodi_ratio``, NaN for a value that no limit needs and nothing supplies.
``sky_background_bypassed`` is 1 where the limits were skipped for want of any
sky brightness, else 0.

A sky that differs between fields or changes over time
""""""""""""""""""""""""""""""""""""""""""""""""""""""

Everything above evaluates against one sky. To describe a sky that differs from
field to field, or changes through a night, or to mix assumed and measured
values, give each ``SkyBrightness`` a direction, a period of validity, or both,
and pass a list.

**Direction.** ``ra_deg``, ``dec_deg`` and ``radius_deg`` are given together. The
value then applies only to targets within ``radius_deg`` of that direction, so
the zodiacal reference can follow the field. Without them it applies to every
target. The constraint depends on the target only when some value carries a
direction.

**Validity.** ``valid_from`` and ``valid_until`` are timezone-aware datetimes. A
value is valid over the half-open interval ``valid_from <= t < valid_until``, so
consecutive values can share an endpoint. Either may be given alone.

.. code-block:: python

   from datetime import datetime, timezone

   utc = timezone.utc
   start, end = datetime(2024, 3, 20, 3, tzinfo=utc), datetime(2024, 3, 20, 8, tzinfo=utc)

   field = low_background.with_sky_brightness([
       SkyBrightness(
           band="F184", sky_brightness=0.18, zodi_brightness=0.12,
           ra_deg=150.1, dec_deg=2.2, radius_deg=1.0,
           valid_from=start, valid_until=end, source="model",
       ),
   ])
   field.evaluate(ephem, 150.1, 2.2).constraint_values["sky_zodi_ratio"]   # 1.5

**Which value is used.** A value is used only if its ``band`` equals the
constraint's exactly, it is valid at the evaluated time, and it covers the
target. Among those that qualify and provide a quantity, the one whose
``valid_from`` is latest wins, and a tie goes to the later one in the list. Each
quantity is resolved independently.

**Baselines.** A value with no ``valid_from`` yields to any that has one. An
undated value with no direction is therefore a baseline: it never expires, it
covers every target, and dated measurements override it while they are valid and
cover the target.

.. code-block:: python

   baseline = SkyBrightness(band="V", sky_mag_arcsec2=21.5, source="model")
   tonight = constraints.with_sky_brightness([baseline, *measurements])

**Targets and times that nothing covers.** Once directions or validity periods
are in use, a target or a time can fall outside all of them. Evaluating one
raises, as for any limit with no value; the error gives how many of the
evaluated times (or target and time pairs) are uncovered and the first and last
of those times. One uncovered target makes a whole batch raise. Validity is
half-open, so an ephemeris ending exactly at the last ``valid_until`` is
uncovered at its final step. To evaluate part of a period, pass ``times`` or
``indices`` that the values cover. A baseline avoids the question.

.. code-block:: python

   field.evaluate(ephem, 10.0, 60.0)   # outside the field's radius: raises ValueError

``without_samples="pass"`` does not excuse this. It applies only when no sky
brightness at all was supplied.

**Native constraint.** There is no ``Constraint.sky_background`` factory. Build
the native constraint with ``Constraint.from_json`` and attach sky brightness
with ``Constraint.with_sky_brightness(samples_json)``, which takes a JSON array.
``to_json`` and ``to_dict`` leave it out, and JSON that carries ``samples`` on a
``sky_background`` constraint is rejected.

**JSON form**, the limits only, with or without sky brightness attached:

.. code-block:: python

   # {"status": "required", "type": "sky_background", "band": "F184",
   #  "min_sky_mag_arcsec2": null,
   #  "max_zodi_ratio": 2.0, "zodi_reference": "sample",
   #  "zodi_reference_brightness": null, "brightness_unit": "MJy/sr",
   #  "without_samples": "raise"}
   json_str = low_background.model_dump_json()

OrbitRamConstraint
^^^^^^^^^^^^^^^^^^

Orbit RAM direction constraint ensuring target maintains minimum angular separation from spacecraft velocity vector.

.. py:class:: OrbitRamConstraint(min_angle, max_angle=None)

   :param float min_angle: Minimum allowed angular separation from RAM direction in degrees (0-180, required)
   :param float max_angle: Maximum allowed angular separation from RAM direction in degrees (0-180, optional)

   **Attributes:**

   - ``type``: Always ``"orbit_ram"`` (Literal)
   - ``min_angle``: Minimum angle from RAM direction in degrees
   - ``max_angle``: Maximum angle from RAM direction in degrees (or None)

   **Requirements:**

   The ephemeris must contain velocity data (6 columns: position + velocity).

   **Example:**

   .. code-block:: python

      from rust_ephem.constraints import OrbitRamConstraint

      # Target must be at least 10° from RAM direction
      orbit_ram = OrbitRamConstraint(min_angle=10.0)

      # Target must be between 5° and 45° from RAM direction
      orbit_ram = OrbitRamConstraint(min_angle=5.0, max_angle=45.0)

OrbitPoleConstraint
^^^^^^^^^^^^^^^^^^^

Orbit pole direction constraint ensuring target maintains minimum angular separation from orbital pole.

.. py:class:: OrbitPoleConstraint(min_angle, max_angle=None)

   :param float min_angle: Minimum allowed angular separation from orbital pole in degrees (0-180, required)
   :param float max_angle: Maximum allowed angular separation from orbital pole in degrees (0-180, optional)

   **Attributes:**

   - ``type``: Always ``"orbit_pole"`` (Literal)
   - ``min_angle``: Minimum angle from orbital pole in degrees
   - ``max_angle``: Maximum angle from orbital pole in degrees (or None)

   **Requirements:**

   The ephemeris must contain velocity data (6 columns: position + velocity).

   **Example:**

   .. code-block:: python

      from rust_ephem.constraints import OrbitPoleConstraint

      # Target must be at least 15° from orbital pole
      orbit_pole = OrbitPoleConstraint(min_angle=15.0)

      # Target must be between 10° and 80° from orbital pole
      orbit_pole = OrbitPoleConstraint(min_angle=10.0, max_angle=80.0)

BrightStarConstraint
^^^^^^^^^^^^^^^^^^^^

Bright star avoidance constraint - violated when any catalog star falls within
the telescope field of view.  Useful for preventing stray light or detector
saturation from bright stars.

Stars are supplied by the caller as ``(ra_deg, dec_deg)`` pairs; use
:func:`get_bright_stars` to obtain a ready-to-use list from the Hipparcos
catalog.

Two FoV shapes are supported:

- **Circular** (``fov_radius``): roll-independent; a star is inside whenever
  its angular separation from the boresight is less than ``fov_radius``.
- **Polygon** (``fov_polygon``): the polygon is defined in instrument frame
  coordinates and rotates with spacecraft roll.  At roll = 0° the +v axis
  points north and the +u axis points east on the sky. An explicit ``target_roll``
  overrides ``roll_deg``. When both are ``None``, the evaluator sweeps
  ``n_roll_samples`` angles and the constraint is violated only if every
  sampled roll has a star inside the polygon.

.. py:class:: BrightStarConstraint(stars, *, fov_radius=None, fov_polygon=None, roll_deg=None)

   :param list stars: Stars to avoid as a list of ``(ra_deg, dec_deg)`` pairs (ICRS/J2000, required).
   :param float fov_radius: Circular FoV radius in degrees (0–180). Mutually exclusive with ``fov_polygon``.
   :param list fov_polygon: Polygon FoV as a list of ``(u_deg, v_deg)`` vertices in instrument frame.
       At roll = 0° the +u axis points east and the +v axis points north.
       Mutually exclusive with ``fov_radius``.  Minimum 3 vertices.
   :param float roll_deg: Fixed :ref:`spacecraft-roll` in degrees.
       ``None`` (default) sweeps all roll angles - the constraint is violated only
       when no clear roll exists.  Only meaningful with ``fov_polygon``.

   **Attributes:**

   - ``type``: Always ``"bright_star"`` (Literal)
   - ``stars``: List of ``(ra_deg, dec_deg)`` catalog entries
   - ``fov_radius``: Circular FoV radius in degrees (or ``None``)
   - ``fov_polygon``: Polygon vertices in instrument frame (or ``None``)
   - ``roll_deg``: Fixed roll angle (or ``None`` for roll sweep)

   **Coordinate frame for polygon vertices:**

   Vertices are in degrees relative to the boresight in the *instrument frame*:

   - ``u = 0, v = 0``: boresight
   - At roll = 0°: +u points east, +v points north
   - At roll = +90°: +u points north, +v points west

   A star at sky tangent-plane offset (Δeast, Δnorth) maps to instrument
   coordinates ``(u, v)`` at roll θ as:

   .. math::

      u = \Delta_\text{east} \cos\theta + \Delta_\text{north} \sin\theta

      v = \Delta_\text{north} \cos\theta - \Delta_\text{east} \sin\theta

   **Example - circular FoV:**

   .. code-block:: python

      from rust_ephem import get_bright_stars, Constraint
      from rust_ephem.constraints import BrightStarConstraint

      stars = get_bright_stars(mag_limit=7.0)

      # Pydantic model (JSON-serialisable)
      c = BrightStarConstraint(stars=stars, fov_radius=0.5)

      # Or build the Rust evaluator directly
      c = Constraint.bright_star(stars=stars, fov_radius=0.5)
      result = c.evaluate(ephem, target_ra, target_dec)

   **Example - polygon FoV with roll sweep:**

   .. code-block:: python

      # 0.5° × 0.3° rectangular detector; check all rolls
      c = BrightStarConstraint(
          stars=stars,
          fov_polygon=[(-0.25, -0.15), (0.25, -0.15), (0.25, 0.15), (-0.25, 0.15)],
      )

      # Violated only when no spacecraft roll avoids all stars
      result = c.evaluate(ephem, target_ra, target_dec)

      # At +45° spacecraft roll, +u points northeast and +v points northwest.
      result = c.evaluate(ephem, target_ra, target_dec, target_roll=45.0)

StrayLightConstraint
^^^^^^^^^^^^^^^^^^^^

Stray-light constraint - violated when out-of-field light from the Sun, Earth
and Moon, scattered onto the focal plane, exceeds a multiple of the zodiacal
background, or when the model has no prediction for the pointing.

The telescope is described by a point-source transmittance (PST) table that
you supply: ``PST(theta, phi) = E_focal / E_aperture``, the mean focal-plane
irradiance produced by a collimated source of unit irradiance arriving from
off-axis angle ``theta`` and azimuth ``phi`` about the boresight. No telescope
data ships with ``rust-ephem``.

For each body the model computes the light it puts on the focal plane, in
units of a V = 0 source: radiance times PST, summed over the sky directions
``p`` that the body's sunlit surface is seen in,
``sum(L(p) * PST(p) * dOmega)``. It is reported as two factors whose product
is that sum:

1. the body's V magnitude at the observer:

   - the Sun from its distance;
   - the Earth as a Lambert sphere of the given geometric albedo ``p``. A
     surface point at solar incidence ``i`` has radiance
     ``(3 p / 2 pi) * E_sun * cos(i)``, with ``E_sun`` the Sun's irradiance at
     the Earth, and the magnitude is that of the radiance summed over the
     sky, ``sum(L * dOmega)``;
   - the Moon from Allen's empirical phase law, scaled to its distances from
     the observer and from the Sun;

2. the mean of the PST over the body, each part weighted by its brightness:
   uniform for the Sun, Lambertian for the Earth and Moon.

The Earth's light is not reduced for the inclination of a ray to the Earth's
direction. The PST is defined per source of unit irradiance on a plane facing
that source, wherever on the sky the source is. From low orbit the Earth spans
about 136 degrees, and such a factor would remove a third of its light at
500 km and three quarters of a crescent's.

The Earth and Moon are integrated over their surface, in colatitude from the
sub-observer point and longitude about it. Each longitude is sampled only
between the terminator and the edge of the visible cap, so a thin crescent on
the limb is resolved as well as a full disk. The Sun is integrated over its
disk. The grid is doubled until two levels agree to 2%.

**Occultation.** A part of the Sun or Moon whose line of sight meets the Earth
first contributes nothing. A body wholly behind the Earth has status
``OCCULTED`` and a contribution of zero; one crossing the limb contributes in
proportion to the part in view. A body the limb crosses is integrated over the
part above the limb alone, on a grid laid out about the Earth's centre, so a
sliver of the Sun still in view is never missed, however thin. The Earth is a sphere of its mean radius with
no atmosphere: refraction, twilight and the Earth's shadow on the Moon are not
modelled, and the Moon does not hide the Sun.

The sum over the bodies, times ``conversion_factor``, is the surface brightness
of the uniform sky that would put the same light on the focal plane. Its ratio
to the zodiacal surface brightness is ``stray_light_ratio``; the constraint is
violated when that exceeds ``max_ratio``.

**Attitude.** The table's azimuth is tied to the Sun. A source in direction
``p`` has azimuth ``atan2(p.x, p.y)`` about the boresight ``b``, with ``y`` the
table's azimuth-zero axis and ``x = y x b``. At the nominal attitude the Sun's
direction, projected perpendicular to the boresight, lies at azimuth
``sun_azimuth_deg``: 0 if the table is measured from the Sun's side, 180 if
from the side away from it. ``roll_offset_deg`` rolls the spacecraft
right-handed about the boresight from there and adds to the Sun's azimuth.

**Explicit rolls.** A ``target_roll`` (or a ``target_rolls`` entry) passed to
an evaluation method is the absolute spacecraft roll for that row, in the
convention of ``SolarRollConstraint`` and ``BoresightOffsetConstraint``:
counter-clockwise about the boresight, with body +Y to the east and body +Z to
the north at roll zero. It replaces the nominal attitude, and
``roll_offset_deg`` is not applied to that row; rows whose roll is ``None`` keep
the nominal attitude. In those terms the table's azimuth-zero axis is body +Y
turned by ``sun_azimuth_deg``, and the nominal attitude is the solar-optimal
roll of a +Y panel plus ``roll_offset_deg``.

The roll actually used comes back as ``roll_deg``, so the two descriptions
convert through it:

.. code-block:: python

   nominal = stray.evaluate_elementwise(ephem, ras, decs, times=times)
   roll = np.asarray(nominal.constraint_values["roll_deg"])

   # The same result, and the result 10 degrees either side of nominal
   same = stray.evaluate_elementwise(ephem, ras, decs, times=times, target_rolls=list(roll))
   plus = stray.evaluate_elementwise(ephem, ras, decs, times=times, target_rolls=list(roll + 10))

   # Rolls at which one pointing is clear at one time
   stray.roll_range(time, ephem, ra, dec)

**Free roll.** In a combined constraint every component is evaluated at the
same roll. With no roll given:

- alone, or with components that do not depend on the roll, this constraint
  is evaluated at its nominal attitude, as above;
- in a tree with a component that needs a roll (``SolarRollConstraint``, a
  boresight offset with pitch or yaw, a polygon field of view), the tree is
  swept over ``n_roll_samples`` rolls, and this constraint is evaluated at
  each candidate roll with the others. The tree is satisfied where some roll
  satisfies all of it, which is what ``roll_range`` reports. The nominal
  attitude gets no preference in that search.

In a swept evaluation ``constraint_values`` still describe the nominal
attitude (``roll_deg`` says which roll they belong to). To get the values at a
roll the sweep would accept, take one from ``roll_range`` and pass it as
``target_roll``.

Under ``boresight_offset(...)``, a commanded or swept roll is transformed
to the instrument's local roll at the offset direction, including any
``twist_deg``. The table's orientation within that frame is set by
``sun_azimuth_deg``.

**Validity.** A body gives no prediction when:

- its nearest limb is within ``in_field_deg`` of the boresight (direct light,
  a pointing violation rather than a stray-light level);
- that limb lies inside the first off-axis cell of the table, where the table
  is an order-of-magnitude guide only;
- the integral over the body fails to converge and no upper bound is available.

With ``zodi="table"`` the zodi itself has no entry within about 60 degrees of
the Sun near the ecliptic. In every one of these cases the constraint is
violated and the affected ``constraint_values`` are NaN: no prediction is
treated as unknown, never as dark.

A body that shows no sunlit surface (``DARK``), or that the Earth hides
completely (``OCCULTED``), is valid and contributes exactly zero. Neither
needs the integral, so an observer in eclipse costs less than one in daylight.
An Earth whose night side is in the field is still ``IN_FIELD``.

**Conversion factor.** The two sides of the ratio start in different units.
The scattered light is an irradiance on the focal plane,
``sum(flux * <PST>)``, with each body's flux in units of a V = 0 source. The
zodi is a surface brightness: V = 0 sources per square arcsecond of sky.
``conversion_factor`` is the surface brightness of the uniform sky that
produces one unit of focal-plane irradiance. It is a property of the telescope,
so it has no default:

- A uniform sky of radiance ``L`` per steradian puts an irradiance of
  ``L * pi / (4 N**2)`` on the focal plane of a telescope of focal ratio ``N``
  (a faster telescope concentrates the sky more).
- A surface brightness ``S`` per square arcsecond is a radiance of ``S * A**2``
  per steradian, where ``A = 3600 * 180 / pi = 206264.8`` is the number of
  arcseconds in a radian, so ``A**2`` is the number of square arcseconds in a
  steradian.
- If the sky's light passes through optics that the PST does not already
  include (or the reverse), the ratio of the two throughputs enters too.

Setting the sky's irradiance equal to one unit and solving for ``S``:

.. code-block:: python

   ARCSEC_PER_RADIAN = 3600 * 180 / np.pi   # 206264.8

   conversion_factor = (
       4 * f_number**2 / (np.pi * ARCSEC_PER_RADIAN**2)
       * scatter_throughput / sky_throughput
   )

For an f/10 telescope with equal throughputs this is about 3.0e-9. For a grey
PST and solar-colour sources a bandpass scales both sides by the same
constants, so this one number is all the radiometry the constraint needs.

.. py:class:: PointSourceTransmittance(off_axis_deg, azimuth_deg, log10_pst, azimuth_symmetric=True)

   A PST table, interpolated bilinearly in ``log10(PST)``.

   :param list off_axis_deg: Off-axis angles of the rows in degrees, strictly increasing, within [0, 180]; at least two
   :param list azimuth_deg: Azimuths of the columns in degrees, strictly increasing. A single column describes a PST that does not depend on azimuth
   :param list log10_pst: ``log10(PST)``, shape ``(len(off_axis_deg), len(azimuth_deg))``. ``None`` or NaN marks an empty cell
   :param bool azimuth_symmetric: ``True`` (default): the response is mirror symmetric about its azimuth-zero plane, the columns lie within 0-180 degrees, and any azimuth is folded onto that range. ``False``: the columns span a full turn and wrap around

   Outside the table: empty cells and off-axis angles beyond the last row take
   the lowest value in the table; angles below the first row use the first row.

   .. py:classmethod:: from_pst(off_axis_deg, azimuth_deg, pst, azimuth_symmetric=True)

      Build a table from linear PST values. Zero, negative and NaN entries
      become empty cells.

.. py:class:: StrayLightConstraint(pst, conversion_factor, *, max_ratio=3.0, roll_offset_deg=0.0, sun_azimuth_deg=0.0, zodi="constant", zodi_v_mag_arcsec2=22.5, in_field_deg=0.3, earth_albedo=0.24, sun_v_mag_1au=-26.74, moon_v_mag_full=-12.73)

   :param PointSourceTransmittance pst: The telescope's PST table (required)
   :param float conversion_factor: Equivalent sky surface brightness (V = 0 sources per square arcsecond) per unit of PST-weighted flux (V = 0 sources); required, positive
   :param float max_ratio: Largest allowed scattered light / zodi ratio
   :param float roll_offset_deg: Roll about the boresight from the nominal attitude, degrees
   :param float sun_azimuth_deg: Table azimuth of the Sun at the nominal attitude, degrees
   :param str zodi: ``"constant"``: compare with ``zodi_v_mag_arcsec2`` everywhere. ``"table"``: the zodiacal light of Leinert et al. (1998), as tabulated in the HST WFC3 Instrument Handbook, against ecliptic latitude and longitude from the Sun
   :param float zodi_v_mag_arcsec2: Surface brightness of the constant zodi, V mag per square arcsecond
   :param float in_field_deg: A body whose nearest limb is closer to the boresight than this is in the field, degrees
   :param float earth_albedo: Geometric albedo of the Earth in V (0.24 is the measured whole-disk value; 0.40 corresponds to the older V = -3.9 at 1 au)
   :param float sun_v_mag_1au: V magnitude of the Sun at 1 au. The Earth and Moon are lit by the Sun at its actual distance from each
   :param float moon_v_mag_full: V magnitude of the full Moon at 384,400 km from the observer and 1 au from the Sun

   **Attributes:**

   - ``type``: Always ``"stray_light"`` (Literal)
   - the parameters above

   **Constraint values.** ``constraint_values`` holds everything the model
   works out, so nothing has to be recomputed outside it.

   The result:

   - ``stray_light_ratio``: scattered light over zodi; NaN without a prediction
   - ``sun_stray_light_ratio``, ``earth_stray_light_ratio``,
     ``moon_stray_light_ratio``: the part due to each body; NaN only when that
     body has no prediction
   - ``zodi_v_mag_arcsec2``: the zodi the ratio is taken against

   The pointing:

   - ``roll_deg``: the spacecraft roll used (0-360), in the convention of
     ``target_roll``: the explicit roll, or the nominal one
   - ``helio_ecliptic_longitude_deg`` (ecliptic longitude from the Sun, 0-360),
     ``ecliptic_latitude_deg`` and ``zodi_table_v_mag_arcsec2`` (the tabulated
     zodi at the pointing, whichever zodi the ratio uses)

   Each body, with the prefix ``sun_``, ``earth_`` or ``moon_`` (for example
   ``earth_v_mag``):

   - ``v_mag``: V magnitude of the whole body at the observer, hidden or
     not; ``+inf`` for an Earth showing no sunlit surface
   - ``phase_deg``: Sun-body-observer angle (NaN for the Sun)
   - ``distance_km``, ``angular_radius_deg``
   - ``separation_deg``, ``limb_deg``: boresight to the centre and to the
     nearest limb
   - ``azimuth_deg``: table azimuth of the centre, -180 to 180
   - ``pst_center``, ``pst_mean``: PST toward the centre, and its
     brightness-weighted mean over the body, parts hidden by the Earth
     counting as zero. When a flux bound is used, ``pst_mean`` is the PST
     used to calculate that bound
   - ``lit_fraction``: fraction of the disk's solid angle that is sunlit and
     in view
   - ``quadrature_error``: relative change of the flux between the last two
     levels of the original visible-disk integral (NaN where no integral was needed)
   - ``flux_is_upper_bound``: 1 if the body's reported flux and stray-light
     ratio use a conservative upper bound, otherwise 0. Both
     ``lit_fraction`` and ``quadrature_error`` still describe the visible disk
   - ``status``: a :py:class:`StrayLightStatus` value

   The per-body values are reported even where the body has no prediction. A
   body's scattered flux in V = 0 sources is ``10**(-0.4 * v_mag) * pst_mean``,
   and its part of the ratio is that times ``conversion_factor`` over the zodi
   flux ``10**(-0.4 * zodi_v_mag_arcsec2)``.

.. py:class:: StrayLightStatus

   Integer enum behind ``sun_status``, ``earth_status`` and ``moon_status``.

   - ``OK`` (0): a converged prediction or a flux upper bound, identified by
     ``<body>_flux_is_upper_bound``. The bound is all of the body's light, with
     nothing in front of it, at the largest tabulated PST over the disk. It
     holds for a partly hidden body too
   - ``DARK`` (1): no sunlit surface is visible; the body contributes
     nothing, which counts as a prediction
   - ``IN_FIELD`` (2): the nearest limb is within ``in_field_deg`` of the boresight
   - ``FIRST_CELL`` (3): the nearest limb is inside the first off-axis cell of
     the table
   - ``UNCONVERGED`` (4): the integral over the body did not converge and no
     upper bound could be given
   - ``OCCULTED`` (5): the Earth hides the whole body; it contributes nothing,
     which counts as a prediction

   ``is_valid`` is true for ``OK``, ``DARK`` and ``OCCULTED``.
   ``label`` is the lower-case name of a status (``"in_field"``).
   ``StrayLightStatus.labels(values)`` names every entry of a ``sun_status``,
   ``earth_status`` or ``moon_status`` array of any shape, with an empty string
   for an entry that is not a status.

   **Example:**

   .. code-block:: python

      import numpy as np
      from rust_ephem import PointSourceTransmittance, StrayLightConstraint, SunConstraint

      # Your telescope's table: rows are off-axis angles, columns azimuths.
      pst = PointSourceTransmittance(
          off_axis_deg=off_axis_deg,   # e.g. 0, 5, ..., 150
          azimuth_deg=azimuth_deg,     # e.g. 0, 15, ..., 180
          log10_pst=log10_pst,         # NaN where the raytrace found nothing
      )
      # Sky surface brightness per unit focal-plane irradiance: see
      # "Conversion factor" above. 206264.8 arcseconds in a radian.
      f_number = 10.0
      arcsec_per_radian = 3600 * 180 / np.pi
      stray = StrayLightConstraint(
          pst=pst,
          conversion_factor=4 * f_number**2 / (np.pi * arcsec_per_radian**2),
          max_ratio=3.0,
          sun_azimuth_deg=180.0,       # table measured from the anti-Sun side
      )

      # One row per (target, time) pair
      result = stray.evaluate_elementwise(ephem, ras, decs, times=times)
      ratio = result.constraint_values["stray_light_ratio"]
      sun_part = result.constraint_values["sun_stray_light_ratio"]

      # Combine with pointing rules as usual
      rules = SunConstraint(min_angle=45) | stray
      blocked = rules.in_constraint_batch(ephem, ras, decs, times=times)

   The ephemeris should have a planetary kernel loaded
   (``ensure_planetary_ephemeris()``) so the Sun and Moon are placed
   accurately. The model is meant for observers in space: from the ground the
   Earth fills half the sky and no pointing has a prediction.


Catalog Utilities
-----------------

.. py:function:: get_bright_stars(mag_limit=7.0, cache_mag_limit=None, *, refresh=False)

   Return bright stars from the Hipparcos catalog suitable for use with
   :py:class:`BrightStarConstraint` and :py:meth:`Constraint.bright_star`.

   Stars brighter than *mag_limit* (Johnson V magnitude) are returned as
   ``(ra_deg, dec_deg)`` pairs in ICRS / J2000 coordinates.  The catalog is
   downloaded from `VizieR <https://vizier.cds.unistra.fr>`_ on the first call
   and cached to disk; subsequent calls with a compatible magnitude limit are
   served from cache with no network access.

   **Cache reuse:** a cache file covers all stars up to a given magnitude limit.
   Requesting a tighter limit from an existing broader cache never triggers a
   re-download.  Use ``cache_mag_limit`` to pre-download a wider dataset:

   .. code-block:: python

      from rust_ephem import get_bright_stars

      # Download stars brighter than V = 8 once, return the V < 6 subset
      stars = get_bright_stars(mag_limit=6.0, cache_mag_limit=8.0)

      # Future calls for any limit ≤ 8 reuse the cached file instantly
      stars_7 = get_bright_stars(mag_limit=7.0)   # no network call

   :param float mag_limit: Return stars brighter than this V magnitude
       (lower value = brighter).  Default ``7.0`` yields roughly 4 000 stars.
   :param float cache_mag_limit: Magnitude limit used when writing the on-disk
       cache.  Defaults to *mag_limit*.  Must be ≥ *mag_limit*.
   :param bool refresh: If ``True``, ignore any existing cache and re-download
       from VizieR.  Default ``False``.
   :returns: List of ``(ra_deg, dec_deg)`` tuples for stars brighter than
       *mag_limit*.
   :raises ImportError: If *astroquery* is not installed.
   :raises ValueError: If *cache_mag_limit* < *mag_limit*, or VizieR returns no rows.

   **Cache location:** ``{rust_ephem.get_cache_dir()}/hipparcos_vmag_<limit>.npy``

   **Requires:** ``astroquery`` (``pip install astroquery``)

   .. code-block:: python

      import rust_ephem as re
      from rust_ephem import get_bright_stars, Constraint

      # Typical workflow
      stars = get_bright_stars(mag_limit=7.0)
      c = Constraint.bright_star(stars=stars, fov_radius=0.5)
      result = c.evaluate(ephem, target_ra, target_dec)
      print(f"All satisfied: {result.all_satisfied}")


AndConstraint
^^^^^^^^^^^^^

Logical AND combination - satisfied only if ALL sub-constraints are satisfied.

.. py:class:: AndConstraint(constraints)

   :param list constraints: List of ConstraintConfig objects to combine (minimum 1)

   **Attributes:**

   - ``type``: Always ``"and"`` (Literal)
   - ``constraints``: List of constraints to AND together

   **Example:**

   .. code-block:: python

      from rust_ephem.constraints import AndConstraint, SunConstraint, MoonConstraint

      combined = AndConstraint(constraints=[
          SunConstraint(min_angle=45.0),
          MoonConstraint(min_angle=10.0),
      ])

OrConstraint
^^^^^^^^^^^^

Logical OR combination - satisfied if ANY sub-constraint is satisfied.

.. py:class:: OrConstraint(constraints)

   :param list constraints: List of ConstraintConfig objects to combine (minimum 1)

   **Attributes:**

   - ``type``: Always ``"or"`` (Literal)
   - ``constraints``: List of constraints to OR together

   **Example:**

   .. code-block:: python

      from rust_ephem.constraints import OrConstraint, EclipseConstraint, EarthLimbConstraint

      either = OrConstraint(constraints=[
          EclipseConstraint(),
          EarthLimbConstraint(min_angle=20.0),
      ])

XorConstraint
^^^^^^^^^^^^^

Logical XOR combination - violated when EXACTLY ONE sub-constraint is violated.

.. py:class:: XorConstraint(constraints)

   :param list constraints: List of ConstraintConfig objects (minimum 2)

   **Violation Semantics:**

   - XOR is **violated** when exactly one sub-constraint is violated
   - XOR is **satisfied** when zero or more than one sub-constraints are violated

   **Attributes:**

   - ``type``: Always ``"xor"`` (Literal)
   - ``constraints``: List of constraints (minimum 2) evaluated with XOR semantics

   **Example:**

   .. code-block:: python

      from rust_ephem.constraints import XorConstraint, SunConstraint, MoonConstraint

      exclusive = XorConstraint(constraints=[
          SunConstraint(min_angle=45.0),
          MoonConstraint(min_angle=30.0),
      ])

NotConstraint
^^^^^^^^^^^^^

Logical NOT - inverts a constraint (satisfied when inner constraint is violated).

.. py:class:: NotConstraint(constraint)

   :param constraint: ConstraintConfig object to negate

   **Attributes:**

   - ``type``: Always ``"not"`` (Literal)
   - ``constraint``: Constraint to negate

   **Example:**

   .. code-block:: python

      from rust_ephem.constraints import NotConstraint, EclipseConstraint

      # Satisfied when NOT in eclipse
      not_eclipse = NotConstraint(constraint=EclipseConstraint())


Operator Overloading
--------------------

All Pydantic constraint models support Python bitwise operators for intuitive
composition:

.. list-table:: Constraint Operators
   :header-rows: 1
   :widths: 20 30 50

   * - Operator
     - Equivalent
     - Description
   * - ``a & b``
     - ``AndConstraint([a, b])``
     - Logical AND: both must be satisfied
   * - ``a | b``
     - ``OrConstraint([a, b])``
     - Logical OR: at least one must be satisfied
   * - ``a ^ b``
     - ``XorConstraint([a, b])``
     - Logical XOR: violated when exactly one is violated
   * - ``~a``
     - ``NotConstraint(a)``
     - Logical NOT: inverts the constraint

**Example:**

.. code-block:: python

   from rust_ephem.constraints import (
       SunConstraint, MoonConstraint, EclipseConstraint, EarthLimbConstraint
   )

   # Build complex constraint with operators
   constraint = (
       SunConstraint(min_angle=45.0) |
       MoonConstraint(min_angle=10.0) |
       ~EclipseConstraint(umbra_only=True)
   )

   # Equivalent to:
   # AndConstraint(constraints=[
   #     SunConstraint(min_angle=45.0),
   #     MoonConstraint(min_angle=10.0),
   #     NotConstraint(constraint=EclipseConstraint(umbra_only=True))
   # ])

   # Chain multiple operators
   complex_constraint = (
       (SunConstraint(min_angle=45.0) | MoonConstraint(min_angle=10.0)) |
       EarthLimbConstraint(min_angle=28.0)
   )


Common Methods (RustConstraintMixin)
------------------------------------

All Pydantic constraint models inherit these methods:

.. py:method:: evaluate(ephemeris, target_ra, target_dec, times=None, indices=None, target_roll=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=False)

   Evaluate the constraint using the Rust backend.

   This method lazily creates the corresponding Rust constraint object on first use.

   :param ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, OEMEphemeris, FileEphemeris, or ParquetEphemeris
   :param float target_ra: Target right ascension in degrees (ICRS/J2000)
   :param float target_dec: Target declination in degrees (ICRS/J2000)
   :param times: Optional specific time(s) to evaluate
   :param indices: Optional specific time index/indices to evaluate
   :param target_roll: :ref:`spacecraft-roll` in degrees. When ``None`` (default) and the
      constraint is roll-dependent, sweeps
      ``n_roll_samples`` roll angles and marks a timestamp as violated
      only when **every** roll is blocked (no valid spacecraft orientation exists).
      Pass an explicit float to evaluate at a fixed roll.
   :type target_roll: float or None
   :param int n_roll_samples: Number of roll angles to sweep when ``target_roll`` is ``None``
      and the constraint is roll-dependent.  Default
      :data:`~rust_ephem.constraints.DEFAULT_N_ROLL_SAMPLES` (360 ≈ 1° resolution).
      Ignored when ``target_roll`` is given or the constraint is roll-independent.
   :returns: ConstraintResult containing violation windows and computed
      :ref:`constraint_values <constraint-values>`
   :rtype: ConstraintResult

.. py:method:: evaluate_batch(ephemeris, target_ras, target_decs, times=None, indices=None, target_rolls=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=False)

   Evaluate the constraint for multiple targets and return one ``ConstraintResult`` per target.

   This is the **recommended high-level API** for batch constraint evaluation. Supports per-target
   roll angles and automatic roll-sweeping for roll-dependent constraints.

   :param ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, OEMEphemeris, FileEphemeris, or ParquetEphemeris
   :param list target_ras: List of target right ascensions in degrees (ICRS/J2000)
   :param list target_decs: List of target declinations in degrees (ICRS/J2000)
   :param times: Optional specific time(s) to evaluate
   :param indices: Optional specific time index/indices to evaluate
   :param target_rolls: Optional per-target spacecraft roll angles in degrees. List of length
      equal to ``target_ras``. Each entry may be ``None`` to auto-sweep that target's roll.
      When ``None`` for a target and the constraint is roll-dependent, sweeps ``n_roll_samples``
      roll angles and marks violated only if **all** rolls are blocked.
   :type target_rolls: list[float | None] or None
   :param int n_roll_samples: Number of roll angles to sweep when a target has ``target_roll=None``
      and the constraint is roll-dependent. Default
      :data:`~rust_ephem.constraints.DEFAULT_N_ROLL_SAMPLES` (360 ≈ 1° resolution).
   :returns: List of ``ConstraintResult`` objects, one per input target, each with
      its own computed :ref:`constraint_values <constraint-values>`
   :rtype: list[ConstraintResult]

.. py:method:: in_constraint_batch(ephemeris, target_ras, target_decs, times=None, indices=None, target_rolls=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=False)

   Check if targets are in-constraint for multiple RA/Dec positions (vectorized).

   Supports per-target roll angles and automatic roll-sweeping for roll-dependent constraints.

   :param ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, OEMEphemeris, FileEphemeris, or ParquetEphemeris
   :param list target_ras: List of target right ascensions in degrees
   :param list target_decs: List of target declinations in degrees
   :param times: Optional specific time(s) to evaluate
   :param indices: Optional specific time index/indices to evaluate
   :param target_rolls: Optional per-target spacecraft roll angles in degrees. List of length
      equal to ``target_ras``. Each entry may be ``None`` to auto-sweep that target's roll.
      When ``None`` for a target and the constraint is roll-dependent, sweeps ``n_roll_samples``
      roll angles and returns ``True`` only when **all** rolls are blocked.
   :type target_rolls: list[float | None] or None
   :param int n_roll_samples: Number of roll angles to sweep when a target has ``target_roll=None``
      and the constraint is roll-dependent. Default
      :data:`~rust_ephem.constraints.DEFAULT_N_ROLL_SAMPLES`. Ignored when all ``target_rolls`` are
      fixed floats or the constraint is roll-independent.
   :returns: 2D numpy array of shape (n_targets, n_times) with boolean violation status
   :rtype: numpy.ndarray

   **Example:**

   .. code-block:: python

      # Evaluate multiple targets, some with fixed rolls, some with auto-sweep
      violations = constraint.in_constraint_batch(
          ephem,
          target_ras=[0.0, 90.0, 180.0],
          target_decs=[0.0, 45.0, -30.0],
          target_rolls=[0.0, None, 90.0]  # First: fixed 0°, Second: sweep all, Third: fixed 90°
      )
      print(violations.shape)  # (3, n_times)

.. py:method:: violated_count(ephemeris, target_ras, target_decs, times=None, indices=None, target_rolls=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=False, fraction=False)

   Count the times at which each target is in-constraint: the row sums of
   :py:meth:`in_constraint_batch` for the same arguments. The
   ``(n_targets, n_times)`` mask is not built; targets are evaluated a block at
   a time and only each one's count is kept, so memory does not grow with the
   number of targets.

   :param fraction: Return the violated fraction of the times instead of the
      count. The visible fraction is one minus it.
   :type fraction: bool
   :returns: int64 array of shape ``(n_targets,)``, or a float array with
      ``fraction=True``
   :rtype: numpy.ndarray

   .. code-block:: python

      visible = 1.0 - constraint.violated_count(ephem, ras, decs, fraction=True)

.. py:method:: visibility_windows(ephemeris, target_ras, target_decs, times=None, indices=None, target_rolls=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=False)

   Find the visibility windows of each target: the runs of consecutive
   evaluated times at which it is not in-constraint, which are the runs of
   ``False`` in its row of :py:meth:`in_constraint_batch`. The mask is not
   built.

   :returns: One int64 array per target, of shape ``(n_windows, 2)``: the index
      of the first and of the last time of each window, both inclusive, into
      the evaluated times. A target that is never visible has shape ``(0, 2)``.
   :rtype: list[numpy.ndarray]

   .. code-block:: python

      windows = constraint.visibility_windows(ephem, ras, decs, times=times)
      starts, ends = times[windows[0][:, 0]], times[windows[0][:, 1]]

.. py:method:: in_constraint_elementwise(ephemeris, target_ras, target_decs, times=None, target_rolls=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=False, roll_offsets=None)

   Paired evaluation: element ``i`` is ``(target_ras[i], target_decs[i])`` at ``times[i]``.
   Equal to the diagonal of :py:meth:`in_constraint_batch` (same roll semantics and
   polarity), at O(N) cost. ``times`` may be a list of datetimes or a ``datetime64``
   array; see :py:meth:`Constraint.in_constraint_elementwise` for the time rules.

   :param roll_offsets: Per-element spacecraft roll in degrees from the nominal
      roll of that element, in place of ``target_rolls`` (the two cannot be
      combined). The nominal roll turns body +Y toward the Sun (the
      solar-optimal roll of a +Y panel) for the element's own target and time.
      Element ``i`` is evaluated at ``nominal_i + roll_offsets[i]`` as if that
      roll had been passed in ``target_rolls``, so one call replaces a call to
      read the nominal roll and a second to apply the offset. ``None`` entries
      are elements without a roll. For a ``StrayLightConstraint`` an entry
      takes the place of ``roll_offset_deg`` for its element. This zero is
      not that of ``boresight_offset(roll_reference="sun")``, which turns +Z
      toward the Sun: the two differ by 90 degrees.
   :type roll_offsets: list[float | None] or None
   :returns: 1D numpy boolean array of shape (N,), ``True`` where violated
   :rtype: numpy.ndarray

.. py:method:: evaluate_grid(ephemeris, target_ras, target_decs, times=None, indices=None, target_rolls=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=False)

   Evaluate every target at every time and return the grid as arrays.

   Same arguments, time handling, roll semantics, ``apparent`` option and
   polarity as ``evaluate_batch``, without building one result per target: the
   mask, the named values and the per-rule masks come back as
   ``(n_targets, n_times)`` arrays. Use it when the values of the whole grid are
   wanted; ``in_constraint_batch`` for the mask alone; ``evaluate_batch`` when
   every target's violation windows are.

   :param target_rolls: Per-target spacecraft roll in degrees; ``None`` entries
      (or ``target_rolls=None``) sweep ``n_roll_samples`` rolls for
      roll-dependent constraints
   :type target_rolls: list[float | None] or None
   :returns: The grid: ``constraint_array`` (equal to ``in_constraint_batch``),
      ``constraint_values``, ``component_violated`` and the rest
   :rtype: GridResult

   .. code-block:: python

      grid = constraint.evaluate_grid(ephem, ras, decs, times=times, apparent=True)
      grid.constraint_array                          # (n_targets, n_times) bool
      grid.constraint_values["sun.sun_angle_deg"]    # (n_targets, n_times) float
      grid.component_violated["earth_limb"]          # which rule blocks each cell
      grid.target(3).visibility                      # windows of one target, on demand

.. py:method:: evaluate_elementwise(ephemeris, target_ras, target_decs, times=None, target_rolls=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=False, roll_offsets=None)

   Like :py:meth:`in_constraint_elementwise`, returning an ``ElementwiseResult`` whose
   ``constraint_values`` match the corresponding :py:meth:`evaluate_batch` entries.

   :rtype: ElementwiseResult

   .. code-block:: python

      # Each row 15 degrees from its own nominal roll, in one call.
      rows = constraint.evaluate_elementwise(
          ephem, ras, decs, times=times, roll_offsets=[15.0] * len(ras)
      )
      rows.first_violated          # "sun", "earth_limb", ... or "" per row

**Times.** The evaluation methods (``in_constraint``, ``evaluate``, the batch,
grid and elementwise methods) and the ephemeris ``*_pv_at`` and
``get_body_pv`` methods accept, as ``time`` or ``times``, a ``datetime``, a
list of them, a NumPy ``datetime64`` array (read as UTC) or an astropy
``Time``. A ``Time`` in any scale is converted to UTC and rounded to the
microsecond, so one built from an MJD or by adding seconds still lands on the
ephemeris rows it was meant to. A masked entry of a ``Time`` raises
``ValueError``, as a ``NaT`` does. ``route_around`` and ``Ephemeris.index``
take a ``datetime`` only.

.. py:method:: in_constraint(time, ephemeris, target_ra, target_dec, target_roll=None, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, apparent=False)

   Check if target violates the constraint at given time(s).

   :param time: The time(s) to check (must exist in ephemeris). Can be a single datetime,
                list of datetimes, or numpy array of datetimes.
   :type time: datetime or list[datetime] or numpy.ndarray
   :param ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, OEMEphemeris, FileEphemeris, or ParquetEphemeris
   :param float target_ra: Target right ascension in degrees
   :param float target_dec: Target declination in degrees
   :param target_roll: :ref:`spacecraft-roll` in degrees. When ``None`` (default) and the
      constraint is roll-dependent, sweeps
      ``n_roll_samples`` roll angles and returns ``True`` only when
      **every** roll is blocked (no valid spacecraft orientation exists).  Pass an
      explicit float to evaluate at a fixed roll.
   :type target_roll: float or None
   :param int n_roll_samples: Number of roll angles to sweep when ``target_roll`` is ``None``
      and the constraint is roll-dependent.  Default
      :data:`~rust_ephem.constraints.DEFAULT_N_ROLL_SAMPLES`.  Ignored when ``target_roll``
      is given or the constraint is roll-independent.
   :returns: True if constraint is satisfied at the given time(s). Returns a single bool
             for a single time, or a list of bools for multiple times.
   :rtype: bool or list[bool]

.. py:method:: roll_range(time, ephemeris, target_ra, target_dec, n_roll_samples=360)

   Return contiguous roll-angle intervals where the constraint is satisfied (target visible).

   Sweeps ``n_roll_samples`` uniformly-spaced spacecraft roll angles over [0°, 360°),
   identifies those where the constraint is ``False`` (not violated), and collapses
   adjacent valid samples into ``(min_deg, max_deg)`` intervals.

   The swept angles, and the returned interval bounds, are always expressed in the
   fixed physical CCW-positive spacecraft convention (the one ``roll_clockwise=False``
   uses on a :py:meth:`boresight_offset` node) — independent of any ``roll_clockwise``
   setting configured on boresight nodes in this constraint. A node's own
   ``roll_clockwise`` only affects how its fixed instrument mounting angle combines
   with the swept spacecraft roll; it does not change the convention of the roll
   values returned here.

   :param time: A single datetime to evaluate (must exist in ephemeris).
   :type time: datetime
   :param ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, OEMEphemeris, FileEphemeris, or ParquetEphemeris
   :param float target_ra: Target right ascension in degrees (ICRS/J2000)
   :param float target_dec: Target declination in degrees (ICRS/J2000)
   :param int n_roll_samples: Number of uniformly-spaced roll angles to test over [0°, 360°).
      Default 360 (1° resolution).
   :returns: List of ``(min_deg, max_deg)`` tuples, one per contiguous valid interval.
      Empty list if no roll is valid.
   :rtype: list[tuple[float, float]]

.. py:method:: instantaneous_field_of_regard(ephemeris, time=None, index=None, n_points=DEFAULT_N_POINTS, n_roll_samples=DEFAULT_N_ROLL_SAMPLES, target_roll=None, apparent=False)

   Compute instantaneous field of regard in steradians.

   Field of regard is the visible solid angle at a single timestamp, where visibility
   is defined by the constraint not being violated (``False``).

   When ``target_roll`` is not specified (the default), boresight-offset constraints with
   non-zero pitch/yaw sweep ``n_roll_samples`` spacecraft roll angles uniformly over
   [0°, 360°) and count a sky direction as accessible if *any* roll satisfies the inner
   constraint.  This gives the maximum accessible sky over all possible spacecraft
   orientations.  Pass ``target_roll`` to evaluate at a specific spacecraft roll angle.

   :param ephemeris: One of TLEEphemeris, SPICEEphemeris, GroundEphemeris, OEMEphemeris, FileEphemeris, or ParquetEphemeris
   :param time: Specific datetime to evaluate (must exist in ephemeris)
   :type time: datetime or None
   :param index: Specific time index to evaluate
   :type index: int or None
   :param int n_points: Number of Fibonacci-sphere sky samples. Higher values improve
      accuracy at the cost of speed. Default :data:`~rust_ephem.constraints.DEFAULT_N_POINTS`.
   :param int n_roll_samples: Number of spacecraft roll angles to sweep when ``target_roll``
      is not specified (uniformly spaced over [0°, 360°)). Ignored when ``target_roll`` is
      given or the constraint is roll-independent. Default
      :data:`~rust_ephem.constraints.DEFAULT_N_ROLL_SAMPLES` (360 ≈ 1° resolution).
      Can be reduced (e.g., 72 for 5° resolution) for faster evaluation.
   :param float target_roll: Spacecraft roll angle about +X (degrees).  When ``None``
      (default), sweeps all roll angles for boresight-offset FoR.
   :returns: Visible solid angle in steradians, range ``[0, 4π]``
   :rtype: float
   :raises ValueError: If exactly one of ``time`` or ``index`` is not provided

.. py:method:: boresight_offset(roll_deg=0.0, roll_clockwise=False, roll_reference="north", pitch_deg=0.0, yaw_deg=0.0, twist_deg=0.0)

   Wrap this constraint with a fixed boresight Euler-angle offset.

   ``roll_deg`` is the fixed mechanical roll of the instrument relative to the spacecraft
   coordinate frame.  It defaults to ``0.0`` (instrument aligned with spacecraft).
   Spacecraft roll at observation time is applied separately via ``target_roll`` on the
   evaluation methods.

   The mounting roll rotates the frame about the original +X. Yaw then turns
   +X toward +Y about +Z, and pitch turns +X toward −Z about the yawed +Y.
   The wrapped constraint receives the new pointing and the angle of its
   +Y axis from local east toward north, plus ``twist_deg``. With no pitch or
   yaw, the mounting roll still rotates the instrument axes. Nested offsets
   are relative to the frame produced by their parent.

   For example, ``rule.boresight_offset(yaw_deg=4, twist_deg=20)`` points
   4° toward +Y and adds 20° of roll around that new line of sight.

   :param float roll_deg: Fixed instrument roll offset about boresight +X in degrees,
      relative to the spacecraft's nominal roll frame.  Default ``0.0``.
   :param bool roll_clockwise: If True, positive roll is clockwise looking along +X.
   :param str roll_reference: Roll-zero reference axis. Default is ``"north"`` for celestial-north-projected +Z zero-roll. Use ``"sun"`` for Sun-projected +Z zero-roll.
      The nominal roll of ``roll_offsets`` and of ``StrayLightConstraint`` turns +Y toward
      the Sun instead, 90 degrees from the ``"sun"`` zero here.
   :param float pitch_deg: Fixed boresight pitch offset about +Y in degrees
   :param float yaw_deg: Fixed boresight yaw offset about +Z in degrees
   :param float twist_deg: Additional roll about the offset boresight in degrees.
      Defaults to zero. Positive angles turn instrument +Y toward +Z regardless
      of ``roll_clockwise``. This leaves the offset direction unchanged.
   :returns: BoresightOffsetConstraint wrapping this constraint
   :rtype: BoresightOffsetConstraint

.. py:method:: and_(other)

   Combine this constraint with another using logical AND.

   :param other: Another ConstraintConfig
   :returns: AndConstraint combining both
   :rtype: AndConstraint

.. py:method:: or_(other)

   Combine this constraint with another using logical OR.

   :param other: Another ConstraintConfig
   :returns: OrConstraint combining both
   :rtype: OrConstraint

.. py:method:: xor_(other)

   Combine this constraint with another using logical XOR.

   :param other: Another ConstraintConfig
   :returns: XorConstraint combining both
   :rtype: XorConstraint

.. py:method:: not_()

   Negate this constraint using logical NOT.

   :returns: NotConstraint negating this constraint
   :rtype: NotConstraint


Result Classes
--------------

RouteResult
^^^^^^^^^^^

.. py:class:: RouteResult

   Read-only result of ``Constraint.route_around`` and
   ``RustConstraintMixin.route_around``. See :doc:`planning_constraints` for the
   search modes and sampled-clearance limitations.

   - ``violated`` (bool): Whether the direct arc has a blocked sample.
   - ``first_violation`` (float | None): First blocked arc fraction.
   - ``waypoint`` (tuple[float, float] | None): Validated ICRS RA/Dec in degrees.
   - ``detour_deg`` (float | None): Total length of the two validated legs.

GridResult
^^^^^^^^^^

.. py:class:: GridResult

   Result of ``evaluate_grid()``: every target at every time, as
   ``(n_targets, n_times)`` arrays. The grid arrays (``constraint_array``,
   ``visibility_flags`` and those in ``constraint_values`` and
   ``component_violated``) and ``timestamp`` are built on first access, shared
   by later ones, and read-only. ``ras`` and ``decs`` are new copies on each
   access. The two dicts are new on each access, over the same arrays.

   **Attributes:**

   - ``shape`` (tuple[int, int]): ``(n_targets, n_times)``
   - ``constraint_array`` (numpy.ndarray of bool): True where the constraint is
     violated; equal to ``in_constraint_batch()``
   - ``visibility_flags`` (numpy.ndarray of bool): its inverse
   - ``constraint_values`` (dict[str, numpy.ndarray]): the named continuous
     values, with the keys ``evaluate_batch()`` reports
   - ``component_violated`` (dict[str, numpy.ndarray of bool]): per-rule
     violation masks keyed by cause tag (``sun``, ``not.moon``, ...)
   - ``component_order`` (list[str]): the cause tags in the order the rules
     were written; a repeated rule is numbered as it is met (``sun``,
     ``sun_2``)
   - ``first_violated`` (numpy.ndarray of str): for each cell, the first rule
     in ``component_order`` that is violated where the constraint is; an empty
     string where the constraint is satisfied, or where it is violated with no
     rule flagged (a negated rule that is itself satisfied). Also on
     ``ElementwiseResult``, per row.
   - ``cause_value_keys`` (dict[str, list[str]]): cause tag to value key(s)
   - ``constraint_name`` (str): the constraint at the roll the targets were
     evaluated at. A roll-dependent constraint states its roll in its name, so
     when ``target_rolls`` holds different rolls no one name fits: this is
     then the name of the constraint as defined, and
     ``target(i).constraint_name`` is that of each target
   - ``timestamp`` (numpy.ndarray of datetime): the ``n_times`` evaluated times
   - ``ras``, ``decs`` (numpy.ndarray): the ``n_targets`` target coordinates

   .. py:method:: target(index)

      The result of one target, with its violation and visibility windows,
      built on demand from row ``index``. Its name and violation descriptions
      carry the roll that target was evaluated at, as ``evaluate_batch()``
      reports them.

      :rtype: ConstraintResult

ConstraintResult
^^^^^^^^^^^^^^^^

Result of constraint evaluation containing all violation information.

.. py:class:: ConstraintResult

   **Attributes:**

   - ``violations`` (list[ConstraintViolation]): List of violation time windows
   - ``all_satisfied`` (bool): True if constraint was satisfied for entire time range
   - ``constraint_name`` (str): Name/description of the constraint
   - ``timestamps`` (numpy.ndarray | list[datetime]): Evaluation times (cached, lazy)
   - ``constraint_array`` (list[bool]): Boolean array where True = violated (cached, lazy)
   - ``constraint_values`` (dict[str, numpy.ndarray]): Named continuous values computed
     during evaluation (e.g. ``sun_angle_deg``), one read-only float array per
     key, aligned with ``timestamps``; built on first access and shared by later
     ones. See :ref:`constraint-values` below.
   - ``cause_value_keys`` (dict[str, list[str]]): Map from a ``start_cause``/
     ``end_cause`` tag to the ``constraint_values`` key(s) it corresponds to. See
     :ref:`visibility-window-cause` below.
   - ``visibility`` (list[VisibilityWindow]): Contiguous windows when target is visible

   **Methods:**

   .. py:method:: total_violation_duration()

      Get the total duration of violations in seconds.

      :returns: Total violation duration in seconds
      :rtype: float

   .. py:method:: in_constraint(time)

      Check if the target is in-constraint at a given time.

      :param datetime time: A datetime object (must exist in evaluated timestamps)
      :returns: True if constraint is violated at the given time
      :rtype: bool
      :raises ValueError: If time is not in the evaluated timestamps

   **Example:**

   .. code-block:: python

      result = constraint.evaluate(ephem, 83.63, 22.01)

      print(f"Constraint: {result.constraint_name}")
      print(f"All satisfied: {result.all_satisfied}")
      print(f"Total violation duration: {result.total_violation_duration()} seconds")

      # Access visibility windows
        for window in result.visibility:
           print(f"Visible: {window.start_time} to {window.end_time}")

        # Efficient iteration using cached arrays
        for time, violated in zip(result.timestamps, result.constraint_array):
           if not violated:
              print(f"Target visible at {time}")

      # Inspect the underlying continuous value(s) the constraint thresholds
      print(result.constraint_values["sun_angle_deg"][:5])

.. _constraint-values:

Constraint Values
^^^^^^^^^^^^^^^^^

Most constraints compute a continuous quantity (an angle, an airmass, an
illumination fraction, ...) and then threshold it against a configured limit to
decide violation. ``result.constraint_values`` exposes that underlying number
under an obvious key name, so you can inspect *why* a constraint was violated
(or how close it came to being violated) without re-deriving the geometry
yourself.

``constraint_values`` is a ``dict[str, numpy.ndarray]``: one read-only float
array per named quantity, aligned index-for-index with ``result.timestamps``.
The arrays are not lists: use ``array.tolist()`` where a list is needed, for
example ``json.dumps({k: v.tolist() for k, v in result.constraint_values.items()})``,
and ``array.copy()`` to modify one. The result of
:py:meth:`evaluate_moving_body` is a pydantic model of plain lists, and its
``constraint_values`` are still ``list[float]``.
For a whole grid of targets and times, :py:meth:`evaluate_grid` returns the
same quantities as ``(n_targets, n_times)`` arrays in one call. It is populated
by :py:meth:`evaluate`, :py:meth:`evaluate_batch`, and
:py:meth:`evaluate_moving_body` - **not** by :py:meth:`in_constraint_batch` or
:py:meth:`in_constraint`, which stay on the fast boolean-only path.

**Key names by constraint type:**

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Constraint
     - Key(s)
     - Notes
   * - ``SunConstraint``
     - ``sun_angle_deg``
     -
   * - ``MoonConstraint``
     - ``moon_angle_deg``, ``moon_limb_angle_deg``
     - ``moon_angle_deg`` is measured from the Moon's centre;
       ``moon_limb_angle_deg`` (``from_limb=True`` only) is measured from its limb
   * - ``MoonLimbConstraint``
     - ``moon_angle_deg``, ``moon_limb_angle_deg``
     - Same as ``MoonConstraint(from_limb=True)``
   * - ``BodyConstraint``
     - ``body_angle_deg``
     - Circle mode only (``min_angle``); omitted in ``fov_polygon`` mode
   * - ``EclipseConstraint``
     - ``eclipse_depth_frac``
     - 0 = fully sunlit, 1 = shadow-axis center, smooth through the
       umbra/penumbra boundary
   * - ``AirmassConstraint``
     - ``airmass``
     -
   * - ``AltAzConstraint``
     - ``altitude_deg``, ``azimuth_deg``
     -
   * - ``DaytimeConstraint``
     - ``sun_altitude_deg``
     -
   * - ``SiteConditionsConstraint``
     - ``seeing_arcsec``, ``transparency_rank``, ``pwv_mm``,
       ``site_conditions_bypassed``
     - A quantity with no limit is NaN where no valid sample provides it.
       Evaluating a time where a limit has no valid sample raises
   * - ``LSTConstraint``
     - ``lst_hours``
     - Local apparent sidereal time in hours, in [0, 24)
   * - ``MoonAltitudeConstraint``
     - ``moon_altitude_deg``
     -
   * - ``MoonPhaseConstraint``
     - ``moon_illumination_frac``, ``moon_distance_deg``
     -
   * - ``OrbitPoleConstraint``
     - ``orbit_pole_angle_deg``
     - Angle to the nearer of the north/south orbital pole
   * - ``OrbitRamConstraint``
     - ``orbit_ram_angle_deg``
     -
   * - ``SkyBackgroundConstraint``
     - ``sky_mag_arcsec2``, ``sky_brightness``, ``zodi_brightness``,
       ``sky_zodi_ratio``, ``sky_background_bypassed``
     - A value that no limit needs is NaN where no valid sample provides it.
       Evaluating where a limit has no usable sample raises
   * - ``EarthLimbConstraint``
     - ``earth_limb_angle_deg``
     - Measured from the Earth's limb (angle from the centre minus the apparent
       radius, ``earth_radius_deg``, plus horizon dip/refraction when enabled),
       so the target is violated when it is below ``min_angle`` or above ``max_angle``
   * - ``BrightStarConstraint``
     - ``nearest_bright_star_angle_deg``
     - Circle mode only (``fov_radius``); omitted in ``fov_polygon`` mode
   * - ``StrayLightConstraint``
     - ``stray_light_ratio``, ``sun_stray_light_ratio``,
       ``earth_stray_light_ratio``, ``moon_stray_light_ratio``,
       ``zodi_v_mag_arcsec2``, and the model's intermediates for the pointing
       and each body (see ``StrayLightConstraint``)
     - Scattered light over zodi, in total and per body; NaN where the model
       has no prediction (which also counts as violated)
   * - ``SolarRollConstraint``
     - ``solar_optimal_roll_deg``
     - The computed optimal roll itself: meaningful whether ``roll_deg`` is
       fixed or swept
   * - ``SAAConstraint``
     - *(none)*
     - Pure polygon membership has no natural scalar to report

**Combinators namespace child keys.** ``AndConstraint``, ``OrConstraint``,
``XorConstraint``, and ``AtLeastConstraint`` merge every child's
``constraint_values`` under a short prefix derived from the child's
constraint type, so composite constraints don't lose per-child detail or
silently collide on identical key names:

.. code-block:: python

   from rust_ephem.constraints import SunConstraint, MoonConstraint

   combined = SunConstraint(min_angle=45.0) & MoonConstraint(min_angle=10.0)
   result = combined.evaluate(ephem, target_ra=83.63, target_dec=22.01)

   print(sorted(result.constraint_values.keys()))
   # ['moon.moon_angle_deg', 'sun.sun_angle_deg']

If two children share the same type (e.g. ``AND`` of two ``BodyConstraint``
instances for different bodies), the second and later occurrences get a
numeric suffix: ``body.body_angle_deg``, ``body_2.body_angle_deg``, ....
``NotConstraint`` has a single child and passes its values straight through
unprefixed; ``.boresight_offset(...)`` also has a single child and reports
that child's values evaluated at the rotated direction, unprefixed.

**Roll-swept evaluation.** When ``target_roll=None`` and the constraint is
roll-dependent, ``evaluate()``/``evaluate_batch()`` sweep spacecraft roll
internally to decide violation, but ``constraint_values`` is always sourced
from the roll = 0° evaluation - the geometric value itself doesn't depend on
which discrete roll was swept for violation determination.

.. _apparent-angles:

Geometric and Apparent Angles
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

By default a constraint measures the angle between the catalogue (ICRS)
direction of the target and the geometric direction of the body at the
evaluation time. Neither is the direction the light arrives from, so the
angle differs from the one a moving observer sees by the difference of the
two aberrations: up to about 41 arcseconds for a body and target on opposite
sides of the observer's direction of motion.

Every evaluation method accepts ``apparent=True`` to measure the angle as the
observer sees it: ``evaluate()``, ``evaluate_batch()``, ``evaluate_grid()``, ``in_constraint()``,
``in_constraint_batch()``, ``in_constraint_elementwise()``,
``evaluate_elementwise()``, ``evaluate_moving_body()``,
``instantaneous_field_of_regard()`` and ``route_around()``:

.. code-block:: python

    rust_ephem.ensure_planetary_ephemeris()
    result = (sun | moon | earth_limb).evaluate_elementwise(
        ephem, ras, decs, times, apparent=True
    )
    result.constraint_values["sun.sun_angle_deg"]  # apparent angles

With this option:

* The Earth, Sun and Moon, and the body of a ``BodyConstraint``, are placed
  where their light arrives from: reception light time, solar light deflection,
  and aberration from the observer's barycentric velocity (the Earth's plus the
  observer's own). This is the correction of ``get_body(..., apparent=True)``;
  see :doc:`ephemeris_get_body`.
* Each target is corrected for solar light deflection and for the same
  aberration, at the time it is evaluated.

The resulting Sun, Moon and body centre angles agree with Astropy (target
and body both transformed to a ``GCRS`` frame at the observer's position and
velocity) to better than a milliarcsecond. A limb-based Moon rule measures the
limb from the Moon's apparent centre at its light-time distance.
The Earth's disk uses the geometric observer distance and the apparent centre
direction. Aberration of the disk itself is not included; the remaining limb
error can reach about 3.5 arcseconds in low Earth orbit.

The option needs a planetary SPICE kernel, as apparent ``get_body()`` does, and
raises ``ValueError`` without one. It applies at any time within the ephemeris
range: off-grid times interpolate the observer state first. ``ras`` and
``decs`` on the result stay the catalogue coordinates passed in.

Limits of the option:

* It costs little. The Sun, Moon and Earth-limb batch kernels correct the
  targets themselves, across the cores, so a grid of those rules takes about as
  long as the geometric one. On a one-year, 10-minute orbit,
  ``in_constraint_elementwise()`` on 10,000 rows takes about 5% longer, and
  ``evaluate()`` over all 52,561 samples takes 8 ms instead of 2 ms.
* A grid whose tree holds any other target-dependent rule (``BodyConstraint``,
  a boresight offset) or fixed rolls is evaluated one
  time column at a time, with the targets corrected per column. That is about
  as fast as the geometric grid for large target sets and slower for a few
  targets at many times.
* A mask grid (``in_constraint_batch``) whose tree holds a
  ``StrayLightConstraint`` is evaluated cell by cell across the cores instead,
  and takes as long as the geometric grid.
* The stars of a ``BrightStarConstraint`` are displaced by the same aberration
  and deflection as the target, so whether a star is in the field is decided
  from the catalogue positions of both, where the common displacement cancels.
  What is left out is its variation across the field: under 0.4 arcseconds per
  degree between star and boresight.
* ``instantaneous_field_of_regard(apparent=True)`` places the Earth, Sun and
  Moon where they are seen and reports the clear solid angle of that apparent
  sky. The area changes very little; the directions that make it up move with
  the bodies.
* ``route_around(apparent=True)`` routes in the apparent sky and returns the
  waypoint in catalogue (ICRS) coordinates, like its inputs.
* ``evaluate_moving_body(body=..., apparent=True)`` places the body where its
  light arrives from and returns those apparent ``ras`` / ``decs``. It needs
  the body in a SPICE kernel and cannot be combined with ``use_horizons``. A
  supplied ``target_ras`` / ``target_decs`` track is corrected for deflection
  and aberration only, so it should already allow for light time.
* ``roll_range()`` keeps the geometric convention.

.. _visibility-window-cause:

Visibility Window Causes
^^^^^^^^^^^^^^^^^^^^^^^^

Every ``VisibilityWindow`` in ``result.visibility`` carries ``start_cause`` and
``end_cause``: the tag(s) of the leaf constraint(s) whose own pass/fail state
flipped at that exact boundary sample. This answers "which constraint ended
to let the window start" and "which constraint started to end the window" for
composite constraints, without having to re-evaluate every child separately
and diff timestamps by hand.

.. code-block:: python

   from rust_ephem.constraints import SunConstraint, MoonConstraint

   combined = SunConstraint(min_angle=45.0) & MoonConstraint(min_angle=10.0)
   result = combined.evaluate(ephem, target_ra=83.63, target_dec=22.01)

   for window in result.visibility:
       print(window.start_time, window.start_cause, "->", window.end_time, window.end_cause)
       # e.g. 2024-01-01T03:12:00 ['moon'] -> 2024-01-01T05:47:00 ['sun']
       # means the moon constraint cleared to open this window, and the sun
       # constraint tripped to close it.

Cause tags look similar to ``constraint_values`` keys (``sun``, ``moon``,
``body``, ...) but use a **different namespacing convention** and are *not*
generally derivable from one another by string matching: cause tags are flat
and stable regardless of nesting depth (e.g. ``"not.sun"`` means the same
thing whether ``NotConstraint`` is evaluated standalone or nested three levels
deep inside an ``AND``), while ``constraint_values`` keys are hierarchical and
encode the full nesting path (e.g. ``"or.sun_2.sun_angle_deg"``). For a simple
combinator with no duplicate constraint types (like the ``sun & moon`` example
above) the two happen to share a readable prefix, but as soon as a constraint
type appears more than once in the tree - e.g. ``AND(sun(90), OR(sun(93),
sun(96)))`` - the flat, collision-numbered cause tag (``sun_2``) and the
hierarchical value key it actually corresponds to (``or.sun.sun_angle_deg``,
*not* ``or.sun_2.sun_angle_deg``) diverge.

Use ``result.cause_value_keys`` instead of guessing: it maps each cause tag
to the ``constraint_values`` key(s) it corresponds to, built by walking the
same child structure both namespaces are derived from, so the mapping stays
correct in exactly the ambiguous cases above:

.. code-block:: python

   print(result.cause_value_keys)
   # {'sun': ['sun.sun_angle_deg'], 'sun_2': ['or.sun.sun_angle_deg'],
   #  'sun_2_2': ['or.sun_2.sun_angle_deg']}

Unlike ``constraint_values``, cause tags (and ``cause_value_keys``) are
available even for constraints with no natural continuous scalar
(``SAAConstraint``, polygon-mode ``BodyConstraint``/``BrightStarConstraint``);
such a leaf's entry in ``cause_value_keys`` just maps to an empty list.

A field is ``None`` when there is no adjacent sample to compare against
(``start_cause`` is ``None`` for a window starting at the very first evaluated
time; ``end_cause`` is ``None`` for a window ending at the very last). If
multiple leaf constraints flip state on the exact same sample, both tags are
listed, sorted alphabetically. For ``NotConstraint``, the underlying leaf's
tag is prefixed with ``not.`` (e.g. ``not.earth_limb``) and left un-negated -
a cause reflects whether the wrapped condition itself (e.g. "too close to
sun") changed, not the NOT-negated combined value. The prefix exists so a
negated leaf's cause is never mistaken for its non-negated counterpart; it
applies whether ``NotConstraint`` is evaluated standalone or nested inside
another combinator.

**Free-roll (``target_roll=None``) evaluation.** When a constraint is
roll-dependent (a ``.boresight_offset(...)`` with non-zero pitch/yaw,
``SolarRollConstraint``, ...) and evaluated with ``target_roll=None``,
``evaluate()``/``evaluate_batch()`` sweep spacecraft roll to decide the
*result*: violated only if blocked at every tested roll (no valid orientation
exists). The sweep is *coordinated* - one candidate roll is applied to the
whole tree at once, with each boresight offset keeping its own ``roll_deg``
mounting angle, so several instruments stay in their fixed relative geometry
as the spacecraft rolls.

Cause attribution comes out of that same sweep. Each sample gets a **witness
roll**, and every leaf's cause state is read at that one shared orientation:

* the first swept roll at which the whole tree is satisfied, if one exists -
  so the leaf states describe an orientation the spacecraft could really fly;
  or
* when the sample is blocked at every roll, the roll leaving the fewest leaves
  violated - the closest the tree came to opening up. Ties go to the lowest
  roll angle, so the choice is deterministic.

This matters whenever more than one roll-dependent leaf is combined, because
the combined result is not decomposable into per-leaf answers: two leaves can
each have *some* clear roll without ever sharing the *same* one, so the
combined window can open or close while each leaf's own "am I blocked at every
roll?" answer is unchanged. Reading both leaves at a shared witness roll keeps
attribution in step with the coordinated result, so such a boundary is still
attributed rather than silently reported as ``None``.

The trade-off to be aware of: consecutive samples may have *different* witness
rolls. Each side of a boundary is a physically realisable orientation, but they
need not be the same one, so a window can open because the required attitude
moved rather than because a leaf changed at a fixed attitude. A single
roll-dependent leaf (alone, or combined only with roll-independent siblings)
has no such ambiguity - its witness-roll state coincides with "blocked at every
roll".

ConstraintViolation
^^^^^^^^^^^^^^^^^^^

Information about a specific constraint violation time window.

.. py:class:: ConstraintViolation

   **Attributes:**

   - ``start_time`` (datetime): Start time of violation window
   - ``end_time`` (datetime): End time of violation window
   - ``max_severity`` (float): Maximum severity of violation (0.0 = just violated, 1.0+ = severe)
   - ``description`` (str): Human-readable description of the violation

   **Example:**

   .. code-block:: python

      for violation in result.violations:
          print(f"Violation: {violation.start_time} to {violation.end_time}")
          print(f"  Severity: {violation.max_severity:.2f}")
          print(f"  Description: {violation.description}")

VisibilityWindow
^^^^^^^^^^^^^^^^

Time window when the observation target is not constrained (visible).

.. py:class:: VisibilityWindow

   **Attributes:**

   - ``start_time`` (datetime): Start time of visibility window
   - ``end_time`` (datetime): End time of visibility window
   - ``duration_seconds`` (float): Duration of the window in seconds (computed property)

   **Example:**

   .. code-block:: python

      for window in result.visibility:
          print(f"Window: {window.start_time} to {window.end_time}")
          print(f"  Duration: {window.duration_seconds / 3600:.2f} hours")


   Moving Target Visibility
   ^^^^^^^^^^^^^^^^^^^^^^^^

   Use ``Constraint.evaluate_moving_body()`` when RA/Dec change with time. Two modes:

   1. Provide aligned arrays: ``target_ras``, ``target_decs`` (same length as ephemeris timestamps).
   2. Provide a ``body`` name or NAIF ID; positions come from ``ephemeris.get_body``
      (default planetary kernel ``de440s.bsp``; override with ``spice_kernel``
      path or URL, downloads cached under ``~/.cache/rust_ephem``).

   JPL Horizons Support
   ~~~~~~~~~~~~~~~~~~~~

   When the SPICE kernel (e.g., ``de440s.bsp``) does not contain a body, you can automatically
   fall back to JPL Horizons to query its position and velocity. Set ``use_horizons=True``
   in ``get_body()`` or ``evaluate_moving_body()`` to enable this fallback:

   .. code-block:: python

      from rust_ephem import TLEEphemeris
      from rust_ephem.constraints import SunConstraint
      from datetime import datetime

      eph = TLEEphemeris(norad_id=28485, begin=datetime(2024, 6, 1), end=datetime(2024, 6, 2))
      constraint = SunConstraint(min_angle=45)

      # Query a minor planet (Ceres, NAIF ID 1) using JPL Horizons
      result = constraint.evaluate_moving_body(
         ephemeris=eph,
         body="1",  # Ceres
         use_horizons=True,  # Fall back to JPL Horizons if SPICE doesn't have it
      )

      print(result.all_satisfied)  # Overall constraint satisfaction
      print(len(result.visibility))  # Number of visibility windows

   **Notes:**

   - Horizons queries use the default time range from the ephemeris.
   - Positions are queried from NASA's JPL Horizons system via HTTP (requires internet).
   - Both ``get_body()`` and ``evaluate_moving_body()`` support the ``use_horizons`` parameter.
   - Without ``use_horizons=True``, bodies not in SPICE kernels will raise an error.

   Example (body lookup)
   ~~~~~~~~~~~~~~~~~~~~~

   .. code-block:: python

      from rust_ephem import TLEEphemeris
      from rust_ephem.constraints import SunConstraint
      from datetime import datetime, timedelta

      eph = TLEEphemeris(norad_id=28485, begin=datetime(2024, 6, 1), end=datetime(2024, 6, 2))
      constraint = SunConstraint(min_angle=45)

      result = constraint.evaluate_moving_body(
         ephemeris=eph,
         body="4",  # Mars (names like "Mars" also work)
      )

      print(result.constraint_array[0:5])              # per-sample satisfied flags
      print(len(result.visibility))                # merged visibility windows
      print(result.visibility)
      print(result.constraint_values["sun_angle_deg"][0:5])  # underlying angle per sample


   Example (explicit RA/Dec arrays)
   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

   .. code-block:: python

      import numpy as np
      from rust_ephem import TLEEphemeris
      from rust_ephem.constraints import EarthLimbConstraint

      eph = TLEEphemeris(norad_id=28485)
      times = eph.timestamp[:100]  # numpy datetime64 array
      ras = np.linspace(10.0, 12.0, len(times))
      decs = np.linspace(-20.0, -21.0, len(times))

      constraint = EarthLimbConstraint(min_angle=30)
      result = constraint.evaluate_moving_body(
         ephemeris=eph,
         target_ras=list(ras),
         target_decs=list(decs),
      )

   Notes
   ~~~~~

   * ``target_ras``/``target_decs`` must have the same length as ephemeris timestamps.
   * When ``body`` is set, timestamps come from the ephemeris.
   * Body positions use the planetary ephemeris kernel (default ``de440s.bsp``). To override for a specific
     body lookup, call ``ephemeris.get_body(body, spice_kernel="path_or_url", use_horizons=True)`` (local file or URL). Downloads
     are cached under ``~/.cache/rust_ephem``; reuse the cached path to avoid re-fetching.
   * If you already have a planetary kernel on disk, point ``spice_kernel`` at that path; this does not affect
     telescope/observer geometry - only body positions.
   * Use ``use_horizons=True`` for bodies not available in your SPICE kernels; JPL Horizons covers all major and many minor solar system bodies.
   * The returned result also carries ``constraint_values``: see :ref:`constraint-values`.


Type Aliases
------------

.. py:data:: ConstraintConfig

   Union type for all constraint configuration classes::

       ConstraintConfig = Union[
           SunConstraint,
           MoonConstraint,
           EclipseConstraint,
           EarthLimbConstraint,
           BodyConstraint,
           AndConstraint,
           OrConstraint,
           XorConstraint,
           NotConstraint,
       ]

   Use this type for function signatures that accept any constraint type.

.. py:data:: CombinedConstraintConfig

   Pydantic TypeAdapter for parsing constraint configurations from JSON::

       from rust_ephem.constraints import CombinedConstraintConfig

       json_str = '{"type": "sun", "min_angle": 45.0}'
       constraint = CombinedConstraintConfig.validate_json(json_str)


JSON Serialization
------------------

For files saved with version 0.19.2 or earlier, see :ref:`polygon-roll-migration`.

All Pydantic constraint models can be serialized to/from JSON:

.. code-block:: python

   from rust_ephem.constraints import SunConstraint, MoonConstraint

   # Create constraint
   constraint = SunConstraint(min_angle=45.0) | MoonConstraint(min_angle=10.0)

   # Serialize to JSON
   json_str = constraint.model_dump_json()
   # '{"type":"and","constraints":[{"type":"sun","min_angle":45.0,"max_angle":null},{"type":"moon","min_angle":10.0,"max_angle":null}]}'

   # Parse from JSON
   from rust_ephem.constraints import CombinedConstraintConfig
   parsed = CombinedConstraintConfig.validate_json(json_str)

   # Or use the Rust backend directly
   import rust_ephem
   rust_constraint = rust_ephem.Constraint.from_json(json_str)


TOML Serialization
-------------------

For files saved with version 0.19.2 or earlier, see :ref:`polygon-roll-migration`.

Constraint configs can also be written out as annotated TOML. Every field's
comment is drawn from its Pydantic ``description``/validation bounds, and
unset optional fields are kept as commented-out documentation instead of
being omitted, so the result is a self-describing, hand-editable config file
rather than a bare data dump.

Boolean combinators (``AndConstraint``, ``OrConstraint``, ``XorConstraint``,
``NotConstraint``, ``AtLeastConstraint``) are **never** written as nested TOML
tables -- folding a boolean tree into TOML's dotted-path table headers
produces an unreadable wall of same-looking headers with no visible structure.
Instead, every concrete (non-combinator) constraint becomes its own flat,
unnested ``[definitions.<name>]`` table, and the boolean tree that combines
them collapses into a single ``expression`` string such as
``"sun | moon | ~eclipse"``. The operators are exactly the ``&``/``|``/``^``/``~``
overloads already defined on :class:`~rust_ephem.constraints.RustConstraintMixin`,
with the same precedence Python itself uses for those operators: ``~`` (NOT)
binds tightest, then ``&`` (AND), then ``^`` (XOR), then ``|`` (OR); use
parentheses to override. ``at_least(k, a, b, ...)`` spells out the k-of-n
threshold combinator. A tree with no combinators at all (a single leaf, or a
single ``BoresightOffsetConstraint``) is written with no
``definitions``/``expression`` indirection at all -- exactly the plain,
single-table format shown at the top of this section.

.. code-block:: python

   from rust_ephem.constraints import SunConstraint, MoonConstraint, EclipseConstraint, AndConstraint, NotConstraint, OrConstraint

   constraint = (SunConstraint(min_angle=45.0) & MoonConstraint(min_angle=10.0)) | NotConstraint(
       constraint=EclipseConstraint(umbra_only=False)
   )

   # Serialize to an annotated TOML string
   toml_str = constraint.to_toml()

   # Or write directly to a file
   constraint.to_toml_file("constraint.toml")

The example above produces:

.. code-block:: toml

   # Boolean expression combining the [definitions.*] below by name. Operators follow
   # Python's own precedence: ~ (NOT) binds tightest, then & (AND), then ^ (XOR), then |
   # (OR); use parentheses to override. at_least(k, a, b, ...) spells out a k-of-n threshold
   # combinator.
   expression = "sun & moon | ~eclipse"

   [definitions.sun]
   # Sun proximity constraint
   # Ensures target maintains minimum angular separation from Sun.

   type = "sun"

   # min_angle -- Minimum angle from Sun in degrees (>= 0.0, <= 180.0)
   min_angle = 45.0

   # max_angle (not set) -- Maximum angle from Sun in degrees (>= 0.0, <= 180.0)

   [definitions.moon]
   # Moon proximity constraint
   # Ensures target maintains minimum angular separation from Moon.

   type = "moon"

   # min_angle -- Minimum angle from Moon in degrees (>= 0.0, <= 180.0)
   min_angle = 10.0

   # max_angle (not set) -- Maximum angle from Moon in degrees (>= 0.0, <= 180.0)

   [definitions.eclipse]
   # Eclipse constraint
   # Checks if observer is in Earth's shadow (umbra and/or penumbra). Assumes Earth-centered
   # ephemerides (Earth at the origin); results are undefined for other centers.

   type = "eclipse"

   # umbra_only -- Count only umbra (True) or include penumbra (False) [default: True]
   umbra_only = false

Note that ``sun & moon | ~eclipse`` needs no parentheses at all: ``&`` binds
tighter than ``|`` and ``~`` binds tighter still, so it reads exactly as
``(sun & moon) | (~eclipse)`` -- the same tree that was constructed above.

``BoresightOffsetConstraint`` keeps its own scalar fields (``roll_deg``,
``pitch_deg``, ...) flat at the same level as ``type``, and represents its
wrapped constraint the same way, via a ``constraint_expression`` string plus
``[definitions.*]`` entries, rather than a nested ``[constraint]`` table.

Parse it back with :func:`rust_ephem.constraint_toml.parse_constraint_toml` /
:func:`~rust_ephem.constraint_toml.load_constraint_toml`:

.. code-block:: python

   from rust_ephem.constraint_toml import load_constraint_toml, parse_constraint_toml

   restored = parse_constraint_toml(toml_str)
   restored = load_constraint_toml("constraint.toml")

.. py:method:: RustConstraintMixin.to_toml()

   Serialize this constraint config to an annotated TOML string.

.. py:method:: RustConstraintMixin.to_toml_file(path)

   Write this constraint config to *path* as annotated TOML.

.. py:function:: rust_ephem.constraint_toml.constraint_to_toml_string(constraint)

   Render a constraint config as an annotated TOML string. Equivalent to
   ``constraint.to_toml()``.

.. py:function:: rust_ephem.constraint_toml.write_constraint_toml(constraint, path)

   Write a constraint config to *path* as annotated TOML. Equivalent to
   ``constraint.to_toml_file(path)``.

.. py:function:: rust_ephem.constraint_toml.parse_constraint_toml(text)

   Parse a TOML string (as produced by ``constraint_to_toml_string``) back
   into the matching :data:`ConstraintConfig` model. Raises :class:`ValueError`
   on a malformed ``expression``/``constraint_expression`` string (unknown
   name, unbalanced parentheses, circular reference, etc).

.. py:function:: rust_ephem.constraint_toml.load_constraint_toml(path)

   Read a constraint config TOML file from *path*.


Performance Guide
-----------------

The constraint system is optimized for high-performance evaluation. Follow these
guidelines for best performance:

Batch Evaluation (Fastest)
^^^^^^^^^^^^^^^^^^^^^^^^^^

For evaluating many targets, use ``in_constraint_batch()``:

.. code-block:: python

   import numpy as np

   # Generate 10,000 target positions
   target_ras = np.random.uniform(0, 360, 10000)
   target_decs = np.random.uniform(-90, 90, 10000)

   # Single call evaluates all targets (3-50x faster than loop)
   violations = constraint.in_constraint_batch(ephem, target_ras, target_decs)

   # violations.shape = (10000, n_times)

When the values are wanted as well as the mask, use ``evaluate_grid()``. It
runs the same grid computation and returns ``(n_targets, n_times)`` arrays, so
its cost is close to that of ``in_constraint_batch()``:

.. code-block:: python

   grid = constraint.evaluate_grid(ephem, target_ras, target_decs)
   sun_angle = grid.constraint_values["sun.sun_angle_deg"]   # (10000, n_times)

When only a summary of each target is wanted, ``violated_count()`` and
``visibility_windows()`` return it without the mask: the number (or fraction)
of times each target is in-constraint, and the first and last time index of
each of its visibility windows. They take about as long as
``in_constraint_batch()`` and hold a few million cells at a time, whatever the
number of targets.

``evaluate_batch()`` returns one result object per target, which is the right
shape when each target's violation windows are needed and a costly one when
only arrays are: building 16,200 results and reading a value from each takes
about a hundred times longer than ``evaluate_grid()`` on the same cells.

**Performance by constraint type:**

- Sun/Moon proximity: ~3-4x speedup over loop
- Earth limb: ~5x speedup
- Eclipse: ~48x speedup (target-independent)
- Logical combinators: ~2-3x speedup

Single Target Evaluation
^^^^^^^^^^^^^^^^^^^^^^^^

For a single target over many times:

.. code-block:: python

   # FAST: Evaluate once, use cached arrays
   result = constraint.evaluate(ephem, ra, dec)

   # Access cached arrays (90x faster on repeated access)
   times = result.timestamp
   satisfied = result.constraint_array

   # Find visibility windows directly
   visible_indices = np.where(satisfied)[0]

Single Time Check
^^^^^^^^^^^^^^^^^

For checking a single time:

.. code-block:: python

   # Use in_constraint() for single-time checks
   is_visible = constraint.in_constraint(time, ephem, ra, dec)

For checking multiple times efficiently:

.. code-block:: python

   # Use in_constraint() with arrays for multiple times
   times_array = ephem.timestamp[10:20]  # numpy array
   results = constraint.in_constraint(times_array, ephem, ra, dec)
   # Returns list of booleans

Anti-Patterns (Avoid)
^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   # SLOW: Don't call in_constraint() in a loop
   for time in ephem.timestamp:
       if constraint.in_constraint(time, ephem, ra, dec):  # Re-evaluates every time!
           pass

   # SLOW: Don't call evaluate() for each target
   for ra, dec in zip(target_ras, target_decs):
       result = constraint.evaluate(ephem, ra, dec)  # Use in_constraint_batch() instead!

Subset Evaluation
^^^^^^^^^^^^^^^^^

Evaluate only specific times to reduce computation:

.. code-block:: python

   # Only evaluate first 10 and last 10 times
   indices = list(range(10)) + list(range(-10, 0))
   result = constraint.evaluate(ephem, ra, dec, indices=indices)

   # Only evaluate specific datetimes
   specific_times = [
       datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
       datetime(2024, 1, 1, 18, 0, 0, tzinfo=timezone.utc),
   ]
   result = constraint.evaluate(ephem, ra, dec, times=specific_times)
