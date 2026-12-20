Using Constraints
=================

This example shows how to evaluate observational constraints against ephemeris data
to determine when targets are visible.

Basic Constraint Evaluation
---------------------------

.. code-block:: python

    import datetime as dt
    import rust_ephem as re
    from rust_ephem.constraints import SunConstraint, MoonConstraint, EclipseConstraint

    # Ensure planetary ephemeris is available for Sun/Moon positions
    re.ensure_planetary_ephemeris()

    # Create ephemeris
    tle1 = "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927"
    tle2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"
    begin = dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc)
    end = dt.datetime(2024, 1, 2, tzinfo=dt.timezone.utc)
    ephem = re.TLEEphemeris(tle1, tle2, begin, end, 300)

    # Target coordinates (Crab Nebula)
    target_ra = 83.6333   # degrees
    target_dec = 22.0145  # degrees

    # Create and evaluate a single constraint
    sun_constraint = SunConstraint(min_angle=45.0)
    result = sun_constraint.evaluate(ephem, target_ra, target_dec)

    print(f"All satisfied: {result.all_satisfied}")
    print(f"Number of violations: {len(result.violations)}")
    print(f"Total violation duration: {result.total_violation_duration()} seconds")

Routing a Slew Around Constraints
---------------------------------

``route_around`` checks a great-circle slew and returns a single validated
waypoint when it finds one. It is available on both the native ``Constraint``
and the Pydantic constraint models, including combined constraints:

.. code-block:: python

    constraint = SunConstraint(min_angle=45.0)
    route = constraint.route_around(
        ephem, start_ra=220.0, start_dec=-10.0,
        end_ra=340.0, end_dec=-10.0,
        time=begin, samples=50, margin_deg=5.0, grow_margin=True,
    )
    if route.waypoint is not None:
        waypoint_ra, waypoint_dec = route.waypoint
        # Build the start -> waypoint -> end slew; interpolate roll separately.
    elif route.violated:
        print("No candidate cleared the constraint", route.first_violation)

All coordinates are ICRS degrees. Supply exactly one of ``time`` (a datetime or
Unix timestamp in seconds) or ``index``. A time between samples selects the sample
at or before it; all path checks use that same sample. Naive datetimes mean UTC;
aware datetimes are converted to UTC. Times outside the ephemeris range are
rejected. Within that range, floor selection intentionally differs from the
nearest-sample rule of ``ephem.index()`` and the exact-match rule of constraint
evaluation. Time rounding and caching remain the caller's responsibility.

``target_roll=None`` uses the same coordinated roll sweep as
``in_constraint_batch``: a direction is blocked only if every sampled roll
violates the constraint. Set ``target_roll`` for a fixed spacecraft roll, or
adjust ``n_roll_samples`` (default 360). Roll is not interpolated by the router.

``RouteResult`` has four read-only fields:

* ``violated``: whether the sampled direct arc is blocked.
* ``first_violation``: the first blocked sample's arc fraction, or ``None``.
* ``waypoint``: a clear candidate as ``(ra, dec)`` degrees, or ``None``.
* ``detour_deg``: the total angular length of the two legs, or ``None``.

The default, ``grow_margin=True``, offsets candidates in both directions
perpendicular to the arc plane, starting at ``margin_deg`` and doubling
up to 90 degrees. This bounds the search even for very small margins. Each pair
is ordered by total path length, and the first validating candidate wins.
Set ``grow_margin=False`` to preserve coast-sim's legacy candidate geometry and
ordering for regression comparisons. That geometry offsets along the original
arc plane and often fails to avoid real keep-outs. Growing mode skips those
legacy candidates.

The margin must be finite and in (0, 90]; it is an initial offset from the first
blocked sample, not a guaranteed clearance from the keep-out boundary. For a
single cone with half-angle at most 90 degrees and clear endpoints, the final
90-degree pair provides an escape; more complex masks may have no such route.

``samples`` is the number of subdivisions per arc (minimum 1). The direct arc
includes both endpoints; each validation leg checks interior samples and the
waypoint separately. A blocked endpoint prevents routing, while
``first_violation`` still reports the earliest blocked direct sample. A
negligible slew (less than 1e-6 radians) does not generate a waypoint. Antipodal
arcs use a deterministic plane normal from the start vector's smallest component
and stable interpolation, avoiding the legacy sine interpolation's singularity.
Time-only constraint trees are evaluated once: no pointing detour can change
their result.

A validated route is clear on this sample grid. Narrow hazards between samples
can be missed, and roll clearance at separate pointings does not establish a
continuous clear roll trajectory. ``violated=True`` with ``waypoint=None`` means
the search failed; callers should handle that explicitly when selecting a slew.

Combining Constraints
---------------------

Use Python operators to combine constraints logically:

.. code-block:: python

    # Method 1: Using operators (recommended)
    combined = (
        SunConstraint(min_angle=45.0) &    # AND
        MoonConstraint(min_angle=10.0) &   # AND
        ~EclipseConstraint(umbra_only=True)  # NOT (avoid eclipses)
    )

    result = combined.evaluate(ephem, target_ra, target_dec)

    # Equivalent explicit construction with named intermediate constraints
    sun = SunConstraint(min_angle=45.0)
    moon = MoonConstraint(min_angle=10.0)
    eclipse = EclipseConstraint(umbra_only=True)

    constraint = (
        sun
        & moon
        & ~eclipse
    )

    result = constraint.evaluate(ephem, target_ra, target_dec)

Vectorized Batch Evaluation
---------------------------

Evaluate multiple targets efficiently using vectorized operations:

.. code-block:: python

    import numpy as np

    # Create 100 random targets
    target_ras = np.random.uniform(0, 360, 100)   # degrees
    target_decs = np.random.uniform(-90, 90, 100) # degrees

    # Create constraint
    constraint = SunConstraint(min_angle=45.0) & MoonConstraint(min_angle=10.0)

    # Batch evaluate (returns 2D boolean array)
    # Shape: (n_targets, n_times)
    # True = constraint violated, False = satisfied
    violations = constraint.in_constraint_batch(ephem, target_ras, target_decs)

    print(f"Shape: {violations.shape}")  # (100, n_times)

    # Find targets that are always visible
    always_visible = ~violations.any(axis=1)  # No violations at any time
    print(f"Always visible targets: {always_visible.sum()}")

    # Find visibility fraction for each target
    visibility_fraction = (~violations).sum(axis=1) / violations.shape[1]
    print(f"Target 0 visibility: {visibility_fraction[0]*100:.1f}%")

Working with Results
--------------------

.. code-block:: python

    result = constraint.evaluate(ephem, target_ra, target_dec)

    # Access violations
    for violation in result.violations:
        print(f"Violation: {violation.start_time} to {violation.end_time}")
        print(f"  Severity: {violation.max_severity:.2f}")
        print(f"  Description: {violation.description}")

    # Access visibility windows
    for window in result.visibility:
        print(f"Visible: {window.start_time} to {window.end_time}")
        print(f"  Duration: {window.duration_seconds:.0f} seconds")

    # Check specific times efficiently
    constraint_array = result.constraint_array  # Boolean array (cached)
    for i, is_satisfied in enumerate(constraint_array):
        if is_satisfied:
            print(f"Visible at {result.timestamp[i]}")

Inspecting the Underlying Constraint Values
--------------------------------------------

Most constraints compute a continuous quantity - an angle, an airmass, an
illumination fraction - and threshold it against a configured limit to decide
violation. ``result.constraint_values`` exposes that number directly, under an
obvious name such as ``sun_angle_deg``, so you can see *why* a constraint was
violated (or how close it came to it) without recomputing the geometry
yourself.

.. code-block:: python

    sun_constraint = SunConstraint(min_angle=45.0)
    result = sun_constraint.evaluate(ephem, target_ra, target_dec)

    # dict[str, list[float]], one array per key, aligned with result.timestamp
    sun_angles = result.constraint_values["sun_angle_deg"]
    print(f"Sun angle at t0: {sun_angles[0]:.1f}°")

Each constraint type exposes different key(s) - e.g. ``AirmassConstraint``
exposes ``airmass``, ``AltAzConstraint`` exposes ``altitude_deg`` and
``azimuth_deg``, ``MoonPhaseConstraint`` exposes ``moon_illumination_frac``
and ``moon_distance_deg``. See the full table in
:ref:`Constraints API Reference <constraint-values>`. A few geometry-only
constraints (``SAAConstraint``, and ``BodyConstraint``/``BrightStarConstraint``
in polygon mode) have no single natural scalar and report an empty dict.

When constraints are combined with ``&``, ``|``, ``^``, or
:py:meth:`~rust_ephem.constraints.RustConstraintMixin.at_least`, each child's
keys are namespaced by a short type tag so nothing gets lost or collides:

.. code-block:: python

    combined = SunConstraint(min_angle=45.0) & MoonConstraint(min_angle=10.0)
    result = combined.evaluate(ephem, target_ra, target_dec)

    print(sorted(result.constraint_values.keys()))
    # ['moon.moon_angle_deg', 'sun.sun_angle_deg']

    print(result.constraint_values["sun.sun_angle_deg"][0])
    print(result.constraint_values["moon.moon_angle_deg"][0])

This also works with :py:meth:`~rust_ephem.constraints.RustConstraintMixin.evaluate_batch`
(one ``constraint_values`` dict per target result) and
:py:meth:`~rust_ephem.constraints.RustConstraintMixin.evaluate_moving_body`
(arrays aligned with the moving body's per-timestamp positions). It is **not**
available from :py:meth:`~rust_ephem.constraints.RustConstraintMixin.in_constraint_batch`
or :py:meth:`~rust_ephem.constraints.RustConstraintMixin.in_constraint`, which
stay on the fast boolean-only path used internally for roll-sweeping and
field-of-regard computation.

Which Constraint Caused a Window to Start/End
----------------------------------------------

Every ``VisibilityWindow`` also carries ``start_cause`` and ``end_cause``: the
short tag(s) of the leaf constraint(s) whose own pass/fail state changed at
that exact boundary sample. This tells you which part of a composite
constraint actually opened or closed a window, without evaluating each child
separately and diffing timestamps by hand:

.. code-block:: python

    combined = SunConstraint(min_angle=45.0) & MoonConstraint(min_angle=10.0)
    result = combined.evaluate(ephem, target_ra, target_dec)

    for window in result.visibility:
        print(window.start_time, window.start_cause, "->", window.end_time, window.end_cause)
        # e.g. 2024-01-01T03:12:00 ['moon'] -> 2024-01-01T05:47:00 ['sun']

Both fields are ``None`` at the edges of the evaluated time range (no
adjacent sample to compare against), and list multiple tags if more than one
leaf flips on the same sample.

When the constraint tree depends on spacecraft roll and no ``target_roll`` is
given, each sample is evaluated by sweeping roll angles and asking whether
*any* orientation clears the tree. Cause tags then report each leaf's state at
that sample's **witness roll** - the orientation the sweep settled on: the
first swept roll that clears the whole tree, or, when the sample is blocked at
every roll, the roll leaving the fewest leaves violated. Each side of a
boundary therefore describes an orientation the spacecraft could really hold,
but the two sides need not share one: a window can open because the required
attitude moved, not because any leaf changed at a fixed attitude.

Unlike ``constraint_values``, cause tags are
available even for constraints with no natural continuous scalar
(``SAAConstraint``, polygon-mode ``BodyConstraint``/``BrightStarConstraint``),
since attribution only needs each leaf's own boolean state.

Cause tags are *not* the same namespace as ``constraint_values`` keys - they
look similar for a simple, non-duplicated tree, but diverge as soon as a
constraint type is nested and repeated (see ``result.cause_value_keys`` in
:ref:`Visibility Window Causes <visibility-window-cause>` for the mapping
between the two, and the full semantics including how ``NotConstraint`` tags
its wrapped leaf's cause with a ``not.`` prefix).

Available Constraint Types
--------------------------

**Bright Star Avoidance**

Use :py:class:`~rust_ephem.constraints.BrightStarConstraint` to prevent bright
stars from entering the telescope field of view (e.g. stray-light or detector
saturation avoidance).  Stars are supplied by the user as ``(ra_deg, dec_deg)``
pairs; the :func:`~rust_ephem.get_bright_stars` helper fetches and caches the
Hipparcos catalog so you do not have to manage the catalog yourself.

Two FoV shapes are supported:

- **Circular**: any star within ``fov_radius`` degrees of the boresight violates
  the constraint.  Roll is irrelevant.
- **Polygon**: a convex or non-convex polygon defined in *instrument frame*
  coordinates ``(u_deg, v_deg)``.  At roll = 0° the +v axis points north and the
  +u axis points east.  Positive spacecraft roll turns +u toward north and
  +v toward west (see :ref:`spacecraft-roll`).

.. code-block:: python

    import rust_ephem as re
    from rust_ephem import get_bright_stars, Constraint

    # Fetch Hipparcos stars brighter than V = 7 (cached after first call)
    stars = get_bright_stars(mag_limit=7.0)

    # Circular FoV: violated if any star is within 0.5° of the boresight
    c_circle = Constraint.bright_star(stars=stars, fov_radius=0.5)
    result = c_circle.evaluate(ephem, target_ra, target_dec)

    # Rectangular detector FoV (0.5° × 0.3°), checking all roll angles
    c_poly = Constraint.bright_star(
        stars=stars,
        fov_polygon=[(-0.25, -0.15), (0.25, -0.15), (0.25, 0.15), (-0.25, 0.15)],
    )
    result = c_poly.evaluate(ephem, target_ra, target_dec)

    # At +45° spacecraft roll, +u points northeast and +v points northwest.
    result = c_poly.evaluate(ephem, target_ra, target_dec, target_roll=45.0)

An explicit ``target_roll`` overrides the polygon's fixed ``roll_deg``.
When both are ``None``, the evaluator sweeps ``n_roll_samples`` angles across
[0°, 360°). The constraint is violated only when **every** sampled roll has
at least one star inside the polygon.

For a broader catalog that serves multiple magnitude limits without re-downloading:

.. code-block:: python

    # Download all stars brighter than V = 8 once; return the V < 6 subset now
    stars_tight = get_bright_stars(mag_limit=6.0, cache_mag_limit=8.0)

    # Later calls for any mag_limit ≤ 8 reuse the on-disk cache instantly
    stars_7 = get_bright_stars(mag_limit=7.0)   # no network call

The cache is stored as a numpy array in the rust_ephem cache directory
(``rust_ephem.get_cache_dir()``), keyed by magnitude limit.  Pass
``refresh=True`` to force a re-download.

**Stray Light**

Use :py:class:`~rust_ephem.constraints.StrayLightConstraint` when being clear
of the Sun, Earth and Moon is not enough and the light they scatter into the
telescope has to stay below a multiple of the zodiacal background. You supply
the telescope's point-source transmittance table and one conversion factor;
the constraint integrates the table over each body's sunlit surface, and
leaves out whatever of the Sun and Moon the Earth hides.

.. code-block:: python

    import numpy as np
    from rust_ephem import PointSourceTransmittance, StrayLightConstraint

    pst = PointSourceTransmittance(
        off_axis_deg=off_axis_deg,   # rows of your table
        azimuth_deg=azimuth_deg,     # columns, 0-180 for a symmetric response
        log10_pst=log10_pst,
    )
    # Sky surface brightness (per arcsec^2) that gives one unit of focal-plane
    # irradiance, for focal ratio f_number; 206264.8 arcseconds in a radian.
    arcsec_per_radian = 3600 * 180 / np.pi
    stray = StrayLightConstraint(
        pst=pst,
        conversion_factor=4 * f_number**2 / (np.pi * arcsec_per_radian**2),
        max_ratio=3.0,               # at most 3 x zodi
    )

    result = stray.evaluate_elementwise(ephem, ras, decs, times=times)
    result.constraint_array                          # True = too bright, or no prediction
    result.constraint_values["stray_light_ratio"]    # scattered light / zodi
    result.constraint_values["earth_stray_light_ratio"]

Where the model has no prediction (a body in the field, a limb inside the first
cell of the table, an integral that did not converge) the values are NaN
and the constraint is violated. It is far more expensive per pointing than a
proximity rule. Combine it with the cheap rules in one constraint
(``sun | earth_limb | stray``) and use a mask method
(``in_constraint_batch``, ``in_constraint_elementwise``, ``in_constraint``):
the cheap rules are then evaluated first and the stray light is computed only
for the pointings they leave undecided, whatever the order they are written in.
The same holds for ``&`` on pointings a cheap rule already satisfies. Methods
that return values (``evaluate``, ``evaluate_grid``, ``evaluate_elementwise``)
compute every rule everywhere. See the
:py:class:`API reference <rust_ephem.constraints.StrayLightConstraint>` for the
model, the attitude convention and the conversion factor.

**Proximity Constraints**

.. code-block:: python

    # Sun proximity (min/max angles in degrees)
    sun = SunConstraint(min_angle=45.0, max_angle=135.0)

    # Moon proximity
    moon = MoonConstraint(min_angle=10.0)

    # Generic body proximity (requires planetary ephemeris)
    from rust_ephem.constraints import BodyConstraint
    mars = BodyConstraint(body="Mars", min_angle=15.0)

**Earth Limb Constraint**

.. code-block:: python

    from rust_ephem.constraints import EarthLimbConstraint

    # Basic earth limb avoidance
    earth_limb = EarthLimbConstraint(min_angle=28.0)

    # With atmospheric refraction (for ground observers)
    earth_limb_refracted = EarthLimbConstraint(
        min_angle=28.0,
        include_refraction=True,
        horizon_dip=True
    )

**Eclipse Constraint**

.. code-block:: python

    # Avoid umbra only
    eclipse_umbra = EclipseConstraint(umbra_only=True)

    # Avoid umbra and penumbra
    eclipse_both = EclipseConstraint(umbra_only=False)

**Logical Combinations**

.. code-block:: python

    from rust_ephem.constraints import (
        SunConstraint, MoonConstraint, EclipseConstraint,
        AndConstraint, OrConstraint, NotConstraint, XorConstraint, AtLeastConstraint
    )

    # Using operators
    combined = SunConstraint(min_angle=45) & MoonConstraint(min_angle=10)
    either = SunConstraint(min_angle=45) | MoonConstraint(min_angle=10)
    not_eclipse = ~EclipseConstraint()

    # Using explicit classes
    combined_explicit = AndConstraint(constraints=[
        SunConstraint(min_angle=45),
        MoonConstraint(min_angle=10)
    ])

    # Threshold: violated when at least k sub-constraints are violated
    k_of_n = AtLeastConstraint(
        min_violated=2,
        constraints=[
            SunConstraint(min_angle=45),
            MoonConstraint(min_angle=10),
            EclipseConstraint(umbra_only=True),
        ],
    )

    # Convenience helper from any constraint instance
    k_of_n_helper = SunConstraint(min_angle=45).at_least(
        2,
        MoonConstraint(min_angle=10),
        EclipseConstraint(umbra_only=True),
    )

Threshold semantics:

- Constraints evaluate to ``True`` when blocked/not visible.
- ``min_violated=1`` is equivalent to OR over violations.
- ``min_violated=len(constraints)`` is equivalent to AND over violations.

Shared-Axis Multi-Instrument Planning
--------------------------------------

Use boresight offsets when multiple instruments share the same mount axis but
have different fixed pointing directions relative to the primary boresight.

The pattern is:

1. Define the primary instrument constraint(s)
2. Define each secondary/tertiary instrument constraint
3. Wrap secondary/tertiary constraints with a boresight offset
4. Combine all with logical OR (blocked if any instrument is blocked)

Constraints are ``True`` when a target is **not visible**. For multi-instrument
planning, combine with ``|`` so the commanded target is marked blocked if either
the primary or any offset secondary/tertiary instrument is blocked.

.. code-block:: python

    import rust_ephem as re
    from rust_ephem.constraints import SunConstraint, MoonConstraint

    re.ensure_planetary_ephemeris()

    # Primary instrument constraint
    primary = SunConstraint(min_angle=45.0)

    # Secondary instrument constraint at fixed offset from primary boresight.
    # roll_deg defaults to 0.0 (instrument aligned with spacecraft frame).
    # instantaneous_field_of_regard sweeps all spacecraft roll angles by default
    # to compute the accessible sky fraction over all orientations.
    secondary_offset = MoonConstraint(min_angle=12.0).boresight_offset(
        pitch_deg=1.2,
        yaw_deg=-0.8,
    )

    # Commanded pointing is blocked if either instrument is blocked
    combined = primary | secondary_offset
    result = combined.evaluate(ephem, target_ra, target_dec)

    print(result.all_satisfied)

Equivalent Pydantic configuration:

.. code-block:: python

    from rust_ephem.constraints import SunConstraint, MoonConstraint

    combined = SunConstraint(min_angle=45.0) | (
        MoonConstraint(min_angle=12.0).boresight_offset(
            pitch_deg=1.2,
            yaw_deg=-0.8,
        )
    )

The mounting rotation ``roll_deg`` acts around the primary boresight before
yaw and pitch. It sets the direction of the offset and rotates the instrument
axes. To turn a detector around its own line of sight while keeping its
pointing fixed, use ``twist_deg``. All angles are in degrees.

For example, keep the solar panel limit in the spacecraft frame and put the
Sun exclusion polygon in a telescope frame with 4° of yaw and 20° of twist.
The wrapper measures the detector roll against local north at the telescope
boresight, which can differ substantially from north at the primary pointing
near a celestial pole.

.. code-block:: python

    from rust_ephem import BodyConstraint, SolarRollConstraint

    panel = SolarRollConstraint(tolerance_deg=15)
    detector = BodyConstraint(
        body="Sun",
        fov_polygon=[(-3, -1), (3, -1), (3, 1), (-3, 1)],
    )
    combined = panel | detector.boresight_offset(yaw_deg=4, twist_deg=20)

Spacecraft roll is separate from fixed instrument offsets. Pass spacecraft roll
at evaluation time:

.. code-block:: python

    result = combined.evaluate(
        ephem,
        target_ra,
        target_dec,
        target_roll=95.0,
    )

This lets you keep one fixed boresight definition while evaluating different
commanded roll states for the same RA/Dec pointing.

When ``target_roll`` is omitted (or ``None``) and the constraint contains a
boresight offset with non-zero pitch/yaw, all three evaluation methods
(``evaluate``, ``in_constraint``, ``in_constraint_batch``) automatically sweep
roll angles and report a target as blocked only when **every** possible roll is
blocked - i.e., no valid spacecraft orientation exists.  The sweep resolution is
controlled by the ``n_roll_samples`` parameter (default
:data:`~rust_ephem.constraints.DEFAULT_N_ROLL_SAMPLES` = 360 ≈ 1° resolution).
This is the conservative "is there any viable roll?" check.  Pass an explicit
``target_roll`` value to evaluate against a single commanded roll.

Instantaneous Field of Regard (steradians)
------------------------------------------

For any constraint (single or combined), you can compute instantaneous visible
sky area (solid angle) at one timestamp.

The result is returned in steradians and always lies in ``[0, 4π]``.

.. code-block:: python

    from rust_ephem.constraints import SunConstraint, MoonConstraint, DEFAULT_N_POINTS

    constraint = SunConstraint(min_angle=45.0) | MoonConstraint(min_angle=12.0)

    # Fastest path: evaluate at an ephemeris index
    field_sr = constraint.instantaneous_field_of_regard(
        ephemeris=ephem,
        index=0,
        n_points=DEFAULT_N_POINTS,
    )

    visible_fraction = field_sr / (4.0 * 3.141592653589793)
    print(f"Field of regard: {field_sr:.3f} sr ({visible_fraction:.2%} of full sky)")

You can also evaluate by datetime:

.. code-block:: python

    t0 = ephem.timestamp[0]
    field_sr = constraint.instantaneous_field_of_regard(
        ephemeris=ephem,
        time=t0,
        n_points=DEFAULT_N_POINTS,
    )

Notes:

- Exactly one of ``time`` or ``index`` must be provided.
- ``n_points`` controls integration accuracy vs speed (higher = more accurate, slower).
- ``n_roll_samples`` controls how finely spacecraft roll is swept when ``target_roll`` is
  not specified (default ``DEFAULT_N_ROLL_SAMPLES`` = 360 ≈ 1° resolution). Reduce to speed
  up at the cost of accuracy; ignored when ``target_roll`` is given or when no pitch/yaw
  offset is present.
- Constraints are ``True`` when blocked/not visible, so field of regard integrates where constraint is ``False``.
- For boresight-offset constraints with non-zero pitch/yaw, the sky is sampled at ``n_roll_samples``
  evenly-spaced spacecraft roll angles when ``target_roll`` is not specified.  A direction
  is counted accessible if *any* roll angle satisfies the inner constraint, modelling a
  spacecraft that can rotate about its pointing axis.  The evaluation scales with
  ``n_roll_samples``; the default 72 is ~72× slower than a single-roll evaluation at the
  same ``n_points``.  Pass ``target_roll`` to pin spacecraft roll and recover the faster
  single-pass evaluation.

JSON Serialization
------------------

Constraints can be serialized to/from JSON for configuration files:

.. code-block:: python

    # Serialize to JSON
    constraint = SunConstraint(min_angle=45.0) & MoonConstraint(min_angle=10.0)
    json_str = constraint.model_dump_json()
    print(json_str)
    # {"type": "and", "constraints": [{"type": "sun", "min_angle": 45.0, ...}, ...]}

    # Load from JSON
    rust_constraint = re.Constraint.from_json(json_str)
    result = rust_constraint.evaluate(ephem, target_ra, target_dec)

Each constraint also serializes a ``status`` of ``"required"`` (the default) or
``"preferred"``, which tells a scheduler whether a violation makes an observation
ineligible or only leaves a preference unmet. The status does not change
evaluation, and a payload without it is read as ``"required"``. See
:ref:`required-and-preferred-constraints`.

.. code-block:: python

    required = SunConstraint(min_angle=45.0)
    preferred = SunConstraint(min_angle=60.0, status="preferred")

    re.Constraint.from_json(preferred.model_dump_json()).status  # "preferred"

Performance Tips
----------------

1. **Use batch evaluation** for multiple targets: 3-50x faster than loops
2. **Reuse constraint objects**: they cache internal Rust objects
3. **Access ``constraint_array``** property for efficient iteration over times
4. **Use ``times`` or ``indices``** parameters to evaluate only specific times

.. code-block:: python

    # Evaluate only at specific times
    specific_times = [
        dt.datetime(2024, 1, 1, 12, 0, tzinfo=dt.timezone.utc),
        dt.datetime(2024, 1, 1, 18, 0, tzinfo=dt.timezone.utc)
    ]
    result = constraint.evaluate(ephem, ra, dec, times=specific_times)

    # Or use indices
    result = constraint.evaluate(ephem, ra, dec, indices=[0, 10, 20])

Tracking Moving Bodies with Horizons
-------------------------------------

Use the ``Constraint.evaluate_moving_body()`` method to track solar system bodies (asteroids,
comets, spacecraft) with automatic JPL Horizons fallback:

.. code-block:: python

    # Constraint for observation planning
    constraint = SunConstraint(min_angle=30) & MoonConstraint(min_angle=15)

    # Track Ceres (asteroid 1)
    result = constraint.evaluate_moving_body(
        ephemeris=ephem,
        body="1",  # Ceres
        use_horizons=True  # Enable JPL Horizons fallback
    )

    print(f"Visibility windows: {len(result.visibility)}")
    for window in result.visibility:
        duration = (window.end_time - window.start_time).total_seconds()
        print(f"  {window.start_time} to {window.end_time} ({duration:.0f}s)")

The ``use_horizons=True`` flag enables automatic fallback to NASA's JPL Horizons
system when a body is not found in local SPICE kernels. This allows tracking of
asteroids, comets, and spacecraft without requiring additional configuration.

**Key Features:**

- **SPICE-first lookup**: Uses fast cached SPICE kernels when available
- **Automatic fallback**: Queries JPL Horizons only when SPICE lacks the body
- **Constraint integration**: Works with all constraint types and combinations
- **Full accuracy**: Returns observer-relative positions with proper frame conversions

For detailed Horizons documentation including asteroid tracking examples,
constraint combinations, and troubleshooting, see :doc:`ephemeris_horizons`.
