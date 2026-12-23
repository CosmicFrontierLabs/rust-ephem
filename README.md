<p align="center">
  <img src="https://raw.githubusercontent.com/CosmicFrontierLabs/rust-ephem/main/docs/_static/logo.png" alt="rust-ephem logo" width="300">
</p>

# rust-ephem

[![PyPI version](https://img.shields.io/pypi/v/rust-ephem.svg)](https://pypi.org/project/rust-ephem/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Rust](https://img.shields.io/badge/rust-2021-orange.svg)](https://www.rust-lang.org/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Documentation](https://img.shields.io/badge/docs-latest-brightgreen.svg)](https://rust-ephem.readthedocs.io/en/latest/)

**Fast ephemeris generation and target visibility calculations for space and ground-based telescopes.**

`rust-ephem` is a Rust library with Python bindings for high-performance
satellite and planetary ephemeris calculations. It propagates Two-Line Element
(TLE) data and SPICE kernels, outputs standard coordinate frames (ITRS, GCRS),
and integrates with astropy for Python workflows. It achieves meters-level
accuracy for Low Earth Orbit (LEO) satellites with proper time corrections. It
also supports ground-based observatory ephemerides.

Built for performance: generates ephemerides for thousands of time steps using
Rust's speed and efficient memory handling. Ideal for visibility calculators
where speed is critical (e.g. APIs serving many users) and large-scale
ephemeris tasks where it outperforms pure-Python libraries by an order of
magnitude.

`rust-ephem` outputs ephemerides as `astropy` `SkyCoord` objects, eliminating
manual conversions and enabling seamless integration with astropy-based
workflows. By default, it includes Sun and Moon positions in `SkyCoord` with observer
location and velocity, correctly handling motion effects like Moon parallax in
LEO spacecraft. It also supports ephemerides for other solar system bodies.

`rust-ephem` also has a constraint system that enables flexible evaluation of
observational constraints for ephemeris planning, including Sun and Moon
proximity, Earth limb avoidance, and generic body proximity. It supports
logical operators (AND, OR, NOT, XOR) for combining constraints, with Python
operator overloading (`&`, `|`, `~`, `^`) for intuitive composition. Built on
Pydantic models, it allows JSON serialization and direct evaluation against
ephemeris objects for efficient visibility and planning calculations.

## Features

- **Rust for Speed**: Full featured Python module built on a Rust core for
  maximum efficiency
- **Multiple Ephemeris Types**: TLE (SGP4), SPICE kernels, ground
  observatories, CCSDS OEM files supported
- **Coordinate Frames**: TEME, ITRS, GCRS with automatic transformations
- **Astropy Integration**: Direct `SkyCoord` output for satellite, Sun, Moon,
  Earth and other solar system body positions
- **High Accuracy**: UT1-UTC and polar motion corrections using IERS EOP data
- **Constraint System**: Calculate target visibility with Sun/Moon avoidance,
  Earth limb, eclipses with logical operators (`&`, `|`, `~`)
- **JPL Horizons Fallback**: Automatically query NASA JPL Horizons for bodies not in SPICE kernels, including asteroids and comets
- **Type Support**: strong type support for use with
  [mypy](https://mypy-lang.org), [pyright](https://github.com/microsoft/pyright) etc.

## Installation

```bash
pip install rust-ephem
```

Note that if a binary wheel for your operating system dos not exist on PyPI,
this will build from source. This will require your computer to have a valid
[Rust installation](https://rustup.rs), and other dependencies may be required.
If you require a specific architecture, please put in an [Issue](https://github.com/CosmicFrontierLabs/rust-ephem/issues/new).

## CPU threads

Set `RAYON_NUM_THREADS` before starting Python to limit the Rust compute pool.
For example, `RAYON_NUM_THREADS=4` allows up to four workers
for frame conversions, Sun and Moon lookups, interpolation, and batch constraint
evaluation. By default Rayon uses the logical CPUs available to the process.
Small jobs run on the calling thread. Set the limit to `1` when running one
Python worker process per core.

Parquet reads honor the same positive limit. DuckDB uses it for the reader's
connection. PyArrow scans run serially if its shared CPU pool exceeds the
limit. Other Python libraries and background I/O threads have their own settings.

## Optional GPU compute

The Rust extension uses CubeCL for large geometry and constraint batches. Supported masks
include Sun, Moon, Moon limb, Earth limb, lunar phase with distance limits,
orbit RAM and pole, airmass, altitude/azimuth, fixed solar roll, and circular
or polygonal body fields of view. Circular bright-star fields also support GPU
catalogue searches and nearest-star distances. Enable it before evaluation.

```sh
export RUST_EPHEM_GPU=1
```

Both `RUST_EPHEM_GPU=1` and `RUST_EPHEM_GPU=cubecl` enable the same kernels.
The release workflow builds every wheel with CubeCL’s portable `wgpu` runtime,
which uses Vulkan on Linux and Metal on macOS. Apple Silicon wheels also
include the native Metal runtime. Set `RUST_EPHEM_CUBECL_BACKEND=metal` to use
it. The CUDA, HIP, and CubeCL CPU runtimes are not in any wheel. To use one of
them, build rust-ephem from source with the matching Cargo feature below. One
build can combine several runtimes.

| `RUST_EPHEM_CUBECL_BACKEND` | Cargo feature | Execution |
|---|---|---|
| `wgpu` (default) | `gpu` or `cubecl` | Portable GPU compute through Metal, Vulkan, or DX12 |
| `metal` | `cubecl-metal` | Native Metal on Apple hardware with Metal 3 support |
| `cuda` | `cubecl-cuda` | NVIDIA GPU through CUDA |
| `hip` or `rocm` | `cubecl-hip` | AMD GPU through ROCm/HIP |
| `cpu` | `cubecl-cpu` | CubeCL kernels compiled for the host CPU |

For example, to build from source with native Metal on a Mac, run

```sh
maturin develop --release --features cubecl-metal
export RUST_EPHEM_GPU=1
export RUST_EPHEM_CUBECL_BACKEND=metal
```

The CUDA, HIP, and CubeCL CPU features use CubeCL’s LLVM toolchain at build
time. On macOS that toolchain also needs the zstd library on its library
search path. CUDA and HIP select device 0 and require the corresponding driver
at runtime. An eligible call returns an error if the requested runtime is
unavailable.

With `RUST_EPHEM_GPU` unset or set to `0`, rust-ephem runs its native Rust CPU
implementation. To run CubeCL kernels on the CPU, build with `cubecl-cpu` and
set both `RUST_EPHEM_GPU=1` and `RUST_EPHEM_CUBECL_BACKEND=cpu`.

The sky direction and attitude helpers run in Rust. With
`RUST_EPHEM_GPU=1`, they use CubeCL from 131,072 broadcast results per call.
The kernels compute in single precision. The helpers default to NumPy
`float64` inputs and outputs. Pass `dtype=np.float32` with single-precision
arrays to avoid converting them to double precision for transfer.
For a fixed instrument mounting, `instrument_attitude(ra, dec, roll, mounting)`
applies the rotation and returns the three instrument angles in one pass,
without allocating a batch of 3×3 matrices.
Each kernel reports the row indices of sensitive cases such as poles and
very small separations. Rust recomputes those rows in double precision.
If more than 4,096 rows in a tile need correction, Rust recomputes the
whole tile in parallel. Leave GPU execution disabled for full double precision.
The single mounting matrix in `BoresightOffsetConstraint.from_matrix` always
uses the Rust CPU implementation.

With GPU execution enabled, the usual
`in_constraint_batch` API dispatches airmass, altitude/azimuth, fixed solar
roll, and polygonal body masks from 131,072 target/time pairs. The other
angular masks dispatch from 4,194,304 pairs. For apparent Sun, Moon, and
Earth-limb masks near Earth, the GPU screens angular limits and Rust applies
the full apparent-place correction near a boundary. Altitude/azimuth masks
similarly use the SOFA calculation near the limits. Polygon candidates are
checked against the original vertices.

For a standalone geometric `SunConstraint.evaluate_grid` call, rust-ephem
computes each separation and its violation flag from the same double-precision
dot product. At 4,194,304 target/time pairs or more, the CubeCL CPU, CUDA, and
HIP runtimes can run this calculation on devices with double-precision support.
Rust rechecks cells near the angular limits, 0°, and 180°. The wgpu and Metal
runtimes use the native Rust loop for this full grid. Large native grids use
Rayon and respect `RAYON_NUM_THREADS`.

Bright-star searches dispatch at 67,108,864 target/star comparisons, independent
of the number of epochs. Circular hit tests account for early matches in a
wide field. When a grid requests nearest-star distances, CubeCL narrows the
catalogue search and Rust computes the reported angle in double precision.
An eligible call using a GPU runtime requires a working hardware adapter.

Source builds are CPU-only by default; add `--features gpu` (or another
feature above) to include CubeCL.
The angular mask kernels compute dot products in single precision. Rust rechecks ambiguous
angular comparisons in double precision to preserve the CPU mask at the boundary.

## Quick Start

### Satellite Ephemeris from TLE

This example generates an ephemeris for the ISS from a TLE. The TLE is
downloaded automatically (and cached) from [Celestrak](https://celestrak.org).

```python
import rust_ephem
from datetime import datetime, timezone

# Define time range
begin = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
end = datetime(2024, 1, 1, 1, 0, 0, tzinfo=timezone.utc)

# Create ephemeris from NORAD ID (fetches from Celestrak)
ephem = rust_ephem.TLEEphemeris(
    norad_id=25544,  # ISS
    begin=begin,
    end=end,
    step_size=60,
)

# Access positions as astropy SkyCoord
satellite = ephem.gcrs  # Satellite in GCRS frame
sun = ephem.sun  # Sun position
moon = ephem.moon  # Moon position

# Or access raw position/velocity data (km, km/s)
print(f"Position: {ephem.gcrs_pv.position[0]}")
print(f"Velocity: {ephem.gcrs_pv.velocity[0]}")
```

### Ground Observatory

Ground-based observatories can also have an ephemeris generated for them. This
is useful if you need a one-system-fits all approach that includes both space
and ground based telescopes.

```python
import rust_ephem
from datetime import datetime, timezone

begin = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
end = datetime(2024, 1, 1, 13, 0, 0, tzinfo=timezone.utc)

# Mauna Kea Observatory
obs = rust_ephem.GroundEphemeris(
    latitude=19.8207,
    longitude=-155.468,
    height=4205.0,  # meters
    begin=begin,
    end=end,
    step_size=60,
)

# Sun and Moon positions from observatory
sun = obs.sun
moon = obs.moon
```

### Target Visibility

`rust-ephem` can calculate visibilities for celestial targets. It does this
by defining constraints, which are `True` when a target cannot be observed.
These constraints can be combined using logical operators, and then evaluated
using the telescope Ephemeris. Note the `|` (or) operator is used here to
combine the Sun and Moon constraint, as if we used `&` (and) the constraint
would only be true if the target was too close to the Sun _and_ Moon.

```python
import rust_ephem
from rust_ephem.constraints import SunConstraint, MoonConstraint

# Initialize planetary ephemeris (required for constraints)
rust_ephem.ensure_planetary_ephemeris()

# Create combined constraint: avoid Sun within 45° OR Moon within 10°
constraint = SunConstraint(min_angle=45.0) | MoonConstraint(min_angle=10.0)

# Evaluate against ephemeris for a target (Crab Nebula)
result = constraint.evaluate(ephem, target_ra=83.63, target_dec=22.01)

# Get visibility windows
for window in result.visibility:
    print(f"{window.start_time} to {window.end_time}")
```

### Shared-Axis Multi-Instrument Constraints (Boresight Offsets)

For observatories with multiple instruments on the same mount, you can require
that the primary target direction is also valid for a secondary instrument whose
boresight is offset by fixed Euler angles.

The wrapper rotates the whole instrument frame. Roll-dependent constraints use the
instrument's roll measured from local east toward north at its own boresight.
For example, ``solar.boresight_offset(yaw_deg=4, twist_deg=20)`` turns the
boresight 4° toward +Y and then rotates the instrument 20° about its new line
of sight.

- ``boresight_offset(..., roll_deg=<value>, ...)`` — the **fixed mechanical roll** of the
  instrument relative to the spacecraft coordinate frame.  Defaults to ``0.0`` (instrument
  aligned with spacecraft). It acts before yaw and pitch, so it rotates both the
  offset direction and the instrument axes.
- ``twist_deg`` adds a final rotation about the offset line of sight without moving
  it. Positive angles turn instrument +Y toward +Z, independent of ``roll_clockwise``.
- ``evaluate(..., target_roll=...)`` / ``in_constraint_batch(..., target_rolls=...)`` —
  the **commanded spacecraft roll** at observation time, applied on top of the instrument
  offset.  This is separate so you can test different roll states without redefining the
  instrument.
- ``boresight_offset(..., roll_reference=...)`` defaults to ``"north"``
  (celestial-north-projected +Z at roll=0). Use ``"sun"`` if you need
  Sun-projected +Z at roll=0.
- ``instantaneous_field_of_regard`` with no ``target_roll`` sweeps all spacecraft roll
  angles and counts a direction accessible if *any* roll satisfies the constraint, giving
  the maximum reachable sky.

Remember: constraints are `True` when the target is **not visible**. So if
either primary or secondary instrument is blocked, the combined constraint
should be `True` (use `|`).

```python
import rust_ephem
from rust_ephem.constraints import SunConstraint, MoonConstraint

rust_ephem.ensure_planetary_ephemeris()

# Primary instrument constraints (evaluated at commanded pointing)
primary = SunConstraint(min_angle=45.0) | MoonConstraint(min_angle=12.0)

# Secondary instrument constraints (evaluated at boresight-offset direction)
secondary = SunConstraint(min_angle=45.0) | MoonConstraint(min_angle=12.0)
secondary_offset = secondary.boresight_offset(
    pitch_deg=1.2,  # roll_deg=0.0 (default) = instrument aligned with spacecraft
    yaw_deg=-0.8,
)

# Commanded pointing is invalid if either instrument is blocked
combined = primary | secondary_offset

result = combined.evaluate(ephem, target_ra=83.63, target_dec=22.01)
print(result.all_satisfied)

# Evaluate same pointing at a specific spacecraft roll state
result_roll = combined.evaluate(
    ephem,
    target_ra=83.63,
    target_dec=22.01,
    target_roll=95.0,
)
print(result_roll.all_satisfied)
```

Pydantic constraint configs support the same pattern:

```python
from rust_ephem.constraints import SunConstraint, MoonConstraint

primary = SunConstraint(min_angle=45.0) | MoonConstraint(min_angle=12.0)
secondary = SunConstraint(min_angle=45.0) | MoonConstraint(min_angle=12.0)
combined = primary | secondary.boresight_offset(
    pitch_deg=1.2, yaw_deg=-0.8
)  # roll_deg=0.0, FoR sweeps all spacecraft rolls

# Apply spacecraft roll at evaluation time
result = combined.evaluate(ephem, target_ra=83.63, target_dec=22.01, target_roll=95.0)
```

### Threshold Combinator (k-of-n Violated)

Use `at_least` when you want a combined constraint to be blocked only after a
minimum number of sub-constraints are violated.

```python
from rust_ephem.constraints import SunConstraint, MoonConstraint, EclipseConstraint

sun = SunConstraint(min_angle=45.0)
moon = MoonConstraint(min_angle=10.0)
eclipse = EclipseConstraint(umbra_only=True)

# Block target when at least 2 of these 3 constraints are violated
constraint = sun.at_least(2, moon, eclipse)

result = constraint.evaluate(ephem, target_ra=83.63, target_dec=22.01)
print(result.all_satisfied)
```

Notes:

- Constraints are `True` when blocked/not visible.
- `min_violated=1` behaves like OR over violations.
- `min_violated=len(constraints)` behaves like AND over violations.

### Instantaneous Field of Regard (steradians)

You can compute the visible sky solid angle at a single timestamp for any
constraint (single or combined):

```python
from rust_ephem.constraints import SunConstraint, MoonConstraint

constraint = SunConstraint(min_angle=45.0) | MoonConstraint(min_angle=12.0)

# Evaluate at a single ephemeris index (fastest path)
field_sr = constraint.instantaneous_field_of_regard(
    ephemeris=ephem,
    index=0,
    n_points=20000,
)

print(f"Field of regard: {field_sr:.3f} sr")
print(f"Visible sky fraction: {field_sr / (4.0 * 3.141592653589793):.2%}")
```

Notes:

- Exactly one of `time` or `index` must be provided.
- Return value is in steradians, range `[0, 4π]`.
- Constraints are `True` when blocked/not visible, so this computes area where constraints are `False`.

### JPL Horizons Fallback

For bodies not available in SPICE kernels (asteroids, comets, spacecraft, etc.), enable JPL Horizons fallback with `use_horizons=True`:

```python
import rust_ephem

eph = rust_ephem.TLEEphemeris(norad_id=25544, begin=begin, end=end)

# Query Ceres (NAIF ID 1) using JPL Horizons
result = eph.get_body("1", use_horizons=True)
print(result)  # SkyCoord position

# Also works with moving_body_visibility constraints
from rust_ephem.constraints import moving_body_visibility, SunConstraint

constraint = SunConstraint(min_angle=45)
visibility = moving_body_visibility(
    constraint=constraint,
    ephemeris=eph,
    body="2",  # Pallas
    use_horizons=True,
)
```

## TLE Sources

`rust-ephem` supports multiple ways to fetch TLE data for the `TLEEphemeris` class:

```python
# Direct TLE strings
ephem = rust_ephem.TLEEphemeris(tle1, tle2, begin, end, step_size)

# From file path
ephem = rust_ephem.TLEEphemeris(tle="path/to/satellite.tle", begin=begin, end=end)

# From URL (cached for 24 hours)
ephem = rust_ephem.TLEEphemeris(tle="https://celestrak.org/...", begin=begin, end=end)

# From NORAD ID (Celestrak, or Space-Track.org with credentials)
ephem = rust_ephem.TLEEphemeris(norad_id=25544, begin=begin, end=end)

# From satellite name
ephem = rust_ephem.TLEEphemeris(norad_name="ISS", begin=begin, end=end)

# Using fetch_tle
tle = fetch_tle(norad_id=25544)
ephem = rust_ephem.TLEEphemeris(tle=tle, begin=begin, end=end)
```

For Space-Track.org integration, set credentials via environment variables or `.env` file:

```bash
SPACETRACK_USERNAME=your_username
SPACETRACK_PASSWORD=your_password
```

## Documentation

For comprehensive documentation including:

- **[API Reference](https://rust-ephem.readthedocs.io/en/latest/api.html)** - Complete class and function documentation
- **[TLE Ephemeris Guide](https://rust-ephem.readthedocs.io/en/latest/ephemeris_tle.html)** - Detailed TLE usage and Space-Track integration
- **[SPICE Ephemeris Guide](https://rust-ephem.readthedocs.io/en/latest/ephemeris_spice.html)** - Using SPICE kernels
- **[Constraint System](https://rust-ephem.readthedocs.io/en/latest/planning_constraints.html)** - Observation planning with constraints
- **[Coordinate Frames](https://rust-ephem.readthedocs.io/en/latest/frames.html)** - TEME, ITRS, GCRS explained
- **[Accuracy & Precision](https://rust-ephem.readthedocs.io/en/latest/accuracy_precision.html)** - Time corrections and error analysis

Visit **[rust-ephem.readthedocs.io](https://rust-ephem.readthedocs.io/en/latest/)**

## Building from Source

A full Rust toolchain should be installed.

```bash
# Install maturin
pip install maturin

# Build and install in development mode
maturin develop

# Or build a release wheel
maturin build --release
pip install target/wheels/*.whl
```

## License

Apache 2.0

## Contributing

Contributions welcome! Please open an issue or pull request.
