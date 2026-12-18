//! Constraint evaluation modules
//!
//! This module provides constraint evaluation for astronomical observations,
//! including sun/moon proximity, eclipse detection, and earth limb constraints.

// Macro must be defined before modules that use it
#[macro_use]
pub mod core;

// Shared FoV geometry
mod angular_mask;
pub mod diagonal;
pub mod elementwise;
pub mod fov_polygon;
mod gpu;
pub mod grid;
pub mod roll_sweep;

#[cfg(test)]
pub(crate) mod test_support;

// Constraint implementations
pub mod airmass;
pub mod alt_az;
pub mod body_proximity;
pub mod bright_star;
pub mod daytime;
pub mod earth_limb;
pub mod eclipse;
pub mod lst;
pub mod moon_altitude;
pub mod moon_phase;
pub mod moon_proximity;
pub mod orbit_pole;
pub mod orbit_ram;
pub mod saa;
pub mod site_conditions;
pub mod sky_background;
pub mod solar_roll;
pub mod stray_light;
pub mod sun_proximity;

// Python wrapper
pub mod constraint_wrapper;

// Re-export main types for public API
pub use constraint_wrapper::{PyConstraint, RouteResult};
pub use core::{ConstraintResult, ConstraintViolation, MovingBodyResult, VisibilityWindow};
pub use elementwise::ElementwiseResult;
pub use grid::GridResult;
