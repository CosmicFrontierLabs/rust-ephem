//! NumPy-facing sky geometry. Rows are independent after broadcasting, so the
//! native CPU loop and CubeCL kernels use the same row-major input layout.
use crate::constraints::gpu::{mask_eligible, TRIG_MIN_PAIRS};
use crate::utils::parallel::should_parallelize;
use crate::utils::vector_math::{
    cross_product, dot_product, euler_zyx_rotation_matrix, radec_to_unit_vector as direction,
    vector_to_radec,
};
use ndarray::IxDyn;
use numpy::{
    AllowTypeChange, Element, IntoPyArray, PyArrayDescr, PyArrayDescrMethods, PyArrayLikeDyn,
    PyArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PySlice, PyTuple};
use rayon::prelude::*;

#[cfg(feature = "cubecl")]
mod gpu;

type Input<'py, T = f64> = PyArrayLikeDyn<'py, T, AllowTypeChange>;
type Arg<'a, 'py> = &'a Bound<'py, PyAny>;
type Output<'py> = PyResult<Bound<'py, PyAny>>;
type Mounting = [[f64; 3]; 2];

trait Scalar: 'static + Element + Copy + Send + Sync + Into<f64> {
    fn from_double(x: f64) -> Self;
}
impl Scalar for f64 {
    fn from_double(x: f64) -> Self {
        x
    }
}
impl Scalar for f32 {
    fn from_double(x: f64) -> Self {
        x as f32
    }
}

#[derive(Clone, Copy)]
enum Operation {
    Direction,
    Coordinates,
    Separation,
    PositionAngle,
    Attitude,
    Angles,
    Mounted,
}

enum Inputs<'a, 'py, const N: usize> {
    Broadcast([Arg<'a, 'py>; N]),
    Array(Arg<'a, 'py>, &'static [usize]),
}

impl<'py, const N: usize> Inputs<'_, 'py, N> {
    fn apply<const M: usize>(
        self,
        py: Python<'py>,
        dtype: Option<Arg<'_, 'py>>,
        op: Operation,
        mounting: Option<Mounting>,
        cpu: impl Fn([f64; N]) -> [f64; M] + Copy + Send + Sync,
    ) -> Output<'py> {
        if let Some(dtype) = dtype {
            let dtype = PyArrayDescr::new(py, dtype)?;
            if dtype.is_equiv_to(&numpy::dtype::<f32>(py)) {
                return Batch::<f32, N>::new(self)?.compute(py, op, mounting, cpu);
            }
            if !dtype.is_equiv_to(&numpy::dtype::<f64>(py)) {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "dtype must be float32 or float64",
                ));
            }
        }
        Batch::<f64, N>::new(self)?.compute(py, op, mounting, cpu)
    }
}

struct Batch<T, const N: usize> {
    shape: Vec<usize>,
    rows: Vec<[T; N]>,
}

impl<
        #[cfg(feature = "cubecl")] T: Scalar + bytemuck::Pod,
        #[cfg(not(feature = "cubecl"))] T: Scalar,
        const N: usize,
    > Batch<T, N>
{
    fn new<'py>(inputs: Inputs<'_, 'py, N>) -> PyResult<Self>
    where
        Vec<T>: for<'a> FromPyObject<'a, 'py>,
    {
        let extract = |a: Arg<'_, 'py>| -> PyResult<Input<'py, T>> {
            // PyArrayLike tries to extract a Python sequence element by element
            // for a mismatched dtype. Let NumPy cast the whole array instead.
            if a.is_instance_of::<numpy::PyUntypedArray>()
                && !a.is_instance_of::<numpy::PyArrayDyn<T>>()
            {
                let py = a.py();
                numpy::get_array_module(py)?
                    .call_method1("asarray", (a, numpy::dtype::<T>(py)))?
                    .extract()
            } else {
                a.extract()
            }
        };
        match inputs {
            Inputs::Array(a, tail) => Self::from_array(extract(a)?, tail),
            Inputs::Broadcast(args) => {
                let inputs = args
                    .into_iter()
                    .map(extract)
                    .collect::<PyResult<Vec<_>>>()?;
                Self::broadcast(std::array::from_fn(|i| &inputs[i]))
            }
        }
    }

    /// Align trailing dimensions, including zero-length axes, as in NumPy.
    fn broadcast(inputs: [&Input<'_, T>; N]) -> PyResult<Self> {
        let arrays = inputs.each_ref().map(|a| a.as_array());
        let ndim = arrays.iter().map(|a| a.ndim()).max().unwrap_or(0);
        let mut shape = vec![1; ndim];
        for a in &arrays {
            for (size, &n) in shape.iter_mut().rev().zip(a.shape().iter().rev()) {
                if *size == 1 {
                    *size = n;
                } else if n != 1 && n != *size {
                    return Err(PyValueError::new_err(
                        "incompatible shapes for broadcasting",
                    ));
                }
            }
        }
        let views = arrays.each_ref().map(|a| a.broadcast(IxDyn(&shape)));
        let Some(first) = &views[0] else {
            return Err(PyValueError::new_err("broadcast shape is too large"));
        };
        let mut rows = Vec::new();
        rows.try_reserve_exact(first.len())
            .map_err(|_| PyValueError::new_err("broadcast shape is too large"))?;
        // Avoid dynamic ndarray iterators for contiguous columns. The compiler
        // can interleave these with vector loads and stores.
        let slices = arrays
            .each_ref()
            .map(|a| a.as_slice().filter(|v| v.len() == first.len()));
        if slices.iter().all(Option::is_some) {
            let columns = slices.map(Option::unwrap);
            rows.extend((0..first.len()).map(|i| columns.map(|c| c[i])));
        } else {
            let mut iterators = views.each_ref().map(|v| v.as_ref().unwrap().iter());
            for _ in 0..first.len() {
                rows.push(std::array::from_fn(|i| *iterators[i].next().unwrap()));
            }
        }
        Ok(Self { shape, rows })
    }

    fn from_array(input: Input<'_, T>, tail: &[usize]) -> PyResult<Self> {
        let a = input.as_array();
        let shape = a.shape().strip_suffix(tail).ok_or_else(|| {
            PyValueError::new_err(format!("expected trailing dimensions {tail:?}"))
        })?;
        // Own the input before releasing the GIL. A contiguous batch needs
        // only a single copy. Other views are read in logical row order.
        let rows = if let Some(flat) = a.as_slice() {
            flat.as_chunks::<N>().0.to_vec()
        } else {
            let mut values = a.iter();
            (0..a.len() / N)
                .map(|_| std::array::from_fn(|_| *values.next().unwrap()))
                .collect()
        };
        Ok(Self {
            shape: shape.to_vec(),
            rows,
        })
    }

    fn compute<'py, const M: usize>(
        self,
        py: Python<'py>,
        op: Operation,
        mounting: Option<Mounting>,
        cpu: impl Fn([f64; N]) -> [f64; M] + Copy + Send + Sync,
    ) -> Output<'py> {
        let Self { mut shape, rows } = self;
        let f = |row: [T; N]| {
            let mut result = cpu(row.map(Into::into)).map(T::from_double);
            // Narrowing can round a wrapped angle back up to 360.
            if size_of::<T>() == 4 {
                let wrap = |x: &mut T| {
                    if (*x).into() >= 360. {
                        *x = T::from_double(0.);
                    }
                };
                match op {
                    Operation::Coordinates | Operation::PositionAngle => wrap(&mut result[0]),
                    Operation::Angles | Operation::Mounted => {
                        wrap(&mut result[0]);
                        wrap(&mut result[2]);
                    }
                    _ => {}
                }
            }
            result
        };
        let values: Vec<[T; M]> = py.detach(|| {
            if mask_eligible(rows.len(), 1, TRIG_MIN_PAIRS) {
                #[cfg(feature = "cubecl")]
                return gpu::compute(op, mounting, rows, f).map_err(PyRuntimeError::new_err);
                #[cfg(not(feature = "cubecl"))]
                {
                    let _ = mounting;
                    return Err(PyRuntimeError::new_err(
                        crate::constraints::gpu::GPU_BUILD_REQUIRED,
                    ));
                }
            }
            Ok(if should_parallelize(rows.len(), 16_384) {
                rows.par_iter().copied().map(f).collect()
            } else {
                rows.iter().copied().map(f).collect()
            })
        })?;
        let flat = values.into_flattened().into_pyarray(py);
        match op {
            Operation::Direction => shape.push(3),
            Operation::Attitude => shape.extend([3, 3]),
            Operation::Separation | Operation::PositionAngle => {}
            Operation::Coordinates | Operation::Angles | Operation::Mounted => {
                // Disjoint views of one allocation avoid copying each output column.
                let dims = PyTuple::new(py, &shape)?;
                let mut columns = Vec::with_capacity(M);
                for i in 0..M {
                    let column =
                        flat.get_item(PySlice::new(py, i as isize, isize::MAX, M as isize))?;
                    let array = column.call_method1("reshape", (&dims,))?;
                    // A single declination is a NumPy scalar. RA and roll are arrays.
                    columns.push(if i == 1 && shape.is_empty() {
                        array.get_item(PyTuple::empty(py))?
                    } else {
                        array
                    });
                }
                return Ok(PyTuple::new(py, columns)?.into_any());
            }
        }
        Ok(flat.reshape(IxDyn(&shape))?.into_any())
    }
}

/// Unit vectors of shape (..., 3) toward the given RA and Dec in degrees.
#[pyfunction(signature=(ra_deg, dec_deg, *, dtype=None))]
pub fn radec_to_unit_vector<'py>(
    py: Python<'py>,
    ra_deg: Arg<'_, 'py>,
    dec_deg: Arg<'_, 'py>,
    dtype: Option<Arg<'_, 'py>>,
) -> Output<'py> {
    Inputs::Broadcast([ra_deg, dec_deg]).apply(py, dtype, Operation::Direction, None, |[ra, dec]| {
        direction(ra, dec)
    })
}

/// RA in [0, 360) and Dec of vectors of shape (..., 3).
/// The vectors need not be normalised. RA is 0 at a pole.
#[pyfunction(signature=(vectors, *, dtype=None))]
pub fn unit_vector_to_radec<'py>(
    py: Python<'py>,
    vectors: Arg<'_, 'py>,
    dtype: Option<Arg<'_, 'py>>,
) -> Output<'py> {
    Inputs::<3>::Array(vectors, &[3]).apply(py, dtype, Operation::Coordinates, None, |v| {
        let (ra, dec) = vector_to_radec(&v);
        [ra, dec]
    })
}

// Resolve the second direction along east, north and the first sight line.
// atan2 of the transverse and radial components stays accurate at both 0 and 180.
fn components([ra1, dec1, ra2, dec2]: [f64; 4]) -> [f64; 3] {
    let (s, c) = (ra2 - ra1).to_radians().sin_cos();
    let (s1, c1) = dec1.to_radians().sin_cos();
    let (s2, c2) = dec2.to_radians().sin_cos();
    [c2 * s, c1 * s2 - s1 * c2 * c, s1 * s2 + c1 * c2 * c]
}

/// Angle between two sky directions in degrees, in [0, 180].
#[pyfunction(signature=(ra1_deg, dec1_deg, ra2_deg, dec2_deg, *, dtype=None))]
pub fn angular_separation<'py>(
    py: Python<'py>,
    ra1_deg: Arg<'_, 'py>,
    dec1_deg: Arg<'_, 'py>,
    ra2_deg: Arg<'_, 'py>,
    dec2_deg: Arg<'_, 'py>,
    dtype: Option<Arg<'_, 'py>>,
) -> Output<'py> {
    Inputs::Broadcast([ra1_deg, dec1_deg, ra2_deg, dec2_deg]).apply(
        py,
        dtype,
        Operation::Separation,
        None,
        |v| {
            let [east, north, dot] = components(v);
            [east.hypot(north).atan2(dot).to_degrees()]
        },
    )
}

/// Position angle in [0, 360) of point 2 seen from point 1, east of north.
#[pyfunction(signature=(ra1_deg, dec1_deg, ra2_deg, dec2_deg, *, dtype=None))]
pub fn position_angle<'py>(
    py: Python<'py>,
    ra1_deg: Arg<'_, 'py>,
    dec1_deg: Arg<'_, 'py>,
    ra2_deg: Arg<'_, 'py>,
    dec2_deg: Arg<'_, 'py>,
    dtype: Option<Arg<'_, 'py>>,
) -> Output<'py> {
    Inputs::Broadcast([ra1_deg, dec1_deg, ra2_deg, dec2_deg]).apply(
        py,
        dtype,
        Operation::PositionAngle,
        None,
        |v| {
            let [east, north, _] = components(v);
            [wrap_degrees(east.atan2(north))]
        },
    )
}

fn wrap_degrees(radians: f64) -> f64 {
    let degrees = radians.to_degrees().rem_euclid(360.0);
    if degrees >= 360.0 {
        0.0
    } else {
        degrees
    }
}

/// Rotation matrices of shape (..., 3, 3). Columns are body +X, +Y and +Z
/// in the ICRS/GCRS axes, so matrix @ v takes a body-frame vector to the sky.
#[pyfunction(signature=(ra_deg, dec_deg, roll_deg, *, dtype=None))]
pub fn attitude_matrix<'py>(
    py: Python<'py>,
    ra_deg: Arg<'_, 'py>,
    dec_deg: Arg<'_, 'py>,
    roll_deg: Arg<'_, 'py>,
    dtype: Option<Arg<'_, 'py>>,
) -> Output<'py> {
    Inputs::Broadcast([ra_deg, dec_deg, roll_deg]).apply(
        py,
        dtype,
        Operation::Attitude,
        None,
        |[ra, dec, roll]| {
            let [x, y, z] = euler_zyx_rotation_matrix(roll, -dec, ra);
            [x[0], x[1], x[2], y[0], y[1], y[2], z[0], z[1], z[2]]
        },
    )
}

/// RA, Dec and roll in degrees from attitude matrices of shape (..., 3, 3).
/// At a pole roll is measured from the east and north of RA 0.
#[pyfunction(signature=(matrix, *, dtype=None))]
pub fn attitude_from_matrix<'py>(
    py: Python<'py>,
    matrix: Arg<'_, 'py>,
    dtype: Option<Arg<'_, 'py>>,
) -> Output<'py> {
    Inputs::<9>::Array(matrix, &[3, 3]).apply(py, dtype, Operation::Angles, None, |m| {
        angles([m[0], m[3], m[6]], [m[1], m[4], m[7]])
    })
}

fn angles(sight: [f64; 3], side: [f64; 3]) -> [f64; 3] {
    let (ra, dec) = vector_to_radec(&sight);
    let [x, y, z] = euler_zyx_rotation_matrix(0., -dec, ra);
    let east = dot_product(&side, &[x[1], y[1], z[1]]);
    let north = dot_product(&side, &[x[2], y[2], z[2]]);
    [ra, dec, wrap_degrees(north.atan2(east))]
}

/// Instrument RA, Dec and roll after applying one body-frame mounting rotation.
#[pyfunction(signature=(ra_deg, dec_deg, roll_deg, mounting, *, dtype=None))]
pub fn instrument_attitude<'py>(
    py: Python<'py>,
    ra_deg: Arg<'_, 'py>,
    dec_deg: Arg<'_, 'py>,
    roll_deg: Arg<'_, 'py>,
    mounting: Arg<'_, 'py>,
    dtype: Option<Arg<'_, 'py>>,
) -> Output<'py> {
    // A rotation stored as float32 can have nonzero off-diagonal
    // dot products from rounding its entries.
    let tolerance = if mounting.is_instance_of::<numpy::PyArrayDyn<f32>>() {
        2.0 * f32::EPSILON as f64
    } else {
        1e-9
    };
    let [x, y, z] = rotation(mounting.extract()?, tolerance)?;
    let sight = [x[0], y[0], z[0]];
    let side = [x[1], y[1], z[1]];
    Inputs::Broadcast([ra_deg, dec_deg, roll_deg]).apply(
        py,
        dtype,
        Operation::Mounted,
        Some([sight, side]),
        move |[ra, dec, roll]| {
            let body = euler_zyx_rotation_matrix(roll, -dec, ra);
            angles(
                body.map(|r| dot_product(&r, &sight)),
                body.map(|r| dot_product(&r, &side)),
            )
        },
    )
}

/// Validate a proper rotation and invert Rz(yaw) Ry(pitch) Rx(twist).
#[pyfunction]
pub fn _mounting_angles(matrix: Input<'_>) -> PyResult<(f64, f64, f64)> {
    let [x, y, z] = rotation(matrix, 1e-9)?;
    let tilt = x[0].hypot(y[0]);
    let (yaw, twist) = if tilt < 1e-12 {
        // Along body +/-Z yaw and twist turn about the same axis.
        (0.0, (-y[2]).atan2(y[1]))
    } else {
        (y[0].atan2(x[0]), z[1].atan2(z[2]))
    };
    Ok((
        (-z[0]).atan2(tilt).to_degrees(),
        yaw.to_degrees(),
        twist.to_degrees(),
    ))
}

fn rotation(matrix: Input<'_>, tolerance: f64) -> PyResult<[[f64; 3]; 3]> {
    let m = matrix.as_array();
    let invalid = || PyValueError::new_err("matrix must be a 3x3 rotation matrix");
    if m.shape() != [3, 3] {
        return Err(invalid());
    }
    let row = |i: usize| [m[[i, 0]], m[[i, 1]], m[[i, 2]]];
    let rows = [row(0), row(1), row(2)];
    // Match allclose(M M^T, I, atol=tolerance), including its diagonal rtol.
    for (i, a) in rows.iter().enumerate() {
        for (j, b) in rows[..=i].iter().enumerate() {
            let dot = dot_product(a, b);
            let close = if i == j {
                (dot - 1.).abs() <= tolerance + 1e-5
            } else {
                dot.abs() <= tolerance
            };
            if !close {
                return Err(invalid());
            }
        }
    }
    let [x, y, z] = rows;
    if dot_product(&cross_product(&x, &y), &z) < 0.0 {
        return Err(invalid());
    }
    Ok(rows)
}
