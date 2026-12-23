//! One work item per broadcast row. CubeCL specialises the operation at
//! compile time so the device only evaluates the requested transformation.
use super::{Mounting, Operation, Scalar};
use crate::constraints::gpu::cube;
use cubecl::bytes::Bytes;
use cubecl::prelude::*;
use rayon::prelude::*;

// One count and up to 4096 tile-local indices, read with the results. If
// the list fills, switch to the parallel f64 path for that tile.
const INDEX_CAPACITY: usize = 4096;

#[cube]
fn near_wrap(angle: f32) -> bool {
    angle < 0.001 || angle >= 359.999
}

#[cube]
fn azimuth(y: f32, x: f32) -> f32 {
    let a = f32::atan2(y, x) * (180.0_f32 / std::f32::consts::PI);
    if a < 0.0 {
        a + 360.0
    } else {
        a
    }
}

// Invert the first two axes without constructing a third column or an
// intermediate array of matrices.
#[cube]
fn write_angles(
    output: &mut [f32],
    j: usize,
    x: f32,
    y: f32,
    z: f32,
    a: f32,
    b: f32,
    c: f32,
    #[comptime] with_roll: bool,
) -> bool {
    let r = f32::sqrt(x * x + y * y);
    let ra = azimuth(y, x);
    let dec = f32::atan2(z, r) * (180.0_f32 / std::f32::consts::PI);
    output[j] = ra;
    output[j + 1] = dec;
    let mut refine =
        near_wrap(ra) || f32::abs(dec) >= 89.99 || f32::max(f32::abs(x), f32::abs(y)) <= 1e-15;
    if comptime!(with_roll) {
        let east = b * x - a * y;
        let north = c * r * r - z * (a * x + b * y);
        let roll = azimuth(north, east * f32::sqrt(r * r + z * z));
        output[j + 2] = roll;
        refine = refine || near_wrap(roll);
    }
    refine
}

#[cube(launch)]
fn geometry(
    input: &[f32],
    mounting: &[f32],
    output: &mut [f32],
    corrections: &mut [Atomic<u32>],
    #[comptime] op: usize,
    #[comptime] columns: usize,
    #[comptime] results: usize,
) {
    let row = ABSOLUTE_POS;
    let i = row * columns;
    let j = row * results;
    if j >= output.len() {
        terminate!();
    }
    let mut refine = false;
    // Compare magnitude bits to catch infinities and NaNs even with fast
    // math enabled. Include the boundary where narrowing may round down.
    #[unroll]
    for k in 0..columns {
        let magnitude = input[i + k].to_bits() & 0x7fff_ffffu32;
        refine = refine || magnitude >= comptime!(720.0_f32.to_bits());
    }
    let rad = std::f32::consts::PI / 180.0_f32;
    let deg = 180.0_f32 / std::f32::consts::PI;
    if comptime!(
        op == Operation::Direction as usize
            || op == Operation::Attitude as usize
            || op == Operation::Mounted as usize
    ) {
        refine = refine || f32::abs(input[i + 1]) >= 89.99;
        let ra = input[i] * rad;
        let dec = input[i + 1] * rad;
        let ca = f32::cos(ra);
        let sa = f32::sin(ra);
        let cd = f32::cos(dec);
        let sd = f32::sin(dec);
        let xx = ca * cd;
        let yx = sa * cd;
        if comptime!(op == Operation::Direction as usize) {
            output[j] = xx;
            output[j + 1] = yx;
            output[j + 2] = sd;
        } else {
            let roll = input[i + 2] * rad;
            let cr = f32::cos(roll);
            let sr = f32::sin(roll);
            let xy = -ca * sd * sr - sa * cr;
            let xz = -ca * sd * cr + sa * sr;
            let yy = -sa * sd * sr + ca * cr;
            let yz = -sa * sd * cr - ca * sr;
            let zy = cd * sr;
            let zz = cd * cr;
            if comptime!(op == Operation::Mounted as usize) {
                let x = xx * mounting[0] + xy * mounting[1] + xz * mounting[2];
                let y = yx * mounting[0] + yy * mounting[1] + yz * mounting[2];
                let z = sd * mounting[0] + zy * mounting[1] + zz * mounting[2];
                let a = xx * mounting[3] + xy * mounting[4] + xz * mounting[5];
                let b = yx * mounting[3] + yy * mounting[4] + yz * mounting[5];
                let c = sd * mounting[3] + zy * mounting[4] + zz * mounting[5];
                let sensitive = write_angles(output, j, x, y, z, a, b, c, true);
                // Cancellation in a mounted direction amplifies f32 errors near a pole.
                refine = refine || sensitive || x * x + y * y < 0.01;
            } else {
                output[j] = xx;
                output[j + 1] = xy;
                output[j + 2] = xz;
                output[j + 3] = yx;
                output[j + 4] = yy;
                output[j + 5] = yz;
                output[j + 6] = sd;
                output[j + 7] = zy;
                output[j + 8] = zz;
            }
        }
    } else if comptime!(op == Operation::Coordinates as usize) {
        let sensitive = write_angles(
            output,
            j,
            input[i],
            input[i + 1],
            input[i + 2],
            0.,
            0.,
            0.,
            false,
        );
        refine = refine || sensitive;
    } else if comptime!(op == Operation::Angles as usize) {
        let sensitive = write_angles(
            output,
            j,
            input[i],
            input[i + 3],
            input[i + 6],
            input[i + 1],
            input[i + 4],
            input[i + 7],
            true,
        );
        refine = refine || sensitive;
    } else {
        let dra = (input[i + 2] - input[i]) * rad;
        let d1 = input[i + 1] * rad;
        let d2 = input[i + 3] * rad;
        let s1 = f32::sin(d1);
        let c1 = f32::cos(d1);
        let s2 = f32::sin(d2);
        let c2 = f32::cos(d2);
        let along = c2 * f32::cos(dra);
        let east = c2 * f32::sin(dra);
        let north = c1 * s2 - s1 * along;
        let cross = f32::sqrt(east * east + north * north);
        if comptime!(op == Operation::Separation as usize) {
            let angle = f32::atan2(cross, s1 * s2 + c1 * along) * deg;
            output[j] = angle;
            refine = refine || angle < 0.01 || angle >= 179.99;
        } else {
            // Position angle is ill-conditioned for coincident or opposite points.
            let angle = azimuth(east, north);
            output[j] = angle;
            refine = refine || cross < 0.02 || near_wrap(angle);
        }
    }

    #[unroll]
    for k in 0..results {
        let magnitude = output[j + k].to_bits() & 0x7fff_ffffu32;
        refine = refine || magnitude >= 0x7f80_0000u32;
    }
    if refine {
        // Stop contending for slots after overflow. Only the atomic increment
        // reserves a slot, so concurrent workgroups never alias an index.
        if (corrections[0].load() as usize) < corrections.len() {
            let slot = corrections[0].fetch_add(1u32) as usize + 1;
            if slot < corrections.len() {
                corrections[slot].store(row as u32);
            }
        }
    }
}

pub(super) fn compute<T: Scalar + bytemuck::Pod, const N: usize, const M: usize>(
    op: Operation,
    mounting: Option<Mounting>,
    rows: Vec<[T; N]>,
    cpu: impl Fn([T; N]) -> [T; M] + Copy + Send + Sync,
) -> Result<Vec<[T; M]>, String> {
    let client = cube::client()?;
    let (width, max_rows) = cube::row_dispatch_limits(&client);
    // Bound transfers even for a large broadcast. A tile uses at most 9 MiB
    // per buffer, including the 3x3 rotation matrix case.
    let capacity = max_rows.min(1 << 18);
    let mut values = Vec::with_capacity(rows.len());
    let rotation = mounting.map(|axes| {
        cube::upload(
            &client,
            axes.into_iter().flatten().map(|x| x as f32).collect(),
        )
    });
    // Keep the original batch available for sparse corrections. Float32
    // tiles can share that same allocation with the CubeCL upload.
    let source = Bytes::from_elems(rows.into_flattened()).shared();
    let rows = bytemuck::cast_slice::<_, T>(&source).as_chunks::<N>().0;
    let jobs = rows.chunks(capacity).enumerate().map(|(index, tile)| {
        let data = if size_of::<T>() == size_of::<f32>() {
            let start = index * capacity * size_of::<[T; N]>();
            cube::shared_tile(&source, start, size_of_val(tile))
        } else {
            // Transfer ownership of the narrowed allocation to CubeCL.
            Bytes::from_elems(
                tile.as_flattened()
                    .iter()
                    .map(|&x| x.into() as f32)
                    .collect(),
            )
        };
        let input = client.create(data);
        // Other specializations compile out the mounting reads.
        let matrix = rotation.as_ref().unwrap_or(&input).clone();
        let matrix_len = if rotation.is_some() {
            6
        } else {
            tile.len() * N
        };
        let len = tile.len() * M;
        let output = client.empty(len * size_of::<f32>());
        let words = tile.len().min(INDEX_CAPACITY) + 1;
        let corrections = client.create(Bytes::from_elems(vec![0u32; words]));
        // The buffers contain the indicated number of contiguous f32s or u32s.
        geometry::launch(
            &client,
            CubeCount::Static(tile.len().div_ceil(width as usize) as u32, 1, 1),
            CubeDim::new_1d(width),
            unsafe { BufferArg::from_raw_parts(input, tile.len() * N) },
            unsafe { BufferArg::from_raw_parts(matrix, matrix_len) },
            unsafe { BufferArg::from_raw_parts(output.clone(), len) },
            unsafe { BufferArg::from_raw_parts(corrections.clone(), words) },
            op as usize,
            N,
            M,
        );
        (tile, [output, corrections])
    });
    cube::read_tiles(&client, jobs, |tile, [output, corrections]| {
        let indices: &[u32] = bytemuck::cast_slice(&corrections);
        let count = indices[0] as usize;
        if count >= indices.len() {
            values.par_extend(tile.par_iter().copied().map(cpu));
            return;
        }

        // Store the output in one sequential pass, touching the original
        // inputs only at the indices reported by the kernel.
        let start = values.len();
        if size_of::<T>() == size_of::<f32>() {
            values.extend_from_slice(bytemuck::cast_slice::<_, T>(&output).as_chunks::<M>().0);
        } else {
            let results: &[f32] = bytemuck::cast_slice(&output);
            values.extend(
                results
                    .as_chunks::<M>()
                    .0
                    .iter()
                    .map(|out| out.map(|x| T::from_double(x as f64))),
            );
        }
        for &index in &indices[1..1 + count] {
            let row = index as usize;
            values[start + row] = cpu(tile[row]);
        }
    })?;
    Ok(values)
}
