//! CubeCL implementations of the packed angular mask and star catalogue search.
use super::Angle;
use cubecl::device::{DeviceUnavailable, RuntimeId};
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::wgpu::{try_init_setup, AutoGraphicsApi, WgpuDevice, WgpuDeviceKind, WgpuInitError};
use cubecl::{bytes::Bytes, future::reader::read_sync};
use once_cell::sync::OnceCell;

/// Keep each initialized device when a caller switches runtimes between batches.
pub(crate) fn client() -> Result<Client, String> {
    use std::env::{var, VarError};

    let backend = match var("RUST_EPHEM_CUBECL_BACKEND") {
        Ok(name) => runtime(&name)?,
        Err(VarError::NotPresent) => RuntimeId::Wgpu,
        Err(VarError::NotUnicode(_)) => return Err("Invalid RUST_EPHEM_CUBECL_BACKEND".into()),
    };

    static WGPU: OnceCell<cubecl::Device> = OnceCell::new();
    static METAL: OnceCell<cubecl::Device> = OnceCell::new();
    static CUDA: OnceCell<cubecl::Device> = OnceCell::new();
    static HIP: OnceCell<cubecl::Device> = OnceCell::new();
    static CPU: OnceCell<cubecl::Device> = OnceCell::new();
    let device = match backend {
        RuntimeId::Wgpu => WGPU.get_or_try_init(wgpu_device),
        RuntimeId::Metal => METAL.get_or_try_init(metal_device),
        RuntimeId::Cuda => CUDA.get_or_try_init(|| cubecl::Device::cuda(0).map_err(device_error)),
        RuntimeId::Hip => HIP.get_or_try_init(|| cubecl::Device::rocm(0).map_err(device_error)),
        RuntimeId::Cpu => CPU.get_or_try_init(|| cubecl::Device::cpu().map_err(device_error)),
    }?;
    Ok(device.client())
}

/// Move a freshly packed buffer into CubeCL without a second host copy.
pub(crate) fn upload(client: &Client, data: Vec<f32>) -> Handle {
    client.create(Bytes::from_elems(data))
}

/// Borrow a byte range of a shared allocation for the lifetime of an upload.
pub(crate) fn shared_tile(source: &Bytes, start: usize, len: usize) -> Bytes {
    source.view(start, start + len).expect("valid shared tile")
}

/// Launch one tile ahead and consume results in order. Some runtimes
/// (notably Metal) wait for the device inside read_async. Flush the next
/// kernel before host processing, without requesting its readback yet.
pub(crate) fn read_tiles<T, const N: usize>(
    client: &Client,
    jobs: impl Iterator<Item = (T, [Handle; N])>,
    mut consume: impl FnMut(T, [Bytes; N]),
) -> Result<(), String> {
    let mut jobs = jobs.peekable();
    while let Some((tile, outputs)) = jobs.next() {
        let read = client.read_async(Vec::from(outputs));
        if jobs.peek().is_some() {
            client
                .flush()
                .map_err(|e| format!("CubeCL dispatch failed: {e}"))?;
        }
        let buffers = read_sync(read).map_err(|e| format!("CubeCL readback failed: {e}"))?;
        let buffers = buffers
            .try_into()
            .map_err(|_| "unexpected CubeCL readback count")?;
        consume(tile, buffers);
    }
    Ok(())
}

fn runtime(name: &str) -> Result<RuntimeId, String> {
    match name {
        "wgpu" => Ok(RuntimeId::Wgpu),
        "metal" => Ok(RuntimeId::Metal),
        "cuda" => Ok(RuntimeId::Cuda),
        "hip" | "rocm" => Ok(RuntimeId::Hip),
        "cpu" => Ok(RuntimeId::Cpu),
        _ => Err(format!("Unknown RUST_EPHEM_CUBECL_BACKEND={name:?}. Choose wgpu, metal, cuda, hip (rocm), or cpu.")),
    }
}

/// Workgroup width and maximum number of rows for a one-thread-per-row kernel.
pub(crate) fn row_dispatch_limits(client: &Client) -> (u32, usize) {
    let width = workgroup_width(client);
    let groups = client.properties().hardware.max_cube_count.0;
    (width, (width as usize).saturating_mul(groups as usize))
}

fn device_error(error: DeviceUnavailable) -> String {
    match error {
        DeviceUnavailable::NotLinked(runtime) => {
            let feature = match runtime {
                RuntimeId::Cuda => "cubecl-cuda",
                RuntimeId::Hip => "cubecl-hip",
                RuntimeId::Metal => "cubecl-metal",
                RuntimeId::Cpu => "cubecl-cpu",
                RuntimeId::Wgpu => "cubecl",
            };
            format!(
                "The CubeCL {runtime:?} backend requires a build with the Cargo {feature} feature"
            )
        }
        e => e.to_string(),
    }
}

fn wgpu_device() -> Result<cubecl::Device, String> {
    // Prefer a discrete GPU and exclude software rasterizers.
    for kind in [
        WgpuDeviceKind::DiscreteGpu(0),
        WgpuDeviceKind::IntegratedGpu(0),
        WgpuDeviceKind::VirtualGpu(0),
        WgpuDeviceKind::Other(0),
    ] {
        let device = WgpuDevice::new(kind);
        match try_init_setup::<AutoGraphicsApi>(&device, Default::default()) {
            Ok(_) => return Ok(cubecl::Device::Wgpu(device)),
            Err(WgpuInitError::AdapterUnavailable { .. }) => continue,
            Err(e) => return Err(format!("CubeCL initialization failed: {e}")),
        }
    }
    Err("CubeCL wgpu requires a hardware GPU adapter".into())
}

#[cfg(all(feature = "cubecl-metal", target_vendor = "apple"))]
fn metal_device() -> Result<cubecl::Device, String> {
    use objc2_metal::{MTLDevice, MTLGPUFamily};
    // CubeCL asserts Metal 3 support when creating a client. Register the
    // checked device so a missing or older adapter yields a Python error.
    let device = cubecl::metal::device::default_device()
        .filter(|d| d.supportsFamily(MTLGPUFamily::Metal3))
        .or_else(|| {
            cubecl::metal::device::all_devices()
                .into_iter()
                .find(|d| d.supportsFamily(MTLGPUFamily::Metal3))
        })
        .ok_or("CubeCL native Metal requires a Metal 3 capable device")?;
    Ok(cubecl::Device::Metal(cubecl::metal::register_device(
        device,
    )))
}

#[cfg(not(all(feature = "cubecl-metal", target_vendor = "apple")))]
fn metal_device() -> Result<cubecl::Device, String> {
    Err(
        "CubeCL native Metal requires an Apple target built with the Cargo cubecl-metal feature"
            .into(),
    )
}

#[cube(launch)]
fn angular_mask(
    targets: &[f32],
    epochs: &[f32],
    output: &mut [u32],
    #[comptime] nearest_pole: bool,
    #[comptime] apparent: bool,
    #[comptime] targets_first: bool,
    #[comptime] roll_wedge_wide: Option<bool>,
) {
    let unit = ABSOLUTE_POS;
    if unit >= output.len() / 2 {
        terminate!();
    }
    let times = epochs.len() / 5;
    let words = times.div_ceil(32);
    // Neighboring GPU lanes can share the same 32 epoch records across targets.
    // Both launch orders write target-major words for the host decoder.
    let stride = comptime!(if roll_wedge_wide.is_some() {
        6usize
    } else {
        3usize
    });
    let (target, epoch_word) = if targets_first {
        let rows = targets.len() / stride;
        (unit % rows, unit / rows)
    } else {
        (unit / words, unit % words)
    };
    let word = target * words + epoch_word;
    let i = target * stride;
    let first = epoch_word * 32;
    let mut flags = 0u32;
    let mut uncertain = 0u32;
    for lane in 0..usize::min(32, times - first) {
        let t = (first + lane) * 5;
        let dot = targets[i] * epochs[t]
            + targets[i + 1] * epochs[t + 1]
            + targets[i + 2] * epochs[t + 2];
        let cosine = if comptime!(roll_wedge_wide.is_some()) {
            let right = targets[i + 3] * epochs[t]
                + targets[i + 4] * epochs[t + 1]
                + targets[i + 5] * epochs[t + 2];
            if comptime!(roll_wedge_wide == Some(true)) {
                f32::min(dot, right)
            } else {
                f32::max(dot, right)
            }
        } else if nearest_pole {
            f32::abs(dot)
        } else {
            dot
        };
        let upper = epochs[t + 3];
        let lower = epochs[t + 4];
        let bit = 1u32 << (lane as u32);
        if cosine > upper || cosine < lower {
            flags |= bit;
        }
        let margin = if apparent { 0.002_f32 } else { 2e-6_f32 };
        if f32::abs(cosine - upper) <= margin || f32::abs(cosine - lower) <= margin {
            uncertain |= bit;
        }
    }
    output[word * 2] = flags;
    output[word * 2 + 1] = uncertain;
}

/// The AND (`all`) or OR of `rules` direction tests per cell. Each epoch
/// record is a direction, an upper and a lower cosine bound, and 1.0 when the
/// rule compares the absolute cosine. A rule's records follow the previous
/// rule's. A cell near any rule's bound is marked uncertain.
#[cube(launch)]
fn fused_mask(
    targets: &[f32],
    epochs: &[f32],
    output: &mut [u32],
    #[comptime] rules: usize,
    #[comptime] all: bool,
    #[comptime] targets_first: bool,
) {
    let unit = ABSOLUTE_POS;
    if unit >= output.len() / 2 {
        terminate!();
    }
    let count = comptime!(rules);
    let times = epochs.len() / (6 * count);
    let words = times.div_ceil(32);
    let (target, epoch_word) = if targets_first {
        let rows = targets.len() / 3;
        (unit % rows, unit / rows)
    } else {
        (unit / words, unit % words)
    };
    let word = target * words + epoch_word;
    let i = target * 3;
    let first = epoch_word * 32;
    let mut flags = 0u32;
    let mut uncertain = 0u32;
    for lane in 0..usize::min(32, times - first) {
        let mut violated = 0usize;
        let mut near = 0usize;
        for rule in 0..count {
            let t = (rule * times + first + lane) * 6;
            let dot = targets[i] * epochs[t]
                + targets[i + 1] * epochs[t + 1]
                + targets[i + 2] * epochs[t + 2];
            // The flag is 0 or 1, so this is the cosine or its exact absolute value.
            let cosine = dot + epochs[t + 5] * (f32::abs(dot) - dot);
            let upper = epochs[t + 3];
            let lower = epochs[t + 4];
            if cosine > upper || cosine < lower {
                violated += 1;
            }
            if f32::abs(cosine - upper) <= 2e-6_f32 || f32::abs(cosine - lower) <= 2e-6_f32 {
                near += 1;
            }
        }
        let bit = 1u32 << (lane as u32);
        if all {
            if violated == count {
                flags |= bit;
            }
        } else if violated > 0 {
            flags |= bit;
        }
        if near > 0 {
            uncertain |= bit;
        }
    }
    output[word * 2] = flags;
    output[word * 2 + 1] = uncertain;
}

#[cube(launch)]
fn catalogue(cones: &[f32], stars: &[f32], output: &mut [u32], #[comptime] nearest: bool) {
    let target = CUBE_POS;
    let i = target * 6;
    // Tile indices up to 32,768 are exactly representable in the cone buffer.
    let start = cones[i + 4] as usize;
    let stop = cones[i + 5] as usize;
    let count = stars.len() / 4;
    let span = Shared::<[Atomic<u32>]>::new_slice(2usize);
    if UNIT_POS == 0 {
        span[0].store(count as u32);
        span[1].store(0u32);
    }
    sync_cube();
    let mut threshold = cones[i + 3];
    if nearest {
        // Quantize down to share the maximum through portable u32 atomics.
        // Adding four covers every dot of three components bounded by one.
        let peak = Shared::<[Atomic<u32>]>::new_slice(1usize);
        if UNIT_POS == 0 {
            peak[0].store(0);
        }
        sync_cube();
        let mut best = cones[i + 3] - 4.0;
        let mut index = start + UNIT_POS as usize;
        while index < stop {
            let j = index * 4;
            let dot =
                cones[i] * stars[j] + cones[i + 1] * stars[j + 1] + cones[i + 2] * stars[j + 2];
            best = f32::max(best, dot);
            index += CUBE_DIM as usize;
        }
        peak[0].fetch_max(((best + 4.0) * 1048576.0) as u32);
        sync_cube();
        threshold = peak[0].load() as f32 / 1048576.0 - 4.0;
    }
    let mut first = count as u32;
    let mut end = 0u32;
    let mut star = start + UNIT_POS as usize;
    while star < stop {
        let j = star * 4;
        let delta = cones[i] * stars[j] + cones[i + 1] * stars[j + 1] + cones[i + 2] * stars[j + 2]
            - threshold;
        if !nearest && delta > 2e-6_f32 {
            end = u32::MAX;
            break;
        }
        if delta >= -2e-6_f32 {
            first = u32::min(first, star as u32);
            end = star as u32 + 1;
        }
        star += CUBE_DIM as usize;
    }
    span[0].fetch_min(first);
    span[1].fetch_max(end);
    sync_cube();
    if UNIT_POS == 0 {
        output[target * 2] = span[0].load();
        output[target * 2 + 1] = span[1].load();
    }
}

/// Sums of weight x PST over the Earth samples of two quadrature levels, for
/// each boresight.
///
/// `cells` holds ten values per boresight: the telescope frame (boresight,
/// azimuth-90 axis, azimuth-zero axis) and the slot of its epoch. `samples`
/// holds, per epoch slot, `first + second` samples of a direction and a
/// weight: the first level, then the second. `table` holds the off-axis
/// angles, the azimuths, the natural log of the PST row by row, and the PST
/// beyond the last row. The two sums of each boresight go to `output`.
#[cube(launch)]
#[allow(clippy::needless_range_loop)]
fn stray_sums(
    cells: &[f32],
    samples: &[f32],
    table: &[f32],
    output: &mut [f32],
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] symmetric: bool,
    #[comptime] first: usize,
    #[comptime] second: usize,
) {
    let cell = ABSOLUTE_POS;
    if cell >= output.len() / 2 {
        terminate!();
    }
    let c = cell * 10;
    let slot = cells[c + 9] as usize;
    let per_slot = comptime!((first + second) * 4);
    let base = slot * per_slot;
    let total = comptime!(first + second);
    let first_count = comptime!(first);
    let n_rows = comptime!(rows);
    let n_columns = comptime!(columns);
    let azimuth_at = comptime!(rows);
    let ln_at = comptime!(rows + columns);
    let floor_at = comptime!(rows + columns + rows * columns);
    let first_polar = table[0];
    let last_polar = table[n_rows - 1];
    let first_azimuth = table[azimuth_at];
    let last_azimuth = table[azimuth_at + n_columns - 1];
    let floor = table[floor_at];
    let degrees = 57.295_78_f32;
    let mut sum_first = 0.0_f32;
    let mut sum_second = 0.0_f32;
    for k in 0..total {
        let s = base + k * 4;
        let along =
            samples[s] * cells[c] + samples[s + 1] * cells[c + 1] + samples[s + 2] * cells[c + 2];
        let x = samples[s] * cells[c + 3]
            + samples[s + 1] * cells[c + 4]
            + samples[s + 2] * cells[c + 5];
        let y = samples[s] * cells[c + 6]
            + samples[s + 1] * cells[c + 7]
            + samples[s + 2] * cells[c + 8];
        // The arctangent keeps its precision near the boresight, where the
        // table is steepest and an arccosine of a rounded cosine is poor.
        let polar = f32::atan2(f32::sqrt(x * x + y * y), along) * degrees;
        let mut pst = floor;
        if polar <= last_polar {
            let polar = f32::max(polar, first_polar);
            let angle = f32::atan2(x, y) * degrees;
            let turned = angle - first_azimuth;
            let azimuth = if symmetric {
                f32::min(f32::max(f32::abs(angle), first_azimuth), last_azimuth)
            } else {
                first_azimuth + turned - 360.0 * f32::floor(turned / 360.0)
            };
            // The last knot at or below the value, short of the final one.
            let mut i = 0usize;
            for knot in 1..n_rows - 1 {
                if table[knot] <= polar {
                    i = knot;
                }
            }
            let mut j = 0usize;
            for knot in 1..n_columns - 1 {
                if table[azimuth_at + knot] <= azimuth {
                    j = knot;
                }
            }
            let u = (polar - table[i]) / (table[i + 1] - table[i]);
            let v = (azimuth - table[azimuth_at + j])
                / (table[azimuth_at + j + 1] - table[azimuth_at + j]);
            let at = ln_at + i * n_columns + j;
            let low = (1.0 - v) * table[at] + v * table[at + 1];
            let high = (1.0 - v) * table[at + n_columns] + v * table[at + n_columns + 1];
            pst = f32::exp((1.0 - u) * low + u * high);
        }
        let term = samples[s + 3] * pst;
        if k < first_count {
            sum_first += term;
        } else {
            sum_second += term;
        }
    }
    output[cell * 2] = sum_first;
    output[cell * 2 + 1] = sum_second;
}

/// Shape of a PST table and of the Earth samples held per epoch.
#[derive(Clone, Copy)]
pub(super) struct StrayShape {
    pub(super) rows: usize,
    pub(super) columns: usize,
    pub(super) symmetric: bool,
    pub(super) first: usize,
    pub(super) second: usize,
}

/// Queue `stray_sums` for the boresights in `cells`. The handle holds two
/// 32-bit floats per boresight.
pub(super) fn launch_stray_sums(
    client: &Client,
    cells: &Handle,
    samples: &Handle,
    table: &Handle,
    count: usize,
    shape: StrayShape,
) -> Result<Handle, String> {
    let output = client.empty(count * 8);
    // Every buffer holds contiguous 32-bit floats.
    let arg = |handle: &Handle| unsafe {
        BufferArg::from_raw_parts(handle.clone(), handle.size() as usize / 4)
    };
    let width = workgroup_width(client);
    stray_sums::launch(
        client,
        CubeCount::Static(count.div_ceil(width as usize) as u32, 1, 1),
        CubeDim::new_1d(width),
        arg(cells),
        arg(samples),
        arg(table),
        arg(&output),
        shape.rows,
        shape.columns,
        shape.symmetric,
        shape.first,
        shape.second,
    );
    client
        .flush()
        .map_err(|e| format!("CubeCL dispatch failed: {e}"))?;
    Ok(output)
}

/// Most boresights one `stray_sums` dispatch may hold on this device.
pub(super) fn stray_cell_capacity(client: &Client) -> usize {
    (workgroup_width(client) as usize)
        .saturating_mul(client.properties().hardware.max_cube_count.0 as usize)
}

#[derive(Clone, Copy)]
pub(super) enum Kernel {
    Mask(Angle),
    Fused { rules: usize, all: bool },
    Catalogue { nearest: bool },
}

pub(super) fn storage(client: &Client, data: &[f32]) -> Handle {
    client.create_from_slice(f32::as_bytes(data))
}

fn workgroup_width(client: &Client) -> u32 {
    let hardware = &client.properties().hardware;
    64.min(hardware.max_units_per_cube)
        .min(hardware.max_cube_dim.0)
}

fn targets_first(client: &Client) -> bool {
    client.name().starts_with("wgpu") || client.name() == "metal"
}

pub(super) fn mask_word_capacity(client: &Client) -> usize {
    // A 16 MiB readback amortizes synchronization for full-sky masks on wgpu
    // and Metal. Also respect the device's one-dimensional dispatch limit.
    let limit = if targets_first(client) {
        1 << 21
    } else {
        1 << 18
    };
    limit.min(
        (workgroup_width(client) as usize)
            .saturating_mul(client.properties().hardware.max_cube_count.0 as usize),
    )
}

/// Queue a kernel and submit it, so the device works while the host does
/// something else. The handle holds two 32-bit words per record.
pub(super) fn launch(
    client: &Client,
    kernel: Kernel,
    inputs: [&Handle; 2],
    records: usize,
) -> Result<Handle, String> {
    let output = client.empty(records * 8);
    // All three allocations contain contiguous 32-bit elements.
    let arg = |handle: &Handle| unsafe {
        BufferArg::from_raw_parts(handle.clone(), handle.size() as usize / 4)
    };
    let width = workgroup_width(client);
    let groups = match kernel {
        Kernel::Mask(_) | Kernel::Fused { .. } => records.div_ceil(width as usize),
        Kernel::Catalogue { .. } => records,
    };
    let groups = CubeCount::Static(groups as u32, 1, 1);
    let dim = CubeDim::new_1d(width);
    let [a, b] = inputs.map(arg);
    match kernel {
        Kernel::Mask(angle) => angular_mask::launch(
            client,
            groups,
            dim,
            a,
            b,
            arg(&output),
            matches!(angle, Angle::NearestPole),
            matches!(angle, Angle::Apparent),
            targets_first(client),
            match angle {
                Angle::RollWedge { wide } => Some(wide),
                _ => None,
            },
        ),
        Kernel::Fused { rules, all } => fused_mask::launch(
            client,
            groups,
            dim,
            a,
            b,
            arg(&output),
            rules,
            all,
            targets_first(client),
        ),
        Kernel::Catalogue { nearest } => {
            catalogue::launch(client, groups, dim, a, b, arg(&output), nearest)
        }
    }
    client
        .flush()
        .map_err(|e| format!("CubeCL dispatch failed: {e}"))?;
    Ok(output)
}

/// Wait for a launched kernel and copy its output to the host.
pub(super) fn read(
    client: &Client,
    output: Handle,
) -> Result<impl std::ops::Deref<Target = [u8]> + Send, String> {
    client
        .read_one(output)
        .map_err(|e| format!("CubeCL dispatch failed: {e}"))
}

pub(super) fn dispatch(
    client: &Client,
    kernel: Kernel,
    inputs: [&Handle; 2],
    records: usize,
) -> Result<impl std::ops::Deref<Target = [u8]>, String> {
    read(client, launch(client, kernel, inputs, records)?)
}

/// One signed angle per cell. The sign carries the violation flag, including at zero.
#[cube(launch)]
fn separation(targets: &[f64], epochs: &[f64], output: &mut [f64], upper: f64, lower: f64) {
    let cell = ABSOLUTE_POS;
    if cell >= output.len() {
        terminate!();
    }
    let times = epochs.len() / 3;
    let i = cell / times * 3;
    let t = cell % times * 3;
    let dot =
        targets[i] * epochs[t] + targets[i + 1] * epochs[t + 1] + targets[i + 2] * epochs[t + 2];
    // Device contraction may change the last bits of the dot. Near a cutoff
    // this can change the mask, and near +/-1 acos magnifies roundoff.
    if f64::abs(dot) >= 0.999999 || f64::abs(dot - upper) <= 1e-13 || f64::abs(dot - lower) <= 1e-13
    {
        output[cell] = 181.0;
    } else {
        let angle = f64::acos(dot) * (180.0_f64 / std::f64::consts::PI);
        output[cell] = if dot > upper || dot < lower {
            -angle
        } else {
            angle
        };
    }
}

pub(super) fn separations(
    client: &Client,
    targets: &[f64],
    epochs: &Handle,
    cells: usize,
    width: u32,
    upper: f64,
    lower: f64,
) -> Result<impl std::ops::Deref<Target = [u8]>, String> {
    let inputs = client.create_from_slice(f64::as_bytes(targets));
    let output = client.empty(cells * size_of::<f64>());
    // All three buffers contain contiguous f64 values.
    let arg = |h: &Handle| unsafe {
        BufferArg::from_raw_parts(h.clone(), h.size() as usize / size_of::<f64>())
    };
    separation::launch(
        client,
        CubeCount::Static(cells.div_ceil(width as usize) as u32, 1, 1),
        CubeDim::new_1d(width),
        arg(&inputs),
        arg(epochs),
        arg(&output),
        upper,
        lower,
    );
    client
        .read_one(output)
        .map_err(|e| format!("CubeCL dispatch failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_names_select_exact_backends() {
        for (name, expected) in [
            ("wgpu", RuntimeId::Wgpu),
            ("metal", RuntimeId::Metal),
            ("cuda", RuntimeId::Cuda),
            ("hip", RuntimeId::Hip),
            ("rocm", RuntimeId::Hip),
            ("cpu", RuntimeId::Cpu),
        ] {
            assert_eq!(runtime(name).unwrap(), expected);
        }
        assert!(runtime("unknown").is_err());
    }

    #[test]
    #[ignore = "requires the configured CubeCL runtime"]
    fn selected_client_uses_requested_runtime() {
        let selected = std::env::var("RUST_EPHEM_CUBECL_BACKEND").unwrap_or_else(|_| "wgpu".into());
        let expected = match selected.as_str() {
            "rocm" => "hip",
            other => other,
        };
        let client = client().unwrap();
        // wgpu also reports its shader compiler, e.g. wgpu<wgsl>.
        assert_eq!(client.name().split('<').next(), Some(expected));
    }
}
