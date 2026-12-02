//! Host-side tiling, packed mask decoding, and f64 refinement for GPU kernels.
use super::{cube, cube::Kernel, Angle, AngularBounds, DirectionBounds, StrayTable};
use cubecl::server::Handle;
use ndarray::{s, Array2, ArrayViewMut2, Axis};
use rayon::prelude::*;

/// The eight mask cells encoded by each byte of a packed flag word.
const FLAG_CELLS: [[bool; 8]; 256] = {
    let mut table = [[false; 8]; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut lane = 0;
        while lane < 8 {
            table[byte][lane] = byte & (1 << lane) != 0;
            lane += 1;
        }
        byte += 1;
    }
    table
};

/// Expand one tile of packed kernel output into its mask cells. `refine`
/// decides the cells the kernel marked uncertain.
fn decode_tile(
    packed: &[[u32; 2]],
    times: usize,
    refine: impl Fn(usize, usize) -> bool + Sync,
    mut mask: ArrayViewMut2<'_, bool>,
) {
    let words = times.div_ceil(32);
    let parallel = mask.len() >= 131_072;
    // A tile of a mask with more than 65,536 epochs is a strided view, but
    // each of its rows is contiguous.
    let mut rows: Vec<&mut [bool]> = mask
        .rows_mut()
        .into_iter()
        .map(|row| row.into_slice().expect("contiguous mask row"))
        .collect();
    let decode = |(i, cells): (usize, &mut &mut [bool])| {
        for (word, (cells, &[flags, mut uncertain])) in cells
            .chunks_mut(32)
            .zip(&packed[i * words..(i + 1) * words])
            .enumerate()
        {
            if flags == 0 || flags == u32::MAX {
                cells.fill(flags != 0);
            } else if let Ok(full) = <&mut [bool; 32]>::try_from(&mut *cells) {
                let bytes = flags.to_le_bytes();
                for (cells, byte) in full.as_chunks_mut::<8>().0.iter_mut().zip(bytes) {
                    *cells = FLAG_CELLS[byte as usize];
                }
            } else {
                for (lane, cell) in cells.iter_mut().enumerate() {
                    *cell = flags & (1 << lane) != 0;
                }
            }
            while uncertain != 0 {
                let lane = uncertain.trailing_zeros() as usize;
                cells[lane] = refine(i, word * 32 + lane);
                uncertain &= uncertain - 1;
            }
        }
    };
    if parallel {
        // Tasks of about 32,768 cells keep scheduling cost below the copy.
        let rows_per_task = (32_768 / times).max(1);
        rows.par_iter_mut()
            .with_min_len(rows_per_task)
            .enumerate()
            .for_each(decode);
    } else {
        rows.iter_mut().enumerate().for_each(decode);
    }
}

/// One launched mask kernel and the block of the result it fills.
struct Tile<'a> {
    output: Handle,
    first_row: usize,
    first_epoch: usize,
    cells: ArrayViewMut2<'a, bool>,
}

/// Read a launched tile, then decode it on the pool while the caller moves
/// on to the next tile. `exact` decides a cell the kernel marked uncertain.
fn finish_tile<'s>(
    scope: &rayon::Scope<'s>,
    client: &cubecl::prelude::Client,
    tile: Tile<'s>,
    exact: &'s (dyn Fn(usize, usize) -> bool + Sync),
) -> Result<(), String> {
    let data = cube::read(client, tile.output)?;
    let (i, t, cells) = (tile.first_row, tile.first_epoch, tile.cells);
    scope.spawn(move |_| {
        decode_tile(
            bytemuck::cast_slice(&data),
            cells.ncols(),
            |r, c| exact(i + r, t + c),
            cells,
        )
    });
    Ok(())
}

/// Run a mask kernel over every target and epoch in device-sized tiles.
/// `geometry` returns the kernel's epoch records for a range of epochs, and
/// `exact` decides a cell the kernel marked uncertain.
fn run_tiles(
    targets: &Array2<f64>,
    times: usize,
    kernel: Kernel,
    geometry: &dyn Fn(std::ops::Range<usize>) -> Vec<f32>,
    exact: &(dyn Fn(usize, usize) -> bool + Sync),
) -> Result<Array2<bool>, String> {
    let client = cube::client()?;
    let mut result = Array2::from_elem((targets.nrows(), times), false);
    let word_capacity = cube::mask_word_capacity(&client);
    let epoch_tile = 65_536.min(word_capacity.saturating_mul(32));
    // The host decodes each tile on the thread pool while this thread waits
    // on the device for the next one.
    rayon::in_place_scope(|scope| -> Result<(), String> {
        let client = &client;
        let finish = |tile| finish_tile(scope, client, tile, exact);
        let mut launched: Option<Tile<'_>> = None;
        let mut columns = result.view_mut();
        for first_epoch in (0..times).step_by(epoch_tile.max(1)) {
            let epochs = epoch_tile.min(times - first_epoch);
            let records = cube::storage(client, &geometry(first_epoch..first_epoch + epochs));
            let words = epochs.div_ceil(32);
            let rows = word_capacity / words;
            let (mut block_cells, later) = columns.split_at(Axis(1), epochs);
            columns = later;
            for i in (0..targets.nrows()).step_by(rows) {
                let end = (i + rows).min(targets.nrows());
                let (cells, below) = block_cells.split_at(Axis(0), end - i);
                block_cells = below;
                let vectors = targets.slice(s![i..end, ..]);
                let target_buffer = cube::storage(
                    client,
                    &vectors.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                );
                let output = cube::launch(
                    client,
                    kernel,
                    [&target_buffer, &records],
                    words * vectors.nrows(),
                )?;
                let tile = Tile {
                    output,
                    first_row: i,
                    first_epoch,
                    cells,
                };
                // Keep one kernel queued behind the one being read.
                if let Some(previous) = launched.replace(tile) {
                    finish(previous)?;
                }
            }
        }
        launched.map_or(Ok(()), finish)
    })?;
    Ok(result)
}

/// Directions and thresholds as the kernels read them, or `None` when a
/// direction is not bounded like a unit vector. Absent or unbounded
/// thresholds become finite sentinels outside [-4, 4].
fn kernel_epochs(bounds: impl Iterator<Item = AngularBounds>) -> Option<Vec<[f64; 5]>> {
    bounds
        .map(|(direction, upper, lower)| {
            let [x, y, z] = direction;
            let upper = if upper.is_nan() {
                16.0
            } else {
                upper.clamp(-16.0, 16.0)
            };
            let lower = lower
                .filter(|x| !x.is_nan())
                .unwrap_or(-16.0)
                .clamp(-16.0, 16.0);
            direction
                .iter()
                .all(|v| v.abs() <= 1.000001)
                .then_some([x, y, z, upper, lower])
        })
        .collect()
}

pub(super) fn mask(
    targets: &Array2<f64>,
    times: usize,
    row: impl Fn(usize) -> AngularBounds,
    angle: Angle,
    refine: Option<&(dyn Fn(usize, usize) -> bool + Sync)>,
) -> Result<Option<Array2<bool>>, String> {
    if !targets.iter().all(|x| x.abs() <= 1.000001) {
        return Ok(None);
    }
    let Some(epochs) = kernel_epochs((0..times).map(row)) else {
        return Ok(None);
    };
    let geometry = |range: std::ops::Range<usize>| {
        epochs[range]
            .iter()
            .flatten()
            .map(|&v| v as f32)
            .collect::<Vec<_>>()
    };
    let exact = |i: usize, t: usize| {
        if let Some(exact) = refine {
            return exact(i, t);
        }
        let target = targets.row(i);
        let [x, y, z, upper, lower] = epochs[t];
        let cosine = angle.projection(|k| target[k] * x + target[k + 1] * y + target[k + 2] * z);
        cosine > upper || cosine < lower
    };
    run_tiles(targets, times, Kernel::Mask(angle), &geometry, &exact).map(Some)
}

/// The AND (`all`) or OR of several direction rules in one kernel, so a
/// combination costs one dispatch, one readback and one decode.
pub(super) fn fused_mask(
    targets: &Array2<f64>,
    rules: &[DirectionBounds],
    all: bool,
) -> Result<Option<Array2<bool>>, String> {
    let times = rules.first().map_or(0, |rule| rule.epochs.len());
    if targets.ncols() != 3 || !targets.iter().all(|x| x.abs() <= 1.000001) {
        return Ok(None);
    }
    let mut epochs = Vec::with_capacity(rules.len());
    for rule in rules {
        let pole = match rule.angle {
            Angle::Direction => false,
            Angle::NearestPole => true,
            _ => return Ok(None),
        };
        match kernel_epochs(rule.epochs.iter().copied()) {
            Some(bounds) if bounds.len() == times => epochs.push((bounds, pole)),
            _ => return Ok(None),
        }
    }
    // Each rule's records for the tile follow the previous rule's.
    let geometry = |range: std::ops::Range<usize>| {
        let mut records = Vec::with_capacity(6 * epochs.len() * range.len());
        for (bounds, pole) in &epochs {
            for epoch in &bounds[range.clone()] {
                records.extend(epoch.iter().map(|&v| v as f32));
                records.push(f32::from(u8::from(*pole)));
            }
        }
        records
    };
    let exact = |i: usize, t: usize| {
        let target = targets.row(i);
        let violated = |(bounds, pole): &(Vec<[f64; 5]>, bool)| {
            let [x, y, z, upper, lower] = bounds[t];
            let dot = target[0] * x + target[1] * y + target[2] * z;
            let cosine = if *pole { dot.abs() } else { dot };
            cosine > upper || cosine < lower
        };
        if all {
            epochs.iter().all(violated)
        } else {
            epochs.iter().any(violated)
        }
    };
    let kernel = Kernel::Fused {
        rules: epochs.len(),
        all,
    };
    run_tiles(targets, times, kernel, &geometry, &exact).map(Some)
}

/// Sums of weight x PST over the Earth samples of two quadrature levels for
/// each boresight of `cells` (ten values each: frame, then epoch slot).
/// `samples` holds `first + second` directions and weights per epoch slot.
pub(super) fn stray_sums(
    table: &StrayTable<'_>,
    first: usize,
    second: usize,
    samples: &[f32],
    cells: &[f32],
) -> Result<Vec<[f64; 2]>, String> {
    let client = cube::client()?;
    // Scale the table to a peak of one so single precision keeps the terms
    // that matter, whatever the table's absolute level.
    let peak = table
        .ln_pst
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let records: Vec<f32> = table
        .off_axis
        .iter()
        .chain(table.azimuth)
        .copied()
        .chain(table.ln_pst.iter().map(|ln| ln - peak))
        .chain([table.floor / peak.exp()])
        .map(|v| v as f32)
        .collect();
    let shape = cube::StrayShape {
        rows: table.off_axis.len(),
        columns: table.azimuth.len(),
        symmetric: table.symmetric,
        first,
        second,
    };
    let table = cube::storage(&client, &records);
    let samples = cube::storage(&client, samples);
    // A dispatch of this size finishes well inside a display frame's budget
    // on current hardware, and keeps one kernel queued behind another.
    let per_dispatch = cube::stray_cell_capacity(&client).min(65_536);
    let scale = peak.exp();
    let mut sums = Vec::with_capacity(cells.len() / 10);
    let mut finish = |output: Handle| -> Result<(), String> {
        let data = cube::read(&client, output)?;
        let pairs: &[[f32; 2]] = bytemuck::cast_slice(&data);
        sums.extend(
            pairs
                .iter()
                .map(|&[a, b]| [a as f64 * scale, b as f64 * scale]),
        );
        Ok(())
    };
    let mut launched: Option<Handle> = None;
    for chunk in cells.chunks(per_dispatch * 10) {
        let buffer = cube::storage(&client, chunk);
        let output =
            cube::launch_stray_sums(&client, &buffer, &samples, &table, chunk.len() / 10, shape)?;
        if let Some(previous) = launched.replace(output) {
            finish(previous)?;
        }
    }
    if let Some(last) = launched {
        finish(last)?;
    }
    Ok(sums)
}

/// Full geometric separations need a double-precision inverse cosine.
pub(super) fn angle_grid(
    targets: &Array2<f64>,
    bodies: &[[f64; 3]],
    upper: f64,
    lower: f64,
    grid: &mut crate::constraints::core::LeafValueGrid,
) -> Result<bool, String> {
    use cubecl::prelude::CubeElement;

    // wgpu and Metal lack a reliable f64 acos; use the CPU loop without creating a device.
    if matches!(
        std::env::var("RUST_EPHEM_CUBECL_BACKEND").as_deref(),
        Err(std::env::VarError::NotPresent) | Ok("wgpu" | "metal")
    ) {
        return Ok(false);
    }
    let client = cube::client()?;
    if !client.properties().supports_type(f64::cube_type()) || client.name().starts_with("wgpu") {
        return Ok(false);
    }
    let hardware = &client.properties().hardware;
    let width = 64
        .min(hardware.max_units_per_cube)
        .min(hardware.max_cube_dim.0);
    let capacity = (width as usize)
        .saturating_mul(hardware.max_cube_count.0 as usize)
        .min(1 << 22);
    let epoch_tile = capacity.min(16_384);
    let targets = targets
        .as_slice()
        .expect("contiguous target vectors")
        .as_chunks::<3>()
        .0;
    for (epoch_block, epochs) in bodies.chunks(epoch_tile).enumerate() {
        let start = epoch_block * epoch_tile;
        let geometry = client.create_from_slice(f64::as_bytes(epochs.as_flattened()));
        let rows = capacity / epochs.len();
        for (block, vectors) in targets.chunks(rows).enumerate() {
            let count = vectors.len() * epochs.len();
            let data = cube::separations(
                &client,
                vectors.as_flattened(),
                &geometry,
                count,
                width,
                upper,
                lower,
            )?;
            for (i, (target, signed)) in vectors
                .iter()
                .zip(f64::from_bytes(&data).chunks_exact(epochs.len()))
                .enumerate()
            {
                let row = block * rows + i;
                let range = s![row, start..start + epochs.len()];
                let mut angles = grid.values.slice_mut(range);
                let mut flags = grid.violated.slice_mut(range);
                for (t, ((angle, flag), &value)) in
                    angles.iter_mut().zip(&mut flags).zip(signed).enumerate()
                {
                    if value == 181.0 {
                        let dot = crate::utils::vector_math::dot_product(target, &epochs[t]);
                        *angle = dot.clamp(-1.0, 1.0).acos().to_degrees();
                        *flag = dot > upper || dot < lower;
                    } else {
                        *angle = value.abs();
                        *flag = value.is_sign_negative();
                    }
                }
            }
        }
    }
    Ok(true)
}

/// Immutable host data shared by repeated searches on any selected device.
pub(in crate::constraints) struct Catalogue {
    stars: Vec<[f64; 3]>,
    packed: Vec<[f32; 4]>,
    max_norm_squared: Option<f64>,
}

impl Catalogue {
    pub(in crate::constraints) fn new(units: impl IntoIterator<Item = [f64; 3]>) -> Self {
        let mut stars: Vec<_> = units.into_iter().collect();
        stars.sort_unstable_by(|a, b| a[2].total_cmp(&b[2]));
        let max_norm_squared = stars.iter().try_fold(0.0_f64, |highest, s| {
            s.iter()
                .all(|v| v.abs() <= 1.000001)
                .then(|| highest.max(crate::utils::vector_math::dot_product(s, s)))
        });
        let packed = stars
            .iter()
            .map(|&[x, y, z]| [x as f32, y as f32, z as f32, 0.0])
            .collect();
        Self {
            stars,
            packed,
            max_norm_squared,
        }
    }
}

/// A catalogue tile returns one range per target, or a definite-hit sentinel.
pub(super) fn catalogue_hits(
    targets: &Array2<f64>,
    stars: &Catalogue,
    threshold: f64,
) -> Result<Option<Vec<bool>>, String> {
    let mut hits = vec![false; targets.nrows()];
    let done = scan_catalogue(
        targets,
        stars,
        Some(threshold),
        &mut hits,
        |chunk| chunk.iter().all(|&hit| hit),
        |hit, row, stars, [first, end]| {
            *hit |= end == u32::MAX
                || (first < end
                    && stars[first as usize..end as usize]
                        .iter()
                        .any(|s| row[0] * s[0] + row[1] * s[1] + row[2] * s[2] > threshold));
        },
    )?;
    Ok(done.then_some(hits))
}

pub(super) fn nearest_cosines(
    targets: &ndarray::ArrayRef2<f64>,
    stars: &Catalogue,
) -> Result<Option<Vec<f64>>, String> {
    let mut best = vec![f64::NEG_INFINITY; targets.nrows()];
    let done = scan_catalogue(
        targets,
        stars,
        None,
        &mut best,
        |_| false,
        |best, row, stars, [first, end]| {
            for s in &stars[first as usize..end as usize] {
                *best = best.max(row[0] * s[0] + row[1] * s[1] + row[2] * s[2]);
            }
        },
    )?;
    Ok(done.then_some(best))
}

/// A star that can reach the cutoff must also lie within the chord distance
/// along z. For nearest searches, actual stars near the target's z provide a
/// lower bound on the winning dot product, even for clustered catalogues.
fn catalogue_window(
    target: &[f64; 3],
    stars: &[[f64; 3]],
    max_norm_squared: f64,
    threshold: Option<f64>,
) -> std::ops::Range<usize> {
    use crate::utils::vector_math::dot_product;
    let z = target[2];
    let cutoff = threshold.unwrap_or_else(|| {
        let samples = stars.len().min(32);
        let middle = stars.partition_point(|s| s[2] < z);
        let start = middle
            .saturating_sub(samples / 2)
            .min(stars.len() - samples);
        stars[start..start + samples]
            .iter()
            .map(|s| dot_product(target, s))
            .fold(f64::NEG_INFINITY, f64::max)
    });
    // |target - star|² = |target|² + |star|² - 2 dot(target, star).
    // All coordinates are bounded by 1.000001. Round the squared radius
    // outward by more than the f64 error, including cancellation at a tie.
    let radius = (dot_product(target, target) + max_norm_squared - 2.0 * cutoff + 1e-12)
        .max(0.0)
        .sqrt();
    stars.partition_point(|s| s[2] < z - radius)..stars.partition_point(|s| s[2] <= z + radius)
}

/// Each workgroup returns a range containing every candidate still tied in
/// f32, or a definite-hit sentinel for a cone search. Reduce tiles in f64.
fn scan_catalogue<T>(
    targets: &ndarray::ArrayRef2<f64>,
    catalogue: &Catalogue,
    threshold: Option<f64>,
    results: &mut [T],
    finished: impl Fn(&[T]) -> bool,
    reduce: impl Fn(&mut T, ndarray::ArrayView1<'_, f64>, &[[f64; 3]], [u32; 2]),
) -> Result<bool, String> {
    let bounded = |x: &f64| x.abs() <= 1.000001;
    let Some(max_norm_squared) = catalogue.max_norm_squared else {
        return Ok(false);
    };
    if threshold.is_some_and(|x| !x.is_finite()) || !targets.iter().all(bounded) {
        return Ok(false);
    }
    let client = cube::client()?;
    for (stars, packed) in catalogue
        .stars
        .chunks(32_768)
        .zip(catalogue.packed.chunks(32_768))
    {
        let catalogue = cube::storage(&client, packed.as_flattened());
        // Bound the duration of a submission and respect WebGPU's portable
        // one-dimensional workgroup limit.
        let batch = (134_217_728 / stars.len()).min(65_535);
        for (block, results) in results.chunks_mut(batch).enumerate() {
            if finished(results) {
                continue;
            }
            let first = block * batch;
            let rows = targets.slice(s![first..first + results.len(), ..]);
            let packed: Vec<f32> = rows
                .rows()
                .into_iter()
                .flat_map(|v| {
                    let range =
                        catalogue_window(&[v[0], v[1], v[2]], stars, max_norm_squared, threshold);
                    [
                        v[0] as f32,
                        v[1] as f32,
                        v[2] as f32,
                        threshold.unwrap_or_default() as f32,
                        range.start as f32,
                        range.end as f32,
                    ]
                })
                .collect();
            let cones = cube::storage(&client, &packed);
            let data = cube::dispatch(
                &client,
                Kernel::Catalogue {
                    nearest: threshold.is_none(),
                },
                [&cones, &catalogue],
                results.len(),
            )?;
            let ranges: &[[u32; 2]] = bytemuck::cast_slice(&data);
            for ((output, row), &range) in results.iter_mut().zip(rows.rows()).zip(ranges) {
                reduce(output, row, stars, range);
            }
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalogue_window_keeps_brute_force_hits_and_nearest_ties() {
        use crate::utils::vector_math::dot_product;
        let catalogue = Catalogue::new(
            (0..257)
                .rev()
                .map(|i| {
                    let z = i as f64 / 128.0 - 1.0;
                    let (y, x) = (i as f64 * 2.4).sin_cos();
                    let r = (1.0 - z * z).sqrt();
                    [r * x, r * y, z]
                })
                .chain([[0.0, 0.0, 1.0], [0.3, -0.2, 0.7], [1.0, 1.0, 1.0]]),
        );
        let stars = &catalogue.stars;
        for target in [[0.0; 3], [0.0, 0.0, 1.0], [0.5, -0.75, -0.25], [-1.0; 3]] {
            let best = stars
                .iter()
                .map(|s| dot_product(&target, s))
                .fold(f64::NEG_INFINITY, f64::max);
            for cutoff in [
                None,
                Some(best),
                Some(best.next_down()),
                Some(best.next_up()),
                Some(-0.5),
            ] {
                let range =
                    catalogue_window(&target, stars, catalogue.max_norm_squared.unwrap(), cutoff);
                for (i, star) in stars.iter().enumerate() {
                    if dot_product(&target, star) >= cutoff.unwrap_or(best) {
                        assert!(range.contains(&i));
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a hardware GPU adapter"]
    fn hardware_mask_preserves_ties_and_tile_order() {
        // Cross the epoch tile, the CPU row tile and the final partial word. Adjacent
        // doubles on either side of 0.5 round to the same f32.
        let x = [0.5_f64.next_down(), 0.5, 0.5_f64.next_up()];
        let targets = Array2::from_shape_fn((129, 3), |(i, j)| {
            let v = x[i % 3];
            [v, (1.0 - v * v).sqrt(), 0.0][j]
        });
        let times = 65_539;
        let row = |t: usize| match t % 3 {
            0 => ([1.0, 0.0, 0.0], 0.5, None),
            1 => ([1.0, 0.0, 0.0], 1.0, Some(0.5)),
            _ => ([0.0, 1.0, 0.0], 0.8, None),
        };
        let mask = mask(&targets, times, row, Angle::Direction, None)
            .unwrap()
            .unwrap();
        for ((i, t), &flag) in mask.indexed_iter() {
            assert_eq!(
                flag,
                match t % 3 {
                    0 => i % 3 == 2,
                    1 => i % 3 == 0,
                    _ => true,
                }
            );
        }
    }

    #[test]
    #[ignore = "requires a hardware GPU adapter"]
    fn fused_mask_matches_each_rule_combined() {
        // Adjacent doubles on either side of 0.5 round to the same f32, so the
        // kernel must hand those cells to the exact test. 70 epochs leave a
        // partial final word.
        let x = [0.5_f64.next_down(), 0.5, 0.5_f64.next_up(), -0.3, 0.9, 0.6];
        let targets = Array2::from_shape_fn((131, 3), |(i, j)| {
            let v = x[i % 6];
            [v, (1.0 - v * v).sqrt(), 0.0][j]
        });
        let times = 70;
        let rule = |bounds: fn(usize) -> AngularBounds, angle| DirectionBounds {
            epochs: (0..times).map(bounds).collect(),
            angle,
        };
        let rules = [
            rule(
                |t| ([1.0, 0.0, 0.0], if t % 2 == 0 { 0.5 } else { 0.7 }, None),
                Angle::Direction,
            ),
            rule(|_| ([0.0, 1.0, 0.0], 0.8, Some(0.2)), Angle::Direction),
            rule(
                |t| ([-1.0, 0.0, 0.0], 1.0, Some(0.6 - 0.1 * (t % 3) as f64)),
                Angle::NearestPole,
            ),
        ];
        let violated = |rule: &DirectionBounds, i: usize, t: usize| {
            let ([x, y, z], upper, lower) = rule.epochs[t];
            let dot = targets[[i, 0]] * x + targets[[i, 1]] * y + targets[[i, 2]] * z;
            let cosine = if matches!(rule.angle, Angle::NearestPole) {
                dot.abs()
            } else {
                dot
            };
            cosine > upper || lower.is_some_and(|bound| cosine < bound)
        };
        for all in [false, true] {
            let mask = fused_mask(&targets, &rules, all).unwrap().unwrap();
            let mut outcomes = [0usize; 2];
            for ((i, t), &flag) in mask.indexed_iter() {
                let mut each = rules.iter().map(|rule| violated(rule, i, t));
                let expected = if all {
                    each.all(|v| v)
                } else {
                    each.any(|v| v)
                };
                assert_eq!(flag, expected, "all={all} target {i} epoch {t}");
                outcomes[usize::from(flag)] += 1;
            }
            assert!(outcomes.iter().all(|&count| count > 0));
        }
    }

    #[test]
    #[ignore = "requires a hardware GPU adapter"]
    fn nearest_pole_and_catalogue_refine_strict_boundaries() {
        let values = [0.5_f64.next_down(), 0.5, 0.5_f64.next_up()];
        let targets = Array2::from_shape_fn((6, 3), |(i, j)| {
            let x = if i < 3 { values[i] } else { -values[i - 3] };
            [x, (1.0 - x * x).sqrt(), 0.0][j]
        });
        let axis = [1.0, 0.0, 0.0];
        let grid = mask(
            &targets,
            2,
            |t| {
                if t == 0 {
                    (axis, 0.5, None)
                } else {
                    (axis, 1.0, Some(0.5))
                }
            },
            Angle::NearestPole,
            None,
        )
        .unwrap()
        .unwrap();
        for i in 0..6 {
            assert_eq!(grid[[i, 0]], i % 3 == 2);
            assert_eq!(grid[[i, 1]], i % 3 == 0);
        }
        let hits = catalogue_hits(&targets, &Catalogue::new([axis]), 0.5)
            .unwrap()
            .unwrap();
        assert_eq!(hits, [false, false, true, false, false, false]);

        // Two ambiguous stars in different lanes. Only the last clears the
        // strict boundary, so the refinement range must include both.
        let mut stars = vec![[0.0, 0.0, 1.0]; 100];
        stars[7] = [values[0], (1.0 - values[0] * values[0]).sqrt(), 0.0];
        stars[94] = [values[2], (1.0 - values[2] * values[2]).sqrt(), 0.0];
        let targets = ndarray::arr2(&[axis]);
        assert_eq!(
            catalogue_hits(&targets, &Catalogue::new(stars), 0.5)
                .unwrap()
                .unwrap(),
            [true]
        );
    }
}
