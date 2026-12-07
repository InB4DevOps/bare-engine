use super::ops::{bf16, norm, sigmoid, silu, Ops};

const H: usize = 2048;

fn grouped_norm(x: &[f32], weights: &[f32]) -> Vec<f32> {
    x.as_chunks::<H>()
        .0
        .iter()
        .zip(weights.as_chunks::<H>().0)
        .flat_map(|(x, w)| norm(x, w, 1.0))
        .collect()
}

pub(super) fn hyper_read(
    ops: &Ops,
    prefix: &str,
    streams: &[f32],
    inject: bool,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let normalized = grouped_norm(streams, &ops.vector(&format!("{prefix}.hc_norm.weight"))?);
    let low = ops.linear(&format!("{prefix}.input_mix_weight_down"), &normalized)?;
    let low: Vec<_> = low.iter().map(|x| bf16(silu(x * 0.25))).collect();
    let mix = ops.linear(&format!("{prefix}.input_mix_weight_up"), &low)?;
    let mixed = (0..H)
        .map(|d| {
            bf16(
                (0..4)
                    .map(|s| bf16(bf16(sigmoid(mix[s * H + d])) * normalized[s * H + d]))
                    .sum::<f32>()
                    * 0.25,
            )
        })
        .collect();
    let gates = if inject {
        ops.linear(&format!("{prefix}.block_inject_weight"), &normalized)?
            .into_iter()
            .map(|x| 2.0 * bf16(sigmoid(x * 0.25)))
            .collect()
    } else {
        Vec::new()
    };
    Ok((mixed, gates))
}

pub(super) fn inject(streams: &mut [f32], out: &[f32], gates: &[f32]) {
    for (stream, &g) in streams.as_chunks_mut::<H>().0.iter_mut().zip(gates) {
        for (x, y) in stream.iter_mut().zip(out) {
            *x = bf16(*x + bf16(g * y));
        }
    }
}

#[cfg(test)]
fn mlp(ops: &Ops, prefix: &str, x: &[f32]) -> Result<Vec<f32>, String> {
    let gate = ops.linear(&format!("{prefix}.gate_proj"), x)?;
    let up = ops.linear(&format!("{prefix}.up_proj"), x)?;
    let activated: Vec<_> = gate
        .into_iter()
        .zip(up)
        .map(|(g, u)| bf16(silu(g) * u))
        .collect();
    ops.linear(&format!("{prefix}.down_proj"), &activated)
}

pub(super) fn route(logits: &[f32; 256]) -> [(usize, f32); 8] {
    let mut order: [usize; 256] = std::array::from_fn(|i| i);
    // Make the stable reference tie-break explicit before partitioning: the
    // lower expert ID wins equal logits, including ties at the cutoff.
    let compare = |&a: &usize, &b: &usize| logits[b].total_cmp(&logits[a]).then(a.cmp(&b));
    order.select_nth_unstable_by(7, compare);
    let top = &mut order[..8];
    top.sort_unstable_by(compare);
    let max = logits[top[0]];
    let weights: [f32; 8] = std::array::from_fn(|j| (logits[top[j]] - max).exp());
    let den: f32 = weights.iter().copied().sum();
    std::array::from_fn(|j| (top[j], bf16(weights[j] / den)))
}

#[cfg(test)]
fn add_shared(ops: &Ops, prefix: &str, x: &[f32], routed: &mut [f32]) -> Result<(), String> {
    let shared = mlp(ops, &format!("{prefix}.shared_expert"), x)?;
    let gate = bf16(sigmoid(
        ops.linear(&format!("{prefix}.shared_expert_gate"), x)?[0],
    ));
    for (y, s) in routed.iter_mut().zip(shared) {
        *y = bf16(bf16(*y) + bf16(gate * s));
    }
    Ok(())
}

#[cfg(test)]
fn moe_scalar(ops: &Ops, prefix: &str, x: &[f32]) -> Result<Vec<f32>, String> {
    let mut routed = vec![0.0; H];
    let logits = ops.linear(&format!("{prefix}.gate"), x)?;
    for (i, weight) in route(logits.as_slice().try_into().unwrap()) {
        let expert = mlp(ops, &format!("{prefix}.experts.{i}"), x)?;
        for (sum, y) in routed.iter_mut().zip(expert) {
            *sum += weight * y;
        }
    }
    add_shared(ops, prefix, x, &mut routed)?;
    Ok(routed)
}

pub(super) fn moe(ops: &Ops, prefix: &str, x: &[f32]) -> Result<Vec<f32>, String> {
    moe_batch(ops, prefix, &[x])
}

pub(super) fn moe_batch(
    ops: &Ops,
    prefix: &str,
    rows: &[impl AsRef<[f32]>],
) -> Result<Vec<f32>, String> {
    let logits = ops.moe_shared(prefix, rows)?;
    ops.routed_batch(prefix, &logits)
}

pub(super) fn causal_conv(
    x: &[f32],
    w: &[f32],
    history: &mut [f32],
    pos: usize,
    dilation: usize,
) -> Vec<f32> {
    let width = x.len();
    let slots = history.len() / width;
    history[pos % slots * width..][..width].copy_from_slice(x);
    (0..width)
        .map(|d| {
            let sum = (0..4)
                .filter_map(|j| {
                    pos.checked_sub((3 - j) * dilation)
                        .map(|t| w[4 * d + j] * history[(t % slots) * width + d])
                })
                .sum();
            bf16(silu(sum))
        })
        .collect()
}

fn fp8_e4m3(byte: u8) -> f32 {
    if byte & 0x7f == 0x7f {
        return f32::NAN;
    }
    let exp = (byte >> 3) & 15;
    let frac = byte & 7;
    let x = if exp == 0 {
        frac as f32 / 512.0
    } else {
        (1.0 + frac as f32 / 8.0) * 2f32.powi(i32::from(exp) - 7)
    };
    if byte & 128 != 0 {
        -x
    } else {
        x
    }
}

fn ple_rows(
    ids: &[u32],
    multipliers: &[i64],
    sizes: &[i64],
    offsets: &[i64],
) -> Result<[usize; 16], String> {
    let mut last = [248044; 3];
    for (i, &id) in ids.iter().rev().take(3).enumerate() {
        if i > 0 && id == 248044 {
            break;
        }
        last[i] = id;
    }
    let mut hash = (last[0] as i64).wrapping_mul(multipliers[0])
        ^ (last[1] as i64).wrapping_mul(multipliers[1]);
    let mut rows = [0; 16];
    for (head, row) in rows.iter_mut().enumerate() {
        if head == 8 {
            hash ^= (last[2] as i64).wrapping_mul(multipliers[2]);
        }
        if sizes[head] <= 0 {
            return Err("invalid PLE head vocabulary".into());
        }
        *row = offsets[head]
            .checked_add(hash.rem_euclid(sizes[head]))
            .filter(|&n| (0..128 * 1_250_028).contains(&n))
            .ok_or("invalid PLE row")? as usize;
    }
    Ok(rows)
}

pub(super) fn ple(
    ops: &Ops,
    streams: &mut [f32],
    ids: &[u32],
    history: &mut [f32],
) -> Result<(), String> {
    let p = "model.language_model.layers.1.ple";
    let table = format!("{p}.ple_embedding.ngram_embedding");
    let ints = |name| -> Result<Vec<i64>, String> {
        Ok(ops
            .weights
            .archive
            .get(&format!("{p}.ple_embedding.{name}"))?
            .1
            .data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect())
    };
    let tokens = streams.len() / (4 * H);
    if tokens == 0 || tokens > ids.len() || streams.len() != tokens * 4 * H {
        return Err("invalid PLE residual tile".into());
    }
    let start = ids.len() - tokens;
    let multipliers = ints("layer_multipliers")?;
    let sizes = ints("ngram_heads_vocab_sizes")?;
    let offsets = ints("ngram_heads_offsets")?;
    let scale = ops.scalar(&format!("{table}.weight_scale"))?;
    let decode: [f32; 256] = std::array::from_fn(|b| bf16(fp8_e4m3(b as u8) * scale));
    let mut rows = Vec::with_capacity(tokens * H);
    for pos in start..ids.len() {
        for row in ple_rows(&ids[..=pos], &multipliers, &sizes, &offsets)? {
            let shard = row / 1_250_028;
            let offset = (row % 1_250_028) * 128;
            let data = ops.weights.archive.get(&format!("{table}.shard_{shard}.weight"))?.1.data;
            rows.extend(data[offset..offset + 128].iter().map(|&b| decode[b as usize]));
        }
    }
    let projected = ops.ple_projections(p, &rows)?;
    let norm_key = ops.vector(&format!("{p}.norm_key.weight"))?;
    let norm_query = ops.vector(&format!("{p}.norm_query.weight"))?;
    let norm_conv = ops.vector(&format!("{p}.norm_conv.weight"))?;
    let conv = ops.vector(&format!("{p}.conv1d.weight"))?;
    let prepare_row = |projection: &[f32], streams: &[f32]| {
        let (key, value) = projection.split_at(4 * H);
        let key = grouped_norm(key, &norm_key);
        let query = grouped_norm(streams, &norm_query);
        let mut gated = Vec::with_capacity(4 * H);
        for (k, q) in key.as_chunks::<H>().0.iter().zip(query.as_chunks::<H>().0) {
            let dot = bf16(k.iter().zip(q).map(|(a, b)| bf16(a * b)).sum::<f32>()) / (H as f32).sqrt();
            let gate = bf16(sigmoid(dot.signum() * dot.abs().max(1e-6).sqrt()));
            gated.extend(value.iter().map(|v| bf16(v * gate)));
        }
        let normalized = grouped_norm(&gated, &norm_conv);
        (gated, normalized)
    };
    if tokens >= 64 {
        let width = 4 * H;
        let span = tokens.div_ceil(if tokens >= 128 { 8 } else { 4 });
        let prepared = std::thread::scope(|scope| {
            let mut workers = Vec::new();
            for (pchunk, rchunk) in projected
                .chunks(span * 5 * H)
                .zip(streams.chunks(span * width))
            {
                workers.push(scope.spawn(move || {
                    pchunk
                        .as_chunks::<{ 5 * H }>()
                        .0
                        .iter()
                        .zip(rchunk.chunks_exact(width))
                        .map(|(p, r)| prepare_row(p, r))
                        .collect::<Vec<_>>()
                }));
            }
            workers
                .into_iter()
                .flat_map(|w| w.join().expect("PLE preparation worker"))
                .collect::<Vec<_>>()
        });
        // Seed each private ring with the original history and any intervening
        // rows still visible at the chunk boundary. Reuse the serial convolution.
        let last_history = std::thread::scope(|scope| {
            let mut workers = Vec::new();
            for (part, rchunk) in streams.chunks_mut(span * width).enumerate() {
                let first = part * span;
                let mut ring = history.to_vec();
                let slots = ring.len() / width;
                for (pos, (_, normalized)) in prepared[..first]
                    .iter()
                    .enumerate()
                    .skip(first.saturating_sub(slots))
                {
                    let slot = (start + pos) % slots * width;
                    ring[slot..slot + width].copy_from_slice(normalized);
                }
                let (prepared, conv) = (&prepared, &conv);
                workers.push(scope.spawn(move || {
                    for (i, dst) in rchunk.chunks_exact_mut(width).enumerate() {
                        let (gated, normalized) = &prepared[first + i];
                        let convolved =
                            causal_conv(normalized, conv, &mut ring, start + first + i, 3);
                        for ((x, &g), c) in dst.iter_mut().zip(gated).zip(convolved) {
                            *x = bf16(*x + bf16(g + c));
                        }
                    }
                    ring
                }));
            }
            workers
                .into_iter()
                .map(|w| w.join().expect("PLE convolution worker"))
                .last()
                .unwrap()
        });
        history.copy_from_slice(&last_history);
        return Ok(());
    }
    // Projections are independent; consume rows in causal order for the history.
    for (i, (projection, streams)) in projected
        .as_chunks::<{ 5 * H }>()
        .0
        .iter()
        .zip(streams.as_chunks_mut::<{ 4 * H }>().0)
        .enumerate()
    {
        let (gated, normalized) = prepare_row(projection, streams);
        let convolved = causal_conv(&normalized, &conv, history, start + i, 3);
        for ((x, g), c) in streams.iter_mut().zip(gated).zip(convolved) {
            *x = bf16(*x + bf16(g + c));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires GB10 and pinned RadixArk weights"]
    fn hyper_tile_matches_scalar_read_and_injection() {
        use super::super::ops::ResidualTile;
        use super::super::{Qwen4Config, Qwen4Weights};
        use bare_cuda::{CudaContext, CudaDevice};
        let d = std::env::var("BARE_QWEN4_DIR").unwrap();
        let path = std::path::Path::new(&d);
        let config = Qwen4Config::from_dir(path).unwrap();
        let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
        let ops = Ops::new(Qwen4Weights::open(path, &config).unwrap()).unwrap();
        for n in [1, 3, 5, 16] {
            let rows: Vec<_> = (0..n * 4 * H)
                .map(|i| bf16(((i * 13 + 7) as f32).sin()))
                .collect();
            let mut tile = ResidualTile::new(&ops, &rows).unwrap();
            // The scalar accumulator follows the same block order as the tile.
            let mut expected_rows = rows.clone();
            for block in ["attn", "mlp"] {
                let p = format!("model.language_model.layers.0.{block}_hyper_connection");
                let mut mixed = Vec::new();
                let actual = tile.read(&p).unwrap_or_else(|e| {
                    panic!("n={n} block={block} input_bytes={} rows={n}: {e}", rows.len() * 4)
                });
                for (offset, row) in expected_rows.as_chunks_mut::<{ 4 * H }>().0.iter_mut().enumerate() {
                    let (expected, gates) = hyper_read(&ops, &p, row, true).unwrap();
                    assert!(actual[offset] == expected, "{block} mixed, token {offset}");
                    mixed.push(actual[offset].clone());
                    inject(row, &expected, &gates);
                }
                tile.inject(&mixed.concat()).unwrap();
                assert!(tile.download().unwrap() == expected_rows, "{block} device residuals");
                assert!(tile.last_row().unwrap() == expected_rows[(n - 1) * 4 * H..]);
            }
        }
    }

    #[test]
    fn moe_route_keeps_index_order_for_ties_and_distinguishes_signed_zero() {
        let mut logits = [-0.0; 256];
        logits[255] = 0.0;
        let top = route(&logits);
        assert_eq!(top.map(|(i, _)| i), [255, 0, 1, 2, 3, 4, 5, 6]);
        assert!(top.iter().all(|&(_, weight)| weight.to_bits() == 0.125f32.to_bits()));
    }

    #[test]
    #[ignore = "requires GB10 and pinned RadixArk weights"]
    fn resident_moe_block_matches_staged_mix_experts_and_injection() {
        use super::super::ops::ResidualTile;
        use super::super::{Qwen4Config, Qwen4Weights};
        use bare_cuda::{CudaContext, CudaDevice};
        let d = std::env::var("BARE_QWEN4_DIR").unwrap();
        let path = std::path::Path::new(&d);
        let config = Qwen4Config::from_dir(path).unwrap();
        let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
        let ops = Ops::new(Qwen4Weights::open(path, &config).unwrap()).unwrap();
        let prefix = "model.language_model.layers.0.mlp";
        let hyper = "model.language_model.layers.0.mlp_hyper_connection";
        for n in [2, 5, 16] {
            let rows: Vec<_> = (0..n * 4 * H)
                .map(|i| match i / (4 * H) {
                    0 => -0.0,
                    1 => bf16(1e-23 * (i as f32).sin()),
                    _ => bf16(((i * 13 + 19) as f32).cos()),
                })
                .collect();
            let mut tile = ResidualTile::new(&ops, &rows).unwrap();
            let mut expected = Vec::new();
            let mut timings = [Vec::new(), Vec::new()];
            for rep in 0..22 {
                for pass in 0..2 {
                    let resident = (pass + rep) % 2;
                    tile.upload(&rows).unwrap();
                    let start = std::time::Instant::now();
                    if resident == 1 {
                        tile.apply_moe(hyper, prefix).unwrap();
                    } else {
                        let mixed = tile.read(hyper).unwrap();
                        tile.inject(&moe_batch(&ops, prefix, &mixed).unwrap()).unwrap();
                    }
                    ops.stream.synchronize().unwrap();
                    if rep != 0 {
                        timings[resident].push(start.elapsed());
                    } else if resident == 0 {
                        expected = tile.download().unwrap();
                    } else {
                        for (i, (a, b)) in tile.download().unwrap().iter().zip(&expected).enumerate() {
                            assert_eq!(a.to_bits(), b.to_bits(), "tile {n}, residual {i}");
                        }
                    }
                }
            }
            for times in &mut timings {
                times.sort_unstable();
            }
            eprintln!("MoE block {n}: staged {:?}, resident {:?}", timings[0][10], timings[1][10]);
        }
    }

    #[test]
    #[ignore = "requires GB10 and pinned RadixArk weights"]
    fn batched_moe_matches_individual_tokens() {
        use super::super::{Qwen4Config, Qwen4Weights};
        use bare_cuda::{CudaContext, CudaDevice};
        let d = std::env::var("BARE_QWEN4_DIR").unwrap();
        let path = std::path::Path::new(&d);
        let config = Qwen4Config::from_dir(path).unwrap();
        let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
        let ops = Ops::new(Qwen4Weights::open(path, &config).unwrap()).unwrap();
        let rows: Vec<Vec<f32>> = (0..16)
            .map(|t| {
                (0..H)
                    .map(|i| match t {
                        1 if i % 2 == 0 => -0.0,
                        1 => 0.0,
                        2 => bf16(1e-20 * ((i * 3 + t * 11) as f32).sin()),
                        _ => bf16(((i * 3 + t * 11) as f32).sin()),
                    })
                    .collect()
            })
            .collect();
        let prefix = "model.language_model.layers.0.mlp";
        let expected: Vec<_> = rows
            .iter()
            .flat_map(|x| moe_scalar(&ops, prefix, x).unwrap())
            .collect();
        for n in [1, 5, 16] {
            let logits = ops.moe_shared(prefix, &rows[..n]).unwrap();
            let shared = super::super::ops::download(ops.output.as_device_ptr(), n * H).unwrap();
            if n > 2 {
                assert!(shared[2 * H..3 * H].iter().any(|v| v.to_bits() == (-0.0f32).to_bits()));
            }
            for (t, x) in rows[..n].iter().enumerate() {
                let router = ops.linear(&format!("{prefix}.gate"), x).unwrap();
                for (i, &v) in router.iter().enumerate() {
                    assert_eq!(logits[t * 256 + i].to_bits(), v.to_bits(), "router {t}/{i}");
                }
                let gate = ops.linear(&format!("{prefix}.shared_expert_gate"), x).unwrap()[0];
                let gate = bf16(sigmoid(gate));
                let expert = mlp(&ops, &format!("{prefix}.shared_expert"), x).unwrap();
                for (i, &v) in expert.iter().enumerate() {
                    assert_eq!(
                        shared[t * H + i].to_bits(),
                        bf16(gate * v).to_bits(),
                        "shared {t}/{i}"
                    );
                }
            }
            let result = moe_batch(&ops, prefix, &rows[..n]).unwrap();
            assert_eq!(result.len(), n * H);
            for (i, (&a, &b)) in result.iter().zip(&expected).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "tile {n}, index {i}");
            }
            let elapsed = median(|| moe_batch(&ops, prefix, &rows[..n]).unwrap());
            eprintln!("MoE tile {n}, median {elapsed:?}");
        }
        let elapsed = median(|| moe_scalar(&ops, prefix, &rows[0]).unwrap());
        eprintln!("MoE scalar, median {elapsed:?}");
        // Exercise the far end of the persistent descriptor table as well.
        let last = "model.language_model.layers.39.mlp";
        let expected = moe_scalar(&ops, last, &rows[0]).unwrap();
        let actual = moe(&ops, last, &rows[0]).unwrap();
        for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "layer 39 output {i}");
        }
        // All tokens select the same eight experts, filling four-slot panels.
        let repeated = vec![rows[0].as_slice(); 16];
        let grouped = moe_batch(&ops, last, &repeated).unwrap();
        for token in grouped.as_chunks::<H>().0 {
            for (a, b) in token.iter().zip(&expected) {
                assert_eq!(a.to_bits(), b.to_bits(), "grouped layer 39");
            }
        }

        fn median<F: Fn() -> Vec<f32>>(f: F) -> std::time::Duration {
            let mut times = std::array::from_fn::<_, 21, _>(|_| {
                let start = std::time::Instant::now();
                std::hint::black_box(f());
                start.elapsed()
            });
            times.sort_unstable();
            times[10]
        }
    }

    #[test]
    fn ple_hash_selects_bigram_and_trigram_across_shards() {
        let offsets = std::array::from_fn::<_, 16, _>(|i| if i % 2 == 0 { 0 } else { 1_250_028 });
        let indices = ple_rows(&[3, 5, 7], &[1, 2, 4], &[101; 16], &offsets).unwrap();
        for (i, &row) in indices.iter().enumerate() {
            // bigram = 7 XOR 10 = 13; trigram = 13 XOR 12 = 1.
            assert_eq!(row as i64 - offsets[i], if i < 8 { 13 } else { 1 });
        }
        assert_eq!(
            ple_rows(&[99, 248044, 7], &[1, 2, 4], &[101; 16], &offsets).unwrap(),
            ple_rows(&[7], &[1, 2, 4], &[101; 16], &offsets).unwrap()
        );
    }

    #[test]
    fn hyper_inject_keeps_four_distinct_streams() {
        let mut streams: Vec<_> = (0..4).flat_map(|i| vec![i as f32; H]).collect();
        inject(&mut streams, &vec![2.; H], &[0., 0.5, 1., 2.]);
        for (h, expected) in streams.as_chunks::<H>().0.iter().zip([0., 2., 4., 7.]) {
            assert!(h.iter().all(|&x| x == expected));
        }
    }

    #[test]
    fn dilated_ple_convolution_survives_ring_wrap() {
        let mut ring = vec![0.; 10];
        for pos in 0usize..25 {
            let expected: f32 = [9, 6, 3, 0]
                .into_iter()
                .zip([1., 2., 3., 4.])
                .filter_map(|(lag, w)| pos.checked_sub(lag).map(|p| (p + 1) as f32 * w))
                .sum();
            assert_eq!(
                causal_conv(&[(pos + 1) as f32], &[1., 2., 3., 4.], &mut ring, pos, 3),
                [bf16(silu(expected))]
            );
        }
    }
}
