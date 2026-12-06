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

fn route(ops: &Ops, prefix: &str, x: &[f32]) -> Result<Vec<(usize, f32)>, String> {
    let logits = ops.linear(&format!("{prefix}.gate"), x)?;
    let mut order: Vec<_> = (0..256).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let max = logits[order[0]];
    let top = &order[..8];
    let den: f32 = top.iter().map(|&i| (logits[i] - max).exp()).sum();
    Ok(top
        .iter()
        .map(|&i| (i, bf16((logits[i] - max).exp() / den)))
        .collect())
}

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

pub(super) fn moe(ops: &Ops, prefix: &str, x: &[f32]) -> Result<Vec<f32>, String> {
    let mut routed = vec![0.0; H];
    for (i, weight) in route(ops, prefix, x)? {
        let expert = mlp(ops, &format!("{prefix}.experts.{i}"), x)?;
        for (sum, y) in routed.iter_mut().zip(expert) {
            *sum += weight * y;
        }
    }
    add_shared(ops, prefix, x, &mut routed)?;
    Ok(routed)
}

pub(super) fn moe_batch(ops: &Ops, prefix: &str, rows: &[Vec<f32>]) -> Result<Vec<f32>, String> {
    let mut projections = Vec::with_capacity(rows.len() * 8 * 3);
    let mut weights = Vec::with_capacity(rows.len() * 8);
    for x in rows {
        for (i, weight) in route(ops, prefix, x)? {
            for name in ["gate_proj", "up_proj", "down_proj"] {
                projections.push(ops.projection(&format!("{prefix}.experts.{i}.{name}"))?);
            }
            weights.push(weight);
        }
    }
    let mut result = ops.routed_batch(rows, &projections, &weights)?;
    for (x, out) in rows.iter().zip(result.as_chunks_mut::<H>().0) {
        add_shared(ops, prefix, x, out)?;
    }
    Ok(result)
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
    let indices = ple_rows(
        ids,
        &ints("layer_multipliers")?,
        &ints("ngram_heads_vocab_sizes")?,
        &ints("ngram_heads_offsets")?,
    )?;
    let scale = ops.scalar(&format!("{table}.weight_scale"))?;
    let mut rows = Vec::with_capacity(H);
    for row in indices {
        let shard = row / 1_250_028;
        let start = (row % 1_250_028) * 128;
        let data = ops
            .weights
            .archive
            .get(&format!("{table}.shard_{shard}.weight"))?
            .1
            .data;
        rows.extend(
            data[start..start + 128]
                .iter()
                .map(|&b| bf16(fp8_e4m3(b) * scale)),
        );
    }
    let key = grouped_norm(
        &ops.linear(&format!("{p}.key_proj"), &rows)?,
        &ops.vector(&format!("{p}.norm_key.weight"))?,
    );
    let query = grouped_norm(streams, &ops.vector(&format!("{p}.norm_query.weight"))?);
    let value = ops.linear(&format!("{p}.value_proj"), &rows)?;
    let mut gated = Vec::with_capacity(4 * H);
    for (k, q) in key.as_chunks::<H>().0.iter().zip(query.as_chunks::<H>().0) {
        let dot = bf16(k.iter().zip(q).map(|(a, b)| bf16(a * b)).sum::<f32>()) / (H as f32).sqrt();
        let gate = bf16(sigmoid(dot.signum() * dot.abs().max(1e-6).sqrt()));
        gated.extend(value.iter().map(|v| bf16(v * gate)));
    }
    let n = grouped_norm(&gated, &ops.vector(&format!("{p}.norm_conv.weight"))?);
    let convolved = causal_conv(
        &n,
        &ops.vector(&format!("{p}.conv1d.weight"))?,
        history,
        ids.len() - 1,
        3,
    );
    for ((x, g), c) in streams.iter_mut().zip(gated).zip(convolved) {
        *x = bf16(*x + bf16(g + c));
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
    #[ignore = "requires GB10 and pinned RadixArk weights"]
    fn batched_moe_matches_individual_tokens() {
        use super::super::{Qwen4Config, Qwen4Weights};
        use bare_cuda::{CudaContext, CudaDevice};
        let d = std::env::var("BARE_QWEN4_DIR").unwrap();
        let path = std::path::Path::new(&d);
        let config = Qwen4Config::from_dir(path).unwrap();
        let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
        let ops = Ops::new(Qwen4Weights::open(path, &config).unwrap()).unwrap();
        let rows: Vec<Vec<f32>> = (0..5)
            .map(|t| {
                (0..H)
                    .map(|i| bf16(((i * 3 + t * 11) as f32).sin()))
                    .collect()
            })
            .collect();
        let prefix = "model.language_model.layers.0.mlp";
        let result = moe_batch(&ops, prefix, &rows).unwrap();
        for (input, actual) in rows.iter().zip(result.as_chunks::<H>().0) {
            assert!(moe(&ops, prefix, input).unwrap().as_slice() == actual);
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
