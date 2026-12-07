#[cfg(test)]
use super::layers::causal_conv;
use super::ops::{bf16, bytes, download, norm, sigmoid, silu, GdnWeights, Ops, GDN_INPUT};
use bare_cuda::{copy_to_device_sync, DeviceBuffer};

#[path = "attention_state.rs"]
mod state;
pub(super) use state::QsaCheckpoint;

#[cfg(test)]
fn output_gate(state: f32, gate: f32) -> f32 {
    bf16(state * sigmoid(gate))
}

fn alloc(n: usize) -> Result<DeviceBuffer, String> {
    DeviceBuffer::alloc(n).map_err(|e| e.to_string())
}

pub(super) struct Gdn {
    conv: Vec<f32>,
    matrix: DeviceBuffer,
}

// Read the available taps directly from the projected tile and the incoming
// ring. Accumulate in causal_conv's tap order, with separate multiply/add and
// Rust's -0.0 sum identity. The 64 trailing slots are filled by prepare_input.
fn gdn_conv_tile(
    rows: &[[f32; GDN_INPUT]],
    weights: &[f32],
    history: &mut [f32],
    start: usize,
) -> Vec<f32> {
    let mut packed = vec![-0.; rows.len() * GDN_INPUT];
    let taps = weights.as_chunks::<8192>().0;
    for (i, dst) in packed.as_chunks_mut::<GDN_INPUT>().0.iter_mut().enumerate() {
        let pos = start + i;
        let source = |lag| -> &[f32] {
            if let Some(t) = i.checked_sub(lag) {
                &rows[t][..8192]
            } else {
                &history[((pos - lag) % 4) * 8192..][..8192]
            }
        };
        let y = &mut dst[..8192];
        if pos < 3 {
            for lag in (0..=pos).rev() {
                for ((sum, &w), &x) in y.iter_mut().zip(&taps[3 - lag]).zip(source(lag)) {
                    *sum += w * x;
                }
            }
        } else {
            let (a, b, c, d) = (source(3), source(2), source(1), source(0));
            for j in 0..8192 {
                let mut sum = -0.0;
                sum += taps[0][j] * a[j];
                sum += taps[1][j] * b[j];
                sum += taps[2][j] * c[j];
                sum += taps[3][j] * d[j];
                y[j] = sum;
            }
        }
        for v in y {
            *v = bf16(silu(*v));
        }
    }
    for (i, row) in rows.iter().enumerate().skip(rows.len().saturating_sub(4)) {
        history[((start + i) % 4) * 8192..][..8192].copy_from_slice(&row[..8192]);
    }
    packed
}

pub(super) enum ReplayLayer {
    Gdn {
        projected: Vec<f32>,
        prepared: Vec<f32>,
    },
    Qsa(Vec<QsaCheckpoint>),
}

impl Gdn {
    pub fn new(ops: &Ops) -> Result<Self, String> {
        let mut matrix = alloc(32 * 128 * 128 * 4)?;
        matrix.memset_zero(&ops.stream).map_err(|e| e.to_string())?;
        Ok(Self {
            conv: vec![0.; 4 * 8192],
            matrix,
        })
    }

    pub fn reset(&mut self, ops: &Ops) -> Result<(), String> {
        self.conv.fill(0.);
        self.matrix
            .memset_zero(&ops.stream)
            .map_err(|e| e.to_string())
    }

    #[cfg(test)]
    pub fn forward_tile(
        &mut self,
        ops: &Ops,
        p: &str,
        rows: &[Vec<f32>],
        start: usize,
    ) -> Result<Vec<Vec<f32>>, String> {
        self.forward_capturing(ops, p, rows, start, None)
    }

    pub fn forward_capturing(
        &mut self,
        ops: &Ops,
        p: &str,
        rows: &[Vec<f32>],
        start: usize,
        captured: Option<&mut Vec<ReplayLayer>>,
    ) -> Result<Vec<Vec<f32>>, String> {
        let dst = ops.output.as_device_ptr();
        self.forward_to(ops, p, ops.gdn_projections(p, rows)?, start, captured, dst)?;
        ops.stream.synchronize().map_err(|e| e.to_string())?;
        Ok(download(dst, rows.len() * 2048)?
            .as_chunks::<2048>()
            .0
            .iter()
            .map(|row| row.to_vec())
            .collect())
    }

    pub fn forward_compact(
        &mut self,
        ops: &Ops,
        p: &str,
        n: usize,
        start: usize,
        mixed: u64,
    ) -> Result<(), String> {
        let packed = ops.compact_gdn_projections(p, n, mixed)?;
        let (gates, history) = packed.split_at(n * 64);
        let weights = &ops.gdn_weights[p];
        let mut tail = vec![0.; n * 64 + 1];
        for (dst, row) in tail
            .as_chunks_mut::<64>()
            .0
            .iter_mut()
            .zip(gates.as_chunks::<64>().0)
        {
            let (a, b) = row.split_at(32);
            Self::prepare_tail(dst, weights, a, b);
        }
        let Some(prepared) = ops.prepare_conv(start, n, &self.conv, &weights.conv_by_tap, &tail)?
        else {
            let projected = download(ops.output.as_device_ptr(), n * GDN_INPUT)?;
            return self.forward_to(ops, p, projected, start, None, mixed);
        };
        for (i, row) in history.as_chunks::<8192>().0.iter().enumerate() {
            let slot = (start + n - 4 + i) % 4;
            self.conv[slot * 8192..][..8192].copy_from_slice(row);
        }
        let z = ops.output.as_device_ptr() + (n * GDN_INPUT * 4) as u64;
        ops.gdn_finish_prepared(p, n, prepared, z, self.matrix.as_device_ptr(), mixed)
    }

    pub fn forward_to(
        &mut self,
        ops: &Ops,
        p: &str,
        projected: Vec<f32>,
        start: usize,
        captured: Option<&mut Vec<ReplayLayer>>,
        dst: u64,
    ) -> Result<(), String> {
        let weights = &ops.gdn_weights[p];
        let data = projected.as_chunks::<GDN_INPUT>().0;
        let mut input = gdn_conv_tile(data, &weights.conv_by_tap, &mut self.conv, start);
        for (dst, row) in input.as_chunks_mut::<GDN_INPUT>().0.iter_mut().zip(data) {
            let (a, b) = row[8192..GDN_INPUT].split_at(32);
            Self::prepare_input(dst, weights, a, b);
        }
        ops.gdn_finish_tile(p, &input, self.matrix.as_device_ptr(), dst)?;
        if let Some(log) = captured {
            log.push(ReplayLayer::Gdn {
                projected,
                prepared: input,
            });
        }
        Ok(())
    }

    pub(super) fn replay_prefix(
        &mut self,
        ops: &Ops,
        start: usize,
        n: usize,
        projected: &[f32],
        prepared: &[f32],
    ) -> Result<(), String> {
        for (i, row) in projected
            .as_chunks::<GDN_INPUT>()
            .0
            .iter()
            .take(n)
            .enumerate()
        {
            let slot = (start + i) % 4 * 8192;
            self.conv[slot..slot + 8192].copy_from_slice(&row[..8192]);
        }
        ops.gdn_replay_state(&prepared[..n * GDN_INPUT], self.matrix.as_device_ptr())
    }

    fn prepare_input(u: &mut [f32], weights: &GdnWeights, a: &[f32], b: &[f32]) {
        for (i, h) in u[..4096].as_chunks_mut::<128>().0.iter_mut().enumerate() {
            let inv = (1e-6 + h.iter().map(|x| x * x).sum::<f32>()).sqrt().recip();
            let scale = if i < 16 { inv / 128f32.sqrt() } else { inv };
            for v in h {
                *v *= scale;
            }
        }
        Self::prepare_tail(&mut u[8192..], weights, a, b);
    }

    fn prepare_tail(tail: &mut [f32], weights: &GdnWeights, a: &[f32], b: &[f32]) {
        let (decay, beta) = tail.split_at_mut(32);
        for (i, value) in decay.iter_mut().enumerate() {
            let t = a[i] + weights.bias[i];
            let softplus = t.max(0.) + (-t.abs()).exp().ln_1p();
            *value = (weights.neg_exp_log[i] * softplus).exp();
        }
        for (dst, &x) in beta.iter_mut().zip(b) {
            *dst = bf16(sigmoid(x));
        }
    }

    // Independent scalar projections, convolution, recurrent kernel and host
    // gating for the bitwise oracle (including a one-row production tile).
    #[cfg(test)]
    fn forward_scalar(
        &mut self,
        ops: &Ops,
        p: &str,
        x: &[f32],
        pos: usize,
    ) -> Result<Vec<f32>, String> {
        let qkv = ops.linear(&format!("{p}.in_proj_qkv"), x)?;
        let a = ops.linear(&format!("{p}.in_proj_a"), x)?;
        let b = ops.linear(&format!("{p}.in_proj_b"), x)?;
        let z = ops.linear(&format!("{p}.in_proj_z"), x)?;
        let weights = &ops.gdn_weights[p];
        let mut input = causal_conv(&qkv, &weights.conv, &mut self.conv, pos, 1);
        input.resize(GDN_INPUT, 0.);
        Self::prepare_input(&mut input, weights, &a, &b);
        copy_to_device_sync(ops.input.as_device_ptr(), bytes(&input)).map_err(|e| e.to_string())?;
        ops.kernels
            .recurrent(
                &ops.stream,
                ops.input.as_device_ptr(),
                self.matrix.as_device_ptr(),
                ops.output.as_device_ptr(),
            )
            .map_err(|e| e.to_string())?;
        ops.stream.synchronize().map_err(|e| e.to_string())?;
        let y = download(ops.output.as_device_ptr(), 4096)?;
        let weight = ops.vector(&format!("{p}.norm.weight"))?;
        let gated: Vec<_> = y
            .as_chunks::<128>()
            .0
            .iter()
            .flat_map(|head| norm(head, &weight, 0.0))
            .zip(z)
            .map(|(state, gate)| output_gate(state, gate))
            .collect();
        ops.linear(&format!("{p}.out_proj"), &gated)
    }
}

#[cfg(test)]
#[test]
fn gdn_tile_convolution_matches_scalar_taps_and_history_bits() {
    let weights: Vec<f32> = (0..8192 * 4)
        .map(|i| bf16(((i * 3 % 101) as f32 - 51.0) / 113.0))
        .collect();
    let mut scalar = vec![0.; 8192 * 4];
    let mut tiled = scalar.clone();
    let mut pos = 0;
    for n in [2, 1, 5, 16, 3] {
        let rows: Vec<[f32; GDN_INPUT]> = (pos..pos + n)
            .map(|t| {
                std::array::from_fn(|i| match i % 23 {
                    0 => -0.0,
                    1 => 0.0,
                    _ => bf16(((i * 19 + t * 7) % 521) as f32 / 389.0 - 0.75),
                })
            })
            .collect();
        let packed = gdn_conv_tile(&rows, &super::ops::gdn_taps(&weights), &mut tiled, pos);
        assert_eq!(packed.len(), n * GDN_INPUT);
        for (i, row) in rows.iter().enumerate() {
            let expected = causal_conv(&row[..8192], &weights, &mut scalar, pos + i, 1);
            assert!(packed[i * GDN_INPUT..][..8192]
                .iter()
                .zip(expected)
                .all(|(a, e)| a.to_bits() == e.to_bits()));
        }
        assert!(tiled
            .iter()
            .zip(&scalar)
            .all(|(a, e)| a.to_bits() == e.to_bits()));
        pos += n;
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires GB10"]
fn gdn_device_gate_matches_host_bits() {
    use bare_cuda::qwen4_kernels::Qwen4Kernels;
    use bare_cuda::{CudaContext, CudaDevice, CudaStream};
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let kernels = Qwen4Kernels::load().unwrap();
    let stream = CudaStream::new().unwrap();
    let upload = |data: &[u8]| {
        let buf = alloc(data.len()).unwrap();
        copy_to_device_sync(buf.as_device_ptr(), data).unwrap();
        buf
    };
    let lut: Vec<_> = (0..=u16::MAX)
        .map(|w| sigmoid(f32::from_bits(u32::from(w) << 16)))
        .collect();
    let tiny = f32::from_bits(1 << 16);
    let mut weights: Vec<_> = (0..128)
        .map(|i| match i % 11 {
            0 => -0.,
            1 => tiny,
            2 => -tiny,
            _ => bf16((i as f32 - 51.5) / 18.0),
        })
        .collect();
    weights[0] = 0.5234375;
    let weights_bf16: Vec<_> = weights.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
    let n = 3;
    let mut state: Vec<_> = (0..4096 * n)
        .map(|i| match i % 13 {
            0 => 0.,
            1 => -0.,
            2 => tiny,
            3 => -tiny,
            _ => bf16(((i * 73 % 229) as f32 - 113.0) / 29.0),
        })
        .collect();
    let mut z: Vec<_> = (0..state.len())
        .map(|i| match i % 11 {
            0 => 0.,
            1 => -0.,
            2 => 100.,
            3 => -100.,
            4 => tiny,
            5 => -tiny,
            _ => bf16(((i * 13 % 711) as f32 - 350.0) / 31.0),
        })
        .collect();
    // Tiny squares are lost individually after the large first square. A
    // pairwise reduction would return BF16 0x40bd in channel zero.
    state[0] = 207. / 128.;
    state[1..128].fill(1. / 8192.);
    z[0] = 100.;
    let expected: Vec<_> = state
        .as_chunks::<128>()
        .0
        .iter()
        .flat_map(|h| norm(h, &weights, 0.))
        .zip(&z)
        .map(|(x, &z)| output_gate(x, z))
        .collect();
    assert_eq!(expected[0].to_bits(), 0x40be_0000);
    let yd = upload(bytes(&state));
    let zd = upload(bytes(&z));
    let wd = upload(bytes(&weights_bf16));
    let sd = upload(bytes(&lut));
    kernels
        .gdn_gate(
            &stream, n as u32, yd.as_device_ptr(), zd.as_device_ptr(),
            wd.as_device_ptr(), sd.as_device_ptr(),
        )
        .unwrap();
    stream.synchronize().unwrap();
    let actual = download(yd.as_device_ptr(), state.len()).unwrap();
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), e.to_bits(), "gated element {i}: {a} != {e}");
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires GB10 and pinned RadixArk weights"]
fn gdn_tile_matches_decode_outputs_and_continuation_state_bitwise() {
    use super::ops::PREFILL_TILE;
    use super::{Qwen4Config, Qwen4Weights};
    use bare_cuda::{CudaContext, CudaDevice};

    fn assert_bits(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(a.to_bits(), e.to_bits(), "element {i}: {a} != {e}");
        }
    }

    let dir = std::env::var("BARE_QWEN4_DIR").unwrap();
    let path = std::path::Path::new(&dir);
    let cfg = Qwen4Config::from_dir(path).unwrap();
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let ops = Ops::new(Qwen4Weights::open(path, &cfg).unwrap()).unwrap();
    let prefix = "model.language_model.layers.0.linear_attn";
    let mut scalar = Gdn::new(&ops).unwrap();
    let mut tiled = Gdn::new(&ops).unwrap();
    let mut start = 0;
    for n in [2, PREFILL_TILE, 5, 1, PREFILL_TILE, PREFILL_TILE, 1, 1, 1, 1] {
        let rows: Vec<Vec<_>> = (start..start + n)
            .map(|t| {
                (0..2048)
                    .map(|d| bf16(((7 * t + d + 1) as f32).sin()))
                    .collect()
            })
            .collect();
        let now = std::time::Instant::now();
        let expected: Vec<_> = rows
            .iter()
            .enumerate()
            .map(|(i, row)| scalar.forward_scalar(&ops, prefix, row, start + i).unwrap())
            .collect();
        let scalar_time = now.elapsed();
        let now = std::time::Instant::now();
        let actual = tiled.forward_tile(&ops, prefix, &rows, start).unwrap();
        eprintln!("GDN {n} rows: scalar {scalar_time:?}, tile {:?}", now.elapsed());
        assert_eq!(actual.len(), n);
        for (a, e) in actual.iter().zip(expected) {
            assert_bits(a, &e);
        }
        assert_bits(&tiled.conv, &scalar.conv);
        assert_bits(
            &download(tiled.matrix.as_device_ptr(), 4096 * 128).unwrap(),
            &download(scalar.matrix.as_device_ptr(), 4096 * 128).unwrap(),
        );
        if n == 1 {
            let now = std::time::Instant::now();
            for name in ["qkv", "a", "b", "z"] {
                ops.linear(&format!("{prefix}.in_proj_{name}"), &rows[0]).unwrap();
            }
            let separate = now.elapsed();
            let now = std::time::Instant::now();
            ops.gdn_projections(prefix, &rows).unwrap();
            eprintln!("GDN decode input projections: separate {separate:?}, combined {:?}", now.elapsed());
        }
        start += n;
    }
}

// For text, all three multimodal position axes are identical. The indexer
// uses the very same 64 rotary channels as ordinary attention.
fn rotary(x: &mut [f32], pos: usize) {
    for d in 0..32 {
        let phase = pos as f32 * 10_000_000f32.powf(-(d as f32) / 32.);
        let (s, c) = phase.sin_cos();
        let (s, c) = (bf16(s), bf16(c));
        let (a, b) = (x[d], x[d + 32]);
        x[d] = bf16(bf16(a * c) - bf16(b * s));
        x[d + 32] = bf16(bf16(b * c) + bf16(a * s));
    }
}

fn norm_rope(x: &[f32], weight: &[f32], pos: usize) -> Vec<f32> {
    let mut out = norm(x, weight, 1.);
    rotary(&mut out, pos);
    out
}

const QSA_ROW: usize = 8192 + 512 + 512 + 640;
const QSA_ID_STRIDE: usize = 2052; // each sparse ID row starts at an int4 boundary

#[cfg(test)]
fn qsa_norm_heads(x: &[f32], stride: usize, weight: &[f32], pos: usize) -> Vec<f32> {
    x.chunks_exact(stride)
        .flat_map(|h| norm_rope(&h[..weight.len()], weight, pos))
        .collect()
}

// The query heads, KV heads and sparse index queries rotate at the same
// position. Generate the same rounded coefficients just once for this row.
fn rotary_coefficients(pos: usize) -> [(f32, f32); 32] {
    std::array::from_fn(|d| {
        let phase = pos as f32 * 10_000_000f32.powf(-(d as f32) / 32.);
        let (s, c) = phase.sin_cos();
        (bf16(s), bf16(c))
    })
}

fn append_normalized_heads(x: &[f32], stride: usize, weight: &[f32], coefficients: &[(f32, f32); 32], dst: &mut Vec<f32>) {
    for head in x.chunks_exact(stride) {
        let mut out = norm(&head[..weight.len()], weight, 1.);
        for (d, &(s, c)) in coefficients.iter().enumerate() {
            let (a, b) = (out[d], out[d + 32]);
            out[d] = bf16(bf16(a * c) - bf16(b * s));
            out[d + 32] = bf16(bf16(b * c) + bf16(a * s));
        }
        dst.extend_from_slice(&out);
    }
}

#[cfg(test)]
fn qsa_gate(out: &mut [f32], qgate: &[f32]) {
    for (v, g) in out
        .iter_mut()
        .zip(qgate.as_chunks::<512>().0.iter().flat_map(|h| &h[256..]))
    {
        *v = bf16(*v * bf16(sigmoid(*g)));
    }
}

pub(super) struct Qsa {
    keys: DeviceBuffer,
    values: DeviceBuffer,
    scores: DeviceBuffer,
    ids: DeviceBuffer,
    #[cfg(test)]
    dense_ids: DeviceBuffer,
    group_sum: Vec<f32>,
    compressed: DeviceBuffer,
    index_query: DeviceBuffer,
}

impl Qsa {
    /// Byte sizes of the per-layer score, selected-position and index-query buffers.
    pub(super) fn scratch_sizes(context: usize) -> [usize; 3] {
        let visible = context.min(2051);
        let tile = context.min(super::ops::PREFILL_TILE);
        [
            (visible * 16 * tile).max(context / 4) * 4,
            QSA_ID_STRIDE * tile * 4,
            512 * tile * 4,
        ]
    }

    pub fn new(context: usize) -> Result<Self, String> {
        let [score_bytes, id_bytes, query_bytes] = Self::scratch_sizes(context);
        #[cfg(test)]
        let dense_ids = {
            let visible = context.min(2051);
            let ids = alloc(visible * 4)?;
            let consecutive: Vec<i32> = (0..visible as i32).collect();
            copy_to_device_sync(ids.as_device_ptr(), bytes(&consecutive))
                .map_err(|e| e.to_string())?;
            ids
        };
        Ok(Self {
            keys: alloc(context * 512 * 2)?,
            values: alloc(context * 512 * 2)?,
            // Reuse attention scores for index selection before attention starts.
            scores: alloc(score_bytes)?,
            ids: alloc(id_bytes)?,
            #[cfg(test)]
            dense_ids,
            group_sum: vec![0.; 128],
            compressed: alloc(context / 4 * 128 * 2)?,
            index_query: alloc(query_bytes)?,
        })
    }

    pub fn reset(&mut self) {
        // Positions delimit the valid cache prefix. Each complete group is
        // overwritten before it becomes visible again.
        self.group_sum.fill(0.);
    }

    fn accumulate_key(&mut self, key: &[f32]) {
        for (sum, k) in self.group_sum.iter_mut().zip(key) {
            *sum += k;
        }
    }

    fn finish_group(&mut self, weight: &[f32], pos: usize) -> Result<(), String> {
        let mean: Vec<_> = self.group_sum.iter().map(|v| bf16(v * 0.25)).collect();
        let key = norm_rope(&mean, weight, pos - 3);
        let packed: Vec<_> = key.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        copy_to_device_sync(
            self.compressed.as_device_ptr() + ((pos / 4) * 256) as u64,
            bytes(&packed),
        )
        .map_err(|e| e.to_string())?;
        self.group_sum.fill(0.);
        Ok(())
    }

    #[cfg(test)]
    fn visible(
        &self,
        kernels: &bare_cuda::qwen4_kernels::Qwen4Kernels,
        stream: &bare_cuda::CudaStream,
        query: &[f32],
        pos: usize,
    ) -> Result<(u64, usize), String> {
        let groups = (pos + 1) / 4;
        if groups <= 512 {
            return Ok((self.dense_ids.as_device_ptr(), pos + 1));
        }
        let tail = (pos + 1) % 4;
        copy_to_device_sync(self.index_query.as_device_ptr(), bytes(query))
            .map_err(|e| e.to_string())?;
        kernels
            .qsa_select(
                stream,
                1,
                groups as u32,
                tail as u32,
                self.index_query.as_device_ptr(),
                self.compressed.as_device_ptr(),
                self.scores.as_device_ptr(),
                self.ids.as_device_ptr(),
            )
            .map_err(|e| e.to_string())?;
        Ok((self.ids.as_device_ptr(), 2048 + tail))
    }

    #[cfg(test)]
    fn select(
        &mut self,
        ops: &Ops,
        p: &str,
        x: &[f32],
        pos: usize,
    ) -> Result<(u64, usize), String> {
        let qk = ops.linear(&format!("{p}.index_qk_proj"), x)?;
        self.accumulate_key(&qk[512..]);
        if pos % 4 == 3 {
            self.finish_group(&ops.vector(&format!("{p}.k_layernorm.weight"))?, pos)?;
        }
        let mut query = Vec::new();
        if (pos + 1) / 4 > 512 {
            let w = ops.vector(&format!("{p}.q_layernorm.weight"))?;
            query = qsa_norm_heads(&qk[..512], 128, &w, pos);
        }
        self.visible(&ops.kernels, &ops.stream, &query, pos)
    }

    // Independent serial projection/attention oracle for the grouped path.
    #[cfg(test)]
    fn forward(
        &mut self,
        ops: &Ops,
        p: &str,
        x: &[f32],
        pos: usize,
    ) -> Result<Vec<f32>, String> {
        let qgate = ops.linear(&format!("{p}.q_proj"), x)?;
        let weight = ops.vector(&format!("{p}.q_norm.weight"))?;
        let q = qsa_norm_heads(&qgate, 512, &weight, pos);
        let k = ops.linear(&format!("{p}.k_proj"), x)?;
        let weight = ops.vector(&format!("{p}.k_norm.weight"))?;
        let k = qsa_norm_heads(&k, 256, &weight, pos);
        let v = ops.linear(&format!("{p}.v_proj"), x)?;
        for (cache, row) in [(&self.keys, k), (&self.values, v)] {
            let packed: Vec<_> = row.iter().map(|f| (f.to_bits() >> 16) as u16).collect();
            copy_to_device_sync(cache.as_device_ptr() + (pos * 1024) as u64, bytes(&packed))
                .map_err(|e| e.to_string())?;
        }
        let (ids, count) = self.select(ops, &format!("{p}.indexer"), x, pos)?;
        copy_to_device_sync(ops.input.as_device_ptr(), bytes(&q)).map_err(|e| e.to_string())?;
        ops.kernels
            .attention(
                &ops.stream,
                count as u32,
                ids,
                ops.input.as_device_ptr(),
                self.keys.as_device_ptr(),
                self.values.as_device_ptr(),
                self.scores.as_device_ptr(),
                ops.output.as_device_ptr(),
            )
            .map_err(|e| e.to_string())?;
        ops.stream.synchronize().map_err(|e| e.to_string())?;
        let mut out = download(ops.output.as_device_ptr(), 4096)?;
        qsa_gate(&mut out, &qgate);
        ops.linear(&format!("{p}.o_proj"), &out)
    }

    #[cfg(test)]
    pub fn forward_tile(
        &mut self,
        ops: &Ops,
        p: &str,
        rows: &[Vec<f32>],
        start: usize,
    ) -> Result<Vec<Vec<f32>>, String> {
        self.forward_capturing(ops, p, rows, start, None)
    }

    pub fn forward_capturing(
        &mut self,
        ops: &Ops,
        p: &str,
        rows: &[Vec<f32>],
        start: usize,
        captured: Option<&mut Vec<ReplayLayer>>,
    ) -> Result<Vec<Vec<f32>>, String> {
        let n = rows.len();
        if !(1..=super::ops::PREFILL_TILE).contains(&n) || rows.iter().any(|r| r.len() != 2048) {
            return Err("invalid QSA tile".into());
        }
        // The largest input/output pair (2048 + QSA_ROW per token) fits the
        // existing logits buffer. All three stages reuse that shared workspace.
        let workspace = ops.output.as_device_ptr();
        let input: Vec<_> = rows.concat();
        let projected_ptr = workspace + bytes(&input).len() as u64;
        copy_to_device_sync(workspace, bytes(&input)).map_err(|e| e.to_string())?;
        let weights = ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"]
            .map(|w| ops.weight_ptr(&format!("{p}.{w}.weight")));
        ops.kernels
            .qsa_projections(&ops.stream, n as u32, workspace, weights, projected_ptr)
            .map_err(|e| e.to_string())?;
        let q_norm = ops.vector(&format!("{p}.q_norm.weight"))?;
        let k_norm = ops.vector(&format!("{p}.k_norm.weight"))?;
        let index_q_norm = ops.vector(&format!("{p}.indexer.q_layernorm.weight"))?;
        let index_k_norm = ops.vector(&format!("{p}.indexer.k_layernorm.weight"))?;
        let bounded = |v: &f32| (v.to_bits() & 0x7fff_ffff) <= 0x4f80_0000;
        const TAIL: usize = QSA_ROW - 8192;
        let compact_allowed = n >= 128 && q_norm.iter().all(bounded);
        if compact_allowed {
            // Write packed fields and per-head guard bits into the consumed input.
            debug_assert!(n * (TAIL + 16) <= input.len());
            ops.kernels
                .pack_qsa_fields(&ops.stream, n as u32, projected_ptr, workspace)
                .map_err(|e| e.to_string())?;
        }
        ops.stream.synchronize().map_err(|e| e.to_string())?;
        let packed = if compact_allowed {
            download(workspace, n * (TAIL + 16))?
        } else {
            Vec::new()
        };
        let device_query = compact_allowed && packed[n * TAIL..].iter().all(|v| v.to_bits() == 0);
        let (fields, stride) = if device_query {
            (packed, TAIL)
        } else {
            (download(projected_ptr, n * QSA_ROW)?, QSA_ROW)
        };
        let mut coeff = Vec::new();
        let mut queries = Vec::with_capacity(n * 4096);
        let mut ks = Vec::with_capacity(n * 512);
        let mut vs = Vec::with_capacity(n * 512);
        let mut index_queries = Vec::new();
        let mut checkpoints = Vec::new();
        for (t, row) in fields[..n * stride].chunks_exact(stride).enumerate() {
            let pos = start + t;
            let coefficients = rotary_coefficients(pos);
            if device_query {
                coeff.extend(coefficients.iter().map(|&(s, c)| [s, c]));
            } else {
                append_normalized_heads(&row[..8192], 512, &q_norm, &coefficients, &mut queries);
            }
            let tail = &row[stride - TAIL..];
            let mut k = Vec::with_capacity(512);
            append_normalized_heads(&tail[..512], 256, &k_norm, &coefficients, &mut k);
            ks.extend(k.iter().map(|v| (v.to_bits() >> 16) as u16));
            vs.extend(tail[512..1024].iter().map(|v| (v.to_bits() >> 16) as u16));
            let qk = &tail[1024..];
            self.accumulate_key(&qk[512..]);
            if pos % 4 == 3 {
                self.finish_group(&index_k_norm, pos)?;
            }
            if captured.is_some() {
                checkpoints.push(self.checkpoint());
            }
            if (pos + 1) / 4 > 512 {
                append_normalized_heads(&qk[..512], 128, &index_q_norm, &coefficients, &mut index_queries);
            }
        }
        if let Some(log) = captured {
            log.push(ReplayLayer::Qsa(checkpoints));
        }
        for (cache, data) in [(&self.keys, &ks), (&self.values, &vs)] {
            copy_to_device_sync(cache.as_device_ptr() + (start * 1024) as u64, bytes(data))
                .map_err(|e| e.to_string())?;
        }
        let query_ptr = ops.qsa_query_scratch();
        if device_query {
            // Reuse the consumed projection input; the projected gates remain intact.
            let norm_ptr = workspace + bytes(&coeff).len() as u64;
            debug_assert!(norm_ptr + bytes(&q_norm).len() as u64 <= projected_ptr);
            copy_to_device_sync(workspace, bytes(&coeff)).map_err(|e| e.to_string())?;
            copy_to_device_sync(norm_ptr, bytes(&q_norm)).map_err(|e| e.to_string())?;
            ops.kernels
                .prepare_query_heads(
                    &ops.stream,
                    n as u32,
                    projected_ptr,
                    workspace,
                    norm_ptr,
                    query_ptr,
                )
                .map_err(|e| e.to_string())?;
        } else {
            copy_to_device_sync(query_ptr, bytes(&queries)).map_err(|e| e.to_string())?;
        }
        let workspace = query_ptr;
        let sparse = index_queries.len() / 512;
        if sparse > 0 {
            let query = self.index_query.as_device_ptr();
            copy_to_device_sync(query, bytes(&index_queries)).map_err(|e| e.to_string())?;
            // At very long contexts, sub-batch only the selection to stay
            // within the same attention-score allocation.
            let max_groups = (start + n) / 4;
            let chunk = self.scores.len_bytes() / 4 / max_groups;
            for first in (0..sparse).step_by(chunk) {
                let t = n - sparse + first;
                let len = start + t + 1;
                ops.kernels
                    .qsa_select(
                        &ops.stream,
                        chunk.min(sparse - first) as u32,
                        (len / 4) as u32,
                        (len % 4) as u32,
                        query + (first * 512 * 4) as u64,
                        self.compressed.as_device_ptr(),
                        self.scores.as_device_ptr(),
                        self.ids.as_device_ptr() + (t * QSA_ID_STRIDE * 4) as u64,
                    )
                    .map_err(|e| e.to_string())?;
            }
        }
        let out_ptr = workspace + (n * 4096 * 4) as u64;
        ops.kernels
            .attention_rows(
                &ops.stream,
                n as u32,
                start as i32,
                (start + n).min(2051) as u32,
                self.ids.as_device_ptr(),
                workspace,
                self.keys.as_device_ptr(),
                self.values.as_device_ptr(),
                self.scores.as_device_ptr(),
                out_ptr,
            )
            .map_err(|e| e.to_string())?;
        ops.qsa_gate(n, out_ptr, projected_ptr)?;
        // GDN and QSA both project 4096 -> 2048 with the same dense BF16 order.
        ops.kernels
            .gdn_out_proj(
                &ops.stream,
                n as u32,
                out_ptr,
                ops.weight_ptr(&format!("{p}.o_proj.weight")),
                workspace,
            )
            .map_err(|e| e.to_string())?;
        ops.stream.synchronize().map_err(|e| e.to_string())?;
        Ok(download(workspace, n * 2048)?
            .as_chunks::<2048>().0.iter()
            .map(|row| row.to_vec())
            .collect())
    }
}

// Scores span complete, observed groups only. Equal scores prefer the earlier
// group; the incomplete group's tokens are always visible outside the budget.
#[cfg(test)]
fn selected_positions(scores: &mut [(usize, f32)], pos: usize) -> Vec<i32> {
    scores.select_nth_unstable_by(512, |(ia, a), (ib, b)| b.total_cmp(a).then(ia.cmp(ib)));
    let mut chosen: Vec<_> = scores[..512].iter().map(|&(i, _)| i as i32).collect();
    chosen.sort_unstable();
    let mut indices: Vec<_> = chosen.into_iter().flat_map(|g| 4 * g..4 * g + 4).collect();
    indices.extend(((pos + 1) / 4 * 4) as i32..=pos as i32);
    indices
}

#[cfg(test)]
#[path = "qsa_tile_tests.rs"]
mod qsa_tile_tests;

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "requires GB10"]
    fn qsa_reset_discards_sparse_ids_completed_keys_and_partial_sum() {
        use super::*;
        use bare_cuda::qwen4_kernels::Qwen4Kernels;
        use bare_cuda::{CudaContext, CudaDevice, CudaStream};
        let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
        let kernels = Qwen4Kernels::load().unwrap();
        let stream = CudaStream::new().unwrap();
        let mut state = Qsa::new(2055).unwrap();
        for selected_group in [512, 511] {
            let (dense, n) = state.visible(&kernels, &stream, &[], 2050).unwrap();
            let dense_ids: Vec<_> = download(dense, n)
                .unwrap()
                .into_iter()
                .map(|w| w.to_bits())
                .collect();
            assert_eq!(dense_ids, (0..2051).collect::<Vec<_>>());
            for g in 0..513 {
                let mut key = [0.; 128];
                // Nonrotary dimension, so different group phases do not matter.
                key[70] = if g == selected_group { 1. } else { -1. };
                for _ in 0..4 {
                    state.accumulate_key(&key);
                }
                state.finish_group(&[0.; 128], g * 4 + 3).unwrap();
            }
            let mut query = [0.; 512];
            query[70] = 1.;
            let (ids, n) = state.visible(&kernels, &stream, &query, 2054).unwrap();
            stream.synchronize().unwrap();
            let got: Vec<_> = download(ids, n)
                .unwrap()
                .into_iter()
                .map(|w| w.to_bits())
                .collect();
            let expected: Vec<_> = (0..511 * 4)
                .chain(selected_group * 4..selected_group * 4 + 4)
                .chain(2052..2055)
                .map(|p| p as u32)
                .collect();
            assert_eq!(got, expected);
            state.accumulate_key(&[100.; 128]);
            state.reset();
            assert!(state.group_sum.iter().all(|v| v.to_bits() == 0));
        }
    }
    #[test]
    fn sparse_index_respects_budget_ties_and_partial_group() {
        let mut scores: Vec<_> = (0..513)
            .rev()
            .map(|i| (i, if i == 512 { 2.0 } else { 1.0 }))
            .collect();
        for tail in 0..4 {
            let pos = 513 * 4 + tail - 1;
            let positions = super::selected_positions(&mut scores, pos);
            let expected: Vec<_> = (0..511 * 4).chain(512 * 4..=pos as i32).collect();
            assert_eq!(positions, expected);
        }
    }
    #[test]
    fn zero_gdn_output_gate_preserves_half_the_normalized_state() {
        assert_eq!(super::output_gate(2.0, 0.0), 1.0);
    }
}
