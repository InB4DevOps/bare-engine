use super::layers::causal_conv;
use super::ops::{bf16, bytes, download, norm, sigmoid, Ops, GDN_ROW};
use bare_cuda::{copy_to_device_sync, DeviceBuffer};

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

    pub fn forward_tile(
        &mut self,
        ops: &Ops,
        p: &str,
        rows: &[Vec<f32>],
        start: usize,
    ) -> Result<Vec<Vec<f32>>, String> {
        if let [x] = rows {
            let qkv = ops.linear(&format!("{p}.in_proj_qkv"), x)?;
            let a = ops.linear(&format!("{p}.in_proj_a"), x)?;
            let b = ops.linear(&format!("{p}.in_proj_b"), x)?;
            let z = ops.linear(&format!("{p}.in_proj_z"), x)?;
            return Ok(vec![self.advance(ops, p, start, &qkv, &a, &b, &z)?]);
        }
        let projected = ops.gdn_projections(p, rows)?;
        projected
            .as_chunks::<GDN_ROW>()
            .0
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let (qkv, rest) = row.split_at(8192);
                let (a, rest) = rest.split_at(32);
                let (b, z) = rest.split_at(32);
                self.advance(ops, p, start + i, qkv, a, b, z)
            })
            .collect()
    }

    // Both projection paths supply the same four checkpoint tensors.
    #[allow(clippy::too_many_arguments)]
    fn advance(
        &mut self,
        ops: &Ops,
        p: &str,
        pos: usize,
        qkv: &[f32],
        a: &[f32],
        b: &[f32],
        z: &[f32],
    ) -> Result<Vec<f32>, String> {
        let mut u = causal_conv(
            qkv,
            &ops.vector(&format!("{p}.conv1d.weight"))?,
            &mut self.conv,
            pos,
            1,
        );
        for (i, h) in u[..4096].as_chunks_mut::<128>().0.iter_mut().enumerate() {
            let inv = (1e-6 + h.iter().map(|x| x * x).sum::<f32>()).sqrt().recip();
            let scale = if i < 16 { inv / 128f32.sqrt() } else { inv };
            for v in h {
                *v *= scale;
            }
        }
        let bias = ops.vector(&format!("{p}.dt_bias"))?;
        let log = ops.vector(&format!("{p}.A_log"))?;
        for i in 0..32 {
            let t = a[i] + bias[i];
            let softplus = t.max(0.) + (-t.abs()).exp().ln_1p();
            u.push((-log[i].exp() * softplus).exp());
        }
        u.extend(b.iter().map(|&b| bf16(sigmoid(b))));
        copy_to_device_sync(ops.input.as_device_ptr(), bytes(&u)).map_err(|e| e.to_string())?;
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
            .flat_map(|h| norm(h, &weight, 0.0))
            .zip(z)
            .map(|(a, &b)| output_gate(a, b))
            .collect();
        ops.linear(&format!("{p}.out_proj"), &gated)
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

pub(super) struct Qsa {
    keys: DeviceBuffer,
    values: DeviceBuffer,
    scores: DeviceBuffer,
    ids: DeviceBuffer,
    group_sum: Vec<f32>,
    compressed: Vec<u16>,
}

impl Qsa {
    pub fn new(context: usize) -> Result<Self, String> {
        let visible = context.min(2051);
        Ok(Self {
            keys: alloc(context * 512 * 2)?,
            values: alloc(context * 512 * 2)?,
            scores: alloc(visible * 16 * 4)?,
            ids: alloc(visible * 4)?,
            group_sum: vec![0.; 128],
            compressed: Vec::with_capacity(context / 4 * 128),
        })
    }

    pub fn reset(&mut self) {
        self.group_sum.fill(0.);
        self.compressed.clear();
    }

    fn select(&mut self, ops: &Ops, p: &str, x: &[f32], pos: usize) -> Result<Vec<i32>, String> {
        let qk = ops.linear(&format!("{p}.index_qk_proj"), x)?;
        for (sum, k) in self.group_sum.iter_mut().zip(&qk[512..]) {
            *sum += k;
        }
        if pos % 4 == 3 {
            let mean: Vec<_> = self.group_sum.iter().map(|v| bf16(v * 0.25)).collect();
            let key = norm_rope(
                &mean,
                &ops.vector(&format!("{p}.k_layernorm.weight"))?,
                pos - 3,
            );
            self.compressed
                .extend(key.iter().map(|x| (x.to_bits() >> 16) as u16));
            self.group_sum.fill(0.);
        }
        if self.compressed.len() <= 512 * 128 {
            return Ok((0..=pos as i32).collect());
        }
        let w = ops.vector(&format!("{p}.q_layernorm.weight"))?;
        let qs: Vec<_> = qk[..512]
            .as_chunks::<128>()
            .0
            .iter()
            .map(|q| norm_rope(q, &w, pos))
            .collect();
        let mut scores: Vec<_> = self
            .compressed
            .as_chunks::<128>()
            .0
            .iter()
            .enumerate()
            .map(|(i, k)| {
                let score: f32 = qs
                    .iter()
                    .map(|q| {
                        q.iter()
                            .zip(k)
                            .map(|(v, &b)| v * f32::from_bits(u32::from(b) << 16))
                            .sum::<f32>()
                            .max(0.)
                    })
                    .sum();
                (i, score)
            })
            .collect();
        Ok(selected_positions(&mut scores, pos))
    }

    pub fn forward(
        &mut self,
        ops: &Ops,
        p: &str,
        x: &[f32],
        pos: usize,
    ) -> Result<Vec<f32>, String> {
        let qgate = ops.linear(&format!("{p}.q_proj"), x)?;
        let weight = ops.vector(&format!("{p}.q_norm.weight"))?;
        let q: Vec<_> = qgate
            .as_chunks::<512>()
            .0
            .iter()
            .flat_map(|h| norm_rope(&h[..256], &weight, pos))
            .collect();
        let k = ops.linear(&format!("{p}.k_proj"), x)?;
        let weight = ops.vector(&format!("{p}.k_norm.weight"))?;
        let k: Vec<_> = k
            .as_chunks::<256>()
            .0
            .iter()
            .flat_map(|h| norm_rope(h, &weight, pos))
            .collect();
        let v = ops.linear(&format!("{p}.v_proj"), x)?;
        for (cache, row) in [(&self.keys, k), (&self.values, v)] {
            let packed: Vec<_> = row.iter().map(|f| (f.to_bits() >> 16) as u16).collect();
            copy_to_device_sync(cache.as_device_ptr() + (pos * 1024) as u64, bytes(&packed))
                .map_err(|e| e.to_string())?;
        }
        let ids = self.select(ops, &format!("{p}.indexer"), x, pos)?;
        copy_to_device_sync(self.ids.as_device_ptr(), bytes(&ids)).map_err(|e| e.to_string())?;
        copy_to_device_sync(ops.input.as_device_ptr(), bytes(&q)).map_err(|e| e.to_string())?;
        ops.kernels
            .attention(
                &ops.stream,
                ids.len() as u32,
                self.ids.as_device_ptr(),
                ops.input.as_device_ptr(),
                self.keys.as_device_ptr(),
                self.values.as_device_ptr(),
                self.scores.as_device_ptr(),
                ops.output.as_device_ptr(),
            )
            .map_err(|e| e.to_string())?;
        ops.stream.synchronize().map_err(|e| e.to_string())?;
        let mut out = download(ops.output.as_device_ptr(), 4096)?;
        for (v, g) in out
            .iter_mut()
            .zip(qgate.as_chunks::<512>().0.iter().flat_map(|h| &h[256..]))
        {
            *v = bf16(*v * bf16(sigmoid(*g)));
        }
        ops.linear(&format!("{p}.o_proj"), &out)
    }
}

// Scores span complete, observed groups only. Equal scores prefer the earlier
// group; the incomplete group's tokens are always visible outside the budget.
fn selected_positions(scores: &mut [(usize, f32)], pos: usize) -> Vec<i32> {
    scores.select_nth_unstable_by(512, |(ia, a), (ib, b)| b.total_cmp(a).then(ia.cmp(ib)));
    let mut chosen: Vec<_> = scores[..512].iter().map(|&(i, _)| i as i32).collect();
    chosen.sort_unstable();
    let mut indices: Vec<_> = chosen.into_iter().flat_map(|g| 4 * g..4 * g + 4).collect();
    indices.extend(((pos + 1) / 4 * 4) as i32..=pos as i32);
    indices
}

#[cfg(test)]
mod tests {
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
