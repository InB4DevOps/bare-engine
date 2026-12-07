//! Device-resident projections for prefill tiles and speculative verifier rows.
use std::collections::HashMap;

use super::weights::{visit_text_tensors, Qwen4Weights};
use crate::DType;
use bare_cuda::qwen4_kernels::{ExpertProjection, ExpertSchedule, Qwen4Kernels};
use bare_cuda::{copy_from_device_sync, copy_to_device_sync, CudaStream, DeviceBuffer};

pub(super) fn bf16(x: f32) -> f32 {
    let b = x.to_bits();
    f32::from_bits(b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff0000)
}

pub(super) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
pub(super) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

pub(super) fn norm(x: &[f32], weight: &[f32], offset: f32) -> Vec<f32> {
    let inv = (1e-6 + x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32)
        .sqrt()
        .recip();
    x.iter()
        .zip(weight)
        .map(|(x, w)| bf16(x * inv * (offset + w)))
        .collect()
}

pub(super) fn read_bf16(data: &[u8]) -> Vec<f32> {
    data.as_chunks::<2>()
        .0
        .iter()
        .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
        .collect()
}

pub(super) fn bytes<T: Copy>(values: &[T]) -> &[u8] {
    // Callers pass initialized numeric primitives or the padding-free expert
    // descriptors and slot panels (their C ABI sizes are checked).
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

pub(super) fn download(ptr: u64, size: usize) -> Result<Vec<f32>, String> {
    let mut dst = vec![0f32; size];
    let buf = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), size * 4) };
    copy_from_device_sync(buf, ptr).map_err(|e| e.to_string())?;
    Ok(dst)
}

#[path = "verify_head.rs"]
mod verify_head;

pub(super) struct Ops {
    pub weights: Qwen4Weights,
    _storage: DeviceBuffer,
    offsets: HashMap<String, u64>,
    pub gdn_weights: HashMap<String, GdnWeights>,
    pub kernels: Qwen4Kernels,
    pub stream: CudaStream,
    pub input: DeviceBuffer,
    quantized: DeviceBuffer,
    pub output: DeviceBuffer,
    batch: BatchWorkspace,
    hyper: HyperWorkspace,
}

struct HyperWorkspace {
    residuals: DeviceBuffer,
    normalized: DeviceBuffer,
    low: DeviceBuffer,
    mix: DeviceBuffer,
    gates: DeviceBuffer,
    attention: DeviceBuffer,
    sigmoid: DeviceBuffer,
}

pub(super) struct ResidualTile<'a> {
    ops: &'a Ops,
    tokens: usize,
}

impl<'a> ResidualTile<'a> {
    pub fn new(ops: &'a Ops, rows: &[f32]) -> Result<Self, String> {
        let tokens = rows.len() / 8192;
        if !(1..=PREFILL_TILE).contains(&tokens) || !rows.len().is_multiple_of(8192) {
            return Err("invalid residual tile".into());
        }
        let tile = Self { ops, tokens };
        tile.upload(rows)?;
        Ok(tile)
    }

    pub fn upload(&self, rows: &[f32]) -> Result<(), String> {
        if rows.len() != self.tokens * 8192 {
            return Err("invalid residual tile upload".into());
        }
        self.ops.stream.synchronize().map_err(|e| e.to_string())?;
        copy_to_device_sync(self.ops.hyper.residuals.as_device_ptr(), bytes(rows))
            .map_err(|e| e.to_string())
    }

    pub fn read(&mut self, prefix: &str) -> Result<Vec<Vec<f32>>, String> {
        self.ops.hyper_read(prefix, self.tokens)
    }

    pub fn mix_attention(&self, prefix: &str) -> Result<(), String> {
        self.ops.mix_residuals(prefix, self.tokens, true)
    }

    pub fn attention_output(&self) -> u64 {
        self.ops.hyper.attention.as_device_ptr()
    }

    pub fn inject_attention_output(&mut self) -> Result<(), String> {
        self.ops.hyper_inject_device(self.tokens)
    }

    pub fn inject(&mut self, out: &[f32]) -> Result<(), String> {
        self.ops.hyper_inject(self.tokens, out)
    }

    /// Mix, evaluate all experts, and inject without staging either 2048-wide
    /// tensor on the host. The last MoE kernel reuses the mixed rows for output.
    pub fn apply_moe(&mut self, hyper_prefix: &str, prefix: &str) -> Result<(), String> {
        let ops = self.ops;
        ops.mix_residuals(hyper_prefix, self.tokens, true)?;
        let mixed = ops.hyper.attention.as_device_ptr();
        let logits = ops.moe_shared_device(prefix, self.tokens, mixed)?;
        ops.routed_device(prefix, mixed, &logits)?;
        ops.hyper_inject_device(self.tokens)
    }

    pub fn download(&self) -> Result<Vec<f32>, String> {
        self.ops.stream.synchronize().map_err(|e| e.to_string())?;
        download(self.ops.hyper.residuals.as_device_ptr(), self.tokens * 8192)
    }

    pub fn last_row(&self) -> Result<Vec<f32>, String> {
        self.ops.stream.synchronize().map_err(|e| e.to_string())?;
        let offset = (self.tokens - 1) * 8192 * size_of::<f32>();
        download(self.ops.hyper.residuals.as_device_ptr() + offset as u64, 8192)
    }
}

pub(super) const PREFILL_TILE: usize = 256;
pub(super) const MAX_VERIFY_ROWS: usize = 16;
pub(super) const GDN_INPUT: usize = 8192 + 32 + 32;

// Store each convolution tap contiguously for the channel-wise prefill loop.
pub(super) fn gdn_taps(weights: &[f32]) -> Vec<f32> {
    let channels = weights.as_chunks::<4>().0;
    (0..4).flat_map(|tap| channels.iter().map(move |w| w[tap])).collect()
}

pub(super) struct GdnWeights {
    pub conv_by_tap: Vec<f32>,
    #[cfg(test)]
    pub conv: Vec<f32>,
    pub bias: Vec<f32>,
    pub neg_exp_log: Vec<f32>,
}

const OUTPUT_CAPACITY: usize = PREFILL_TILE * (GDN_INPUT + 4096);
const _: () = assert!(OUTPUT_CAPACITY >= 248320 && PREFILL_TILE >= MAX_VERIFY_ROWS);
#[cfg(test)]
#[test]
#[ignore = "requires GB10 and pinned RadixArk weights"]
fn gdn_tile_projections_match_scalar_rows() {
    use super::{Qwen4Config, Qwen4Weights};
    use bare_cuda::{CudaContext, CudaDevice};
    let dir = std::env::var("BARE_QWEN4_DIR").unwrap();
    let path = std::path::Path::new(&dir);
    let cfg = Qwen4Config::from_dir(path).unwrap();
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let ops = Ops::new(Qwen4Weights::open(path, &cfg).unwrap()).unwrap();
    let p = "model.language_model.layers.0.linear_attn";
    let rows: Vec<Vec<f32>> = (0..PREFILL_TILE)
        .map(|t| {
            (0..2048)
                .map(|i| bf16(((1 + t * 7 + i) as f32).sin()))
                .collect()
        })
        .collect();
    let mut expected = Vec::new();
    let mut expected_z = Vec::new();
    for row in &rows {
        for proj in ["qkv", "a", "b"] {
            expected.extend(ops.linear(&format!("{p}.in_proj_{proj}"), row).unwrap());
        }
        expected_z.extend(ops.linear(&format!("{p}.in_proj_z"), row).unwrap());
    }
    for n in [1, 2, 5, 16, 32, 48, 63, PREFILL_TILE] {
        let actual = ops.gdn_projections(p, &rows[..n]).unwrap();
        assert!(bytes(&actual) == bytes(&expected[..n * GDN_INPUT]));
        let z_ptr = ops.output.as_device_ptr() + (n * GDN_INPUT * 4) as u64;
        let z = download(z_ptr, n * 4096).unwrap();
        assert!(bytes(&z) == bytes(&expected_z[..n * 4096]));
    }
}
const EXPERTS_PER_TILE: usize = PREFILL_TILE * 8;
const _: () = assert!(EXPERTS_PER_TILE <= u16::MAX as usize + 1);

#[repr(C)]
#[derive(Clone, Copy)]
struct ExpertPanel<const WIDTH: usize> {
    expert: u16,
    count: u16,
    slots: [u16; WIDTH],
}
const _: () = assert!(size_of::<ExpertPanel<2>>() == 8 && size_of::<ExpertPanel<4>>() == 12);

fn expert_counts(routes: &[u32]) -> [usize; 256] {
    let mut counts = [0; 256];
    for route in routes {
        counts[(route & 255) as usize] += 1;
    }
    counts
}

fn expert_panels<const WIDTH: usize>(
    routes: &[u32],
    counts: &[usize; 256],
) -> Vec<ExpertPanel<WIDTH>> {
    let mut next = [0; 256];
    let mut total = 0;
    for (expert, &count) in counts.iter().enumerate() {
        next[expert] = total;
        total += count.div_ceil(WIDTH);
    }
    let empty = ExpertPanel { expert: 0, count: 0, slots: [0; WIDTH] };
    let mut panels = vec![empty; total];
    for (slot, &route) in routes.iter().enumerate() {
        let expert = (route & 255) as usize;
        let panel = &mut panels[next[expert]];
        panel.expert = expert as u16;
        panel.slots[panel.count as usize] = slot as u16;
        panel.count += 1;
        if panel.count as usize == WIDTH {
            next[expert] += 1;
        }
    }
    panels
}

#[cfg(test)]
#[test]
fn expert_panels_keep_original_slot_order_with_sparse_tails() {
    let routes = [2, 1, 2, 2, 0, 1, 2, 2].map(|expert| 0x3e000000 | expert);
    let counts = expert_counts(&routes);
    let panels = expert_panels::<4>(&routes, &counts);
    let jobs: Vec<_> = panels
        .iter()
        .map(|p| (p.expert, p.slots[..usize::from(p.count)].to_vec()))
        .collect();
    assert_eq!(
        jobs,
        [(0, vec![4]), (1, vec![1, 5]), (2, vec![0, 2, 3, 6]), (2, vec![7])]
    );
}
const ROUTED_QUANT_BYTES: usize = EXPERTS_PER_TILE * 2 * 2048 * 4;

struct BatchWorkspace {
    // Each layer points into the immutable device descriptor table.
    experts: HashMap<String, (u64, bool)>,
    silu: DeviceBuffer,
    descriptors: DeviceBuffer,
    routes: DeviceBuffer,
    panels: DeviceBuffer,
    tokens: DeviceBuffer,
    quantized: DeviceBuffer,
    gate_up: DeviceBuffer,
    activated: DeviceBuffer,
    output: DeviceBuffer,
}

impl BatchWorkspace {
    fn schedule(&self, routes: &[u32], shared_input_scale: bool) -> Result<ExpertSchedule, String> {
        // GB10 projection A/B (including plan construction/upload): small
        // or shallow batches favor an ungrouped packed-pair dot. Four slots
        // pay off around 2.5 actual slots per panel, including sparse tails.
        let slots = routes.len();
        if slots < 5 * 8 {
            return Ok(ExpertSchedule::Slots);
        }
        let counts = expert_counts(routes);
        let quads: usize = counts.iter().map(|n| n.div_ceil(4)).sum();
        let ptr = self.panels.as_device_ptr();
        if slots >= 32 * 8 {
            let eights: usize = counts.iter().map(|n| n.div_ceil(8)).sum();
            if slots >= 5 * eights {
                let panels = expert_panels::<8>(routes, &counts);
                // At least five slots/panel, so this fits even the existing quad scratch.
                copy_to_device_sync(ptr, bytes(&panels)).map_err(|e| e.to_string())?;
                return Ok(ExpertSchedule::Eights {
                    ptr,
                    count: eights as u32,
                    shared_input_scale,
                });
            }
        }
        if slots * 2 >= 5 * quads {
            let panels = expert_panels::<4>(routes, &counts);
            copy_to_device_sync(ptr, bytes(&panels)).map_err(|e| e.to_string())?;
            return Ok(ExpertSchedule::Quads { ptr, count: quads as u32 });
        }
        if slots >= 32 * 8 {
            let pairs: usize = counts.iter().map(|n| n.div_ceil(2)).sum();
            if slots * 10 >= 19 * pairs {
                let panels = expert_panels::<2>(routes, &counts);
                copy_to_device_sync(ptr, bytes(&panels)).map_err(|e| e.to_string())?;
                return Ok(ExpertSchedule::Pairs { ptr, count: pairs as u32 });
            }
        }
        Ok(ExpertSchedule::Slots)
    }
}

impl Ops {
    pub fn new(weights: Qwen4Weights) -> Result<Self, String> {
        let mut offsets = HashMap::new();
        let mut gdn_weights = HashMap::new();
        let mut total = 0usize;
        visit_text_tensors(|name, dtype, shape| {
            if let Some(prefix) = name.strip_suffix(".in_proj_qkv.weight") {
                let vector = |suffix: &str| -> Result<Vec<f32>, String> {
                    let (_, tensor) = weights.archive.get(&format!("{prefix}.{suffix}"))?;
                    Ok(read_bf16(tensor.data))
                };
                let conv = vector("conv1d.weight")?;
                gdn_weights.insert(
                    prefix.to_owned(),
                    GdnWeights {
                        conv_by_tap: gdn_taps(&conv),
                        #[cfg(test)]
                        conv,
                        bias: vector("dt_bias")?,
                        neg_exp_log: vector("A_log")?.into_iter().map(|x| -x.exp()).collect(),
                    },
                );
            }
            let dense = matches!(dtype, DType::BF16 | DType::U8 | DType::F8E4M3);
            if dense
                && (shape.len() == 2
                    || name.ends_with(".hc_norm.weight")
                    || name.ends_with(".linear_attn.norm.weight"))
                && !name.contains(".ngram_embedding.")
                && !name.ends_with(".embed_tokens.weight")
            {
                total = total.next_multiple_of(16);
                offsets.insert(name.to_owned(), total as u64);
                total += weights.archive.get(name)?.1.data.len();
            }
            Ok(())
        })?;
        let alloc = |size| DeviceBuffer::alloc(size).map_err(|e| e.to_string());
        let storage = alloc(total)?;
        // File order avoids thrashing the unified-memory page cache on a 64G host.
        let mut order: Vec<_> = offsets.keys().collect();
        order.sort_unstable_by_key(|name| {
            let (i, view) = weights.archive.get(name).unwrap();
            (i, view.meta.data_offsets.0)
        });
        for name in order {
            copy_to_device_sync(
                storage.as_device_ptr() + offsets[name],
                weights.archive.get(name)?.1.data,
            )
            .map_err(|e| format!("upload {name}: {e}"))?;
        }
        for offset in offsets.values_mut() {
            *offset += storage.as_device_ptr();
        }
        // All gate projections return BF16. Tabulating the tokenwise SiLU and
        // sigmoid avoids a host/device exp implementation difference near a
        // BF16 tie; the hyperconnection kernels index the same tables.
        let activations: Vec<_> = (0..=u16::MAX)
            .map(|bits| silu(f32::from_bits(u32::from(bits) << 16)))
            .collect();
        let silu_table = alloc(activations.len() * 4)?;
        copy_to_device_sync(silu_table.as_device_ptr(), bytes(&activations))
            .map_err(|e| e.to_string())?;
        let sigmoids: Vec<_> = (0..=u16::MAX)
            .map(|bits| sigmoid(f32::from_bits(u32::from(bits) << 16)))
            .collect();
        let sigmoid_table = alloc(sigmoids.len() * 4)?;
        copy_to_device_sync(sigmoid_table.as_device_ptr(), bytes(&sigmoids))
            .map_err(|e| e.to_string())?;
        let mut ops = Self {
            weights,
            _storage: storage,
            offsets,
            gdn_weights,
            kernels: Qwen4Kernels::load().map_err(|e| e.to_string())?,
            stream: CudaStream::new().map_err(|e| e.to_string())?,
            input: alloc((8192 + 64) * 4)?,
            quantized: alloc(2048 * 4)?,
            output: alloc(OUTPUT_CAPACITY * 4)?,
            hyper: HyperWorkspace {
                residuals: alloc(PREFILL_TILE * 4 * 2048 * 4)?,
                normalized: alloc(PREFILL_TILE * 4 * 2048 * 4)?,
                low: alloc(PREFILL_TILE * 256 * 4)?,
                mix: alloc(PREFILL_TILE * 4 * 2048 * 4)?,
                gates: alloc(PREFILL_TILE * 4 * 4)?,
                attention: alloc(PREFILL_TILE * 2048 * 4)?,
                sigmoid: sigmoid_table,
            },
            batch: BatchWorkspace {
                experts: HashMap::new(),
                silu: silu_table,
                descriptors: alloc(40 * 256 * 3 * size_of::<ExpertProjection>())?,
                routes: alloc(EXPERTS_PER_TILE * 4)?,
                panels: alloc(EXPERTS_PER_TILE * size_of::<ExpertPanel<4>>())?,
                tokens: alloc(PREFILL_TILE * 2048 * 4)?,
                quantized: alloc(ROUTED_QUANT_BYTES)?,
                gate_up: alloc(EXPERTS_PER_TILE * 2 * 512 * 4)?,
                activated: alloc(EXPERTS_PER_TILE * 512 * 4)?,
                output: alloc(EXPERTS_PER_TILE * 2048 * 4)?,
            },
        };
        for layer in 0..40 {
            let prefix = format!("model.language_model.layers.{layer}.mlp");
            let mut experts = Vec::with_capacity(256);
            for i in 0..256 {
                let p = format!("{prefix}.experts.{i}");
                experts.push([
                    ops.projection(&format!("{p}.gate_proj"))?,
                    ops.projection(&format!("{p}.up_proj"))?,
                    ops.projection(&format!("{p}.down_proj"))?,
                ]);
            }
            let data = bytes(&experts);
            let ptr = ops.batch.descriptors.as_device_ptr() + (layer * data.len()) as u64;
            copy_to_device_sync(ptr, data).map_err(|e| e.to_string())?;
            let first = experts[0][0].input_scale;
            let shared_input = first.is_finite()
                && first > 0.0
                && experts.iter().all(|e| {
                    e[..2]
                        .iter()
                        .all(|p| p.input_scale.to_bits() == first.to_bits())
                });
            ops.batch.experts.insert(prefix, (ptr, shared_input));
        }
        Ok(ops)
    }

    /// Mixed attention/MLP inputs for a whole tile, with the injection gates
    /// kept on the stream for a following [`Self::hyper_inject`] of the same
    /// prefix. Tile rows live in their own buffer; the scalar `input` buffer
    /// only holds one 8192-float row.
    fn hyper_read(&self, prefix: &str, n: usize) -> Result<Vec<Vec<f32>>, String> {
        self.mix_residuals(prefix, n, true)?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        Ok(download(self.hyper.attention.as_device_ptr(), n * 2048)?
            .as_chunks::<2048>()
            .0
            .iter()
            .map(|row| row.to_vec())
            .collect())
    }

    fn mix_residuals(&self, prefix: &str, n: usize, with_gates: bool) -> Result<(), String> {
        let h = &self.hyper;
        let stream = &self.stream;
        let residuals = h.residuals.as_device_ptr();
        let weight = |suffix: &str| self.offsets[&format!("{prefix}.{suffix}")];
        let norm = h.normalized.as_device_ptr();
        self.kernels
            .hyper_norm(stream, n as u32, residuals, weight("hc_norm.weight"), norm)
            .map_err(|e| e.to_string())?;
        self.kernels
            .hyper_down(
                stream,
                n as u32,
                norm,
                weight("input_mix_weight_down.weight"),
                self.batch.silu.as_device_ptr(),
                h.low.as_device_ptr(),
            )
            .map_err(|e| e.to_string())?;
        self.kernels
            .hyper_mix(
                stream,
                n as u32,
                h.low.as_device_ptr(),
                weight("input_mix_weight_up.weight"),
                h.mix.as_device_ptr(),
            )
            .map_err(|e| e.to_string())?;
        if with_gates {
            self.kernels
                .hyper_gates(
                    stream,
                    n as u32,
                    norm,
                    weight("block_inject_weight.weight"),
                    h.sigmoid.as_device_ptr(),
                    h.gates.as_device_ptr(),
                )
                .map_err(|e| e.to_string())?;
        }
        self.kernels
            .hyper_attention(
                stream,
                n as u32,
                h.mix.as_device_ptr(),
                norm,
                h.sigmoid.as_device_ptr(),
                h.attention.as_device_ptr(),
            )
            .map_err(|e| e.to_string())
    }

    /// Applies the gates captured by the preceding [`Self::hyper_read`] of the
    /// same prefix, updating the device residuals in place.
    fn hyper_inject(&self, n: usize, out: &[f32]) -> Result<(), String> {
        if out.len() != n * 2048 {
            return Err("invalid hyper injection".into());
        }
        copy_to_device_sync(self.hyper.attention.as_device_ptr(), bytes(out))
            .map_err(|e| e.to_string())?;
        self.hyper_inject_device(n)
    }

    fn hyper_inject_device(&self, n: usize) -> Result<(), String> {
        let h = &self.hyper;
        self.kernels
            .hyper_inject(
                &self.stream,
                n as u32,
                h.residuals.as_device_ptr(),
                h.attention.as_device_ptr(),
                h.gates.as_device_ptr(),
                h.residuals.as_device_ptr(),
            )
            .map_err(|e| e.to_string())
    }

    fn projection(&self, prefix: &str) -> Result<ExpertProjection, String> {
        Ok(ExpertProjection {
            weight: self.offsets[&format!("{prefix}.weight")],
            scales: self.offsets[&format!("{prefix}.weight_scale")],
            input_scale: self.scalar(&format!("{prefix}.input_scale"))?,
            weight_scale: self.scalar(&format!("{prefix}.weight_scale_2"))?,
        })
    }

    pub fn gdn_projections(&self, prefix: &str, rows: &[Vec<f32>]) -> Result<Vec<f32>, String> {
        if !(1..=PREFILL_TILE).contains(&rows.len()) || rows.iter().any(|r| r.len() != 2048) {
            return Err("invalid GDN input tile".into());
        }
        let src = self.batch.tokens.as_device_ptr();
        let packed;
        let input = if let [row] = rows {
            row.as_slice()
        } else {
            packed = rows.concat();
            &packed
        };
        copy_to_device_sync(src, bytes(input)).map_err(|e| e.to_string())?;
        self.gdn_projections_device(prefix, rows.len(), src)
    }

    fn launch_gdn_projections(&self, prefix: &str, tokens: usize, src: u64) -> Result<(), String> {
        let dst = self.output.as_device_ptr();
        let weights = ["qkv", "a", "b", "z"]
            .map(|name| self.offsets[&format!("{prefix}.in_proj_{name}.weight")]);
        self.kernels
            .gdn_projections(&self.stream, tokens as u32, src, weights, dst)
            .map_err(|e| e.to_string())
    }

    pub fn compact_gdn_projections(
        &self,
        prefix: &str,
        n: usize,
        src: u64,
    ) -> Result<Vec<f32>, String> {
        self.launch_gdn_projections(prefix, n, src)?;
        let packed = self.batch.quantized.as_device_ptr();
        self.kernels
            .gdn_host_fields(&self.stream, n as u32, self.output.as_device_ptr(), packed)
            .map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        download(packed, n * 64 + 4 * 8192)
    }

    pub fn gdn_projections_device(
        &self,
        prefix: &str,
        tokens: usize,
        src: u64,
    ) -> Result<Vec<f32>, String> {
        self.launch_gdn_projections(prefix, tokens, src)?;
        let dst = self.output.as_device_ptr();
        self.stream.synchronize().map_err(|e| e.to_string())?;
        download(dst, tokens * GDN_INPUT)
    }

    // Rebuild only the matrix state; the verifier already computed the outputs.
    pub fn qsa_query_scratch(&self) -> u64 {
        // Queries and attended values coexist with the original projected gates.
        const _: () = assert!(PREFILL_TILE * 2 * 4096 * 4 <= ROUTED_QUANT_BYTES);
        self.batch.quantized.as_device_ptr()
    }

    pub fn qsa_gate(&self, tokens: usize, values: u64, projections: u64) -> Result<(), String> {
        self.kernels.qsa_gate(&self.stream, tokens as u32, values, projections,
                              self.hyper.sigmoid.as_device_ptr()).map_err(|e| e.to_string())
    }

    pub fn gdn_replay_state(&self, x: &[f32], state: u64) -> Result<(), String> {
        let src = self.output.as_device_ptr();
        copy_to_device_sync(src, bytes(x)).map_err(|e| e.to_string())?;
        self.kernels
            .recurrent_tile(
                &self.stream,
                (x.len() / GDN_INPUT) as u32,
                src,
                state,
                self.batch.activated.as_device_ptr(),
            )
            .map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())
    }

    // The preceding gdn_projections leaves the z plane immediately after the
    // host-visible projection rows. Overwrite just those rows with prepared
    // inputs. The recurrent heads fit the otherwise idle routed activations
    // (8 * 512 floats per token). All three kernels run on the same stream.
    pub fn gdn_finish_tile(
        &self,
        prefix: &str,
        x: &[f32],
        state: u64,
        dst: u64,
    ) -> Result<(), String> {
        let n = x.len() / GDN_INPUT;
        if !(1..=PREFILL_TILE).contains(&n) || !x.len().is_multiple_of(GDN_INPUT) {
            return Err("invalid GDN recurrent input tile".into());
        }
        let src = self.output.as_device_ptr();
        let data = bytes(x);
        copy_to_device_sync(src, data).map_err(|e| e.to_string())?;
        let z = src + data.len() as u64;
        self.gdn_finish_prepared(prefix, n, src, z, state, dst)
    }

    pub fn prepare_conv(
        &self,
        start: usize,
        n: usize,
        history: &[f32],
        weights: &[f32],
        tail: &[f32],
    ) -> Result<Option<u64>, String> {
        let prepared = self.batch.quantized.as_device_ptr();
        let hist = prepared + (n * GDN_INPUT * 4) as u64;
        let w = hist + (4 * 8192 * 4);
        let tail_ptr = w + (4 * 8192 * 4);
        const _: () =
            assert!((PREFILL_TILE * (GDN_INPUT + 64) + 2 * 4 * 8192 + 1) * 4 <= ROUTED_QUANT_BYTES);
        for (ptr, data) in [(hist, history), (w, weights), (tail_ptr, tail)] {
            copy_to_device_sync(ptr, bytes(data)).map_err(|e| e.to_string())?;
        }
        self.kernels
            .prepare_conv(
                &self.stream,
                n as u32,
                self.output.as_device_ptr(),
                hist,
                w,
                tail_ptr,
                prepared,
                start as i32,
            )
            .map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        let flag = download(tail_ptr + (n * 64 * 4) as u64, 1)?;
        Ok((flag[0].to_bits() == 0).then_some(prepared))
    }

    pub fn gdn_finish_prepared(
        &self,
        prefix: &str,
        n: usize,
        src: u64,
        z: u64,
        state: u64,
        dst: u64,
    ) -> Result<(), String> {
        let y = self.batch.activated.as_device_ptr();
        self.kernels
            .recurrent_tile(&self.stream, n as u32, src, state, y)
            .map_err(|e| e.to_string())?;
        self.kernels
            .gdn_gate(
                &self.stream,
                n as u32,
                y,
                z,
                self.offsets[&format!("{prefix}.norm.weight")],
                self.hyper.sigmoid.as_device_ptr(),
            )
            .map_err(|e| e.to_string())?;
        let weight = self.offsets[&format!("{prefix}.out_proj.weight")];
        self.kernels
            .gdn_out_proj(&self.stream, n as u32, y, weight, dst)
            .map_err(|e| e.to_string())
    }

    /// Upload the tile once. Leave the token rows and the gated shared output
    /// resident for `routed_batch`, and return just the router logits to the CPU.
    pub fn moe_shared(
        &self,
        prefix: &str,
        rows: &[impl AsRef<[f32]>],
    ) -> Result<Vec<f32>, String> {
        let n = rows.len();
        if !(1..=PREFILL_TILE).contains(&n) || rows.iter().any(|r| r.as_ref().len() != 2048) {
            return Err("invalid Qwen4 MoE tile".into());
        }
        let input: Vec<f32>;
        let flat = if n == 1 {
            rows[0].as_ref()
        } else {
            input = rows
                .iter()
                .flat_map(|r| r.as_ref().iter().copied())
                .collect();
            &input
        };
        let tokens = self.batch.tokens.as_device_ptr();
        copy_to_device_sync(tokens, bytes(flat)).map_err(|e| e.to_string())?;
        self.moe_shared_device(prefix, n, tokens)
    }

    fn moe_shared_device(&self, prefix: &str, n: usize, tokens: u64) -> Result<Vec<f32>, String> {
        let b = &self.batch;
        let weights = [
            "shared_expert.gate_proj",
            "shared_expert.up_proj",
            "shared_expert.down_proj",
            "gate",
            "shared_expert_gate",
        ].map(|p| self.offsets[&format!("{prefix}.{p}.weight")]);
        // Reuse routed scratch before the host selects any experts. Only the
        // shared output in `self.output` must survive the routed projections.
        let logits = b.quantized.as_device_ptr();
        self.kernels
            .moe_shared(
                &self.stream,
                n as u32,
                tokens,
                weights,
                self.hyper.sigmoid.as_device_ptr(),
                b.silu.as_device_ptr(),
                b.gate_up.as_device_ptr(),
                b.activated.as_device_ptr(),
                logits,
                self.output.as_device_ptr(),
            )
            .map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        let mut bits = vec![0u8; n * 256 * 2];
        copy_from_device_sync(&mut bits, logits).map_err(|e| e.to_string())?;
        Ok(read_bf16(&bits))
    }

    pub fn routed_batch(
        &self,
        prefix: &str,
        logits: &[f32],
    ) -> Result<Vec<f32>, String> {
        let tokens = self.batch.tokens.as_device_ptr();
        self.routed_device(prefix, tokens, logits)?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        download(tokens, logits.len() / 256 * 2048)
    }

    fn routed_device(&self, prefix: &str, tokens: u64, logits: &[f32]) -> Result<(), String> {
        let (rows, tail) = logits.as_chunks::<256>();
        let n = rows.len();
        if !(1..=PREFILL_TILE).contains(&n) || !tail.is_empty() {
            return Err("invalid Qwen4 routed projection tile".into());
        }
        let b = &self.batch;
        // Every routing weight is BF16-rounded, so its low half is free for
        // the expert ID. The device reads descriptors directly from this layer.
        let routes: Vec<_> = rows.iter().flat_map(super::layers::route)
            .map(|(i, weight)| weight.to_bits() | i as u32).collect();
        copy_to_device_sync(b.routes.as_device_ptr(), bytes(&routes))
            .map_err(|e| e.to_string())?;
        let (descriptors, shared_input_scale) = b.experts[prefix];
        let schedule = b.schedule(&routes, shared_input_scale)?;
        self.kernels
            .routed_batch(
                &self.stream,
                n as u32,
                descriptors,
                tokens,
                b.quantized.as_device_ptr(),
                b.gate_up.as_device_ptr(),
                b.silu.as_device_ptr(),
                b.activated.as_device_ptr(),
                b.output.as_device_ptr(),
                b.routes.as_device_ptr(),
                self.output.as_device_ptr(),
                schedule,
            )
            .map_err(|e| e.to_string())
    }

    pub fn ple_projections(&self, prefix: &str, rows: &[f32]) -> Result<Vec<f32>, String> {
        let n = rows.len() / 2048;
        if !(1..=PREFILL_TILE).contains(&n) || rows.len() != n * 2048 {
            return Err("invalid PLE input tile".into());
        }
        let input = self.batch.tokens.as_device_ptr();
        let output = self.output.as_device_ptr();
        copy_to_device_sync(input, bytes(rows)).map_err(|e| e.to_string())?;
        self.kernels.ple_projections(
            &self.stream, n as u32, input, self.weight_ptr(&format!("{prefix}.key_proj.weight")),
            self.weight_ptr(&format!("{prefix}.value_proj.weight")), output,
        ).map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        download(output, n * 10240)
    }

    pub fn vector(&self, name: &str) -> Result<Vec<f32>, String> {
        Ok(read_bf16(self.weights.archive.get(name)?.1.data))
    }

    pub fn weight_ptr(&self, name: &str) -> u64 {
        self.offsets[name]
    }

    pub fn scalar(&self, name: &str) -> Result<f32, String> {
        let data = self.weights.archive.get(name)?.1.data;
        Ok(f32::from_le_bytes(
            data.try_into().map_err(|_| format!("bad scalar {name}"))?,
        ))
    }

    pub fn linear(&self, prefix: &str, x: &[f32]) -> Result<Vec<f32>, String> {
        let name = format!("{prefix}.weight");
        let view = self.weights.archive.get(&name)?.1;
        let dims = &view.meta.shape;
        let packed = view.meta.dtype == DType::U8;
        let cols = dims[1] * if packed { 2 } else { 1 };
        if x.len() != cols || cols > 8192 {
            return Err(format!("{name}: invalid input width {}", x.len()));
        }
        copy_to_device_sync(self.input.as_device_ptr(), bytes(x)).map_err(|e| e.to_string())?;
        let ptr = self.offsets[&name];
        let out = self.output.as_device_ptr();
        let rows = dims[0] as u32;
        if packed {
            let q = self.quantized.as_device_ptr();
            self.kernels
                .quantize(
                    &self.stream,
                    cols as u32,
                    self.input.as_device_ptr(),
                    self.scalar(&format!("{prefix}.input_scale"))?,
                    q,
                )
                .map_err(|e| e.to_string())?;
            self.kernels
                .expert(
                    &self.stream,
                    rows,
                    cols as u32,
                    q,
                    ptr,
                    self.offsets[&format!("{prefix}.weight_scale")],
                    self.scalar(&format!("{prefix}.weight_scale_2"))?,
                    out,
                )
                .map_err(|e| e.to_string())?;
        } else {
            self.kernels
                .dense(
                    &self.stream,
                    rows,
                    cols as u32,
                    self.input.as_device_ptr(),
                    ptr,
                    out,
                )
                .map_err(|e| e.to_string())?;
        }
        self.stream.synchronize().map_err(|e| e.to_string())?;
        download(out, rows as usize)
    }
}
