//! Device-resident projections. Prefill batches routed experts across a tile;
//! decode keeps the single-token path.
use std::collections::HashMap;

use super::weights::{visit_text_tensors, Qwen4Weights};
use crate::DType;
use bare_cuda::qwen4_kernels::{ExpertProjection, Qwen4Kernels};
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
    // Callers pass initialized numeric primitives or the padding-free
    // repr(C) ExpertProjection (whose size is checked in bare-cuda).
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

pub(super) fn download(ptr: u64, size: usize) -> Result<Vec<f32>, String> {
    let mut dst = vec![0f32; size];
    let buf = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), size * 4) };
    copy_from_device_sync(buf, ptr).map_err(|e| e.to_string())?;
    Ok(dst)
}

pub(super) struct Ops {
    pub weights: Qwen4Weights,
    _storage: DeviceBuffer,
    offsets: HashMap<String, u64>,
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

    pub fn inject(&mut self, out: &[f32]) -> Result<(), String> {
        self.ops.hyper_inject(self.tokens, out)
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

pub(super) const PREFILL_TILE: usize = 16;
pub(super) const GDN_ROW: usize = 8192 + 32 + 32 + 4096;
const OUTPUT_CAPACITY: usize = 248320; // also holds the vocabulary logits
const _: () = assert!(PREFILL_TILE * GDN_ROW <= OUTPUT_CAPACITY);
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
    for row in &rows {
        for proj in ["qkv", "a", "b", "z"] {
            expected.extend(ops.linear(&format!("{p}.in_proj_{proj}"), row).unwrap());
        }
    }
    for n in [2, 5, PREFILL_TILE] {
        let actual = ops.gdn_projections(p, &rows[..n]).unwrap();
        assert!(actual == expected[..n * (8192 + 32 + 32 + 4096)]);
    }
}
const EXPERTS_PER_TILE: usize = PREFILL_TILE * 8;

struct BatchWorkspace {
    silu: DeviceBuffer,
    descriptors: DeviceBuffer,
    routing_weights: DeviceBuffer,
    tokens: DeviceBuffer,
    quantized: DeviceBuffer,
    gate_up: DeviceBuffer,
    activated: DeviceBuffer,
    output: DeviceBuffer,
}

impl Ops {
    pub fn new(weights: Qwen4Weights) -> Result<Self, String> {
        let mut offsets = HashMap::new();
        let mut total = 0usize;
        visit_text_tensors(|name, dtype, shape| {
            // Only the hyperconnection kernels need a 1-D device binding.
            let dense = matches!(dtype, DType::BF16 | DType::U8 | DType::F8E4M3);
            if dense
                && (shape.len() == 2 || name.ends_with(".hc_norm.weight"))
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
        Ok(Self {
            weights,
            _storage: storage,
            offsets,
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
                silu: silu_table,
                descriptors: alloc(EXPERTS_PER_TILE * 3 * size_of::<ExpertProjection>())?,
                routing_weights: alloc(EXPERTS_PER_TILE * 4)?,
                tokens: alloc(PREFILL_TILE * 2048 * 4)?,
                quantized: alloc(EXPERTS_PER_TILE * 2 * 2048 * 4)?,
                gate_up: alloc(EXPERTS_PER_TILE * 2 * 512 * 4)?,
                activated: alloc(EXPERTS_PER_TILE * 512 * 4)?,
                output: alloc(EXPERTS_PER_TILE * 2048 * 4)?,
            },
        })
    }

    /// Mixed attention/MLP inputs for a whole tile, with the injection gates
    /// kept on the stream for a following [`Self::hyper_inject`] of the same
    /// prefix. Tile rows live in their own buffer; the scalar `input` buffer
    /// only holds one 8192-float row.
    fn hyper_read(&self, prefix: &str, n: usize) -> Result<Vec<Vec<f32>>, String> {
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
        self.kernels
            .hyper_attention(
                stream,
                n as u32,
                h.mix.as_device_ptr(),
                norm,
                h.sigmoid.as_device_ptr(),
                h.attention.as_device_ptr(),
            )
            .map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())?;
        let mut mixed = Vec::with_capacity(n);
        for row in download(h.attention.as_device_ptr(), n * 2048)?.as_chunks::<2048>().0 {
            mixed.push(row.to_vec());
        }
        Ok(mixed)
    }

    /// Applies the gates captured by the preceding [`Self::hyper_read`] of the
    /// same prefix, updating the device residuals in place.
    fn hyper_inject(&self, n: usize, out: &[f32]) -> Result<(), String> {
        if out.len() != n * 2048 {
            return Err("invalid hyper injection".into());
        }
        let h = &self.hyper;
        copy_to_device_sync(h.attention.as_device_ptr(), bytes(out))
            .map_err(|e| e.to_string())?;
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

    pub fn projection(&self, prefix: &str) -> Result<ExpertProjection, String> {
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
        let dst = self.output.as_device_ptr();
        let input: Vec<f32> = rows.iter().flatten().copied().collect();
        copy_to_device_sync(src, bytes(&input)).map_err(|e| e.to_string())?;
        let weights = ["qkv", "a", "b", "z"]
            .map(|name| self.offsets[&format!("{prefix}.in_proj_{name}.weight")]);
        self.kernels
            .gdn_projections(&self.stream, rows.len() as u32, src, weights, dst)
            .map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        download(dst, rows.len() * GDN_ROW)
    }

    pub fn routed_batch(
        &self,
        rows: &[Vec<f32>],
        projections: &[ExpertProjection],
        weights: &[f32],
    ) -> Result<Vec<f32>, String> {
        if !(1..=PREFILL_TILE).contains(&rows.len())
            || rows.iter().any(|r| r.len() != 2048)
            || projections.len() != rows.len() * 8 * 3
            || weights.len() != rows.len() * 8
        {
            return Err("invalid Qwen4 routed projection tile".into());
        }
        let b = &self.batch;
        let input: Vec<f32> = rows.iter().flatten().copied().collect();
        copy_to_device_sync(b.tokens.as_device_ptr(), bytes(&input)).map_err(|e| e.to_string())?;
        copy_to_device_sync(b.descriptors.as_device_ptr(), bytes(projections))
            .map_err(|e| e.to_string())?;
        copy_to_device_sync(b.routing_weights.as_device_ptr(), bytes(weights))
            .map_err(|e| e.to_string())?;
        self.kernels
            .routed_batch(
                &self.stream,
                rows.len() as u32,
                b.descriptors.as_device_ptr(),
                b.tokens.as_device_ptr(),
                b.quantized.as_device_ptr(),
                b.gate_up.as_device_ptr(),
                b.silu.as_device_ptr(),
                b.activated.as_device_ptr(),
                b.output.as_device_ptr(),
                b.routing_weights.as_device_ptr(),
            )
            .map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        download(b.tokens.as_device_ptr(), rows.len() * 2048)
    }

    pub fn vector(&self, name: &str) -> Result<Vec<f32>, String> {
        Ok(read_bf16(self.weights.archive.get(name)?.1.data))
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
