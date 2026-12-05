//! Device-resident dense and routed projections. The baseline works one token
//! at a time; vectors crossing the host boundary contain BF16-rounded values.
use std::collections::HashMap;

use super::weights::{visit_text_tensors, Qwen4Weights};
use crate::DType;
use bare_cuda::qwen4_kernels::Qwen4Kernels;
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
    // Only called with initialized numeric primitives.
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
}

impl Ops {
    pub fn new(weights: Qwen4Weights) -> Result<Self, String> {
        let mut offsets = HashMap::new();
        let mut total = 0usize;
        visit_text_tensors(|name, dtype, shape| {
            if shape.len() == 2
                && matches!(dtype, DType::BF16 | DType::U8 | DType::F8E4M3)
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
        Ok(Self {
            weights,
            _storage: storage,
            offsets,
            kernels: Qwen4Kernels::load().map_err(|e| e.to_string())?,
            stream: CudaStream::new().map_err(|e| e.to_string())?,
            input: alloc((8192 + 64) * 4)?,
            quantized: alloc(2048 * 4)?,
            output: alloc(248320 * 4)?,
        })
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
