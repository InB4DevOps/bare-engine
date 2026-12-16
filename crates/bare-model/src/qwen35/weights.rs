use super::config::*;
use super::Qwen35Archive;
use crate::{DType, ShardedSafetensors, TensorView};
use std::collections::HashSet;

/// A slot in the binding's upload list and its address relative to the device arena.
#[derive(Debug, Copy, Clone)]
pub struct TensorId {
    pub(super) index: usize,
    offset: u64,
}

impl TensorId {
    pub fn offset(self) -> u64 {
        self.offset
    }
}

pub struct BoundTensor<'a> {
    pub view: TensorView<'a>,
    pub shard: usize,
    /// Byte offset in a single packed device arena, aligned for GPU kernels.
    pub offset: u64,
    /// (Output rows, stripe bytes) for matrices tiled during upload.
    upload_tile: Option<(usize, usize)>,
}

fn interleave_tiles(
    src: &[u8],
    row_bytes: usize,
    dst: &mut [u8],
    tile_rows: usize,
    stripe_bytes: usize,
) {
    let tile_bytes = tile_rows * row_bytes;
    for (rows, tile) in src
        .chunks_exact(tile_bytes)
        .zip(dst.chunks_exact_mut(tile_bytes))
    {
        for (stripe, block) in tile.chunks_exact_mut(tile_rows * stripe_bytes).enumerate() {
            for (row, fragment) in block.chunks_exact_mut(stripe_bytes).enumerate() {
                let start = row * row_bytes + stripe * stripe_bytes;
                // Four lanes per output row; consecutive 16-byte slices contribute one word to each lane.
                for (lane, words) in fragment.chunks_exact_mut(stripe_bytes / 4).enumerate() {
                    for (word, dest) in words.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        let at = start + 16 * word + lane * 4;
                        dest.copy_from_slice(&rows[at..at + 4]);
                    }
                }
            }
        }
    }
}

pub(super) enum DecodeLayout {
    Fp8(usize),
    Scales,
}

impl DecodeLayout {
    pub(super) fn bytes(&self) -> u64 {
        use bare_cuda::qwen35_kernels::{fp8_decode_cache_bytes, DECODE_SCALE_BYTES};
        match *self {
            Self::Fp8(n) => fp8_decode_cache_bytes(n) as u64,
            Self::Scales => DECODE_SCALE_BYTES as u64,
        }
    }
}

impl BoundTensor<'_> {
    pub(super) fn decode_layout(&self) -> Option<DecodeLayout> {
        match (self.upload_tile, self.view.meta.shape.as_slice()) {
            (Some((512, 64)), &[n, HIDDEN]) => Some(DecodeLayout::Fp8(n)),
            (Some((512, 16)), &[n, k]) if n * k == HIDDEN * INTERMEDIATE / 16 => Some(DecodeLayout::Scales),
            _ => None,
        }
    }

    fn staging_bytes(&self) -> usize {
        self.upload_tile.map_or(0, |(tile_rows, _)| {
            (tile_rows.max(256) * self.view.meta.shape[1]).min(self.view.data.len())
        })
    }

    pub(super) fn upload(&self, base: u64, staging: &mut [u8]) -> Result<(), String> {
        let dst = base + self.offset;
        let copy = |dst, bytes: &[u8]| {
            bare_cuda::copy_to_device_sync(dst, bytes)
                .map_err(|e| format!("uploading {}: {e}", self.view.meta.name))
        };
        let Some((tile_rows, stripe_bytes)) = self.upload_tile else {
            const COPY_BYTES: usize = 4 << 20;
            for (index, slab) in self.view.data.chunks(COPY_BYTES).enumerate() {
                copy(dst + (index * COPY_BYTES) as u64, slab)?;
            }
            return Ok(());
        };
        let row_bytes = self.view.meta.shape[1];
        // Reuse a bounded host slab. Every matrix and slab ends at a tile
        // boundary, including the last (possibly shorter) slab.
        let slab_bytes = self.staging_bytes();
        for (index, slab) in self.view.data.chunks(slab_bytes).enumerate() {
            let bytes = &mut staging[..slab.len()];
            interleave_tiles(slab, row_bytes, bytes, tile_rows, stripe_bytes);
            copy(dst + (index * slab_bytes) as u64, bytes)?;
        }
        Ok(())
    }
}
#[test]
fn projection_layout_preserves_fragment_bytes_across_tiles() {
    let source: Vec<_> = (0..256 * 64).map(|i| (i % 251) as u8).collect();
    let mut result = vec![0; source.len()];
    interleave_tiles(&source, 64, &mut result, 128, 32);
    check_interleaved(&result, &source);
}

#[test]
fn wide_projection_layout_groups_consecutive_mma_words() {
    for stripe in [64, 128] {
        let row_bytes = 2 * stripe;
        let source: Vec<u8> = (0..1024 * row_bytes).map(|i| (i % 251) as u8).collect();
        let mut dest = vec![0; source.len()];
        interleave_tiles(&source, row_bytes, &mut dest, 512, stripe);
        for (index, byte) in source.iter().enumerate() {
            let row = index / row_bytes;
            let col = index % row_bytes;
            let at = (row / 512 * 2 + col / stripe) * 512 * stripe
                + row % 512 * stripe
                + (col % 16 / 4) * (stripe / 4)
                + (col % stripe / 16) * 4
                + col % 4;
            assert_eq!(dest[at], *byte);
        }
    }
}

#[test]
fn nvfp4_gate_scales_group_sixteen_bytes_from_each_row() {
    let rows = 1024;
    let row_bytes = 320;
    let source: Vec<u8> = (0..rows * row_bytes).map(|i| (i % 251) as u8).collect();
    let mut result = vec![0; source.len()];
    interleave_tiles(&source, row_bytes, &mut result, 512, 16);
    // At upload, scales for each group of four MMAs must be a contiguous
    // stripe of 512 row fragments, including stripes in the second tile.
    for row in 0..rows {
        for col in 0..row_bytes {
            let at = (row / 512 * row_bytes + col / 16 * 16) * 512 + row % 512 * 16 + col % 16;
            assert_eq!(result[at], source[row * row_bytes + col]);
        }
    }
}

#[cfg(test)]
fn check_interleaved(bytes: &[u8], source: &[u8]) {
    for row in 0..source.len() / 64 {
        for col in 0..64 {
            let pair = (row / 128 * 2 + col / 32) * 128 + row % 128;
            let offset = pair * 32 + col % 16 / 4 * 8 + col % 32 / 16 * 4 + col % 4;
            assert_eq!(bytes[offset], source[row * 64 + col]);
        }
    }
}

#[test]
#[ignore = "requires GB10 for FP8 prefill tail comparison"]
fn fp8_prefill_partial_tiles_match_row_major() {
    check_fp8_tiles::<5120, 5120>();
    check_fp8_tiles::<6144, 5120>();
    check_fp8_tiles::<5120, 17408>();
}

#[cfg(test)]
fn check_fp8_tiles<const K: usize, const N: usize>() {
    use bare_cuda::qwen35_kernels::{ProjectionOutput, ProjectionWeights, Qwen35Kernels};
    use bare_cuda::{
        copy_from_device_sync, copy_to_device_sync, CudaContext, CudaDevice, CudaStream,
        DeviceBuffer,
    };

    fn upload(src: &[u8]) -> DeviceBuffer {
        let b = DeviceBuffer::alloc(src.len()).unwrap();
        copy_to_device_sync(b.as_device_ptr(), src).unwrap();
        b
    }

    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let stream = CudaStream::new().unwrap();
    let kernels = Qwen35Kernels::load().unwrap();
    let logical: Vec<u8> = (0..N * K).map(|i| ((i * 13 + i / K) % 65) as u8).collect();
    let mut tiled = vec![0; logical.len()];
    interleave_tiles(&logical, K, &mut tiled, 512, 64);
    let row_major = upload(&logical);
    let packed = upload(&tiled);
    // Vary both scale axes to expose in-bounds indexing mistakes.
    let scales = upload(
        &(0..N)
            .flat_map(|c| (0x3f00 + (c % 127) as u16).to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let input = upload(
        &(0..2049 * K)
            .flat_map(|i| {
                let v = ((i * 17 + i / K) % 97) as f32 - 48.;
                let v = v * (1 + (i / K) % 5) as f32;
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect::<Vec<_>>(),
    );
    // Both decode tiles and narrow fallbacks, prefill tails, scalar BF16
    // stores, and batches above the chunk limit. The first 1024 channels
    // are a whole number of tiles in either weight layout.
    for (rows, n, wide, offset, scratch_offset) in [
        (1, N, false, 0, 0),
        (1, N, true, 0, 0),
        (1, 1024, false, 2, 4),
        (7, N, false, 0, 0),
        (8, N, true, 0, 0),
        (31, N, true, 0, 0),
        (32, N, true, 0, 0),
        (32, N, false, 2, 4),
        (31, 1024, true, 0, 0),
        (32, 1024, false, 0, 0),
        (65, 1024, false, 0, 0),
        (129, 1024, false, 0, 0),
        (511, 1024, true, 0, 0),
        (257, 1024, false, 2, 0),
        (129, 1024, false, 0, 4),
        (2049, 1024, false, 0, 0),
    ] {
        let len = rows as usize * n * if wide { 4 } else { 2 };
        let run = |matrix: &DeviceBuffer, target: bool| {
            let weights = ProjectionWeights::Fp8 {
                weight: matrix.as_device_ptr(),
                channel_scale: scales.as_device_ptr(),
            };
            let size = weights.scratch_bytes(rows, K as u32);
            let scratch = DeviceBuffer::alloc(size + scratch_offset).unwrap();
            let guard = if target { 0xff } else { 0 };
            let mut bytes = vec![guard; offset + len + 128 * n * 4];
            let dst = upload(&bytes);
            let ptr = dst.as_device_ptr() + offset as u64;
            let out = if wide {
                ProjectionOutput::LogitsF32(ptr)
            } else {
                ProjectionOutput::Bf16(ptr)
            };
            let x = input.as_device_ptr();
            let tmp = scratch.as_device_ptr() + scratch_offset as u64;
            let (k, n) = (K as u32, n as u32);
            unsafe {
                if target {
                    kernels.project_target(&stream, Some(x), weights, rows, k, n, tmp, out)
                } else {
                    kernels.project(&stream, x, weights, rows, k, n, tmp, out)
                }
            }
            .unwrap();
            stream.synchronize().unwrap();
            copy_from_device_sync(&mut bytes, dst.as_device_ptr()).unwrap();
            assert!(bytes[..offset].iter().all(|&b| b == guard));
            assert!(bytes[offset + len..].iter().all(|&b| b == guard));
            bytes[offset..offset + len].to_vec()
        };
        let expected = run(&row_major, false);
        let actual = run(&packed, true);
        let mismatch = actual.iter().zip(&expected).position(|(a, b)| a != b);
        assert_eq!(mismatch, None, "{rows}x{n}: first mismatched byte");
    }
}

#[test]
#[ignore = "requires GB10 for exact NVFP4 MLP projection comparison"]
fn nvfp4_mlp_tiles_match_row_major() {
    use bare_cuda::qwen35_kernels::{ProjectionOutput, ProjectionWeights, Qwen35Kernels};
    use bare_cuda::{
        copy_from_device_sync, copy_to_device_sync, CudaContext, CudaDevice, CudaStream,
        DeviceBuffer,
    };

    fn upload(src: &[u8]) -> DeviceBuffer {
        let b = DeviceBuffer::alloc(src.len()).unwrap();
        copy_to_device_sync(b.as_device_ptr(), src).unwrap();
        b
    }

    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let stream = CudaStream::new().unwrap();
    let kernels = Qwen35Kernels::load().unwrap();
    let input_global = upload(&1.5f32.to_le_bytes());
    let weight_global = upload(&2.25f32.to_le_bytes());
    for (k, n) in [(5120usize, 17408usize), (17408, 5120)] {
        let logical: Vec<u8> = (0..n * k / 2)
            .map(|i| (i.wrapping_mul(131) ^ (i >> 9) ^ (i / (512 * k / 2))) as u8)
            .collect();
        let scales: Vec<u8> = (0..n * k / 16)
            .map(|i| if i % 1027 == 0 { 0x18 } else { 0x30 + ((i ^ (i >> 7) ^ (i / (512 * k / 16))) % 32) as u8 })
            .collect();
        let packed = upload(&logical);
        let scale = upload(&scales);
        let mut tiled = vec![0; logical.len()];
        interleave_tiles(&logical, k / 2, &mut tiled, 512, 128);
        let tiled_weight = upload(&tiled);
        interleave_tiles(&scales, k / 16, &mut tiled[..scales.len()], 512, 16);
        let tiled_scale = upload(&tiled[..scales.len()]);
        let input: Vec<u8> = (0..2048 * k)
            .flat_map(|i| {
                let value = ((i * 13 + i / k) % 97) as f32 - 48.;
                ((value.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        let x = upload(&input);
        for rows in [1, 7, 8, 32, 63, 64, 65, 128, 257, 512, 2047, 2048] {
            let run = |matrix: &DeviceBuffer, block_scale: &DeviceBuffer, target: bool, cache: Option<&DeviceBuffer>| {
                let mut weights = ProjectionWeights::Nvfp4 {
                    packed: matrix.as_device_ptr(),
                    block_scale: block_scale.as_device_ptr(),
                    input_global_scale: input_global.as_device_ptr(),
                    weight_global_scale: weight_global.as_device_ptr(),
                };
                if let Some(cache) = cache {
                    weights = cache_scales(&kernels, &stream, weights, cache);
                }
                let scratch = DeviceBuffer::alloc(weights.scratch_bytes(rows, k as u32)).unwrap();
                // Distinct initial contents make a missed output store observable.
                let guard = if target { 0xff } else { 0 };
                let len = rows as usize * n * 2;
                let mut bytes = vec![guard; len + 256];
                let dst = upload(&bytes);
                let out = ProjectionOutput::Bf16(dst.as_device_ptr());
                unsafe {
                    if cache.is_some() {
                        assert!(kernels.project(
                            &stream, x.as_device_ptr(), weights, rows, k as u32, n as u32,
                            scratch.as_device_ptr(), out,
                        ).is_err(), "cached scales require tiled weights");
                    }
                    if target {
                        kernels.project_target_tiled_scales(
                            &stream,
                            Some(x.as_device_ptr()),
                            weights,
                            rows,
                            k as u32,
                            n as u32,
                            scratch.as_device_ptr(),
                            out,
                        )
                    } else {
                        kernels.project(
                            &stream,
                            x.as_device_ptr(),
                            weights,
                            rows,
                            k as u32,
                            n as u32,
                            scratch.as_device_ptr(),
                            out,
                        )
                    }
                }
                .unwrap();
                stream.synchronize().unwrap();
                copy_from_device_sync(&mut bytes, dst.as_device_ptr()).unwrap();
                assert!(bytes[len..].iter().all(|&b| b == guard));
                bytes.truncate(len);
                bytes
            };
            let expected = run(&packed, &scale, false, None);
            let actual = run(&tiled_weight, &tiled_scale, true, None);
            if rows == 1 {
                let cache = DeviceBuffer::alloc(bare_cuda::qwen35_kernels::DECODE_SCALE_BYTES).unwrap();
                let cached = run(&tiled_weight, &tiled_scale, true, Some(&cache));
                assert_eq!(cached.iter().zip(&expected).position(|(a, b)| a != b), None);
            }
            let mismatch = actual.iter().zip(&expected).position(|(a, b)| a != b);
            assert_eq!(mismatch, None, "{rows}x{k} -> {n}: first mismatched byte");
        }
    }
}

#[cfg(test)]
fn cache_scales(
    kernels: &bare_cuda::qwen35_kernels::Qwen35Kernels,
    stream: &bare_cuda::CudaStream,
    weights: bare_cuda::qwen35_kernels::ProjectionWeights,
    dst: &bare_cuda::DeviceBuffer,
) -> bare_cuda::qwen35_kernels::ProjectionWeights {
    use bare_cuda::qwen35_kernels::ProjectionWeights;
    let ProjectionWeights::Nvfp4 { packed, block_scale, input_global_scale, weight_global_scale } = weights else { unreachable!() };
    unsafe { kernels.cache_nvfp4_scales(stream, block_scale, dst.as_device_ptr()).unwrap() };
    ProjectionWeights::Nvfp4Decode { packed, block_scale: dst.as_device_ptr(), input_global_scale, weight_global_scale }
}

#[test]
#[ignore = "requires GB10 for fused NVFP4 gate/up projection comparison"]
fn fused_gate_up_matches_separate_projections() {
    use bare_cuda::qwen35_kernels::{ProjectionOutput, ProjectionWeights, Qwen35Kernels};
    use bare_cuda::{
        copy_from_device_sync, copy_to_device_sync, CudaContext, CudaDevice, CudaStream,
        DeviceBuffer,
    };

    fn upload(src: &[u8]) -> DeviceBuffer {
        let b = DeviceBuffer::alloc(src.len()).unwrap();
        copy_to_device_sync(b.as_device_ptr(), src).unwrap();
        b
    }

    const K: u32 = 5120;
    const N: u32 = 17408;
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let stream = CudaStream::new().unwrap();
    let kernels = Qwen35Kernels::load().unwrap();
    let branch = upload(
        &(0..2048 * K)
            .flat_map(|i| {
                let value = ((i * 17 + i / K) % 97) as f32 - 48.;
                ((value.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect::<Vec<_>>(),
    );
    let input_global = upload(&1.5f32.to_le_bytes());
    let matrix = |seed: u32, divisor: f32| {
        let data = |i: u32| ((i ^ seed).wrapping_mul(0x7feb352d) >> 21) as u8;
        // Generate directly in the engine's packed layout, with different gate/up tiles.
        (
            // Room for the 16-byte-offset fallback check below.
            upload(&(0..K * N / 2 + 16).map(data).collect::<Vec<_>>()),
            upload(
                &(0..K * N / 16)
                    .map(|i| {
                        // Mixed local bases, exact nibble boundaries and escapes.
                        // Also exercise the full cache's five-bit escape.
                        if i % 1523 == 0 { return 0x10; }
                        let base = 0x20 + (data(i / 16) & 7);
                        base + match ((i / 16 + seed) % 19, i % 16) {
                            (_, 0) => 0,
                            (0, 15) => 16,
                            (_, 15) => 15,
                            _ => data(i) & 15,
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            upload(&divisor.to_le_bytes()),
        )
    };
    let gate = matrix(83, 2.25);
    let up = matrix(171, 1.75);
    let descriptor = |w: &(DeviceBuffer, DeviceBuffer, DeviceBuffer), input: &DeviceBuffer| ProjectionWeights::Nvfp4 {
        packed: w.0.as_device_ptr(),
        block_scale: w.1.as_device_ptr(),
        input_global_scale: input.as_device_ptr(),
        weight_global_scale: w.2.as_device_ptr(),
    };
    // Keep down's escape positions distinct from gate and up.
    let down_input = upload(&3.25f32.to_le_bytes());
    let down = matrix(47, 2.25);
    let down = descriptor(&down, &down_input);
    let gate = descriptor(&gate, &input_global);
    let up = descriptor(&up, &input_global);
    let prefill_scratch = DeviceBuffer::alloc(gate.scratch_bytes(2048, K)).unwrap();
    let decode_scratch = DeviceBuffer::alloc(gate.scratch_bytes(1, K)).unwrap();
    // Normalize separately for the reference projections. The packed path
    // below fuses the residual update, normalization and input quantization.
    let initial = 0x3e40u16.to_le_bytes().repeat(2048 * K as usize);
    let residual = upload(&initial);
    let weight = upload(&0x3f00u16.to_le_bytes().repeat(K as usize));
    let x = DeviceBuffer::alloc(initial.len()).unwrap();
    unsafe {
        kernels
            .hidden_norm(
                &stream,
                2048,
                residual.as_device_ptr(),
                Some(branch.as_device_ptr()),
                weight.as_device_ptr(),
                1e-6,
                x.as_device_ptr(),
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let mut updated = vec![0; initial.len()];
    copy_from_device_sync(&mut updated, residual.as_device_ptr()).unwrap();
    for rows in [1, 7, 8, 32, 63, 64, 65, 128, 257, 512, 2047, 2048] {
        let scratch = if rows == 1 { &decode_scratch } else { &prefill_scratch };
        let len = (rows * N * 2) as usize;
        let reference = DeviceBuffer::alloc(len).unwrap();
        let product = DeviceBuffer::alloc(len).unwrap();
        let result = upload(&vec![0xff; len + 256]);
        let run = |g, u, reuse| unsafe {
            kernels
                .try_nvfp4_gate_up(
                    &stream,
                    bare_cuda::qwen35_kernels::GateUpInput::Normalized(x.as_device_ptr()),
                    g,
                    u,
                    reuse,
                    rows,
                    scratch.as_device_ptr(),
                    result.as_device_ptr(),
                )
                .unwrap()
        };
        assert!(!run(gate, up, false));
        if rows == 1 {
            let mut unaligned = gate;
            if let ProjectionWeights::Nvfp4 { ref mut packed, .. } = unaligned {
                *packed += 16;
            }
            assert!(!run(unaligned, up, true));
        }
        assert!(!run(
            ProjectionWeights::Fp8 {
                weight: 0,
                channel_scale: 0
            },
            up,
            true
        ));
        if !run(gate, up, true) {
            assert!(matches!(rows, 7 | 63), "missed fused path for {rows} rows");
            continue;
        }
        assert!(!matches!(rows, 7 | 63));
        unsafe {
            for (w, out) in [(gate, &reference), (up, &product)] {
                kernels
                    .project_target_tiled_scales(
                        &stream,
                        Some(x.as_device_ptr()),
                        w,
                        rows,
                        K,
                        N,
                        scratch.as_device_ptr(),
                        ProjectionOutput::Bf16(out.as_device_ptr()),
                    )
                    .unwrap();
            }
            kernels
                .swiglu(
                    &stream,
                    reference.as_device_ptr(),
                    product.as_device_ptr(),
                    rows * N,
                )
                .unwrap();
        }
        stream.synchronize().unwrap();
        let mut a = vec![0; len];
        let mut b = vec![0; len + 256];
        copy_from_device_sync(&mut a, reference.as_device_ptr()).unwrap();
        copy_from_device_sync(&mut b, result.as_device_ptr()).unwrap();
        if rows == 1 {
            let [g, u] = [(); 2].map(|_| DeviceBuffer::alloc(bare_cuda::qwen35_kernels::DECODE_SCALE_BYTES).unwrap());
            let gc = cache_scales(&kernels, &stream, gate, &g);
            let uc = cache_scales(&kernels, &stream, up, &u);
            assert!(!run(gc, up, true));
            let mut cached = vec![0xff; len + 256];
            copy_to_device_sync(result.as_device_ptr(), &cached).unwrap();
            assert!(run(gc, uc, true));
            stream.synchronize().unwrap();
            copy_from_device_sync(&mut cached, result.as_device_ptr()).unwrap();
            assert_eq!(cached.iter().zip(&b).position(|(a, b)| a != b), None);
        }
        assert!(b[len..].iter().all(|&byte| byte == 0xff));
        assert_eq!(
            a.iter().zip(b).position(|(a, b)| *a != b),
            None,
            "{rows} rows"
        );
        if rows == 1 || rows > 64 {
            use bare_cuda::qwen35_kernels::{GateUpInput, GateUpOutput};
            let live = (rows * K * 2) as usize;
            let residual = upload(&initial[..live]);
            let input = GateUpInput::PostAttention {
                residual: residual.as_device_ptr(),
                branch: branch.as_device_ptr(),
                weight: weight.as_device_ptr(),
                eps: 1e-6,
            };
            let dst = if rows == 1 {
                copy_to_device_sync(result.as_device_ptr(), &vec![0xff; len + 256]).unwrap();
                GateUpOutput::Bf16(result.as_device_ptr())
            } else {
                // Separate down_proj writes its quantized input and scales to product.
                unsafe {
                    kernels.project_target_tiled_scales(
                        &stream, Some(reference.as_device_ptr()), down, rows, N, K,
                        product.as_device_ptr(), ProjectionOutput::Bf16(result.as_device_ptr()),
                    ).unwrap();
                }
                GateUpOutput::Nvfp4 {
                    scratch: reference.as_device_ptr(),
                    input_global: down_input.as_device_ptr(),
                }
            };
            unsafe {
                assert!(kernels
                    .try_nvfp4_gate_up(
                        &stream,
                        input,
                        gate,
                        up,
                        true,
                        rows,
                        scratch.as_device_ptr(),
                        dst,
                    )
                    .unwrap());
            }
            stream.synchronize().unwrap();
            let mut actual_residual = vec![0; live];
            copy_from_device_sync(&mut actual_residual, residual.as_device_ptr()).unwrap();
            assert!(actual_residual == updated[..live], "residual: {rows} rows");
            if rows == 1 {
                let mut actual = vec![0; len + 256];
                copy_from_device_sync(&mut actual, result.as_device_ptr()).unwrap();
                assert!(actual[..len] == a && actual[len..].iter().all(|&b| b == 0xff));
                use bare_cuda::qwen35_kernels::MlpScales;
                let scales = DeviceBuffer::alloc(MlpScales::BYTES).unwrap();
                let base = MlpScales::for_layer(&scales, 0).unwrap();
                assert!(MlpScales::for_layer(&scales, 1).is_none());
                let residual = upload(&initial[..live]);
                let branch_copy = upload(&vec![0xff; live + 256]);
                let activation = upload(&vec![0xff; len + 256]);
                let mut src = vec![0; live];
                copy_from_device_sync(&mut src, branch.as_device_ptr()).unwrap();
                copy_to_device_sync(branch_copy.as_device_ptr(), &src).unwrap();
                let input = GateUpInput::PostAttention {
                    residual: residual.as_device_ptr(), branch: branch_copy.as_device_ptr(),
                    weight: weight.as_device_ptr(), eps: 1e-6,
                };
                let matrices = [gate, up, down];
                unsafe {
                    kernels.pack_mlp_scales(&stream, matrices, base).unwrap();
                    kernels.project_target_tiled_scales(
                        &stream, Some(reference.as_device_ptr()), down, 1, N, K,
                        product.as_device_ptr(), ProjectionOutput::Bf16(result.as_device_ptr()),
                    ).unwrap();
                    kernels.decode_mlp(&stream, input, matrices, base,
                        activation.as_device_ptr(), product.as_device_ptr()).unwrap();
                }
                stream.synchronize().unwrap();
                copy_from_device_sync(&mut actual_residual, residual.as_device_ptr()).unwrap();
                assert_eq!(actual_residual, updated[..live]);
                copy_from_device_sync(&mut actual, activation.as_device_ptr()).unwrap();
                assert_eq!(actual[..len], a);
                assert!(actual[len..].iter().all(|&b| b == 0xff));
                let mut expected = vec![0xff; live + 256];
                copy_from_device_sync(&mut expected[..live], result.as_device_ptr()).unwrap();
                copy_from_device_sync(&mut actual[..live + 256], branch_copy.as_device_ptr()).unwrap();
                assert_eq!(actual[..live + 256], expected);
                continue;
            }
            let packed_bytes = (rows * N / 16 * 9) as usize;
            let mut expected = vec![0; packed_bytes];
            let mut actual = vec![0; packed_bytes + 256];
            copy_from_device_sync(&mut expected, product.as_device_ptr()).unwrap();
            copy_from_device_sync(&mut actual, reference.as_device_ptr()).unwrap();
            assert_eq!(expected.iter().zip(&actual).position(|(a, b)| a != b), None);
            // Even a single extra packed scale row would corrupt the BF16
            // reference bytes immediately after the quantized scratch region.
            assert_eq!(&actual[packed_bytes..], &a[packed_bytes..actual.len()]);
        }
    }
}

#[test]
#[ignore = "requires CUDA for the projection upload"]
fn projection_upload_respects_offset_and_final_short_slab() {
    use bare_cuda::{
        copy_from_device_sync, copy_to_device_sync, CudaContext, CudaDevice, DeviceBuffer,
    };
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let source: Vec<_> = (0..384 * 64).map(|i| (i % 251) as u8).collect();
    let meta = crate::TensorMeta {
        name: "projection".into(),
        dtype: DType::F8E4M3,
        shape: vec![384, 64],
        data_offsets: (0, source.len()),
    };
    let tensor = BoundTensor {
        view: TensorView {
            meta: &meta,
            data: &source,
        },
        shard: 0,
        offset: 256,
        upload_tile: Some((128, 32)),
    };
    // Allow room for a mistaken full second slab so its overwrite is detectable.
    let mut result = vec![0xff; 256 + 512 * 64];
    let arena = DeviceBuffer::alloc(result.len()).unwrap();
    copy_to_device_sync(arena.as_device_ptr(), &result).unwrap();
    tensor
        .upload(arena.as_device_ptr(), &mut vec![0; tensor.staging_bytes()])
        .unwrap();
    copy_from_device_sync(&mut result, arena.as_device_ptr()).unwrap();
    assert!(result[..256]
        .iter()
        .chain(&result[256 + source.len()..])
        .all(|&b| b == 0xff));
    check_interleaved(&result[256..256 + source.len()], &source);
}

pub struct Fp8 {
    pub weight: TensorId,
    pub channel_scale: TensorId,
}

pub struct Nvfp4 {
    pub packed: TensorId,
    pub block_scale: TensorId,
    pub input_global_scale: TensorId,
    pub weight_global_scale: TensorId,
}

pub struct Projections<P> {
    pub gate: P,
    pub up: P,
    pub down: P,
    /// Both branches quantize the same input with identical calibration.
    pub(super) reuse_gate_input: bool,
}

pub enum Mlp {
    Fp8(Projections<Fp8>),
    Nvfp4(Projections<Nvfp4>),
}

pub struct FullAttention {
    pub q: Fp8,
    pub k: Fp8,
    pub v: Fp8,
    pub o: Fp8,
    pub q_norm: TensorId,
    pub k_norm: TensorId,
    pub k_scale: TensorId,
    pub v_scale: TensorId,
}

pub struct LinearAttention {
    pub qkv: Fp8,
    pub z: Fp8,
    pub out: Fp8,
    pub a: TensorId,
    pub b: TensorId,
    pub conv: TensorId,
    pub a_log: TensorId,
    pub dt_bias: TensorId,
    pub norm: TensorId,
}

pub enum Attention {
    Full(FullAttention),
    Linear(LinearAttention),
}

pub struct Layer {
    pub input_norm: TensorId,
    pub post_attention_norm: TensorId,
    pub attention: Attention,
    pub mlp: Mlp,
}

/// Engine-side projection/layout metadata; does not borrow the mapped files.
pub struct Qwen35Weights {
    pub embed: TensorId,
    pub final_norm: TensorId,
    pub lm_head: Fp8,
    pub layers: Vec<Layer>,
}

pub struct Qwen35Binding<'a> {
    weights: Qwen35Weights,
    tensors: Vec<BoundTensor<'a>>,
    pub(super) weight_payload: u64,
    pub(super) weight_arena: u64,
    pub(super) max_context: usize,
}

pub(super) fn aligned(bytes: u64) -> Result<u64, String> {
    bytes
        .checked_next_multiple_of(256)
        .ok_or_else(|| "alignment size overflow".into())
}

struct Binder<'a> {
    archive: &'a ShardedSafetensors,
    tensors: Vec<BoundTensor<'a>>,
    payload: u64,
    arena: u64,
}

impl Binder<'_> {
    fn tensor(&mut self, name: &str, dtype: DType, shape: &[usize]) -> Result<TensorId, String> {
        let (shard, view) = self.archive.get(name)?;
        view.expect_dtype(dtype)?;
        view.expect_shape(shape)?;
        let bytes = view.byte_len() as u64;
        let id = TensorId {
            index: self.tensors.len(),
            offset: self.arena,
        };
        self.tensors.push(BoundTensor {
            view,
            shard,
            offset: self.arena,
            upload_tile: None,
        });
        self.payload = self
            .payload
            .checked_add(bytes)
            .ok_or("weight payload size overflow")?;
        self.arena = self
            .arena
            .checked_add(aligned(bytes)?)
            .ok_or("weight arena size overflow")?;
        Ok(id)
    }

    fn scalar(&mut self, name: &str, dtype: DType) -> Result<TensorId, String> {
        let id = self.tensor(name, dtype, &[1])?;
        let data = self.tensors[id.index].view.data;
        let value = match dtype {
            DType::BF16 => {
                f32::from_bits(u32::from(u16::from_le_bytes(data.try_into().unwrap())) << 16)
            }
            DType::F32 => f32::from_le_bytes(data.try_into().unwrap()),
            _ => unreachable!("only BF16 and F32 calibration scalars"),
        };
        if !value.is_finite() || value <= 0. {
            return Err(format!(
                "{name}: expected positive finite scale, got {value}"
            ));
        }
        Ok(id)
    }

    fn fp8(&mut self, p: &str, rows: usize, cols: usize) -> Result<Fp8, String> {
        Ok(Fp8 {
            weight: self.projection_matrix(&format!("{p}.weight"), DType::F8E4M3, rows, cols)?,
            channel_scale: self.tensor(&format!("{p}.weight_scale"), DType::BF16, &[rows, 1])?,
        })
    }

    fn projection_matrix(
        &mut self,
        name: &str,
        dtype: DType,
        rows: usize,
        row_bytes: usize,
    ) -> Result<TensorId, String> {
        if rows == 0 || !rows.is_multiple_of(128) || row_bytes == 0 || !row_bytes.is_multiple_of(32)
        {
            return Err(format!(
                "{name}: invalid paired projection tile for {rows} rows of {row_bytes} bytes"
            ));
        }
        let id = self.tensor(name, dtype, &[rows, row_bytes])?;
        self.tensors[id.index].upload_tile = Some(bare_cuda::qwen35_kernels::target_weight_tile(
            dtype == DType::F8E4M3,
            rows,
            row_bytes,
        ));
        Ok(id)
    }

    fn packed(&mut self, p: &str, rows: usize, cols: usize) -> Result<Nvfp4, String> {
        let packed =
            self.projection_matrix(&format!("{p}.weight_packed"), DType::U8, rows, cols / 2)?;
        let block_scale = self.tensor(
            &format!("{p}.weight_scale"),
            DType::F8E4M3,
            &[rows, cols / 16],
        )?;
        // A 128-byte packed weight stripe has sixteen E4M3 block scales.
        // Store those sixteen bytes together for each of the 512 output rows.
        if self.tensors[packed.index].upload_tile == Some((512, 128)) {
            self.tensors[block_scale.index].upload_tile = Some((512, 16));
        }
        Ok(Nvfp4 {
            packed,
            block_scale,
            input_global_scale: self.scalar(&format!("{p}.input_global_scale"), DType::F32)?,
            weight_global_scale: self.scalar(&format!("{p}.weight_global_scale"), DType::F32)?,
        })
    }

    fn mlp<P>(
        &mut self,
        p: &str,
        projection: fn(&mut Self, &str, usize, usize) -> Result<P, String>,
    ) -> Result<Projections<P>, String> {
        Ok(Projections {
            reuse_gate_input: true, // FP8 uses only the activation's dynamic scale.
            gate: projection(self, &format!("{p}.mlp.gate_proj"), INTERMEDIATE, HIDDEN)?,
            up: projection(self, &format!("{p}.mlp.up_proj"), INTERMEDIATE, HIDDEN)?,
            down: projection(self, &format!("{p}.mlp.down_proj"), HIDDEN, INTERMEDIATE)?,
        })
    }

    fn full(&mut self, p: &str) -> Result<FullAttention, String> {
        let q = QUERY_HEADS * HEAD_DIM;
        let kv = KV_HEADS * HEAD_DIM;
        Ok(FullAttention {
            q: self.fp8(&format!("{p}.q_proj"), 2 * q, HIDDEN)?,
            k: self.fp8(&format!("{p}.k_proj"), kv, HIDDEN)?,
            v: self.fp8(&format!("{p}.v_proj"), kv, HIDDEN)?,
            o: self.fp8(&format!("{p}.o_proj"), HIDDEN, q)?,
            q_norm: self.tensor(&format!("{p}.q_norm.weight"), DType::BF16, &[HEAD_DIM])?,
            k_norm: self.tensor(&format!("{p}.k_norm.weight"), DType::BF16, &[HEAD_DIM])?,
            k_scale: self.scalar(&format!("{p}.k_scale"), DType::BF16)?,
            v_scale: self.scalar(&format!("{p}.v_scale"), DType::BF16)?,
        })
    }

    fn linear(&mut self, p: &str) -> Result<LinearAttention, String> {
        Ok(LinearAttention {
            qkv: self.fp8(&format!("{p}.in_proj_qkv"), CONV_CHANNELS, HIDDEN)?,
            z: self.fp8(&format!("{p}.in_proj_z"), LINEAR_VALUES, HIDDEN)?,
            out: self.fp8(&format!("{p}.out_proj"), HIDDEN, LINEAR_VALUES)?,
            a: self.tensor(
                &format!("{p}.in_proj_a.weight"),
                DType::BF16,
                &[LINEAR_VALUE_HEADS, HIDDEN],
            )?,
            b: self.tensor(
                &format!("{p}.in_proj_b.weight"),
                DType::BF16,
                &[LINEAR_VALUE_HEADS, HIDDEN],
            )?,
            conv: self.tensor(
                &format!("{p}.conv1d.weight"),
                DType::BF16,
                &[CONV_CHANNELS, 1, CONV_TAPS],
            )?,
            a_log: self.tensor(&format!("{p}.A_log"), DType::BF16, &[LINEAR_VALUE_HEADS])?,
            dt_bias: self.tensor(&format!("{p}.dt_bias"), DType::BF16, &[LINEAR_VALUE_HEADS])?,
            norm: self.tensor(
                &format!("{p}.norm.weight"),
                DType::BF16,
                &[LINEAR_VALUE_DIM],
            )?,
        })
    }
}

impl<'a> Qwen35Binding<'a> {
    /// Binding requires verified shard ownership, including for a single-file checkpoint.
    ///
    /// ```compile_fail,E0308
    /// use bare_model::{qwen35::{Qwen35Binding, Qwen35Config}, ShardedSafetensors};
    /// fn unchecked(cfg: &Qwen35Config, shards: &ShardedSafetensors) {
    ///     let _ = Qwen35Binding::bind(cfg, shards);
    /// }
    /// ```
    pub fn bind(cfg: &Qwen35Config, archive: &'a Qwen35Archive) -> Result<Self, String> {
        let mut b = Binder {
            archive: archive.as_sharded(),
            tensors: vec![],
            payload: 0,
            arena: 0,
        };
        let embed = b.tensor(
            "model.language_model.embed_tokens.weight",
            DType::BF16,
            &[VOCAB, HIDDEN],
        )?;
        let final_norm = b.tensor("model.language_model.norm.weight", DType::BF16, &[HIDDEN])?;
        let lm_head = b.fp8("lm_head", VOCAB, HIDDEN)?;
        let mut layers = Vec::with_capacity(LAYERS);
        for (i, kind) in cfg.layer_types().iter().enumerate() {
            let p = format!("model.language_model.layers.{i}");
            layers.push(Layer {
                input_norm: b.tensor(
                    &format!("{p}.input_layernorm.weight"),
                    DType::BF16,
                    &[HIDDEN],
                )?,
                post_attention_norm: b.tensor(
                    &format!("{p}.post_attention_layernorm.weight"),
                    DType::BF16,
                    &[HIDDEN],
                )?,
                attention: match kind {
                    LayerType::LinearAttention => {
                        Attention::Linear(b.linear(&format!("{p}.linear_attn"))?)
                    }
                    LayerType::FullAttention => Attention::Full(b.full(&format!("{p}.self_attn"))?),
                },
                mlp: if i < FIRST_FP8_MLP {
                    let mut projections = b.mlp(&p, Binder::packed)?;
                    let gate = projections.gate.input_global_scale;
                    let up = projections.up.input_global_scale;
                    // Equal calibration bytes allow both branches to consume one quantized input.
                    projections.reuse_gate_input =
                        b.tensors[gate.index].view.data == b.tensors[up.index].view.data;
                    Mlp::Nvfp4(projections)
                } else {
                    Mlp::Fp8(b.mlp(&p, Binder::fp8)?)
                },
            });
        }
        let consumed: HashSet<_> = b
            .tensors
            .iter()
            .map(|t| t.view.meta.name.as_str())
            .collect();
        if let Some(extra) = archive.text_names().filter(|n| !consumed.contains(n)).min() {
            return Err(format!("unexpected text tensor {extra}"));
        }
        Ok(Self {
            weights: Qwen35Weights {
                embed,
                final_norm,
                lm_head,
                layers,
            },
            tensors: b.tensors,
            weight_payload: b.payload,
            weight_arena: b.arena,
            max_context: cfg.max_position_embeddings,
        })
    }

    pub fn tensors(&self) -> &[BoundTensor<'a>] {
        &self.tensors
    }
    pub(super) fn staging_bytes(&self) -> usize {
        self.tensors
            .iter()
            .map(BoundTensor::staging_bytes)
            .max()
            .unwrap_or(0)
    }
    pub fn weights(&self) -> &Qwen35Weights {
        &self.weights
    }

    pub fn into_weights(self) -> Qwen35Weights {
        self.weights
    }
    pub fn tensor(&self, id: TensorId) -> &BoundTensor<'a> {
        &self.tensors[id.index]
    }
}
