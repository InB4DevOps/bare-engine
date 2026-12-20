//! Qwen3.5 compressed-tensors projections, full attention and gated delta rule on GB10.
use crate::ffi::{cuLaunchKernel, CUfunction};
use crate::{check, CudaError, CudaModule, CudaStream};
use std::ffi::c_void;

const CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen35.cubin"));

/// Device addresses for a projection. `project` expects row-major weights;
/// `project_interleaved` expects the same matrix reordered in eight-row tiles.
#[derive(Clone, Copy)]
pub enum ProjectionWeights {
    Fp8 {
        weight: u64,
        /// BF16 `[out]`.
        channel_scale: u64,
    },
    /// One-row 5120-wide projection; `weight` was produced by `cache_fp8_decode`.
    Fp8Decode {
        weight: u64,
        channel_scale: u64,
    },
    /// One-row MLP with (512,128) packed weight tiles and a `cache_nvfp4_scales`
    /// block-scale cache. Use `project_target_tiled_scales` or `try_nvfp4_gate_up`.
    Nvfp4Decode {
        packed: u64,
        block_scale: u64,
        input_global_scale: u64,
        weight_global_scale: u64,
    },
    Nvfp4 {
        /// U8 `[out, in/2]`; low nibble comes first.
        packed: u64,
        /// E4M3 `[out, in/16]`.
        block_scale: u64,
        /// Each points directly to its serialized positive FP32 divisor.
        input_global_scale: u64,
        weight_global_scale: u64,
    },
}

/// Number of matrix rows and bytes per input stripe in a native Qwen weight tile.
/// The same shape rule is used for upload and kernel dispatch.
pub fn target_weight_tile(fp8: bool, rows: usize, row_bytes: usize) -> (usize, usize) {
    if fp8 && rows.is_multiple_of(512) && row_bytes.is_multiple_of(64) {
        (512, 64)
    } else if !fp8 && matches!((rows, row_bytes), (17408, 2560) | (5120, 8704)) {
        (512, 128)
    } else {
        (128, 32)
    }
}

/// Full fallback masks and one 64-bit stripe bitmap per eight outputs.
pub fn fp8_decode_cache_bytes(n: usize) -> usize {
    n * (5120 + 1)
}

fn fp8_group<const N: usize>(
    weights: [ProjectionWeights; N], rows: u32,
) -> Option<(bool, [(u64, u64); N])> {
    let cached = matches!(weights[0], ProjectionWeights::Fp8Decode { .. });
    let mut group = [(0, 0); N];
    for (dst, w) in group.iter_mut().zip(weights) {
        *dst = match w {
            ProjectionWeights::Fp8 { weight, channel_scale } if !cached => (weight, channel_scale),
            ProjectionWeights::Fp8Decode { weight, channel_scale } if cached && rows == 1 => (weight, channel_scale),
            _ => return None,
        };
    }
    Some((cached, group))
}

const SCALE_FRAGMENTS: usize = 5120 * 17408 / 256;
/// Ten bytes per 16 scales, one base byte per eight fragments, a fallback
/// device pointer, and padding for the next arena allocation.
pub const DECODE_SCALE_BYTES: usize = (SCALE_FRAGMENTS * 10 + SCALE_FRAGMENTS / 8 + 8).next_multiple_of(256);

impl ProjectionWeights {
    fn nvfp4_args(self) -> Option<(u64, u64, u64, u64)> {
        match self {
            Self::Nvfp4 { packed, block_scale, input_global_scale, weight_global_scale }
            | Self::Nvfp4Decode { packed, block_scale, input_global_scale, weight_global_scale } =>
                Some((packed, block_scale, input_global_scale, weight_global_scale)),
            _ => None,
        }
    }

    /// Contiguous quantized rows followed by the activation scales. For every
    /// supported model width this fits inside one chunk-sized FP32 input slab.
    pub fn scratch_bytes(self, rows: u32, input_width: u32) -> usize {
        let k = input_width as usize;
        rows as usize
            * match self {
                Self::Fp8 { .. } | Self::Fp8Decode { .. } => k + 4,
                Self::Nvfp4 { .. } | Self::Nvfp4Decode { .. } => k / 2 + k / 16,
            }
    }
}

#[derive(Clone, Copy)]
pub enum ProjectionOutput {
    Bf16(u64),
    /// The reference head emits BF16, then widens to the sampler's FP32 logits.
    LogitsF32(u64),
}

#[derive(Clone, Copy)]
pub struct AttentionNorm {
    /// Serialized BF16 `[256]` offsets (the kernel adds one).
    pub q_weight: u64,
    pub k_weight: u64,
    pub eps: f32,
    pub rope_theta: f32,
}

#[derive(Clone, Copy)]
pub struct AttentionCache {
    /// Two E4M3 `[capacity,4,256]` planes for one full-attention layer.
    pub key: u64,
    pub value: u64,
    /// Device addresses of the separate serialized BF16 dequantization scales.
    pub k_scale: u64,
    pub v_scale: u64,
    pub capacity: u32,
}

/// Contiguous BF16 projections for a single sequence, in token order.
#[derive(Clone, Copy)]
pub struct DeltaInputs {
    /// `[rows,10240]`, concatenated Q, K, V (2048 + 2048 + 6144).
    pub qkv: u64,
    /// `[rows,6144]`, output gate.
    pub z: u64,
    /// `[rows,48]`, from BF16 `in_proj_a` (decay).
    pub a: u64,
    /// `[rows,48]`, from BF16 `in_proj_b` (update).
    pub b: u64,
}

#[derive(Clone, Copy)]
pub struct DeltaWeights {
    /// Serialized BF16 `[10240,1,4]`, oldest tap first.
    pub conv: u64,
    /// Serialized BF16 `[48]` (widen before exponentiating).
    pub a_log: u64,
    /// Serialized BF16 `[48]`.
    pub dt_bias: u64,
    /// Serialized BF16 `[128]`, direct multiplier, shared by all heads.
    pub norm: u64,
    pub eps: f32,
}

/// One linear layer of one sequence. Zero both regions for a fresh sequence.
#[derive(Clone, Copy)]
pub struct DeltaState {
    /// FP32 `[48,128,128]`, value head, value coordinate, contiguous key coordinate.
    pub matrix: u64,
    /// BF16 `[3,10240]`, raw pre-convolution QKV, oldest row first.
    pub history: u64,
}

/// Either an already normalized MLP input, or the inputs to its residual add/RMS norm.
pub enum GateUpInput {
    Normalized(u64),
    PostAttention { residual: u64, branch: u64, weight: u64, eps: f32 },
}

pub enum GateUpOutput {
    Bf16(u64),
    /// Packed E2M1 data followed by one E4M3 scale per 16 elements.
    Nvfp4 { scratch: u64, input_global: u64 },
}

impl From<u64> for GateUpOutput {
    fn from(out: u64) -> Self {
        Self::Bf16(out)
    }
}

/// Store normalized BF16 output in the supplied slab, or use it for the
/// recurrent output and place normalized FP8 data and scales in delta scratch.
pub enum DeltaOutput {
    Bf16(u64),
    Fp8InScratch { recurrent: u64 },
}

impl From<u64> for DeltaOutput {
    fn from(out: u64) -> Self {
        Self::Bf16(out)
    }
}

pub struct Qwen35Kernels {
    solo: solo::Kernels,
    capture_feature: CUfunction,
    _module: CudaModule,
    quant_fp8: CUfunction,
    row_major: ProjectionFunctions,
    interleaved: ProjectionFunctions,
    paired: ProjectionFunctions,
    wide: ProjectionFunctions,
    wide_tiled_scales: ProjectionFunctions,
    fp8_prefill: CUfunction,
    fp8_decode: CUfunction,
    cache_fp8: CUfunction,
    fp8_cached: CUfunction,
    cached_linear: CUfunction,
    cached_qkv: CUfunction,
    fp8_block: CUfunction,
    fp8_qkv: CUfunction,
    linear_inputs: CUfunction,
    nvfp4_mlp: CUfunction,
    pack_mlp_scales: CUfunction,
    decode_gate_up: CUfunction,
    decode_down: CUfunction,
    nvfp4_gate_up: CUfunction,
    cache_scales: CUfunction,
    cached_gate_up: CUfunction,
    cached_nvfp4: CUfunction,
    nvfp4_gate_up_prefill: CUfunction,
    nvfp4_gate_up_quantized: CUfunction,
    nvfp4_down_prefill: CUfunction,
    quant_fp8_vector: CUfunction,
    quant_fp8_one: CUfunction,
    quant_nvfp4: CUfunction,
    prepare_qkv: CUfunction,
    attend: CUfunction,
    flash: CUfunction,
    flash_verify: CUfunction,
    flash_verify_long: CUfunction,
    flash_verify_64k: CUfunction,
    flash_prefix_one: CUfunction,
    flash_tail_one: CUfunction,
    flash_pack: CUfunction,
    flash_packed: CUfunction,
    flash_packed_merge: CUfunction,
    merge_gate: CUfunction,
    delta_conv: CUfunction,
    delta_conv_prefill: CUfunction,
    delta_prepare: CUfunction,
    delta_recur: CUfunction,
    delta_recur_prefill: CUfunction,
    delta_norm: CUfunction,
    delta_norm_quant: CUfunction,
    hidden_norm: CUfunction,
    hidden_norm_vector: CUfunction,
    embed_prompt: CUfunction,
    hidden_norm_nvfp4: CUfunction,
    delta_ab: CUfunction,
    delta_ab_decode: CUfunction,
    delta_ab_block: CUfunction,
    delta_ab_prefill: CUfunction,
    swiglu: CUfunction,
}

struct ProjectionFunctions {
    fp8: CUfunction,
    nvfp4: CUfunction,
}

// SAFETY: handles are immutable, owned by the retained module, and the driver
// accepts concurrent launches with separate argument lists and streams.
unsafe impl Send for Qwen35Kernels {}
unsafe impl Sync for Qwen35Kernels {}

fn launch(
    func: CUfunction,
    grid: (u32, u32),
    threads: u32,
    stream: &CudaStream,
    args: &mut [*mut c_void],
) -> Result<(), CudaError> {
    launch_shared(func, grid, threads, stream, args, 0)
}

fn launch_shared(
    func: CUfunction,
    grid: (u32, u32),
    threads: u32,
    stream: &CudaStream,
    args: &mut [*mut c_void],
    shared_bytes: u32,
) -> Result<(), CudaError> {
    check(
        unsafe {
            cuLaunchKernel(
                func,
                grid.0,
                grid.1,
                1,
                threads,
                1,
                1,
                shared_bytes,
                stream.raw(),
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        },
        "qwen35: cuLaunchKernel",
    )
}

// Three one-producer transaction barriers sit just beyond the 48 KiB operand tile.
const FP8_BARRIER_BYTES: u32 = 3 * size_of::<u64>() as u32;

fn fp8_prefill_eligible(rows: u32, k: u32, scratch: u64) -> bool {
    // fp8_stage indexes 512 channels with signed int offsets in uint4s.
    // Keep larger matrices on the general kernel's size_t indexing.
    const MAX_K: u32 = (i32::MAX as u32 + 1) / (512 / 16);
    k <= MAX_K && TMA_PREFILL_ROWS.contains(&rows) && scratch.is_multiple_of(16)
}

#[test]
fn fp8_prefill_requires_representable_weight_offsets() {
    // At 64 MiB per row the last stripe still starts below 2^31 uint4s.
    let width = 64 * 1024 * 1024;
    assert!(fp8_prefill_eligible(65, width, 16));
    assert!(!fp8_prefill_eligible(65, width + 64, 16));
    assert!(!fp8_prefill_eligible(2048, 2 * width + 64, 16));
}

// Driver copies scalar/pointer arguments during cuLaunchKernel.
macro_rules! args {
    ($($arg:ident),*) => { &mut [$(std::ptr::from_ref(&$arg).cast_mut().cast::<c_void>()),*] };
}

#[test]
#[ignore = "requires GB10 for exact FP8 activation comparison"]
fn fp8_decode_matches_vector_bytes_and_scale() {
    use crate::{copy_from_device_sync, copy_to_device_sync, CudaContext, CudaDevice, DeviceBuffer};
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let stream = CudaStream::new().unwrap();
    let kernels = Qwen35Kernels::load().unwrap();
    assert_eq!(kernels.fp8_quantizer(4, 1, 17408), (kernels.quant_fp8_vector, 256));
    for k in [5120u32, 6144] {
        let input = DeviceBuffer::alloc(2 * k as usize).unwrap();
        let output = DeviceBuffer::alloc(k as usize + 4).unwrap();
        let x = input.as_device_ptr();
        let decode = kernels.fp8_quantizer(x, 1, k);
        assert_eq!(decode, (kernels.quant_fp8_one, k / 8));
        assert_eq!(kernels.fp8_quantizer(x + 2, 1, k), (kernels.quant_fp8, 128));
        assert_eq!(kernels.fp8_quantizer(x, 2, k), (kernels.quant_fp8_vector, 256));
        let q = output.as_device_ptr();
        let scales = q + u64::from(k);
        let run = |(kernel, threads), guard| {
            let mut bytes = vec![guard; k as usize + 4];
            copy_to_device_sync(q, &bytes).unwrap();
            launch(kernel, (1, 1), threads, &stream, args![x, q, scales, k]).unwrap();
            stream.synchronize().unwrap();
            copy_from_device_sync(&mut bytes, q).unwrap();
            bytes
        };
        for peak in [0u16, 0x3800, 0xc300, 0x7fc0, 0x7f80] {
            // Exercise the scale floor, the last warp's contribution and nonfinite inputs.
            let data: Vec<_> = (0..k)
                .flat_map(|i| {
                    let bits = if i == k - 1 {
                        peak
                    } else {
                        peak.min(0x4100).saturating_sub(1 + (i * 13 % 1024) as u16)
                    };
                    bits.to_le_bytes()
                })
                .collect();
            copy_to_device_sync(x, &data).unwrap();
            let expected = run((kernels.quant_fp8_vector, 256), 0);
            let actual = run(decode, 0xff);
            assert_eq!(actual, expected, "width={k}, last BF16={peak:#x}");
        }
    }
}

fn fp8_activation_map(
    scratch: u64,
    rows: u32,
    k: u32,
) -> Result<crate::ffi::CUtensorMap, CudaError> {
    tensor_map(scratch, u64::from(k), u64::from(rows), [64, 128], crate::ffi::CU_TENSOR_MAP_SWIZZLE_64B)
}

pub(crate) fn tensor_map(
    base: u64,
    width: u64,
    height: u64,
    tile: [u32; 2],
    swizzle: i32,
) -> Result<crate::ffi::CUtensorMap, CudaError> {
    use crate::ffi;
    let mut map = ffi::CUtensorMap([0; 16]);
    check(
        unsafe {
            ffi::cuTensorMapEncodeTiled(
                &mut map,
                ffi::CU_TENSOR_MAP_DATA_TYPE_UINT8,
                2,
                base as *mut c_void,
                [width, height].as_ptr(),
                [width].as_ptr(),
                tile.as_ptr(),
                [1, 1].as_ptr(),
                ffi::CU_TENSOR_MAP_INTERLEAVE_NONE,
                swizzle,
                ffi::CU_TENSOR_MAP_L2_PROMOTION_NONE,
                ffi::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
            )
        },
        "encode Qwen prefill tensor map",
    )?;
    Ok(map)
}

#[test]
#[ignore = "needs a GB10 GPU"]
fn packed_attention_preserves_underflow_across_stripe_boundary() {
    use crate::{CudaContext, CudaDevice, DeviceBuffer};

    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let stream = CudaStream::new().unwrap();
    let kernels = Qwen35Kernels::load().unwrap();
    // One 128-query tile crosses key 352. In split 2, constant packed
    // stripes give logits 0, 64, 128, 128 and values -1, 0, 0, 1.
    let (position, rows, kv) = (342u32, 20u32, 0u32);
    let mut query = DeviceBuffer::alloc_managed(rows as usize * 24 * 256 * 2).unwrap();
    let mut keys = DeviceBuffer::alloc_managed(384 * 256 * 2).unwrap();
    let mut values = DeviceBuffer::alloc_managed(384 * 256 * 2).unwrap();
    let partials = DeviceBuffer::alloc_managed(rows as usize * 6 * 4 * 258 * 4).unwrap();
    unsafe {
        query.as_host_slice_mut::<u16>().fill(0x3f80); // BF16 1, also the key scale
        let k = keys.as_host_slice_mut::<u16>();
        k[..288 * 256].fill(0);
        k[288 * 256..320 * 256].fill(0x4080); // BF16 4
        k[320 * 256..].fill(0x4100); // BF16 8
        let v = values.as_host_slice_mut::<u16>();
        v.fill(0);
        v[256 * 256..288 * 256].fill(0xbc00); // FP16 -1
        v[352 * 256..].fill(0x3c00); // FP16 1
    }
    let q = query.as_device_ptr();
    let k = keys.as_device_ptr();
    let v = values.as_device_ptr();
    let out = partials.as_device_ptr();
    launch(
        kernels.flash_packed,
        (1, 4),
        256,
        &stream,
        args![q, k, v, q, position, rows, out, kv],
    )
    .unwrap();
    stream.synchronize().unwrap();
    let p = unsafe { partials.as_host_slice::<f32>() };
    // Two rescalings by exp(-64) underflow to -0. A fully masked fourth
    // accumulation would turn it into +0, which the merge would hide.
    assert_eq!(p[2 * 258].to_bits(), (-0.0f32).to_bits());
    assert_eq!(p[(10 * 6 * 4 + 2) * 258], 1.0);
}

#[test]
#[ignore = "GB10"]
fn one_row_prefix_matches_causal() {
    use crate::{CudaContext, CudaDevice, DeviceBuffer};

    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let stream = CudaStream::new().unwrap();
    let kernels = Qwen35Kernels::load().unwrap();
    let mut query = DeviceBuffer::alloc_managed(24 * 256 * 2).unwrap();
    let mut cache = DeviceBuffer::alloc_managed(32769 * 1024 * 2).unwrap();
    let bytes = Qwen35Kernels::attention_scratch_bytes(1);
    let reference = DeviceBuffer::alloc_managed(bytes).unwrap();
    let mut result = DeviceBuffer::alloc_managed(bytes + 64).unwrap();
    unsafe {
        for (i, x) in query.as_host_slice_mut::<u16>().iter_mut().enumerate() {
            *x = 0x3d60 + (i % 512) as u16;
        }
        let mut rng = 19u32;
        for x in cache.as_host_slice_mut::<u8>() {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            *x = (rng >> 24) as u8 & 0xdf;
        }
    }
    let q = query.as_device_ptr(); // Also a non-unit BF16 scale.
    let k = cache.as_device_ptr();
    let v = k + 32769 * 1024;
    let expected = reference.as_device_ptr();
    let out = result.as_device_ptr() + 32;
    let rows = 1u32;
    for pos in [1023u32, 1024, 1055, 1056, 1279, 1280, 16383, 16384, 16385, 32768] {
        unsafe { result.as_host_slice_mut::<u8>() }.fill(0xa5);
        let used = kernels.try_one_row_prefix(&stream, q, k, v, q, pos, rows, out).unwrap();
        assert_eq!(used, pos >= 1024);
        if !used {
            continue;
        }
        let tiles = (pos * 6 % 16 + 6).div_ceil(16);
        launch(kernels.flash_verify_64k, (tiles, 16), 256, &stream,
               args![q, k, v, q, pos, rows, expected]).unwrap();
        stream.synchronize().unwrap();
        let data = unsafe { result.as_host_slice::<u8>() };
        assert_eq!(&data[..32], &[0xa5; 32]);
        assert_eq!(&data[32 + bytes..], &[0xa5; 32]);
        let reference = unsafe { reference.as_host_slice::<u8>() };
        let mismatch = data[32..32 + bytes].iter().zip(reference).position(|(a, b)| a != b);
        assert_eq!(mismatch, None, "partial byte at position {pos}");
    }
}

#[test]
#[ignore = "GB10"]
fn fp8_decode_cache_matches_original() {
    use crate::{CudaContext, CudaDevice, DeviceBuffer};
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let stream = CudaStream::new().unwrap();
    let kernels = Qwen35Kernels::load().unwrap();
    const N: usize = 1024;
    let mut x = DeviceBuffer::alloc_managed(5120 * 2).unwrap();
    let mut w = DeviceBuffer::alloc_managed(N * 5120).unwrap();
    let mut scales = DeviceBuffer::alloc_managed(N * 2).unwrap();
    let size = fp8_decode_cache_bytes(N);
    let mut packed = DeviceBuffer::alloc_managed(size + 256).unwrap();
    let tmp = DeviceBuffer::alloc(5120 + 4).unwrap();
    let expected = DeviceBuffer::alloc_managed(N * 4).unwrap();
    let mut actual = DeviceBuffer::alloc_managed(N * 4 + 32).unwrap();
    unsafe {
        let mut rng = 43u32;
        let mut next = || {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (rng >> 16) as u16
        };
        for a in x.as_host_slice_mut::<u16>() {
            *a = 0x3c00 | (next() & 0x83ff);
        }
        for a in scales.as_host_slice_mut::<u16>() {
            *a = 0x3b00 + next() % 317;
        }
        // Two adjacent stripes supply each lane's 32 bytes. Mix all
        // compact mask counts with dense masks, including the final stripe.
        for (i, a) in w.as_host_slice_mut::<u8>().iter_mut().enumerate() {
            let stripe = i / (512 * 128);
            let pos = i % 16 + (i / (512 * 64) % 2) * 16;
            let exceptions = [0, 1, 2, 3, 4, 32][stripe % 6];
            let low = (pos + i / 16 % 32 + stripe) % 32 < exceptions;
            *a = (next() as u8 & 0xbe) | if low { 0 } else { 0x40 };
        }
        packed.as_host_slice_mut::<u8>().fill(0xa5);
        let p = packed.as_device_ptr() + 128;
        kernels.cache_fp8_decode(&stream, w.as_device_ptr(), N as u32, p).unwrap();
        stream.synchronize().unwrap();
        let bytes = packed.as_host_slice::<u8>();
        assert_eq!(&bytes[..128], &[0xa5; 128]);
        assert_eq!(&bytes[size + 128..], &[0xa5; 128]);
        for wide in [false, true] {
            let output = |ptr| if wide { ProjectionOutput::LogitsF32(ptr) } else { ProjectionOutput::Bf16(ptr) };
            let input = Some(x.as_device_ptr());
            let channel_scale = scales.as_device_ptr();
            actual.as_host_slice_mut::<u8>().fill(0xa5);
            kernels.project_target(&stream, input, ProjectionWeights::Fp8 {
                weight: w.as_device_ptr(), channel_scale
            }, 1, 5120, N as u32, tmp.as_device_ptr(), output(expected.as_device_ptr())).unwrap();
            kernels.project_target(&stream, input, ProjectionWeights::Fp8Decode {
                weight: p, channel_scale
            }, 1, 5120, N as u32, tmp.as_device_ptr(), output(actual.as_device_ptr()+16)).unwrap();
            stream.synchronize().unwrap();
            let len = N * if wide { 4 } else { 2 };
            let bytes = actual.as_host_slice::<u8>();
            assert_eq!(&bytes[..16], &[0xa5; 16]);
            assert!(bytes[16+len..].iter().all(|&b| b == 0xa5));
            assert_eq!(&bytes[16..16+len], &expected.as_host_slice::<u8>()[..len]);
        }
    }
}

#[test]
#[ignore = "GB10"]
fn linear_inputs_match_separate() {
    use crate::{CudaContext, CudaDevice, DeviceBuffer};

    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let stream = CudaStream::new().unwrap();
    let kernels = Qwen35Kernels::load().unwrap();
    let mut x = DeviceBuffer::alloc_managed(32 * 5120 * 2 + 2).unwrap();
    let mut w = DeviceBuffer::alloc_managed(16384 * 5120).unwrap();
    let mut scales = DeviceBuffer::alloc_managed(16384 * 2).unwrap();
    let mut gates = DeviceBuffer::alloc_managed(96 * 5120 * 2).unwrap();
    unsafe {
        let mut rng = 3u32;
        let mut next = || {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (rng >> 16) as u16
        };
        for buf in [&mut x, &mut gates] {
            for a in buf.as_host_slice_mut::<u16>() {
                *a = 0x3c00 | (next() & 0x83ff);
            }
        }
        // Channel zero must cancel 1 and -1 before adding 2^-26, first
        // within lane 0 and then across lanes 0/16 (as in kbench).
        let bf16 = |v: f32| (v.to_bits() >> 16) as u16;
        gates.as_host_slice_mut::<u16>()[..5120].fill(bf16(1.));
        for (row, negative, tiny) in [(30, 32, 64), (31, 16, 1)] {
            let values = &mut x.as_host_slice_mut::<u16>()[row * 5120..][..5120];
            values.fill(0);
            values[0] = bf16(1.);
            values[negative] = bf16(-1.);
            values[tiny] = bf16(2.0f32.powi(-26));
        }
        for a in w.as_host_slice_mut::<u8>() {
            *a = next() as u8 & 0xbf;
        }
        for a in scales.as_host_slice_mut::<u16>() {
            *a = 0x3b00 + next() % 317;
        }
    }
    let weights = [0, 10240].map(|start| ProjectionWeights::Fp8 {
        weight: w.as_device_ptr() + start * 5120,
        channel_scale: scales.as_device_ptr() + start * 2,
    });
    let wa = gates.as_device_ptr();
    let wb = wa + 48 * 5120 * 2;
    let mut scratch = DeviceBuffer::alloc_managed(weights[0].scratch_bytes(32, 5120)).unwrap();
    let tmp = scratch.as_device_ptr();
    let input = x.as_device_ptr();
    let cache = DeviceBuffer::alloc(fp8_decode_cache_bytes(16384)).unwrap();
    unsafe {
        kernels.cache_fp8_decode(&stream, w.as_device_ptr(), 16384, cache.as_device_ptr()).unwrap();
    }
    let packed = [0, 10240].map(|start| ProjectionWeights::Fp8Decode {
        weight: cache.as_device_ptr() + fp8_decode_cache_bytes(start) as u64,
        channel_scale: scales.as_device_ptr() + start as u64 * 2,
    });
    for (rows, group) in [(1u32, weights), (1, packed), (32, weights)] {
        let bytes = rows as usize * (16384 + 96) * 2;
        let separate = DeviceBuffer::alloc_managed(bytes).unwrap();
        let mut joined = DeviceBuffer::alloc_managed(bytes + 32).unwrap();
        let out = joined.as_device_ptr() + 16;
        unsafe {
            joined.as_host_slice_mut::<u8>().fill(0xa5);
            let try_join = |x, m| kernels.try_linear_inputs(&stream, x, group, [wa, wb], m, tmp, out).unwrap();
            if rows == 32 {
                assert!(!try_join(input, 31));
                assert!(!kernels.try_linear_inputs(&stream, input, packed, [wa, wb], rows, tmp, out).unwrap());
            }
            assert!(!try_join(input + 2, rows));
            let mut dst = separate.as_device_ptr();
            for (weight, n) in weights.into_iter().zip([10240, 6144]) {
                kernels.project_target(&stream, Some(input), weight, rows, 5120, n, tmp,
                                       ProjectionOutput::Bf16(dst)).unwrap();
                dst += u64::from(rows * n) * 2;
            }
            kernels.delta_ab(&stream, rows, input, wa, wb, dst, dst + u64::from(rows) * 96).unwrap();
            // The grouped path must produce its own quantized activations.
            stream.synchronize().unwrap();
            scratch.as_host_slice_mut::<u8>().fill(0xa5);
            assert!(try_join(input, rows));
        }
        stream.synchronize().unwrap();
        let result = unsafe { joined.as_host_slice::<u8>() };
        assert_eq!(&result[..16], &[0xa5; 16]);
        assert_eq!(&result[bytes + 16..], &[0xa5; 16]);
        let expected = unsafe { separate.as_host_slice::<u8>() };
        let mismatch = result[16..16 + bytes].iter().zip(expected).position(|(a, b)| a != b);
        assert_eq!(mismatch, None, "first mismatched output byte, rows={rows}");
        if rows == 32 {
            for row in [30, 31] {
                let i = 16 + (32 * 16384 + row * 48) * 2;
                assert_eq!(&result[i..i + 2], &0x3280u16.to_ne_bytes()); // BF16 2^-26
            }
        }
    }
}

#[test]
#[ignore = "GB10"]
fn fp8_qkv_matches_separate() {
    use crate::{CudaContext, CudaDevice, DeviceBuffer};

    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let stream = CudaStream::new().unwrap();
    let kernels = Qwen35Kernels::load().unwrap();
    let mut x = DeviceBuffer::alloc_managed(32 * 5120 * 2).unwrap();
    let mut w = DeviceBuffer::alloc_managed(14336 * 5120).unwrap();
    let mut scales = DeviceBuffer::alloc_managed(14336 * 2).unwrap();
    unsafe {
        for (i, a) in x.as_host_slice_mut::<u16>().iter_mut().enumerate() {
            *a = 0x3e00 + (i % 389) as u16;
        }
        let mut rng = 3u32;
        for a in w.as_host_slice_mut::<u8>() {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            *a = (rng >> 24) as u8 & 0xbf;
        }
        for (i, a) in scales.as_host_slice_mut::<u16>().iter_mut().enumerate() {
            *a = 0x3b00 + (i % 317) as u16;
        }
    }
    let weights = [0, 12288, 13312].map(|start| ProjectionWeights::Fp8 {
        weight: w.as_device_ptr() + start * 5120,
        channel_scale: scales.as_device_ptr() + start * 2,
    });
    let scratch = DeviceBuffer::alloc_managed(weights[0].scratch_bytes(32, 5120)).unwrap();
    let input = x.as_device_ptr();
    let tmp = scratch.as_device_ptr();
    let cache = DeviceBuffer::alloc(fp8_decode_cache_bytes(14336)).unwrap();
    unsafe {
        kernels.cache_fp8_decode(&stream, w.as_device_ptr(), 14336, cache.as_device_ptr()).unwrap();
    }
    let packed = [0, 12288, 13312].map(|start| ProjectionWeights::Fp8Decode {
        weight: cache.as_device_ptr() + fp8_decode_cache_bytes(start) as u64,
        channel_scale: scales.as_device_ptr() + start as u64 * 2,
    });
    for (rows, group) in [(1u32, weights), (1, packed), (32, weights)] {
        let bytes = rows as usize * 14336 * 2;
        let separate = DeviceBuffer::alloc_managed(bytes).unwrap();
        let mut joined = DeviceBuffer::alloc_managed(bytes + 32).unwrap();
        let out = joined.as_device_ptr() + 16;
        unsafe {
            joined.as_host_slice_mut::<u8>().fill(0xa5);
            assert!(!kernels.try_fp8_qkv(&stream, input, weights, 31, tmp, out).unwrap());
            assert!(!kernels.try_fp8_qkv(&stream, input + 2, weights, rows, tmp, out).unwrap());
            let mut dst = separate.as_device_ptr();
            for (weight, n) in weights.into_iter().zip([12288, 1024, 1024]) {
                kernels.project_target(&stream, Some(input), weight, rows, 5120, n, tmp,
                                       ProjectionOutput::Bf16(dst)).unwrap();
                dst += u64::from(rows * n) * 2;
            }
            assert!(!kernels.try_fp8_qkv(&stream, input, [packed[0], weights[1], weights[2]], rows, tmp, out).unwrap());
            assert!(kernels.try_fp8_qkv(&stream, input, group, rows, tmp, out).unwrap());
        }
        stream.synchronize().unwrap();
        let result = unsafe { joined.as_host_slice::<u8>() };
        assert_eq!(&result[..16], &[0xa5; 16]);
        assert_eq!(&result[bytes + 16..], &[0xa5; 16]);
        let expected = unsafe { separate.as_host_slice::<u8>() };
        let mismatch = result[16..16 + bytes].iter().zip(expected).position(|(a, b)| a != b);
        assert_eq!(mismatch, None, "first mismatched output byte, rows={rows}");
    }
}

const NVFP4_STAGE_BYTES: u32 = 128 * (128 + 16 + 128 + 16);

/// One layer's compact gate, up and down scales in a device allocation.
#[derive(Clone, Copy)]
pub struct MlpScales<'a> {
    buffer: &'a crate::DeviceBuffer,
    offset: usize,
}

impl<'a> MlpScales<'a> {
    // Each group of 256 weights has eight offset bytes and one base.
    const FRAGMENTS: usize = 5120 * 17408 / 256;
    const MATRIX_BYTES: usize = Self::FRAGMENTS * 9;
    pub const BYTES: usize = 3 * Self::MATRIX_BYTES;

    pub fn for_layer(buffer: &'a crate::DeviceBuffer, layer: usize) -> Option<Self> {
        if layer >= buffer.len_bytes() / Self::BYTES {
            return None;
        }
        Some(Self { buffer, offset: layer * Self::BYTES })
    }

    fn ptr(self, matrix: usize) -> u64 {
        self.buffer.as_device_ptr() + (self.offset + matrix * Self::MATRIX_BYTES) as u64
    }
}

/// Prefill chunks above the small-batch kernels' range on GB10. Keep
/// packed gate/up output and downstream projection dispatch in sync.
pub const TMA_PREFILL_ROWS: std::ops::RangeInclusive<u32> = 65..=2048;
pub mod solo;

struct TmaMatrix {
    weights: u64,
    scales: u64,
    divisor: u64,
}

fn launch_nvfp4_tma(
    func: CUfunction, stream: &CudaStream, rows: u32, base: u64, input_divisor: u64,
    matrix: TmaMatrix, up: Option<TmaMatrix>, out: u64, down_global: Option<u64>,
) -> Result<(), CudaError> {
    use crate::ffi::{CUtensorMap, CU_TENSOR_MAP_SWIZZLE_128B as SWIZZLED, CU_TENSOR_MAP_SWIZZLE_NONE as LINEAR};
    let (k, n, channels): (u32, u32, u32) = if up.is_some() {
        (5120, 17408, 64)
    } else {
        (17408, 5120, 128)
    };
    let ascale = base + u64::from(rows) * u64::from(k / 2);
    let stripes = u64::from(n) * u64::from(k / 256);
    let weight_map = |p| tensor_map(p, 128, stripes, [128, channels], SWIZZLED);
    let scale_map = |p| tensor_map(p, 16, stripes, [16, channels], LINEAR);
    let (up_w, up_s, ug) = match up {
        Some(m) => (weight_map(m.weights)?, scale_map(m.scales)?, m.divisor),
        None => (CUtensorMap([0; 16]), CUtensorMap([0; 16]), 0),
    };
    let maps = [
        tensor_map(base, u64::from(k / 2), u64::from(rows), [128, 128], SWIZZLED)?,
        tensor_map(ascale, u64::from(k / 16), u64::from(rows), [16, 128], LINEAR)?,
        weight_map(matrix.weights)?, scale_map(matrix.scales)?, up_w, up_s,
    ];
    let wg = matrix.divisor;
    let dg = down_global.unwrap_or_default();
    let args = args![maps, input_divisor, wg, ug, out, rows, dg];
    let argc = if down_global.is_some() { 7 } else { 6 };
    launch_shared(
        func,
        (rows.div_ceil(128), n / channels),
        288,
        stream,
        &mut args[..argc],
        2 * NVFP4_STAGE_BYTES,
    )
}

impl Qwen35Kernels {
    pub fn load() -> Result<Self, CudaError> {
        let module = CudaModule::from_cubin(CUBIN)?;
        let get = |name| module.function(name).map(|f| f.raw());
        let fp8_prefill = get("qwen35_project_fp8_prefill")?;
        let nvfp4_gate_up_prefill = get("qwen35_nvfp4_gate_up_tma")?;
        let nvfp4_gate_up_quantized = get("qwen35_nvfp4_gate_up_quantized_tma")?;
        let nvfp4_down_prefill = get("qwen35_nvfp4_down_tma")?;
        for func in [nvfp4_gate_up_prefill, nvfp4_gate_up_quantized, nvfp4_down_prefill] {
            crate::kernels::set_max_dyn_smem(func, 2 * NVFP4_STAGE_BYTES as usize, "NVFP4 prefill TMA stages")?;
        }
        crate::kernels::set_max_dyn_smem(
            fp8_prefill,
            FP8_BARRIER_BYTES as usize,
            "fp8 prefill TMA barriers",
        )?;
        Ok(Self {
            solo: solo::Kernels::load(&module)?,
            capture_feature: get("qwen35_capture_feature")?,
            quant_fp8: get("qwen35_quant_fp8")?,
            row_major: ProjectionFunctions {
                fp8: get("qwen35_project_fp8")?,
                nvfp4: get("qwen35_project_nvfp4")?,
            },
            interleaved: ProjectionFunctions {
                fp8: get("qwen35_project_fp8_interleaved")?,
                nvfp4: get("qwen35_project_nvfp4_interleaved")?,
            },
            quant_fp8_vector: get("qwen35_quant_fp8_vector")?,
            quant_fp8_one: get("qwen35_quant_fp8_one")?,
            wide: ProjectionFunctions {
                fp8: get("qwen35_project_fp8_wide")?,
                nvfp4: get("qwen35_project_nvfp4_wide")?,
            },
            wide_tiled_scales: ProjectionFunctions {
                fp8: get("qwen35_project_fp8_wide")?,
                nvfp4: get("qwen35_project_nvfp4_tiled_scales")?,
            },
            nvfp4_mlp: get("qwen35_project_nvfp4_mlp")?,
            pack_mlp_scales: get("qwen35_pack_mlp_scales")?,
            decode_gate_up: get("qwen35_decode_gate_up")?,
            decode_down: get("qwen35_decode_down")?,
            fp8_prefill,
            fp8_decode: get("qwen35_project_fp8_decode")?,
            cache_fp8: get("qwen35_cache_fp8")?,
            fp8_cached: get("qwen35_project_fp8_cached")?,
            cached_linear: get("qwen35_cached_linear_inputs")?,
            cached_qkv: get("qwen35_cached_qkv")?,
            fp8_block: get("qwen35_project_fp8_block")?,
            fp8_qkv: get("qwen35_project_fp8_qkv")?,
            linear_inputs: get("qwen35_linear_inputs")?,
            nvfp4_gate_up: get("qwen35_nvfp4_gate_up")?,
            cache_scales: get("qwen35_cache_scales")?,
            cached_gate_up: get("qwen35_nvfp4_cached_gate_up")?,
            cached_nvfp4: get("qwen35_project_nvfp4_cached")?,
            nvfp4_gate_up_prefill,
            nvfp4_gate_up_quantized,
            nvfp4_down_prefill,
            paired: ProjectionFunctions {
                fp8: get("qwen35_project_fp8_paired")?,
                nvfp4: get("qwen35_project_nvfp4_paired")?,
            },
            quant_nvfp4: get("qwen35_quant_nvfp4")?,
            prepare_qkv: get("qwen35_prepare_qkv")?,
            attend: get("qwen35_attend")?,
            flash: get("qwen35_flash")?,
            flash_verify: get("qwen35_flash_verify")?,
            flash_verify_long: get("qwen35_flash_verify_long")?,
            flash_verify_64k: get("qwen35_flash_verify_64k")?,
            flash_prefix_one: get("qwen35_flash_prefix_one")?,
            flash_tail_one: get("qwen35_flash_tail_one")?,
            flash_pack: get("qwen35_flash_pack")?,
            flash_packed: get("qwen35_flash_packed")?,
            flash_packed_merge: get("qwen35_flash_packed_merge")?,
            merge_gate: get("qwen35_merge_gate")?,
            delta_conv: get("qwen35_delta_conv")?,
            delta_conv_prefill: get("qwen35_delta_conv_prefill")?,
            delta_prepare: get("qwen35_delta_prepare")?,
            delta_recur: get("qwen35_delta_recur")?,
            delta_recur_prefill: get("qwen35_delta_recur_prefill")?,
            delta_norm: get("qwen35_delta_norm")?,
            delta_norm_quant: get("qwen35_delta_norm_quant")?,
            delta_ab: get("qwen35_delta_ab")?,
            delta_ab_decode: get("qwen35_delta_ab_decode")?,
            delta_ab_block: get("qwen35_delta_ab_block")?,
            delta_ab_prefill: get("qwen35_delta_ab_prefill")?,
            hidden_norm: get("qwen35_hidden_norm")?,
            hidden_norm_vector: get("qwen35_hidden_norm_vector")?,
            embed_prompt: get("qwen35_embed_prompt")?,
            hidden_norm_nvfp4: get("qwen35_hidden_norm_nvfp4")?,
            swiglu: get("qwen35_swiglu")?,
            _module: module,
        })
    }

    /// Pack tiled gate/up/down scales for one layer.
    /// # Safety
    /// Supply native tiled NVFP4 matrices with 16-byte aligned block scales
    /// (5120 * 17408 / 16 bytes each). `dest` must be disjoint from all
    /// inputs. Keep buffers live and ordered until stream completion.
    pub unsafe fn pack_mlp_scales(
        &self, stream: &CudaStream, matrices: [ProjectionWeights; 3], dest: MlpScales<'_>,
    ) -> Result<(), CudaError> {
        let sources = matrices.map(|w| {
            let ProjectionWeights::Nvfp4 { block_scale, .. } = w else { unreachable!() };
            assert!(block_scale.is_multiple_of(16));
            block_scale
        });
        for (i, block_scale) in sources.into_iter().enumerate() {
            let dst = dest.ptr(i);
            launch(self.pack_mlp_scales, (MlpScales::FRAGMENTS as u32 / 256, 1), 256, stream,
                   args![block_scale, dst])?;
        }
        Ok(())
    }

    /// Add and normalize one residual row; replace the branch with down_proj.
    /// # Safety
    /// Supply the scales prepared by `pack_mlp_scales` and the same three
    /// matrices. Gate/up `[17408,5120]` and down `[5120,17408]` all require
    /// 32-byte aligned packed weights, 16-byte aligned native block scales
    /// and positive FP32 divisors, with equal gate/up input divisors.
    /// `input` must be PostAttention. Supply disjoint 32-byte aligned device
    /// buffers: three BF16 hidden rows, a BF16 intermediate row and 9792 bytes
    /// of quantization scratch. Keep buffers live and ordered until completion,
    /// including any graph replays.
    pub unsafe fn decode_mlp(
        &self, stream: &CudaStream, input: GateUpInput, matrices: [ProjectionWeights; 3],
        scales: MlpScales<'_>, gate: u64, scratch: u64,
    ) -> Result<(), CudaError> {
        let GateUpInput::PostAttention { residual, branch, weight, eps } = input else { unreachable!() };
        let [(g, gs, ig, gg), (u, us, _, ug), (d, ds, id, dg)] = matrices.map(|w| {
            let ProjectionWeights::Nvfp4 {
                packed, block_scale, input_global_scale, weight_global_scale,
            } = w else { unreachable!() };
            assert!(packed.is_multiple_of(32) && block_scale.is_multiple_of(16));
            (packed, block_scale, input_global_scale, weight_global_scale)
        });
        let compact = scales.ptr(0);
        let down = scales.ptr(2);
        let scales = scratch + 5120 / 2;
        launch(self.hidden_norm_nvfp4, (1, 1), 512, stream,
               args![residual, branch, weight, eps, scratch, scales, ig])?;
        launch(self.decode_gate_up, (1, 17408 / 8), 32, stream,
               args![scratch, scales, g, u, gs, us, ig, gg, ug, gate, compact])?;
        let k = 17408u32;
        let scales = scratch + u64::from(k / 2);
        launch(self.quant_nvfp4, (1, (k / 16).div_ceil(128)), 128, stream,
               args![gate, scratch, scales, k, id])?;
        launch(self.decode_down, (1, 5120 / 32), 128, stream,
               args![scratch, d, scales, ds, branch, id, dg, down])
    }

    /// Capture one layer in a row-major `[rows,taps,5120]` feature buffer.
    /// # Safety
    /// Inputs must each hold `rows*5120` BF16 values. `feature` must point at
    /// the first output fragment with BF16 row stride `row_stride >= 5120`.
    pub unsafe fn capture_feature(
        &self,
        stream: &CudaStream,
        rows: u32,
        residual: u64,
        branch: u64,
        feature: u64,
        row_stride: u32,
    ) -> Result<(), CudaError> {
        launch(
            self.capture_feature,
            (20, rows),
            256,
            stream,
            args![residual, branch, feature, row_stride],
        )
    }

    /// Gather a batch of BF16 embedding rows. cuLaunchKernel copies the IDs
    /// into its parameter block before returning.
    /// # Safety
    /// All ids index valid 5120-wide rows of `table`. `out` has room for
    /// `ids.len()` rows. Both addresses are 16-byte aligned, disjoint, and live
    /// until the stream completes.
    pub unsafe fn embed_prompt(
        &self, stream: &CudaStream, table: u64, out: u64, ids: &[u32],
    ) -> Result<(), CudaError> {
        let mut batch = [0u32; 512];
        let mut dest = out;
        for chunk in ids.chunks(batch.len()) {
            batch[..chunk.len()].copy_from_slice(chunk);
            launch(self.embed_prompt, (chunk.len() as u32, 1), 256, stream, args![table, dest, batch])?;
            dest += chunk.len() as u64 * 5120 * 2;
        }
        Ok(())
    }

    /// Normalize `[rows,5120]` and optionally add a branch to the residual.
    /// # Safety
    /// All pointers name distinct BF16 regions live until stream completion;
    /// weight has 5120 entries. Order all prior uses on the supplied stream.
    pub unsafe fn hidden_norm(
        &self,
        stream: &CudaStream,
        rows: u32,
        residual: u64,
        branch: Option<u64>,
        weight: u64,
        eps: f32,
        out: u64,
    ) -> Result<(), CudaError> {
        let branch = branch.unwrap_or(0);
        launch(
            if ((residual | branch | weight | out) & 7) == 0 {
                self.hidden_norm_vector
            } else {
                self.hidden_norm
            },
            (rows, 1),
            512,
            stream,
            args![residual, branch, weight, eps, out],
        )
    }

    /// Compute the two BF16 recurrent gates with identical reduction order at every batch size.
    /// # Safety
    /// x is BF16 `[rows,5120]`, wa and wb are BF16 `[48,5120]`, a and b are
    /// BF16 `[rows,48]`. All regions must be disjoint, live and stream-ordered.
    pub unsafe fn delta_ab(
        &self,
        stream: &CudaStream,
        rows: u32,
        x: u64,
        wa: u64,
        wb: u64,
        a: u64,
        b: u64,
    ) -> Result<(), CudaError> {
        if rows == 1 && (x | wa | wb).is_multiple_of(16) {
            return launch(
                self.delta_ab_decode,
                (96, 1),
                256,
                stream,
                args![x, wa, wb, a, b],
            );
        }
        if rows == 32 {
            return launch(
                self.delta_ab_block,
                (16, 48),
                32,
                stream,
                args![x, wa, wb, a, b],
            );
        }
        // Keep complete 16-token tiles on the prefill kernel. Only the
        // remaining rows need the single-token dot products.
        let tiled = if rows >= 64 { rows / 16 * 16 } else { 0 };
        if tiled != 0 {
            launch(
                self.delta_ab_prefill,
                (tiled / 16, 12),
                64,
                stream,
                args![x, wa, wb, a, b],
            )?;
            if tiled == rows {
                return Ok(());
            }
        }
        let offset = u64::from(tiled) * 2;
        let x = x + offset * 5120;
        let a = a + offset * 48;
        let b = b + offset * 48;
        launch(
            self.delta_ab,
            (rows - tiled, 12),
            256,
            stream,
            args![x, wa, wb, a, b],
        )
    }

    /// Multiply in place by the up branch after applying SiLU to the gate.
    /// # Safety
    /// Both addresses name disjoint BF16 arrays of n elements, live and
    /// ordered on the supplied stream until completion.
    pub unsafe fn swiglu(
        &self,
        stream: &CudaStream,
        gate: u64,
        up: u64,
        n: u32,
    ) -> Result<(), CudaError> {
        launch(
            self.swiglu,
            (n.div_ceil(256), 1),
            256,
            stream,
            args![gate, up, n],
        )
    }

    /// Try the shared-input NVFP4 MLP. Returns false without launching if ineligible.
    /// # Safety
    /// Input is BF16 `[rows,5120]`. Output is either BF16 `[rows,17408]` or
    /// `rows * 17408 * 9 / 16` bytes of NVFP4 scratch with a live positive
    /// F32 input divisor for the downstream projection. Post-attention
    /// input requires separate residual and branch arrays of that shape and 5120
    /// BF16 norm weights. A successful launch also updates residual in place.
    /// For eligible calls both matrices and scales must use the target gate/up tile layout.
    /// `reuse_input` requires equal positive input divisors, even if stored at
    /// different addresses. Scratch must hold `gate.scratch_bytes(rows,5120)`.
    /// Writable regions must be disjoint from all others; order and retain all
    /// regions on `stream` until completion.
    pub unsafe fn try_nvfp4_gate_up(
        &self,
        stream: &CudaStream,
        input: GateUpInput,
        gate: ProjectionWeights,
        up: ProjectionWeights,
        reuse_input: bool,
        rows: u32,
        scratch: u64,
        out: impl Into<GateUpOutput>,
    ) -> Result<bool, CudaError> {
        let prefill = TMA_PREFILL_ROWS.contains(&rows);
        if !prefill && !matches!(rows, 1 | 8 | 32 | 64) {
            return Ok(false);
        }
        let cached = matches!(gate, ProjectionWeights::Nvfp4Decode { .. });
        if cached != matches!(up, ProjectionWeights::Nvfp4Decode { .. }) || (cached && rows != 1) {
            return Ok(false);
        }
        let (Some((g, gs, ig, gg)), Some((u, us, _, ug))) = (gate.nvfp4_args(), up.nvfp4_args())
        else {
            return Ok(false);
        };
        if !reuse_input || !(scratch | g | gs | u | us).is_multiple_of(16) {
            return Ok(false);
        }
        if rows <= 8 && !(g | u).is_multiple_of(32) {
            return Ok(false);
        }
        let out = out.into();
        if matches!(out, GateUpOutput::Nvfp4 { .. }) && !prefill {
            return Ok(false);
        }
        let k = 5120u32;
        let scales = scratch + u64::from(rows * (k / 2));
        match input {
            GateUpInput::Normalized(x) => launch(
                self.quant_nvfp4, (rows, (k / 16).div_ceil(128)), 128,
                stream, args![x, scratch, scales, k, ig],
            )?,
            GateUpInput::PostAttention { residual, branch, weight, eps } => {
                if !(residual | branch | weight).is_multiple_of(8) {
                    return Ok(false);
                }
                launch(self.hidden_norm_nvfp4, (rows, 1), 512, stream,
                       args![residual, branch, weight, eps, scratch, scales, ig])?;
            }
        }
        if prefill {
            let (func, dst, down_global) = match out {
                GateUpOutput::Bf16(ptr) => (self.nvfp4_gate_up_prefill, ptr, None),
                GateUpOutput::Nvfp4 { scratch, input_global } => (self.nvfp4_gate_up_quantized, scratch, Some(input_global)),
            };
            launch_nvfp4_tma(func, stream, rows, scratch, ig,
                TmaMatrix { weights: g, scales: gs, divisor: gg },
                Some(TmaMatrix { weights: u, scales: us, divisor: ug }), dst, down_global)?;
            return Ok(true);
        }
        let GateUpOutput::Bf16(out) = out else { unreachable!() };
        let warps = if rows <= 8 { 1 } else { 4 };
        launch(
            if cached { self.cached_gate_up } else { self.nvfp4_gate_up },
            (rows.div_ceil(16), 17408 / (8 * warps)),
            32 * warps,
            stream,
            args![scratch, scales, g, u, gs, us, ig, gg, ug, rows, out],
        )?;
        Ok(true)
    }

    /// Quantize BF16 `[rows,k]` then project to `[rows,n]`. Asynchronous,
    /// allocation-free, and identical entry point for prefill and decode.
    ///
    /// # Safety
    /// All addresses must name disjoint, aligned, live device regions in the
    /// current context of the documented shapes; `scratch` must have at least
    /// `weights.scratch_bytes(rows,k)` bytes. Keep them live and order writes
    /// until both launches complete. All arena offsets from Qwen35Binding are
    /// suitably aligned (4-byte alignment suffices for scratch).
    pub unsafe fn project(
        &self,
        stream: &CudaStream,
        x: u64,
        weights: ProjectionWeights,
        rows: u32,
        k: u32,
        n: u32,
        scratch: u64,
        output: ProjectionOutput,
    ) -> Result<(), CudaError> {
        unsafe {
            self.project_layout(
                stream,
                Some(x),
                weights,
                rows,
                k,
                n,
                scratch,
                output,
                &self.row_major,
            )
        }
    }

    /// Like `project`, with the weight matrix reordered in groups of eight
    /// output rows, then by 16-byte stripe, then row within the group.
    /// # Safety
    /// As for `project`, but only `weight`/`packed` uses this layout. All
    /// scale buffers retain their original layout.
    pub unsafe fn project_interleaved(
        &self,
        stream: &CudaStream,
        x: u64,
        weights: ProjectionWeights,
        rows: u32,
        k: u32,
        n: u32,
        scratch: u64,
        output: ProjectionOutput,
    ) -> Result<(), CudaError> {
        if !n.is_multiple_of(8) {
            return Err(CudaError { code:1, name:"INVALID_SHAPE".into(),
                message:format!("interleaved projection requires complete eight-row tiles, got {n} output channels"),
                op:"qwen35 projection" });
        }
        unsafe {
            self.project_layout(
                stream,
                Some(x),
                weights,
                rows,
                k,
                n,
                scratch,
                output,
                &self.interleaved,
            )
        }
    }

    /// Project using 128-output-row tiles. Within each 32-byte input stripe,
    /// each row holds four pairs of words from its first and second 16-byte halves.
    /// # Safety
    /// As for `project`, with an 8-byte aligned weight matrix in this paired layout.
    /// All scales retain their original layout.
    pub unsafe fn project_paired(
        &self,
        stream: &CudaStream,
        x: u64,
        weights: ProjectionWeights,
        rows: u32,
        k: u32,
        n: u32,
        scratch: u64,
        output: ProjectionOutput,
    ) -> Result<(), CudaError> {
        if !n.is_multiple_of(128) {
            return Err(CudaError {
                code: 1,
                name: "INVALID_SHAPE".into(),
                message: format!(
                    "paired projection requires complete 128-row tiles, got {n} output channels"
                ),
                op: "qwen35 projection",
            });
        }
        unsafe {
            self.project_layout(
                stream,
                Some(x),
                weights,
                rows,
                k,
                n,
                scratch,
                output,
                &self.paired,
            )
        }
    }

    /// Cache tiled MLP scales for one-row projections.
    /// # Safety
    /// The original 5120*17408/16 tiled scale bytes must remain live and
    /// immutable for the cache lifetime. `cache` points at DECODE_SCALE_BYTES
    /// disjoint bytes. Both buffers are 16-byte aligned and stream-ordered.
    pub unsafe fn cache_nvfp4_scales(
        &self, stream: &CudaStream, scales: u64, cache: u64,
    ) -> Result<(), CudaError> {
        launch(self.cache_scales, (SCALE_FRAGMENTS as u32 / 256, 1), 256, stream, args![scales, cache])
    }

    /// Build a lossless FP8 decode copy of a 5120-wide matrix.
    /// # Safety
    /// `weight` is a 16-byte aligned target-layout matrix of `n` rows.
    /// `cache` is a distinct 16-byte aligned allocation of `fp8_decode_cache_bytes(n)` bytes.
    /// Both allocations must live until the stream completes.
    pub unsafe fn cache_fp8_decode(
        &self, stream: &CudaStream, weight: u64, n: u32, cache: u64,
    ) -> Result<(), CudaError> {
        if n == 0 || !n.is_multiple_of(512) {
            return Err(CudaError { code: 1, name: "INVALID_SHAPE".into(),
                message: "FP8 cache requires complete 512-channel tiles".into(),
                op: "qwen35 cache" });
        }
        launch(self.cache_fp8, (n / 8, 1), 32, stream, args![weight, cache])
    }

    /// Project the four linear-attention inputs in one grid after FP8 quantization.
    /// Returns false without launching for unsupported shapes or layouts.
    ///
    /// # Safety
    /// As for `project_target` for 5120-wide inputs and `delta_ab` for the
    /// two BF16 gate weights. `out` holds consecutive BF16 matrices of
    /// widths 10240 (QKV), 6144 (Z), 48 (A) and 48 (B), each with `rows` rows.
    pub unsafe fn try_linear_inputs(
        &self, stream: &CudaStream, x: u64, weights: [ProjectionWeights; 2],
        [wa, wb]: [u64; 2], rows: u32, scratch: u64, out: u64,
    ) -> Result<bool, CudaError> {
        let Some((cached, [(qkv, qs), (z, zs)])) = fp8_group(weights, rows) else {
            return Ok(false);
        };
        if !matches!(rows, 1 | 32) || !(x | scratch).is_multiple_of(4)
            || !(qkv | z).is_multiple_of(16)
            || !(out | qs | zs | wa | wb).is_multiple_of(2)
        {
            return Ok(false);
        }
        let width = 5120u32;
        let scales = scratch + u64::from(rows * width);
        let (quant, threads) = self.fp8_quantizer(x, rows, width);
        launch(quant, (rows, 1), threads, stream, args![x, scratch, scales, width])?;
        // Two BF16 channels over one or two rows, or eight FP8 channels over all rows.
        let gates = 48 * rows.div_ceil(2);
        if cached {
            launch(self.cached_linear, (gates + 16384 / 8, 1), 32, stream,
                   args![x, scratch, scales, qkv, qs, z, zs, wa, wb, out])?;
            return Ok(true);
        }
        launch(self.linear_inputs, (gates + 16384 / 8, 1), 32, stream,
               args![x, scratch, scales, qkv, qs, z, zs, wa, wb, rows, out])?;
        Ok(true)
    }

    fn fp8_quantizer(&self, x: u64, rows: u32, k: u32) -> (CUfunction, u32) {
        if !x.is_multiple_of(4) {
            (self.quant_fp8, 128)
        } else if rows == 1 && matches!(k, 5120 | 6144) {
            (self.quant_fp8_one, k / 8)
        } else {
            (self.quant_fp8_vector, 256)
        }
    }

    /// Full-attention Q/gate, K and V from one quantized hidden state.
    /// Returns false without launching if separate projections are needed.
    ///
    /// # Safety
    /// As for `project_target` with input width 5120 and output widths
    /// 12288, 1024, 1024. `out` holds the three consecutive BF16 matrices.
    pub unsafe fn try_fp8_qkv(
        &self, stream: &CudaStream, x: u64, weights: [ProjectionWeights; 3],
        rows: u32, scratch: u64, out: u64,
    ) -> Result<bool, CudaError> {
        let Some((cached, [(q, qs), (k, ks), (v, vs)])) = fp8_group(weights, rows) else {
            return Ok(false);
        };
        if !matches!(rows, 1 | 32) || !(x | scratch).is_multiple_of(4)
            || !(q | k | v).is_multiple_of(16)
            || !(out | qs | ks | vs).is_multiple_of(2)
        {
            return Ok(false);
        }
        let width = 5120u32;
        let scales = scratch + u64::from(rows * width);
        let (quant, threads) = self.fp8_quantizer(x, rows, width);
        launch(quant, (rows, 1), threads, stream, args![x, scratch, scales, width])?;
        let blocks = (12288 + 2 * 1024) / 32;
        if cached {
            launch(self.cached_qkv, (blocks * 4, 1), 32, stream,
                   args![scratch, scales, q, qs, k, ks, v, vs, out])?;
            return Ok(true);
        }
        let grid = if rows == 1 { (1, blocks) } else { (blocks, 1) };
        launch(self.fp8_qkv, grid, 128, stream, args![scratch, scales, q, qs, k, ks, v, vs, rows, out])?;
        Ok(true)
    }

    /// Project using the loader's shape-selected `target_weight_tile` layout.
    /// # Safety
    /// As for `project_paired`, with 16-byte aligned model weights. If `x` is
    /// None, scratch must still contain the quantized input of the same shape,
    /// format and (for NVFP4) input global scale from the preceding projection.
    pub unsafe fn project_target(
        &self,
        stream: &CudaStream,
        x: Option<u64>,
        weights: ProjectionWeights,
        rows: u32,
        k: u32,
        n: u32,
        scratch: u64,
        output: ProjectionOutput,
    ) -> Result<(), CudaError> {
        unsafe {
            self.project_target_layout(stream, x, weights, rows, k, n, scratch, output, &self.wide)
        }
    }

    /// Project using the engine's tiled weights and NVFP4 MLP scale layout.
    /// # Safety
    /// As for `project_target`, except that for a `(512,128)` NVFP4 weight tile
    /// the associated block scales must be 16-byte aligned, in `(512,16)` tiles
    /// ordered by output tile, input stripe, then row within the tile.
    pub unsafe fn project_target_tiled_scales(
        &self,
        stream: &CudaStream,
        x: Option<u64>,
        weights: ProjectionWeights,
        rows: u32,
        k: u32,
        n: u32,
        scratch: u64,
        output: ProjectionOutput,
    ) -> Result<(), CudaError> {
        unsafe {
            self.project_target_layout(
                stream,
                x,
                weights,
                rows,
                k,
                n,
                scratch,
                output,
                &self.wide_tiled_scales,
            )
        }
    }

    unsafe fn project_target_layout(
        &self,
        stream: &CudaStream,
        x: Option<u64>,
        weights: ProjectionWeights,
        rows: u32,
        k: u32,
        n: u32,
        scratch: u64,
        output: ProjectionOutput,
        wide: &ProjectionFunctions,
    ) -> Result<(), CudaError> {
        let fp8 = weights.nvfp4_args().is_none();
        let (_, stripe) = target_weight_tile(fp8, n as usize, if fp8 { k } else { k / 2 } as usize);
        if !n.is_multiple_of(128) {
            return Err(CudaError {
                code: 1,
                name: "INVALID_SHAPE".into(),
                message: "target projection requires complete 128-row tiles".into(),
                op: "qwen35 projection",
            });
        }
        let funcs = if stripe == 32 { &self.paired } else { wide };
        unsafe { self.project_layout(stream, x, weights, rows, k, n, scratch, output, funcs) }
    }

    unsafe fn project_layout(
        &self,
        stream: &CudaStream,
        x: Option<u64>,
        weights: ProjectionWeights,
        rows: u32,
        k: u32,
        n: u32,
        scratch: u64,
        output: ProjectionOutput,
        functions: &ProjectionFunctions,
    ) -> Result<(), CudaError> {
        let (out, wide) = match output {
            ProjectionOutput::Bf16(p) => (p, 0i32),
            ProjectionOutput::LogitsF32(p) => (p, 1i32),
        };
        let tile_k = match weights {
            ProjectionWeights::Fp8 { .. } | ProjectionWeights::Fp8Decode { .. } => 32,
            ProjectionWeights::Nvfp4 { .. } | ProjectionWeights::Nvfp4Decode { .. } => 64,
        };
        let cached = matches!(weights, ProjectionWeights::Fp8Decode { .. });
        let cached_scales = matches!(weights, ProjectionWeights::Nvfp4Decode { .. });
        if cached_scales && !std::ptr::eq(functions, &self.wide_tiled_scales) {
            return Err(CudaError {
                code: 1,
                name: "INVALID_LAYOUT".into(),
                message: "cached NVFP4 scales require target (512,128) weight tiles".into(),
                op: "qwen35 projection",
            });
        }
        if rows == 0 || n == 0 || k == 0 || !k.is_multiple_of(tile_k)
            || (cached_scales && (rows != 1 || !matches!((k,n), (5120,17408) | (17408,5120))))
            || (cached && (rows != 1 || k != 5120 || !n.is_multiple_of(512))) {
            return Err(CudaError {
                code: 1,
                name: "INVALID_SHAPE".into(),
                message: format!(
                    "expected positive dimensions and k divisible by {tile_k}; got {rows}x{k} -> {n}"
                ),
                op: "qwen35 projection",
            });
        }
        // Put tokens on grid.x: grid.y is limited to 65535 blocks, well
        // above the largest channel tile count but below supported contexts.
        let grid = (rows.div_ceil(16), n.div_ceil(32));
        match weights {
            ProjectionWeights::Fp8Decode { weight, channel_scale } | ProjectionWeights::Fp8 {
                weight,
                channel_scale,
            } => {
                let scales = scratch + u64::from(rows) * u64::from(k);
                if let Some(x) = x {
                    let (kernel, threads) = self.fp8_quantizer(x, rows, k);
                    launch(
                        kernel,
                        (rows, 1),
                        threads,
                        stream,
                        args![x, scratch, scales, k],
                    )?;
                }
                if cached {
                    return launch(self.fp8_cached, (n / 8, 1), 32, stream,
                        args![scratch, weight, scales, channel_scale, out, wide]);
                }
                if functions.fp8 == self.wide.fp8 && fp8_prefill_eligible(rows, k, scratch) {
                    let map = fp8_activation_map(scratch, rows, k)?;
                    return launch_shared(
                        self.fp8_prefill,
                        (rows.div_ceil(128), n / 128),
                        256,
                        stream,
                        args![map, weight, scales, channel_scale, rows, k, n, out, wide],
                        FP8_BARRIER_BYTES,
                    );
                }
                let (kernel, grid, threads) = if functions.fp8 == self.wide.fp8
                    && matches!(rows, 7 | 8)
                    && k.is_multiple_of(512)
                {
                    let warps = if n <= 6144 { 1 } else { 4 };
                    (self.fp8_decode, (n / (warps * 8), 1), 32 * warps)
                } else if functions.fp8 == self.wide.fp8
                    && matches!(rows, 31 | 32)
                    && k.is_multiple_of(256)
                    && n >= 5120
                {
                    // Narrow K/V projections need the parallelism of two row tiles.
                    let warps = if (k, n) == (5120, 17408) { 1 } else { 4 };
                    (self.fp8_block, (n / (warps * 8), 1), 32 * warps)
                } else {
                    (functions.fp8, grid, 128)
                };
                launch(
                    kernel,
                    grid,
                    threads,
                    stream,
                    args![
                        scratch,
                        weight,
                        scales,
                        channel_scale,
                        rows,
                        k,
                        n,
                        out,
                        wide
                    ],
                )
            }
            ProjectionWeights::Nvfp4Decode { packed, block_scale, input_global_scale, weight_global_scale }
            | ProjectionWeights::Nvfp4 {
                packed,
                block_scale,
                input_global_scale,
                weight_global_scale,
            } => {
                let scales = scratch + u64::from(rows) * u64::from(k / 2);
                if let Some(x) = x {
                    launch(
                        self.quant_nvfp4,
                        (rows, (k / 16).div_ceil(128)),
                        128,
                        stream,
                        args![x, scratch, scales, k, input_global_scale],
                    )?;
                }
                // Only the tiled-scale layout can use the full-stripe MLP kernel.
                // Wider outputs and 4-byte-only scratch retain the general path.
                let general = (if cached_scales { self.cached_nvfp4 } else { functions.nvfp4 }, grid, 128);
                let (kernel, grid, threads) = if std::ptr::eq(functions, &self.wide_tiled_scales)
                    && wide == 0
                    && scales.is_multiple_of(16)
                {
                    match (rows, k, n) {
                        (32, 5120, 17408) => (self.nvfp4_mlp, (1, n / 32), 128),
                        (32, 17408, 5120) => (self.nvfp4_mlp, (1, n / 32), 128),
                        (64, 5120, 17408) => (self.nvfp4_mlp, (2, n / 32), 128),
                        (64, 17408, 5120) => (self.nvfp4_mlp, (4, n / 64), 256),
                        (_, 17408, 5120)
                            if TMA_PREFILL_ROWS.contains(&rows)
                                && (packed | block_scale).is_multiple_of(16) =>
                        {
                            return launch_nvfp4_tma(
                                self.nvfp4_down_prefill,
                                stream,
                                rows,
                                scratch,
                                input_global_scale,
                                TmaMatrix {
                                    weights: packed,
                                    scales: block_scale,
                                    divisor: weight_global_scale,
                                },
                                None,
                                out,
                                None,
                            )
                        }
                        (8, 17408, 5120) => (self.nvfp4_mlp, (1, n / 32), 128),
                        _ => general,
                    }
                } else {
                    general
                };
                launch(
                    kernel,
                    grid,
                    threads,
                    stream,
                    args![
                        scratch,
                        packed,
                        scales,
                        block_scale,
                        rows,
                        k,
                        n,
                        out,
                        wide,
                        input_global_scale,
                        weight_global_scale
                    ],
                )
            }
        }
    }

    /// At most four online-softmax partials (256 numerators, max, sum) per head.
    pub fn attention_scratch_bytes(rows: u32) -> usize {
        rows as usize * 24 * 4 * 258 * size_of::<f32>()
    }

    /// BF16 convolved QKV, FP32 normalized Q/K, then FP32 decay/beta pairs.
    pub fn delta_scratch_bytes(rows: u32) -> usize {
        rows as usize * (10240 * 2 + (4096 + 2 * 48) * 4)
    }

    /// Advance both state planes by `rows`; emit BF16 `[rows,6144]` for the
    /// FP8 `out_proj`. The same transition handles prefill and decode.
    ///
    /// # Safety
    /// Device addresses must name disjoint, live regions of the documented
    /// extents in the current CUDA context. `matrix` and `scratch` need
    /// 16-byte alignment; BF16 buffers need 2. Supply `delta_scratch_bytes(rows)`
    /// bytes of guarded scratch. Enforce all state, input and buffer dependencies
    /// in stream order; keep the allocations live until the last use completes.
    /// If a launch fails partway, invalidate the sequence until reset.
    pub unsafe fn delta(
        &self,
        stream: &CudaStream,
        inputs: DeltaInputs,
        weights: DeltaWeights,
        state: DeltaState,
        rows: u32,
        scratch: u64,
        out: u64,
    ) -> Result<(), CudaError> {
        unsafe {
            self.delta_checkpoint(
                stream, inputs, weights, state, rows, scratch, out, [None; 3],
            )
        }
    }

    /// Like `delta`, optionally saving the state after each of the first three rows.
    /// # Safety
    /// Same requirements as `delta`. Every populated snapshot must provide
    /// disjoint matrix and convolution history buffers of the same sizes.
    pub unsafe fn delta_checkpoint(
        &self,
        stream: &CudaStream,
        inputs: DeltaInputs,
        weights: DeltaWeights,
        state: DeltaState,
        rows: u32,
        scratch: u64,
        output: impl Into<DeltaOutput>,
        snapshots: [Option<DeltaState>; 3],
    ) -> Result<(), CudaError> {
        if rows == 0 || rows > i32::MAX as u32 {
            return Err(CudaError {
                code: 1,
                name: "INVALID_SHAPE".into(),
                message: format!("expected 1..=i32::MAX rows, got {rows}"),
                op: "qwen35 delta",
            });
        }
        let DeltaInputs { qkv, z, a, b } = inputs;
        let output = output.into();
        let out = match output {
            DeltaOutput::Bf16(ptr) | DeltaOutput::Fp8InScratch { recurrent: ptr } => ptr,
        };
        let DeltaWeights {
            conv,
            a_log,
            dt_bias,
            norm,
            eps,
        } = weights;
        let DeltaState { matrix, history } = state;
        let [first, second, third] = snapshots.map(|s| {
            s.unwrap_or(DeltaState {
                matrix: 0,
                history: 0,
            })
        });
        let first_history = first.history;
        let first_matrix = first.matrix;
        let (second_history, third_history) = (second.history, third.history);
        let (second_matrix, third_matrix) = (second.matrix, third.matrix);
        let qk = scratch + u64::from(rows) * 10240 * 2;
        let gates = qk + u64::from(rows) * 4096 * 4;
        if (64..=65535 * 8).contains(&rows) && first_history == 0 && second_history == 0 && third_history == 0 {
            launch(self.delta_conv_prefill, (10240 / 128, rows.div_ceil(8)), 128,
                   stream, args![qkv, conv, history, rows, scratch])?;
            crate::copy_device_async(history, qkv + u64::from(rows - 3) * 10240 * 2,
                                     3 * 10240 * 2, stream)?;
        } else {
            launch(
            self.delta_conv,
            (10240 / 128, 1),
            128,
            stream,
            args![
                qkv,
                conv,
                history,
                rows,
                scratch,
                first_history,
                second_history,
                third_history
            ],
            )?;
        }
        launch(
            self.delta_prepare,
            (rows, 16),
            32,
            stream,
            args![scratch, a, b, a_log, dt_bias, qk, gates],
        )?;
        // Checkpoints refer to the first three rows of the whole call.
        // Without them, the tail can resume from the matrix written by
        // the complete eight-token stripes on this same stream.
        let tiled = if rows >= 64 && first_matrix == 0 && second_matrix == 0 && third_matrix == 0 {
            rows / 8 * 8
        } else {
            0
        };
        if tiled != 0 {
            launch(
                self.delta_recur_prefill,
                (2, 48),
                128,
                stream,
                args![scratch, qk, gates, matrix, tiled, out],
            )?;
        }
        if tiled < rows {
            let offset = u64::from(tiled);
            let filtered = scratch + offset * 10240 * 2;
            let qk = qk + offset * 4096 * 4;
            let gates = gates + offset * 48 * 8;
            let out = out + offset * 6144 * 2;
            let remaining = rows - tiled;
            launch(
                self.delta_recur,
                (if remaining >= 64 { 8 } else { 32 }, 48),
                128,
                stream,
                args![
                    filtered,
                    qk,
                    gates,
                    matrix,
                    remaining,
                    out,
                    first_matrix,
                    second_matrix,
                    third_matrix
                ],
            )?;
        }
        if matches!(output, DeltaOutput::Fp8InScratch { .. }) {
            let scales = scratch + u64::from(rows) * 6144;
            return launch(self.delta_norm_quant, (rows, 1), 512, stream,
                          args![z, norm, eps, out, scratch, scales]);
        }
        launch(
            self.delta_norm,
            (rows, 48),
            32,
            stream,
            args![z, norm, eps, out],
        )
    }

    /// Cache rotary-normalized K and V without computing attention or querying the LM head.
    /// # Safety
    /// Same cache, norm, stream and KV buffer requirements as `full_attention`.
    pub unsafe fn append_kv(
        &self,
        stream: &CudaStream,
        key: u64,
        value: u64,
        norm: AttentionNorm,
        cache: AttentionCache,
        position: u32,
        rows: u32,
    ) -> Result<(), CudaError> {
        if rows == 0 || position > cache.capacity || rows > cache.capacity - position {
            return Err(CudaError {
                code: 1,
                name: "INVALID_SHAPE".into(),
                message: "MTP cache range".into(),
                op: "append_kv",
            });
        }
        let AttentionNorm {
            q_weight,
            k_weight,
            eps,
            rope_theta,
        } = norm;
        let AttentionCache {
            key: kc,
            value: vc,
            k_scale,
            v_scale,
            ..
        } = cache;
        let null = 0u64;
        launch(
            self.prepare_qkv,
            (rows, 4),
            128,
            stream,
            args![
                null, key, value, q_weight, k_weight, k_scale, v_scale, position, eps, rope_theta,
                kc, vc, null, null
            ],
        )
    }

    fn try_one_row_prefix(
        &self, stream: &CudaStream, query: u64, kc: u64, vc: u64, k_scale: u64,
        position: u32, rows: u32, scratch: u64,
    ) -> Result<bool, CudaError> {
        // As in SoloSpec, the final stripe must lie entirely in split 3.
        if rows != 1 || position < 1024 || !(kc | vc).is_multiple_of(16) {
            return Ok(false);
        }
        for (kernel, blocks) in [(self.flash_prefix_one, 16), (self.flash_tail_one, 4)] {
            launch(kernel, (1, blocks), 128, stream,
                   args![query, kc, vc, k_scale, position, scratch])?;
        }
        Ok(true)
    }

    /// Append projected BF16 rows and emit gated BF16 `[rows,24,256]` for o_proj.
    /// `q_gate` is contiguous `[rows,24,2,256]`; `key,value` are `[rows,4,256]`.
    /// `position` is the number of committed cache rows. No position is advanced.
    ///
    /// # Safety
    /// Device addresses must denote aligned, disjoint, live regions of these
    /// shapes in the current context. Use 16-byte aligned allocations for row
    /// data, 4-byte alignment for `scratch` (at least `attention_scratch_bytes(rows)`
    /// bytes), and BF16-aligned norm weights/scales. Scales and normalization
    /// parameters must be validated by the binding. Order all prior cache writes
    /// on the stream; order cross-stream reuse with events and keep every region
    /// live until completion. If a launch fails after the append, invalidate the sequence.
    pub unsafe fn full_attention(
        &self,
        stream: &CudaStream,
        q_gate: u64,
        key: u64,
        value: u64,
        norm: AttentionNorm,
        cache: AttentionCache,
        position: u32,
        rows: u32,
        scratch: u64,
        out: u64,
    ) -> Result<(), CudaError> {
        if rows == 0 || position > cache.capacity || rows > cache.capacity - position {
            return Err(CudaError {
                code: 1,
                name: "INVALID_SHAPE".into(),
                message: format!(
                    "{rows} rows at {position}, cache capacity {}",
                    cache.capacity
                ),
                op: "qwen35 full attention",
            });
        }
        let AttentionNorm {
            q_weight,
            k_weight,
            eps,
            rope_theta,
        } = norm;
        let AttentionCache {
            key: kc,
            value: vc,
            k_scale,
            v_scale,
            ..
        } = cache;
        let splits = if position + rows <= 256 { 1 } else { 4 };
        let null = 0u64;
        launch(
            self.prepare_qkv,
            (rows, 28),
            128,
            stream,
            args![
                q_gate, key, value, q_weight, k_weight, k_scale, v_scale, position, eps,
                rope_theta, kc, vc, out, null
            ],
        )?;
        let short = 256u32.saturating_sub(position).min(rows);
        if short != 0 {
            launch(
                self.attend,
                (short, 24 * splits),
                256,
                stream,
                args![out, kc, vc, k_scale, v_scale, position, splits, scratch],
            )?;
            launch(
                self.merge_gate,
                (short, 24),
                256,
                stream,
                args![scratch, splits, v_scale, q_gate, out],
            )?;
        }
        let rows = rows - short;
        if rows != 0 {
            let position = position + short;
            let out = out + u64::from(short) * 24 * 256 * 2;
            let q_gate = q_gate + u64::from(short) * 24 * 512 * 2;
            let visible = position + rows;
            // Packed blocks stop at the stripe containing the last live key.
            // Reuse the other three KV heads' partials for the padded planes.
            let padded = u64::from(visible).next_multiple_of(32);
            let plane = padded * 256 * 2;
            let available = Self::attention_scratch_bytes(rows) as u64;
            if rows >= 64 && 16 + 2 * plane <= 3 * (available / 4) {
                let tiles =
                    (u64::from(position) * 6 % 128 + u64::from(rows) * 6).div_ceil(128) as u32;
                let pk = (scratch + available / 4).next_multiple_of(16);
                let pv = pk + plane;
                for kv in 0..4u32 {
                    launch(
                        self.flash_pack,
                        ((padded / 16) as u32, 1),
                        128,
                        stream,
                        args![kc, vc, visible, kv, pk, pv],
                    )?;
                    launch(
                        self.flash_packed,
                        (tiles, 4),
                        256,
                        stream,
                        args![out, pk, pv, k_scale, position, rows, scratch, kv],
                    )?;
                    launch(
                        self.flash_packed_merge,
                        (rows, 6),
                        256,
                        stream,
                        args![scratch, splits, v_scale, q_gate, out, kv],
                    )?;
                }
                return Ok(());
            }
            if self.try_one_row_prefix(stream, out, kc, vc, k_scale, position, rows, scratch)? {
                return launch(
                    self.merge_gate, (rows, 24), 256, stream,
                    args![scratch, splits, v_scale, q_gate, out],
                );
            }
            let (kernel, tiles, threads) = if rows <= 8 {
                let tiles = ((u64::from(position) * 6 % 16 + u64::from(rows) * 6).div_ceil(16)) as u32;
                // A single row has just one or two query tiles. Share scores
                // across eight value warps even with a short KV history.
                if rows == 1 || position >= 64 * 1024 {
                    (self.flash_verify_64k, tiles, 256)
                } else if position >= 32 * 1024 {
                    (self.flash_verify_long, tiles, 256)
                } else {
                    (self.flash_verify, tiles, 128)
                }
            } else {
                let tiles =
                    (u64::from(position) * 6 % 64 + u64::from(rows) * 6).div_ceil(64) as u32;
                (self.flash, tiles, 128)
            };
            launch(
                kernel, (tiles, 16), threads, stream,
                args![out, kc, vc, k_scale, position, rows, scratch],
            )?;
            launch(
                self.merge_gate, (rows, 24), 256, stream,
                args![scratch, splits, v_scale, q_gate, out],
            )?;
        }
        Ok(())
    }
}
