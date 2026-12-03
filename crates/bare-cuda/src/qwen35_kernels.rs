//! Compressed-tensors W8A8 and W4A4 projections on GB10.
use crate::ffi::{cuLaunchKernel, CUfunction};
use crate::{check, CudaError, CudaModule, CudaStream};
use std::ffi::c_void;

const CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen35.cubin"));

/// Device addresses in the serialized, row-major `[out, in]` layout.
#[derive(Clone, Copy)]
pub enum ProjectionWeights {
    Fp8 {
        weight: u64,
        /// BF16 `[out]`.
        channel_scale: u64,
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

impl ProjectionWeights {
    /// Contiguous quantized rows followed by the activation scales. For every
    /// supported model width this fits inside one chunk-sized FP32 input slab.
    pub fn scratch_bytes(self, rows: u32, input_width: u32) -> usize {
        let k = input_width as usize;
        rows as usize
            * match self {
                Self::Fp8 { .. } => k + 4,
                Self::Nvfp4 { .. } => k / 2 + k / 16,
            }
    }
}

#[derive(Clone, Copy)]
pub enum ProjectionOutput {
    Bf16(u64),
    /// The reference head emits BF16, then widens to the sampler's FP32 logits.
    LogitsF32(u64),
}

pub struct Qwen35Kernels {
    _module: CudaModule,
    quant_fp8: CUfunction,
    project_fp8: CUfunction,
    quant_nvfp4: CUfunction,
    project_nvfp4: CUfunction,
}

// SAFETY: handles are immutable, owned by the retained module, and the driver
// accepts concurrent launches with separate argument lists and streams.
unsafe impl Send for Qwen35Kernels {}
unsafe impl Sync for Qwen35Kernels {}

fn launch(
    func: CUfunction,
    grid: (u32, u32),
    stream: &CudaStream,
    args: &mut [*mut c_void],
) -> Result<(), CudaError> {
    check(
        unsafe {
            cuLaunchKernel(
                func,
                grid.0,
                grid.1,
                1,
                128,
                1,
                1,
                0,
                stream.raw(),
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        },
        "qwen35: cuLaunchKernel",
    )
}

impl Qwen35Kernels {
    pub fn load() -> Result<Self, CudaError> {
        let module = CudaModule::from_cubin(CUBIN)?;
        let get = |name| module.function(name).map(|f| f.raw());
        Ok(Self {
            quant_fp8: get("qwen35_quant_fp8")?,
            project_fp8: get("qwen35_project_fp8")?,
            quant_nvfp4: get("qwen35_quant_nvfp4")?,
            project_nvfp4: get("qwen35_project_nvfp4")?,
            _module: module,
        })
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
        let (out, wide) = match output {
            ProjectionOutput::Bf16(p) => (p, 0i32),
            ProjectionOutput::LogitsF32(p) => (p, 1i32),
        };
        let tile_k = match weights {
            ProjectionWeights::Fp8 { .. } => 32,
            ProjectionWeights::Nvfp4 { .. } => 64,
        };
        if rows == 0 || n == 0 || k == 0 || !k.is_multiple_of(tile_k) {
            return Err(CudaError {
                code: 1,
                name: "INVALID_SHAPE".into(),
                message: format!(
                    "expected positive dimensions and k divisible by {tile_k}; got {rows}x{k} -> {n}"
                ),
                op: "qwen35 projection",
            });
        }
        // Driver copies scalar/pointer arguments during cuLaunchKernel.
        macro_rules! args {
            ($($arg:ident),*) => { &mut [$(std::ptr::from_ref(&$arg).cast_mut().cast::<c_void>()),*] };
        }
        // Put tokens on grid.x: grid.y is limited to 65535 blocks, well
        // above the largest channel tile count but below supported contexts.
        let grid = (rows.div_ceil(16), n.div_ceil(32));
        match weights {
            ProjectionWeights::Fp8 {
                weight,
                channel_scale,
            } => {
                let scales = scratch + u64::from(rows) * u64::from(k);
                launch(
                    self.quant_fp8,
                    (rows, 1),
                    stream,
                    args![x, scratch, scales, k],
                )?;
                launch(
                    self.project_fp8,
                    grid,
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
            ProjectionWeights::Nvfp4 {
                packed,
                block_scale,
                input_global_scale,
                weight_global_scale,
            } => {
                let scales = scratch + u64::from(rows) * u64::from(k / 2);
                launch(
                    self.quant_nvfp4,
                    (rows, (k / 16).div_ceil(128)),
                    stream,
                    args![x, scratch, scales, k, input_global_scale],
                )?;
                launch(
                    self.project_nvfp4,
                    grid,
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
}
