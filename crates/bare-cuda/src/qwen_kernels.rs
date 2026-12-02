//! Launch wrappers for the Qwen3-MoE-specific kernels in `kernels/qwen.cu`.

use std::ffi::c_void;

use crate::{CudaError, CudaModule, CudaStream};

pub const QWEN_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen.cubin"));

pub struct QwenKernels {
    _module: CudaModule,
    embed_rows: *mut c_void,
    rope_neox: *mut c_void,
    route_softmax_topk8: *mut c_void,
    linear_nvfp4_batched: *mut c_void,
    residual_add: *mut c_void,
}

// SAFETY: `QwenKernels` holds its `CudaModule`(s) (`Send + Sync`) plus `CUfunction`
// handles looked up from it at construction; they are never mutated afterwards and
// remain valid until the owned module(s) unload on drop. Launching a function handle
// from several threads is thread-safe in the driver; launches carry their own
// parameters and stream.
unsafe impl Send for QwenKernels {}
unsafe impl Sync for QwenKernels {}

fn launch_raw(
    func: *mut c_void,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    stream: &CudaStream,
    params: &mut [*mut c_void],
) -> Result<(), CudaError> {
    let code = unsafe {
        crate::ffi::cuLaunchKernel(
            func,
            grid.0,
            grid.1,
            grid.2,
            block.0,
            block.1,
            block.2,
            0,
            stream.raw(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if code == crate::ffi::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CudaError {
            code,
            name: format!("CUresult({code})"),
            message: String::from("qwen kernel launch failed"),
            op: "cuLaunchKernel",
        })
    }
}

impl QwenKernels {
    pub fn load() -> Result<Self, CudaError> {
        let module = CudaModule::from_cubin(QWEN_CUBIN)?;
        let get = |name: &str| module.function(name).map(|f| f.raw());
        Ok(Self {
            embed_rows: get("qwen_embed_rows_bf16")?,
            rope_neox: get("qwen_rope_neox_bf16")?,
            route_softmax_topk8: get("qwen_route_softmax_topk8")?,
            linear_nvfp4_batched: get("qwen_linear_nvfp4_batched_bf16")?,
            residual_add: get("qwen_residual_add_bf16")?,
            _module: module,
        })
    }

    /// `out[t] = table[ids[t]]` for `m` tokens (`hidden % 8 == 0`).
    pub fn embed_rows(
        &self,
        stream: &CudaStream,
        m: u32,
        mut table: u64,
        mut ids: u64,
        mut hidden: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut table as *mut _ as *mut c_void,
            &mut ids as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(self.embed_rows, (m, 1, 1), (256, 1, 1), stream, &mut p)
    }

    /// In-place NeoX RoPE on `[m][n_heads][head_dim]` at positions `*base_pos_ptr + t`.
    pub fn rope_neox(
        &self,
        stream: &CudaStream,
        m: u32,
        mut x: u64,
        mut base_pos_ptr: u64,
        mut n_heads: i32,
        mut head_dim: i32,
        mut theta: f32,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut base_pos_ptr as *mut _ as *mut c_void,
            &mut n_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut theta as *mut _ as *mut c_void,
        ];
        let block = (head_dim as u32 / 2).max(1);
        launch_raw(self.rope_neox, (m, n_heads as u32, 1), (block, 1, 1), stream, &mut p)
    }

    /// Softmax over experts, top-8, optional renormalization of the selected weights.
    pub fn route_softmax_topk8(
        &self,
        stream: &CudaStream,
        m: u32,
        mut logits: u64,
        mut n_experts: i32,
        renorm: bool,
        mut topk_ids: u64,
        mut topk_weights: u64,
    ) -> Result<(), CudaError> {
        let mut renorm_i = renorm as i32;
        let mut p = [
            &mut logits as *mut _ as *mut c_void,
            &mut n_experts as *mut _ as *mut c_void,
            &mut renorm_i as *mut _ as *mut c_void,
            &mut topk_ids as *mut _ as *mut c_void,
            &mut topk_weights as *mut _ as *mut c_void,
        ];
        launch_raw(self.route_softmax_topk8, (m, 1, 1), (32, 1, 1), stream, &mut p)
    }

    /// NVFP4 dense linear for `m <= 8` tokens (decode / small batches), BF16 out.
    pub fn linear_nvfp4_batched(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut w: u64,
        mut wscale: u64,
        mut gscale: u64,
        mut m_tokens: i32,
        mut k: i32,
        mut n: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        if !(1..=8).contains(&m_tokens) || k % 16 != 0 {
            return Err(CudaError {
                code: -1,
                name: String::from("SHAPE"),
                message: format!("linear_nvfp4_batched needs 1 <= m <= 8 and k % 16 == 0 (m={m_tokens}, k={k})"),
                op: "linear_nvfp4_batched",
            });
        }
        let grid = (n as u32).div_ceil(8);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut wscale as *mut _ as *mut c_void,
            &mut gscale as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(self.linear_nvfp4_batched, (grid, 1, 1), (256, 1, 1), stream, &mut p)
    }

    /// `x[i] += y[i]` (BF16) for `n` elements.
    pub fn residual_add(&self, stream: &CudaStream, mut x: u64, mut y: u64, mut n: i32) -> Result<(), CudaError> {
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut y as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        launch_raw(self.residual_add, ((n as u32).div_ceil(256), 1, 1), (256, 1, 1), stream, &mut p)
    }
}
