use std::ffi::c_void;

use crate::{CudaError, CudaModule, CudaStream};

pub const DSPARK_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dspark.cubin"));

pub struct DsparkKernels {
    _module: CudaModule,
    mix_rmsnorm: *mut c_void,
    rope_neox: *mut c_void,
    dspark_attn: *mut c_void,
    dspark_attn_flash_splitk: *mut c_void,
    dspark_attn_splitk_reduce: *mut c_void,
    swiglu: *mut c_void,
    rnn_concat: *mut c_void,
    rnn_gates: *mut c_void,
    fold_precompute: *mut c_void,
    quantize_fold_i8: *mut c_void,
    step_logits: *mut c_void,
    step_logits_i8: *mut c_void,
}

// SAFETY: `DsparkKernels` holds its `CudaModule`(s) (`Send + Sync`) plus `CUfunction`
// handles looked up from it at construction; they are never mutated afterwards and
// remain valid until the owned module(s) unload on drop. Launching a function handle
// from several threads is thread-safe in the driver; launches carry their own
// parameters and stream.
unsafe impl Send for DsparkKernels {}
unsafe impl Sync for DsparkKernels {}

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
            message: String::from("dspark kernel launch failed"),
            op: "cuLaunchKernel",
        })
    }
}

impl DsparkKernels {
    pub fn load() -> Result<Self, CudaError> {
        let module = CudaModule::from_cubin(DSPARK_CUBIN)?;
        let get = |name: &str| module.function(name).map(|f| f.raw());
        Ok(Self {
            mix_rmsnorm: get("mix_rmsnorm_bf16")?,
            rope_neox: get("rope_neox_bf16")?,
            dspark_attn: get("dspark_attn_bf16")?,
            dspark_attn_flash_splitk: get("dspark_attn_flash_splitk_bf16")?,
            dspark_attn_splitk_reduce: get("dspark_attn_splitk_reduce_bf16")?,
            swiglu: get("swiglu_bf16")?,
            rnn_concat: get("dspark_rnn_concat_bf16")?,
            rnn_gates: get("dspark_rnn_gates_bf16")?,
            fold_precompute: get("dspark_fold_precompute_bf16")?,
            quantize_fold_i8: get("dspark_quantize_fold_i8")?,
            step_logits: get("dspark_step_logits_f32")?,
            step_logits_i8: get("dspark_step_logits_i8_f32")?,
            _module: module,
        })
    }

    pub fn mix_rmsnorm(
        &self,
        stream: &CudaStream,
        rows: u32,
        mut taps: u64,
        mut alpha: u64,
        mut weight: u64,
        mut hidden: i32,
        mut eps: f32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut taps as *mut _ as *mut c_void,
            &mut alpha as *mut _ as *mut c_void,
            &mut weight as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(self.mix_rmsnorm, (rows, 1, 1), (128, 1, 1), stream, &mut p)
    }

    pub fn rope_neox(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut base_pos: i32,
        mut m_tokens: i32,
        mut n_heads: i32,
        mut head_dim: i32,
        mut rope_theta: f32,
    ) -> Result<(), CudaError> {
        let total = (m_tokens * n_heads * (head_dim / 2)) as u32;
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut base_pos as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut n_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut rope_theta as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.rope_neox,
            (total.div_ceil(256), 1, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn dspark_attn(
        &self,
        stream: &CudaStream,
        mut q: u64,
        mut k_ctx: u64,
        mut v_ctx: u64,
        mut k_blk: u64,
        mut v_blk: u64,
        mut ctx_len: i32,
        mut blk_len: i32,
        mut num_q_heads: i32,
        mut num_kv_heads: i32,
        mut head_dim: i32,
        mut window_size: i32,
        mut attn_scale: f32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut q as *mut _ as *mut c_void,
            &mut k_ctx as *mut _ as *mut c_void,
            &mut v_ctx as *mut _ as *mut c_void,
            &mut k_blk as *mut _ as *mut c_void,
            &mut v_blk as *mut _ as *mut c_void,
            &mut ctx_len as *mut _ as *mut c_void,
            &mut blk_len as *mut _ as *mut c_void,
            &mut num_q_heads as *mut _ as *mut c_void,
            &mut num_kv_heads as *mut _ as *mut c_void,
            &mut head_dim as *mut _ as *mut c_void,
            &mut window_size as *mut _ as *mut c_void,
            &mut attn_scale as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.dspark_attn,
            (num_q_heads as u32, blk_len as u32, 1),
            (32, 1, 1),
            stream,
            &mut p,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dspark_attn_flash_splitk(
        &self,
        stream: &CudaStream,
        mut q: u64,
        mut k_ctx: u64,
        mut v_ctx: u64,
        mut k_blk: u64,
        mut v_blk: u64,
        mut ctx_len: i32,
        mut blk_len: i32,
        mut num_q_heads: i32,
        mut num_kv_heads: i32,
        mut window_size: i32,
        mut num_splits: i32,
        mut attn_scale: f32,
        mut part_out: u64,
        mut part_m: u64,
        mut part_l: u64,
    ) -> Result<(), CudaError> {
        let g = num_q_heads / num_kv_heads;
        let threads = (32 * g * blk_len) as u32;
        let mut p = [
            &mut q as *mut _ as *mut c_void,
            &mut k_ctx as *mut _ as *mut c_void,
            &mut v_ctx as *mut _ as *mut c_void,
            &mut k_blk as *mut _ as *mut c_void,
            &mut v_blk as *mut _ as *mut c_void,
            &mut ctx_len as *mut _ as *mut c_void,
            &mut blk_len as *mut _ as *mut c_void,
            &mut num_q_heads as *mut _ as *mut c_void,
            &mut num_kv_heads as *mut _ as *mut c_void,
            &mut window_size as *mut _ as *mut c_void,
            &mut num_splits as *mut _ as *mut c_void,
            &mut attn_scale as *mut _ as *mut c_void,
            &mut part_out as *mut _ as *mut c_void,
            &mut part_m as *mut _ as *mut c_void,
            &mut part_l as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.dspark_attn_flash_splitk,
            (num_kv_heads as u32, num_splits as u32, 1),
            (threads, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn dspark_attn_splitk_reduce(
        &self,
        stream: &CudaStream,
        mut part_out: u64,
        mut part_m: u64,
        mut part_l: u64,
        mut num_q_heads: i32,
        blk_len: i32,
        mut num_splits: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut part_out as *mut _ as *mut c_void,
            &mut part_m as *mut _ as *mut c_void,
            &mut part_l as *mut _ as *mut c_void,
            &mut num_q_heads as *mut _ as *mut c_void,
            &mut num_splits as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.dspark_attn_splitk_reduce,
            (num_q_heads as u32, blk_len as u32, 1),
            (32, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn swiglu(
        &self,
        stream: &CudaStream,
        mut gate: u64,
        mut up: u64,
        mut n: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let grid = (n as u32).div_ceil(256);
        let mut p = [
            &mut gate as *mut _ as *mut c_void,
            &mut up as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(self.swiglu, (grid, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn rnn_concat(
        &self,
        stream: &CudaStream,
        mut state: u64,
        mut prev_tok_ptr: u64,
        mut markov_w1: u64,
        mut hidden: u64,
        mut f_rnn: u64,
        mut rank: i32,
        mut hidden_size: i32,
        mut out_concat: u64,
    ) -> Result<(), CudaError> {
        let total_k = (2 * rank + 2 * hidden_size) as u32;
        let mut p = [
            &mut state as *mut _ as *mut c_void,
            &mut prev_tok_ptr as *mut _ as *mut c_void,
            &mut markov_w1 as *mut _ as *mut c_void,
            &mut hidden as *mut _ as *mut c_void,
            &mut f_rnn as *mut _ as *mut c_void,
            &mut rank as *mut _ as *mut c_void,
            &mut hidden_size as *mut _ as *mut c_void,
            &mut out_concat as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.rnn_concat,
            (total_k.div_ceil(256), 1, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn rnn_gates(
        &self,
        stream: &CudaStream,
        mut proj: u64,
        mut rnn_proj_b: u64,
        mut state: u64,
        mut rank: i32,
        mut new_state: u64,
        mut latent: u64,
    ) -> Result<(), CudaError> {
        let grid = (rank as u32).div_ceil(256);
        let mut p = [
            &mut proj as *mut _ as *mut c_void,
            &mut rnn_proj_b as *mut _ as *mut c_void,
            &mut state as *mut _ as *mut c_void,
            &mut rank as *mut _ as *mut c_void,
            &mut new_state as *mut _ as *mut c_void,
            &mut latent as *mut _ as *mut c_void,
        ];
        launch_raw(self.rnn_gates, (grid, 1, 1), (256, 1, 1), stream, &mut p)
    }

    pub fn fold_precompute(
        &self,
        stream: &CudaStream,
        mut unembed: u64,
        mut hidden_out_w: u64,
        mut vocab_size: i32,
        mut hidden_size: i32,
        mut rank: i32,
        mut fold_w: u64,
    ) -> Result<(), CudaError> {
        let gx = (rank as u32).div_ceil(16);
        let gy = (vocab_size as u32).div_ceil(16);
        let mut p = [
            &mut unembed as *mut _ as *mut c_void,
            &mut hidden_out_w as *mut _ as *mut c_void,
            &mut vocab_size as *mut _ as *mut c_void,
            &mut hidden_size as *mut _ as *mut c_void,
            &mut rank as *mut _ as *mut c_void,
            &mut fold_w as *mut _ as *mut c_void,
        ];
        launch_raw(self.fold_precompute, (gx, gy, 1), (16, 16, 1), stream, &mut p)
    }

    #[allow(dead_code)]
    pub fn quantize_fold_i8(
        &self,
        stream: &CudaStream,
        mut fold_w_bf16: u64,
        mut vocab_size: i32,
        mut rank: i32,
        mut fold_w_i8: u64,
        mut fold_w_scale: u64,
    ) -> Result<(), CudaError> {
        let grid = (vocab_size as u32).div_ceil(8);
        let mut p = [
            &mut fold_w_bf16 as *mut _ as *mut c_void,
            &mut vocab_size as *mut _ as *mut c_void,
            &mut rank as *mut _ as *mut c_void,
            &mut fold_w_i8 as *mut _ as *mut c_void,
            &mut fold_w_scale as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.quantize_fold_i8,
            (grid, 1, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    #[allow(dead_code)]
    pub fn step_logits_i8(
        &self,
        stream: &CudaStream,
        mut base_logits: u64,
        mut latent: u64,
        mut fold_w_i8: u64,
        mut fold_w_scale: u64,
        mut fold_b: u64,
        mut vocab_size: i32,
        mut unpadded_vocab_size: i32,
        mut rank: i32,
        mut out_logits: u64,
    ) -> Result<(), CudaError> {
        let grid = (vocab_size as u32).div_ceil(16);
        let mut p = [
            &mut base_logits as *mut _ as *mut c_void,
            &mut latent as *mut _ as *mut c_void,
            &mut fold_w_i8 as *mut _ as *mut c_void,
            &mut fold_w_scale as *mut _ as *mut c_void,
            &mut fold_b as *mut _ as *mut c_void,
            &mut vocab_size as *mut _ as *mut c_void,
            &mut unpadded_vocab_size as *mut _ as *mut c_void,
            &mut rank as *mut _ as *mut c_void,
            &mut out_logits as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.step_logits_i8,
            (grid, 1, 1),
            (256, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn step_logits(
        &self,
        stream: &CudaStream,
        mut base_logits: u64,
        mut latent: u64,
        mut fold_w: u64,
        mut fold_b: u64,
        mut vocab_size: i32,
        mut unpadded_vocab_size: i32,
        mut rank: i32,
        mut out_logits: u64,
    ) -> Result<(), CudaError> {
        let grid = (vocab_size as u32).div_ceil(64);
        let mut p = [
            &mut base_logits as *mut _ as *mut c_void,
            &mut latent as *mut _ as *mut c_void,
            &mut fold_w as *mut _ as *mut c_void,
            &mut fold_b as *mut _ as *mut c_void,
            &mut vocab_size as *mut _ as *mut c_void,
            &mut unpadded_vocab_size as *mut _ as *mut c_void,
            &mut rank as *mut _ as *mut c_void,
            &mut out_logits as *mut _ as *mut c_void,
        ];
        launch_raw(self.step_logits, (grid, 1, 1), (256, 1, 1), stream, &mut p)
    }
}
