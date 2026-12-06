use crate::{CudaError, CudaModule, CudaStream};
use std::ffi::c_void;

pub struct Qwen4Kernels(CudaModule);

// Keep each typed signature adjacent to its grid and CUDA symbol. All launches
// copy these scalar parameters before the driver call returns.
macro_rules! launch {
    ($self:ident, $name:literal, $stream:ident, $grid:expr, $block:expr, $($arg:ident),+) => {{
        launch_grid!($self, $name, $stream, ($grid, 1, 1), $block, $($arg),+)
    }};
}
macro_rules! launch_grid {
    ($self:ident, $name:literal, $stream:ident, $grid:expr, $block:expr, $($arg:ident),+) => {{
        let mut args = [$(std::ptr::addr_of_mut!($arg).cast::<c_void>()),+];
        let function = $self.0.function($name)?;
        unsafe { function.launch($grid, ($block, 1, 1), 0, $stream, &mut args) }
    }};
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ExpertProjection {
    pub weight: u64,
    pub scales: u64,
    pub input_scale: f32,
    pub weight_scale: f32,
}
const _: () = assert!(size_of::<ExpertProjection>() == 24);

impl Qwen4Kernels {
    // Each typed hyperconnection launch mirrors its kernel parameter list
    // exactly; grids stay within the 1024-thread block limit.
    pub fn hyper_norm(
        &self, stream: &CudaStream, mut tokens: u32,
        mut input: u64, mut weight: u64, mut output: u64,
    ) -> Result<(), CudaError> {
        launch!(self, "q4_hyper_norm", stream, tokens, 128, tokens, input, weight, output)
    }
    pub fn hyper_down(
        &self, stream: &CudaStream, mut tokens: u32,
        mut input: u64, mut weight: u64, mut silu: u64, mut output: u64,
    ) -> Result<(), CudaError> {
        launch_grid!(self, "q4_hyper_down", stream, (32, tokens.div_ceil(4), 1), 256,
                     tokens, input, weight, silu, output)
    }
    pub fn hyper_mix(
        &self, stream: &CudaStream, mut tokens: u32,
        mut input: u64, mut weight: u64, mut output: u64,
    ) -> Result<(), CudaError> {
        launch_grid!(self, "q4_hyper_mix", stream, (1024, tokens.div_ceil(4), 1), 256,
                     tokens, input, weight, output)
    }
    pub fn hyper_gates(
        &self, stream: &CudaStream, mut tokens: u32,
        mut input: u64, mut weight: u64, mut sigmoid: u64, mut output: u64,
    ) -> Result<(), CudaError> {
        launch_grid!(self, "q4_hyper_gates", stream, (tokens, 1, 1), 128,
                     tokens, input, weight, sigmoid, output)
    }
    pub fn hyper_attention(
        &self, stream: &CudaStream, mut tokens: u32,
        mut mix: u64, mut norm: u64, mut sigmoid: u64, mut output: u64,
    ) -> Result<(), CudaError> {
        launch_grid!(self, "q4_hyper_attention", stream, (8, tokens, 1), 256,
                     tokens, mix, norm, sigmoid, output)
    }
    pub fn hyper_inject(
        &self, stream: &CudaStream, mut tokens: u32,
        mut residuals: u64, mut attention: u64, mut gates: u64, mut updated: u64,
    ) -> Result<(), CudaError> {
        launch_grid!(self, "q4_hyper_inject", stream, (8, tokens, 1), 256,
                     tokens, residuals, attention, gates, updated)
    }

    pub fn gdn_projections(
        &self,
        stream: &CudaStream,
        mut tokens: u32,
        mut input: u64,
        weights: [u64; 4],
        mut output: u64,
    ) -> Result<(), CudaError> {
        let [mut qkv, mut a, mut b, mut z] = weights;
        launch_grid!(
            self,
            "q4_gdn_projections",
            stream,
            ((8192 + 32 + 32 + 4096) / 8, tokens.div_ceil(4), 1),
            256,
            tokens,
            input,
            qkv,
            a,
            b,
            z,
            output
        )
    }

    /// Run eight selected expert MLPs per token. Gate/up outputs and their
    /// quantized SwiGLU product remain on the stream until the down projection.
    pub fn routed_batch(
        &self,
        stream: &CudaStream,
        tokens: u32,
        mut projections: u64,
        mut tokens_in_out: u64,
        mut quantized: u64,
        mut gate_up: u64,
        mut silu: u64,
        mut activated: u64,
        mut expert_outputs: u64,
        mut routing_weights: u64,
    ) -> Result<(), CudaError> {
        let experts = 8 * tokens;
        for mut down in [0u32, 1] {
            let (cols, rows, jobs, mut src, mut dst) = if down == 0 {
                (2048, 512, experts * 2, tokens_in_out, gate_up)
            } else {
                (512, 2048, experts, activated, expert_outputs)
            };
            launch_grid!(
                self,
                "q4_batch_quantize",
                stream,
                (cols / 256, jobs, 1),
                256,
                down,
                projections,
                src,
                quantized
            )?;
            launch_grid!(
                self,
                "q4_batch_expert",
                stream,
                (rows / 8, jobs, 1),
                256,
                down,
                projections,
                quantized,
                dst
            )?;
            if down == 0 {
                launch_grid!(
                    self,
                    "q4_batch_swiglu",
                    stream,
                    (2, experts, 1),
                    256,
                    gate_up,
                    silu,
                    activated
                )?;
            }
        }
        launch_grid!(
            self,
            "q4_batch_reduce",
            stream,
            (8, tokens, 1),
            256,
            expert_outputs,
            routing_weights,
            tokens_in_out
        )
    }

    pub fn recurrent(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut state: u64,
        mut out: u64,
    ) -> Result<(), CudaError> {
        launch!(self, "q4_recurrent", stream, 512, 256, x, state, out)
    }

    pub fn attention(
        &self,
        stream: &CudaStream,
        mut n: u32,
        mut ids: u64,
        mut q: u64,
        mut keys: u64,
        mut values: u64,
        mut scores: u64,
        mut out: u64,
    ) -> Result<(), CudaError> {
        launch!(
            self,
            "q4_scores",
            stream,
            (16 * n).div_ceil(8),
            256,
            n,
            ids,
            q,
            keys,
            scores
        )?;
        launch!(self, "q4_softmax", stream, 16, 256, n, scores)?;
        launch!(
            self,
            "q4_values",
            stream,
            16,
            256,
            n,
            ids,
            scores,
            values,
            out
        )
    }
    pub fn load() -> Result<Self, CudaError> {
        CudaModule::from_cubin(include_bytes!(concat!(env!("OUT_DIR"), "/qwen4.cubin"))).map(Self)
    }

    pub fn dense(
        &self,
        stream: &CudaStream,
        mut rows: u32,
        mut cols: u32,
        mut x: u64,
        mut w: u64,
        mut out: u64,
    ) -> Result<(), CudaError> {
        launch!(
            self,
            "q4_dense",
            stream,
            rows.div_ceil(8),
            256,
            rows,
            cols,
            x,
            w,
            out
        )
    }

    pub fn quantize(
        &self,
        stream: &CudaStream,
        mut cols: u32,
        mut x: u64,
        mut scale: f32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        launch!(
            self,
            "q4_quantize",
            stream,
            cols.div_ceil(256),
            256,
            cols,
            x,
            scale,
            out
        )
    }

    pub fn expert(
        &self,
        stream: &CudaStream,
        mut rows: u32,
        mut cols: u32,
        mut x: u64,
        mut w: u64,
        mut scales: u64,
        mut global: f32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        launch!(
            self,
            "q4_expert",
            stream,
            rows.div_ceil(8),
            256,
            rows,
            cols,
            x,
            w,
            scales,
            global,
            out
        )
    }
}
