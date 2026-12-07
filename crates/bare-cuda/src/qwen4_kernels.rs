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
    ($self:ident, $name:expr, $stream:ident, $grid:expr, $block:expr, $($arg:ident),+) => {{
        let mut args = [$(std::ptr::addr_of_mut!($arg).cast::<c_void>()),+];
        let function = $self.0.function($name)?;
        unsafe { function.launch($grid, ($block, 1, 1), 0, $stream, &mut args) }
    }};
}

#[cfg(test)]
#[path = "qsa_tests.rs"]
mod qsa_tests;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ExpertProjection {
    pub weight: u64,
    pub scales: u64,
    pub input_scale: f32,
    pub weight_scale: f32,
}
const _: () = assert!(size_of::<ExpertProjection>() == 24);

#[derive(Clone, Copy)]
pub enum ExpertSchedule {
    Slots,
    Pairs {
        ptr: u64,
        count: u32,
    },
    Quads {
        ptr: u64,
        count: u32,
    },
    Eights {
        ptr: u64,
        count: u32,
        shared_input_scale: bool,
    },
}

#[cfg(test)]
#[test]
#[ignore = "requires GB10"]
fn gdn_recurrent_tile_matches_each_scalar_output_and_state() {
    use crate::{copy_from_device_sync, copy_to_device_sync, CudaContext, CudaDevice, DeviceBuffer};
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let stream = CudaStream::new().unwrap();
    let kernels = Qwen4Kernels::load().unwrap();
    let n = 7;
    let width = 8192 + 64;
    let input: Vec<u8> = (0..n * width)
        .flat_map(|i| {
            let x = if i % width >= 8192 {
                (11 + i % 21) as f32 / 32.0
            } else {
                ((i * 13 % 97) as f32 - 48.0) / 257.0
            };
            x.to_ne_bytes()
        })
        .collect();
    let src = DeviceBuffer::alloc(input.len()).unwrap();
    copy_to_device_sync(src.as_device_ptr(), &input).unwrap();
    let run = |tiled: bool| {
        let state_bytes = 4096 * 128 * 4;
        let mut state = DeviceBuffer::alloc(state_bytes).unwrap();
        state.memset_zero(&stream).unwrap();
        let out = DeviceBuffer::alloc(n * 4096 * 4).unwrap();
        if tiled {
            kernels
                .recurrent_tile(
                    &stream,
                    n as u32,
                    src.as_device_ptr(),
                    state.as_device_ptr(),
                    out.as_device_ptr(),
                )
                .unwrap();
        } else {
            for t in 0..n {
                kernels
                    .recurrent(
                        &stream,
                        src.as_device_ptr() + (t * width * 4) as u64,
                        state.as_device_ptr(),
                        out.as_device_ptr() + (t * 4096 * 4) as u64,
                    )
                    .unwrap();
            }
        }
        stream.synchronize().unwrap();
        let mut outputs = vec![0; n * 4096 * 4];
        let mut matrix = vec![0; state_bytes];
        copy_from_device_sync(&mut outputs, out.as_device_ptr()).unwrap();
        copy_from_device_sync(&mut matrix, state.as_device_ptr()).unwrap();
        (outputs, matrix)
    };
    let (outputs, state) = run(true);
    let (expected, expected_state) = run(false);
    assert!(outputs == expected, "recurrent BF16 output bits differ");
    assert!(state == expected_state, "persistent FP32 matrix bits differ");
}

impl Qwen4Kernels {
    /// Projects one to four token rows against the complete Qwen4 vocabulary;
    /// leaves BF16 logits resident and returns one greedy ID per row.
    pub fn verify_head(
        &self, stream: &CudaStream, mut tokens: u32, mut input: u64,
        mut weight: u64, mut logits: u64, mut ids: u64,
    ) -> Result<(), CudaError> {
        assert!((1..=4).contains(&tokens), "invalid Qwen4 head tile width");
        launch!(self, "q4_verify_head", stream, 248320 / 8, 256, tokens, input, weight, logits)?;
        launch!(self, "q4_verify_ids", stream, tokens, 256, logits, ids)
    }

    // Each typed hyperconnection launch mirrors its kernel parameter list
    // exactly; grids stay within the 1024-thread block limit.
    pub fn hyper_norm(
        &self, stream: &CudaStream, mut tokens: u32,
        mut input: u64, mut weight: u64, mut output: u64,
    ) -> Result<(), CudaError> {
        launch!(self, "q4_hyper_norm", stream, tokens * 4, 256, tokens, input, weight, output)
    }
    pub fn hyper_down(
        &self, stream: &CudaStream, mut tokens: u32,
        mut input: u64, mut weight: u64, mut silu: u64, mut output: u64,
    ) -> Result<(), CudaError> {
        if tokens == 1 {
            return launch!(self, "q4_hyper_down_one", stream, 64, 128, input, weight, silu, output);
        }
        if tokens >= 32 && tokens.is_multiple_of(16) {
            return launch_grid!(
                self,
                "q4_hyper_down16",
                stream,
                (256 / 8, tokens / 16, 1),
                128,
                input,
                weight,
                silu,
                output
            );
        }
        launch_grid!(self, "q4_hyper_down", stream, (32, tokens.div_ceil(4), 1), 256,
                     tokens, input, weight, silu, output)
    }
    pub fn hyper_mix(
        &self, stream: &CudaStream, mut tokens: u32,
        mut input: u64, mut weight: u64, mut output: u64,
    ) -> Result<(), CudaError> {
        if tokens >= 32 && tokens.is_multiple_of(16) {
            return launch_grid!(
                self,
                "q4_hyper_mix16",
                stream,
                (8192 / 16, tokens / 16, 1),
                128,
                input,
                weight,
                output
            );
        }
        if tokens != 0 && tokens.is_multiple_of(8) {
            return launch_grid!(
                self, "q4_hyper_mix8", stream, (8192 / 16, tokens / 8, 1),
                128, input, weight, output
            );
        }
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
        if tokens != 0 && tokens.is_multiple_of(32) {
            return launch_grid!(
                self,
                "q4_gdn_token_panel_first",
                stream,
                (tokens / 32, (8192 + 32 + 32 + 4096) / 32, 1),
                256,
                tokens,
                input,
                qkv,
                a,
                b,
                z,
                output
            );
        }
        if tokens != 0 && tokens.is_multiple_of(16) {
            return launch_grid!(
                self, "q4_gdn_projections16", stream,
                ((8192 + 32 + 32 + 4096) / 16, tokens / 16, 1),
                128, tokens, input, qkv, a, b, z, output
            );
        }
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

    pub fn moe_shared(
        &self,
        stream: &CudaStream,
        mut tokens: u32,
        mut input: u64,
        weights: [u64; 5],
        mut sigmoid: u64,
        mut silu: u64,
        mut gate_up: u64,
        mut activated: u64,
        mut logits: u64,
        mut shared: u64,
    ) -> Result<(), CudaError> {
        let [mut gate, mut up, mut down, mut router, mut shared_gate] = weights;
        // BF16 router logits followed by one FP32 shared gate per token.
        let mut gates = logits + u64::from(tokens) * 256 * 2;
        if tokens > 16 && tokens.is_multiple_of(16) {
            launch_grid!(
                self,
                "q4_moe_inputs16",
                stream,
                (161, tokens / 16, 1),
                256,
                tokens,
                input,
                gate,
                up,
                router,
                shared_gate,
                sigmoid,
                gate_up,
                logits,
                gates
            )?;
            launch_grid!(
                self,
                "q4_batch_swiglu",
                stream,
                (2, tokens, 1),
                256,
                gate_up,
                silu,
                activated
            )?;
            return launch_grid!(
                self,
                "q4_moe_shared_down16",
                stream,
                (256, tokens / 16, 1),
                256,
                tokens,
                activated,
                down,
                gates,
                shared
            );
        }
        launch_grid!(
            self, "q4_moe_inputs", stream, (161, tokens.div_ceil(4), 1), 256,
            tokens, input, gate, up, router, shared_gate, sigmoid, gate_up, logits, gates
        )?;
        launch_grid!(
            self, "q4_batch_swiglu", stream, (2, tokens, 1), 256, gate_up, silu, activated
        )?;
        launch_grid!(
            self, "q4_moe_shared_down", stream, (256, tokens.div_ceil(4), 1), 256,
            tokens, activated, down, gates, shared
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
        mut routes: u64,
        mut shared: u64,
        schedule: ExpertSchedule,
    ) -> Result<(), CudaError> {
        let experts = 8 * tokens;
        for mut down in [0u32, 1] {
            let (cols, rows, jobs, mut src, mut dst) = if down == 0 {
                (2048, 512, experts * 2, tokens_in_out, gate_up)
            } else {
                (512, 2048, experts, activated, expert_outputs)
            };
            let compact = down == 0
                && matches!(
                    schedule,
                    ExpertSchedule::Eights {
                        shared_input_scale: true,
                        ..
                    }
                );
            if compact {
                launch_grid!(
                    self,
                    "q4_quantize_gate_tokens",
                    stream,
                    (cols / 256, tokens, 1),
                    256,
                    projections,
                    src,
                    quantized
                )?;
            } else {
                launch_grid!(
                    self, "q4_batch_quantize", stream, (cols / 256, jobs, 1), 256,
                    down, projections, routes, src, quantized
                )?;
            }
            let matrices = if down == 0 { 2 } else { 1 };
            match schedule {
                ExpertSchedule::Slots => launch_grid!(
                    self, "q4_batch_expert", stream, (rows / 8, experts, matrices), 256,
                    down, projections, routes, quantized, dst
                ),
                ExpertSchedule::Pairs { mut ptr, count } => launch_grid!(
                    self, "q4_batch_expert2", stream, (rows / 8, count, matrices), 256,
                    down, projections, ptr, quantized, dst
                ),
                ExpertSchedule::Eights { mut ptr, count, .. } => {
                    let name = if compact {
                        "q4_gate_up_token_input"
                    } else if down == 0 {
                        "q4_expert_eight_gate_up"
                    } else {
                        "q4_expert_eight_down"
                    };
                    launch_grid!(
                        self,
                        name,
                        stream,
                        (rows / 16, count, matrices),
                        128,
                        projections,
                        ptr,
                        quantized,
                        dst
                    )
                }
                ExpertSchedule::Quads { mut ptr, count } if tokens >= 16 => {
                    let name = if down == 0 { "q4_expert_prefill_gate_up" } else { "q4_expert_prefill_down" };
                    launch_grid!(self, name, stream, (rows / 16, count, matrices), 128, projections, ptr, quantized, dst)
                }
                ExpertSchedule::Quads { mut ptr, count } => launch_grid!(
                    self, "q4_batch_expert4", stream, (rows / 8, count, matrices), 256,
                    down, projections, ptr, quantized, dst
                ),
            }?;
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
            routes,
            shared,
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

    pub fn recurrent_tile(
        &self,
        stream: &CudaStream,
        mut tokens: u32,
        mut x: u64,
        mut state: u64,
        mut out: u64,
    ) -> Result<(), CudaError> {
        launch!(self, "q4_recurrent_tile", stream, 512, 256, tokens, x, state, out)
    }

    pub fn pack_qsa_fields(
        &self,
        stream: &CudaStream,
        n: u32,
        mut projected: u64,
        mut packed: u64,
    ) -> Result<(), CudaError> {
        launch_grid!(
            self,
            "q4_pack_qsa_fields",
            stream,
            (16, n, 1),
            256,
            projected,
            packed
        )
    }

    pub fn prepare_query_heads(
        &self,
        stream: &CudaStream,
        n: u32,
        mut projected: u64,
        mut coeff: u64,
        mut weight: u64,
        mut queries: u64,
    ) -> Result<(), CudaError> {
        launch_grid!(
            self,
            "q4_prepare_query_heads",
            stream,
            (16, n, 1),
            256,
            projected,
            coeff,
            weight,
            queries
        )
    }

    pub fn qsa_gate(&self, stream: &CudaStream, tokens: u32, mut values: u64,
                    mut projections: u64, mut sigmoid: u64) -> Result<(), CudaError> {
        launch_grid!(self, "q4_qsa_gate", stream, (16, tokens, 1), 256, values, projections, sigmoid)
    }

    pub fn gdn_host_fields(
        &self,
        stream: &CudaStream,
        mut n: u32,
        mut projected: u64,
        mut packed: u64,
    ) -> Result<(), CudaError> {
        launch!(
            self,
            "q4_gdn_host_fields",
            stream,
            (n * 64 + 32768).div_ceil(256),
            256,
            n,
            projected,
            packed
        )
    }

    pub fn prepare_conv(
        &self,
        stream: &CudaStream,
        n: u32,
        mut projected: u64,
        mut history: u64,
        mut weights: u64,
        mut tail: u64,
        mut prepared: u64,
        mut start: i32,
    ) -> Result<(), CudaError> {
        launch_grid!(
            self,
            "q4_prepare_conv",
            stream,
            (64, n, 1),
            128,
            projected,
            history,
            weights,
            tail,
            prepared,
            start
        )
    }

    pub fn gdn_gate(
        &self,
        stream: &CudaStream,
        tokens: u32,
        mut y: u64,
        mut z: u64,
        mut weight: u64,
        mut sigmoid: u64,
    ) -> Result<(), CudaError> {
        launch!(self, "q4_gdn_gate", stream, tokens * 32, 128, y, z, weight, sigmoid)
    }

    pub fn gdn_out_proj(
        &self,
        stream: &CudaStream,
        mut tokens: u32,
        mut x: u64,
        mut weight: u64,
        mut out: u64,
    ) -> Result<(), CudaError> {
        if tokens >= 32 && tokens.is_multiple_of(16) {
            return launch_grid!(
                self,
                "q4_attention_out_proj16",
                stream,
                (2048 / 16, tokens / 16, 1),
                128,
                x,
                weight,
                out
            );
        }
        if tokens != 0 && tokens.is_multiple_of(8) {
            return launch_grid!(
                self, "q4_attention_out_proj8", stream, (2048 / 16, tokens / 8, 1),
                128, x, weight, out
            );
        }
        launch_grid!(
            self, "q4_gdn_out_proj", stream, (2048 / 8, tokens.div_ceil(4), 1),
            256, tokens, x, weight, out
        )
    }

    pub fn ple_projections(
        &self, stream: &CudaStream, mut tokens: u32, mut x: u64,
        mut key: u64, mut value: u64, mut out: u64,
    ) -> Result<(), CudaError> {
        launch_grid!(self, "q4_ple_projections", stream, (10240 / 8, tokens.div_ceil(4), 1),
                     256, tokens, x, key, value, out)
    }

    pub fn qsa_projections(
        &self, stream: &CudaStream, mut tokens: u32, mut x: u64,
        weights: [u64; 4], mut out: u64,
    ) -> Result<(), CudaError> {
        let [mut q, mut k, mut v, mut index] = weights;
        if tokens > 0 && tokens.is_multiple_of(8) {
            let (mut panel, channels) = if tokens.is_multiple_of(32) {
                (32, 2)
            } else if tokens.is_multiple_of(16) {
                (16, 4)
            } else {
                (8, 4)
            };
            return launch_grid!(
                self, "q4_qsa_projections_packed", stream, (9856 / (4 * channels), tokens / panel, 1),
                128, panel, x, q, k, v, index, out
            );
        }
        launch_grid!(self, "q4_qsa_projections", stream, (9856 / 8, tokens.div_ceil(4), 1),
                     256, tokens, x, q, k, v, index, out)
    }

    pub fn qsa_select(
        &self, stream: &CudaStream, tokens: u32, mut groups: u32, mut tail: u32,
        mut query: u64, mut compressed: u64, mut scores: u64, mut ids: u64,
    ) -> Result<(), CudaError> {
        let max_groups = groups + (tail + tokens - 1) / 4;
        if tokens >= 32 && tokens.is_multiple_of(8) {
            launch_grid!(
                self,
                "q4_qsa_scores8",
                stream,
                (max_groups.div_ceil(32), tokens / 8, 1),
                256,
                groups,
                tail,
                query,
                compressed,
                scores
            )?;
        } else {
            launch_grid!(self, "q4_qsa_scores", stream, (max_groups.div_ceil(8), tokens, 1),
                         128, groups, tail, query, compressed, scores)?;
        }
        launch_grid!(self, "q4_qsa_positions", stream, (1, tokens, 1),
                     1024, groups, tail, scores, ids)
    }

    pub fn attention(
        &self,
        stream: &CudaStream,
        n: u32, ids: u64, q: u64, keys: u64, values: u64, scores: u64, out: u64,
    ) -> Result<(), CudaError> {
        self.attention_rows(stream, 1, -1, n, ids, q, keys, values, scores, out)
    }

    pub fn attention_rows(
        &self, stream: &CudaStream, tokens: u32, mut start: i32,
        mut n: u32,
        mut ids: u64,
        mut q: u64,
        mut keys: u64,
        mut values: u64,
        mut scores: u64,
        mut out: u64,
    ) -> Result<(), CudaError> {
        if start >= 0 {
            launch_grid!(
                self, "q4_qsa_head_scores", stream, (n.div_ceil(8), tokens, 2),
                256, n, ids, q, keys, scores, start
            )?;
        } else {
            launch_grid!(
                self, "q4_scores", stream, ((16 * n).div_ceil(8), tokens, 1),
                256, n, ids, q, keys, scores, start
            )?;
        }
        launch_grid!(self, "q4_softmax", stream, (16, tokens, 1), 256, n, scores, start)?;
        if start >= 0 {
            if tokens >= 16 && (start as u64 + u64::from(tokens)) <= (1 << 20) {
                return launch_grid!(self, "q4_qsa_paired_values", stream, (8 * 4, tokens, 1), 64,
                                    start, n, ids, scores, values, out);
            }
            let width = if tokens <= 4 { 32 } else { 64 };
            return launch_grid!(
                self, "q4_qsa_values", stream, (16 * 256 / width, tokens, 1), width,
                n, ids, scores, values, out, start
            );
        }
        launch_grid!(
            self,
            "q4_values",
            stream,
            (16, tokens, 1),
            256,
            n,
            ids,
            scores,
            values,
            out,
            start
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
