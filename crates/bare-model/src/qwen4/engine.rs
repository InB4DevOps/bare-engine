use std::path::Path;

use super::attention::{Gdn, Qsa};
use super::layers::{hyper_read, inject, moe, ple};
use super::ops::{read_bf16, Ops};
use super::{Qwen4Config, Qwen4MemoryPlan, Qwen4Weights};
use crate::BareModelEngine;
use bare_cuda::{CudaContext, CudaDevice};
use bare_runtime::mem_guard::MemoryGuard;

enum Attention {
    Recurrent(Gdn),
    Sparse(Qsa),
}

pub struct Qwen4Engine {
    ops: Ops,
    layers: Vec<Attention>,
    context: usize,
    history: Vec<u32>,
    ple_history: Vec<f32>,
    logits: Vec<f32>,
    // Drop the primary context after every allocation, module and stream.
    ctx: CudaContext,
}

impl Qwen4Engine {
    pub fn load(dir: &Path, guard: &MemoryGuard, context: Option<usize>) -> Result<Self, String> {
        let config = Qwen4Config::from_dir(dir)?;
        let weights = Qwen4Weights::open(dir, &config)?;
        let budget = guard
            .compute_budget(weights.bytes)
            .map_err(|e| e.to_string())?;
        let plan = Qwen4MemoryPlan::new(
            config.max_position_embeddings,
            budget.kv_arena_bytes,
            context,
        )?;
        guard
            .check_headroom(weights.bytes + plan.runtime_bytes())
            .map_err(|e| e.to_string())?;
        let device = CudaDevice::get(0).map_err(|e| e.to_string())?;
        let ctx = CudaContext::primary(&device).map_err(|e| e.to_string())?;
        let ops = Ops::new(weights)?;
        let mut layers = Vec::with_capacity(40);
        for i in 0..40 {
            layers.push(if i % 4 == 3 {
                Attention::Sparse(Qsa::new(plan.context)?)
            } else {
                Attention::Recurrent(Gdn::new(&ops)?)
            });
        }
        Ok(Self {
            ops,
            layers,
            context: plan.context,
            history: Vec::new(),
            ple_history: vec![0.; 10 * 8192],
            logits: Vec::new(),
            ctx,
        })
    }

    fn advance(&mut self, token: u32, need_logits: bool) -> Result<(), String> {
        let pos = self.history.len();
        self.history.push(token);
        let embed = self
            .ops
            .weights
            .archive
            .get("model.language_model.embed_tokens.weight")?
            .1;
        let start = token as usize * 4096;
        let mut streams = read_bf16(&embed.data[start..start + 4096]).repeat(4);
        for (i, attention) in self.layers.iter_mut().enumerate() {
            let layer = format!("model.language_model.layers.{i}");
            if i == 1 {
                ple(
                    &self.ops,
                    &mut streams,
                    &self.history,
                    &mut self.ple_history,
                )?;
            }
            let (mixed, gates) = hyper_read(
                &self.ops,
                &format!("{layer}.attn_hyper_connection"),
                &streams,
                true,
            )?;
            let result = match attention {
                Attention::Recurrent(gdn) => {
                    gdn.forward(&self.ops, &format!("{layer}.linear_attn"), &mixed, pos)?
                }
                Attention::Sparse(qsa) => {
                    qsa.forward(&self.ops, &format!("{layer}.self_attn"), &mixed, pos)?
                }
            };
            inject(&mut streams, &result, &gates);
            let (mixed, gates) = hyper_read(
                &self.ops,
                &format!("{layer}.mlp_hyper_connection"),
                &streams,
                true,
            )?;
            let result = moe(&self.ops, &format!("{layer}.mlp"), &mixed)?;
            inject(&mut streams, &result, &gates);
        }
        if need_logits {
            let (mixed, _) = hyper_read(
                &self.ops,
                "model.language_model.hyper_connection_mixer",
                &streams,
                false,
            )?;
            self.logits = self.ops.linear("lm_head", &mixed)?;
            if !self.logits.iter().all(|l| l.is_finite()) {
                return Err("non-finite Qwen4 logits".into());
            }
        }
        Ok(())
    }
}

impl BareModelEngine for Qwen4Engine {
    fn model_type(&self) -> &'static str {
        "qwen4_moe"
    }
    fn eos_token_id(&self) -> u32 {
        248046
    }
    fn is_eos(&self, token: u32) -> bool {
        matches!(token, 248044 | 248046)
    }
    fn vocab_size(&self) -> usize {
        248320
    }
    fn max_seq_len(&self) -> usize {
        self.context
    }
    fn pos(&self) -> usize {
        self.history.len()
    }
    fn prefix_reuse_len(&self, _: &[u32]) -> usize {
        0
    }
    fn reset_caches(&mut self) -> Result<(), String> {
        self.ctx.set_current().map_err(|e| e.to_string())?;
        for layer in &mut self.layers {
            match layer {
                Attention::Recurrent(gdn) => gdn.reset(&self.ops)?,
                Attention::Sparse(qsa) => qsa.reset(),
            }
        }
        self.ple_history.fill(0.);
        self.history.clear();
        self.logits.clear();
        self.ops.stream.synchronize().map_err(|e| e.to_string())
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
        if tokens.is_empty()
            || tokens.len() > self.context - self.pos()
            || tokens.iter().any(|&id| id >= 248320)
        {
            return Err("empty, out-of-vocabulary or over-context Qwen4 input".into());
        }
        self.ctx.set_current().map_err(|e| e.to_string())?;
        for (i, &id) in tokens.iter().enumerate() {
            if let Err(e) = self.advance(id, i + 1 == tokens.len()) {
                self.reset_caches()?;
                return Err(e);
            }
        }
        Ok(crate::engine::argmax_f32(&self.logits) as u32)
    }
    fn decode_step(&mut self, token: u32) -> Result<u32, String> {
        self.prefill(&[token])
    }
    fn logits(&self) -> &[f32] {
        &self.logits
    }
}
