use std::path::Path;

use super::attention::{Gdn, Qsa};
use super::layers::{hyper_read, inject, moe, moe_batch, ple};
use super::ops::{read_bf16, Ops, ResidualTile, PREFILL_TILE};
use super::{Qwen4Config, Qwen4MemoryPlan, Qwen4Weights};
use crate::BareModelEngine;
use bare_cuda::{CudaContext, CudaDevice};
use bare_runtime::mem_guard::MemoryGuard;

enum Attention {
    Recurrent(Gdn),
    Sparse(Qsa),
}

enum Residuals<'a> {
    Single { row: Vec<f32>, gates: Vec<f32> },
    Tile(ResidualTile<'a>),
}

impl Residuals<'_> {
    fn read(&mut self, ops: &Ops, prefix: &str) -> Result<Vec<Vec<f32>>, String> {
        match self {
            Self::Single { row, gates } => {
                let (mixed, next_gates) = hyper_read(ops, prefix, row, true)?;
                *gates = next_gates;
                Ok(vec![mixed])
            }
            Self::Tile(tile) => tile.read(prefix),
        }
    }

    fn inject(&mut self, outputs: &[f32]) -> Result<(), String> {
        match self {
            Self::Single { row, gates } => {
                inject(row, outputs, gates);
                Ok(())
            }
            Self::Tile(tile) => tile.inject(outputs),
        }
    }

    fn apply_ple(
        &mut self,
        ops: &Ops,
        history: &[u32],
        state: &mut [f32],
        start: usize,
    ) -> Result<(), String> {
        match self {
            Self::Single { row, .. } => ple(ops, row, history, state),
            Self::Tile(tile) => {
                let mut rows = tile.download()?;
                for (offset, row) in rows.as_chunks_mut::<8192>().0.iter_mut().enumerate() {
                    ple(ops, row, &history[..=start + offset], state)?;
                }
                tile.upload(&rows)
            }
        }
    }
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

    fn advance(&mut self, tokens: &[u32], need_logits: bool) -> Result<(), String> {
        let start_pos = self.history.len();
        self.history.extend_from_slice(tokens);
        let embed = self
            .ops
            .weights
            .archive
            .get("model.language_model.embed_tokens.weight")?
            .1;
        let rows: Vec<_> = tokens
            .iter()
            .flat_map(|&id| {
                let start = id as usize * 4096;
                read_bf16(&embed.data[start..start + 4096]).repeat(4)
            })
            .collect();
        let mut residuals = if tokens.len() == 1 {
            Residuals::Single {
                row: rows,
                gates: Vec::new(),
            }
        } else {
            Residuals::Tile(ResidualTile::new(&self.ops, &rows)?)
        };
        for (i, attention) in self.layers.iter_mut().enumerate() {
            let layer = format!("model.language_model.layers.{i}");
            if i == 1 {
                residuals.apply_ple(&self.ops, &self.history, &mut self.ple_history, start_pos)?;
            }
            let attention_rows =
                residuals.read(&self.ops, &format!("{layer}.attn_hyper_connection"))?;
            #[cfg(test)]
            for row in &attention_rows {
                dump(i, "mixed", row)?;
            }
            let results = match attention {
                Attention::Recurrent(gdn) => gdn.forward_tile(
                    &self.ops,
                    &format!("{layer}.linear_attn"),
                    &attention_rows,
                    start_pos,
                )?,
                Attention::Sparse(qsa) => {
                    let p = format!("{layer}.self_attn");
                    attention_rows
                        .iter()
                        .enumerate()
                        .map(|(offset, row)| qsa.forward(&self.ops, &p, row, start_pos + offset))
                        .collect::<Result<Vec<_>, _>>()?
                }
            };
            let mut results = results;
            let outputs = if results.len() == 1 {
                results.pop().unwrap()
            } else {
                results.concat()
            };
            #[cfg(test)]
            dump(i, "attention", &outputs)?;
            residuals.inject(&outputs)?;
            let rows = residuals.read(&self.ops, &format!("{layer}.mlp_hyper_connection"))?;
            #[cfg(test)]
            for row in &rows {
                dump(i, "ffn_input", row)?;
            }
            let prefix = format!("{layer}.mlp");
            let outputs = if rows.len() == 1 {
                moe(&self.ops, &prefix, &rows[0])?
            } else {
                moe_batch(&self.ops, &prefix, &rows)?
            };
            residuals.inject(&outputs)?;
            #[cfg(test)]
            if std::env::var_os("Q4_TRACE").is_some() {
                dump(i, "moe", &outputs)?;
                match &residuals {
                    Residuals::Single { row, .. } => dump(i, "residual", row)?,
                    Residuals::Tile(tile) => dump(i, "residual", &tile.download()?)?,
                }
            }
        }
        if need_logits {
            let last = match residuals {
                Residuals::Single { row, .. } => row,
                Residuals::Tile(tile) => tile.last_row()?,
            };
            let (mixed, _) = hyper_read(
                &self.ops,
                "model.language_model.hyper_connection_mixer",
                &last,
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

#[cfg(test)]
fn dump(layer: usize, stage: &str, values: &[f32]) -> Result<(), String> {
    use std::io::Write;
    let Some(dir) = std::env::var_os("Q4_TRACE") else {
        return Ok(());
    };
    let path = std::path::PathBuf::from(dir).join(format!("{layer:02}.{stage}"));
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .and_then(|mut file| file.write_all(super::ops::bytes(values)))
        .map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
#[test]
#[ignore = "GB10 math-prompt differential trace"]
fn q4_diagnostic_math() {
    let out = std::env::var_os("Q4_TRACE").expect("set Q4_TRACE to an empty trace directory");
    assert!(std::fs::read_dir(out).unwrap().next().is_none());
    let p: serde_json::Value =
        serde_json::from_str(include_str!("../../tests/fixtures/qwen4/prompts.json")).unwrap();
    let ids: Vec<u32> = serde_json::from_value(p[1]["input_ids"].clone()).unwrap();
    let d = std::env::var("BARE_QWEN4_DIR").unwrap();
    let mut engine = Qwen4Engine::load(
        Path::new(&d),
        &MemoryGuard::new(Default::default()),
        Some(64),
    )
    .unwrap();
    for (i, id) in ids.iter().enumerate() {
        engine
            .advance(std::slice::from_ref(id), i + 1 == ids.len())
            .unwrap();
    }
    println!("greedy={}", crate::engine::argmax_f32(engine.logits()));
    println!(
        "logit(4)={} logit(**)={}",
        engine.logits()[19],
        engine.logits()[332]
    );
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
        let mut tiles = tokens.chunks(PREFILL_TILE).peekable();
        while let Some(tile) = tiles.next() {
            if let Err(e) = self.advance(tile, tiles.peek().is_none()) {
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

#[cfg(test)]
#[test]
#[ignore = "requires GB10 and pinned RadixArk weights"]
fn tiled_prefill_preserves_tokenwise_logits_and_next_state() {
    let d = std::env::var("BARE_QWEN4_DIR").unwrap();
    let mut engine = Qwen4Engine::load(
        Path::new(&d),
        &MemoryGuard::new(Default::default()),
        Some(64),
    )
    .unwrap();
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../tests/fixtures/qwen4/prompts.json")).unwrap();
    let ids: Vec<u32> = serde_json::from_value(fixture[1]["input_ids"].clone()).unwrap();
    for (i, &id) in ids.iter().enumerate() {
        engine.advance(&[id], i + 1 == ids.len()).unwrap();
    }
    let prompt_logits = engine.logits().to_vec();
    engine.advance(&[760], true).unwrap();
    let expected = engine.logits().to_vec();
    engine.reset_caches().unwrap();
    engine.prefill(&ids[..3]).unwrap();
    engine.prefill(&ids[3..]).unwrap();
    assert!(prompt_logits == engine.logits());
    engine.decode_step(760).unwrap();
    assert!(expected == engine.logits());
}
