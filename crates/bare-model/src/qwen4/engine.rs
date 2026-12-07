use std::path::Path;

use super::attention::{Gdn, Qsa, QsaCheckpoint, ReplayLayer};
use super::layers::{hyper_read, inject, moe, moe_batch, ple};
use super::ops::{read_bf16, Ops, ResidualTile, MAX_VERIFY_ROWS, PREFILL_TILE};
use super::{Qwen4Config, Qwen4MemoryPlan, Qwen4Weights};
use crate::BareModelEngine;
use bare_cuda::{CudaContext, CudaDevice};
use bare_runtime::mem_guard::MemoryGuard;

enum Attention {
    Recurrent(Gdn),
    Sparse(Qsa),
}

struct Checkpoint {
    recurrent: Vec<Gdn>,
    sparse: Vec<QsaCheckpoint>,
    ple: Vec<f32>,
    pos: usize,
}

enum OutputRows {
    None,
    Last,
    #[cfg(test)]
    All,
}

const TAP_LAYERS: [usize; 5] = [20, 24, 28, 32, 36];
const TAP_WIDTH: usize = TAP_LAYERS.len() * 2048;

pub struct Qwen4VerifiedBlock {
    /// Number of draft tokens committed after the anchor.
    pub accepted: usize,
    /// Target prediction following the last committed input; not in history.
    pub next_token: u32,
    /// Raw BF16 bits: [anchor + accepted drafts, 5 tap layers, 2048].
    pub taps: Vec<u16>,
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
    ) -> Result<(), String> {
        match self {
            Self::Single { row, .. } => ple(ops, row, history, state),
            Self::Tile(tile) => {
                let mut rows = tile.download()?;
                ple(ops, &mut rows, history, state)?;
                tile.upload(&rows)
            }
        }
    }
}

pub struct Qwen4Engine {
    ops: Ops,
    layers: Vec<Attention>,
    context: usize,
    target_planned_bytes: u64,
    history: Vec<u32>,
    ple_history: Vec<f32>,
    logits: Vec<f32>,
    // Allocated lazily, shared by verification and captured prefill.
    spare_recurrent: Vec<Gdn>,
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
        let target_planned_bytes = weights.bytes + plan.runtime_bytes();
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
            target_planned_bytes,
            history: Vec::new(),
            ple_history: vec![0.; 10 * 8192],
            logits: Vec::new(),
            spare_recurrent: Vec::new(),
            ctx,
        })
    }

    /// Load the draft against the target's already bound archive and context.
    pub fn load_dflash2(
        &self,
        dir: &Path,
        guard: &MemoryGuard,
    ) -> Result<super::dflash2::Qwen4DFlash2, String> {
        let weights = &self.ops.weights.archive;
        // verify_greedy_block keeps a spare matrix and convolution ring per GDN.
        const GDN_SPARE: u64 = (32 * 128 * 128 + 4 * 8192) * 4;
        let allocated = self.spare_recurrent.len() as u64 * GDN_SPARE;
        super::dflash2::Qwen4DFlash2::load_with_target_budget(
            dir,
            weights.get("model.language_model.embed_tokens.weight")?.1,
            weights.get("lm_head.weight")?.1,
            self.context,
            guard,
            self.target_planned_bytes + allocated,
            30 * GDN_SPARE - allocated,
        )
    }

    fn forward_rows(
        &mut self,
        tokens: &[u32],
        taps: Option<&mut [u16]>,
        output: OutputRows,
    ) -> Result<Vec<f32>, String> {
        self.forward_rows_capturing(tokens, taps, output, None)
    }

    fn forward_rows_capturing(
        &mut self,
        tokens: &[u32],
        mut taps: Option<&mut [u16]>,
        output: OutputRows,
        mut captured: Option<&mut Vec<ReplayLayer>>,
    ) -> Result<Vec<f32>, String> {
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
        let trace = cfg!(test) && std::env::var_os("Q4_TRACE").is_some();
        let mut residuals = if trace && tokens.len() == 1 {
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
                residuals.apply_ple(&self.ops, &self.history, &mut self.ple_history)?;
            }
            let attn_prefix = format!("{layer}.attn_hyper_connection");
            let tap_index = TAP_LAYERS.iter().position(|&layer| layer == i);
            if let (Residuals::Tile(tile), Attention::Recurrent(gdn), false) =
                (&mut residuals, &mut *attention, trace)
            {
                if let (Some(taps), Some(index)) = (taps.as_deref_mut(), tap_index) {
                    let rows = tile.read(&attn_prefix)?;
                    save_attention_tap(taps, index, &rows);
                } else {
                    tile.mix_attention(&attn_prefix)?;
                }
                let p = format!("{layer}.linear_attn");
                let mixed = tile.attention_output();
                if captured.is_none()
                    && tokens.len() > MAX_VERIFY_ROWS
                    && super::gdn_libm::matches_host()
                {
                    gdn.forward_compact(&self.ops, &p, tokens.len(), start_pos, mixed)?;
                } else {
                    let projected = self.ops.gdn_projections_device(&p, tokens.len(), mixed)?;
                    gdn.forward_to(
                        &self.ops,
                        &p,
                        projected,
                        start_pos,
                        captured.as_deref_mut(),
                        mixed,
                    )?;
                }
                tile.inject_attention_output()?;
                tile.apply_moe(
                    &format!("{layer}.mlp_hyper_connection"),
                    &format!("{layer}.mlp"),
                )?;
                continue;
            }
            let attention_rows = residuals.read(&self.ops, &attn_prefix)?;
            if let (Some(taps), Some(index)) = (taps.as_deref_mut(), tap_index) {
                save_attention_tap(taps, index, &attention_rows);
            }
            #[cfg(test)]
            for row in &attention_rows {
                dump(i, "mixed", row)?;
            }
            let results = match attention {
                Attention::Recurrent(gdn) => gdn.forward_capturing(
                    &self.ops,
                    &format!("{layer}.linear_attn"),
                    &attention_rows,
                    start_pos,
                    captured.as_deref_mut(),
                )?,
                Attention::Sparse(qsa) => qsa.forward_capturing(
                    &self.ops,
                    &format!("{layer}.self_attn"),
                    &attention_rows,
                    start_pos,
                    captured.as_deref_mut(),
                )?,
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
            let hyper = format!("{layer}.mlp_hyper_connection");
            let prefix = format!("{layer}.mlp");
            if let (Residuals::Tile(tile), false) = (&mut residuals, trace) {
                tile.apply_moe(&hyper, &prefix)?;
                continue;
            }
            let rows = residuals.read(&self.ops, &hyper)?;
            #[cfg(test)]
            for row in &rows {
                dump(i, "ffn_input", row)?;
            }
            let outputs = if rows.len() == 1 {
                moe(&self.ops, &prefix, &rows[0])?
            } else {
                moe_batch(&self.ops, &prefix, &rows)?
            };
            residuals.inject(&outputs)?;
            #[cfg(test)]
            if trace {
                dump(i, "moe", &outputs)?;
                match &residuals {
                    Residuals::Single { row, .. } => dump(i, "residual", row)?,
                    Residuals::Tile(tile) => dump(i, "residual", &tile.download()?)?,
                }
            }
        }
        match (output, residuals) {
            (OutputRows::None, _) => Ok(Vec::new()),
            (_, Residuals::Single { row, .. }) => Ok(row),
            (OutputRows::Last, Residuals::Tile(tile)) => tile.last_row(),
            #[cfg(test)]
            (OutputRows::All, Residuals::Tile(tile)) => tile.download(),
        }
    }

    fn project_logits(&mut self, row: &[f32]) -> Result<(), String> {
        let (mixed, _) = hyper_read(
            &self.ops,
            "model.language_model.hyper_connection_mixer",
            row,
            false,
        )?;
        self.logits = self.ops.linear("lm_head", &mixed)?;
        if !self.logits.iter().all(|l| l.is_finite()) {
            return Err("non-finite Qwen4 logits".into());
        }
        Ok(())
    }

    fn advance(&mut self, tokens: &[u32], need_logits: bool) -> Result<(), String> {
        let output = if need_logits {
            OutputRows::Last
        } else {
            OutputRows::None
        };
        let last = self.forward_rows(tokens, None, output)?;
        if need_logits {
            self.project_logits(&last)?;
        }
        Ok(())
    }

    fn checkpoint(&mut self) -> Result<Checkpoint, String> {
        let mut sparse = Vec::new();
        let mut index = 0;
        for layer in &self.layers {
            match layer {
                Attention::Sparse(qsa) => sparse.push(qsa.checkpoint()),
                Attention::Recurrent(gdn) => {
                    if self.spare_recurrent.len() == index {
                        self.spare_recurrent.push(Gdn::new(&self.ops)?);
                    }
                    self.spare_recurrent[index].copy_state_from(gdn, &self.ops)?;
                    index += 1;
                }
            }
        }
        self.ops.stream.synchronize().map_err(|e| e.to_string())?;
        Ok(Checkpoint {
            recurrent: std::mem::take(&mut self.spare_recurrent),
            sparse,
            ple: self.ple_history.clone(),
            pos: self.pos(),
        })
    }

    /// Keep a pristine copy while replaying. On any failure, swap the original
    /// allocations back into service: abort itself needs no CUDA operations.
    fn rewind(&mut self, saved: &mut Checkpoint, for_replay: bool) -> Result<(), String> {
        self.history.truncate(saved.pos);
        self.ple_history.copy_from_slice(&saved.ple);
        let mut recurrent = saved.recurrent.iter_mut();
        let mut sparse = saved.sparse.iter();
        for layer in &mut self.layers {
            match layer {
                Attention::Recurrent(gdn) => {
                    let original = recurrent.next().unwrap();
                    if for_replay {
                        gdn.copy_state_from(original, &self.ops)?;
                    } else {
                        std::mem::swap(gdn, original);
                    }
                }
                Attention::Sparse(qsa) => qsa.restore(sparse.next().unwrap()),
            }
        }
        Ok(())
    }

    fn transaction<T>(
        &mut self,
        run: impl FnOnce(&mut Self, &mut Checkpoint) -> Result<T, String>,
    ) -> Result<T, String> {
        self.ctx.set_current().map_err(|e| e.to_string())?;
        let mut saved = self.checkpoint()?;
        let original_logits = std::mem::take(&mut self.logits);
        let result = run(self, &mut saved);
        if result.is_err() {
            self.rewind(&mut saved, false)?;
            self.logits = original_logits;
        }
        self.spare_recurrent = saved.recurrent;
        result
    }

    /// Advance the prompt and stream tile-sized, row-major BF16 taps. If the
    /// callback fails, the target rolls back; the caller must discard its taps.
    pub fn prefill_with_taps(
        &mut self,
        tokens: &[u32],
        mut on_tile: impl FnMut(&[u16]) -> Result<(), String>,
    ) -> Result<u32, String> {
        self.validate_input(tokens)?;
        self.transaction(|engine, _| {
            let mut chunks = tokens.chunks(PREFILL_TILE).peekable();
            while let Some(tile) = chunks.next() {
                let mut taps = vec![0; tile.len() * TAP_WIDTH];
                let final_tile = chunks.peek().is_none();
                let output = if final_tile {
                    OutputRows::Last
                } else {
                    OutputRows::None
                };
                let last = engine.forward_rows(tile, Some(&mut taps), output)?;
                if final_tile {
                    engine.project_logits(&last)?;
                }
                on_tile(&taps)?;
            }
            Ok(crate::engine::argmax_f32(&engine.logits) as u32)
        })
    }

    /// Verify [anchor, draft1, ...] in one target tile. Stop before a proposed
    /// EOS or the context limit. A predicted EOS is always returned pending.
    pub fn verify_greedy_block(&mut self, block: &[u32]) -> Result<Qwen4VerifiedBlock, String> {
        if block.is_empty()
            || block.len() > MAX_VERIFY_ROWS
            || self.is_eos(block[0])
            || block.iter().any(|&id| id as usize >= self.vocab_size())
        {
            return Err("invalid Qwen4 speculative block".into());
        }
        let n = block
            .iter()
            .take(self.context - self.pos())
            .take_while(|&&id| !self.is_eos(id))
            .count();
        let block = &block[..n];
        self.validate_input(block)?;
        self.transaction(|engine, saved| {
            let mut taps = vec![0; block.len() * TAP_WIDTH];
            let mut captured = Vec::new();
            // Sliding PLE state has ten rows. Longer blocks keep the baseline replay.
            let capture = block.len() <= engine.ple_history.len() / 8192;
            let (accepted, next_token) = if block.len() == 1 {
                let row = engine.forward_rows(block, Some(&mut taps), OutputRows::Last)?;
                engine.project_logits(&row)?;
                (0, crate::engine::argmax_f32(&engine.logits) as u32)
            } else {
                engine.forward_rows_capturing(
                    block,
                    Some(&mut taps),
                    OutputRows::None,
                    capture.then_some(&mut captured),
                )?;
                let (accepted, next, logits) = engine.ops.verify_head(block)?;
                engine.logits = logits;
                (accepted, next)
            };
            let committed = accepted + 1;
            if committed < block.len() {
                if capture {
                    let final_ple = engine.ple_history.clone();
                    engine.rewind(saved, true)?;
                    for pos in saved.pos..saved.pos + committed {
                        let offset = pos % (final_ple.len() / 8192) * 8192;
                        engine.ple_history[offset..offset + 8192]
                            .copy_from_slice(&final_ple[offset..offset + 8192]);
                    }
                    engine.history.extend_from_slice(&block[..committed]);
                    assert_eq!(captured.len(), engine.layers.len());
                    for (attn, layer) in engine.layers.iter_mut().zip(captured) {
                        match (attn, layer) {
                            (
                                Attention::Recurrent(gdn),
                                ReplayLayer::Gdn {
                                    projected,
                                    prepared,
                                },
                            ) => gdn.replay_prefix(
                                &engine.ops,
                                saved.pos,
                                committed,
                                &projected,
                                &prepared,
                            )?,
                            (Attention::Sparse(qsa), ReplayLayer::Qsa(rows)) => {
                                qsa.restore(&rows[committed - 1])
                            }
                            _ => return Err("replay layer type mismatch".into()),
                        }
                    }
                } else {
                    engine.rewind(saved, true)?;
                    engine.forward_rows(&block[..committed], None, OutputRows::None)?;
                }
                // A replay can finish with an asynchronous final injection.
                engine.ops.stream.synchronize().map_err(|e| e.to_string())?;
                taps.truncate(committed * TAP_WIDTH);
            }
            Ok(Qwen4VerifiedBlock {
                accepted,
                next_token,
                taps,
            })
        })
    }

    fn validate_input(&self, tokens: &[u32]) -> Result<(), String> {
        if tokens.is_empty()
            || tokens.len() > self.context - self.pos()
            || tokens.iter().any(|&id| id as usize >= self.vocab_size())
        {
            return Err("empty, out-of-vocabulary or over-context Qwen4 input".into());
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
        self.validate_input(tokens)?;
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

#[cfg(test)]
#[test]
#[ignore = "requires GB10 and pinned RadixArk weights"]
fn speculative_block_matches_decode_bits_after_reject_accept_and_error() {
    fn state_bits(engine: &Qwen4Engine) -> Vec<u8> {
        engine.ops.stream.synchronize().unwrap();
        let mut out = super::ops::bytes(&engine.ple_history).to_vec();
        for layer in &engine.layers {
            match layer {
                Attention::Sparse(qsa) => qsa.append_state_bits(&mut out, engine.pos()),
                Attention::Recurrent(gdn) => gdn.append_state_bits(&mut out),
            }
        }
        out
    }
    let dir = std::env::var("BARE_QWEN4_DIR").unwrap();
    let prompt = [760, 6511, 314, 9338, 369];
    let mut engine = Qwen4Engine::load(
        Path::new(&dir),
        &MemoryGuard::new(Default::default()),
        Some(prompt.len() + 5),
    )
    .unwrap();
    let mut tokens = vec![engine.prefill(&prompt).unwrap()];
    let mut logits = Vec::new();
    let mut taps = Vec::new();
    let mut states = vec![state_bits(&engine)];
    for i in 0..5 {
        let next = engine
            .prefill_with_taps(&tokens[i..=i], |tile| {
                assert_eq!(tile.len(), 5 * 2048);
                taps.extend_from_slice(tile);
                Ok(())
            })
            .unwrap();
        logits.push(
            engine
                .logits()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
        );
        tokens.push(next);
        states.push(state_bits(&engine));
    }

    for (n, accepted) in [(1, 0), (5, 0), (5, 1), (5, 2), (5, 4)] {
        engine.reset_caches().unwrap();
        assert_eq!(engine.prefill(&prompt).unwrap(), tokens[0]);
        let original_logits = engine
            .logits()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>();
        // A consumer error arrives after the target has updated every layer.
        assert!(engine
            .prefill_with_taps(&tokens[..3], |_| Err("sink failure".into()))
            .is_err());
        assert_eq!(engine.history, prompt);
        assert!(
            state_bits(&engine) == states[0],
            "rollback changed target state"
        );
        assert!(engine
            .logits()
            .iter()
            .map(|x| x.to_bits())
            .eq(original_logits));
        for invalid in [&[][..], &[248044][..], &[tokens[0], 248320][..]] {
            assert!(engine.verify_greedy_block(invalid).is_err());
        }
        let mut block = tokens[..n].to_vec();
        match (n, accepted) {
            (1, _) => (),                // anchor only
            (_, 1) => block[2] = 248046, // EOS stays pending
            (_, 4) => block.push(123),   // outside the context
            _ => block[1 + accepted] = (block[1 + accepted] + 1) % 248320,
        }
        let now = std::time::Instant::now();
        let verified = engine.verify_greedy_block(&block).unwrap();
        eprintln!(
            "{n}-row target block, {accepted} accepted: {:?}",
            now.elapsed()
        );
        assert_eq!(verified.accepted, accepted);
        assert_eq!(verified.next_token, tokens[accepted + 1]);
        assert_eq!(verified.taps, taps[..(accepted + 1) * 5 * 2048]);
        assert_eq!(engine.history[prompt.len()..], tokens[..=accepted]);
        assert!(
            state_bits(&engine) == states[accepted + 1],
            "state after {accepted} accepted"
        );
        assert!(engine
            .logits()
            .iter()
            .map(|x| x.to_bits())
            .eq(logits[accepted].iter().copied()));
        for i in accepted + 1..5 {
            assert_eq!(engine.decode_step(tokens[i]).unwrap(), tokens[i + 1]);
            assert!(engine
                .logits()
                .iter()
                .map(|x| x.to_bits())
                .eq(logits[i].iter().copied()));
        }
        assert!(engine.verify_greedy_block(&[123]).is_err());
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires GB10 and pinned RadixArk weights"]
fn verifier_head_matches_every_logit_bit_and_first_argmax() {
    let dir = std::env::var("BARE_QWEN4_DIR").unwrap();
    let mut engine = Qwen4Engine::load(
        Path::new(&dir),
        &MemoryGuard::new(Default::default()),
        Some(64),
    )
    .unwrap();
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../tests/fixtures/qwen4/prompts.json")).unwrap();
    let ids: Vec<u32> = serde_json::from_value(fixture[1]["input_ids"].clone()).unwrap();
    engine.prefill(&ids[..ids.len() - 8]).unwrap();
    let rows = engine
        .forward_rows(&ids[ids.len() - 8..], None, OutputRows::All)
        .unwrap();
    let oracle: Vec<_> = rows
        .as_chunks::<8192>()
        .0
        .iter()
        .map(|row| {
            engine.project_logits(row).unwrap();
            engine.logits.clone()
        })
        .collect();
    let predictions: Vec<_> = oracle
        .iter()
        .map(|row| crate::engine::argmax_f32(row) as u32)
        .collect();
    for accepted in 0..8 {
        let mut block = vec![ids[ids.len() - 8]];
        block.extend_from_slice(&predictions[..7]);
        if accepted < 7 {
            block[accepted + 1] = (predictions[accepted] + 1) % engine.vocab_size() as u32;
        }
        let (actual, next, logits) = engine.ops.verify_head(&block).unwrap();
        assert_eq!((actual, next), (accepted, predictions[accepted]));
        assert!(
            super::ops::bytes(&logits) == super::ops::bytes(&oracle[accepted]),
            "row {accepted}"
        );
        for n in [2, 5, 8] {
            if accepted != 0 && accepted + 1 != n {
                continue;
            }
            let block = &block[..n];
            let start = std::time::Instant::now();
            for _ in 0..4 {
                for (i, row) in rows.as_chunks::<8192>().0[..n].iter().enumerate() {
                    engine.project_logits(row).unwrap();
                    let id = crate::engine::argmax_f32(&engine.logits) as u32;
                    if block.get(i + 1) != Some(&id) {
                        break;
                    }
                }
            }
            let scalar = start.elapsed() / 4;
            let start = std::time::Instant::now();
            for _ in 0..4 {
                let result = engine.ops.verify_head(block).unwrap();
                assert_eq!(result.0, accepted);
            }
            eprintln!(
                "head {n} rows / {accepted} accepted: scalar {scalar:?}, batched {:?}",
                start.elapsed() / 4
            );
        }
    }
}

fn save_attention_tap(taps: &mut [u16], index: usize, rows: &[Vec<f32>]) {
    for (dst, row) in taps.as_chunks_mut::<TAP_WIDTH>().0.iter_mut().zip(rows) {
        for (dst, value) in dst[index * 2048..][..2048].iter_mut().zip(row) {
            *dst = (value.to_bits() >> 16) as u16;
        }
    }
}
