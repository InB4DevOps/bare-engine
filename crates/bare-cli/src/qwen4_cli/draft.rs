use std::path::PathBuf;
use std::time::Instant;

use bare_model::engine::GenOutput;
use bare_model::qwen4::{
    dflash2::{Qwen4DFlash2, TAP_WIDTH},
    Qwen4Engine,
};
use bare_model::{BareModelEngine, DRAFT_STEPS_AUTO};
use bare_runtime::mem_guard::MemoryGuard;

use crate::DrafterChoice;

pub(crate) struct DraftOptions {
    dir: PathBuf,
    steps: usize,
}

impl DraftOptions {
    pub(crate) fn resolve(
        enabled: bool,
        choice: &DrafterChoice,
        steps: usize,
    ) -> Result<Option<Self>, String> {
        if !enabled {
            return Ok(None);
        }
        let explicit = match choice {
            DrafterChoice::Auto => None,
            DrafterChoice::Dflash2(path) => path.clone(),
            DrafterChoice::Dspark => {
                return Err("DSpark is not compatible with Qwen4; use DFlash2".into())
            }
        };
        let dir = explicit.or_else(|| std::env::var_os("BARE_QWEN4_DFLASH2_DIR").map(PathBuf::from))
            .ok_or("Qwen4 DFlash2 checkpoint not specified; set BARE_QWEN4_DFLASH2_DIR or pass --drafter <directory>")?;
        let dir = crate::resolve_dflash2_dir(Some(&dir))?;
        Ok(Some(Self { dir, steps }))
    }

    pub(super) fn load(self, target: &Qwen4Engine, guard: &MemoryGuard) -> Result<Draft, String> {
        Ok(Draft {
            model: target.load_dflash2(&self.dir, guard)?,
            steps: self.steps,
            stats: DraftStats::default(),
        })
    }
}

pub(super) struct Draft {
    model: Qwen4DFlash2,
    steps: usize,
    pub(super) stats: DraftStats,
}

#[derive(Default)]
pub(super) struct DraftStats {
    pub(super) blocks: usize,
    pub(super) proposed: usize,
    pub(super) accepted: usize,
}

impl DraftStats {
    pub(super) fn record(&self, stats: &mut bare_server::GenerateStats) {
        stats.accept_rate_pct =
            (self.proposed != 0).then(|| self.accepted as f64 * 100.0 / self.proposed as f64);
        stats.mean_k = (self.blocks != 0).then(|| self.proposed as f64 / self.blocks as f64);
    }
}

impl Draft {
    /// Only target-verified tokens are emitted. `pending` has been emitted but
    /// not yet fed; the draft cache contains exactly the committed target rows.
    pub(super) fn generate(
        &mut self,
        target: &mut Qwen4Engine,
        prompt: &[u32],
        limit: usize,
        emit: &mut dyn FnMut(&[u32]) -> bool,
    ) -> Result<GenOutput, String> {
        let start = Instant::now();
        let mut skip_rows = self.model.reset_for_prompt(prompt.len())?;
        let mut pending = target.prefill_with_taps(prompt, |tile| {
            let skip = skip_rows.min(tile.len() / TAP_WIDTH);
            skip_rows -= skip;
            let visible = &tile[skip * TAP_WIDTH..];
            if visible.is_empty() {
                Ok(())
            } else {
                self.model.append_bf16(visible)
            }
        })?;
        let prefill_ms = start.elapsed().as_secs_f64() * 1000.;
        let decode_start = Instant::now();
        let mut ids = Vec::with_capacity(limit);
        let mut depth = if self.steps == DRAFT_STEPS_AUTO {
            3
        } else {
            self.steps
        };
        'generate: while ids.len() < limit {
            ids.push(pending);
            if !emit(&[pending]) || target.is_eos(pending) {
                break;
            }
            let remaining = (limit - ids.len()).min(target.max_seq_len() - target.pos());
            if remaining == 0 {
                break;
            }
            if remaining == 1 {
                pending = target.decode_step(pending)?;
                continue;
            }
            let mut block = [0; 8];
            block[0] = pending;
            let k = depth.min(remaining - 1);
            block[1..=k].copy_from_slice(&self.model.propose(pending)?[..k]);
            let verified = target.verify_greedy_block(&block[..=k])?;
            self.stats.blocks += 1;
            self.stats.proposed += k;
            self.stats.accepted += verified.accepted;
            for &id in &block[1..1 + verified.accepted] {
                ids.push(id);
                if !emit(&[id]) {
                    break 'generate;
                }
            }
            self.model.append_bf16(&verified.taps)?;
            pending = verified.next_token;
            if self.steps == DRAFT_STEPS_AUTO {
                depth = (verified.accepted + 2).clamp(1, 7);
            }
        }
        let elapsed = decode_start.elapsed().as_secs_f64();
        let decode_tok_s = if elapsed > 0. {
            ids.len().saturating_sub(1) as f64 / elapsed
        } else {
            0.
        };
        Ok(GenOutput {
            token_ids: ids,
            prefill_ms,
            decode_ms: elapsed * 1000.,
            decode_tok_s,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verification_counts_report_per_request_acceptance_and_depth() {
        let mut measured = bare_server::GenerateStats::default();
        let mut counts = DraftStats {
            blocks: 2,
            proposed: 10,
            accepted: 7,
        };
        counts.record(&mut measured);
        assert_eq!(measured.accept_rate_pct, Some(70.0));
        assert_eq!(measured.mean_k, Some(5.0));
        counts = DraftStats::default();
        let mut no_blocks = bare_server::GenerateStats::default();
        counts.record(&mut no_blocks);
        assert_eq!(no_blocks.accept_rate_pct, None);
        assert_eq!(no_blocks.mean_k, None);
    }

    #[test]
    fn qwen4_rejects_an_explicit_dspark_drafter() {
        assert!(DraftOptions::resolve(true, &DrafterChoice::Dspark, 3).is_err());
        assert!(DraftOptions::resolve(false, &DrafterChoice::Auto, 3)
            .unwrap()
            .is_none());
    }

    #[test]
    #[ignore = "requires BARE_QWEN4_DFLASH2_DIR"]
    fn spec_flag_selects_the_configured_qwen4_drafter() {
        let expected = PathBuf::from(std::env::var_os("BARE_QWEN4_DFLASH2_DIR").unwrap());
        let opts = DraftOptions::resolve(true, &crate::EngineOptions::default().drafter_choice, 4)
            .unwrap()
            .unwrap();
        assert_eq!(opts.dir, expected);
        assert_eq!(opts.steps, 4);
    }
}
