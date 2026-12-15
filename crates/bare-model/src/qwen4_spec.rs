//! DFlash2 generation over the target-engine interface.

use std::time::Instant;

use crate::dflash2::DFlash2Engine;
use crate::dspark::DraftLenController;
use crate::engine::{GenOutput, MAX_VERIFY_B};
use crate::lookup::{append_lookup_continuation, SuffixLookup};
use crate::model_engine::SpecTargetEngine;
use crate::sampling::{logits_to_probs, sample_from_probs, sample_residual, Rng, SamplingParams};
use crate::structured::{StructuredEvent, StructuredSampler};

#[derive(Clone, Copy, Debug)]
pub struct SpecOptions {
    pub max_new_tokens: usize,
    pub draft_steps: usize,
}

pub struct DflashOutput {
    pub generation: GenOutput,
    pub steps: usize,
    pub lookup_steps: usize,
    pub accepted: usize,
    pub examined: usize,
}

pub fn generate_dflash2_greedy(
    target: &mut dyn SpecTargetEngine,
    drafter: &mut DFlash2Engine,
    prompt: &[u32],
    options: SpecOptions,
    lookup: Option<&mut SuffixLookup>,
) -> Result<DflashOutput, String> {
    generate_dflash2_stream(target, drafter, prompt, options, lookup, &mut |_| true)
}

pub fn generate_dflash2_stream(
    target: &mut dyn SpecTargetEngine,
    drafter: &mut DFlash2Engine,
    prompt: &[u32],
    options: SpecOptions,
    lookup: Option<&mut SuffixLookup>,
    on_tokens: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<DflashOutput, String> {
    generate(
        target,
        drafter,
        prompt,
        options,
        lookup,
        &mut Policy::new(&SamplingParams::default(), None, on_tokens),
    )
}

pub fn generate_dflash2_sampled_stream(
    target: &mut dyn SpecTargetEngine,
    drafter: &mut DFlash2Engine,
    prompt: &[u32],
    options: SpecOptions,
    sampling: &SamplingParams,
    on_tokens: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<DflashOutput, String> {
    generate_dflash2_sampled_with_lookup(
        target, drafter, prompt, options, sampling, &mut SuffixLookup::new(prompt), on_tokens,
    )
}

/// Reuse the caller's verified history index for fixed proposals.
pub fn generate_dflash2_sampled_with_lookup(
    target: &mut dyn SpecTargetEngine,
    drafter: &mut DFlash2Engine,
    prompt: &[u32],
    options: SpecOptions,
    sampling: &SamplingParams,
    lookup: &mut SuffixLookup,
    on_tokens: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<DflashOutput, String> {
    generate(
        target,
        drafter,
        prompt,
        options,
        Some(lookup),
        &mut Policy::new(sampling, None, on_tokens),
    )
}

pub fn generate_dflash2_structured_stream<'schema>(
    target: &mut dyn SpecTargetEngine,
    drafter: &mut DFlash2Engine,
    prompt: &[u32],
    options: SpecOptions,
    sampling: &SamplingParams,
    sampler: &mut StructuredSampler<'schema>,
    on_event: &mut dyn FnMut(StructuredEvent) -> bool,
) -> Result<DflashOutput, String> {
    generate(
        target,
        drafter,
        prompt,
        options,
        None,
        &mut Policy::new(sampling, Some((sampler, on_event)), &mut |_| true),
    )
}

type StructuredOutput<'a, 'schema> = (
    &'a mut StructuredSampler<'schema>,
    &'a mut dyn FnMut(StructuredEvent) -> bool,
);

struct Policy<'a, 'schema> {
    sampling: &'a SamplingParams,
    rng: Rng,
    structured: Option<StructuredOutput<'a, 'schema>>,
    on_tokens: &'a mut dyn FnMut(&[u32]) -> bool,
}

impl<'a, 'schema> Policy<'a, 'schema> {
    fn new(
        sampling: &'a SamplingParams,
        structured: Option<StructuredOutput<'a, 'schema>>,
        on_tokens: &'a mut dyn FnMut(&[u32]) -> bool,
    ) -> Self {
        Self {
            sampling,
            rng: Rng::from_seed(sampling.seed),
            structured,
            on_tokens,
        }
    }

    fn needs_logits(&self) -> bool {
        self.structured.is_some() || !self.sampling.is_greedy()
    }

    fn select(
        &mut self,
        vocab: usize,
        logits: &[f32],
        greedy: u32,
        proposal: Option<(u32, Option<&[f32]>)>,
    ) -> Result<u32, String> {
        if self.sampling.is_greedy() {
            return match &mut self.structured {
                Some((sampler, _)) if !sampler.allows(greedy) => {
                    sampler.next(logits, vocab, self.sampling)
                }
                _ => Ok(greedy),
            };
        }
        let p = match &mut self.structured {
            Some((sampler, _)) => sampler.probabilities(logits, vocab, self.sampling)?,
            None => logits_to_probs(
                logits,
                vocab,
                self.sampling.temperature,
                self.sampling.top_p,
            ),
        };
        Ok(match proposal {
            Some((candidate, None)) => {
                if candidate as usize >= p.len() {
                    return Err("lookup token outside Qwen4 vocabulary".into());
                }
                crate::sampling::sample_fixed_proposal(&p, candidate, &mut self.rng)
            }
            Some((candidate, Some(q))) => {
                let index = candidate as usize;
                if q[index] > 0.0 && self.rng.next_f32() * q[index] < p[index] {
                    candidate
                } else {
                    sample_residual(&p, q, &mut self.rng)
                }
            }
            None => sample_from_probs(&p, &mut self.rng),
        })
    }

    fn emit(&mut self, token: u32) -> Result<bool, String> {
        if let Some((sampler, event)) = &mut self.structured {
            let delta = sampler.accept(token)?;
            let terminal = matches!(delta, StructuredEvent::End);
            return Ok(event(delta) && !terminal);
        }
        Ok((self.on_tokens)(&[token]))
    }
}

fn prefill(
    target: &mut dyn SpecTargetEngine,
    drafter: &mut DFlash2Engine,
    tokens: &[u32],
) -> Result<u32, String> {
    target.prefill_with_taps(tokens, &mut |target, pos, taps, rows| {
        drafter.commit_context(target, taps, pos, rows)
    })
}

fn draft_length(
    lengths: &DraftLenController,
    model: &str,
    needs_logits: bool,
    accepted: usize,
    examined: usize,
) -> usize {
    let k = lengths.current();
    if !lengths.is_adaptive() || model != "qwen4_moe" {
        return k;
    }
    // Keep the existing low-acceptance fallback for every Qwen4 policy.
    if k <= 4 {
        return 2;
    }
    // With per-token acceptance p, five drafts yield roughly (1 + p^3)
    // times as many tokens as two. On GB10 a five-draft step costs about
    // 20% more. Only shorten greedy, unconstrained steps near break-even.
    // Wait for 16 comparisons and require low acceptance across the request
    // as well as the recent draft window. Successful suffix matches count
    // toward request predictability, but never train the draft window.
    if !needs_logits
        && k == 5
        && examined >= 16
        && accepted * 5 <= examined * 3
        && lengths.rolling_accept().is_some_and(|p| p < 0.70)
    {
        return 2;
    }
    k
}

/// Fill spare verify rows with a suffix-lookup continuation of the drafted chain.
///
/// Returns `(draft, appended)`. When a high-confidence lookup already replaced
/// the drafter, or the draft already fills the verify width, this is a no-op.
/// Otherwise the continuation is aligned to the drafted prefix by
/// [`append_lookup_continuation`] and capped at the target's verify width.
/// Pure host logic: every appended token is later verified by the target.
fn lookup_extend_draft(
    draft: Vec<u32>,
    lookup: Option<&SuffixLookup>,
    max_draft: usize,
    from_lookup: bool,
) -> (Vec<u32>, usize) {
    if from_lookup || draft.len() > max_draft {
        return (draft, 0);
    }
    let Some(index) = lookup else {
        return (draft, 0);
    };
    let Some(continuation) = index.propose(index.proposal_limit(max_draft)) else {
        return (draft, 0);
    };
    let before = draft.len();
    let extended = append_lookup_continuation(&draft, continuation, max_draft + 1);
    let appended = extended.len() - before;
    (extended, appended)
}

/// Lookup continuation that replaces the neural drafter, if any.
///
/// Greedy mode skips DFlash2 only when the match is strictly longer than `k`.
/// A shorter continuation stays on the drafter and is appended into spare
/// verify rows by [`lookup_extend_draft`]. Sampled mode also accepts a fixed
/// proposal of length `k` (exact speculative sampling).
fn lookup_replaces_drafter(
    index: &SuffixLookup,
    lookup_limit: usize,
    k: usize,
    greedy: bool,
) -> Option<&[u32]> {
    if greedy {
        index
            .propose_skip_drafter(lookup_limit)
            .or_else(|| index.propose(lookup_limit))
            .filter(|ids| ids.len() > k)
    } else {
        index
            .propose_skip_drafter(lookup_limit)
            .or_else(|| index.propose(lookup_limit))
            .filter(|ids| ids.len() >= k)
    }
}

/// Host-side, one-step-ahead draft-length selector for ordinary Qwen4 decode.
///
/// The K for the upcoming verify step is chosen from the acceptance history
/// already reported by the fused verify/accept graph. All state is host-side
/// integer/float math, so the decode hot path gains no host-device sync: the
/// acceptance counters are produced by the same single sync that commits the
/// previous step.
#[derive(Debug, Clone)]
struct AdaptiveDraftLen {
    controller: DraftLenController,
    /// Per-step `(accepted, examined)` over the last 8 verify steps, newest last.
    recent: Vec<(usize, usize)>,
}

impl AdaptiveDraftLen {
    const WINDOW: usize = 8;

    fn new(draft_steps: usize) -> Self {
        Self {
            controller: DraftLenController::new(draft_steps),
            recent: Vec::with_capacity(Self::WINDOW),
        }
    }

    #[cfg(test)]
    fn current(&self) -> usize {
        self.controller.current()
    }

    fn possible_ks(&self) -> Vec<usize> {
        self.controller.possible_ks()
    }

    #[cfg(test)]
    fn switches(&self) -> usize {
        self.controller.switches()
    }

    /// Choose the next step's K from the acceptance accumulated so far. This is
    /// a pure host decision; no device query is involved.
    fn decide(&self, model: &str, needs_logits: bool, accepted: usize, examined: usize) -> usize {
        draft_length(&self.controller, model, needs_logits, accepted, examined)
    }

    /// Record the just-completed step, advancing the one-step-ahead history.
    fn observe(&mut self, accepted: usize, examined: usize) {
        if self.controller.is_adaptive() {
            if self.recent.len() == Self::WINDOW {
                self.recent.remove(0);
            }
            self.recent.push((accepted, examined));
        }
        self.controller.observe(accepted, examined);
    }

    /// Mean acceptance over the recent per-step window (host-only telemetry).
    #[cfg(test)]
    fn recent_accept(&self) -> Option<f64> {
        if self.recent.is_empty() {
            return None;
        }
        let (accepted, examined) = self
            .recent
            .iter()
            .fold((0usize, 0usize), |(a, e), &(x, y)| (a + x, e + y));
        (examined > 0).then_some(accepted as f64 / examined as f64)
    }
}

fn generate(
    target: &mut dyn SpecTargetEngine,
    drafter: &mut DFlash2Engine,
    prompt: &[u32],
    options: SpecOptions,
    mut lookup: Option<&mut SuffixLookup>,
    policy: &mut Policy<'_, '_>,
) -> Result<DflashOutput, String> {
    if prompt.is_empty() || prompt.len() > target.max_seq_len() {
        return Err("prompt is empty or exceeds the target context".into());
    }
    let limit = options
        .max_new_tokens
        .min(target.max_seq_len() - prompt.len());
    let mut output = DflashOutput {
        generation: GenOutput {
            token_ids: Vec::new(),
            prefill_ms: 0.0,
            decode_ms: 0.0,
            decode_tok_s: 0.0,
        },
        steps: 0,
        lookup_steps: 0,
        accepted: 0,
        examined: 0,
    };
    if limit == 0 {
        return Ok(output);
    }
    let eos = target.eos_token_ids().to_vec();
    let vocab = target.vocab_size();
    let mut lengths = AdaptiveDraftLen::new(options.draft_steps);
    let prefill_start = Instant::now();
    let reuse = target.prefix_reuse_len(prompt);
    if reuse == 0 {
        target.reset_caches()?;
    }
    let top = prefill(target, drafter, &prompt[reuse..])?;
    let first = if policy.needs_logits() {
        policy.select(vocab, target.logits(), top, None)?
    } else {
        top
    };
    output.generation.prefill_ms = prefill_start.elapsed().as_secs_f64() * 1_000.0;
    output.generation.token_ids.push(first);
    if let Some(lookup) = lookup.as_deref_mut() {
        lookup.set_max_verify_width(MAX_VERIFY_B);
        lookup.push_tokens(&[first]);
    }
    if !policy.emit(first)? || eos.contains(&first) {
        return Ok(output);
    }
    let max_k = lengths
        .possible_ks()
        .into_iter()
        .max()
        .unwrap_or(1)
        .min(drafter.cfg.block_size.saturating_sub(1))
        .max(1);
    if policy.needs_logits() {
        let verify_ms: Vec<usize> = (1..=max_k + 1).collect();
        target.prewarm_verify_graphs(&verify_ms)?;
    } else {
        let accept_ms: Vec<(usize, bool)> = (1..=max_k + 1).map(|m| (m, false)).collect();
        target.prewarm_accept_graphs(&accept_ms)?;
    }
    drafter.prewarm_draft_graphs(target, 1..=max_k)?;
    let decode_start = Instant::now();
    let mut anchor = first;
    let mut keep_going = true;
    while keep_going && output.generation.token_ids.len() < limit {
        let base = target.pos();
        let remaining = limit - output.generation.token_ids.len();
        let max_draft = MAX_VERIFY_B.min(target.max_seq_len() - base).min(remaining) - 1;
        // A2: pick K for this step from the acceptance history seen so far.
        let adapted_k = lengths.decide(
            target.model_type(),
            policy.needs_logits(),
            output.accepted,
            output.examined,
        );
        let k = adapted_k
            .min(drafter.cfg.block_size - 1)
            .min(max_draft);
        // A lookup continuation longer than the neural draft skips DFlash2.
        // Greedy mode requires a strict surplus (`> k`); a shorter match stays
        // on the drafter and is appended into spare verify rows below (A3).
        // Sampled mode also accepts a fixed proposal of length `k`.
        let lookup_proposal = lookup.as_deref().and_then(|index| {
            lookup_replaces_drafter(
                index,
                index.proposal_limit(max_draft),
                k,
                policy.sampling.is_greedy(),
            )
        });
        let from_lookup = lookup_proposal.is_some();
        let (draft, q) = if let Some(ids) = lookup_proposal {
            (
                std::iter::once(anchor).chain(ids.iter().copied()).collect(),
                Vec::new(),
            )
        } else if k == 0 {
            (vec![anchor], Vec::new())
        } else if policy.sampling.is_greedy() {
            (drafter.draft_block(target, anchor, base, k)?, Vec::new())
        } else {
            drafter.draft_block_sampled(
                target,
                anchor,
                base,
                k,
                policy.sampling,
                &mut policy.rng,
            )?
        };

        // A3: fill spare verify rows with a lookup continuation aligned to the
        // drafted prefix. The target verifies every appended row identically,
        // so greedy output is unchanged by construction. Sampled rows without
        // a proposal q fall back to the target's own distribution.
        let (draft, appended) =
            lookup_extend_draft(draft, lookup.as_deref(), max_draft, from_lookup);

        let mut accepted = 0;
        let mut examined = 0;
        let mut emitted = Vec::new();
        if !policy.needs_logits() {
            let out = target.verify_accept_commit(&draft, None, remaining)?;
            for (row, &token) in out.emitted.iter().enumerate() {
                let candidate = draft.get(row + 1).copied();
                let matched = candidate == Some(token);
                examined += usize::from(candidate.is_some());
                accepted += usize::from(matched);
                keep_going = policy.emit(token)? && !eos.contains(&token);
                emitted.push(token);
                if !keep_going {
                    break;
                }
            }
            if out.hit_stop {
                keep_going = false;
            }
            let final_step = !keep_going || output.generation.token_ids.len() + out.emitted.len() >= limit;
            if final_step {
                drafter.commit_context(target, out.taps, base, out.emitted.len())?;
            } else if !out.emitted.is_empty() {
                drafter.enqueue_context(target, out.taps, base, out.emitted.len())?;
            }
        } else {
            let verification = if draft.len() == 1 {
                None
            } else {
                let (greedy, taps) = target.verify_block_argmax(&draft)?;
                if greedy.len() != draft.len() {
                    return Err("target returned the wrong number of verify rows".into());
                }
                let has_rows = target.logits().len() == draft.len() * vocab;
                has_rows.then_some((greedy, taps))
            };
            if let Some((greedy, taps)) = verification {
                let all_logits = target.logits();
                for (row, &top) in greedy.iter().enumerate() {
                    let logits = &all_logits[row * vocab..(row + 1) * vocab];
                    let candidate = draft.get(row + 1).copied();
                    let proposal = if from_lookup {
                        candidate.map(|id| (id, None))
                    } else {
                        candidate.zip(q.get(row).map(|v| Some(v.as_slice())))
                    };
                    let token = policy.select(vocab, logits, top, proposal)?;
                    let matched = candidate == Some(token);
                    examined += usize::from(candidate.is_some());
                    accepted += usize::from(matched);
                    keep_going = policy.emit(token)? && !eos.contains(&token);
                    emitted.push(token);
                    if !keep_going || !matched {
                        break;
                    }
                }
                target.commit_verified(emitted.len())?;
                drafter.commit_context(target, taps, base, emitted.len())?;
            } else {
                // Older targets can provide the committed token's logits without
                // exposing their speculative rows to the model-agnostic driver.
                let top = target.decode_with_taps(anchor, &mut |target, pos, taps, rows| {
                    drafter.commit_context(target, taps, pos, rows)
                })?;
                let token = policy.select(vocab, target.logits(), top, None)?;
                keep_going = policy.emit(token)? && !eos.contains(&token);
                emitted.push(token);
            }
        }
        if let Some(index) = lookup.as_deref_mut() {
            index.push_tokens(&emitted);
            if from_lookup || appended > 0 {
                index.observe(accepted, examined);
            }
        }
        if !from_lookup {
            // The DFlash2 controller only learns from steps where it drafted.
            lengths.observe(accepted, examined);
        }
        output.steps += 1;
        output.lookup_steps += usize::from(from_lookup || appended > 0);
        output.accepted += accepted;
        output.examined += examined;
        anchor = *emitted.last().ok_or("verified step emitted no tokens")?;
        output.generation.token_ids.extend(emitted);
    }
    output.generation.decode_ms = decode_start.elapsed().as_secs_f64() * 1_000.0;
    if output.generation.decode_ms > 0.0 {
        output.generation.decode_tok_s =
            (output.generation.token_ids.len() - 1) as f64 * 1_000.0 / output.generation.decode_ms;
    }
    Ok(output)
}

#[cfg(test)]
mod draft_length_tests {
    use super::*;

    #[test]
    fn only_auto_greedy_qwen4_uses_shorter_drafts() {
        let mut lengths = DraftLenController::new(0);
        for _ in 0..4 {
            lengths.observe(3, 5);
        }
        assert_eq!(lengths.current(), 5);
        assert_eq!(draft_length(&lengths, "qwen4_moe", false, 12, 20), 2);
        assert_eq!(draft_length(&lengths, "qwen4_moe", true, 12, 20), 5);
        assert_eq!(draft_length(&lengths, "other", false, 12, 20), 5);
        // A short dip on an otherwise predictable stream should not cut K.
        assert_eq!(draft_length(&lengths, "qwen4_moe", false, 85, 100), 5);
        assert_eq!(draft_length(&lengths, "qwen4_moe", false, 5, 9), 5);
        for k in 1..=7 {
            let mut fixed = DraftLenController::new(k);
            for _ in 0..8 {
                fixed.observe(0, 1);
            }
            assert_eq!(draft_length(&fixed, "qwen4_moe", false, 0, 8), k);
        }
    }

    #[test]
    fn preserves_warmup_low_acceptance_and_recovery() {
        let mut lengths = DraftLenController::new(0);
        for _ in 0..3 {
            lengths.observe(0, 1);
            assert_eq!(draft_length(&lengths, "qwen4_moe", false, 12, 20), 5);
        }
        lengths.observe(0, 1);
        assert_eq!(draft_length(&lengths, "qwen4_moe", true, 0, 4), 2);
        assert_eq!(draft_length(&lengths, "other", false, 0, 4), 4);
        for _ in 0..8 {
            lengths.observe(3, 4);
        }
        assert_eq!(draft_length(&lengths, "qwen4_moe", false, 12, 20), 5);
        for _ in 0..8 {
            lengths.observe(7, 7);
        }
        assert_eq!(draft_length(&lengths, "qwen4_moe", false, 40, 60), 7);
    }
}

#[cfg(test)]
mod adaptive_draft_len_tests {
    use super::*;

    #[test]
    fn fixed_draft_length_never_transitions() {
        let mut len = AdaptiveDraftLen::new(3);
        assert_eq!(len.current(), 3);
        assert_eq!(len.possible_ks(), vec![3]);
        for _ in 0..8 {
            len.observe(0, 1);
        }
        assert_eq!(len.current(), 3);
        assert_eq!(len.decide("qwen4_moe", false, 0, 8), 3);
        assert_eq!(len.switches(), 0);
        // Fixed mode has no adaptive acceptance window to read.
        assert_eq!(len.recent_accept(), None);
    }

    #[test]
    fn adaptive_draft_length_transitions_one_step_ahead() {
        let mut len = AdaptiveDraftLen::new(0);
        assert_eq!(len.current(), 5);
        assert_eq!(len.possible_ks(), vec![4, 5, 7]);
        assert_eq!(len.recent_accept(), None);

        // Four all-miss steps drop the rolling acceptance below 50%; the K used
        // by the *next* step shortens to 4, and the Qwen4 policy drafts 2.
        for _ in 0..4 {
            len.observe(0, 1);
        }
        assert_eq!(len.current(), 4);
        assert_eq!(len.decide("qwen4_moe", false, 0, 4), 2);
        assert!(len.recent_accept().is_some_and(|p| p < 0.50));

        // Sustained partial acceptance restores K to 5 for the next step.
        for _ in 0..8 {
            len.observe(3, 4);
        }
        assert_eq!(len.current(), 5);
        assert_eq!(len.decide("qwen4_moe", false, 12, 20), 5);

        // Sustained full acceptance grows K to 7 for the next step.
        for _ in 0..8 {
            len.observe(7, 7);
        }
        assert_eq!(len.current(), 7);
        assert_eq!(len.decide("qwen4_moe", false, 40, 60), 7);
        assert!(len.switches() >= 3);
    }

    #[test]
    fn adaptive_window_is_bounded_and_host_only() {
        let mut len = AdaptiveDraftLen::new(0);
        for _ in 0..(AdaptiveDraftLen::WINDOW + 1) {
            len.observe(1, 2);
        }
        assert_eq!(len.recent.len(), AdaptiveDraftLen::WINDOW);
        assert_eq!(len.recent_accept(), Some(0.5));
        // Only greedy, unconstrained Qwen4 steps use the shortened K.
        for _ in 0..4 {
            len.observe(3, 5);
        }
        assert_eq!(len.decide("qwen4_moe", true, 12, 20), 5);
        assert_eq!(len.decide("other", false, 12, 20), 5);
        assert_eq!(len.decide("qwen4_moe", false, 12, 20), 2);
    }
}

#[cfg(test)]
mod lookup_extension_tests {
    use super::*;

    /// History: an anchored 4-token suffix `[10, 11, 12, 50]` whose continuation
    /// is `[1, 2, 3, 4, 20, 21, 22]`, then the suffix again so the live lookup
    /// (after the generated token is pushed) proposes that continuation.
    fn lookup() -> SuffixLookup {
        let history = [10, 11, 12, 50, 1, 2, 3, 4, 20, 21, 22, 10, 11, 12];
        let mut index = SuffixLookup::new(&history);
        index.push_tokens(&[50]);
        assert_eq!(index.propose(7), Some(&[1, 2, 3, 4, 20, 21, 22][..]));
        assert_eq!(index.propose_skip_drafter(7), None);
        index
    }

    #[test]
    fn appends_aligned_continuation_into_spare_verify_rows() {
        let draft = vec![50, 1, 2, 3, 4];
        let (extended, appended) = lookup_extend_draft(draft, Some(&lookup()), 7, false);
        assert_eq!(extended, vec![50, 1, 2, 3, 4, 20, 21, 22]);
        assert_eq!(appended, 3);
        assert!(extended.len() <= MAX_VERIFY_B);
    }

    #[test]
    fn no_append_when_lookup_skips_drafter_or_width_is_full() {
        let full = vec![50, 1, 2, 3, 4, 20, 21, 22];
        // High-confidence skip already replaced the drafter.
        assert_eq!(
            lookup_extend_draft(vec![50, 1], Some(&lookup()), 7, true),
            (vec![50, 1], 0)
        );
        // Draft already fills the verify width, and no lookup at all.
        assert_eq!(
            lookup_extend_draft(full.clone(), Some(&lookup()), 7, false),
            (full.clone(), 0)
        );
        assert_eq!(lookup_extend_draft(full.clone(), None, 7, false), (full, 0));
    }

    #[test]
    fn no_append_when_draft_and_continuation_disagree() {
        // The draft's third token (9) disagrees with the continuation's (3).
        let mismatched = vec![50, 1, 2, 9, 4];
        assert_eq!(
            lookup_extend_draft(mismatched.clone(), Some(&lookup()), 7, false),
            (mismatched, 0)
        );
    }

    #[test]
    fn greedy_skips_drafter_when_propose_exceeds_k_and_extends_at_or_below() {
        let index = lookup();
        let proposal = index.propose(7).expect("4-token suffix continuation");
        assert_eq!(proposal, &[1, 2, 3, 4, 20, 21, 22][..]);
        // This fixture is a short idiom, not a 10-token skip, so the drafter
        // skip has to come from `propose()`.
        assert_eq!(index.propose_skip_drafter(7), None);

        // Longer than k: replace the drafter with the lookup continuation.
        assert!(proposal.len() > 4);
        assert_eq!(lookup_replaces_drafter(&index, 7, 4, true), Some(proposal));
        let replaced: Vec<u32> = std::iter::once(50)
            .chain(proposal.iter().copied())
            .collect();
        // The replacement already fills the proposal, so A3 does not append.
        assert_eq!(
            lookup_extend_draft(replaced.clone(), Some(&index), 7, true),
            (replaced, 0)
        );

        // Not longer than k: keep the drafter. Sampled mode still takes equality.
        assert_eq!(
            lookup_replaces_drafter(&index, 7, proposal.len(), true),
            None
        );
        assert_eq!(
            lookup_replaces_drafter(&index, 7, proposal.len(), false),
            Some(proposal)
        );
        // With the drafter kept, A3 appends the continuation past an agreeing
        // prefix when spare verify rows remain.
        let (extended, appended) =
            lookup_extend_draft(vec![50, 1, 2, 3, 4], Some(&index), 7, false);
        assert_eq!(extended, vec![50, 1, 2, 3, 4, 20, 21, 22]);
        assert_eq!(appended, 3);
    }

    #[test]
    fn append_is_capped_by_the_remaining_verify_rows() {
        // max_draft = 5 leaves a single spare row (6 rows including anchor), so
        // only the first aligned tail token is appended, never the whole tail.
        let draft = vec![50, 1, 2, 3, 4];
        assert_eq!(
            lookup_extend_draft(draft, Some(&lookup()), 5, false),
            (vec![50, 1, 2, 3, 4, 20], 1)
        );
    }
}
