use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    /// Keep only the `top_k` most likely tokens before `top_p`; `0` disables it.
    pub top_k: usize,
    /// Subtracted from the logit of every token already generated (OpenAI / vLLM semantics).
    pub presence_penalty: f32,
    /// Divides positive and multiplies negative logits of every token already seen in the
    /// prompt or the output (HF / vLLM semantics); `1.0` disables it.
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: None,
            stop: Vec::new(),
        }
    }
}

impl SamplingParams {
    /// True only for the plain argmax fast path: temperature zero and no penalty that could
    /// move the argmax. `top_k` never changes the argmax, so it keeps the fast path.
    /// Penalized greedy decoding reports `false` and goes through the logits path, where
    /// [`SamplingParams::probs`] returns a one-hot distribution on the penalized argmax.
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 && !self.has_penalties()
    }

    /// Whether repetition or presence penalties are active.
    pub fn has_penalties(&self) -> bool {
        self.presence_penalty != 0.0 || self.repetition_penalty != 1.0
    }

    /// Whether any logit processing beyond temperature / `top_p` is requested.
    pub fn has_logit_processing(&self) -> bool {
        self.top_k > 0 || self.has_penalties()
    }

    /// Token history used by penalties; empty and free when penalties are off.
    pub fn history(&self, context: &[u32]) -> TokenHistory {
        TokenHistory::new(self.has_penalties(), context)
    }

    /// The target distribution after penalties, `top_k`, temperature and `top_p`.
    /// `pending` are tokens appended after `history` (e.g. accepted draft tokens in a
    /// speculative verify block) and count as generated output. With default penalties and
    /// `top_k` this is bit-identical to [`logits_to_probs`]. At temperature zero it is a
    /// one-hot distribution on [`penalized_argmax`].
    pub fn probs(&self, logits: &[f32], unpadded_vocab: usize, history: &TokenHistory, pending: &[u32]) -> Vec<f32> {
        let n = unpadded_vocab.min(logits.len());
        if self.temperature <= 0.0 {
            let mut probs = vec![0.0f32; n];
            if n > 0 {
                probs[penalized_argmax(logits, n, self, history, pending) as usize] = 1.0;
            }
            return probs;
        }
        if !self.has_logit_processing() {
            return logits_to_probs(logits, n, self.temperature, self.top_p);
        }
        let mut buf = logits[..n].to_vec();
        if self.has_penalties() {
            apply_penalties(&mut buf, history, pending, self.presence_penalty, self.repetition_penalty);
        }
        apply_top_k(&mut buf, self.top_k);
        logits_to_probs(&buf, n, self.temperature, self.top_p)
    }

    /// Samples the next token with [`SamplingParams::probs`].
    pub fn sample(&self, logits: &[f32], unpadded_vocab: usize, history: &TokenHistory, rng: &mut Rng) -> u32 {
        sample_from_probs(&self.probs(logits, unpadded_vocab, history, &[]), rng)
    }
}

/// Tokens seen so far, for repetition (prompt + output) and presence (output) penalties.
/// Disabled histories ignore every push so default sampling does no extra work.
#[derive(Debug, Clone, Default)]
pub struct TokenHistory {
    enabled: bool,
    /// token -> whether it appeared in the generated output.
    seen: HashMap<u32, bool>,
}

impl TokenHistory {
    pub fn new(enabled: bool, prompt: &[u32]) -> Self {
        let mut h = Self { enabled, seen: HashMap::new() };
        if enabled {
            for &t in prompt {
                h.seen.entry(t).or_insert(false);
            }
        }
        h
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Records one generated token.
    pub fn push(&mut self, token: u32) {
        if self.enabled {
            self.seen.insert(token, true);
        }
    }

    pub fn extend(&mut self, tokens: &[u32]) {
        for &t in tokens {
            self.push(t);
        }
    }
}

/// Applies the repetition penalty to every token in `history` / `pending` (positive logits
/// divided, negative multiplied) and then subtracts `presence` from every generated token.
pub fn apply_penalties(logits: &mut [f32], history: &TokenHistory, pending: &[u32], presence: f32, repetition: f32) {
    let n = logits.len();
    let rep = |v: f32| if v > 0.0 { v / repetition } else { v * repetition };
    let use_rep = repetition != 1.0;
    for (&t, &in_output) in &history.seen {
        let t = t as usize;
        if t >= n {
            continue;
        }
        let mut v = logits[t];
        if use_rep {
            v = rep(v);
        }
        if in_output {
            v -= presence;
        }
        logits[t] = v;
    }
    for (i, &t) in pending.iter().enumerate() {
        if (t as usize) >= n || pending[..i].contains(&t) {
            continue;
        }
        let v = &mut logits[t as usize];
        match history.seen.get(&t) {
            Some(true) => {}
            Some(false) => *v -= presence,
            None => {
                if use_rep {
                    *v = rep(*v);
                }
                *v -= presence;
            }
        }
    }
}

/// Masks every logit below the `k`-th largest to `-inf`; `k == 0` or `k >= len` is a no-op.
pub fn apply_top_k(logits: &mut [f32], k: usize) {
    if k == 0 || k >= logits.len() {
        return;
    }
    let mut sorted: Vec<f32> = logits.iter().map(|&v| if v.is_nan() { f32::NEG_INFINITY } else { v }).collect();
    let (_, kth, _) = sorted.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
    let threshold = *kth;
    // Keep exactly k: everything strictly above the threshold, then ties in index order.
    let above = logits.iter().filter(|&&v| v > threshold).count();
    let mut ties_left = k - above;
    for v in logits.iter_mut() {
        if *v > threshold {
            continue;
        }
        if *v == threshold && ties_left > 0 {
            ties_left -= 1;
        } else {
            *v = f32::NEG_INFINITY;
        }
    }
}

/// Argmax over `logits[..unpadded_vocab]` after repetition / presence penalties.
/// First index wins ties, like the plain greedy argmax.
pub fn penalized_argmax(logits: &[f32], unpadded_vocab: usize, params: &SamplingParams, history: &TokenHistory, pending: &[u32]) -> u32 {
    let n = unpadded_vocab.min(logits.len());
    let argmax = |l: &[f32]| {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in l.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i as u32
    };
    if !params.has_penalties() {
        return argmax(&logits[..n]);
    }
    let mut buf = logits[..n].to_vec();
    apply_penalties(&mut buf, history, pending, params.presence_penalty, params.repetition_penalty);
    argmax(&buf)
}

/// Fast zero-dependency SplitMix64 PRNG.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn from_seed(seed: Option<u64>) -> Self {
        let s = seed.unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x9e37_79b9_7f4a_7c15)
        });
        Self {
            state: if s == 0 { 0x9e37_79b9_7f4a_7c15 } else { s },
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform f32 in [0.0, 1.0).
    pub fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) * (1.0 / ((1u32 << 24) as f32))
    }
}

/// Converts raw logits `[0..unpadded_vocab]` into a normalized probability distribution
/// using temperature scaling and optional nucleus (`top_p`) filtering.
pub fn logits_to_probs(logits: &[f32], unpadded_vocab: usize, temperature: f32, top_p: f32) -> Vec<f32> {
    let n = unpadded_vocab.min(logits.len());
    let mut probs = vec![0.0f32; n];
    if n == 0 {
        return probs;
    }

    let temp = temperature.max(1e-6);
    let inv_t = 1.0f32 / temp;
    let mut max_v = f32::NEG_INFINITY;
    for &v in &logits[..n] {
        if v.is_finite() && v > max_v {
            max_v = v;
        }
    }

    let mut sum = 0.0f64;
    for i in 0..n {
        let v = logits[i];
        if v.is_finite() {
            let e = ((v - max_v) * inv_t).exp();
            probs[i] = e;
            sum += e as f64;
        }
    }
    if sum <= 0.0 {
        probs[0] = 1.0;
        return probs;
    }
    let inv_sum = (1.0 / sum) as f32;
    for p in &mut probs {
        *p *= inv_sum;
    }

    // top_p <= 0 keeps only the most likely token (nearly greedy), never the whole vocabulary.
    if top_p < 1.0 {
        let mut candidates: Vec<(usize, f32)> = probs
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| if p > 1e-7 { Some((i, p)) } else { None })
            .collect();
        if candidates.is_empty() {
            let mut best_i = 0usize;
            let mut best_p = -1.0f32;
            for (i, &p) in probs.iter().enumerate() {
                if p > best_p {
                    best_p = p;
                    best_i = i;
                }
            }
            probs.fill(0.0);
            probs[best_i] = 1.0;
            return probs;
        }
        candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for (idx, &(_, p)) in candidates.iter().enumerate() {
            cum += p;
            keep = idx + 1;
            if cum >= top_p {
                break;
            }
        }
        probs.fill(0.0);
        let kept_sum: f32 = candidates[..keep].iter().map(|&(_, p)| p).sum();
        let norm = if kept_sum > 0.0 { 1.0 / kept_sum } else { 1.0 };
        for &(tok, p) in &candidates[..keep] {
            probs[tok] = p * norm;
        }
    }

    probs
}

pub fn sample_from_probs(probs: &[f32], rng: &mut Rng) -> u32 {
    let u = rng.next_f32();
    let mut cum = 0.0f32;
    let mut last_nonzero = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = i;
            cum += p;
            if u < cum {
                return i as u32;
            }
        }
    }
    last_nonzero as u32
}

/// Samples from `norm(max(0, p - q))` for lossless speculative rejection sampling.
pub fn sample_residual(p: &[f32], q: &[f32], rng: &mut Rng) -> u32 {
    let n = p.len().min(q.len());
    let mut sum = 0.0f64;
    for i in 0..n {
        let diff = p[i] - q[i];
        if diff > 0.0 {
            sum += diff as f64;
        }
    }
    if sum <= 1e-12 {
        return sample_from_probs(p, rng);
    }
    let target = (rng.next_f32() as f64) * sum;
    let mut cum = 0.0f64;
    let mut last_pos = 0usize;
    for i in 0..n {
        let diff = p[i] - q[i];
        if diff > 0.0 {
            last_pos = i;
            cum += diff as f64;
            if target < cum {
                return i as u32;
            }
        }
    }
    last_pos as u32
}

/// Checks if `text` ends with any configured stop sequence; returns the byte index to truncate at.
pub fn find_stop_suffix(text: &str, stops: &[String]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for s in stops {
        if !s.is_empty() && text.ends_with(s.as_str()) {
            let cut = text.len() - s.len();
            best = Some(match best {
                Some(prev) => prev.min(cut),
                None => cut,
            });
        }
    }
    best
}

/// A suffix copy has q = delta(candidate). Accept with probability p[candidate].
/// On rejection the normalized positive part of p-q is p conditioned on
/// excluding candidate. Thus each other i has mass (1-p[c]) p[i]/(1-p[c]).
/// Normalize in f64 since the stored f32 probabilities need not sum to one.
pub fn sample_fixed_proposal(p: &[f32], candidate: u32, rng: &mut Rng) -> u32 {
    let c = candidate as usize;
    let mass = f64::from(p[c]);
    let rest: f64 = p.iter().enumerate().filter(|&(i, _)| i != c)
        .map(|(_, &v)| f64::from(v)).sum();
    if rest == 0.0 || f64::from(rng.next_f32()) * (mass + rest) < mass {
        return candidate;
    }
    let mut u = f64::from(rng.next_f32()) * rest;
    for (i, &prob) in p.iter().enumerate() {
        if i != c {
            u -= f64::from(prob);
            if u < 0.0 {
                return i as u32;
            }
        }
    }
    unreachable!("positive residual mass")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_p_truncation_and_renormalization() {
        let logits = [3.0f32, 2.0, 1.0, -5.0];
        let p = logits_to_probs(&logits, 4, 1.0, 0.85);
        assert!(p[0] > 0.0 && p[1] > 0.0);
        assert_eq!(p[3], 0.0);
        let sum: f32 = p.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");
    }

    #[test]
    fn top_p_zero_keeps_only_the_most_likely_token() {
        let logits = [1.0f32, 3.0, 2.0, 0.5];
        for top_p in [0.0f32, -1.0] {
            assert_eq!(logits_to_probs(&logits, 4, 0.7, top_p), [0.0, 1.0, 0.0, 0.0], "top_p={top_p}");
        }
        let full = logits_to_probs(&logits, 4, 0.7, 1.0);
        assert!(full.iter().all(|&p| p > 0.0));
    }

    fn penalized(top_k: usize, presence: f32, repetition: f32, temperature: f32) -> SamplingParams {
        SamplingParams { temperature, top_k, presence_penalty: presence, repetition_penalty: repetition, ..Default::default() }
    }

    #[test]
    fn defaults_keep_the_greedy_fast_path_and_bit_identical_probs() {
        let d = SamplingParams::default();
        assert!(d.is_greedy());
        assert!(!d.has_penalties() && !d.has_logit_processing());
        assert!(!d.history(&[1, 2, 3]).is_enabled());
        // top_k alone never moves the argmax, so greedy stays on the fast path.
        assert!(penalized(5, 0.0, 1.0, 0.0).is_greedy());
        assert!(!penalized(0, 0.5, 1.0, 0.0).is_greedy());
        assert!(!penalized(0, 0.0, 1.2, 0.0).is_greedy());

        let logits = [0.3f32, -1.7, 2.25, 0.0, 1.5, -0.25, 3.0, f32::NEG_INFINITY];
        for (t, p) in [(0.7f32, 1.0f32), (1.0, 0.9), (1.3, 0.5)] {
            let sp = SamplingParams { temperature: t, top_p: p, ..Default::default() };
            let history = sp.history(&[2, 6]);
            let new = sp.probs(&logits, 7, &history, &[4]);
            let old = logits_to_probs(&logits, 7, t, p);
            assert_eq!(new.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                old.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            let (mut a, mut b) = (Rng::from_seed(Some(9)), Rng::from_seed(Some(9)));
            for _ in 0..32 {
                assert_eq!(sp.sample(&logits, 7, &history, &mut a), sample_from_probs(&old, &mut b));
            }
        }
        // Default penalties: penalized argmax is the plain argmax.
        let h = TokenHistory::new(true, &[6]);
        assert_eq!(penalized_argmax(&logits, 7, &SamplingParams::default(), &h, &[6]), 6);
    }

    #[test]
    fn top_k_masks_all_but_the_k_largest() {
        let mut l = [1.0f32, 5.0, 3.0, 4.0, 2.0];
        apply_top_k(&mut l, 2);
        assert_eq!(l, [f32::NEG_INFINITY, 5.0, f32::NEG_INFINITY, 4.0, f32::NEG_INFINITY]);
        // Ties keep exactly k, earliest index first.
        let mut t = [2.0f32, 3.0, 2.0, 2.0];
        apply_top_k(&mut t, 2);
        assert_eq!(t, [2.0, 3.0, f32::NEG_INFINITY, f32::NEG_INFINITY]);
        let mut unchanged = [1.0f32, 2.0];
        apply_top_k(&mut unchanged, 0);
        apply_top_k(&mut unchanged, 9);
        assert_eq!(unchanged, [1.0, 2.0]);

        let sp = penalized(2, 0.0, 1.0, 1.0);
        let p = sp.probs(&[1.0, 5.0, 3.0, 4.0, 2.0], 5, &TokenHistory::default(), &[]);
        assert_eq!((p[0], p[2], p[4]), (0.0, 0.0, 0.0));
        assert!((p[1] + p[3] - 1.0).abs() < 1e-6 && p[1] > p[3]);
        // top_k applies before top_p: k = 3 then nucleus 0.5 keeps only the top token.
        let sp = SamplingParams { top_p: 0.5, ..penalized(3, 0.0, 1.0, 1.0) };
        assert_eq!(sp.probs(&[1.0, 5.0, 3.0, 4.0, 2.0], 5, &TokenHistory::default(), &[]), [0.0, 1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn repetition_penalty_divides_positive_and_multiplies_negative_logits() {
        let mut l = [2.0f32, -2.0, 4.0, -1.0, 0.5];
        let h = TokenHistory::new(true, &[0, 1, 0]); // prompt tokens count too
        apply_penalties(&mut l, &h, &[3, 3], 0.0, 2.0);
        assert_eq!(l, [1.0, -4.0, 4.0, -2.0, 0.5]);
        // Disabled histories are inert.
        let mut l = [2.0f32, -2.0];
        apply_penalties(&mut l, &TokenHistory::new(false, &[0, 1]), &[], 0.5, 2.0);
        assert_eq!(l, [2.0, -2.0]);
    }

    #[test]
    fn presence_penalty_applies_once_to_generated_tokens_only() {
        let mut l = [2.0f32, 2.0, 2.0, 2.0];
        let mut h = TokenHistory::new(true, &[0]); // prompt-only: no presence penalty
        h.push(1);
        h.push(1); // counted once
        apply_penalties(&mut l, &h, &[2, 2, 0], 0.5, 1.0);
        assert_eq!(l, [1.5, 1.5, 1.5, 2.0]);
        // Repetition then presence, each token once even when pending repeats history.
        let mut l = [2.0f32, 2.0, 2.0];
        apply_penalties(&mut l, &h, &[1, 2], 1.0, 2.0);
        assert_eq!(l, [1.0, 0.0, 0.0]);
        let mut l = [1.0f32, 1.0];
        apply_penalties(&mut l, &TokenHistory::new(true, &[]), &[1], -1.0, 1.0);
        assert_eq!(l, [1.0, 2.0]);
    }

    #[test]
    fn penalized_greedy_applies_penalties_before_argmax() {
        let logits = [1.0f32, 3.0, 2.5, -1.0];
        let mut h = TokenHistory::new(true, &[]);
        let presence = penalized(0, 1.0, 1.0, 0.0);
        assert_eq!(penalized_argmax(&logits, 4, &presence, &h, &[]), 1);
        h.push(1);
        assert_eq!(penalized_argmax(&logits, 4, &presence, &h, &[]), 2);
        assert_eq!(penalized_argmax(&logits, 4, &presence, &h, &[2]), 1);
        let rep = penalized(0, 0.0, 1.5, 0.0);
        assert_eq!(penalized_argmax(&logits, 4, &rep, &TokenHistory::new(true, &[1]), &[]), 2);
        // Temperature 0 with penalties: one-hot on the penalized argmax, so any proposal
        // verification (fixed, residual or direct) deterministically yields it.
        let p = presence.probs(&logits, 4, &h, &[]);
        assert_eq!(p, [0.0, 0.0, 1.0, 0.0]);
        let mut rng = Rng::from_seed(Some(3));
        for _ in 0..16 {
            assert_eq!(sample_from_probs(&p, &mut rng), 2);
            assert_eq!(sample_fixed_proposal(&p, 1, &mut rng), 2);
            assert_eq!(sample_fixed_proposal(&p, 2, &mut rng), 2);
            assert_eq!(sample_residual(&p, &[0.0, 1.0, 0.0, 0.0], &mut rng), 2);
        }
        // Only the first `unpadded_vocab` logits are eligible.
        assert_eq!(penalized_argmax(&[0.0, 1.0, 9.0], 2, &rep, &TokenHistory::default(), &[]), 1);
    }

    #[test]
    fn penalized_sampling_shifts_mass_away_from_repeats() {
        let logits = [2.0f32, 2.0];
        let sp = penalized(0, 0.0, 2.0, 1.0);
        let mut h = sp.history(&[]);
        h.push(0);
        let p = sp.probs(&logits, 2, &h, &[]);
        assert!((p[0] - 1.0 / (1.0 + 1f32.exp())).abs() < 1e-6, "{p:?}");
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn residual_sampling_exact_target_distribution() {
        let p = [0.5f32, 0.25, 0.15, 0.10];
        let q = [0.2f32, 0.50, 0.20, 0.10];
        let mut counts = [0usize; 4];
        let mut rng = Rng::from_seed(Some(42));
        let trials = 100_000usize;
        for _ in 0..trials {
            let x = sample_from_probs(&q, &mut rng) as usize;
            let u = rng.next_f32();
            let chosen = if u * q[x] <= p[x] {
                x
            } else {
                sample_residual(&p, &q, &mut rng) as usize
            };
            counts[chosen] += 1;
        }
        for i in 0..4 {
            let emp = counts[i] as f32 / trials as f32;
            assert!(
                (emp - p[i]).abs() < 0.01,
                "bin {i}: expected {}, got {emp}",
                p[i]
            );
        }
    }
}
