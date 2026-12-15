use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            seed: None,
            stop: Vec::new(),
        }
    }
}

impl SamplingParams {
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }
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
