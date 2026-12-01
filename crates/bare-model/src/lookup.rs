//! CPU-only speculative proposals from earlier tokens in the same request.

use std::collections::HashMap;

#[derive(Default)]
struct Occurrences {
    recent: Option<usize>,
    previous: Option<usize>,
}

impl Occurrences {
    fn record(&mut self, following: usize) {
        self.previous = self.recent.replace(following);
    }
}

/// Incremental 3-, 4-, 5-, and 10-token suffix index. Positions identify the first
/// continuation token in already verified request history.
pub struct SuffixLookup {
    tokens: Vec<u32>,
    occurrences: [HashMap<[u32; 10], Occurrences>; 4],
    retry_at: usize,
    misses: u32,
}

impl SuffixLookup {
    pub fn new(prompt: &[u32]) -> Self {
        let mut lookup = Self {
            tokens: Vec::with_capacity(prompt.len()),
            occurrences: std::array::from_fn(|_| HashMap::new()),
            retry_at: 0,
            misses: 0,
        };
        lookup.push_tokens(prompt);
        lookup
    }

    fn key(tokens: &[u32], length: usize) -> [u32; 10] {
        let mut key = [0; 10];
        key[..length].copy_from_slice(&tokens[tokens.len() - length..]);
        key
    }

    fn slot_lens() -> [usize; 4] {
        [3, 4, 5, 10]
    }

    /// Append only target-verified tokens. Each new token makes the preceding
    /// suffix eligible as a source, so the current suffix never matches itself.
    pub fn push_tokens(&mut self, tokens: &[u32]) {
        for &token in tokens {
            let index = self.tokens.len();
            for (slot, len) in Self::slot_lens().into_iter().enumerate() {
                if len <= index {
                    self.occurrences[slot]
                        .entry(Self::key(&self.tokens, len))
                        .or_default()
                        .record(index);
                }
            }
            self.tokens.push(token);
        }
    }

    /// Returns a borrowed continuation without an allocation or a history scan.
    pub fn propose(&self, limit: usize) -> Option<&[u32]> {
        let end = self.tokens.len();
        if end < self.retry_at || limit == 0 {
            return None;
        }
        let &anchor = self.tokens.last()?;
        for len in (3..=5.min(end)).rev() {
            let suffix = &self.tokens[end - len..];
            if suffix.iter().all(|&t| t == anchor) {
                continue;
            }
            let Some(entry) = self.occurrences[len - 3].get(&Self::key(&self.tokens, len)) else {
                continue;
            };
            if len == 3 {
                // Three tokens need corroboration. Draft only the agreeing
                // portion of the two most recent occurrences.
                if let (Some(recent), Some(previous)) = (entry.recent, entry.previous) {
                    let tail = &self.tokens[recent..];
                    let agreement = tail
                        .iter()
                        .zip(&self.tokens[previous..])
                        .take(limit)
                        .take_while(|(a, b)| a == b)
                        .count();
                    if agreement >= 2 && tail[..agreement].iter().any(|&t| t != anchor) {
                        return Some(&tail[..agreement]);
                    }
                }
            } else {
                for start in [entry.recent, entry.previous].into_iter().flatten() {
                    let continuation = &self.tokens[start..end.min(start.saturating_add(limit))];
                    if !continuation.is_empty() && continuation.iter().any(|&t| t != anchor) {
                        return Some(continuation);
                    }
                }
            }
        }
        None
    }

    /// High-confidence proposal worthy of skipping a fast neural GPU drafter (DFlash2):
    /// requires a 10-token verbatim suffix match with at least 6 continuation tokens
    /// (or `limit` if smaller), eliminating short-idiom false positives on fresh code.
    pub fn propose_skip_drafter(&self, limit: usize) -> Option<&[u32]> {
        let end = self.tokens.len();
        if end < self.retry_at || limit == 0 || end < 10 {
            return None;
        }
        let &anchor = self.tokens.last()?;
        let min_span = limit.min(6);
        let suffix = &self.tokens[end - 10..];
        if suffix.iter().all(|&t| t == anchor) {
            return None;
        }
        let entry = self.occurrences[3].get(&Self::key(&self.tokens, 10))?;
        for start in [entry.recent, entry.previous].into_iter().flatten() {
            let continuation = &self.tokens[start..end.min(start.saturating_add(limit))];
            if continuation.len() >= min_span && continuation.iter().any(|&t| t != anchor) {
                return Some(continuation);
            }
        }
        None
    }

    /// A failed proposal backs off for the next 8, 16, 32, then 64 verified
    /// tokens. A partial match still costs a verify step and increases the backoff.
    pub fn observe(&mut self, matched: usize, proposed: usize) {
        if matched == proposed {
            self.misses = 0;
            return;
        }
        let skip = 8 << self.misses;
        self.retry_at = self.tokens.len().saturating_add(skip);
        self.misses = (self.misses + 1).min(3);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_code_identifier_and_block_continuation() {
        // fn parse _ checkpoints ( input ) { return input . len ( ) ; }
        let definition = [1, 2, 3, 4, 5, 6, 7, 8, 9, 6, 10, 11, 5, 7, 12, 13];
        let mut lookup = SuffixLookup::new(&definition);
        lookup.push_tokens(&[99, 1, 2, 3, 4, 5]);
        assert_eq!(lookup.propose(7), Some(&definition[5..12]));
    }

    #[test]
    fn prefers_longer_suffix_then_latest_occurrence() {
        let mut lookup = SuffixLookup::new(&[
            9, 1, 2, 3, 4, 20, 21, 22, 9, 1, 2, 3, 4, 30, 31, 32, 8, 1, 2, 3, 4, 40, 41, 42,
        ]);
        lookup.push_tokens(&[9, 1, 2, 3, 4]);
        assert_eq!(lookup.propose(3), Some(&[30, 31, 32][..]));
    }

    #[test]
    fn three_tokens_require_agreeing_continuations() {
        let mut lookup = SuffixLookup::new(&[7, 1, 2, 3, 30, 31, 32, 8, 1, 2, 3]);
        assert_eq!(lookup.propose(5), None);
        lookup.push_tokens(&[30, 31, 33, 9, 1, 2, 3]);
        assert_eq!(lookup.propose(5), Some(&[30, 31][..]));
    }

    #[test]
    fn avoids_trivial_single_token_loops() {
        let mut lookup = SuffixLookup::new(&[3, 3, 3, 3, 3, 3]);
        assert_eq!(lookup.propose(7), None);
        lookup.push_tokens(&[1, 2, 4, 5, 5, 5, 5, 1, 2, 4, 5]);
        assert_eq!(lookup.propose(3), None);
    }

    #[test]
    fn builds_from_incrementally_verified_tokens() {
        let mut lookup = SuffixLookup::new(&[]);
        for tokens in [&[7, 1, 2][..], &[3, 4, 9], &[10, 11, 7, 1], &[2, 3, 4]] {
            lookup.push_tokens(tokens);
        }
        assert_eq!(lookup.propose(2), Some(&[9, 10][..]));
        assert_eq!(lookup.propose(1), Some(&[9][..]));
    }

    #[test]
    fn backoff_skips_misses_then_resumes_on_verified_progress() {
        let mut lookup = SuffixLookup::new(&[7, 1, 2, 3, 4, 9, 10, 11, 7, 1, 2, 3, 4]);
        lookup.observe(0, 2);
        lookup.push_tokens(&[7, 1, 2, 3, 4]);
        assert_eq!(lookup.propose(2), None);
        lookup.push_tokens(&[7, 1, 2, 3, 4]);
        assert!(lookup.propose(2).is_some());
        let at = lookup.tokens.len();
        lookup.observe(1, 2);
        assert_eq!(lookup.retry_at, at + 16);
        lookup.observe(2, 2);
        assert_eq!(lookup.misses, 0);
    }
}
