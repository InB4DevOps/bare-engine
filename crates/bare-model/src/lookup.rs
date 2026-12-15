//! CPU-only speculative proposals from earlier tokens in the same request.

use std::collections::HashMap;

/// Sentinel stored in the reverse chain when a 3-gram has no earlier occurrence.
const NO_PREV: usize = usize::MAX;

#[derive(Clone, Copy, Debug)]
struct Match {
    /// Position of the last token of the matched suffix.
    end: usize,
    /// Backward match length, including the 3-token seed.
    len: usize,
    /// Continuation tokens available between `end` and the live suffix.
    avail: usize,
}

/// Incremental suffix index with SAM-style longest-match selection.
///
/// A reverse chain links every 3-token suffix to its previous occurrence:
/// `head` holds the newest `endpos` per 3-gram and `prev[p]` the next older one.
/// Both are updated in O(1) per pushed token, so long contexts keep one hash
/// map and a single link per token rather than a growing list per n-gram.
/// Queries scan newest-first and select the longest backward match, breaking
/// ties toward the newest endpos that still has a usable continuation.
pub struct SuffixLookup {
    tokens: Vec<u32>,
    head: HashMap<[u32; 3], usize>,
    prev: Vec<usize>,
    retry_at: usize,
    misses: u32,
    verify_width: usize,
    max_verify_width: usize,
}

impl SuffixLookup {
    const MIN_VERIFY_WIDTH: usize = 8;
    const BACKOFF_BELOW: usize = 4;
    /// Seed length of every reverse-chain entry.
    const GRAM: usize = 3;
    /// Longest backward extension considered (SAM match cap).
    const MAX_MATCH: usize = 64;
    /// Newest occurrences examined per query (SAM scan cap).
    const SCAN_CAP: usize = 512;

    pub fn new(prompt: &[u32]) -> Self {
        let mut lookup = Self {
            tokens: Vec::with_capacity(prompt.len()),
            head: HashMap::new(),
            prev: Vec::with_capacity(prompt.len()),
            retry_at: 0,
            misses: 0,
            verify_width: Self::MIN_VERIFY_WIDTH,
            max_verify_width: Self::MIN_VERIFY_WIDTH,
        };
        lookup.push_tokens(prompt);
        lookup
    }

    pub fn with_max_verify_width(mut self, max_width: usize) -> Self {
        self.set_max_verify_width(max_width);
        self
    }

    pub fn set_max_verify_width(&mut self, max_width: usize) {
        self.max_verify_width = max_width.max(Self::MIN_VERIFY_WIDTH);
        self.verify_width = self.verify_width.min(self.max_verify_width);
    }

    pub fn verify_width(&self) -> usize {
        self.verify_width
    }

    pub fn proposal_limit(&self, cap: usize) -> usize {
        self.verify_width.saturating_sub(1).min(cap)
    }

    /// Append only target-verified tokens. The suffix ending at the newly
    /// appended token becomes the next query, so a match never aliases itself.
    pub fn push_tokens(&mut self, tokens: &[u32]) {
        for &token in tokens {
            let index = self.tokens.len();
            if index >= Self::GRAM - 1 {
                let key = [self.tokens[index - 2], self.tokens[index - 1], token];
                let previous = self.head.insert(key, index).unwrap_or(NO_PREV);
                self.prev.push(previous);
            } else {
                self.prev.push(NO_PREV);
            }
            self.tokens.push(token);
        }
    }

    /// Backward extension of the match ending at `pos` against the live suffix
    /// ending at `end`, bounded by both histories and the SAM match cap.
    fn match_len(&self, pos: usize, end: usize) -> usize {
        let mut len = Self::GRAM;
        while len < Self::MAX_MATCH
            && pos >= len
            && end >= len
            && self.tokens[pos - len] == self.tokens[end - len]
        {
            len += 1;
        }
        len
    }

    /// Newest-first candidate matches with a usable continuation. A live
    /// suffix made only of the anchor token has no usable match at all.
    fn candidates(&self, limit: usize) -> Vec<Match> {
        let end = self.tokens.len().saturating_sub(1);
        if self.tokens.len() < Self::GRAM + 1 || limit == 0 {
            return Vec::new();
        }
        let anchor = self.tokens[end];
        if self.tokens[end - (Self::GRAM - 1)..=end]
            .iter()
            .all(|&t| t == anchor)
        {
            return Vec::new();
        }
        let key = [self.tokens[end - 2], self.tokens[end - 1], self.tokens[end]];
        let Some(mut pos) = self.head.get(&key).copied() else {
            return Vec::new();
        };
        let mut found = Vec::new();
        let mut scanned = 0;
        while pos != NO_PREV && pos >= Self::GRAM - 1 && scanned < Self::SCAN_CAP {
            if pos >= end {
                // The live suffix's own endpos is never a source match.
                pos = self.prev[pos];
                continue;
            }
            scanned += 1;
            let avail = end - pos - 1;
            if avail >= 1 {
                found.push(Match {
                    end: pos,
                    len: self.match_len(pos, end),
                    avail,
                });
            }
            pos = self.prev[pos];
        }
        found
    }

    /// Longer matches win. Equal lengths prefer a full `limit` continuation
    /// and then the newest endpos (candidates arrive newest-first).
    fn better(candidate: Match, best: Match, limit: usize) -> bool {
        candidate.len > best.len
            || (candidate.len == best.len
                && candidate.avail >= limit
                && (best.avail < limit || candidate.end > best.end))
    }

    fn longest(found: &[Match], limit: usize) -> Option<Match> {
        let mut best = *found.first()?;
        for &candidate in &found[1..] {
            if Self::better(candidate, best, limit) {
                best = candidate;
            }
        }
        Some(best)
    }

    /// Returns a borrowed continuation from verified history. The reverse-chain
    /// scan is capped, and the returned slice never copies any tokens.
    pub fn propose(&self, limit: usize) -> Option<&[u32]> {
        if self.tokens.len() < self.retry_at || limit == 0 {
            return None;
        }
        let found = self.candidates(limit);
        let best = Self::longest(&found, limit)?;
        let start = best.end + 1;
        let anchor = self.tokens[self.tokens.len() - 1];
        if best.len <= Self::GRAM {
            // A bare 3-token match needs corroboration: the two newest matches
            // must agree for at least two continuation tokens, one of which is
            // different from the anchor.
            let recent = found.first()?;
            let previous = found.get(1)?;
            let agreement = self.tokens[recent.end + 1..]
                .iter()
                .zip(&self.tokens[previous.end + 1..])
                .take(limit)
                .take_while(|(a, b)| a == b)
                .count();
            let corroborated = &self.tokens[start..start + agreement];
            if agreement >= 2 && corroborated.iter().any(|&t| t != anchor) {
                return Some(corroborated);
            }
            return None;
        }
        let take = limit.min(best.avail);
        let continuation = &self.tokens[start..start + take];
        (!continuation.iter().all(|&t| t == anchor)).then_some(continuation)
    }

    /// High-confidence proposal worthy of skipping a fast neural GPU drafter (DFlash2):
    /// requires a 10-token verbatim suffix match with at least 6 continuation tokens
    /// (or `limit` if smaller), eliminating short-idiom false positives on fresh code.
    pub fn propose_skip_drafter(&self, limit: usize) -> Option<&[u32]> {
        let end = self.tokens.len();
        if end < self.retry_at || limit == 0 || end < 10 {
            return None;
        }
        let anchor = self.tokens[end - 1];
        if self.tokens[end - 10..].iter().all(|&t| t == anchor) {
            return None;
        }
        let found = self.candidates(limit);
        let mut best: Option<Match> = None;
        for candidate in found {
            if candidate.len >= 10 && best.is_none_or(|b| Self::better(candidate, b, limit)) {
                best = Some(candidate);
            }
        }
        let best = best?;
        let take = limit.min(best.avail);
        if take < limit.min(6) {
            return None;
        }
        let continuation = &self.tokens[best.end + 1..best.end + 1 + take];
        (!continuation.iter().all(|&t| t == anchor)).then_some(continuation)
    }

    /// A failed proposal backs off for the next 8, 16, 32, then 64 verified
    /// tokens. Full matches grow the proposal width up to `max_verify_width`
    /// when the current full width was proposed; any partial match or miss
    /// resets the width to 8, and backs off only when fewer than 4 proposed
    /// tokens were accepted.
    pub fn observe(&mut self, matched: usize, proposed: usize) {
        if matched == proposed {
            if proposed > 0 && proposed >= self.verify_width.saturating_sub(1) {
                self.verify_width = self
                    .verify_width
                    .saturating_mul(2)
                    .min(self.max_verify_width);
            }
            self.misses = 0;
            return;
        }
        self.verify_width = Self::MIN_VERIFY_WIDTH;
        if matched >= Self::BACKOFF_BELOW {
            self.misses = 0;
            return;
        }
        let skip = 8 << self.misses;
        self.retry_at = self.tokens.len().saturating_add(skip);
        self.misses = (self.misses + 1).min(3);
    }
}

/// Extend a speculative chain with a suffix-lookup continuation.
///
/// `chain` starts with the anchor token followed by the tokens already drafted
/// (by DFlash2). `continuation` predicts the tokens immediately after the
/// anchor. The two are *aligned*: only the tail of the continuation beyond the
/// drafted prefix is appended, and only when the drafted prefix agrees with
/// the continuation. The result never exceeds `max_rows` tokens (anchor
/// included), i.e. the target's verify width.
///
/// This is pure host-side slicing. Every appended token is verified by the
/// target exactly like a drafted token, so greedy output is unchanged by
/// construction: acceptance decides which tokens are emitted.
pub fn append_lookup_continuation(
    chain: &[u32],
    continuation: &[u32],
    max_rows: usize,
) -> Vec<u32> {
    let mut out = chain.to_vec();
    if chain.is_empty() || max_rows <= chain.len() {
        return out;
    }
    let drafted = &chain[1..];
    let agree = drafted
        .iter()
        .zip(continuation.iter())
        .take_while(|(a, b)| a == b)
        .count();
    if agree != drafted.len() {
        // The draft and the lookup are two different guesses for the same
        // positions; concatenating them would misalign every appended token.
        return out;
    }
    let room = max_rows - chain.len();
    let take = continuation.len().saturating_sub(agree).min(room);
    out.extend_from_slice(&continuation[agree..agree + take]);
    out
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

    #[test]
    fn partial_match_of_at_least_four_does_not_back_off() {
        let mut lookup = SuffixLookup::new(&[7, 1, 2, 3, 4, 9, 10, 11, 12, 13, 14, 15, 7, 1, 2, 3, 4]);
        let at = lookup.tokens.len();
        lookup.observe(3, 7);
        assert_eq!(lookup.retry_at, at + 8);
        assert_eq!(lookup.misses, 1);
        assert_eq!(lookup.propose(7), None);

        lookup.push_tokens(&[99, 100, 101, 7, 1, 2, 3, 4]);
        assert!(lookup.propose(7).is_some());

        let at = lookup.tokens.len();
        lookup.observe(4, 7);
        assert_eq!(lookup.misses, 0);
        assert!(lookup.retry_at <= at);
        assert!(lookup.propose(7).is_some());

        lookup.observe(5, 7);
        assert_eq!(lookup.misses, 0);
        assert!(lookup.propose(7).is_some());

        lookup.observe(2, 7);
        assert_eq!(lookup.retry_at, at + 8);
        assert_eq!(lookup.misses, 1);
    }

    #[test]
    fn width_ramp_grows_on_full_acceptance_and_resets_on_miss() {
        let mut capped = SuffixLookup::new(&[]);
        assert_eq!(capped.verify_width(), 8);
        assert_eq!(capped.proposal_limit(31), 7);
        capped.observe(7, 7);
        assert_eq!(capped.verify_width(), 8);
        assert_eq!(capped.proposal_limit(31), 7);

        let mut ramped = SuffixLookup::new(&[]).with_max_verify_width(32);
        assert_eq!(ramped.verify_width(), 8);
        assert_eq!(ramped.proposal_limit(31), 7);

        ramped.observe(5, 5);
        assert_eq!(ramped.verify_width(), 8);

        ramped.observe(7, 7);
        assert_eq!(ramped.verify_width(), 16);
        assert_eq!(ramped.proposal_limit(31), 15);

        ramped.observe(15, 15);
        assert_eq!(ramped.verify_width(), 32);
        assert_eq!(ramped.proposal_limit(31), 31);

        ramped.observe(31, 31);
        assert_eq!(ramped.verify_width(), 32);

        ramped.observe(4, 31);
        assert_eq!(ramped.verify_width(), 8);
        assert_eq!(ramped.misses, 0);

        ramped.observe(7, 7);
        assert_eq!(ramped.verify_width(), 16);
        ramped.observe(1, 15);
        assert_eq!(ramped.verify_width(), 8);
        assert_eq!(ramped.misses, 1);
    }

    #[test]
    fn continuation_appends_only_the_aligned_tail_within_verify_width() {
        let chain = [9, 1, 2, 3];
        let continuation = [1, 2, 3, 4, 5, 6];
        // The drafted prefix agrees, so the tail (4, 5, 6) is appended.
        assert_eq!(
            append_lookup_continuation(&chain, &continuation, 8),
            vec![9, 1, 2, 3, 4, 5, 6]
        );
        // Cap keeps anchor + 7 proposals = the full width of 8 rows.
        assert_eq!(
            append_lookup_continuation(&chain, &continuation, 5),
            vec![9, 1, 2, 3, 4]
        );
        assert_eq!(
            append_lookup_continuation(&chain, &continuation, 4),
            vec![9, 1, 2, 3]
        );
    }

    #[test]
    fn continuation_skips_disagreement_and_exhausted_or_empty_tails() {
        let continuation = [1, 2, 3, 4];
        // A differing drafted token makes the two guesses incompatible.
        assert_eq!(append_lookup_continuation(&[9, 1, 7], &continuation, 8), vec![9, 1, 7]);
        // Continuation no longer than the drafted prefix: nothing to append.
        assert_eq!(append_lookup_continuation(&[9, 1, 2, 3], &[1, 2, 3], 8), vec![9, 1, 2, 3]);
        // Anchor-only chain starts from the first continuation token.
        assert_eq!(append_lookup_continuation(&[9], &continuation, 4), vec![9, 1, 2, 3]);
        // Empty continuation or no spare row is a no-op.
        assert_eq!(append_lookup_continuation(&[9], &[], 8), vec![9]);
        assert_eq!(append_lookup_continuation(&[9, 1, 2, 3], &continuation, 4), vec![9, 1, 2, 3]);
        assert_eq!(append_lookup_continuation(&[], &continuation, 8), Vec::<u32>::new());
    }

    #[test]
    fn longest_suffix_beats_shorter_recent_false_match() {
        // Both 5-grams end in [1, 2, 3, 4, 5]. The recent one is preceded by 3
        // (a 5-token match) and continues with wrong tokens; the older one is
        // preceded by the live suffix's own [8, 9] (a 7-token match) and carries
        // the real continuation. Longest-match selection must pick the older one.
        let mut lookup = SuffixLookup::new(&[
            8, 9, 1, 2, 3, 4, 5, 50, 51, 52, // older, longer match
            3, 1, 2, 3, 4, 5, 60, 61, 62, // recent, shorter false match
            8, 9, 1, 2, 3, 4, // live suffix without its final token
        ]);
        lookup.push_tokens(&[5]);
        assert_eq!(lookup.propose(3), Some(&[50, 51, 52][..]));
    }

    #[test]
    fn longest_match_in_repeated_run_is_not_an_all_anchor_loop() {
        // The longest backward match reaches into a long run of 42s, but its
        // continuation is only more 42s. Even the strongest match must decline.
        let mut lookup = SuffixLookup::new(&[
            42, 42, 42, // run behind the older [1, 2, 42] match
            1, 2, 42,
            42, 42, 42, 42, 42, 42, 42, 42, // all-anchor continuation
            42, 42, // run in front of the live [1, 2, 42]
            1, 2,
        ]);
        lookup.push_tokens(&[42]);
        assert_eq!(lookup.propose(7), None);
        assert_eq!(lookup.propose_skip_drafter(7), None);
    }

    #[test]
    fn skip_drafter_requires_ten_token_match_and_respects_backoff() {
        let block = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let mut history = block.to_vec();
        history.extend_from_slice(&[21, 22, 23, 24, 25, 26]);
        history.extend_from_slice(&block[..9]);
        let mut lookup = SuffixLookup::new(&history);
        lookup.push_tokens(&[10]);
        assert_eq!(
            lookup.propose_skip_drafter(6),
            Some(&[21, 22, 23, 24, 25, 26][..])
        );
        let at = lookup.tokens.len();
        lookup.observe(0, 6);
        assert_eq!(lookup.retry_at, at + 8);
        assert_eq!(lookup.propose_skip_drafter(6), None);
        assert_eq!(lookup.propose(6), None);
    }

    #[test]
    fn width_ramp_and_backoff_survive_longest_match_selection() {
        let mut ramped = SuffixLookup::new(&[]).with_max_verify_width(32);
        assert_eq!(ramped.verify_width(), 8);
        assert_eq!(ramped.proposal_limit(31), 7);
        ramped.observe(7, 7);
        assert_eq!(ramped.verify_width(), 16);
        ramped.observe(15, 15);
        assert_eq!(ramped.verify_width(), 32);
        ramped.observe(2, 31);
        assert_eq!(ramped.verify_width(), 8);
        assert_eq!(ramped.misses, 1);
        assert_eq!(ramped.proposal_limit(31), 7);
    }
}
