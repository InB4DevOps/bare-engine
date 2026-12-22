//! Multi-source Grace-CPU suffix index for speculative drafting.
//!
//! Three sources are queried through [`MultiSourceSuffix`]:
//! - [`SuffixSource::Session`]: the live session's accepted token history.
//! - [`SuffixSource::Online`]: multi-turn online accepted history.
//! - [`SuffixSource::Workspace`]: an immutable, shared [`WorkspaceSuffixIndex`] built
//!   once over tokenized workspace files.
//!
//! The workspace index is an exact suffix hash index across matching lengths
//! `2..=16`. Each file is kept as an independent document: n-grams never cross file
//! boundaries and continuations stop at the end of the file that matched. The index is
//! immutable after construction (`Send + Sync`) and queried through `&self`, so any
//! number of lanes can share one `Arc<WorkspaceSuffixIndex>` without locking.
//!
//! Session histories use the same reverse-chain idea as `lookup.rs` (newest-first
//! occurrence links per bigram) extended to multi-branch top-K continuations with
//! match lengths `2..=16` and a bounded scan cap. Both hot query paths reuse caller
//! storage and perform no heap allocation.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

/// Longest suffix match considered by the indexes.
pub const MAX_SUFFIX_MATCH: usize = 16;
/// Largest continuation copied into a single [`SuffixCandidate`].
pub const MAX_CONTINUATION: usize = 16;

const HASH_BASE: u64 = 0x9E37_79B1_85EB_CA87;
const DEFAULT_SCAN_CAP: usize = 4;
const DEFAULT_SESSION_SCAN_CAP: usize = 128;
const NO_PREV: usize = usize::MAX;
const MAX_SEEN_BRANCHES: usize = 64;

/// Precomputed powers of `HASH_BASE` for the backward suffix hash.
const HASH_POWERS: [u64; MAX_SUFFIX_MATCH + 1] = {
    let mut powers = [1u64; MAX_SUFFIX_MATCH + 1];
    let mut i = 1;
    while i <= MAX_SUFFIX_MATCH {
        powers[i] = powers[i - 1].wrapping_mul(HASH_BASE);
        i += 1;
    }
    powers
};

#[inline]
fn token_key(token: u32) -> u64 {
    u64::from(token) + 2
}

/// Which token source produced a candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SuffixSource {
    Session,
    Online,
    Workspace,
}

/// One continuation branch proposed from a suffix match.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SuffixCandidate {
    pub source: SuffixSource,
    /// Number of context tokens matched exactly (`2..=16`).
    pub matched_len: u8,
    /// Number of continuation tokens in `tokens`.
    pub depth: u8,
    /// Continuation tokens in generation order, zero-padded past `depth`.
    pub tokens: [u32; MAX_CONTINUATION],
    /// Ranking score (source weight times match quality).
    pub score: f32,
}

impl SuffixCandidate {
    /// Continuation tokens in generation order.
    #[inline]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens[..usize::from(self.depth)]
    }
}

/// Reusable per-query scratch. It contains no heap allocations, so a warmed-up
/// `query_into` with sufficient `out` capacity is allocation-free.
#[derive(Clone, Debug)]
pub struct SuffixQueryScratch {
    hashes: [u64; MAX_SUFFIX_MATCH + 1],
    seen_first: [u32; MAX_SEEN_BRANCHES],
    seen_count: usize,
}

impl Default for SuffixQueryScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl SuffixQueryScratch {
    pub fn new() -> Self {
        Self {
            hashes: [0; MAX_SUFFIX_MATCH + 1],
            seen_first: [0; MAX_SEEN_BRANCHES],
            seen_count: 0,
        }
    }
}

/// Weights and tie-break priority for the three sources.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SuffixConfig {
    pub session_weight: f32,
    pub online_weight: f32,
    pub workspace_weight: f32,
    /// Higher priority wins when weighted scores tie.
    pub priority: [SuffixSource; 3],
}

impl Default for SuffixConfig {
    fn default() -> Self {
        Self {
            session_weight: 1.0,
            online_weight: 1.0,
            workspace_weight: 1.0,
            priority: [
                SuffixSource::Session,
                SuffixSource::Online,
                SuffixSource::Workspace,
            ],
        }
    }
}

impl SuffixConfig {
    #[inline]
    fn weight(&self, source: SuffixSource) -> f32 {
        match source {
            SuffixSource::Session => self.session_weight,
            SuffixSource::Online => self.online_weight,
            SuffixSource::Workspace => self.workspace_weight,
        }
    }

    #[inline]
    fn priority_rank(&self, source: SuffixSource) -> usize {
        self.priority
            .iter()
            .position(|&s| s == source)
            .unwrap_or(self.priority.len())
    }
}

#[inline]
fn push_candidate(out: &mut Vec<SuffixCandidate>, cand: SuffixCandidate) -> bool {
    let first = cand.tokens[0];
    for existing in out.iter_mut() {
        if existing.source == cand.source && existing.tokens[0] == first {
            if cand.score > existing.score {
                *existing = cand;
            }
            return false;
        }
    }
    out.push(cand);
    true
}

#[derive(Clone, Copy, Default)]
struct TierSlot {
    key: u64,
    offset: u32,
    count: u32,
}

#[derive(Clone, Copy, Default)]
struct Occurrence {
    start: u32,
    first: u32,
}

#[derive(Default)]
struct WorkspaceTier {
    slots: Box<[TierSlot]>,
    positions: Box<[Occurrence]>,
}

// Grace has enough outstanding cache misses to overlap independent tier
// probes. Hints never participate in correctness or require padded storage.
#[inline]
fn prefetch<T>(_item: &T) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: PRFM is a non-faulting cache hint for a live shared reference.
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{addr}]", addr = in(reg) _item, options(readonly, nostack, preserves_flags));
    }
}

impl WorkspaceTier {
    // Mix before range reduction: low polynomial bits cluster on code tokens.
    #[inline]
    fn home(hash: u64, size: usize) -> usize {
        let mixed = (hash ^ (hash >> 32)).wrapping_mul(HASH_BASE);
        ((mixed as u128 * size as u128) >> 64) as usize
    }

    #[inline]
    fn bucket(slots: &[TierSlot], hash: u64) -> usize {
        let mut idx = Self::home(hash, slots.len());
        while slots[idx].count != 0 && slots[idx].key != hash {
            idx += 1;
            if idx == slots.len() {
                idx = 0;
            }
        }
        idx
    }

    fn build(files: &[Vec<u32>], len: usize) -> Self {
        let entries: usize = files.iter().map(|f| f.len().saturating_sub(len)).sum();
        if entries == 0 {
            return Self::default();
        }
        // One rolling pass per length and document. Record the bucket number
        // instead of allocating a Vec for every distinct suffix.
        let mut slots = vec![TierSlot::default(); entries + entries / 3 + 1];
        let mut indices = Vec::with_capacity(entries);
        for file in files.iter().filter(|f| f.len() > len) {
            let mut hash = file[..len].iter().fold(0u64, |h, &id| {
                h.wrapping_mul(HASH_BASE).wrapping_add(token_key(id))
            });
            for (i, &first) in file[len..].iter().enumerate() {
                let idx = Self::bucket(&slots, hash);
                slots[idx].key = hash;
                slots[idx].count += 1;
                indices.push(idx);
                hash = hash
                    .wrapping_mul(HASH_BASE)
                    .wrapping_add(token_key(first))
                    .wrapping_sub(token_key(file[i]).wrapping_mul(HASH_POWERS[len]));
            }
        }
        // End offsets serve as descending write cursors. Scattering in input
        // order places the newest occurrence first and leaves each start offset.
        let mut end = 0;
        let mut distinct = 0;
        for slot in &mut slots {
            end += slot.count;
            slot.offset = end;
            distinct += usize::from(slot.count != 0);
        }
        let mut positions = vec![Occurrence::default(); entries];
        let mut indices = indices.into_iter();
        let mut base = 0;
        for file in files {
            for i in 0..file.len().saturating_sub(len) {
                let slot = &mut slots[indices.next().unwrap()];
                slot.offset -= 1;
                positions[slot.offset as usize] = Occurrence {
                    start: (base + i) as u32,
                    first: file[i + len],
                };
            }
            base += file.len();
        }
        drop(indices);
        let mut compact = vec![TierSlot::default(); distinct + distinct / 2 + 1];
        for slot in slots.into_iter().filter(|slot| slot.count != 0) {
            let i = Self::bucket(&compact, slot.key);
            compact[i] = slot;
        }
        Self {
            slots: compact.into_boxed_slice(),
            positions: positions.into_boxed_slice(),
        }
    }

    #[inline]
    fn lookup(&self, hash: u64) -> TierSlot {
        if self.slots.is_empty() {
            return TierSlot::default();
        }
        self.slots[Self::bucket(&self.slots, hash)]
    }
}

/// Immutable suffix index over tokenized workspace files.
pub struct WorkspaceSuffixIndex {
    tokens: Vec<u32>,
    /// Exclusive end index of the file that owns each token.
    doc_end: Vec<u32>,
    tiers: [WorkspaceTier; MAX_SUFFIX_MATCH + 1],
    scan_cap: usize,
    entries: usize,
}

impl fmt::Debug for WorkspaceSuffixIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkspaceSuffixIndex")
            .field("tokens", &self.tokens.len())
            .field("entries", &self.entries)
            .field("scan_cap", &self.scan_cap)
            .finish()
    }
}

impl WorkspaceSuffixIndex {
    /// Builds an index over files. Each inner slice is one document; matches and
    /// continuations never cross from one file into the next.
    pub fn build(files: &[Vec<u32>]) -> Self {
        Self::build_with_scan_cap(files, DEFAULT_SCAN_CAP)
    }

    /// Like [`Self::build`] with a configurable per-tier newest-occurrence scan cap.
    pub fn build_with_scan_cap(files: &[Vec<u32>], scan_cap: usize) -> Self {
        let total: usize = files.iter().map(Vec::len).sum();
        let mut tokens = Vec::with_capacity(total);
        let mut doc_end = Vec::with_capacity(total);
        for file in files {
            let end = tokens.len() + file.len();
            tokens.extend_from_slice(file);
            doc_end.extend(std::iter::repeat_n(end as u32, file.len()));
        }

        let mut tiers: [WorkspaceTier; MAX_SUFFIX_MATCH + 1] =
            std::array::from_fn(|_| WorkspaceTier::default());

        let entries = files
            .iter()
            .map(|f| {
                (2..=MAX_SUFFIX_MATCH)
                    .map(|len| f.len().saturating_sub(len))
                    .sum::<usize>()
            })
            .sum();
        // Each length owns disjoint storage. Preserve insertion order inside
        // each tier so scheduling cannot change the newest-first scan cap.
        let workers = if total < 32_768 {
            1
        } else {
            std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(MAX_SUFFIX_MATCH - 1)
        };
        let build = |first: usize, group: &mut [WorkspaceTier]| {
            for (i, tier) in group.iter_mut().enumerate() {
                *tier = WorkspaceTier::build(files, first + i);
            }
        };
        if workers == 1 {
            build(2, &mut tiers[2..]);
        } else {
            let chunk = (MAX_SUFFIX_MATCH - 1).div_ceil(workers);
            std::thread::scope(|scope| {
                for (i, group) in tiers[2..].chunks_mut(chunk).enumerate() {
                    scope.spawn(move || build(2 + i * chunk, group));
                }
            });
        }

        Self {
            tokens,
            doc_end,
            tiers,
            scan_cap: scan_cap.max(1),
            entries,
        }
    }

    /// Total indexed n-gram entries (one per position and length `2..=16`).
    pub fn entries(&self) -> usize {
        self.entries
    }

    /// Number of indexed tokens across all documents.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Standalone workspace query with unit weight.
    pub fn query_into(
        &self,
        context_tail: &[u32],
        max_branches: usize,
        max_depth: usize,
        scratch: &mut SuffixQueryScratch,
        out: &mut Vec<SuffixCandidate>,
    ) {
        out.clear();
        self.collect_into(
            SuffixSource::Workspace,
            1.0,
            context_tail,
            max_branches,
            max_depth,
            scratch,
            out,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_into(
        &self,
        source: SuffixSource,
        weight: f32,
        context_tail: &[u32],
        max_branches: usize,
        max_depth: usize,
        scratch: &mut SuffixQueryScratch,
        out: &mut Vec<SuffixCandidate>,
    ) {
        if max_branches == 0 || max_depth == 0 || context_tail.len() < 2 || self.tokens.is_empty() {
            return;
        }
        let max_len = context_tail.len().min(MAX_SUFFIX_MATCH);
        let mut hash = 0u64;
        for len in 1..=max_len {
            let tok = context_tail[context_tail.len() - len];
            hash = token_key(tok)
                .wrapping_mul(HASH_POWERS[len - 1])
                .wrapping_add(hash);
            scratch.hashes[len] = hash;
            let slots = &self.tiers[len].slots;
            if !slots.is_empty() {
                prefetch(&slots[WorkspaceTier::home(hash, slots.len())]);
            }
        }

        // Issue independent probes before chasing occurrence lists. On Grace
        // this overlaps cache misses across lengths instead of serializing them.
        let mut hits = [TierSlot::default(); MAX_SUFFIX_MATCH + 1];
        for (len, hit) in hits.iter_mut().enumerate().take(max_len + 1).skip(2) {
            let tier = &self.tiers[len];
            *hit = tier.lookup(scratch.hashes[len]);
            if hit.count != 0 {
                prefetch(&tier.positions[hit.offset as usize]);
            }
        }
        let depth_cap = max_depth.min(MAX_CONTINUATION);
        let mut emitted = 0usize;
        scratch.seen_count = 0;
        // Longest matches first so the first occurrence of each branch token is the
        // strongest one.
        for len in (2..=max_len).rev() {
            if emitted >= max_branches {
                break;
            }
            let slot = hits[len];
            let list = &self.tiers[len].positions[slot.offset as usize..];
            for occurrence in list.iter().take(self.scan_cap.min(slot.count as usize)) {
                if emitted >= max_branches {
                    break;
                }
                let start = occurrence.start as usize;
                let first = occurrence.first;
                let already_seen = if scratch.seen_count < MAX_SEEN_BRANCHES {
                    scratch.seen_first[..scratch.seen_count].contains(&first)
                } else {
                    out.iter()
                        .any(|c| c.source == source && c.tokens[0] == first)
                };
                if already_seen {
                    continue;
                }
                let ctx_start = context_tail.len() - len;
                let mut exact = true;
                for j in 0..len {
                    if self.tokens[start + j] != context_tail[ctx_start + j] {
                        exact = false;
                        break;
                    }
                }
                if !exact {
                    continue;
                }
                let cont_start = start + len;
                let doc_end = (self.doc_end[start] as usize).min(self.tokens.len());
                if cont_start >= doc_end {
                    continue;
                }
                let take_n = (doc_end - cont_start).min(depth_cap);
                let mut cand = SuffixCandidate {
                    source,
                    matched_len: len as u8,
                    depth: take_n as u8,
                    tokens: [0; MAX_CONTINUATION],
                    score: weight * len as f32,
                };
                cand.tokens[..take_n]
                    .copy_from_slice(&self.tokens[cont_start..cont_start + take_n]);
                if push_candidate(out, cand) {
                    if scratch.seen_count < MAX_SEEN_BRANCHES {
                        scratch.seen_first[scratch.seen_count] = first;
                        scratch.seen_count += 1;
                    }
                    emitted += 1;
                }
            }
        }
    }
}

/// Incremental per-session token history with a newest-first reverse chain per bigram.
pub struct SessionSuffixIndex {
    tokens: Vec<u32>,
    head: HashMap<[u32; 2], usize>,
    /// Older occurrence of the bigram ending at this token index, or `NO_PREV`.
    prev: Vec<usize>,
    scan_cap: usize,
}

impl fmt::Debug for SessionSuffixIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionSuffixIndex")
            .field("tokens", &self.tokens.len())
            .field("distinct_bigrams", &self.head.len())
            .field("scan_cap", &self.scan_cap)
            .finish()
    }
}

impl Default for SessionSuffixIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionSuffixIndex {
    pub fn new() -> Self {
        Self::with_scan_cap(DEFAULT_SESSION_SCAN_CAP)
    }

    pub fn with_scan_cap(scan_cap: usize) -> Self {
        Self {
            tokens: Vec::new(),
            head: HashMap::new(),
            prev: Vec::new(),
            scan_cap: scan_cap.max(1),
        }
    }

    /// O(1) per token append of verified history.
    pub fn push_token(&mut self, token: u32) {
        let index = self.tokens.len();
        if index >= 1 {
            let key = [self.tokens[index - 1], token];
            let previous = self.head.insert(key, index).unwrap_or(NO_PREV);
            self.prev.push(previous);
        } else {
            self.prev.push(NO_PREV);
        }
        self.tokens.push(token);
    }

    pub fn push_tokens(&mut self, tokens: &[u32]) {
        for &token in tokens {
            self.push_token(token);
        }
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Standalone session query with unit weight and [`SuffixSource::Session`] provenance.
    pub fn query_into(
        &self,
        context_tail: &[u32],
        max_branches: usize,
        max_depth: usize,
        out: &mut Vec<SuffixCandidate>,
    ) {
        out.clear();
        self.collect_into(
            SuffixSource::Session,
            1.0,
            context_tail,
            max_branches,
            max_depth,
            out,
        );
        out.sort_unstable_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.matched_len.cmp(&a.matched_len))
        });
    }

    fn collect_into(
        &self,
        source: SuffixSource,
        weight: f32,
        context_tail: &[u32],
        max_branches: usize,
        max_depth: usize,
        out: &mut Vec<SuffixCandidate>,
    ) {
        if max_branches == 0 || max_depth == 0 || context_tail.len() < 2 || self.tokens.len() < 3 {
            return;
        }
        let ctx_len = context_tail.len();
        let key = [context_tail[ctx_len - 2], context_tail[ctx_len - 1]];
        let Some(&newest) = self.head.get(&key) else {
            return;
        };
        let depth_cap = max_depth.min(MAX_CONTINUATION);
        let mut pos = newest;
        let mut scanned = 0usize;
        let mut emitted = 0usize;
        while pos != NO_PREV && scanned < self.scan_cap && emitted < max_branches {
            scanned += 1;
            let cont_start = pos + 1;
            if cont_start < self.tokens.len() {
                let mut matched = 2usize;
                while matched < MAX_SUFFIX_MATCH
                    && matched < ctx_len
                    && pos >= matched
                    && self.tokens[pos - matched] == context_tail[ctx_len - matched - 1]
                {
                    matched += 1;
                }
                let first = self.tokens[cont_start];
                let score = weight * matched as f32;
                if out
                    .iter()
                    .any(|c| c.source == source && c.tokens[0] == first && c.score >= score)
                {
                    pos = self.prev[pos];
                    continue;
                }
                let take_n = (self.tokens.len() - cont_start).min(depth_cap);
                let mut cand = SuffixCandidate {
                    source,
                    matched_len: matched as u8,
                    depth: take_n as u8,
                    tokens: [0; MAX_CONTINUATION],
                    score,
                };
                cand.tokens[..take_n]
                    .copy_from_slice(&self.tokens[cont_start..cont_start + take_n]);
                if push_candidate(out, cand) {
                    emitted += 1;
                }
            }
            pos = self.prev[pos];
        }
    }
}

/// Queries session, online, and optional shared workspace indexes and merges their
/// continuations by weighted score.
pub struct MultiSourceSuffix {
    session: SessionSuffixIndex,
    online: SessionSuffixIndex,
    workspace: Option<Arc<WorkspaceSuffixIndex>>,
    config: SuffixConfig,
}

impl fmt::Debug for MultiSourceSuffix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MultiSourceSuffix")
            .field("session", &self.session)
            .field("online", &self.online)
            .field("workspace", &self.workspace)
            .field("config", &self.config)
            .finish()
    }
}

impl Default for MultiSourceSuffix {
    fn default() -> Self {
        Self::new()
    }
}

impl MultiSourceSuffix {
    pub fn new() -> Self {
        Self {
            session: SessionSuffixIndex::new(),
            online: SessionSuffixIndex::new(),
            workspace: None,
            config: SuffixConfig::default(),
        }
    }

    pub fn with_workspace(workspace: Arc<WorkspaceSuffixIndex>) -> Self {
        let mut suffix = Self::new();
        suffix.workspace = Some(workspace);
        suffix
    }

    pub fn with_config(mut self, config: SuffixConfig) -> Self {
        self.config = config;
        self
    }

    pub fn set_config(&mut self, config: SuffixConfig) {
        self.config = config;
    }

    pub fn config(&self) -> &SuffixConfig {
        &self.config
    }

    pub fn set_workspace(&mut self, workspace: Option<Arc<WorkspaceSuffixIndex>>) {
        self.workspace = workspace;
    }

    pub fn workspace(&self) -> Option<&Arc<WorkspaceSuffixIndex>> {
        self.workspace.as_ref()
    }

    pub fn session(&self) -> &SessionSuffixIndex {
        &self.session
    }

    pub fn session_mut(&mut self) -> &mut SessionSuffixIndex {
        &mut self.session
    }

    pub fn online(&self) -> &SessionSuffixIndex {
        &self.online
    }

    pub fn online_mut(&mut self) -> &mut SessionSuffixIndex {
        &mut self.online
    }

    pub fn push_session_tokens(&mut self, tokens: &[u32]) {
        self.session.push_tokens(tokens);
    }

    pub fn push_online_tokens(&mut self, tokens: &[u32]) {
        self.online.push_tokens(tokens);
    }

    /// Queries every configured source and fills `out` with up to `max_branches`
    /// candidates, deduplicated by first continuation token and ordered by weighted
    /// score (source priority breaks ties). The hot path does not allocate once `out`
    /// has capacity for `3 * max_branches`.
    pub fn query_into(
        &self,
        context_tail: &[u32],
        max_branches: usize,
        max_depth: usize,
        scratch: &mut SuffixQueryScratch,
        out: &mut Vec<SuffixCandidate>,
    ) {
        out.clear();
        if max_branches == 0 || max_depth == 0 || context_tail.len() < 2 {
            return;
        }
        self.session.collect_into(
            SuffixSource::Session,
            self.config.weight(SuffixSource::Session),
            context_tail,
            max_branches,
            max_depth,
            out,
        );
        self.online.collect_into(
            SuffixSource::Online,
            self.config.weight(SuffixSource::Online),
            context_tail,
            max_branches,
            max_depth,
            out,
        );
        if let Some(workspace) = &self.workspace {
            workspace.collect_into(
                SuffixSource::Workspace,
                self.config.weight(SuffixSource::Workspace),
                context_tail,
                max_branches,
                max_depth,
                scratch,
                out,
            );
        }

        let config = &self.config;
        out.sort_unstable_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| {
                    config
                        .priority_rank(a.source)
                        .cmp(&config.priority_rank(b.source))
                })
                .then_with(|| b.matched_len.cmp(&a.matched_len))
        });

        // Deduplicate branches that start with the same token across sources.
        let mut kept = 0usize;
        for i in 0..out.len() {
            let cand = out[i];
            if out[..kept].iter().any(|c| c.tokens[0] == cand.tokens[0]) {
                continue;
            }
            out[kept] = cand;
            kept += 1;
        }
        out.truncate(kept.min(max_branches));
    }
}
