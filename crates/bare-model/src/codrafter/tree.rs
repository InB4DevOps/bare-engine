//! Wide-tree slot allocator (`M <= 64`, `u64` ancestor bitmask).
//!
//! Merges DFlash-2 neural tree candidates with [`SuffixCandidate`] continuations and
//! [`SessionCalibrator`] successors into a topological [`DraftTreeLayout`] that
//! satisfies the Phase 2 CUDA `Step` invariants:
//! - node `0` is the anchor root (`parent = -1`, `depth = 0`, `anc_mask = 1`);
//! - strict topological order (`0 <= parent[r] < r`);
//! - deduplicated children (no two nodes share `(parent, token)`);
//! - `anc_mask[r] = anc_mask[parent[r]] | (1 << r)` with
//!   `anc_mask[r].count_ones() == depth[r] + 1`;
//! - `rows <= max_nodes <= 64` and `depth[r] < 64`.

use super::calib::{CalibCandidate, SessionCalibrator};
use super::suffix::SuffixCandidate;

/// Origin of a node in the draft tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TreeProposalSource {
    Anchor,
    Neural,
    Suffix,
    Calib,
}

/// One node of the widened verification tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftTreeNode {
    pub token: u32,
    /// Parent row, or `-1` for the root anchor at row `0`.
    pub parent: i32,
    pub depth: u8,
    /// Bit `r` is set for every ancestor of this row plus this row itself.
    pub anc_mask: u64,
    pub source: TreeProposalSource,
}

/// One primary neural drafter proposal: a root-to-node token path and its score.
#[derive(Clone, Debug, PartialEq)]
pub struct TreeCandidate {
    /// Tokens from just after the anchor down to the candidate node.
    pub tokens: Vec<u32>,
    /// Higher scores are inserted first.
    pub score: f32,
}

impl TreeCandidate {
    pub fn new(tokens: impl Into<Vec<u32>>, score: f32) -> Self {
        Self {
            tokens: tokens.into(),
            score,
        }
    }
}

/// Tree assembly configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct TreeBuilderConfig {
    /// Total tree budget including the root (`2..=64`).
    pub max_nodes: usize,
    /// Maximum node depth (`1..=63`; values above 63 are clamped to 63).
    pub max_depth: usize,
    /// Maximum non-root nodes suffix continuations may insert.
    pub suffix_limit: usize,
    /// Maximum non-root nodes calibrator lookups may insert.
    pub calib_limit: usize,
    /// Maximum new children inserted per calibrator lookup.
    pub calib_per_node: usize,
}

impl Default for TreeBuilderConfig {
    fn default() -> Self {
        Self {
            max_nodes: 32,
            max_depth: 15,
            suffix_limit: 8,
            calib_limit: 4,
            calib_per_node: 2,
        }
    }
}

/// Complete wide-tree layout and provenance counters.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftTreeLayout {
    pub nodes: Vec<DraftTreeNode>,
    /// Non-root nodes created from neural drafter candidates.
    pub neural_slots: usize,
    /// Non-root nodes created from suffix candidates.
    pub suffix_slots: usize,
    /// Non-root nodes created from calibrator candidates.
    pub calib_slots: usize,
}

impl DraftTreeLayout {
    pub const MAX_NODES: usize = 64;

    pub fn rows(&self) -> usize {
        self.nodes.len()
    }

    pub fn root(&self) -> &DraftTreeNode {
        &self.nodes[0]
    }

    /// Checks every Phase 2 CUDA `Step` invariant and the provenance counters.
    pub fn validate_invariants(&self, max_nodes: usize) -> Result<(), String> {
        if !(2..=Self::MAX_NODES).contains(&max_nodes) {
            return Err(format!("max_nodes {max_nodes} must be in 2..=64"));
        }
        if self.nodes.is_empty() || self.nodes.len() > max_nodes {
            return Err(format!("rows {} outside 1..={max_nodes}", self.nodes.len()));
        }
        let root = &self.nodes[0];
        if root.parent != -1 || root.depth != 0 || root.anc_mask != 1 {
            return Err(String::from(
                "root node must have parent -1, depth 0, anc_mask 1",
            ));
        }
        if root.source != TreeProposalSource::Anchor {
            return Err(String::from("root node source must be Anchor"));
        }
        for (r, node) in self.nodes.iter().enumerate().skip(1) {
            if node.parent < 0 || node.parent as usize >= r {
                return Err(format!(
                    "node {r} parent {} violates topological order",
                    node.parent
                ));
            }
            let parent = &self.nodes[node.parent as usize];
            if node.depth == 0 || node.depth >= 64 {
                return Err(format!("node {r} depth {} out of range", node.depth));
            }
            if node.depth != parent.depth + 1 {
                return Err(format!(
                    "node {r} depth {} != parent depth {} + 1",
                    node.depth, parent.depth
                ));
            }
            let expected_mask = parent.anc_mask | (1u64 << r);
            if node.anc_mask != expected_mask {
                return Err(format!(
                    "node {r} anc_mask {:#x} != expected {expected_mask:#x}",
                    node.anc_mask
                ));
            }
            if u32::from(node.anc_mask.count_ones() as u8) != u32::from(node.depth) + 1 {
                return Err(format!(
                    "node {r} anc_mask popcount {} != depth {} + 1",
                    node.anc_mask.count_ones(),
                    node.depth
                ));
            }
            for earlier in &self.nodes[1..r] {
                if earlier.parent == node.parent && earlier.token == node.token {
                    return Err(format!(
                        "duplicate child token {} under parent {} at nodes {r} and another",
                        node.token, node.parent
                    ));
                }
            }
        }
        let count = |source: TreeProposalSource| {
            self.nodes
                .iter()
                .skip(1)
                .filter(|node| node.source == source)
                .count()
        };
        if count(TreeProposalSource::Neural) != self.neural_slots
            || count(TreeProposalSource::Suffix) != self.suffix_slots
            || count(TreeProposalSource::Calib) != self.calib_slots
        {
            return Err(String::from(
                "provenance counters do not match node sources",
            ));
        }
        if self.neural_slots + self.suffix_slots + self.calib_slots != self.nodes.len() - 1 {
            return Err(String::from(
                "provenance counters do not sum to non-root rows",
            ));
        }
        Ok(())
    }
}

struct TreeBuilder<'a> {
    nodes: Vec<DraftTreeNode>,
    context_tail: &'a [u32],
    max_nodes: usize,
    max_depth: usize,
}

impl<'a> TreeBuilder<'a> {
    fn new(context_tail: &'a [u32], max_nodes: usize, max_depth: usize) -> Self {
        let anchor = context_tail.last().copied().unwrap_or(0);
        Self {
            nodes: vec![DraftTreeNode {
                token: anchor,
                parent: -1,
                depth: 0,
                anc_mask: 1,
                source: TreeProposalSource::Anchor,
            }],
            context_tail,
            max_nodes,
            max_depth,
        }
    }

    fn find_child(&self, parent: usize, token: u32) -> Option<usize> {
        self.nodes
            .iter()
            .enumerate()
            .skip(1)
            .find(|(_, node)| node.parent == parent as i32 && node.token == token)
            .map(|(idx, _)| idx)
    }

    fn insert_child(
        &mut self,
        parent: usize,
        token: u32,
        source: TreeProposalSource,
        total_cap: usize,
    ) -> Option<usize> {
        if let Some(existing) = self.find_child(parent, token) {
            return Some(existing);
        }
        if self.nodes.len() >= self.max_nodes || self.nodes.len() >= total_cap {
            return None;
        }
        let parent_node = self.nodes[parent];
        let depth = parent_node.depth.checked_add(1)?;
        if depth as usize > self.max_depth || depth >= 64 {
            return None;
        }
        let row = self.nodes.len();
        let anc_mask = parent_node.anc_mask | (1u64 << row);
        self.nodes.push(DraftTreeNode {
            token,
            parent: parent as i32,
            depth,
            anc_mask,
            source,
        });
        Some(row)
    }

    fn insert_path_from_root(
        &mut self,
        tokens: &[u32],
        source: TreeProposalSource,
        total_cap: usize,
    ) -> usize {
        let mut parent = 0usize;
        let mut created = 0usize;
        for &token in tokens {
            let before = self.nodes.len();
            let Some(next) = self.insert_child(parent, token, source, total_cap) else {
                break;
            };
            if self.nodes.len() > before {
                created += 1;
            }
            parent = next;
        }
        created
    }

    fn prev2_for_context_at(&self, node_idx: usize) -> u32 {
        let node = &self.nodes[node_idx];
        if node.parent >= 0 {
            self.nodes[node.parent as usize].token
        } else if self.context_tail.len() >= 2 {
            self.context_tail[self.context_tail.len() - 2]
        } else {
            0
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn add_calib_children(
        &mut self,
        parent: usize,
        drafted: u32,
        calibrator: &SessionCalibrator,
        per_node: usize,
        total_cap: usize,
        out: &mut Vec<CalibCandidate>,
    ) -> usize {
        if per_node == 0 {
            return 0;
        }
        let prev1 = self.nodes[parent].token;
        let prev2 = self.prev2_for_context_at(parent);
        calibrator.lookup_node(prev2, prev1, drafted, out);
        let mut created = 0usize;
        for candidate in out.iter() {
            if created >= per_node || self.nodes.len() >= total_cap {
                break;
            }
            if self.find_child(parent, candidate.token).is_some() {
                continue;
            }
            let before = self.nodes.len();
            if self
                .insert_child(
                    parent,
                    candidate.token,
                    TreeProposalSource::Calib,
                    total_cap,
                )
                .is_none()
            {
                break;
            }
            if self.nodes.len() > before {
                created += 1;
            }
        }
        created
    }
}

fn sorted_by_score<T, F: Fn(&T) -> f32>(items: &[T], score: F) -> Vec<usize> {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_unstable_by(|&a, &b| score(&items[b]).total_cmp(&score(&items[a])));
    order
}

/// Builds a wide draft tree from neural, suffix, and calibrator proposals.
///
/// `context_tail` ends at the anchor token (root). Neural and suffix paths are inserted
/// root-first; spare slots are supplemented by calibrator successors and corrections
/// for every existing node. Returns an error only for an invalid configuration
/// (`max_nodes` outside `2..=64` or `max_depth == 0`).
pub fn build_draft_tree(
    config: &TreeBuilderConfig,
    context_tail: &[u32],
    neural_candidates: &[TreeCandidate],
    suffix_candidates: &[SuffixCandidate],
    calibrator: Option<&SessionCalibrator>,
) -> Result<DraftTreeLayout, String> {
    if !(2..=DraftTreeLayout::MAX_NODES).contains(&config.max_nodes) {
        return Err(format!("max_nodes {} must be in 2..=64", config.max_nodes));
    }
    if config.max_depth == 0 {
        return Err(String::from("max_depth must be at least 1"));
    }
    let max_nodes = config.max_nodes;
    let max_depth = config.max_depth.min(63);
    let max_non_root = max_nodes - 1;
    let suffix_limit = config.suffix_limit.min(max_non_root);
    let calib_limit = config.calib_limit.min(max_non_root);
    let reserve = suffix_limit.saturating_add(calib_limit).min(max_non_root);
    let neural_cap = max_nodes - reserve;

    let neural_order = sorted_by_score(neural_candidates, |c| c.score);
    let suffix_order = sorted_by_score(suffix_candidates, |c| c.score);

    let mut builder = TreeBuilder::new(context_tail, max_nodes, max_depth);
    let mut neural_slots = 0usize;
    let mut suffix_slots = 0usize;
    let mut calib_slots = 0usize;

    // Primary neural draft fills its non-reserved share first.
    for &idx in &neural_order {
        if builder.nodes.len() >= neural_cap {
            break;
        }
        let candidate = &neural_candidates[idx];
        if candidate.tokens.is_empty() {
            continue;
        }
        neural_slots += builder.insert_path_from_root(
            &candidate.tokens,
            TreeProposalSource::Neural,
            neural_cap,
        );
    }

    // Suffix continuations claim their reserved slots (sharing existing prefixes).
    if suffix_limit > 0 && !suffix_candidates.is_empty() {
        let stage_cap = max_nodes.min(builder.nodes.len() + suffix_limit);
        for &idx in &suffix_order {
            if builder.nodes.len() >= stage_cap || suffix_slots >= suffix_limit {
                break;
            }
            let candidate = &suffix_candidates[idx];
            let tokens = candidate.tokens();
            if tokens.is_empty() {
                continue;
            }
            suffix_slots +=
                builder.insert_path_from_root(tokens, TreeProposalSource::Suffix, stage_cap);
        }
    }

    // Mechanism B candidates fill spare slots and add rejection corrections.
    if let Some(calibrator) = calibrator {
        if calib_limit > 0 && config.calib_per_node > 0 {
            let start_len = builder.nodes.len();
            let stage_cap = max_nodes.min(start_len + calib_limit);
            let mut calib_out = Vec::with_capacity(9);
            if start_len == 1 {
                calib_slots += builder.add_calib_children(
                    0,
                    0,
                    calibrator,
                    config.calib_per_node,
                    stage_cap,
                    &mut calib_out,
                );
            } else {
                for r in 1..start_len {
                    if builder.nodes.len() >= stage_cap {
                        break;
                    }
                    let parent = builder.nodes[r].parent as usize;
                    let drafted = builder.nodes[r].token;
                    calib_slots += builder.add_calib_children(
                        parent,
                        drafted,
                        calibrator,
                        config.calib_per_node,
                        stage_cap,
                        &mut calib_out,
                    );
                }
            }
        }
    }

    // Any unused suffix/calib reservation goes back to the primary drafter.
    if builder.nodes.len() < max_nodes {
        for &idx in &neural_order {
            if builder.nodes.len() >= max_nodes {
                break;
            }
            let candidate = &neural_candidates[idx];
            if candidate.tokens.is_empty() {
                continue;
            }
            neural_slots += builder.insert_path_from_root(
                &candidate.tokens,
                TreeProposalSource::Neural,
                max_nodes,
            );
        }
    }

    let layout = DraftTreeLayout {
        nodes: builder.nodes,
        neural_slots,
        suffix_slots,
        calib_slots,
    };
    debug_assert!(layout.validate_invariants(max_nodes).is_ok());
    Ok(layout)
}
