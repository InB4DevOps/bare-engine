//! Short-range proposal model built from this request's verifier rows.
//! Only IDs and probabilities survive; no KV, recurrent state or logits
//! from another branch can become live by following these edges.
use super::{Tree, Verified, BLOCK, K, MASK, TOP_WORDS};
use std::collections::{BTreeMap, VecDeque};

const WINDOW: usize = 4096;
const KEEP: usize = 12;

struct Row {
    choices: [(u32, f32); KEEP],
    mass: f32,
}

// Keep keys contiguous for cheap reverse scans, independent of vocabulary size.
#[derive(Default)]
pub(super) struct Transitions {
    keys: VecDeque<u32>,
    rows: VecDeque<Row>,
}

impl Transitions {
    pub(super) const BYTES: usize = WINDOW * (size_of::<u32>() + size_of::<Row>());

    pub(super) fn clear(&mut self) {
        self.keys.clear();
        self.rows.clear();
    }

    pub(super) fn record(&mut self, tokens: &[u32], top: &[u32], vocab: usize) {
        for (&key, data) in tokens.iter().zip(top.as_chunks::<TOP_WORDS>().0) {
            let mut row = Row {
                choices: [(0, 0.); KEEP],
                mass: 0.,
            };
            for (i, slot) in row.choices.iter_mut().enumerate() {
                let id = data[i];
                let p = f32::from_bits(data[K + i]).exp();
                if (id as usize) < vocab && id != MASK && p.is_finite() {
                    *slot = (id, p);
                    row.mass += p;
                }
            }
            if row.mass > 0. {
                if self.keys.len() == WINDOW {
                    self.keys.pop_front();
                    self.rows.pop_front();
                }
                self.keys.push_back(key);
                self.rows.push_back(row);
            }
        }
    }

    fn matching(&self, id: u32) -> impl Iterator<Item = &Row> {
        self.keys
            .iter()
            .enumerate()
            .rev()
            .filter(move |&(_, &key)| key == id)
            .map(|(i, _)| &self.rows[i])
    }

    pub(super) fn propose(&self, history: &[u32], block: &Verified) -> Option<Tree> {
        let history = &history[history.len().saturating_sub(WINDOW)..];
        let root = *history.last()?;
        if self.keys.is_empty() {
            return None;
        }
        // Off-path predictions at the corresponding future position give
        // the token transitions a weak, context-dependent prior. Use the
        // newest distribution for each ID, even if it spans several depths.
        let mut prior: [Vec<&Row>; BLOCK] = std::array::from_fn(|_| Vec::new());
        for (&id, path) in block.tree.tokens.iter().zip(&block.tree.paths) {
            if let Some(depth) = (path[0] as usize).checked_sub(block.path.len()) {
                if let Some(row) = self.matching(id).next() {
                    prior[depth].push(row);
                }
            }
        }
        let mut tree = Tree::new(root);
        let mut queue = Vec::new();
        let mut probability = 1.;
        for node in 0..BLOCK - 1 {
            let id = tree.tokens[node];
            let path = &tree.paths[node];
            let depth = path[0] as usize;
            let mut weights = BTreeMap::<u32, f32>::new();
            let rows: Vec<_> = self.matching(id).take(4).collect();
            for (age, row) in rows.iter().enumerate() {
                let recency = if age == 0 { 4. } else { 1. };
                for &(token, p) in &row.choices {
                    if p > 0. {
                        *weights.entry(token).or_default() +=
                            recency * p / (rows.len() as f32 * row.mass);
                    }
                }
            }
            // Boost longer suffix matches in the consumed text, including
            // matches spanning the root and the proposed parent chain.
            let matches: Vec<_> = history[..history.len() - 1]
                .iter()
                .enumerate()
                .filter_map(|(i, &x)| (x == id).then_some(i))
                .collect();
            for &i in &matches {
                let mut weight = 0.15 / matches.len() as f32;
                for j in 1..=4.min(i).min(history.len() - 1 + depth) {
                    let prev = if j <= depth {
                        tree.tokens[path[1 + depth - j] as usize]
                    } else {
                        history[history.len() - 1 + depth - j]
                    };
                    if history[i - j] != prev {
                        break;
                    }
                    weight += 0.15 * (1 << (j - 1)) as f32;
                }
                *weights.entry(history[i + 1]).or_default() += weight;
            }
            for row in &prior[depth] {
                for &(token, p) in &row.choices {
                    if p > 0. {
                        *weights.entry(token).or_default() += 0.5 * p / prior[depth].len() as f32;
                    }
                }
            }
            // Reserve mass for unseen transitions and discount each extra
            // hop: a short, broad tree covers more plausible root choices.
            let total = weights.values().sum::<f32>() + 0.5;
            for (token, weight) in weights {
                queue.push((0.5 * probability * weight / total, node, token));
            }
            // At most this many edges can still fit. Discard the rest
            // before expanding another parent, even for high fan-out text.
            let remaining = BLOCK - tree.tokens.len();
            let rank = |&(score, parent, token): &(f32, usize, u32)| {
                // Scores are nonnegative, so bits have the same ordering.
                (score.to_bits(), parent, token)
            };
            if queue.len() > remaining {
                queue.select_nth_unstable_by_key(remaining, |edge| std::cmp::Reverse(rank(edge)));
                queue.truncate(remaining);
            }
            let best = queue
                .iter()
                .enumerate()
                .max_by_key(|(_, edge)| rank(edge))?
                .0;
            let (score, parent, token) = queue.swap_remove(best);
            tree.push(parent, token);
            probability = score;
        }
        Some(tree)
    }
}

#[test]
fn solo_evicts_old_rows_even_when_every_new_key_is_identical() {
    let mut transitions = Transitions::default();
    let mut row = [MASK; TOP_WORDS];
    row[0] = 3;
    row[K] = 0f32.to_bits();
    transitions.record(&[2], &row, 100);
    assert!(transitions.matching(2).next().is_some());
    for _ in 0..WINDOW {
        transitions.record(&[3], &row, 100);
    }
    assert!(transitions.matching(2).next().is_none());
    assert_eq!(transitions.matching(3).count(), WINDOW);
}
