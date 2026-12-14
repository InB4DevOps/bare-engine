//! Native two-pass SoloSpec with NVIDIA's Qwen3.8 LiteTree head.
//! Only the draft pass sees the adapter and the bidirectional mask block.
use super::*;
use crate::{DType, SafetensorsArchive};
use bare_cuda::kernels::InklingKernels;
use bare_cuda::qwen35_kernels::solo::*;
use sha2::{Digest, Sha256};

const BLOCK: usize = 32;
const K: usize = 20;
pub(super) const MASK: u32 = 248063;
const ADAPTER_HASH: &str = "a8c07111557f60dbfb6fa4e1bece2b190c51642e7afb17a08d4fa15d354b4036";
const HEAD_HASH: &str = "7d72bf77a43307689bc143a4146c797711ee59ba44f6830c8f2e330d83b8a43f";
const EMBED_HASH: &str = "a158f24c6ad72736067768b4255e70a384e2e931f601b12f853e98ce83ec6bbe";
const SCORE_BYTES: usize = BLOCK * VOCAB * 4;
// Append one packed recurrence instruction per node to the attention paths.
const PATH_WORDS: usize = BLOCK * (BLOCK + 1);
const PATH_BYTES: usize = (PATH_WORDS + BLOCK) * 4;
const DELTAS: usize = 48 * DELTA_BYTES;

fn check_hash(name: &str, data: &[u8], expected: &str) -> Result<(), String> {
    let hash = format!("{:x}", Sha256::digest(data));
    if hash != expected {
        return Err(format!(
            "SoloSpec {name} SHA-256 mismatch: expected {expected}, got {hash}"
        ));
    }
    Ok(())
}

pub(super) struct Pair {
    adapter: SafetensorsArchive,
    head: SafetensorsArchive,
    arena_bytes: usize,
}

impl Pair {
    pub(super) fn open(
        path: &Path,
        binding: &Qwen35Binding,
        plan: &mut MemoryEstimate,
    ) -> Result<Self, String> {
        // Bind the scale, mask recipe and scorer geometry to the released pair.
        for (file, hash) in [
            (
                "adapter_config.json",
                "614342c0c09ffa0d1c029a15606735abc4a1e4472df92ec05c638af7c3242b9c",
            ),
            (
                "litetree/config.json",
                "29129f46ec432d16d4aeb2cdcf5157fb009ddbca275458ddf47e9e6d58faaaf9",
            ),
        ] {
            let name = file;
            let file = path.join(file);
            let bytes = std::fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
            check_hash(name, &bytes, hash)?;
        }
        let adapter = SafetensorsArchive::open(path.join("adapter_model.safetensors"))?;
        let head = SafetensorsArchive::open(path.join("litetree/head.safetensors"))?;
        check_hash("adapter", adapter.raw_file_slice(), ADAPTER_HASH)?;
        check_hash("LiteTree", head.raw_file_slice(), HEAD_HASH)?;
        check_hash(
            "target embedding",
            binding.tensor(binding.weights().embed).view.data,
            EMBED_HASH,
        )?;
        // The large projection matrices are narrowed on upload. Reserve one
        // aligned arena and bound peak staging by the largest Wh/Wu/Wv matrix.
        let mut arena_bytes = 0usize;
        for archive in [&adapter, &head] {
            for name in archive.names() {
                let view = archive.get(name)?;
                view.expect_dtype(DType::F32)?;
                let bf16 = std::ptr::eq(archive, &adapter) || PROJECTIONS.contains(&name);
                arena_bytes += (view.numel() * if bf16 { 2 } else { 4 }).next_multiple_of(256);
            }
        }
        plan.total_bytes += [
            arena_bytes,
            SCORE_BYTES,
            DELTAS,
            PATH_BYTES,
            WORK_BYTES,
            TOP_BYTES,
            LATTICE_BYTES,
        ]
        .iter()
        .map(|n| n.next_multiple_of(256) as u64)
        .sum::<u64>();
        plan.upload_peak_bytes = plan
            .upload_peak_bytes
            .max(plan.total_bytes + (512 * HIDDEN * 2) as u64);
        Ok(Self {
            adapter,
            head,
            arena_bytes,
        })
    }

    pub(super) fn load(self, e: &Qwen35Engine) -> Result<Solo, String> {
        let alloc = |n| DeviceBuffer::alloc(n).map_err(cuda);
        let managed = |n| DeviceBuffer::alloc_managed(n).map_err(cuda);
        let arena = alloc(self.arena_bytes)?;
        let mut offset = 0;
        let mut upload =
            |archive: &SafetensorsArchive, name: &str, narrow: bool| -> Result<u64, String> {
                let view = archive.get(name)?;
                let converted;
                let bytes = if narrow {
                    converted = view
                        .data
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&x| {
                            let bits = u32::from_le_bytes(x);
                            ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16
                        })
                        .map(u16::to_le_bytes)
                        .collect::<Vec<_>>();
                    converted.as_flattened()
                } else {
                    view.data
                };
                let ptr = arena.as_device_ptr() + offset as u64;
                offset += bytes.len().next_multiple_of(256);
                if offset > self.arena_bytes {
                    return Err("SoloSpec arena overflow".into());
                }
                copy_to_device_sync(ptr, bytes).map_err(cuda)?;
                Ok(ptr)
            };
        let mut lora = [[0; 2]; LAYERS];
        for (i, layer) in e.weights.layers.iter().enumerate() {
            let proj = match layer.attention {
                Attention::Linear(_) => "linear_attn.out_proj",
                Attention::Full(_) => "self_attn.o_proj",
            };
            for (slot, (side, shape)) in [("A", [128, 6144]), ("B", [5120, 128])].iter().enumerate()
            {
                let name = format!("base_model.model.model.layers.{i}.{proj}.lora_{side}.weight");
                self.adapter.get(&name)?.expect_shape(shape)?;
                lora[i][slot] = upload(&self.adapter, &name, true)?;
            }
        }
        let mut projections = [0; 4];
        for (ptr, name) in projections.iter_mut().zip(PROJECTIONS) {
            *ptr = upload(&self.head, name, true)?;
        }
        let mut head = [0; 13];
        for (ptr, name) in head.iter_mut().zip([
            "M.weight",
            "T",
            "Wm.weight",
            "bn",
            "eq",
            "g",
            "gh",
            "log_a",
            "mlp.0.bias",
            "mlp.0.weight",
            "mlp.2.bias",
            "mlp.2.weight",
            "q.weight",
        ]) {
            *ptr = upload(&self.head, name, false)?;
        }
        Ok(Solo {
            graphs: std::array::from_fn(|_| (0..LAYERS).map(|_| Default::default()).collect()),
            dense: InklingKernels::load().map_err(cuda)?,
            _arena: arena,
            lora,
            projections,
            head,
            scores: managed(SCORE_BYTES)?,
            paths: managed(PATH_BYTES)?,
            deltas: alloc(DELTAS)?,
            work: alloc(WORK_BYTES)?,
            top: managed(TOP_BYTES)?,
            lattice: managed(LATTICE_BYTES)?,
            block: None,
            proposed: 0,
            accepted: 0,
        })
    }
}

const PROJECTIONS: [&str; 4] = ["Wu.weight", "Wv.weight", "w.weight", "Wh.weight"];

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Pass {
    Draft,
    Verify,
}

struct Tree {
    tokens: Vec<u32>,
    // Depth, followed by the indices from root through this node, inclusive.
    paths: [[u32; BLOCK + 1]; BLOCK],
}

impl Tree {
    fn new(root: u32) -> Self {
        Self {
            tokens: vec![root],
            paths: [[0; BLOCK + 1]; BLOCK],
        }
    }
    fn push(&mut self, parent: usize, token: u32) {
        let node = self.tokens.len();
        self.tokens.push(token);
        let mut path = self.paths[parent];
        path[0] += 1;
        path[path[0] as usize + 1] = node as u32;
        self.paths[node] = path;
    }

    // Visit smaller subtrees first, then let the largest child overwrite
    // its parent's state. Each extra slot at least halves the subtree size:
    // 32 -> 15 -> 7 -> 3 -> 1. Keep original node IDs for attention and KV.
    fn recurrence_order(&self) -> [u32; BLOCK] {
        let mut children: [Vec<usize>; BLOCK] = std::array::from_fn(|_| Vec::new());
        let mut size = [1; BLOCK];
        for node in (1..BLOCK).rev() {
            let path = &self.paths[node];
            let parent = path[path[0] as usize] as usize;
            children[parent].push(node);
            size[parent] += size[node];
        }
        let mut stack = vec![(0, 0u8, 0u8)];
        std::array::from_fn(|_| {
            let (node, src, dst) = stack.pop().unwrap();
            let kids = &mut children[node];
            kids.sort_unstable_by_key(|&child| size[child]);
            for (i, &child) in kids.iter().rev().enumerate() {
                stack.push((child, dst, dst + u8::from(i != 0)));
            }
            u32::from_le_bytes([node as u8, src, dst, 0])
        })
    }

    fn build(root: u32, ids: &[u32], scores: &[f32]) -> Result<Self, String> {
        if !scores.iter().all(|v| v.is_finite()) {
            return Err("non-finite LiteTree scores".into());
        }
        let mut tree = Self::new(root);
        let mut cumulative = [0f64; BLOCK];
        let mut slots = [K; BLOCK];
        let mut used = [0u32; BLOCK];
        for node in 1..BLOCK {
            // Strict comparison visits tied edges in parent, then rank order.
            let mut best = (f64::NEG_INFINITY, 0, 0);
            for p in 0..node {
                let row = tree.paths[p][0] as usize;
                let start = (row * (K + 1) + slots[p]) * K;
                for rank in 0..K {
                    if used[p] & (1 << rank) == 0 {
                        let score = cumulative[p] + f64::from(scores[start + rank]);
                        if score > best.0 {
                            best = (score, p, rank);
                        }
                    }
                }
            }
            let (score, p, rank) = best;
            cumulative[node] = score;
            slots[node] = rank;
            used[p] |= 1 << rank;
            tree.push(p, ids[tree.paths[p][0] as usize * K + rank]);
        }
        Ok(tree)
    }
}

struct Verified {
    start: usize,
    tree: Tree,
    winners: [u32; BLOCK],
    path: Vec<usize>,
}

pub(super) struct Solo {
    pub(super) graphs: [Vec<std::sync::OnceLock<bare_cuda::CudaGraphExec>>; 2],
    dense: InklingKernels,
    _arena: DeviceBuffer,
    lora: [[u64; 2]; LAYERS],
    projections: [u64; 4],
    head: [u64; 13],
    scores: DeviceBuffer,
    paths: DeviceBuffer,
    deltas: DeviceBuffer,
    work: DeviceBuffer,
    top: DeviceBuffer,
    lattice: DeviceBuffer,
    block: Option<Verified>,
    proposed: usize,
    accepted: usize,
}

impl Solo {
    pub(super) fn clear(&mut self) {
        self.block = None;
        self.proposed = 0;
        self.accepted = 0;
    }
    pub(super) fn paths(&self, pass: Pass) -> u64 {
        if pass == Pass::Draft {
            0
        } else {
            self.paths.as_device_ptr()
        }
    }
    pub(super) fn recurrence_order(&self) -> u64 {
        self.paths.as_device_ptr() + (PATH_WORDS * 4) as u64
    }
    pub(super) fn delta(&self, layer: usize) -> u64 {
        self.deltas.as_device_ptr() + (layer * DELTA_BYTES) as u64
    }
    pub(super) fn logits_at(&self, position: usize) -> Option<&[f32]> {
        let block = self.block.as_ref()?;
        let node = *block.path.get(position.checked_sub(block.start + 1)?)?;
        // Verification synchronizes before publishing; the next write
        // requires a mutable borrow and discards this block first.
        Some(unsafe { &self.scores.as_host_slice::<f32>()[node * VOCAB..(node + 1) * VOCAB] })
    }
}

impl Chunk<'_> {
    pub(super) fn add_lora(&self, layer: usize, gated: u64) -> Result<(), CudaError> {
        if self.solo == Some(Pass::Draft) {
            let s = self.e.solo.as_ref().unwrap();
            unsafe {
                self.e.kernels.solo_lora(
                    &self.e.stream,
                    &s.dense,
                    gated,
                    s.lora[layer],
                    self.branch,
                    self.scratch,
                )?;
            }
        }
        Ok(())
    }
}

impl Qwen35Engine {
    /// `None` when no SoloSpec weights are loaded. Each verification proposes
    /// every node except the root, including siblings off the accepted path.
    pub fn solospec_trees(&self) -> Option<usize> {
        self.solo.as_ref().map(|s| s.proposed / (BLOCK - 1))
    }

    pub fn solospec_counts(&self) -> (usize, usize) {
        self.solo
            .as_ref()
            .map_or((0, 0), |s| (s.proposed, s.accepted))
    }

    fn solo_forward(&self, ids: &[u32], pass: Pass) -> Result<(), String> {
        let s = self.solo.as_ref().unwrap();
        let mut chunk = Chunk::new(self, BLOCK);
        chunk.solo = Some(pass);
        chunk.target(
            ids,
            self.position,
            false,
            LastLayerRows::All,
            &[],
            &mut |_, _| Ok(()),
        )?;
        chunk
            .norm(self.weights.final_norm, Some(chunk.branch))
            .map_err(cuda)?;
        let skip = usize::from(pass == Pass::Draft);
        let hidden = chunk.normed + skip as u64 * draft::ROW;
        unsafe {
            self.kernels
                .project_target(
                    &self.stream,
                    Some(hidden),
                    self.weights.lm_head.device(self),
                    (BLOCK - skip) as u32,
                    HIDDEN as u32,
                    VOCAB as u32,
                    chunk.scratch,
                    ProjectionOutput::LogitsF32(s.scores.as_device_ptr()),
                )
                .map_err(cuda)?;
            if pass == Pass::Draft {
                self.kernels
                    .solo_scores(
                        &self.stream,
                        &s.dense,
                        s.projections,
                        s.head,
                        self.ptr(self.weights.embed),
                        hidden,
                        s.scores.as_device_ptr(),
                        ids[0],
                        s.work.as_device_ptr(),
                        s.top.as_device_ptr(),
                        s.lattice.as_device_ptr(),
                    )
                    .map_err(cuda)?;
            } else {
                s.dense
                    .argmax_rows_strided(
                        &self.stream,
                        BLOCK as u32,
                        s.scores.as_device_ptr(),
                        self.sampleable_vocab as i32,
                        VOCAB as i32,
                        s.work.as_device_ptr(),
                    )
                    .map_err(cuda)?;
            }
        }
        self.stream.synchronize().map_err(cuda)
    }

    fn draft_solo(&self, root: u32) -> Result<Tree, String> {
        let mut ids = [MASK; BLOCK];
        ids[0] = root;
        self.solo_forward(&ids, Pass::Draft)?;
        let s = self.solo.as_ref().unwrap();
        // Managed results are ready after solo_forward's synchronization.
        let top = unsafe { s.top.as_host_slice::<u32>() };
        let scores = unsafe { s.lattice.as_host_slice::<f32>() };
        let tokens: Vec<_> = top
            .as_chunks::<TOP_WORDS>()
            .0
            .iter()
            .flat_map(|row| row[..K].iter().copied())
            .collect();
        if tokens.iter().any(|&id| id == MASK || id as usize >= VOCAB) {
            return Err("invalid SoloSpec candidate".into());
        }
        Tree::build(root, &tokens, scores)
    }

    fn verify_solo(&mut self, tree: Tree, remaining: usize) -> Result<(), String> {
        let s = self.solo.as_mut().unwrap();
        // The draft synchronization also completed the previous path commit.
        let (paths, order) = unsafe { s.paths.as_host_slice_mut::<u32>() }.split_at_mut(PATH_WORDS);
        paths.copy_from_slice(tree.paths.as_flattened());
        order.copy_from_slice(&tree.recurrence_order());
        self.solo_forward(&tree.tokens, Pass::Verify)?;
        let s = self.solo.as_mut().unwrap();
        let mut bytes = [[0; 4]; BLOCK];
        copy_from_device_sync(bytes.as_flattened_mut(), s.work.as_device_ptr()).map_err(cuda)?;
        let winners = bytes.map(u32::from_ne_bytes);
        let mut path = vec![0];
        while path.len() < remaining {
            let parent = *path.last().unwrap();
            if is_generation_eos(winners[parent]) {
                break;
            }
            let Some(child) = (parent + 1..BLOCK).find(|&node| {
                let p = &tree.paths[node];
                p[p[0] as usize] as usize == parent && tree.tokens[node] == winners[parent]
            }) else {
                break;
            };
            path.push(child);
        }
        s.proposed += BLOCK - 1;
        s.accepted += path.len() - 1;
        s.block = Some(Verified {
            start: self.position,
            tree,
            winners,
            path,
        });
        Ok(())
    }

    // The logical cursor may stop anywhere (EOS, caller cancellation or
    // a forced token). Replay only consumed delta factors, never rejected KV.
    pub(super) fn finish_solo_block(&mut self) -> Result<(), String> {
        let Some(s) = &mut self.solo else {
            return Ok(());
        };
        let Some(block) = s.block.take() else {
            return Ok(());
        };
        let count = self.position - block.start;
        if count == 0 {
            return Ok(());
        }
        let last = block.path[count - 1];
        unsafe {
            self.kernels
                .solo_commit(
                    &self.stream,
                    s.deltas.as_device_ptr(),
                    self.matrices.as_device_ptr(),
                    self.histories.as_device_ptr(),
                    self.kv.as_device_ptr(),
                    self.capacity as u32,
                    block.start as u32,
                    s.paths.as_device_ptr() + (last * (BLOCK + 1) * 4) as u64,
                )
                .map_err(cuda)
        }
    }

    pub(super) fn solo_step(&mut self, token: u32, remaining: usize) -> Result<u32, String> {
        if !self.valid
            || self.position == 0
            || self.position >= self.capacity
            || token as usize >= self.sampleable_vocab
        {
            return Err("invalid Qwen SoloSpec decode position or token".into());
        }
        if let Some(b) = &self.solo.as_ref().unwrap().block {
            if let Some(&node) = b.path.get(self.position - b.start) {
                if b.tree.tokens[node] == token {
                    self.position += 1;
                    return Ok(b.winners[node]);
                }
            }
        }
        if remaining < 2 || self.capacity - self.position < BLOCK {
            return self.decode_step(token);
        }
        self.ctx.set_current().map_err(cuda)?;
        self.valid = false;
        self.finish_solo_block()?;
        let tree = self.draft_solo(token)?;
        self.verify_solo(tree, remaining)?;
        self.position += 1;
        self.valid = true;
        Ok(self.solo.as_ref().unwrap().block.as_ref().unwrap().winners[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solo_recurrence_keeps_each_parent_live_in_five_slots() {
        // A chain, a fan, a full binary tree and two interleaved chains.
        for shape in 0..4 {
            let mut tree = Tree::new(0);
            let mut parents = [None; BLOCK];
            for (i, parent) in parents.iter_mut().enumerate().skip(1) {
                let p = match shape {
                    0 => i - 1,
                    1 => 0,
                    2 => (i - 1) / 2,
                    _ => i.saturating_sub(2),
                };
                *parent = Some(p);
                tree.push(p, i as u32);
            }
            let mut slots = [None; 5];
            let mut visited = [false; BLOCK];
            for step in tree.recurrence_order() {
                let [node, src, dst, _] = step.to_le_bytes().map(usize::from);
                assert!(!visited[node]);
                if node == 0 {
                    assert_eq!(src, 0);
                }
                assert_eq!(slots[src], parents[node]);
                slots[dst] = Some(node);
                visited[node] = true;
            }
            assert!(visited.into_iter().all(|v| v));
        }
    }

    #[test]
    fn solo_best_first_expands_siblings_and_breaks_ties_by_rank() {
        let ids: Vec<_> = (10..630).collect();
        let mut scores = vec![-100.; 31 * 21 * 20];
        scores[400..402].fill(-0.7);
        scores[420 + 3] = -0.5;
        scores[440 + 4] = -0.1;
        let tree = Tree::build(9, &ids, &scores).unwrap();
        assert_eq!(&tree.tokens[..5], &[9, 10, 11, 34, 33]);
        assert_eq!(&tree.paths[3][..4], &[2, 0, 2, 3]);
        assert_eq!(&tree.paths[4][..4], &[2, 0, 1, 4]);
        scores[400] = f32::NAN;
        assert!(Tree::build(9, &ids, &scores).is_err());
    }

    #[test]
    fn solo_rejects_mismatched_checkpoint() {
        assert!(check_hash("adapter", &[1, 2, 3], ADAPTER_HASH).is_err());
    }

    fn check_draft_distribution(e: &mut Qwen35Engine) {
        let embed = e.ptr(e.weights.embed);
        let s = e.solo.as_mut().unwrap();
        // The first row includes a padded LM-head ID. The second isolates
        // a tail too small to survive adding log(sum) to the row maximum.
        unsafe {
            let logits = s.scores.as_host_slice_mut::<f32>();
            for row in logits.as_chunks_mut::<VOCAB>().0 {
                row.fill(-50.);
                row[MASK as usize] = 100.;
                row[0] = 80.;
                row[4096] = 67.25;
            }
            logits[VOCAB - 1] = 80.;
            e.kernels
                .solo_scores(
                    &e.stream,
                    &s.dense,
                    s.projections,
                    s.head,
                    embed,
                    embed,
                    s.scores.as_device_ptr(),
                    0,
                    s.work.as_device_ptr(),
                    s.top.as_device_ptr(),
                    s.lattice.as_device_ptr(),
                )
                .unwrap();
        }
        e.stream.synchronize().unwrap();
        let top = unsafe { s.top.as_host_slice::<u32>() };
        let lp = f32::from_bits(top[K]);
        let sharp = f32::from_bits(top[TOP_WORDS + K]);
        assert!(
            (lp + std::f32::consts::LN_2).abs() < 2e-6
                && (sharp + (-12.75f32).exp().ln_1p()).abs() < 1e-7,
            "padded row log p={lp}, concentrated row log p={sharp}"
        );
        assert_eq!(&top[..2], &[0, VOCAB as u32 - 1]);
    }

    fn check_lora_projection(e: &Qwen35Engine) {
        let s = e.solo.as_ref().unwrap();
        // Use a contiguous slice of real BF16 embeddings as a 32x6144 input.
        let x = e.ptr(e.weights.embed);
        let bytes = BLOCK * 128 * 2;
        let reference = DeviceBuffer::alloc(bytes).unwrap();
        let branch = DeviceBuffer::alloc(BLOCK * HIDDEN * 2).unwrap();
        let (dst, branch_ptr) = (reference.as_device_ptr(), branch.as_device_ptr());
        let temp = s.work.as_device_ptr();
        copy_to_device_sync(branch_ptr, &vec![0; BLOCK * HIDDEN * 2]).unwrap();
        s.dense
            .linear_bf16_batched(&e.stream, x, s.lora[0][0], 32, 6144, 128, dst)
            .unwrap();
        unsafe {
            e.kernels
                .solo_lora(&e.stream, &s.dense, x, s.lora[0], branch_ptr, temp)
                .unwrap();
        }
        e.stream.synchronize().unwrap();
        let mut expected = vec![0; bytes];
        let mut got = vec![0; bytes];
        copy_from_device_sync(&mut expected, dst).unwrap();
        copy_from_device_sync(&mut got, temp).unwrap();
        assert_eq!(got.iter().zip(&expected).position(|(a, b)| a != b), None);
    }

    #[test]
    #[ignore = "requires GB10 and pinned Qwen and SoloSpec checkpoints"]
    fn solo_tree_logits_commit_reset_and_budget() {
        let dir = std::env::var("BARE_QWEN35_MODEL").unwrap();
        let pair = std::env::var("BARE_QWEN35_SOLOSPEC").unwrap();
        let ctx = CudaContext::primary(&bare_cuda::CudaDevice::get(0).unwrap()).unwrap();
        let mut e = Qwen35Engine::load_with_solospec(
            Path::new(&dir),
            ctx,
            &MemoryGuard::new(Default::default()),
            1344,
            Path::new(&pair),
        )
        .unwrap();
        check_lora_projection(&e);
        check_draft_distribution(&mut e);
        // Include a mixed cached/tree stripe and a tree spanning two
        // different attention split widths on the grouped draft path.
        for n in [13, 253, 257, 1053, 1277] {
            let prompt = vec![42; n];
            e.reset_caches().unwrap();
            e.prepare_generation(false);
            let mut ids = vec![e.prefill(&prompt).unwrap()];
            let mut logits = Vec::new();
            for _ in 0..10 {
                ids.push(e.greedy_step(*ids.last().unwrap(), 10).unwrap());
                logits.push(e.logits().to_vec());
            }
            assert_eq!(e.solospec_counts(), (0, 0));
            e.reset_caches().unwrap();
            assert_eq!(e.prefill(&prompt).unwrap(), ids[0]);
            // Force a non-contiguous path through siblings, then interrupt it.
            let mut tree = Tree::new(ids[0]);
            for i in 1usize..32 {
                let depth = i.div_ceil(2);
                tree.push(
                    i.saturating_sub(2),
                    if i % 2 == 0 { ids[depth.min(9)] } else { 77 },
                );
            }
            e.verify_solo(tree, 9).unwrap();
            let cached = e.solo.as_ref().unwrap().block.as_ref().unwrap();
            assert_eq!(&cached.path[..5], &[0, 2, 4, 6, 8]);
            for i in 0..5 {
                assert_eq!(e.greedy_step(ids[i], 9 - i).unwrap(), ids[i + 1]);
                assert_eq!(e.logits(), logits[i]);
            }
            assert_eq!(e.decode_step(ids[5]).unwrap(), ids[6]);
            assert_eq!(e.logits(), logits[5]);
            e.reset_caches().unwrap();
            let mut token = e.prefill(&prompt).unwrap();
            for i in 0..10 {
                token = e.greedy_step(token, 10 - i).unwrap();
                if n == 13 && i == 0 {
                    // First eight edges from NVIDIA's Triton scorer and
                    // build_tree on this prompt's draft inputs (f8fde52).
                    let tree = &e.solo.as_ref().unwrap().block.as_ref().unwrap().tree;
                    let edges: Vec<_> = (1..=8)
                        .map(|child| {
                            let p = tree.paths[child];
                            (p[p[0] as usize], tree.tokens[child])
                        })
                        .collect();
                    assert_eq!(
                        edges,
                        [
                            (0, 48758),
                            (1, 42),
                            (0, 42),
                            (2, 48758),
                            (3, 48758),
                            (2, 198),
                            (2, 42),
                            (1, 198)
                        ]
                    );
                }
                assert_eq!(token, ids[i + 1]);
                assert_eq!(e.logits(), logits[i]);
            }
            assert!(e.solospec_counts().0 > 0);
        }
        let prompt = [
            248045, 846, 198, 657, 799, 11247, 303, 279, 12570, 1785, 13, 248046, 198, 248045,
            74455, 198, 248068, 271, 248069, 271,
        ];
        for (limit, expected) in [(1, &[44][..]), (8, &[44, 1506, 248046])] {
            e.reset_caches().unwrap();
            let out =
                crate::generate_stream(&mut e, &prompt, limit, &Default::default(), &mut |_| true)
                    .unwrap();
            assert_eq!(out.token_ids, expected);
            assert_eq!(e.pos(), prompt.len() + expected.len() - 1);
            assert_eq!(e.solospec_counts().0 == 0, limit == 1);
        }
    }
}
