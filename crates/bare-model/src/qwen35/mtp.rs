use super::{config::*, weights::aligned, MemoryEstimate};
use crate::{DType, SafetensorsArchive};
use std::path::Path;

pub const MTP_FILE: &str = "model_mtp.safetensors";
pub const MAX_MTP_DEPTH: usize = 3;

pub fn parse_mtp_depth(value: &str) -> Result<usize, String> {
    value
        .parse::<usize>()
        .ok()
        .filter(|n| (1..=MAX_MTP_DEPTH).contains(n))
        .ok_or_else(|| format!("MTP draft depth must be 1..={MAX_MTP_DEPTH}, got {value:?}"))
}
const Q: usize = QUERY_HEADS * HEAD_DIM;
const KV: usize = KV_HEADS * HEAD_DIM;

#[derive(Clone, Copy)]
pub(super) struct MtpOffsets {
    pub fc: u64,
    pub embed_norm: u64,
    pub hidden_norm: u64,
    pub input_norm: u64,
    pub post_norm: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub o: u64,
    pub gate: u64,
    pub up: u64,
    pub down: u64,
    pub norm: u64,
}

pub struct MtpBinding {
    pub(super) archive: SafetensorsArchive,
    pub(super) tensors: Vec<(String, u64)>,
    pub(super) offsets: MtpOffsets,
    size: u64,
}

impl MtpBinding {
    pub fn open(dir: &Path) -> Result<Self, String> {
        let archive = SafetensorsArchive::open_selected(&dir.join(MTP_FILE), &|_| Ok(true))?;
        let mut size = 0u64;
        let mut tensors = Vec::new();
        let mut bind = |name: &str, shape: &[usize]| -> Result<u64, String> {
            let name = format!("mtp.{name}.weight");
            let view = archive.get(&name)?;
            view.expect_dtype(DType::BF16)?;
            view.expect_shape(shape)?;
            let offset = size;
            size = size
                .checked_add(aligned(view.byte_len() as u64)?)
                .ok_or("MTP weights overflow")?;
            tensors.push((name, offset));
            Ok(offset)
        };
        let offsets = MtpOffsets {
            fc: bind("fc", &[HIDDEN, 2 * HIDDEN])?,
            embed_norm: bind("pre_fc_norm_embedding", &[HIDDEN])?,
            hidden_norm: bind("pre_fc_norm_hidden", &[HIDDEN])?,
            input_norm: bind("layers.0.input_layernorm", &[HIDDEN])?,
            post_norm: bind("layers.0.post_attention_layernorm", &[HIDDEN])?,
            q_norm: bind("layers.0.self_attn.q_norm", &[HEAD_DIM])?,
            k_norm: bind("layers.0.self_attn.k_norm", &[HEAD_DIM])?,
            q: bind("layers.0.self_attn.q_proj", &[2 * Q, HIDDEN])?,
            k: bind("layers.0.self_attn.k_proj", &[KV, HIDDEN])?,
            v: bind("layers.0.self_attn.v_proj", &[KV, HIDDEN])?,
            o: bind("layers.0.self_attn.o_proj", &[HIDDEN, Q])?,
            gate: bind("layers.0.mlp.gate_proj", &[INTERMEDIATE, HIDDEN])?,
            up: bind("layers.0.mlp.up_proj", &[INTERMEDIATE, HIDDEN])?,
            down: bind("layers.0.mlp.down_proj", &[HIDDEN, INTERMEDIATE])?,
            norm: bind("norm", &[HIDDEN])?,
        };
        let mut spans = tensors
            .iter()
            .map(|(name, _)| archive.get(name).map(|view| view.meta.data_offsets))
            .collect::<Result<Vec<_>, _>>()?;
        spans.sort_unstable();
        if spans.windows(2).any(|p| p[0].1 > p[1].0) {
            return Err(format!("overlapping tensors in {MTP_FILE}"));
        }
        let config_path = dir.join("config.json");
        let config: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&config_path).map_err(|e| format!("{}: {e}", config_path.display()))?,
        )
        .map_err(|e| format!("{}: {e}", config_path.display()))?;
        let text = &config["text_config"];
        if text["mtp_num_hidden_layers"].as_u64() != Some(1)
            || text["mtp_use_dedicated_embeddings"].as_bool() != Some(false)
        {
            return Err("Qwen MTP requires one layer and shared target embeddings".into());
        }
        Ok(Self {
            archive,
            tensors,
            offsets,
            size,
        })
    }

    pub fn arena_bytes(&self) -> u64 {
        self.size
    }

    fn extra_bytes(
        &self,
        target: &MemoryEstimate,
        capacity: usize,
        chunk: usize,
    ) -> Result<u64, String> {
        // Draft KV is E4M3, unit scale. Scratch is shared with the target once
        // final hidden rows have been retained outside the chunk workspace.
        let kv = (capacity as u64)
            .checked_mul((2 * KV) as u64)
            .ok_or("MTP KV overflow")?;
        let hidden = (chunk as u64)
            .checked_add(2)
            .and_then(|n| n.checked_mul((HIDDEN * 2) as u64))
            .ok_or("MTP hidden overflow")?;
        [
            self.size,
            kv,
            hidden,
            target.recurrent_bytes,
            target.conv_history_bytes,
            target.logits_bytes,
            target.host_logits_bytes,
            2,
        ]
        .into_iter()
        .try_fold(0u64, |sum, n| {
            sum.checked_add(aligned(n)?)
                .ok_or_else(|| "MTP memory overflow".into())
        })
    }

    pub fn include_in(
        &self,
        estimate: &mut MemoryEstimate,
        capacity: usize,
        chunk: usize,
    ) -> Result<u64, String> {
        self.include_depth(estimate, capacity, chunk, 1)
    }

    pub fn include_depth(
        &self,
        estimate: &mut MemoryEstimate,
        capacity: usize,
        chunk: usize,
        depth: usize,
    ) -> Result<u64, String> {
        if !(1..=MAX_MTP_DEPTH).contains(&depth) {
            return Err(format!("MTP draft depth must be 1..={MAX_MTP_DEPTH}"));
        }
        let per_depth =
            estimate.recurrent_bytes + estimate.conv_history_bytes + estimate.logits_bytes;
        let extra = self.extra_bytes(estimate, capacity, chunk)? + (depth - 1) as u64 * per_depth;
        estimate.total_bytes = estimate
            .total_bytes
            .checked_add(extra)
            .ok_or("total memory size overflow")?;
        Ok(extra)
    }
}
