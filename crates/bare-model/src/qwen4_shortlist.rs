//! CPU packing and ID mapping for a draft-only Qwen4 output head.
//! Target verification still uses the full vocabulary.

use std::io::{BufRead, BufReader};
use std::path::Path;

use base64::prelude::{Engine as _, BASE64_STANDARD};

use crate::qwen4_protocol::{
    BOS_TOKEN_ID, EOS_TOKEN_IDS, THINK_CLOSE_ID, THINK_OPEN_ID, TOOL_CLOSE_ID, TOOL_OPEN_ID,
};

pub const DEFAULT_SHORTLIST_LEN: usize = 65_536;
pub(crate) const QWEN4_VOCAB_SIZE: usize = 248_320;
pub(crate) const QWEN4_BASE_VOCAB_SIZE: usize = BOS_TOKEN_ID as usize;

const REQUIRED: [u32; 7] = [
    BOS_TOKEN_ID,
    248045, // <|im_start|>
    EOS_TOKEN_IDS[0],
    TOOL_OPEN_ID,
    TOOL_CLOSE_ID,
    THINK_OPEN_ID,
    THINK_CLOSE_ID,
];

#[derive(Debug, PartialEq, Eq)]
pub struct DraftShortlist {
    token_ids: Vec<u32>,
}

impl DraftShortlist {
    /// Choose at most cap rows. The ceiling is the base vocabulary plus the
    /// required protocol tokens. A cap smaller than that protocol set is invalid.
    pub fn for_qwen4(dir: impl AsRef<Path>, cap: usize) -> Result<Self, String> {
        if cap < REQUIRED.len() {
            return Err(format!("shortlist cap must be at least {}", REQUIRED.len()));
        }
        let dir = dir.as_ref();
        let model = dir.join("tiktoken.model");
        let priorities = match std::fs::File::open(&model) {
            Ok(file) => read_tiktoken(BufReader::new(file))
                .map_err(|error| format!("{}: {error}", model.display())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                let compat = dir.join("tokenizer-compat/tokenizer.json");
                let path = if compat.is_file() {
                    compat
                } else {
                    dir.join("tokenizer.json")
                };
                read_compat(&path).map_err(|error| format!("{}: {error}", path.display()))
            }
            Err(error) => Err(format!("{}: {error}", model.display())),
        }?;
        Ok(Self::select(&priorities, cap))
    }

    fn select(priorities: &[u8], cap: usize) -> Self {
        let ordinary = (cap - REQUIRED.len()).min(priorities.len());
        let mut token_ids = Vec::with_capacity(ordinary + REQUIRED.len());
        for tier in 0..=2 {
            let remaining = ordinary - token_ids.len();
            token_ids.extend(
                priorities
                    .iter()
                    .enumerate()
                    .filter(|&(_, &priority)| priority == tier)
                    .take(remaining)
                    .map(|(id, _)| id as u32),
            );
        }
        token_ids.extend(REQUIRED);
        token_ids.sort_unstable();
        Self { token_ids }
    }

    pub fn token_ids(&self) -> &[u32] {
        &self.token_ids
    }

    pub fn map_shortlist_to_vocab(&self, shortlist_idx: u32) -> Option<u32> {
        self.token_ids.get(shortlist_idx as usize).copied()
    }

    pub fn vocab_to_shortlist(&self, token_id: u32) -> Option<u32> {
        self.token_ids
            .binary_search(&token_id)
            .ok()
            .map(|index| index as u32)
    }

    /// Pack row-major BF16 bytes in shortlist order. The input is the full
    /// [248320, hidden_size] head, with two bytes per element.
    pub fn gather_bf16_rows(
        &self,
        full_lm_head_bf16: &[u8],
        hidden_size: usize,
    ) -> Result<Vec<u8>, String> {
        let row_bytes = hidden_size
            .checked_mul(2)
            .filter(|&size| size != 0)
            .ok_or("invalid BF16 hidden size")?;
        let full_bytes = row_bytes
            .checked_mul(QWEN4_VOCAB_SIZE)
            .ok_or("full BF16 head size overflows usize")?;
        if full_lm_head_bf16.len() != full_bytes {
            return Err(format!(
                "expected {full_bytes} BF16 bytes, got {}",
                full_lm_head_bf16.len()
            ));
        }
        let mut output = Vec::new();
        output
            .try_reserve_exact(self.token_ids.len() * row_bytes)
            .map_err(|error| format!("cannot allocate BF16 shortlist: {error}"))?;
        for &id in &self.token_ids {
            let start = id as usize * row_bytes;
            output.extend_from_slice(&full_lm_head_bf16[start..start + row_bytes]);
        }
        Ok(output)
    }
}

fn priority(bytes: &[u8]) -> u8 {
    if bytes.len() == 1 {
        0
    } else if (bytes.len() == 2 && bytes.is_ascii())
        || bytes.iter().all(|byte| {
            byte.is_ascii_punctuation() || byte.is_ascii_digit() || byte.is_ascii_whitespace()
        })
    {
        1
    } else {
        2
    }
}

fn put_rank(ranks: &mut [u8], id: usize, bytes: &[u8]) -> Result<(), String> {
    let rank = ranks
        .get_mut(id)
        .ok_or_else(|| format!("ordinary token ID out of range: {id}"))?;
    if *rank != u8::MAX || bytes.is_empty() {
        return Err(format!(
            "duplicate ID or empty piece at ordinary token {id}"
        ));
    }
    *rank = priority(bytes);
    Ok(())
}

fn validate_ranks(ranks: Vec<u8>) -> Result<Vec<u8>, String> {
    if let Some(id) = ranks.iter().position(|&rank| rank == u8::MAX) {
        return Err(format!("missing ordinary token ID {id}"));
    }
    Ok(ranks)
}

fn read_tiktoken(mut reader: impl BufRead) -> Result<Vec<u8>, String> {
    let mut ranks = vec![u8::MAX; QWEN4_BASE_VOCAB_SIZE];
    let mut line = String::new();
    let mut bytes = Vec::new();
    while reader
        .read_line(&mut line)
        .map_err(|error| error.to_string())?
        != 0
    {
        let mut fields = line.split_ascii_whitespace();
        let encoded = fields.next().ok_or("missing tiktoken piece")?;
        let id = fields
            .next()
            .and_then(|id| id.parse().ok())
            .ok_or("invalid tiktoken rank")?;
        if fields.next().is_some() {
            return Err(format!("extra fields for tiktoken rank {id}"));
        }
        bytes.clear();
        BASE64_STANDARD
            .decode_vec(encoded, &mut bytes)
            .map_err(|error| format!("invalid tiktoken piece for rank {id}: {error}"))?;
        put_rank(&mut ranks, id, &bytes)?;
        line.clear();
    }
    validate_ranks(ranks)
}

fn read_compat(path: &Path) -> Result<Vec<u8>, String> {
    let file = std::fs::File::open(path).map_err(|error| error.to_string())?;
    let json: serde_json::Value =
        serde_json::from_reader(BufReader::new(file)).map_err(|error| error.to_string())?;
    if json["decoder"]["type"] != "ByteLevel" || json["model"]["type"] != "BPE" {
        return Err("expected a ByteLevel BPE tokenizer".into());
    }
    let vocab = json["model"]["vocab"]
        .as_object()
        .ok_or("missing model.vocab")?;
    let alphabet = crate::tokenizer::byte_level_alphabet();
    let mut ranks = vec![u8::MAX; QWEN4_BASE_VOCAB_SIZE];
    let mut bytes = Vec::new();
    for (piece, id) in vocab {
        let id = id
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .ok_or("invalid model.vocab token ID")?;
        if (QWEN4_BASE_VOCAB_SIZE..QWEN4_VOCAB_SIZE).contains(&id) {
            continue;
        }
        bytes.clear();
        for ch in piece.chars() {
            bytes.push(*alphabet.get(&ch).ok_or("invalid ByteLevel character")?);
        }
        put_rank(&mut ranks, id, &bytes)?;
    }
    validate_ranks(ranks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4_protocol::{ChatOptions, ChatValue, Qwen4ChatEncoder, Qwen4Tokenizer};

    #[test]
    fn qwen4_shortlist_gathers_rows_and_validates_input() {
        let dir = Path::new("/missing/qwen4");
        assert!(DraftShortlist::for_qwen4(dir, 6)
            .unwrap_err()
            .contains("at least 7"));
        let shortlist = DraftShortlist::select(&[2, 1, 0, 2], 9);
        assert_eq!(&shortlist.token_ids()[..2], &[1, 2]);
        assert_eq!(shortlist.vocab_to_shortlist(0), None);
        assert_eq!(shortlist.map_shortlist_to_vocab(9), None);
        let rows: Vec<u8> = (0..QWEN4_VOCAB_SIZE as u32)
            .flat_map(u32::to_le_bytes)
            .collect();
        let packed = shortlist.gather_bf16_rows(&rows, 2).unwrap();
        assert_eq!(packed.len(), shortlist.token_ids().len() * 4);
        for (index, &bytes) in packed.as_chunks::<4>().0.iter().enumerate() {
            let id = u32::from_le_bytes(bytes);
            assert_eq!(shortlist.map_shortlist_to_vocab(index as u32), Some(id));
            assert_eq!(shortlist.vocab_to_shortlist(id), Some(index as u32));
        }
        assert!(shortlist.gather_bf16_rows(&rows[1..], 2).is_err());
        assert!(shortlist.gather_bf16_rows(&[0; 2], 0).is_err());
        assert!(shortlist.gather_bf16_rows(&[], usize::MAX).is_err());
    }

    #[test]
    fn qwen4_shortlist_live_coverage_and_tokenizer_fallback() {
        let configured = std::env::var_os("BARE_QWEN4_REFERENCE_DIR");
        let root = configured
            .as_deref()
            .map(Path::new)
            .unwrap_or_else(|| Path::new("/home/decapostos/Qwen4-35B-A3B"));
        if configured.is_none() && !root.is_dir() {
            eprintln!("set BARE_QWEN4_REFERENCE_DIR to run the shortlist coverage test");
            return;
        }
        let shortlist = DraftShortlist::for_qwen4(root, DEFAULT_SHORTLIST_LEN).unwrap();
        let fallback =
            DraftShortlist::for_qwen4(root.join("tokenizer-compat"), DEFAULT_SHORTLIST_LEN)
                .unwrap();
        assert_eq!(shortlist, fallback);
        let maximum = DraftShortlist::for_qwen4(root, usize::MAX).unwrap();
        assert_eq!(
            maximum.token_ids().len(),
            QWEN4_BASE_VOCAB_SIZE + REQUIRED.len()
        );
        let ids = shortlist.token_ids();
        assert_eq!(ids.len(), DEFAULT_SHORTLIST_LEN);
        assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(REQUIRED
            .iter()
            .all(|&id| shortlist.vocab_to_shortlist(id).is_some()));
        assert!(
            (248077..QWEN4_VOCAB_SIZE as u32).all(|id| maximum.vocab_to_shortlist(id).is_none())
        );
        assert!(ids
            .iter()
            .all(|id| (*id as usize) < QWEN4_BASE_VOCAB_SIZE || REQUIRED.contains(id)));

        let tokenizer = Qwen4Tokenizer::from_dir(root).unwrap();
        let encoder = Qwen4ChatEncoder::new(&tokenizer);
        let messages: Vec<ChatValue> = serde_json::from_str(r#"[
          {"role":"developer","content":"Review the changes and record exactly one highlighted finding per failing check."},
          {"role":"user","content":"Explain ownership in a Rust iterator. Check the boundary cases and explain why the proof works.\nfn sorted<T: Ord>(items: &[T]) -> bool {\n    items.windows(2).all(|pair| pair[0] <= pair[1])\n}"},
          {"role":"assistant","reasoning_content":"Inspect the invariant and use a counterexample.","content":"The slice is borrowed. In Python the equivalent is:\nfrom collections.abc import Sequence\n\ndef sorted_pairwise(items: Sequence[int]) -> bool:\n    return all(a <= b for a, b in zip(items, items[1:]))\n"},
          {"role":"user","content":"Evaluate ∑_{k=1}^n k² = n(n+1)(2n+1)/6; verify for n=17. Consider √2, λ→0, aₙ≥0, and matrix [[1,2],[3,4]]. Parse JSON {\"status\":true,\"rows\":[null,42,3.25e-7],\"nested\":{\"id\":\"job-003\"}}."},
          {"role":"assistant","content":"I’ll check the arithmetic.", "tool_calls":[{"id":"a","type":"function","function":{"name":"calculate","arguments":{"expr":"17*18*35/6","format":"json"}}}]},
          {"role":"tool","tool_call_id":"a","content":"{\"result\":1785,\"elapsed_ms\":0.015,\"errors\":[]}"},
          {"role":"user","content":"Summarize the result and give a regression test for empty input. Include Unicode literals café, 日本語, مرحبا, and 🚀."}
        ]"#).unwrap();
        let tools: Vec<ChatValue> = serde_json::from_str(r#"[
          {"type":"function","function":{"name":"calculate","description":"Evaluate arithmetic","parameters":{"type":"object","properties":{"expr":{"type":"string"},"format":{"type":"string","enum":["json","text"]}},"required":["expr"]}}}
        ]"#).unwrap();
        let corpus = encoder
            .render_tokens(
                &messages,
                Some(&tools),
                ChatOptions {
                    add_generation_prompt: true,
                    ..ChatOptions::default()
                },
            )
            .unwrap();
        assert!(!corpus.is_empty());
        let covered = corpus
            .iter()
            .filter(|&&id| shortlist.vocab_to_shortlist(id).is_some())
            .count();
        println!(
            "64K draft shortlist coverage: {covered}/{} occurrences ({:.6}%)",
            corpus.len(),
            100.0 * covered as f64 / corpus.len() as f64
        );
    }
}
