//! Run with BARE_QWEN35_REFERENCE=/path/to/manifest.json and `--ignored`.
use serde::Deserialize;
use std::{collections::BTreeMap, fs, path::Path};

const REVISION: &str = "f0b7c9e722f5565102fff8481c99e4d86ae099c7";
const VOCAB: usize = 248_320;
// Binds the prompts, positions, observed winners and per-case tolerances to the
// independent GB10 capture. Candidate changes cannot silently move the goalposts.
const FROZEN_MANIFEST: &str = "578de62d7cf821b1518e848f23cad9bd82a6244ef904b4d4d2230f454027c67d";

#[derive(Deserialize)]
struct Manifest {
    revision: String,
    vocab_size: usize,
    runtime: String,
    kv: String,
    tolerances: BTreeMap<String, f64>,
    cases: BTreeMap<String, Case>,
}

#[derive(Deserialize)]
struct Case {
    input_ids: Vec<usize>,
    teacher_ids: Vec<usize>,
    positions: Vec<usize>,
    greedy_ids: Vec<usize>,
    logits_file: String,
    sha256: String,
    hidden: BTreeMap<String, HiddenFile>,
    runs: BTreeMap<String, Run>,
}

#[derive(Deserialize)]
struct Run {
    logits_file: String,
    sha256: String,
    greedy_file: String,
    greedy_sha256: String,
    greedy_ids: Vec<usize>,
}

#[derive(Deserialize)]
struct HiddenFile {
    file: String,
    sha256: String,
}

fn check_rows(path: &Path, rows: usize, columns: usize, digest: &str) -> Vec<usize> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(
        bytes.len(),
        rows * columns * 4,
        "{}: missing FP32 rows or wrong column count",
        path.display()
    );
    let mut winners = Vec::with_capacity(rows);
    for row in bytes.chunks_exact(columns * 4) {
        let mut best = f32::NEG_INFINITY;
        let mut winner = 0;
        for (index, value) in row.as_chunks::<4>().0.iter().enumerate() {
            let score = f32::from_le_bytes(*value);
            assert!(
                score.is_finite(),
                "{}: nonfinite logits/hidden states",
                path.display()
            );
            if score > best {
                best = score;
                winner = index;
            }
        }
        winners.push(winner);
    }
    check_sha256(path, digest);
    winners
}

fn check_sha256(path: &Path, digest: &str) {
    let checksum = std::process::Command::new("sha256sum")
        .arg(path)
        .output()
        .expect("run sha256sum");
    assert!(checksum.status.success());
    assert_eq!(
        String::from_utf8(checksum.stdout)
            .unwrap()
            .split_whitespace()
            .next(),
        Some(digest),
        "{}: checksum mismatch",
        path.display()
    );
}

#[test]
#[ignore = "requires an independent quantized checkpoint capture"]
fn qwen35_reference_manifest() {
    let path = std::env::var("BARE_QWEN35_REFERENCE")
        .expect("set BARE_QWEN35_REFERENCE to the captured manifest.json");
    let manifest: Manifest =
        serde_json::from_slice(&fs::read(&path).expect("missing reference manifest"))
            .expect("incomplete reference manifest");
    assert_eq!(manifest.revision, REVISION, "wrong checkpoint revision");
    assert_eq!(manifest.vocab_size, VOCAB, "wrong logits vocabulary");
    assert_eq!(manifest.runtime, "vllm 0.29.0");
    assert_eq!(manifest.kv, "static_fp8_e4m3fn_per_layer");
    for metric in ["max_abs", "mean_abs", "mean_nll_abs", "near_tie"] {
        let tolerance = manifest.tolerances[metric];
        assert!(tolerance.is_finite() && tolerance >= 0.0);
    }
    for name in ["rust", "prose", "raw_ids", "thinking_on", "thinking_off"] {
        let case = &manifest.cases[name];
        assert!(!case.input_ids.is_empty());
        assert_eq!(
            case.teacher_ids.len(),
            8,
            "{name}: missing teacher-forced rows"
        );
        assert_eq!(case.greedy_ids.len(), 8, "{name}: missing greedy IDs");
        for id in case
            .input_ids
            .iter()
            .chain(&case.teacher_ids)
            .chain(&case.greedy_ids)
        {
            assert!(*id < VOCAB, "{name}: token ID outside vocabulary");
        }
        let start = case.input_ids.len() - 1;
        assert_eq!(
            case.positions,
            (start..start + case.teacher_ids.len()).collect::<Vec<_>>(),
            "{name}: missing teacher-forced positions"
        );
        let dir = Path::new(&path).parent().unwrap();
        let single = &case.runs["single"];
        let repeat = &case.runs["repeat"];
        assert_eq!(case.logits_file, single.logits_file);
        assert_eq!(case.sha256, single.sha256);
        assert_eq!(case.greedy_ids, single.greedy_ids);
        for label in ["single", "repeat", "batch2", "serial"] {
            let run = &case.runs[label];
            let forced = check_rows(&dir.join(&run.logits_file), 8, VOCAB, &run.sha256);
            let greedy = check_rows(&dir.join(&run.greedy_file), 8, VOCAB, &run.greedy_sha256);
            assert_eq!(greedy, run.greedy_ids, "{name}.{label}: wrong greedy IDs");
            assert_eq!(forced[0], greedy[0], "{name}.{label}: different prefill");
        }
        assert_eq!(
            single.sha256, repeat.sha256,
            "{name}: nonrepeatable teacher logits"
        );
        assert_eq!(
            single.greedy_sha256, repeat.greedy_sha256,
            "{name}: nonrepeatable greedy logits"
        );
        for layer in ["0", "3", "55", "56"] {
            let h = &case.hidden[layer];
            check_rows(&dir.join(&h.file), case.positions.len(), 5120, &h.sha256);
        }
    }
    assert_ne!(
        manifest.cases["thinking_on"].input_ids,
        manifest.cases["thinking_off"].input_ids
    );
    check_sha256(Path::new(&path), FROZEN_MANIFEST);
}
