//! Run with BARE_QWEN35_REFERENCE=/path/to/manifest.json and `--ignored`.
use serde::Deserialize;
use std::{collections::BTreeMap, fs, path::Path};

const REVISION: &str = "f0b7c9e722f5565102fff8481c99e4d86ae099c7";
const VOCAB: usize = 248_320;
// Binds the prompts, positions, observed winners and per-case tolerances to the
// independent GB10 capture. Candidate changes cannot silently move the goalposts.
const FROZEN_MANIFEST: &str = "144a461e13d8541bbffed8f8a6e02780f9979506e8917d7f0159c0d8381d99e2";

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
    teacher_top1_candidates: Vec<Vec<usize>>,
    greedy_ids: Vec<usize>,
    logits_file: String,
    sha256: String,
    hidden: BTreeMap<String, HiddenFile>,
    runs: BTreeMap<String, Run>,
    tolerances: BTreeMap<String, f64>,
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
    max_abs: f64,
    mean_abs: f64,
    file: String,
    sha256: String,
}

fn valid_greedy(
    candidate: &[usize],
    canonical: &[usize],
    observed: &[&[usize]],
    near_tie: f64,
    canonical_score: impl Fn(usize, usize) -> f32,
) -> bool {
    // Full path membership proves every token has an observed exact prefix,
    // including the suffix after an alternate. Canonical logits apply only
    // while the prefixes are identical.
    if candidate.len() != canonical.len() || !observed.contains(&candidate) {
        return false;
    }
    if let Some(step) = candidate.iter().zip(canonical).position(|(a, b)| a != b) {
        let gap = canonical_score(step, canonical[step]) - canonical_score(step, candidate[step]);
        return f64::from(gap) <= near_tie;
    }
    true
}

#[test]
fn raw_42_alternate_must_follow_its_own_prefix() {
    let canonical = [3649, 1277, 54647, 175134, 188420, 1524, 30248, 80338];
    let batch2 = [1219, 73, 3706, 23102, 288, 37105, 163283, 627];
    let observed: &[&[usize]] = &[&canonical, &batch2];
    let score = |step, id| match (step, id) {
        (0, 3649) => 11.8125,
        (0, 1219) => 11.75,
        _ => panic!("not conditioned on the canonical prefix"),
    };
    let accepted =
        |candidate: &[usize]| valid_greedy(candidate, &canonical, observed, 0.0625, score);
    assert!(accepted(&canonical));
    assert!(accepted(&batch2));
    assert!(!valid_greedy(&batch2, &canonical, observed, 0.03125, score));
    for step in 1..batch2.len() {
        let mut spliced = batch2;
        spliced[step] = canonical[step];
        assert!(!accepted(&spliced), "unchecked suffix at {step}");
    }
    assert!(!accepted(&batch2[..2]));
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
        let observed: Vec<_> = case
            .runs
            .values()
            .map(|run| run.greedy_ids.as_slice())
            .collect();
        let canonical_logits =
            fs::read(dir.join(&single.greedy_file)).expect("canonical greedy rows");
        let score = |step, token| {
            let index: usize = (step * VOCAB + token) * 4;
            f32::from_le_bytes(canonical_logits[index..index + 4].try_into().unwrap())
        };
        for label in ["single", "repeat", "batch2", "serial"] {
            let run = &case.runs[label];
            let forced = check_rows(&dir.join(&run.logits_file), 8, VOCAB, &run.sha256);
            let greedy = check_rows(&dir.join(&run.greedy_file), 8, VOCAB, &run.greedy_sha256);
            assert_eq!(greedy, run.greedy_ids, "{name}.{label}: wrong greedy IDs");
            assert!(
                valid_greedy(
                    &greedy,
                    &single.greedy_ids,
                    &observed,
                    case.tolerances["near_tie"],
                    score
                ),
                "{name}.{label}: unobserved trajectory"
            );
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

use bare_cuda::{CudaContext, CudaDevice};
use bare_model::{qwen35::Qwen35Engine, BareModelEngine};
use bare_runtime::mem_guard::MemoryGuard;

fn load_engine(limit: usize) -> Qwen35Engine {
    bare_cuda::init().unwrap();
    let ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    Qwen35Engine::load(
        Path::new(&std::env::var("BARE_QWEN35_MODEL").unwrap()),
        ctx,
        &MemoryGuard::new(Default::default()),
        limit,
    )
    .unwrap()
}

#[test]
#[ignore = "requires GB10 and pinned checkpoint"]
fn final_prompt_row_matches_all_rows_and_preserves_kv() {
    let prompt: Vec<u32> = (0..2176).map(|i| (i * 197 + 31) % 7001).collect();
    let mut engine = load_engine(prompt.len() + 1);
    // Requesting a layer observation uses the ordinary all-row target pass.
    engine.prefill_observed(&prompt, &[63], |_, _| Ok(())).unwrap();
    let prompt_logits = engine.logits().to_vec();
    engine.decode_step(418).unwrap();
    let next_logits = engine.logits().to_vec();
    engine.reset_caches().unwrap();
    engine.prefill(&prompt).unwrap();
    assert!(prompt_logits == engine.logits(), "last prompt logits differ");
    engine.decode_step(418).unwrap();
    assert!(next_logits == engine.logits(), "continuation logits differ");
}

#[test]
#[ignore = "requires GB10 and pinned checkpoint"]
fn generation_stops_at_both_qwen35_terminators() {
    let path = std::env::var("BARE_QWEN35_REFERENCE").unwrap();
    check_sha256(Path::new(&path), FROZEN_MANIFEST);
    let manifest: Manifest = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    let case = &manifest.cases["thinking_off"];
    let mut engine = load_engine(64);
    for (step, eos) in [(2, 248_046), (4, 248_044)] {
        assert_eq!(case.greedy_ids[step], eos as usize);
        let prompt: Vec<_> = case
            .input_ids
            .iter()
            .chain(&case.greedy_ids[..step])
            .map(|&id| id as u32)
            .collect();
        engine.reset_caches().unwrap();
        let gen =
            bare_model::generate_stream(&mut engine, &prompt, 8, &Default::default(), &mut |_| {
                true
            })
            .unwrap();
        assert_eq!(gen.token_ids, [eos]);
        assert_eq!(engine.pos(), prompt.len());
    }
}

#[test]
#[ignore = "requires GB10 and pinned checkpoint"]
fn qwen35_sequence_lifecycle() {
    let mut e = load_engine(65);
    // Fresh B vs A -> interrupted append -> reset -> B. Rejected preflight
    // must preserve even the last usable logits and the ability to continue.
    let b: Vec<_> = (0..65).collect();
    e.prefill(&b).unwrap();
    assert_eq!(e.pos(), 65);
    let fresh = e.logits().to_vec();
    assert!(e.decode_step(0).is_err());
    assert_eq!(e.logits(), fresh);
    e.reset_caches().unwrap();
    assert!(e.logits().is_empty());
    e.prefill(&[248_076, 17]).unwrap();
    let uninterrupted = e.logits().to_vec();
    e.reset_caches().unwrap();
    e.prefill(&[248_076]).unwrap();
    let saved = e.logits().to_vec();
    assert!(e.prefill(&[0, 248_077]).is_err());
    assert!(e.decode_step(248_077).is_err());
    assert_eq!(e.vocab_size(), 248_077);
    assert_eq!(e.logits().len(), VOCAB);
    assert!(e.prefill(&[0, VOCAB as u32]).is_err());
    assert_eq!(e.logits(), saved);
    assert_eq!(e.pos(), 1);
    e.decode_step(17).unwrap();
    assert_eq!(e.logits(), uninterrupted);
    assert!(e
        .prefill_observed(&[1], &[3], |_, _| Err("interrupted".into()))
        .is_err());
    assert_eq!(e.pos(), 2);
    assert!(e.logits().is_empty());
    assert!(e.decode_step(2).is_err());
    e.reset_caches().unwrap();
    assert_eq!(e.prefix_reuse_len(&b), 0);
    e.prefill(&b).unwrap();
    assert_eq!(e.logits(), fresh);
    e.reset_caches().unwrap();
    for &token in &b {
        e.decode_step(token).unwrap();
    }
    assert_eq!(e.pos(), 65);
    assert_eq!(e.logits(), fresh);
}

#[derive(Default)]
struct Difference {
    max: f64,
    sum: f64,
    count: usize,
}
impl Difference {
    fn add(&mut self, actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (&a, &b) in actual.iter().zip(expected) {
            assert!(a.is_finite() && b.is_finite());
            let d = (a - b).abs() as f64;
            self.sum += d;
            self.max = self.max.max(d);
        }
        self.count += actual.len();
    }
    fn mean(&self) -> f64 {
        self.sum / self.count as f64
    }
}
// Match the frozen NumPy oracle's contiguous float64 sum. Serial addition
// differs in the last bits, which matters at an inclusive measured bound.
fn pairwise_sum(values: &[f64]) -> f64 {
    if values.len() > 128 {
        let mid = values.len() / 2 / 8 * 8;
        return pairwise_sum(&values[..mid]) + pairwise_sum(&values[mid..]);
    }
    let (blocks, tail) = values.as_chunks::<8>();
    let mut sums = [0.; 8];
    for block in blocks {
        for (sum, &value) in sums.iter_mut().zip(block) {
            *sum += value;
        }
    }
    let [a, b, c, d, e, f, g, h] = sums;
    tail.iter()
        .fold(((a + b) + (c + d)) + ((e + f) + (g + h)), |x, y| x + y)
}

fn nll(row: &[f32], target: usize) -> f64 {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let terms: Vec<_> = row.iter().map(|&x| (f64::from(x) - max).exp()).collect();
    max + terms.chunks(8192).map(pairwise_sum).sum::<f64>().ln() - f64::from(row[target])
}
fn tensor(dir: &Path, file: &str, hash: &str) -> Vec<f32> {
    let path = dir.join(file);
    check_sha256(&path, hash);
    fs::read(path)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&x| f32::from_le_bytes(x))
        .collect()
}

fn logits_hash(rows: &[f32]) -> String {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new("sha256sum")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    for row in rows.chunks(VOCAB) {
        let bytes: Vec<_> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
        input.write_all(&bytes).unwrap();
    }
    drop(input);
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    String::from_utf8(output.stdout).unwrap()[..64].to_owned()
}

fn prompt_chunks(
    e: &mut Qwen35Engine,
    ids: &[u32],
    chunk: usize,
    layers: &[usize],
    observe: impl FnMut(usize, &[f32]) -> Result<(), String>,
) -> u32 {
    e.reset_caches().unwrap();
    let mut parts = ids.chunks(chunk);
    let last = parts.next_back().unwrap();
    for part in parts {
        e.prefill(part).unwrap();
    }
    e.prefill_observed(last, layers, observe).unwrap()
}
#[test]
#[ignore = "requires GB10, pinned checkpoint and frozen oracle"]
fn qwen35_sequence_parity() {
    let path = std::env::var("BARE_QWEN35_REFERENCE").unwrap();
    let path = Path::new(&path);
    check_sha256(path, FROZEN_MANIFEST);
    let dir = path.parent().unwrap();
    let manifest: Manifest = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    let mut e = load_engine(128);
    let mut failed = Vec::new();
    let layers = [0, 3, 55, 56];
    for (name, c) in &manifest.cases {
        let prompt: Vec<_> = c.input_ids.iter().map(|&i| i as u32).collect();
        let hidden: Vec<_> = layers
            .iter()
            .map(|l| {
                let h = &c.hidden[&l.to_string()];
                tensor(dir, &h.file, &h.sha256)
            })
            .collect();
        let reference = tensor(dir, &c.logits_file, &c.sha256);
        let single = &c.runs["single"];
        let greedy_rows = tensor(dir, &single.greedy_file, &single.greedy_sha256);
        let observed: Vec<_> = c.runs.values().map(|r| r.greedy_ids.as_slice()).collect();
        for chunk in [1, 7, 64] {
            // Identical execution for all chunk sizes on a one-token prompt.
            if prompt.len() == 1 && chunk != 1 {
                continue;
            }
            let mut hidden_diff: [Difference; 4] = Default::default();
            let mut diff = Difference::default();
            let mut nll_errors = Vec::new();
            let mut rows = Vec::with_capacity(c.teacher_ids.len() * VOCAB);
            let mut winners = vec![];
            let mut valid_teacher = true;
            let mut matches = 0;
            for (step, &target) in c.teacher_ids.iter().enumerate() {
                let observe = |layer, row: &[f32]| {
                    let i = layers.iter().position(|&x| x == layer).unwrap();
                    hidden_diff[i].add(row, &hidden[i][step * 5120..(step + 1) * 5120]);
                    Ok(())
                };
                let g = if step == 0 {
                    prompt_chunks(&mut e, &prompt, chunk, &layers, observe)
                } else {
                    e.prefill_observed(&[c.teacher_ids[step - 1] as u32], &layers, observe)
                        .unwrap()
                } as usize;
                assert_eq!(e.pos() - 1, c.positions[step]);
                let row = &reference[step * VOCAB..(step + 1) * VOCAB];
                diff.add(e.logits(), row);
                rows.extend_from_slice(e.logits());
                nll_errors.push((nll(e.logits(), target) - nll(row, target)).abs());
                let winner = bare_model::engine::argmax_f32(row);
                matches += usize::from(winner == g);
                winners.push(g);
                valid_teacher &= c.teacher_top1_candidates[step].contains(&g)
                    && f64::from(row[winner] - row[g]) <= c.tolerances["near_tie"];
            }
            e.decode_step(*c.teacher_ids.last().unwrap() as u32)
                .unwrap();
            let nll_error = pairwise_sum(&nll_errors) / nll_errors.len() as f64;
            let forced_hash = logits_hash(&rows);
            rows.clear();
            let mut token = prompt_chunks(&mut e, &prompt, chunk, &[], |_, _| Ok(()));
            let mut greedy = vec![token as usize];
            rows.extend_from_slice(e.logits());
            for _ in 1..c.greedy_ids.len() {
                token = e.decode_step(token).unwrap();
                greedy.push(token as usize);
                rows.extend_from_slice(e.logits());
            }
            let valid_path = valid_greedy(
                &greedy,
                &c.greedy_ids,
                &observed,
                c.tolerances["near_tie"],
                |s, t| greedy_rows[s * VOCAB + t],
            );
            let first = greedy.iter().zip(&c.greedy_ids).position(|(a, b)| a != b);
            let mut ok = valid_path
                && valid_teacher
                && diff.max <= c.tolerances["max_abs"]
                && diff.mean() <= c.tolerances["mean_abs"]
                && nll_error <= c.tolerances["mean_nll_abs"];
            eprintln!("{name} chunk={chunk} logits max={} mean={} nll={nll_error} teacher={matches}/8 {winners:?} valid={valid_teacher} greedy={greedy:?} first={first:?} valid={valid_path}",diff.max,diff.mean());
            eprintln!(
                "  logits SHA-256: forced={forced_hash} greedy={}",
                logits_hash(&rows)
            );
            for (l, d) in layers.iter().zip(hidden_diff) {
                let bound = &c.hidden[&l.to_string()];
                let pass = d.max <= bound.max_abs && d.mean() <= bound.mean_abs;
                eprintln!(
                    "  layer {l}: {} / {} <= {} / {}: {pass}",
                    d.max,
                    d.mean(),
                    bound.max_abs,
                    bound.mean_abs
                );
                ok &= pass;
            }
            if !ok {
                failed.push((name, chunk));
            }
        }
    }
    assert!(failed.is_empty(), "outside frozen bounds: {failed:?}");
}
