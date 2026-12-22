//! Wide verification trees and the CPU co-drafter on the real 30B checkpoint.
//!
//! In FAST mode every verify width and proposal source must produce the tokens and logits of
//! plain one-row decoding. `MUSE_GLIMMER_DIR` and `MUSE_GLIMMER_ASSISTANT` select the models.
use bare_cuda::{CudaContext, CudaDevice};
use bare_model::codrafter::WorkspaceSuffixIndex;
use bare_model::muse_glimmer::cache::{MuseCacheIdentity, MusePrefixCache};
use bare_model::{
    generate_guided_stream, generate_stream, render_muse_glimmer_chat, BareModelEngine, BareTokenizer, ExecMode,
    MuseGlimmerChatOptions, MuseGlimmerEngine, SamplingParams,
};
use bare_runtime::mem_guard::MemoryGuard;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const WIDTHS: [usize; 4] = [16, 32, 48, 64];

fn model_dir() -> PathBuf {
    std::env::var_os("MUSE_GLIMMER_DIR").unwrap().into()
}
fn assistant_dir() -> PathBuf {
    let sibling = || format!("{}-assistant", model_dir().display()).into();
    std::env::var_os("MUSE_GLIMMER_ASSISTANT").map_or_else(sibling, PathBuf::from)
}
fn load(context: usize, drafted: bool) -> MuseGlimmerEngine {
    let ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let guard = MemoryGuard::new(Default::default());
    let dir = model_dir();
    if drafted {
        MuseGlimmerEngine::load_with_dflash2(&dir, ctx, &guard, context, &assistant_dir(), 0)
    } else {
        MuseGlimmerEngine::load(&dir, ctx, &guard, context)
    }
    .unwrap()
}
fn sampled(temperature: f32, top_p: f32, top_k: usize, seed: u64) -> SamplingParams {
    SamplingParams {
        temperature,
        top_p,
        top_k,
        seed: Some(seed),
        ..Default::default()
    }
}
fn chat(tok: &BareTokenizer, text: &str) -> Vec<u32> {
    let options = MuseGlimmerChatOptions {
        current_date: Some("2026-12-22"),
        reasoning_effort: Some("low"),
    };
    let message = json!({"role":"user","content":text});
    let rendered = render_muse_glimmer_chat(&[message], &options).unwrap();
    tok.encode(&rendered, false).unwrap()
}
fn sources() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}
/// Every Rust file under `dir` in path order, as one document each.
fn index(tok: &BareTokenizer, dir: &Path) -> Arc<WorkspaceSuffixIndex> {
    let mut pending = vec![dir.to_path_buf()];
    let mut files = Vec::new();
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                files.push(path);
            }
        }
    }
    files.sort();
    let read = |p: &PathBuf| tok.encode(&std::fs::read_to_string(p).unwrap(), false).unwrap();
    Arc::new(WorkspaceSuffixIndex::build(&files.iter().map(read).collect::<Vec<_>>()))
}
fn bits(engine: &mut MuseGlimmerEngine) -> Vec<u32> {
    engine.sync_logits().unwrap();
    engine.logits().iter().map(|l| l.to_bits()).collect()
}
fn fnv(ids: &[u32]) -> String {
    let hash = ids
        .iter()
        .flat_map(|id| id.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        });
    format!("{hash:016x}")
}

struct Case {
    name: &'static str,
    prompt: Vec<u32>,
    tokens: usize,
    params: SamplingParams,
}
/// Real text around both wraps of the 2,175-slot local rings, and a verbatim copy whose tiles
/// are accepted at full width.
fn cases(tok: &BareTokenizer) -> Vec<Case> {
    let code = std::fs::read_to_string(sources().join("lookup.rs")).unwrap();
    let ids = tok.encode(&code, false).unwrap();
    let copy = |n: usize, tail: usize| [&ids[..n - tail], &ids[..tail]].concat();
    let question = "Write a Rust function that parses a line of JSON into a struct.";
    let mut out = Vec::new();
    for (name, prompt, tokens) in [
        ("chat", chat(tok, question), 128),
        ("wrap-1", copy(2040, 1000), 160),
        ("wrap-2", [&ids[..2050], &copy(2040, 1000)].concat(), 110),
        ("copy", [&ids[..600], &ids[..24]].concat(), 160),
    ] {
        for params in [
            SamplingParams::default(),
            sampled(0.2, 0.8, 8, 7),
            sampled(1., 0.95, 0, 11),
        ] {
            let prompt = prompt.clone();
            out.push(Case { name, prompt, tokens, params });
        }
    }
    out
}

#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn fast_output_is_the_same_at_every_verify_width() {
    check_widths(false);
}

#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn fast_output_is_the_same_at_every_verify_width_with_nvfp4_kv() {
    check_widths(true);
}

fn check_widths(nvfp4: bool) {
    let tok = BareTokenizer::from_dir(model_dir()).unwrap();
    let cases = cases(&tok);
    let workspace = index(&tok, &sources().join("muse_glimmer"));
    let run = |e: &mut MuseGlimmerEngine, c: &Case| {
        e.reset_caches().unwrap();
        let out = generate_stream(e, &c.prompt, c.tokens, &c.params, &mut |_| true).unwrap();
        // The last token is not consumed. Its prediction covers the KV of the whole reply.
        e.decode_step(*out.token_ids.last().unwrap()).unwrap();
        (out.token_ids, bits(e))
    };
    // One row per round, without an assistant.
    let mut plain = load(4400, false);
    plain.set_exec_mode(ExecMode::Fast).unwrap();
    plain.set_nvfp4_kv(nvfp4).unwrap();
    let expected: Vec<_> = cases.iter().map(|c| run(&mut plain, c)).collect();
    drop(plain);
    let mut e = load(4400, true);
    e.set_exec_mode(ExecMode::Fast).unwrap();
    e.set_nvfp4_kv(nvfp4).unwrap();
    for width in WIDTHS {
        e.set_verify_width(Some(width)).unwrap();
        assert_eq!(e.verify_width(), width);
        for codrafter in [false, true] {
            e.set_workspace_index(codrafter.then(|| workspace.clone()));
            e.configure_codrafter(codrafter, codrafter);
            let mut total = [0; 4];
            for (c, (ids, logits)) in cases.iter().zip(&expected) {
                let got = run(&mut e, c);
                let at = got.0.iter().zip(ids).position(|(a, b)| a != b);
                let label = format!(
                    "{} t={} nvfp4={nvfp4} width={width} codrafter={codrafter}",
                    c.name, c.params.temperature
                );
                assert!(got.0 == *ids, "{label}: tokens differ at {at:?}");
                assert!(got.1 == *logits, "{label}: logits differ");
                let counts = e.codrafter_counts();
                total[0] += e.dflash2_rounds();
                total[1] += e.dflash2_counts().1;
                total[2] += counts.copied;
                total[3] += counts.graft_accepted;
            }
            println!(
                "nvfp4={nvfp4} width={width} codrafter={codrafter}: identical; \
                 rounds, accepted, copied, grafted = {total:?}"
            );
            assert!(codrafter == (total[2] > 0) && codrafter == (total[3] > 0));
        }
    }
}

#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn exact_keeps_its_reference_hashes_and_sixteen_rows() {
    let mut e = load(1024, true);
    assert_eq!(e.exec_mode(), ExecMode::Exact);
    for width in [None, Some(64)] {
        e.set_verify_width(width).unwrap();
        e.configure_codrafter(true, true);
        assert_eq!(e.verify_width(), 16);
        for (n, hash) in [(32, "3e6fceddff6aade1"), (512, "b564c84f2ab56665")] {
            e.reset_caches().unwrap();
            let prompt = [954, 7963, 323, 11698, 373];
            let params = SamplingParams::default();
            let out = generate_stream(&mut e, &prompt, n, &params, &mut |_| true).unwrap();
            assert_eq!(fnv(&out.token_ids), hash, "{n} tokens, {width:?}");
            assert_eq!(e.codrafter_counts(), Default::default());
        }
    }
    for bad in [0, 1, 8, 17, 65, 128] {
        assert!(e.set_verify_width(Some(bad)).is_err());
    }
}

#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn defaults_follow_the_kv_format_without_the_codrafter() {
    let tok = BareTokenizer::from_dir(model_dir()).unwrap();
    let prompt = cases(&tok).pop().unwrap().prompt;
    let mut e = load(2048, true);
    let run = |e: &mut MuseGlimmerEngine| {
        e.reset_caches().unwrap();
        let out = generate_stream(e, &prompt, 96, &SamplingParams::default(), &mut |_| true);
        (out.unwrap().token_ids, e.dflash2_counts(), e.dflash2_rounds())
    };
    assert_eq!(e.verify_width(), 16);
    e.set_exec_mode(ExecMode::Fast).unwrap();
    // Back to BF16 at the end: every switch must replace the captured graphs.
    for (nvfp4, width) in [(false, 64), (true, 32), (false, 64)] {
        e.set_nvfp4_kv(nvfp4).unwrap();
        assert_eq!(e.verify_width(), width);
        let auto = run(&mut e);
        // The prompt repeats itself, which a co-drafter would copy.
        assert_eq!(e.codrafter_counts(), Default::default());
        for explicit in WIDTHS {
            e.set_verify_width(Some(explicit)).unwrap();
            assert_eq!(e.verify_width(), explicit);
            let got = run(&mut e);
            assert_eq!(got.0, auto.0);
            if explicit == width {
                assert_eq!(got, auto);
            }
        }
        e.set_verify_width(None).unwrap();
    }
}

/// Interleaved comparison of verify widths and proposal sources on recorded conversations.
///
/// `MUSE_TRACES` is `stage0_traces.json`, `MUSE_BENCH_OUT` the JSON result. `MUSE_BENCH_ARMS`
/// lists arms like `16`, `32+c`, `32+cw` and `32+cwk`: width, then `c`o-drafter, `w`orkspace
/// and calibrator (`k`). Each pass visits the arms in order, and every other one in reverse.
#[test]
#[ignore = "GB10 benchmark; requires MUSE_TRACES and MUSE_BENCH_OUT"]
fn benchmark_verify_widths() {
    let env = |name: &str, default: &str| std::env::var(name).unwrap_or_else(|_| default.into());
    let traces: Value =
        serde_json::from_slice(&std::fs::read(env("MUSE_TRACES", "")).unwrap()).unwrap();
    let limit: usize = env("MUSE_BENCH_TOKENS", "192").parse().unwrap();
    let passes: usize = env("MUSE_BENCH_PASSES", "2").parse().unwrap();
    let nvfp4 = env("MUSE_BENCH_NVFP4", "0") == "1";
    let arms = env("MUSE_BENCH_ARMS", "16,32,48,64,16+c,32+c,48+c,64+c");
    let arms: Vec<&str> = arms.split(',').collect();
    let only = env("MUSE_BENCH_WORKLOADS", "");
    let modes = env("MUSE_BENCH_MODES", "greedy,sampled");
    let dir = model_dir();
    let tok = BareTokenizer::from_dir(&dir).unwrap();

    let mut workloads: Vec<(String, Vec<Vec<u32>>)> = Vec::new();
    for (name, w) in traces["models"]["muse_glimmer"]["workloads"].as_object().unwrap() {
        let ids = |t: &Value| serde_json::from_value(t["tokenization"]["prompt_ids"].clone()).unwrap();
        workloads.push((name.clone(), w["turns"].as_array().unwrap().iter().map(ids).collect()));
    }
    let code = std::fs::read_to_string(sources().join("lookup.rs")).unwrap();
    let head: String = code.lines().take(110).collect::<Vec<_>>().join("\n");
    let edit = "Rename `push_tokens` to `append` in this file. Answer with the whole file only.";
    workloads.push(("copy_edit".into(), vec![chat(&tok, &format!("{edit}\n\n{head}"))]));
    let long = tok
        .encode(&std::fs::read_to_string(sources().join("engine.rs")).unwrap(), false)
        .unwrap();
    for n in [2048, 8192, 32768] {
        let text = tok.decode(&long[..n - 64], false).unwrap();
        let ask = "Explain what this code does, then write one more unit test for it.";
        workloads.push((format!("ctx_{n}"), vec![chat(&tok, &format!("{text}\n\n{ask}"))]));
    }
    workloads.retain(|(name, _)| only.is_empty() || only.split(',').any(|o| o == name));

    let workspace = arms.iter().any(|a| a.contains('w')).then(|| index(&tok, &sources()));
    let mut e = load(34000, true);
    e.set_exec_mode(ExecMode::Fast).unwrap();
    e.set_nvfp4_kv(nvfp4).unwrap();
    let guard = MemoryGuard::new(Default::default());
    let identity =
        MuseCacheIdentity::from_engine(&dir, &e, ExecMode::Fast, nvfp4, Some(&assistant_dir()));
    let mut cache = MusePrefixCache::new(1, &e, &guard, identity.unwrap(), None).unwrap();
    let mut rows = Vec::new();
    let mut outputs = std::collections::HashMap::new();
    for mode in modes.split(',') {
        let params = match mode {
            "greedy" => SamplingParams::default(),
            _ => sampled(0.2, 0.8, 8, 42),
        };
        for (name, turns) in &workloads {
            for pass in 0..passes {
                let mut order = arms.clone();
                if pass % 2 == 1 {
                    order.reverse();
                }
                for arm in order {
                    let (width, flags) = arm.split_once('+').unwrap_or((arm, ""));
                    e.set_verify_width(Some(width.parse().unwrap())).unwrap();
                    let index = workspace.clone().filter(|_| flags.contains('w'));
                    e.set_workspace_index(index);
                    e.configure_codrafter(flags.contains('c'), flags.contains('k'));
                    e.reset_caches().unwrap();
                    if pass == 0 {
                        // Capture this width's graphs outside of the timed part.
                        let copy: Vec<u32> = (0..80).chain(0..20).map(|i| 900 + i * 7).collect();
                        generate_stream(&mut e, &copy, 24, &params, &mut |_| true).unwrap();
                        e.reset_caches().unwrap();
                    }
                    for (turn, prompt) in turns.iter().enumerate() {
                        let reuse = cache.prepare(&mut e, prompt).unwrap().reuse;
                        let first = e.prefill(&prompt[reuse..]).unwrap();
                        cache.checkpoint_prompt(&mut e).unwrap();
                        let before = (e.dflash2_rounds(), e.dflash2_counts(), e.codrafter_counts());
                        let out = generate_guided_stream(
                            &mut e,
                            params.history(prompt),
                            first,
                            // A copy only starts after the reasoning.
                            if name == "copy_edit" { 4 * limit } else { limit },
                            &params,
                            None,
                            &mut |_| true,
                            std::time::Instant::now(),
                        )
                        .unwrap();
                        let (rounds, counts, co) = before;
                        let now = e.codrafter_counts();
                        let key = (mode, name.clone(), turn);
                        let want = outputs.entry(key).or_insert_with(|| out.token_ids.clone());
                        assert!(*want == out.token_ids, "{arm} changed {name} turn {turn}");
                        rows.push(json!({
                            "mode": mode, "workload": name, "turn": turn, "pass": pass, "arm": arm,
                            "nvfp4_kv": nvfp4, "prompt": prompt.len(), "reused": reuse,
                            "tokens": out.token_ids.len(), "decode_ms": out.decode_ms,
                            "tok_s": out.decode_tok_s, "hash": fnv(&out.token_ids),
                            "rounds": e.dflash2_rounds() - rounds,
                            "proposed": e.dflash2_counts().0 - counts.0,
                            "accepted": e.dflash2_counts().1 - counts.1,
                            "copies": now.copies - co.copies, "copied": now.copied - co.copied,
                            "grafted": now.grafted - co.grafted,
                            "graft_accepted": now.graft_accepted - co.graft_accepted,
                        }));
                    }
                }
            }
            let line = |arm: &&str| {
                let of = |key: &str| -> f64 {
                    let same = |r: &&Value| {
                        r["arm"] == **arm && r["workload"] == *name && r["mode"] == mode
                    };
                    rows.iter().filter(same).map(|r| r[key].as_f64().unwrap()).sum()
                };
                format!("{arm} {:.1}", (of("tokens") - (passes * turns.len()) as f64) / of("decode_ms") * 1e3)
            };
            let speeds: Vec<_> = arms.iter().map(line).collect();
            println!("{mode} {name}: {}", speeds.join(" | "));
        }
    }
    std::fs::write(env("MUSE_BENCH_OUT", ""), serde_json::to_string(&rows).unwrap()).unwrap();
}
