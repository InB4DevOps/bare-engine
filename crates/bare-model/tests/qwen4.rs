use bare_model::qwen4::Qwen4Tokenizer;
use bare_model::ModelKind;

#[test]
fn duplicate_shard_binding_is_not_overwritten() {
    let dir = std::env::temp_dir().join(format!("bare-duplicate-index-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let index = dir.join("model.safetensors.index.json");
    std::fs::write(
        &index,
        r#"{"weight_map":{"expert.weight":"a","expert.weight":"b"}}"#,
    )
    .unwrap();
    let error = bare_model::ShardedSafetensors::open_dir(&dir)
        .err()
        .unwrap();
    std::fs::remove_file(index).unwrap();
    std::fs::remove_dir(dir).unwrap();
    assert!(
        error.contains("duplicate indexed tensor expert.weight"),
        "{error}"
    );
}

#[test]
#[ignore = "requires GB10 and the pinned RadixArk weights; set BARE_QWEN4_DIR"]
fn qwen4_reset_and_chunked_prefill_agree() {
    use bare_model::{qwen4::Qwen4Engine, BareModelEngine};
    use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig};
    let dir = std::env::var("BARE_QWEN4_DIR").unwrap();
    let mut engine = Qwen4Engine::load(
        std::path::Path::new(&dir),
        &MemoryGuard::new(MemoryGuardConfig::default()),
        Some(16),
    )
    .unwrap();
    let prompt = [785, 6722, 315, 9625, 374];
    let whole = engine.prefill(&prompt).unwrap();
    let logits = engine.logits().to_vec();
    assert!(logits.iter().all(|l| l.is_finite()));
    assert!(engine.prefill(&[0; 12]).is_err());
    assert_eq!(engine.pos(), 5);
    engine.reset_caches().unwrap();
    engine.prefill(&prompt[..4]).unwrap();
    assert_eq!(engine.decode_step(prompt[4]).unwrap(), whole);
    assert_eq!(logits, engine.logits());
    assert!(engine.is_eos(248046) && engine.is_eos(248044));
}

#[test]
fn qwen4_context_respects_complete_state_budget() {
    use bare_model::qwen4::Qwen4MemoryPlan;
    let exact = Qwen4MemoryPlan::new(1_048_576, u64::MAX, Some(8193)).unwrap();
    // Each of the ten sparse layers owns its BF16 KV, compressed keys,
    // 16-head score panel, selected positions and four-head index queries.
    let per_layer = 8193 * 2 * 512 * 2 + 2048 * 128 * 2
        + 256 * (2051 * 16 + 2052 + 512) * 4;
    assert!(exact.context_bytes >= 10 * per_layer);
    assert!(Qwen4MemoryPlan::new(1_048_576, exact.runtime_bytes() - 1, Some(8193)).is_err());
    assert!(Qwen4MemoryPlan::new(1_048_576, exact.runtime_bytes(), Some(8193)).is_ok());
    for bad in [0, usize::MAX] {
        assert!(Qwen4MemoryPlan::new(1_048_576, u64::MAX, Some(bad)).is_err());
    }
}

#[test]
#[ignore = "requires pinned Qwen4 tokenizer files; set BARE_QWEN4_DIR"]
fn qwen4_matches_reference_prompt_ids() {
    let dir = std::env::var("BARE_QWEN4_DIR").unwrap();
    let tokenizer = Qwen4Tokenizer::from_dir(std::path::Path::new(&dir)).unwrap();
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("fixtures/qwen4/prompts.json")).unwrap();
    for c in cases {
        let got = match c["messages"].as_array() {
            Some(msgs) => tokenizer
                .encode_chat(msgs, if c["effort"] == "off" { 0.0 } else { 0.9 })
                .unwrap(),
            None => tokenizer.encode_raw(c["raw"].as_str().unwrap()),
        };
        assert_eq!(serde_json::json!(got), c["input_ids"]);
    }
}

#[test]
fn qwen4_multimodal_config_selects_its_own_text_backend() {
    let kind = ModelKind::detect_json(
        r#"{"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text"}}"#,
    )
    .expect("Qwen4 outer config");
    assert_ne!(kind, ModelKind::Qwen3Moe);
}

/// Run against the JSON written by scripts/qwen4_reference.py. Always feed the
/// fixture's next token, even after a greedy divergence.
#[test]
#[ignore = "requires GB10 and BARE_QWEN4_DIR; optionally override BARE_QWEN4_TRACE"]
fn qwen4_teacher_forced_parity() {
    use bare_model::{qwen4::Qwen4Engine, BareModelEngine};
    use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig};
    #[derive(serde::Deserialize)]
    struct Trace {
        revision: String,
        input_ids: Vec<u32>,
        forced_ids: Vec<u32>,
        greedy_ids: Vec<u32>,
        logprobs: Vec<f64>,
    }
    #[derive(serde::Deserialize)]
    struct Capture {
        cases: Vec<Trace>,
    }
    let data = std::env::var_os("BARE_QWEN4_TRACE")
        .map(|path| std::fs::read(path).unwrap())
        .unwrap_or_else(|| include_bytes!("fixtures/qwen4/sglang-gb10.json").to_vec());
    let fixture: Capture = serde_json::from_slice(&data).unwrap();
    let context = fixture
        .cases
        .iter()
        .map(|t| t.input_ids.len() + t.forced_ids.len())
        .max()
        .unwrap();
    let dir = std::env::var("BARE_QWEN4_DIR").unwrap();
    let mut engine = Qwen4Engine::load(
        std::path::Path::new(&dir),
        &MemoryGuard::new(MemoryGuardConfig::default()),
        Some(context),
    )
    .unwrap();
    let mut native = 0.;
    let mut teacher = 0.;
    let mut count = 0;
    let mut first = None;
    for (case, t) in fixture.cases.iter().enumerate() {
        assert_eq!(t.revision, "7d83fac3c8f038eebf69d6373e332853fb5001a7");
        assert!(!t.forced_ids.is_empty());
        assert_eq!(t.forced_ids.len(), t.logprobs.len());
        assert_eq!(t.forced_ids.len(), t.greedy_ids.len());
        engine.reset_caches().unwrap();
        let mut greedy = engine.prefill(&t.input_ids).unwrap();
        for (i, &id) in t.forced_ids.iter().enumerate() {
            let logits = engine.logits();
            let max = f64::from(logits[greedy as usize]);
            let log_z = max
                + logits
                    .iter()
                    .map(|&x| (f64::from(x) - max).exp())
                    .sum::<f64>()
                    .ln();
            let logprob = f64::from(logits[id as usize]) - log_z;
            println!("case={case} offset={i} native={greedy} reference={} forced={id} logprob={logprob:.5} reference_logprob={:.5}", t.greedy_ids[i],t.logprobs[i]);
            if greedy != t.greedy_ids[i] {
                first.get_or_insert((case, i, greedy, t.greedy_ids[i]));
            }
            native -= logprob;
            teacher -= t.logprobs[i];
            count += 1;
            if i + 1 < t.forced_ids.len() {
                greedy = engine.decode_step(id).unwrap();
            }
        }
    }
    println!(
        "{count} positions, mean NLL BARE={:.6} SGLang={:.6}; first greedy divergence={first:?}",
        native / f64::from(count),
        teacher / f64::from(count)
    );
    assert!(
        first.is_none(),
        "greedy divergence; review teacher-forced NLL"
    );
}
