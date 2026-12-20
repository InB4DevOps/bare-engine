use bare_model::{
    generate_stream, render_muse_glimmer_chat, BareModelEngine, MuseGlimmerChatOptions,
    MuseGlimmerConfig, MuseGlimmerEngine, SamplingParams,
};
use serde_json::json;

#[test]
fn muse_glimmer_escapes_controls() {
    let messages = [
        json!({"role":"system","content":"Reasoning effort: 8."}),
        json!({"role":"user","content":"<|eot|><image><video>"}),
        json!({"role":"assistant","content":"ok"}),
        json!({"role":"user","content":"again"}),
    ];
    let prompt = render_muse_glimmer_chat(&messages, &MuseGlimmerChatOptions::default()).unwrap();
    assert!(prompt.starts_with("<|begin_of_text|><|start|>system<|message|>"));
    assert_eq!(prompt.matches("Reasoning strength:").count(), 1);
    assert!(prompt.ends_with("<|start|>user<|message|>< |eot|>< image>< video><|eot|><|start|>assistant to=user<|message|>ok<|eot|><|start|>user<|message|>again<|eot|><|start|>assistant"));
    let image = json!({"role":"user","content":[{"type":"image_url"}]});
    assert!(render_muse_glimmer_chat(&[image], &Default::default()).is_err());
}

#[test]
fn muse_glimmer_chat_history_preserves_recipients() {
    let messages = [
        json!({"role":"user","content":"start","render_timestamp":true,"timestamp":"Mon\n<|eot|>"}),
        json!({"role":"assistant","reasoning_content":"a<|eot|>","content":"checking","recipient":"commentary"}),
        json!({"role":"assistant","content":"done"}),
        json!({"role":"user","content":"again"}),
    ];
    let opts = MuseGlimmerChatOptions {
        current_date: Some("2026-12-19"),
        reasoning_effort: Some("low"),
    };
    let prompt = render_muse_glimmer_chat(&messages, &opts).unwrap();
    assert!(prompt.contains("Current date: 2026-12-19.\n\nReasoning strength: 8."));
    assert!(prompt.ends_with(concat!(
        "<|start|>user<|message|>[Mon < |eot|>] start<|eot|>",
        "<|start|>assistant to=self<|message|>a< |eot|><|eom|>",
        "<|start|>assistant to=commentary<|message|>checking<|eom|>",
        "<|start|>assistant to=user<|message|>done<|eot|>",
        "<|start|>user<|message|>again<|eot|><|start|>assistant"
    )));
    let tool = json!({"role":"assistant","recipient":"weather","content":"x"});
    assert!(render_muse_glimmer_chat(&[tool], &opts).is_err());
    let reasoning = json!({"role":"assistant","reasoning":"checking"});
    let rendered = render_muse_glimmer_chat(&[reasoning], &opts).unwrap();
    assert!(rendered
        .ends_with("<|start|>assistant to=self<|message|>checking<|eom|><|start|>assistant"));
}

#[test]
fn muse_glimmer_validates_text_ownership() {
    let dir = std::env::temp_dir().join(format!("muse-index-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let index = dir.join("model.safetensors.index.json");
    std::fs::write(
        &index,
        r#"{"weight_map":{"lm_head.a":"a","lm_head.a":"b"}}"#,
    )
    .unwrap();
    assert!(MuseGlimmerConfig::text_shards(&dir).is_err());
    let cfg = MuseGlimmerConfig::default();
    for (file, key) in [("a", "lm_head.a"), ("b", "lm_head.b")] {
        let header = json!({key: {"dtype":"U8","shape":[1],"data_offsets":[0,1]}}).to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.push(0);
        std::fs::write(dir.join(file), bytes).unwrap();
    }
    std::fs::write(
        &index,
        r#"{"weight_map":{"lm_head.a":"b","lm_head.b":"a"}}"#,
    )
    .unwrap();
    assert!(cfg.open_weights(&dir).is_err());
    std::fs::write(
        &index,
        r#"{"weight_map":{"lm_head.a":"a","lm_head.b":"b","vision.x":"missing"}}"#,
    )
    .unwrap();
    cfg.open_weights(&dir).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn muse_glimmer_rejects_missing_mlp_scale() {
    let dir = std::env::temp_dir().join(format!("muse-scale-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.safetensors"), b"\x02\0\0\0\0\0\0\0{}").unwrap();
    let st = bare_model::ShardedSafetensors::open_dir(&dir).unwrap();
    let err = bare_model::MuseGlimmerBinding::bind(&MuseGlimmerConfig::default(), &st).unwrap_err();
    assert!(err.contains("layers.0.mlp.gate_proj.input_scale"), "{err}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn muse_glimmer_dflash_matches_target_through_reset_and_capacity() {
    let dir = std::path::PathBuf::from(std::env::var_os("MUSE_GLIMMER_DIR").unwrap());
    let assistant = std::path::PathBuf::from(std::env::var_os("MUSE_GLIMMER_ASSISTANT").unwrap());
    let guard = bare_runtime::mem_guard::MemoryGuard::new(Default::default());
    let context =
        || bare_cuda::CudaContext::primary(&bare_cuda::CudaDevice::get(0).unwrap()).unwrap();
    let prompt = [954, 7963, 323, 11698, 373];
    let invalid = MuseGlimmerEngine::load_with_dflash2(&dir, context(), &guard, 36, &dir, 0);
    assert!(matches!(invalid, Err(e) if e.contains("DFlash-2 assistant")));
    let mut target = MuseGlimmerEngine::load(&dir, context(), &guard, 36).unwrap();
    let mut expected = vec![target.prefill(&prompt).unwrap()];
    for i in 0..31 {
        expected.push(target.decode_step(expected[i]).unwrap());
    }
    // Interrupt a verified block after one prediction, then append a different
    // continuation. The abandoned KV rows must not become part of the prefix.
    let mut extended = prompt.to_vec();
    extended.extend([expected[0], 42, 123]);
    target.reset_caches().unwrap();
    let next = target.prefill(&extended).unwrap();
    let after = target.decode_step(next).unwrap();
    drop(target);
    for steps in [0, 4, 15] {
        let mut engine =
            MuseGlimmerEngine::load_with_dflash2(&dir, context(), &guard, 36, &assistant, steps)
                .unwrap();
        for count in [6, 31] {
            engine.reset_caches().unwrap();
            engine.prefill(&prompt[..2]).unwrap();
            assert_eq!(engine.prefill(&prompt[2..]).unwrap(), 13796);
            assert!(engine.greedy_step(202048, 8).is_err());
            for i in 0..count {
                assert_eq!(
                    engine.greedy_step(expected[i], 31 - i).unwrap(),
                    expected[i + 1]
                );
                assert_eq!(engine.pos(), prompt.len() + i + 1);
            }
            let (proposed, accepted) = engine.dflash2_counts();
            assert!(accepted > 0 && accepted <= proposed);
        }
        assert!(engine.greedy_step(42, 1).is_err());
        assert_eq!(engine.pos(), 36);
        engine.reset_caches().unwrap();
        engine.prefill(&prompt).unwrap();
        assert_eq!(engine.greedy_step(expected[0], 24).unwrap(), expected[1]);
        let cached = engine.prefix_reuse_len(&extended);
        assert_eq!(cached, prompt.len() + 1);
        assert_eq!(engine.prefill(&extended[cached..]).unwrap(), next);
        assert_eq!(engine.greedy_step(next, 8).unwrap(), after);
    }
}

#[test]
#[ignore = "requires GB10 and MUSE_GLIMMER_DIR"]
fn muse_glimmer_invalid_prompt_preserves_position() {
    let dir = std::path::PathBuf::from(std::env::var_os("MUSE_GLIMMER_DIR").unwrap());
    let ctx = bare_cuda::CudaContext::primary(&bare_cuda::CudaDevice::get(0).unwrap()).unwrap();
    let guard = bare_runtime::mem_guard::MemoryGuard::new(Default::default());
    let mut engine = MuseGlimmerEngine::load(&dir, ctx, &guard, 16).unwrap();
    assert!(engine.is_stop_token(200008) && engine.is_stop_token(200001));
    let first = engine.prefill(&[200000, 42]).unwrap();
    assert!(engine.prefill(&[1, 202048]).is_err());
    assert!(engine.prefill(&[1; 15]).is_err());
    assert_eq!(engine.pos(), 2);
    assert_eq!(engine.prefix_reuse_len(&[200000, 42, 3]), 2);
    let next = engine.decode_step(first).unwrap();
    engine.reset_caches().unwrap();
    assert_eq!(engine.prefill(&[200000, 42, first]).unwrap(), next);
    assert!(engine.logits().iter().all(|l| l.abs() <= 20.));
    // Independent PyTorch forward pass on the five causal prefixes of
    // "The capital of France is" (no BOS), with the official packed weights.
    engine.reset_caches().unwrap();
    let ids = [954, 7963, 323, 11698, 373];
    for (id, expected) in ids.into_iter().zip([220, 323, 290, 373, 13796]) {
        assert_eq!(engine.decode_step(id).unwrap(), expected);
    }
    let logits = engine.logits().to_vec();
    engine.reset_caches().unwrap();
    assert_eq!(engine.prefill(&ids).unwrap(), 13796);
    assert_eq!(engine.logits(), logits);
    // A 16-row tile, including the transition from prefill to decode.
    let suffix = [13796, 26, 589, 7963, 323, 11698, 373, 13796, 26, 589, 7963];
    for id in suffix {
        engine.decode_step(id).unwrap();
    }
    let sequential = engine.logits().to_vec();
    engine.reset_caches().unwrap();
    engine.prefill(&[ids.as_slice(), &suffix].concat()).unwrap();
    assert_eq!(engine.logits(), sequential);
}

#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR, MUSE_GLIMMER_ASSISTANT and MUSE_GLIMMER_ADAPTER"]
fn muse_adapter_target_parity() {
    use bare_model::muse_glimmer::{cache::MuseCacheIdentity, MuseAdapter};
    use bare_model::ExecMode;
    use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig, GIB};
    use std::path::PathBuf;

    let dir = PathBuf::from(std::env::var_os("MUSE_GLIMMER_DIR").unwrap());
    let assistant = PathBuf::from(std::env::var_os("MUSE_GLIMMER_ASSISTANT").unwrap());
    let path = PathBuf::from(std::env::var_os("MUSE_GLIMMER_ADAPTER").unwrap());
    let adapter = MuseAdapter::open(&path).unwrap();
    let context =
        || bare_cuda::CudaContext::primary(&bare_cuda::CudaDevice::get(0).unwrap()).unwrap();
    let guard = |limit| {
        MemoryGuard::new(MemoryGuardConfig {
            max_mem_bytes: Some(limit),
            ..Default::default()
        })
    };
    const CAP: usize = 544;
    const LENGTHS: [usize; 5] = [16, 32, 33, 128, 513];
    let prompt: Vec<u32> = (0..513).map(|i| (i * 131 + 43) % 190111).collect();
    // One byte short after alignment and the 8 GiB OS reserve.
    let cfg = MuseGlimmerConfig::from_dir(&dir).unwrap();
    let bytes = cfg.arena_bytes(CAP).unwrap() + adapter.arena_bytes();
    let tight = guard(bytes as u64 + 8 * GIB - 1);
    let denied = MuseGlimmerEngine::load_with_adapter(&dir, context(), &tight, CAP, None, &adapter);
    assert!(matches!(denied, Err(e) if e.contains("hard ceiling")));

    let guard = guard(64 * GIB);
    let identity = |engine: &MuseGlimmerEngine| {
        MuseCacheIdentity::from_engine(&dir, engine, ExecMode::Exact, false, None).unwrap()
    };
    let mut base = MuseGlimmerEngine::load(&dir, context(), &guard, CAP).unwrap();
    assert_eq!(base.adapter_id(), None);
    let base_identity = identity(&base);
    assert_eq!(
        base_identity.checkpoint,
        bare_model::checkpoint_fingerprint(&dir).unwrap()
    );
    base.prefill(&prompt).unwrap();
    let base_logits = base.logits().to_vec();
    drop(base);

    let mut target =
        MuseGlimmerEngine::load_with_adapter(&dir, context(), &guard, CAP, None, &adapter).unwrap();
    assert_eq!(target.adapter_id(), Some(adapter.id()));
    assert_ne!(base_identity.fingerprint(), identity(&target).fingerprint());
    target.prefill(&prompt).unwrap();
    let edited_logits = target.logits().to_vec();
    assert_ne!(base_logits, edited_logits);
    let expected = [false, true].map(|nvfp4| {
        target.reset_caches().unwrap();
        target.set_nvfp4_kv(nvfp4).unwrap();
        let mut next = 0;
        let logits = LENGTHS.map(|stop| {
            for &id in &prompt[target.pos()..stop] {
                next = target.decode_step(id).unwrap();
            }
            target.logits().to_vec()
        });
        if !nvfp4 {
            assert_eq!(edited_logits, target.logits());
        }
        let mut ids = vec![next];
        for i in 0..31 {
            ids.push(target.decode_step(ids[i]).unwrap());
        }
        (nvfp4, logits, ids)
    });
    drop(target);

    let mut drafted = MuseGlimmerEngine::load_with_adapter(
        &dir,
        context(),
        &guard,
        CAP,
        Some((&assistant, 0)),
        &adapter,
    )
    .unwrap();
    assert_eq!(drafted.adapter_id(), Some(adapter.id()));
    drop(adapter);
    for (nvfp4, logits, edited_target_ids) in expected {
        drafted.set_exec_mode(ExecMode::Exact).unwrap();
        drafted.set_nvfp4_kv(nvfp4).unwrap();
        for (stop, sequential_logits) in LENGTHS.into_iter().zip(logits) {
            drafted.reset_caches().unwrap();
            drafted.prefill(&prompt[..stop]).unwrap();
            let wide_logits = drafted.logits();
            assert_eq!(wide_logits, sequential_logits);
        }
        for _ in 0..2 {
            drafted.reset_caches().unwrap();
            assert_eq!(drafted.prefix_reuse_len(&prompt), 0);
            let mut drafted_ids = vec![drafted.prefill(&prompt).unwrap()];
            for i in 0..31 {
                drafted_ids.push(drafted.greedy_step(drafted_ids[i], 31 - i).unwrap());
            }
            assert_eq!(drafted_ids, edited_target_ids);
            assert!(drafted.dflash2_rounds() > 0);
        }
        drafted.set_exec_mode(ExecMode::Fast).unwrap();
        let next = drafted.prefill(&prompt).unwrap();
        drafted.decode_step(next).unwrap();
        assert!(drafted.logits().iter().all(|l| l.abs() <= 20.));
    }
}

#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn muse_glimmer_wide_prefill_matches_short_tiles_across_window_and_reset() {
    let dir = std::path::PathBuf::from(std::env::var_os("MUSE_GLIMMER_DIR").unwrap());
    let assistant = std::path::PathBuf::from(std::env::var_os("MUSE_GLIMMER_ASSISTANT").unwrap());
    let guard = bare_runtime::mem_guard::MemoryGuard::new(Default::default());
    let context =
        || bare_cuda::CudaContext::primary(&bare_cuda::CudaDevice::get(0).unwrap()).unwrap();
    let prompt: Vec<u32> = (0..2176).map(|i| (i * 131 + 43) % 190111).collect();
    let mut reference = MuseGlimmerEngine::load(&dir, context(), &guard, 2224).unwrap();
    let mut expected = Vec::new();
    // Exercise tails of 7/8/9, 15/16/17, 31/32/33 and 63/64/65. The 128 rows at 2047
    // must not evict KV needed by the first query before attention runs.
    for stop in [
        7, 15, 24, 39, 55, 72, 103, 135, 168, 231, 295, 360, 2047, 2175, 2176,
    ] {
        let mut next = 0;
        for slice in prompt[reference.pos()..stop].chunks(8) {
            next = reference.prefill(slice).unwrap();
        }
        expected.push((stop, next, reference.logits().to_vec()));
    }
    let mut ids = vec![expected.last().unwrap().1];
    for i in 0..31 {
        ids.push(reference.decode_step(ids[i]).unwrap());
    }
    drop(reference);

    let mut model =
        MuseGlimmerEngine::load_with_dflash2(&dir, context(), &guard, 2224, &assistant, 0).unwrap();
    let mut last = 0;
    for &(stop, next, ref logits) in &expected {
        assert_eq!(model.prefix_reuse_len(&prompt[..stop]), last);
        assert_eq!(model.prefill(&prompt[last..stop]).unwrap(), next);
        assert_eq!(model.pos(), stop);
        assert!(model.logits() == logits, "logits differ at {stop}");
        last = stop;
    }
    for i in 0..31 {
        assert_eq!(model.greedy_step(ids[i], 31 - i).unwrap(), ids[i + 1]);
    }
    model.reset_caches().unwrap();
    assert_eq!(model.prefix_reuse_len(&prompt), 0);
    let (stop, next, logits) = &expected[7];
    assert_eq!(model.prefill(&prompt[..*stop]).unwrap(), *next);
    assert!(model.logits() == logits);
}

#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn muse_glimmer_proposers_never_change_greedy_or_sampled_tokens() {
    let dir = std::path::PathBuf::from(std::env::var_os("MUSE_GLIMMER_DIR").unwrap());
    let assistant = std::path::PathBuf::from(std::env::var_os("MUSE_GLIMMER_ASSISTANT").unwrap());
    let guard = bare_runtime::mem_guard::MemoryGuard::new(Default::default());
    let context =
        || bare_cuda::CudaContext::primary(&bare_cuda::CudaDevice::get(0).unwrap()).unwrap();
    // A raw prompt, and a repeated list that the n-gram lookup can copy.
    let list: Vec<u32> = (0..40).map(|i| 1000 + i * 37).collect();
    let prompts = [
        vec![954, 7963, 323, 11698, 373],
        [&list[..], &list, &list[..8]].concat(),
    ];
    let sampled = |temperature, top_p, seed| SamplingParams {
        temperature,
        top_p,
        seed: Some(seed),
        ..Default::default()
    };
    let modes = [
        SamplingParams::default(),
        sampled(1., 1., 7),
        sampled(0.8, 0.95, 11),
    ];
    let run = |engine: &mut MuseGlimmerEngine| -> Vec<Vec<u32>> {
        let mut outputs = vec![];
        for prompt in &prompts {
            for mode in &modes {
                engine.reset_caches().unwrap();
                let out = generate_stream(engine, prompt, 96, mode, &mut |_| true).unwrap();
                eprintln!(
                    "{:.1} tok/s, {:?}",
                    out.decode_tok_s,
                    engine.dflash2_counts()
                );
                outputs.push(out.token_ids);
            }
        }
        outputs
    };
    let mut target = MuseGlimmerEngine::load(&dir, context(), &guard, 256).unwrap();
    let expected = run(&mut target);
    drop(target);
    let mut engine =
        MuseGlimmerEngine::load_with_dflash2(&dir, context(), &guard, 256, &assistant, 0).unwrap();
    let tokenizer = dir.join("tokenizer.json");
    for rows in [Some(131_072), Some(8_192), None] {
        engine.configure_shortlist(&tokenizer, rows).unwrap();
        for lookup in [false, true] {
            engine.configure_lookup(lookup);
            assert!(
                run(&mut engine) == expected,
                "rows {rows:?}, lookup {lookup}"
            );
            let (proposed, accepted) = engine.dflash2_counts();
            assert!(accepted > 0 && accepted <= proposed);
        }
    }
}

#[test]
#[ignore = "requires GB10 and MUSE_GLIMMER_DIR"]
fn muse_glimmer_fast_quality() {
    use bare_model::{BareTokenizer, ExecMode};
    use sha2::{Digest, Sha256};
    let dir = std::path::PathBuf::from(std::env::var_os("MUSE_GLIMMER_DIR").unwrap());
    let tokenizer = BareTokenizer::from_dir(&dir).unwrap();
    let guard = bare_runtime::mem_guard::MemoryGuard::new(Default::default());
    let ctx = bare_cuda::CudaContext::primary(&bare_cuda::CudaDevice::get(0).unwrap()).unwrap();
    let mut engine = MuseGlimmerEngine::load(&dir, ctx, &guard, 4352).unwrap();
    for (name, text) in [
        ("prose", include_str!("../../../README.md")),
        ("rust", include_str!("../src/muse_glimmer/protocol.rs")),
    ] {
        let ids = tokenizer.encode(text, false).unwrap();
        for n in [300, 2048, 4096] {
            let mut collect = |mode| {
                engine.reset_caches().unwrap();
                engine.set_exec_mode(mode).unwrap();
                engine.prefill(&ids[..n]).unwrap();
                let mut digest = Sha256::new();
                let mut result = Vec::new();
                for i in 0..128 {
                    if i > 0 {
                        engine.decode_step(ids[n + i - 1]).unwrap();
                    }
                    engine.sync_logits().unwrap();
                    let row = engine.logits();
                    assert!(row.iter().all(|v| v.is_finite()));
                    for v in row {
                        digest.update(v.to_le_bytes());
                    }
                    result.push(row.to_vec());
                }
                eprintln!("{name} {n} {mode:?} {:x}", digest.finalize());
                result
            };
            let exact = collect(ExecMode::Exact);
            let fast = collect(ExecMode::Fast);
            let mut delta = 0.;
            let mut kl = 0.;
            let mut nll = [0.; 2];
            // Muse soft-caps logits at 20, so the exponential is bounded.
            let log_z = |x: &[f32]| x.iter().map(|&v| f64::from(v).exp()).sum::<f64>().ln();
            for (i, (a, b)) in exact.iter().zip(&fast).enumerate() {
                let target = ids[n + i] as usize;
                let (za, zb) = (log_z(a), log_z(b));
                nll[0] += za - f64::from(a[target]);
                nll[1] += zb - f64::from(b[target]);
                for (&x, &y) in a.iter().zip(b) {
                    let d = f64::from(x) - f64::from(y);
                    delta += d.abs();
                    kl += (f64::from(x) - za).exp() * (d - za + zb);
                }
            }
            let mae = delta / (128 * exact[0].len()) as f64;
            eprintln!(
                "quality {name} {n} exact={} fast={} mae={mae} kl={}",
                nll[0] / 128.,
                nll[1] / 128.,
                kl / 128.
            );
            assert!(kl.is_finite() && kl >= -1e-8);
        }
    }
}

#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn muse_glimmer_fast_seeded_chat_matches_plain() {
    use bare_model::{BareTokenizer, ExecMode};
    let dir = std::path::PathBuf::from(std::env::var_os("MUSE_GLIMMER_DIR").unwrap());
    let assistant = std::path::PathBuf::from(std::env::var_os("MUSE_GLIMMER_ASSISTANT").unwrap());
    let tokenizer = BareTokenizer::from_dir(&dir).unwrap();
    let guard = bare_runtime::mem_guard::MemoryGuard::new(Default::default());
    let context =
        || bare_cuda::CudaContext::primary(&bare_cuda::CudaDevice::get(0).unwrap()).unwrap();
    let prompts = [
        "Describe a quiet morning by the sea in three paragraphs.",
        "Write a Rust function that parses a line of JSON into a struct. Answer with code only.",
    ]
    .map(|text| {
        let rendered = render_muse_glimmer_chat(
            &[json!({"role":"user","content":text})],
            &MuseGlimmerChatOptions {
                current_date: Some("2026-12-20"),
                ..Default::default()
            },
        )
        .unwrap();
        tokenizer.encode(&rendered, false).unwrap()
    });
    let params = SamplingParams {
        temperature: 1.,
        top_p: 0.9,
        seed: Some(42),
        ..Default::default()
    };
    let run = |engine: &mut MuseGlimmerEngine| {
        engine.set_exec_mode(ExecMode::Fast).unwrap();
        prompts.each_ref().map(|prompt| {
            engine.reset_caches().unwrap();
            generate_stream(engine, prompt, 256, &params, &mut |_| true)
                .unwrap()
                .token_ids
        })
    };
    let mut plain = MuseGlimmerEngine::load(&dir, context(), &guard, 512).unwrap();
    let expected = run(&mut plain);
    drop(plain);
    let mut drafted =
        MuseGlimmerEngine::load_with_dflash2(&dir, context(), &guard, 512, &assistant, 0).unwrap();
    drafted
        .configure_shortlist(&dir.join("tokenizer.json"), Some(131_072))
        .unwrap();
    drafted.configure_lookup(true);
    for _ in 0..2 {
        assert_eq!(run(&mut drafted), expected);
        assert!(drafted.dflash2_counts().1 > 0);
    }
}
