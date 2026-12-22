use bare_model::muse_glimmer::cache::{
    payload_bytes, MuseCacheIdentity, MusePrefixCache, MuseSsdSource,
};
use bare_model::prefix_cache::ssd_cache::SsdCacheConfig;
use bare_model::{BareModelEngine, MuseGlimmerEngine};
use bare_runtime::mem_guard::MemoryGuard;
use std::path::Path;
use std::time::Instant;

fn logits_bytes(engine: &MuseGlimmerEngine) -> Vec<u8> {
    engine
        .logits()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

fn differing_bytes(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len())
}

#[test]
fn muse_fingerprint_isolates_mode_geometry_and_drafter() {
    let base = MuseCacheIdentity {
        checkpoint: [1; 16],
        max_seq_len: 4096,
        local_capacity: 2079,
        exec_mode: bare_model::ExecMode::Exact,
        nvfp4_kv: false,
        drafter: None,
    };
    let mut other = base.clone();
    other.exec_mode = bare_model::ExecMode::Fast;
    assert_ne!(base.fingerprint(), other.fingerprint());
    other = base.clone();
    other.nvfp4_kv = true;
    assert_ne!(base.fingerprint(), other.fingerprint());
    other = base.clone();
    other.max_seq_len = 8192;
    assert_ne!(base.fingerprint(), other.fingerprint());
    other = base.clone();
    other.drafter = Some("assistant".into());
    assert_ne!(base.fingerprint(), other.fingerprint());
    other = base.clone();
    other.checkpoint[0] ^= 1;
    assert_ne!(base.fingerprint(), other.fingerprint());
}

fn load_engine(max_seq: usize, draft: bool) -> Option<MuseGlimmerEngine> {
    let dir = std::env::var_os("MUSE_GLIMMER_DIR")?;
    let ctx = bare_cuda::CudaContext::primary(&bare_cuda::CudaDevice::get(0).ok()?).ok()?;
    let guard = MemoryGuard::new(Default::default());
    if draft {
        let assistant = std::env::var_os("MUSE_GLIMMER_ASSISTANT")?;
        MuseGlimmerEngine::load_with_dflash2(
            Path::new(&dir),
            ctx,
            &guard,
            max_seq,
            Path::new(&assistant),
            0,
        )
        .ok()
    } else {
        MuseGlimmerEngine::load(Path::new(&dir), ctx, &guard, max_seq).ok()
    }
}

#[test]
fn muse_l1_swap_and_bssd_restore_match_cold_prefill() {
    let Some(mut engine) = load_engine(64, false) else {
        eprintln!("skipping: set MUSE_GLIMMER_DIR for Muse cache GPU tests");
        return;
    };
    for nvfp4_kv in [false, true] {
        engine.set_nvfp4_kv(nvfp4_kv).unwrap();
        swap_and_restore(&mut engine, nvfp4_kv);
    }
}

fn swap_and_restore(engine: &mut MuseGlimmerEngine, nvfp4_kv: bool) {
    let dir = std::env::var("MUSE_GLIMMER_DIR").unwrap();
    engine.reset_caches().unwrap();
    let guard = MemoryGuard::new(Default::default());
    let identity = MuseCacheIdentity::from_engine(
        Path::new(&dir),
        engine,
        bare_model::ExecMode::Exact,
        nvfp4_kv,
        None,
    )
    .unwrap();
    let ssd_dir = std::env::temp_dir().join(format!("muse-bssd-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ssd_dir);
    let mut cache = MusePrefixCache::new(
        2,
        engine,
        &guard,
        identity,
        Some(SsdCacheConfig::new(&ssd_dir, 1 << 30)),
    )
    .unwrap();

    let prompt_a: Vec<u32> = (0..12).map(|i| 100 + i).collect();
    let prompt_b: Vec<u32> = (0..9).map(|i| 200 + i).collect();
    let mut query_a = prompt_a.clone();
    query_a.push(7);
    let live_ptrs: Vec<u64> = engine.kv_layout().iter().flat_map(|l| [l.keys, l.values]).collect();

    engine.prefill(&prompt_a).unwrap();
    let cold_a = logits_bytes(engine);
    cache.prepare(engine, &prompt_b).unwrap();
    engine.prefill(&prompt_b).unwrap();
    let pick = cache.prepare(engine, &query_a).unwrap();
    assert_eq!(pick.reuse, prompt_a.len());
    assert_eq!(engine.resident(), prompt_a.as_slice());
    assert_eq!(differing_bytes(&cold_a, &logits_bytes(engine)), 0, "L1 restore logits differ");
    let after: Vec<u64> = engine.kv_layout().iter().flat_map(|l| [l.keys, l.values]).collect();
    assert_eq!(live_ptrs, after, "L1 swap moved live KV base pointers");

    let t_spill = Instant::now();
    assert!(cache.spill_live(engine).unwrap());
    let spill_ms = t_spill.elapsed().as_secs_f64() * 1e3;

    engine.reset_caches().unwrap();
    engine.prefill(&prompt_b).unwrap();
    let t0 = Instant::now();
    let reuse = cache.restore_ssd(engine, &query_a).unwrap();
    let restore_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(reuse, prompt_a.len());
    assert_eq!(engine.resident(), prompt_a.as_slice());
    assert_eq!(differing_bytes(&cold_a, &logits_bytes(engine)), 0);
    eprintln!(
        "muse short spill_ms={spill_ms:.3} restore_ms={restore_ms:.3} payload={}",
        payload_bytes(engine, prompt_a.len())
    );
    let _ = std::fs::remove_dir_all(&ssd_dir);
}

/// The prompt runs on from the cut exactly as it would from a cold start, even after the
/// reply has overwritten ring rows that the cut needs.
#[test]
fn muse_rewind_after_wrap_matches_cold_prefill() {
    let Some(mut engine) = load_engine(3072, true) else {
        eprintln!("skipping: set MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT for rewind test");
        return;
    };
    let dir = std::env::var("MUSE_GLIMMER_DIR").unwrap();
    let guard = MemoryGuard::new(Default::default());
    let exact = bare_model::ExecMode::Exact;
    let prompt: Vec<u32> = (0..2300).map(|i| (i * 131 + 43) % 190111).collect();
    let mut next = prompt.clone();
    next.extend((0..40).map(|i| 5000 + i));
    for nvfp4_kv in [false, true] {
        engine.set_nvfp4_kv(nvfp4_kv).unwrap();
        let id = MuseCacheIdentity::from_engine(Path::new(&dir), &engine, exact, nvfp4_kv, None);
        let mut cache = MusePrefixCache::new(1, &engine, &guard, id.unwrap(), None).unwrap();
        engine.reset_caches().unwrap();
        engine.prefill(&next).unwrap();
        let cold = logits_bytes(&engine);
        for reply in [1, 300] {
            engine.reset_caches().unwrap();
            engine.prefill(&prompt).unwrap();
            cache.checkpoint_prompt(&mut engine).unwrap();
            let reply: Vec<u32> = (0..reply).map(|i| 9000 + i * 7).collect();
            engine.prefill(&reply).unwrap();
            let pick = cache.prepare(&mut engine, &next).unwrap();
            assert_eq!(pick.reuse, prompt.len());
            assert_eq!(engine.resident(), prompt.as_slice());
            engine.prefill(&next[pick.reuse..]).unwrap();
            assert_eq!(differing_bytes(&cold, &logits_bytes(&engine)), 0, "nvfp4_kv={nvfp4_kv}");
        }
        // A repeated prompt still runs its last token.
        assert_eq!(cache.prepare(&mut engine, &next).unwrap().reuse, next.len() - 1);
        engine.prefill(&next[next.len() - 1..]).unwrap();
        assert_eq!(differing_bytes(&cold, &logits_bytes(&engine)), 0);
    }
}

#[test]
fn muse_bssd_restore_across_swa_wrap_matches_cold_prefill() {
    let Some(mut engine) = load_engine(2200, false) else {
        eprintln!("skipping: set MUSE_GLIMMER_DIR for Muse cache wrap test");
        return;
    };
    let dir = std::env::var("MUSE_GLIMMER_DIR").unwrap();
    let prompt: Vec<u32> = (0..2113).map(|i| (i * 131 + 43) % 190111).collect();
    engine.prefill(&prompt).unwrap();
    let cold = logits_bytes(&engine);
    let identity = MuseCacheIdentity::from_engine(
        Path::new(&dir),
        &engine,
        bare_model::ExecMode::Exact,
        false,
        None,
    )
    .unwrap();
    let ssd_dir = std::env::temp_dir().join(format!("muse-bssd-wrap-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ssd_dir);
    let mut tier = bare_model::prefix_cache::ssd_cache::SsdPrefixTier::open(
        SsdCacheConfig::new(&ssd_dir, 2 << 30),
        identity.fingerprint(),
    )
    .unwrap();
    let t0 = Instant::now();
    {
        let src = MuseSsdSource::new(&mut engine, identity.clone()).unwrap();
        assert!(tier.spill(&src).unwrap());
    }
    let spill_ms = t0.elapsed().as_secs_f64() * 1e3;
    engine.reset_caches().unwrap();
    engine.prefill(&prompt[..16]).unwrap();
    let mut query = prompt.clone();
    query.push(1);
    let t1 = Instant::now();
    let reuse = {
        let mut dst = MuseSsdSource::new(&mut engine, identity).unwrap();
        tier.restore(&mut dst, &query, false).unwrap()
    };
    let restore_ms = t1.elapsed().as_secs_f64() * 1e3;
    assert_eq!(reuse, prompt.len());
    assert_eq!(engine.pos(), prompt.len());
    assert_eq!(
        differing_bytes(&cold, &logits_bytes(&engine)),
        0,
        "SWA wrap restore logits differ"
    );
    eprintln!(
        "muse wrap spill_ms={spill_ms:.3} restore_ms={restore_ms:.3} payload={}",
        payload_bytes(&engine, prompt.len())
    );
    let stats = tier.stats();
    eprintln!(
        "muse wrap stats spill_ms={:.3} restore_ms={:.3} direct_io={}",
        stats.last_spill_ms, stats.last_restore_ms, stats.direct_io
    );
    let _ = std::fs::remove_dir_all(ssd_dir);
}

#[test]
fn muse_l1_pointer_preserving_swap_round_trip() {
    let Some(mut engine) = load_engine(64, true) else {
        eprintln!("skipping: set MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT for draft cache test");
        return;
    };
    let dir = std::env::var("MUSE_GLIMMER_DIR").unwrap();
    let assistant = std::env::var("MUSE_GLIMMER_ASSISTANT").unwrap();
    let guard = MemoryGuard::new(Default::default());
    let identity = MuseCacheIdentity::from_engine(
        Path::new(&dir),
        &engine,
        bare_model::ExecMode::Exact,
        false,
        Some(Path::new(&assistant)),
    )
    .unwrap();
    let mut cache = MusePrefixCache::new(2, &engine, &guard, identity, None).unwrap();
    let prompt: Vec<u32> = vec![954, 7963, 323, 11698, 373];
    engine.prefill(&prompt).unwrap();
    let cold = logits_bytes(&engine);
    let live_ptrs: Vec<u64> = engine.kv_layout().iter().flat_map(|l| [l.keys, l.values]).collect();
    let other: Vec<u32> = vec![1, 2, 3, 4];
    cache.prepare(&mut engine, &other).unwrap();
    engine.prefill(&other).unwrap();
    let mut again = prompt.clone();
    again.push(13796);
    cache.prepare(&mut engine, &again).unwrap();
    assert_eq!(engine.resident(), prompt.as_slice());
    assert_eq!(differing_bytes(&cold, &logits_bytes(&engine)), 0);
    let after: Vec<u64> = engine.kv_layout().iter().flat_map(|l| [l.keys, l.values]).collect();
    assert_eq!(live_ptrs, after, "L1 swap moved live KV base pointers");
}

#[test]
#[ignore = "requires GB10 and MUSE_GLIMMER_DIR"]
fn muse_bssd_restore_succeeds_on_fresh_worker_thread_without_warmup() {
    for mode in [bare_model::ExecMode::Exact, bare_model::ExecMode::Fast] {
        fresh_worker_restore(mode);
    }
}

fn fresh_worker_restore(mode: bare_model::ExecMode) {
    let dir = std::env::var("MUSE_GLIMMER_DIR").expect("MUSE_GLIMMER_DIR");
    let ssd_dir =
        std::env::temp_dir().join(format!("muse-bssd-fresh-thread-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ssd_dir);
    let prompt: Vec<u32> = (0..128).map(|i| 100 + i).collect();
    let mut query = prompt.clone();
    query.push(7);

    let cold = {
        let mut engine = load_engine(256, false).expect("load engine for spill");
        engine.set_exec_mode(mode).unwrap();
        let guard = MemoryGuard::new(Default::default());
        let identity =
            MuseCacheIdentity::from_engine(Path::new(&dir), &engine, mode, false, None).unwrap();
        let mut cache = MusePrefixCache::new(
            1,
            &engine,
            &guard,
            identity,
            Some(SsdCacheConfig::new(&ssd_dir, 1 << 30)),
        )
        .unwrap();
        engine.prefill(&prompt).unwrap();
        let cold = logits_bytes(&engine);
        assert!(cache.spill_live(&mut engine).unwrap());
        cold
    };

    let mut engine = load_engine(256, false).expect("load fresh engine");
    engine.set_exec_mode(mode).unwrap();
    let guard = MemoryGuard::new(Default::default());
    let identity =
        MuseCacheIdentity::from_engine(Path::new(&dir), &engine, mode, false, None).unwrap();
    let mut cache = MusePrefixCache::new(
        1,
        &engine,
        &guard,
        identity,
        Some(SsdCacheConfig::new(&ssd_dir, 1 << 30)),
    )
    .unwrap();

    // Simulate `bare serve` moving the backend to a worker thread whose CUDA context starts NULL.
    let (reuse, ssd_restored, restored_logits) = std::thread::spawn(move || {
        assert!(bare_cuda::current_context_raw().unwrap().is_null());
        assert_eq!(cache.ssd_tier().unwrap().stats().restores, 0);
        let pick = cache.prepare(&mut engine, &query).unwrap();
        assert_eq!(
            bare_cuda::current_context_raw().unwrap(),
            engine.ctx().raw()
        );
        assert_eq!(cache.ssd_tier().unwrap().stats().restores, 1);
        assert_eq!(engine.resident(), &query[..query.len() - 1]);
        let logits = logits_bytes(&engine);
        drop(cache);
        drop(engine);
        (pick.reuse, pick.ssd_restored, logits)
    })
    .join()
    .expect("worker thread panicked");

    let _ = std::fs::remove_dir_all(&ssd_dir);
    assert!(
        ssd_restored,
        "expected .bssd restore on fresh worker thread"
    );
    assert_eq!(reuse, prompt.len());
    assert!(!cold.is_empty());
    let diff = differing_bytes(&cold, &restored_logits);
    eprintln!(
        "{mode:?} cold request=1 restored={reuse} logits_bytes={} diff={diff}",
        cold.len()
    );
    assert_eq!(diff, 0);
}
