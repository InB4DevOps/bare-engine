use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use bare_model::codrafter::{
    build_draft_tree, load_dadp_verified, sidecar_path_for_bssd, write_dadp_atomic, CalibSnapshot,
    DadpAdamMoments, DadpFile, DadpGateStats, DadpHeader, DadpIdentity, DadpLoraPayload,
    DadpRejectReason, DraftTreeLayout, MultiSourceSuffix, SessionCalibrator, SuffixCandidate,
    SuffixConfig, SuffixQueryScratch, SuffixSource, TreeBuilderConfig, TreeCandidate,
    TreeProposalSource, WorkspaceSuffixIndex,
};
use bare_model::prefix_cache::ssd_cache::SsdFingerprint;

// ---------------------------------------------------------------------------
// Allocation tracker (per-thread, so parallel tests do not interfere)
// ---------------------------------------------------------------------------

thread_local! {
    static TRACK_ALLOC: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOC.try_with(|track| {
            if track.get() {
                let _ = ALLOC_COUNT.try_with(|count| count.set(count.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOC.try_with(|track| {
            if track.get() {
                let _ = ALLOC_COUNT.try_with(|count| count.set(count.get() + 1));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ALLOC.try_with(|track| {
            if track.get() {
                let _ = ALLOC_COUNT.try_with(|count| count.set(count.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn count_allocations<R>(f: impl FnOnce() -> R) -> (R, usize) {
    ALLOC_COUNT.with(|count| count.set(0));
    TRACK_ALLOC.with(|track| track.set(true));
    let result = f();
    TRACK_ALLOC.with(|track| track.set(false));
    let count = ALLOC_COUNT.with(Cell::get);
    (result, count)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static NEXT_TMP: AtomicU64 = AtomicU64::new(0);

struct TestDir {
    path: PathBuf,
}

impl TestDir {
    fn new(tag: &str) -> Self {
        let id = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("bare-codrafter-{tag}-{}-{id}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn candidate_tokens(candidate: &SuffixCandidate) -> &[u32] {
    candidate.tokens()
}

fn suffix_candidate(source: SuffixSource, tokens: &[u32], score: f32) -> SuffixCandidate {
    assert!(tokens.len() <= 16);
    let mut storage = [0u32; 16];
    storage[..tokens.len()].copy_from_slice(tokens);
    SuffixCandidate {
        source,
        matched_len: 4,
        depth: tokens.len() as u8,
        tokens: storage,
        score,
    }
}

fn percentile(sorted: &[f64], pct: usize) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[(sorted.len() * pct / 100).min(sorted.len() - 1)]
}

fn summarize(mut samples_ns: Vec<f64>) -> (f64, f64, f64, f64, f64) {
    samples_ns.sort_by(|a, b| a.total_cmp(b));
    let mean = if samples_ns.is_empty() {
        0.0
    } else {
        samples_ns.iter().sum::<f64>() / samples_ns.len() as f64
    };
    (
        mean / 1000.0,
        percentile(&samples_ns, 50) / 1000.0,
        percentile(&samples_ns, 95) / 1000.0,
        percentile(&samples_ns, 99) / 1000.0,
        samples_ns.last().copied().unwrap_or(0.0) / 1000.0,
    )
}

// ---------------------------------------------------------------------------
// Suffix index tests
// ---------------------------------------------------------------------------

#[test]
fn workspace_matches_never_bleed_across_file_boundaries() {
    let files = vec![vec![1, 2, 3, 4, 5], vec![6, 7, 8, 9]];
    let index = WorkspaceSuffixIndex::build(&files);
    let mut scratch = SuffixQueryScratch::new();
    let mut out = Vec::with_capacity(16);

    index.query_into(&[1, 2], 4, 8, &mut scratch, &mut out);
    assert_eq!(out.len(), 1);
    assert_eq!(candidate_tokens(&out[0]), &[3, 4, 5]);
    assert_eq!(out[0].matched_len, 2);
    assert_eq!(out[0].source, SuffixSource::Workspace);

    // Longest match wins, and the continuation stops at the end of the file.
    index.query_into(&[2, 3, 4], 4, 8, &mut scratch, &mut out);
    assert_eq!(out.len(), 1);
    assert_eq!(candidate_tokens(&out[0]), &[5]);
    assert_eq!(out[0].matched_len, 3);

    // The file end has no continuation and the next file cannot be read through.
    index.query_into(&[4, 5], 4, 8, &mut scratch, &mut out);
    assert!(out.is_empty());

    // No n-gram crossing the [4,5]|[6,7] boundary exists.
    index.query_into(&[4, 5, 6], 4, 8, &mut scratch, &mut out);
    assert!(out.is_empty());

    index.query_into(&[6, 7], 4, 8, &mut scratch, &mut out);
    assert_eq!(out.len(), 1);
    assert_eq!(candidate_tokens(&out[0]), &[8, 9]);

    // A three-token file only yields a zero-crossing continuation.
    let short = WorkspaceSuffixIndex::build(&[vec![1, 2, 3], vec![4, 5, 6]]);
    short.query_into(&[1, 2], 4, 8, &mut scratch, &mut out);
    assert_eq!(out.len(), 1);
    assert_eq!(candidate_tokens(&out[0]), &[3]);
}

#[test]
fn multi_source_priority_and_weights() {
    let workspace = Arc::new(WorkspaceSuffixIndex::build(&[vec![10, 20, 33]]));
    let mut suffix = MultiSourceSuffix::with_workspace(workspace);
    suffix.push_session_tokens(&[10, 20, 31]);
    suffix.push_online_tokens(&[10, 20, 32]);

    let mut scratch = SuffixQueryScratch::new();
    let mut out = Vec::with_capacity(32);
    suffix.query_into(&[10, 20], 3, 4, &mut scratch, &mut out);
    assert_eq!(out.len(), 3);
    assert_eq!(out[0].source, SuffixSource::Session);
    assert_eq!(candidate_tokens(&out[0]), &[31]);
    assert_eq!(out[1].source, SuffixSource::Online);
    assert_eq!(candidate_tokens(&out[1]), &[32]);
    assert_eq!(out[2].source, SuffixSource::Workspace);
    assert_eq!(candidate_tokens(&out[2]), &[33]);

    suffix.set_config(SuffixConfig {
        workspace_weight: 5.0,
        ..SuffixConfig::default()
    });
    suffix.query_into(&[10, 20], 3, 4, &mut scratch, &mut out);
    assert_eq!(out[0].source, SuffixSource::Workspace);
    assert_eq!(candidate_tokens(&out[0]), &[33]);

    suffix.query_into(&[10, 20], 1, 4, &mut scratch, &mut out);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].source, SuffixSource::Workspace);

    // Explicit priority breaks equal-score ties.
    suffix.set_config(SuffixConfig {
        priority: [
            SuffixSource::Online,
            SuffixSource::Workspace,
            SuffixSource::Session,
        ],
        ..SuffixConfig::default()
    });
    suffix.query_into(&[10, 20], 3, 4, &mut scratch, &mut out);
    assert_eq!(out[0].source, SuffixSource::Online);
    assert_eq!(out[1].source, SuffixSource::Workspace);
    assert_eq!(out[2].source, SuffixSource::Session);
}

#[test]
fn session_multibranch_longest_match_and_online_updates() {
    let mut session = bare_model::codrafter::SessionSuffixIndex::new();
    session.push_tokens(&[
        100, 1, 2, 3, 40, 41, 42, 200, 1, 2, 3, 50, 51, 52, 1, 2, 3, 60, 61,
    ]);
    let mut out = Vec::with_capacity(16);
    session.query_into(&[200, 1, 2, 3], 2, 8, &mut out);
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].matched_len, 4);
    assert_eq!(candidate_tokens(&out[0]), &[50, 51, 52, 1, 2, 3, 60, 61]);
    assert_eq!(out[1].source, SuffixSource::Session);

    session.query_into(&[200, 1, 2, 3], 4, 8, &mut out);
    assert_eq!(out.len(), 3);
    let first_tokens: Vec<u32> = out.iter().map(|c| c.tokens()[0]).collect();
    assert!(first_tokens.contains(&40));
    assert!(first_tokens.contains(&50));
    assert!(first_tokens.contains(&60));

    // Match length is capped at 16 even with a longer identical context.
    let mut long = bare_model::codrafter::SessionSuffixIndex::new();
    let history: Vec<u32> = (1..=24).chain(200..=223).collect();
    long.push_tokens(&history);
    let context: Vec<u32> = (1..=20).collect();
    long.query_into(&context, 4, 8, &mut out);
    assert!(!out.is_empty());
    assert!(out.iter().all(|c| c.matched_len == 16));

    // Online history extends incrementally across turns.
    let mut multi = MultiSourceSuffix::new();
    multi.push_online_tokens(&[7, 8, 9]);
    let mut scratch = SuffixQueryScratch::new();
    multi.query_into(&[7, 8], 4, 4, &mut scratch, &mut out);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].source, SuffixSource::Online);
    assert_eq!(candidate_tokens(&out[0]), &[9]);
    multi.push_online_tokens(&[7, 8, 10]);
    multi.query_into(&[7, 8], 4, 4, &mut scratch, &mut out);
    let tokens: Vec<u32> = out.iter().map(|c| c.tokens()[0]).collect();
    assert!(tokens.contains(&9));
    assert!(tokens.contains(&10));
}

#[test]
fn concurrent_shared_workspace_queries() {
    let workspace = Arc::new(WorkspaceSuffixIndex::build(&[
        vec![10, 11, 12, 13, 14],
        vec![20, 21, 22, 23],
    ]));
    let suffix = Arc::new(MultiSourceSuffix::with_workspace(Arc::clone(&workspace)));
    let mut handles = Vec::new();
    for _ in 0..8 {
        let suffix = Arc::clone(&suffix);
        handles.push(thread::spawn(move || {
            let mut scratch = SuffixQueryScratch::new();
            let mut out = Vec::with_capacity(16);
            for _ in 0..2_000 {
                suffix.query_into(&[10, 11, 12], 4, 4, &mut scratch, &mut out);
                assert_eq!(out.len(), 1);
                assert_eq!(candidate_tokens(&out[0]), &[13, 14]);
                suffix.query_into(&[20, 21], 4, 4, &mut scratch, &mut out);
                assert_eq!(out.len(), 1);
                assert_eq!(candidate_tokens(&out[0]), &[22, 23]);
            }
        }));
    }
    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn hot_query_path_allocates_zero_bytes() {
    let workspace = Arc::new(WorkspaceSuffixIndex::build(&[
        vec![1, 2, 3, 4, 5, 6, 7, 8],
        vec![9, 10, 11, 12],
    ]));
    let mut suffix = MultiSourceSuffix::with_workspace(workspace);
    suffix.push_session_tokens(&[1, 2, 3, 99, 100]);
    suffix.push_online_tokens(&[1, 2, 3, 101]);
    let mut scratch = SuffixQueryScratch::new();
    let mut out = Vec::with_capacity(32);
    suffix.query_into(&[1, 2], 4, 4, &mut scratch, &mut out);
    let ((), allocations) = count_allocations(|| {
        for _ in 0..500 {
            suffix.query_into(&[1, 2], 4, 4, &mut scratch, &mut out);
        }
    });
    assert_eq!(allocations, 0, "hot suffix query must be allocation-free");
    assert!(!out.is_empty());
}

// ---------------------------------------------------------------------------
// Mechanism B calibrator tests
// ---------------------------------------------------------------------------

#[test]
fn calib_bigram_trigram_and_rejection_correction() {
    let mut cal = SessionCalibrator::new();
    assert_eq!(
        SessionCalibrator::MEMORY_BYTES,
        6_815_744,
        "fixed tables must be exactly 6.5 MiB"
    );
    let mut out = Vec::with_capacity(16);
    cal.observe_round(&[10, 20, 30], None);
    cal.lookup_node(10, 20, 555, &mut out);
    // Trigram (10,20)->30 precedes bigram (20)->30.
    assert!(out.iter().any(|c| c.token == 30 && c.rank == 1));
    assert!(out.iter().any(|c| c.token == 30 && c.rank == 2));
    cal.lookup_node(0, 10, 555, &mut out);
    assert!(out.iter().any(|c| c.token == 20 && c.rank == 2));

    // Context tail carries into the next round.
    cal.observe_round(&[40], None);
    cal.lookup_node(20, 30, 555, &mut out);
    assert!(out.iter().any(|c| c.token == 40));

    // Rejection correction has rank 0 and weight 2.
    cal.observe_round(&[41], Some((30, 999, 77)));
    cal.lookup_node(20, 30, 999, &mut out);
    assert_eq!(out[0].token, 77);
    assert_eq!(out[0].count, 2);
    assert_eq!(out[0].rank, 0);
}

#[test]
fn calib_hash_collisions_use_linear_probing() {
    fn mix(mut k: u64) -> u64 {
        k ^= k >> 33;
        k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
        k ^= k >> 33;
        k | 1
    }
    const MASK: u64 = 65_536 - 1;
    let mut buckets: HashMap<u64, u32> = HashMap::new();
    let mut collision = None;
    for prev in 1u32..200_000 {
        let bucket = mix(u64::from(prev) + 1) & MASK;
        if let Some(&other) = buckets.get(&bucket) {
            collision = Some((other, prev));
            break;
        }
        buckets.insert(bucket, prev);
    }
    let (prev_a, prev_b) = collision.expect("birthday collision in 64K bucket space");
    assert_ne!(prev_a, prev_b);

    let target_a = 1_234_567u32;
    let target_b = 2_345_678u32;
    let mut cal = SessionCalibrator::new();
    cal.observe_round(&[prev_a, target_a], None);
    cal.observe_round(&[prev_b, target_b], None);
    let mut out = Vec::with_capacity(16);
    cal.lookup_node(0, prev_a, 0, &mut out);
    assert!(out.iter().any(|c| c.token == target_a));
    cal.lookup_node(0, prev_b, 0, &mut out);
    assert!(out.iter().any(|c| c.token == target_b));
}

#[test]
fn calib_capacity_saturation_evicts_without_corruption() {
    let mut cal = SessionCalibrator::new();
    for token in 1..=140_000u32 {
        cal.observe_round(&[token], None);
    }
    let (bigram, trigram, correction) = cal.occupied_counts();
    assert!(bigram <= SessionCalibrator::BIGRAM_SLOTS);
    assert!(bigram > SessionCalibrator::BIGRAM_SLOTS - 1_000);
    assert!(trigram <= SessionCalibrator::TRIGRAM_SLOTS);
    assert!(trigram > 100_000);
    assert_eq!(correction, 0);

    for prev in 1..=70_000u32 {
        cal.observe_round(&[], Some((prev, 5_555, 6_666)));
    }
    let (bigram2, trigram2, correction2) = cal.occupied_counts();
    assert!(bigram2 <= SessionCalibrator::BIGRAM_SLOTS);
    assert_eq!(trigram2, trigram);
    assert!(correction2 <= SessionCalibrator::CORRECTION_SLOTS);
    assert!(correction2 > 16_000);

    let mut out = Vec::with_capacity(16);
    cal.lookup_node(0, 69_999, 0, &mut out);
    assert!(!out.is_empty());

    let snapshot = cal.to_snapshot();
    assert_eq!(
        snapshot.occupied_entries(),
        bigram2 + trigram2 + correction2
    );
    assert_eq!(
        snapshot.encoded_len(),
        20 + snapshot.occupied_entries() * 36
    );
    let restored = SessionCalibrator::from_snapshot(&snapshot).unwrap();
    assert_eq!(restored.occupied_counts(), (bigram2, trigram2, correction2));
}

#[test]
fn calib_sparse_snapshot_is_bit_exact_and_compact() {
    let mut cal = SessionCalibrator::new();
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for round in 0..8_000u32 {
        let tok = (next() % 202_048) as u32;
        let rejected = (round % 3 == 0).then(|| {
            (
                (next() % 202_048) as u32,
                (next() % 202_048) as u32,
                (next() % 202_048) as u32,
            )
        });
        cal.observe_round(&[tok], rejected);
    }
    let snapshot = cal.to_snapshot();
    let (bi, tri, corr) = snapshot.entry_counts();
    assert!(bi > 0 && tri > 0 && corr > 0);
    assert_eq!(snapshot.occupied_entries(), bi + tri + corr);
    assert_eq!(
        snapshot.encoded_len(),
        20 + snapshot.occupied_entries() * 36
    );
    assert!(
        snapshot.encoded_len() < 1_500_000,
        "sparse snapshot should be < 1.5 MiB, got {} bytes",
        snapshot.encoded_len()
    );

    let restored = SessionCalibrator::from_snapshot(&snapshot).unwrap();
    assert_eq!(restored.to_snapshot(), snapshot);
    let mut out_a = Vec::with_capacity(16);
    let mut out_b = Vec::with_capacity(16);
    for i in 0..256u32 {
        let prev2 = (i * 7) % 202_048;
        let prev1 = (i * 13) % 202_048;
        let drafted = (i * 29) % 202_048;
        cal.lookup_node(prev2, prev1, drafted, &mut out_a);
        restored.lookup_node(prev2, prev1, drafted, &mut out_b);
        assert_eq!(out_a, out_b);
    }

    // The restored context tail is exact, so identical later updates stay bit-identical.
    cal.observe_round(&[11, 22, 33], Some((22, 44, 55)));
    let mut restored2 = restored;
    restored2.observe_round(&[11, 22, 33], Some((22, 44, 55)));
    assert_eq!(cal.to_snapshot(), restored2.to_snapshot());

    // from_snapshot validates occupied slot range through the public path only via valid
    // data; an empty snapshot still restores a clean calibrator.
    let empty = CalibSnapshot::default();
    let clean = SessionCalibrator::from_snapshot(&empty).unwrap();
    assert_eq!(clean.occupied_counts(), (0, 0, 0));
}

// ---------------------------------------------------------------------------
// .dadp sidecar tests
// ---------------------------------------------------------------------------

fn test_fp() -> SsdFingerprint {
    SsdFingerprint {
        model: 0x1111_2222_3333_4444,
        geometry: 0x5555_6666_7777_8888,
        quant: 0x9999_aaaa_bbbb_cccc,
    }
}

fn test_identity(rank: u16, hidden: u32) -> DadpIdentity {
    DadpIdentity::new(test_fp(), [0x12; 16], [0x34; 32], rank, hidden)
}

fn test_header(rank: u16, hidden: u32) -> DadpHeader {
    let mut header = DadpHeader::new(test_fp(), [0x12; 16], [0x34; 32], rank, hidden);
    header.step_count = 42;
    header.last_pos = 1_234;
    header.gate_stats = DadpGateStats {
        ema_base_err: 0.1,
        ema_adapt_err: 0.05,
        gate_scale: 0.75,
        gate_resets: 3,
    };
    header
}

fn test_lora(rank: u16, hidden: u32) -> DadpLoraPayload {
    let n = usize::from(rank) * hidden as usize;
    DadpLoraPayload {
        a: (0..n)
            .map(|i| 0x3f00u16.wrapping_add((i % 37) as u16))
            .collect(),
        b: (0..n)
            .map(|i| 0xbe00u16.wrapping_add((i % 29) as u16))
            .collect(),
    }
}

fn test_adam(rank: u16, hidden: u32) -> DadpAdamMoments {
    let n = usize::from(rank) * hidden as usize;
    let values = |offset: usize| -> Vec<f32> {
        (0..n)
            .map(|i| {
                if i == 0 {
                    -0.0
                } else {
                    (i as f32 - offset as f32) * 0.001953125
                }
            })
            .collect()
    };
    DadpAdamMoments {
        m_a: values(0),
        v_a: values(7),
        m_b: values(13),
        v_b: values(19),
    }
}

fn test_calib() -> CalibSnapshot {
    let mut cal = SessionCalibrator::new();
    cal.observe_round(&[10, 20, 30], Some((20, 99, 31)));
    cal.observe_round(&[40, 50, 60], None);
    cal.to_snapshot()
}

fn assert_adam_bits_eq(a: &DadpAdamMoments, b: &DadpAdamMoments) {
    for (left, right) in [
        (&a.m_a, &b.m_a),
        (&a.v_a, &b.v_a),
        (&a.m_b, &b.m_b),
        (&a.v_b, &b.v_b),
    ] {
        assert_eq!(left.len(), right.len());
        for (x, y) in left.iter().zip(right) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }
}

fn assert_bssd_untouched(path: &Path, sentinel: &[u8]) {
    assert!(path.exists(), "sibling .bssd must never be deleted");
    assert_eq!(fs::read(path).unwrap(), sentinel);
}

#[test]
fn sidecar_path_for_bssd_places_dadp_beside_bssd() {
    assert_eq!(
        sidecar_path_for_bssd(Path::new("/tmp/cache/conv.42.bssd")),
        PathBuf::from("/tmp/cache/conv.42-dadp.dadp")
    );
    assert_eq!(
        sidecar_path_for_bssd(Path::new("entry.bssd")),
        PathBuf::from("entry-dadp.dadp")
    );
}

#[test]
fn dadp_roundtrip_payload_combinations_and_atomic_write() {
    let dir = TestDir::new("dadp-roundtrip");
    let sentinel = b"BSSD-SENTINEL-DATA-DO-NOT-TOUCH";
    let cases: Vec<(&str, u16, u32, bool, bool, bool, u32)> = vec![
        ("lora", 4, 8, true, false, false, DadpHeader::FLAG_LORA),
        (
            "lora_adam",
            4,
            8,
            true,
            true,
            false,
            DadpHeader::FLAG_LORA | DadpHeader::FLAG_ADAM,
        ),
        (
            "lora_calib",
            4,
            8,
            true,
            false,
            true,
            DadpHeader::FLAG_LORA | DadpHeader::FLAG_CALIB,
        ),
        (
            "calib_only",
            6,
            16,
            false,
            false,
            true,
            DadpHeader::FLAG_CALIB,
        ),
    ];
    for (name, rank, hidden, has_lora, has_adam, has_calib, expected_flags) in cases {
        let bssd = dir.path().join(format!("{name}.bssd"));
        let dadp = sidecar_path_for_bssd(&bssd);
        fs::write(&bssd, sentinel).unwrap();
        let mut file = DadpFile::new(test_header(rank, hidden));
        if has_lora {
            file.lora = Some(test_lora(rank, hidden));
        }
        if has_adam {
            file.adam = Some(test_adam(rank, hidden));
        }
        if has_calib {
            file.calib = Some(test_calib());
        }
        write_dadp_atomic(&dadp, &file).unwrap();
        assert!(
            !PathBuf::from(format!("{}.tmp", dadp.display())).exists(),
            "atomic write must remove its .tmp sibling"
        );
        let loaded = load_dadp_verified(&dadp, &test_identity(rank, hidden), true)
            .unwrap()
            .unwrap();
        assert_eq!(loaded.header.version, DadpHeader::VERSION);
        assert_eq!(loaded.header.flags, expected_flags);
        assert_eq!(loaded.header.ssd_fingerprint, test_fp());
        assert_eq!(loaded.header.target_adapter_fp, [0x12; 16]);
        assert_eq!(loaded.header.drafter_fp, [0x34; 32]);
        assert_eq!(loaded.header.rank, rank);
        assert_eq!(loaded.header.hidden_size, hidden);
        assert_eq!(loaded.header.step_count, 42);
        assert_eq!(loaded.header.last_pos, 1_234);
        assert_eq!(
            loaded.header.gate_stats.gate_resets,
            file.header.gate_stats.gate_resets
        );
        assert_eq!(
            loaded.header.gate_stats.ema_base_err.to_bits(),
            file.header.gate_stats.ema_base_err.to_bits()
        );
        assert_eq!(
            loaded.header.gate_stats.ema_adapt_err.to_bits(),
            file.header.gate_stats.ema_adapt_err.to_bits()
        );
        assert_eq!(
            loaded.header.gate_stats.gate_scale.to_bits(),
            file.header.gate_stats.gate_scale.to_bits()
        );
        assert_ne!(loaded.header.header_checksum, 0);
        assert_ne!(loaded.header.payload_checksum, 0);
        assert!(loaded.header.payload_len > 0);
        assert_eq!(loaded.lora, file.lora);
        match (&loaded.adam, &file.adam) {
            (Some(a), Some(b)) => assert_adam_bits_eq(a, b),
            (None, None) => {}
            other => panic!("adam presence mismatch: {other:?}"),
        }
        assert_eq!(loaded.calib, file.calib);
        assert_bssd_untouched(&bssd, sentinel);
    }
}

fn valid_dadp_bytes() -> Vec<u8> {
    let dir = TestDir::new("dadp-bytes");
    let path = sidecar_path_for_bssd(&dir.path().join("conv.bssd"));
    let mut file = DadpFile::new(test_header(4, 8));
    file.lora = Some(test_lora(4, 8));
    file.adam = Some(test_adam(4, 8));
    file.calib = Some(test_calib());
    write_dadp_atomic(&path, &file).unwrap();
    fs::read(&path).unwrap()
}

fn assert_rejected(
    tag: &str,
    bytes: &[u8],
    expected: &DadpIdentity,
    expected_reason: DadpRejectReason,
    remove_on_mismatch: bool,
) {
    let dir = TestDir::new(tag);
    let bssd = dir.path().join("conv.bssd");
    let dadp = sidecar_path_for_bssd(&bssd);
    let sentinel = b"BSSD-MUST-SURVIVE";
    fs::write(&bssd, sentinel).unwrap();
    fs::write(&dadp, bytes).unwrap();
    let reason = load_dadp_verified(&dadp, expected, remove_on_mismatch)
        .unwrap()
        .unwrap_err();
    assert_eq!(reason, expected_reason);
    if remove_on_mismatch {
        assert!(!dadp.exists(), "invalid .dadp must be removed");
    } else {
        assert!(dadp.exists(), "mismatch must not remove when disabled");
    }
    assert_bssd_untouched(&bssd, sentinel);
}

#[test]
fn dadp_rejects_corruption_and_wrong_identity_without_touching_bssd() {
    let base = valid_dadp_bytes();
    let identity = test_identity(4, 8);
    let header_len = DadpHeader::HEADER_BYTES;
    assert!(base.len() > header_len + 16);

    let mut bad_magic = base.clone();
    bad_magic[0] ^= 0xff;
    assert_rejected(
        "bad-magic",
        &bad_magic,
        &identity,
        DadpRejectReason::BadMagic,
        true,
    );

    let mut bad_version = base.clone();
    bad_version[8..12].copy_from_slice(&2u32.to_le_bytes());
    assert_rejected(
        "bad-version",
        &bad_version,
        &identity,
        DadpRejectReason::BadVersion(2),
        true,
    );

    let mut bad_header = base.clone();
    bad_header[90] ^= 1;
    assert_rejected(
        "bad-header",
        &bad_header,
        &identity,
        DadpRejectReason::HeaderChecksum,
        true,
    );

    let mut bad_payload = base.clone();
    bad_payload[header_len + 5] ^= 1;
    assert_rejected(
        "bad-payload",
        &bad_payload,
        &identity,
        DadpRejectReason::PayloadChecksum,
        true,
    );

    assert_rejected(
        "truncated-header",
        &base[..header_len - 5],
        &identity,
        DadpRejectReason::Truncated,
        true,
    );
    assert_rejected(
        "truncated-payload",
        &base[..base.len() - 7],
        &identity,
        DadpRejectReason::Truncated,
        true,
    );

    let mut extra = base.clone();
    extra.push(0);
    assert_rejected(
        "extra-byte",
        &extra,
        &identity,
        DadpRejectReason::PayloadLength,
        true,
    );

    let mut wrong_ssd = identity;
    wrong_ssd.ssd_fingerprint.model ^= 1;
    assert_rejected(
        "wrong-ssd",
        &base,
        &wrong_ssd,
        DadpRejectReason::SsdFingerprintMismatch,
        true,
    );

    // Target-LoRA hot swap invalidates the sidecar.
    let mut wrong_adapter = identity;
    wrong_adapter.target_adapter_fp = [0xab; 16];
    assert_rejected(
        "wrong-adapter-keep",
        &base,
        &wrong_adapter,
        DadpRejectReason::TargetAdapterMismatch,
        false,
    );
    assert_rejected(
        "wrong-adapter-remove",
        &base,
        &wrong_adapter,
        DadpRejectReason::TargetAdapterMismatch,
        true,
    );

    let mut wrong_drafter = identity;
    wrong_drafter.drafter_fp[0] ^= 0x40;
    assert_rejected(
        "wrong-drafter",
        &base,
        &wrong_drafter,
        DadpRejectReason::DrafterMismatch,
        true,
    );

    let wrong_rank = test_identity(8, 8);
    assert_rejected(
        "wrong-rank",
        &base,
        &wrong_rank,
        DadpRejectReason::RankMismatch {
            expected: 8,
            found: 4,
        },
        true,
    );

    let wrong_hidden = test_identity(4, 16);
    assert_rejected(
        "wrong-hidden",
        &base,
        &wrong_hidden,
        DadpRejectReason::HiddenSizeMismatch {
            expected: 16,
            found: 8,
        },
        true,
    );

    // A bssd path passed directly must not be deleted or modified even on mismatch.
    let dir = TestDir::new("never-bssd");
    let bssd = dir.path().join("conv.bssd");
    let sentinel = b"ORIGINAL-BSSD";
    fs::write(&bssd, sentinel).unwrap();
    let reason = load_dadp_verified(&bssd, &wrong_ssd, true)
        .unwrap()
        .unwrap_err();
    assert_eq!(reason, DadpRejectReason::Truncated);
    assert_bssd_untouched(&bssd, sentinel);
}

#[test]
fn dadp_write_validates_payload_shapes() {
    let dir = TestDir::new("dadp-write-errors");
    let path = sidecar_path_for_bssd(&dir.path().join("bad.bssd"));

    let mut bad_lora = DadpFile::new(test_header(4, 8));
    let mut lora = test_lora(4, 8);
    lora.a.pop();
    bad_lora.lora = Some(lora);
    assert!(write_dadp_atomic(&path, &bad_lora).is_err());
    assert!(!path.exists());

    let mut adam_without_lora = DadpFile::new(test_header(4, 8));
    adam_without_lora.adam = Some(test_adam(4, 8));
    assert!(write_dadp_atomic(&path, &adam_without_lora).is_err());
    assert!(!path.exists());
}

// ---------------------------------------------------------------------------
// Wide-tree builder tests
// ---------------------------------------------------------------------------

fn assert_tree_invariants(layout: &DraftTreeLayout, max_nodes: usize) {
    layout.validate_invariants(max_nodes).unwrap();
    assert!(layout.rows() >= 1 && layout.rows() <= max_nodes);
    assert!(max_nodes <= DraftTreeLayout::MAX_NODES);
    let root = &layout.nodes[0];
    assert_eq!(root.parent, -1);
    assert_eq!(root.depth, 0);
    assert_eq!(root.anc_mask, 1);
    assert_eq!(root.source, TreeProposalSource::Anchor);
    for r in 1..layout.rows() {
        let node = &layout.nodes[r];
        assert!(node.parent >= 0);
        let parent = node.parent as usize;
        assert!(parent < r);
        assert_eq!(node.depth, layout.nodes[parent].depth + 1);
        assert!(node.depth < 64);
        assert_eq!(node.anc_mask, layout.nodes[parent].anc_mask | (1u64 << r));
        assert_eq!(node.anc_mask.count_ones() as u8, node.depth + 1);
        for earlier in &layout.nodes[1..r] {
            assert!(
                !(earlier.parent == node.parent && earlier.token == node.token),
                "duplicate (parent, token) child"
            );
        }
    }
    let count = |source: TreeProposalSource| {
        layout
            .nodes
            .iter()
            .skip(1)
            .filter(|node| node.source == source)
            .count()
    };
    assert_eq!(count(TreeProposalSource::Neural), layout.neural_slots);
    assert_eq!(count(TreeProposalSource::Suffix), layout.suffix_slots);
    assert_eq!(count(TreeProposalSource::Calib), layout.calib_slots);
    assert_eq!(
        layout.neural_slots + layout.suffix_slots + layout.calib_slots,
        layout.rows() - 1
    );
}

#[test]
fn draft_tree_invariants_across_widths() {
    let mut neural = Vec::new();
    for i in 0..40u32 {
        let len = 3 + (i as usize % 18);
        let tokens: Vec<u32> = (0..len).map(|d| 1000 + i * 20 + d as u32).collect();
        neural.push(TreeCandidate::new(tokens, 100.0 - i as f32));
    }
    for i in 0..16u32 {
        neural.push(TreeCandidate::new(vec![7, 8, 9, 10 + i], 50.0 - i as f32));
    }
    let suffix = vec![
        suffix_candidate(SuffixSource::Workspace, &[1, 2, 3, 4], 4.0),
        suffix_candidate(SuffixSource::Workspace, &[1, 2, 5], 3.9),
        suffix_candidate(SuffixSource::Session, &[7, 8, 11], 3.8),
    ];
    let mut calibrator = SessionCalibrator::new();
    calibrator.observe_round(&[1, 2, 3, 4, 5], Some((2, 3, 6)));
    let context = [1, 2];
    for max_nodes in [16usize, 32, 48, 64] {
        let config = TreeBuilderConfig {
            max_nodes,
            max_depth: 20,
            suffix_limit: max_nodes / 4,
            calib_limit: max_nodes / 8,
            calib_per_node: 2,
        };
        let layout =
            build_draft_tree(&config, &context, &neural, &suffix, Some(&calibrator)).unwrap();
        assert_tree_invariants(&layout, max_nodes);
        assert!(layout.neural_slots > 0);
    }
}

#[test]
fn draft_tree_duplicate_pruning_and_multi_branch_suffix_grafting() {
    let neural = vec![
        TreeCandidate::new(vec![1, 2, 3], 10.0),
        TreeCandidate::new(vec![1, 2, 3], 9.0),
        TreeCandidate::new(vec![1, 2, 4], 8.0),
        TreeCandidate::new(vec![1, 2], 7.0),
        TreeCandidate::new(vec![1, 5], 6.0),
        TreeCandidate::new(vec![1, 5], 6.0),
    ];
    let suffix = vec![
        suffix_candidate(SuffixSource::Workspace, &[1, 2, 3, 7], 10.0),
        suffix_candidate(SuffixSource::Workspace, &[1, 2, 8], 9.0),
        suffix_candidate(SuffixSource::Workspace, &[1, 5], 8.0),
    ];
    let config = TreeBuilderConfig {
        max_nodes: 32,
        max_depth: 10,
        suffix_limit: 8,
        calib_limit: 0,
        calib_per_node: 0,
    };
    let layout = build_draft_tree(&config, &[99], &neural, &suffix, None).unwrap();
    assert_tree_invariants(&layout, 32);
    assert_eq!(layout.rows(), 8);
    assert_eq!(layout.neural_slots, 5);
    assert_eq!(layout.suffix_slots, 2);
    assert_eq!(layout.calib_slots, 0);
    // Suffix shared the neural prefix [1, 2, 3] and extended it with token 7.
    let child = |parent: usize, token: u32| {
        layout
            .nodes
            .iter()
            .enumerate()
            .skip(1)
            .find(|(_, n)| n.parent == parent as i32 && n.token == token)
            .map(|(idx, _)| idx)
    };
    let node1 = child(0, 1).unwrap();
    let node2 = child(node1, 2).unwrap();
    let node3 = child(node2, 3).unwrap();
    let node7 = child(node3, 7).unwrap();
    assert_eq!(layout.nodes[node7].source, TreeProposalSource::Suffix);
    assert!(child(node2, 8).is_some());
    assert!(child(node1, 5).is_some());

    // Pure suffix graft: multiple branches share prefixes and deduplicate.
    let suffix_only = vec![
        suffix_candidate(SuffixSource::Workspace, &[2, 3, 4], 5.0),
        suffix_candidate(SuffixSource::Online, &[2, 5], 4.0),
        suffix_candidate(SuffixSource::Workspace, &[9, 8], 3.0),
        suffix_candidate(SuffixSource::Workspace, &[2, 3, 4], 2.0),
    ];
    let config = TreeBuilderConfig {
        max_nodes: 16,
        max_depth: 10,
        suffix_limit: 8,
        calib_limit: 0,
        calib_per_node: 0,
    };
    let layout = build_draft_tree(&config, &[50], &[], &suffix_only, None).unwrap();
    assert_tree_invariants(&layout, 16);
    assert_eq!(layout.rows(), 7);
    assert_eq!(layout.suffix_slots, 6);
    assert_eq!(layout.neural_slots, 0);
}

#[test]
fn draft_tree_calib_corrections_and_provenance() {
    let mut calibrator = SessionCalibrator::new();
    calibrator.observe_round(&[5, 10, 21, 22], Some((10, 20, 25)));
    let neural = vec![TreeCandidate::new(vec![20], 1.0)];
    let config = TreeBuilderConfig {
        max_nodes: 16,
        max_depth: 8,
        suffix_limit: 0,
        calib_limit: 4,
        calib_per_node: 1,
    };
    let layout = build_draft_tree(&config, &[5, 10], &neural, &[], Some(&calibrator)).unwrap();
    assert_tree_invariants(&layout, 16);
    assert_eq!(layout.rows(), 3);
    assert_eq!(layout.neural_slots, 1);
    assert_eq!(layout.calib_slots, 1);
    let root_children: Vec<(u32, TreeProposalSource)> = layout
        .nodes
        .iter()
        .skip(1)
        .filter(|n| n.parent == 0)
        .map(|n| (n.token, n.source))
        .collect();
    assert!(root_children.contains(&(20, TreeProposalSource::Neural)));
    assert!(root_children.contains(&(25, TreeProposalSource::Calib)));

    // With no neural/suffix nodes, the root context lookup still fills depth-1 slots.
    let config_no_neural = TreeBuilderConfig {
        max_nodes: 8,
        max_depth: 8,
        suffix_limit: 0,
        calib_limit: 4,
        calib_per_node: 2,
    };
    let layout =
        build_draft_tree(&config_no_neural, &[5, 10], &[], &[], Some(&calibrator)).unwrap();
    assert_tree_invariants(&layout, 8);
    assert_eq!(layout.rows(), 2);
    assert_eq!(layout.calib_slots, 1);
    assert_eq!(layout.nodes[1].token, 21);
    assert_eq!(layout.nodes[1].source, TreeProposalSource::Calib);
}

#[test]
fn draft_tree_deep_chain_truncation_and_width_64_mask() {
    let path: Vec<u32> = (0..100).collect();
    let neural = vec![TreeCandidate::new(path, 1.0)];

    let config_depth = TreeBuilderConfig {
        max_nodes: 16,
        max_depth: 10,
        suffix_limit: 0,
        calib_limit: 0,
        calib_per_node: 0,
    };
    let layout = build_draft_tree(&config_depth, &[0], &neural, &[], None).unwrap();
    assert_tree_invariants(&layout, 16);
    assert_eq!(layout.rows(), 11);
    assert_eq!(layout.nodes.last().unwrap().depth, 10);

    let config_rows = TreeBuilderConfig {
        max_nodes: 5,
        max_depth: 63,
        suffix_limit: 0,
        calib_limit: 0,
        calib_per_node: 0,
    };
    let layout = build_draft_tree(&config_rows, &[0], &neural, &[], None).unwrap();
    assert_tree_invariants(&layout, 5);
    assert_eq!(layout.rows(), 5);

    // Row 63 exercises the highest u64 ancestor bit, giving a 64-bit mask.
    let path63: Vec<u32> = (0..63).collect();
    let neural63 = vec![TreeCandidate::new(path63, 1.0)];
    let config64 = TreeBuilderConfig {
        max_nodes: 64,
        max_depth: 63,
        suffix_limit: 0,
        calib_limit: 0,
        calib_per_node: 0,
    };
    let layout = build_draft_tree(&config64, &[0], &neural63, &[], None).unwrap();
    assert_tree_invariants(&layout, 64);
    assert_eq!(layout.rows(), 64);
    let last = layout.nodes.last().unwrap();
    assert_eq!(last.depth, 63);
    assert_eq!(last.anc_mask, u64::MAX);
    assert_eq!(last.anc_mask.count_ones(), 64);

    let bad = TreeBuilderConfig {
        max_nodes: 1,
        ..TreeBuilderConfig::default()
    };
    assert!(build_draft_tree(&bad, &[0], &[], &[], None).is_err());
    let bad = TreeBuilderConfig {
        max_nodes: 65,
        ..TreeBuilderConfig::default()
    };
    assert!(build_draft_tree(&bad, &[0], &[], &[], None).is_err());
    let bad = TreeBuilderConfig {
        max_depth: 0,
        ..TreeBuilderConfig::default()
    };
    assert!(build_draft_tree(&bad, &[0], &[], &[], None).is_err());
}

// ---------------------------------------------------------------------------
// Grace ARM64 latency benchmark (run with --release -- --nocapture)
// ---------------------------------------------------------------------------

fn tokenize_source(bytes: &[u8]) -> Vec<u32> {
    const VOCAB: u64 = 202_048;
    fn hash_token(token: &[u8]) -> u32 {
        let mut hash = 1_469_598_103_934_665_603u64;
        for &byte in token {
            hash = (hash ^ u64::from(byte)).wrapping_mul(1_099_511_628_211);
        }
        (hash % VOCAB) as u32
    }
    let mut out = Vec::new();
    let mut current = Vec::new();
    for &byte in bytes {
        if byte.is_ascii_alphanumeric() || byte == b'_' {
            current.push(byte);
        } else {
            if !current.is_empty() {
                out.push(hash_token(&current));
                current.clear();
            }
            if !byte.is_ascii_whitespace() {
                out.push(hash_token(&[byte]));
            }
        }
    }
    if !current.is_empty() {
        out.push(hash_token(&current));
    }
    out
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = entries.flatten().collect();
    entries.sort_by_key(|entry| entry.path());
    for entry in entries {
        let path = entry.path();
        if path.is_dir() {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if name == "target" || name == ".git" {
                continue;
            }
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

fn host_load_average() -> Option<f64> {
    fs::read_to_string("/proc/loadavg")
        .ok()?
        .split_whitespace()
        .next()?
        .parse::<f64>()
        .ok()
}

fn repo_rust_corpus(target_tokens: usize) -> (Vec<Vec<u32>>, usize) {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let repo = manifest.parent().unwrap().parent().unwrap();
    let mut paths = Vec::new();
    collect_rs_files(&repo.join("crates"), &mut paths);
    let mut corpus = Vec::new();
    let mut total = 0usize;
    for path in paths {
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        let tokens = tokenize_source(&bytes);
        if tokens.len() < 16 {
            continue;
        }
        total += tokens.len();
        corpus.push(tokens);
        if total >= target_tokens {
            break;
        }
    }
    (corpus, total)
}

fn make_queries(corpus: &[Vec<u32>], count: usize) -> Vec<Vec<u32>> {
    let mut queries = Vec::with_capacity(count);
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut cursor = 0usize;
    while queries.len() < count {
        let file = &corpus[cursor % corpus.len()];
        cursor += 1;
        if file.len() <= 32 {
            continue;
        }
        let pos = 16 + (next() as usize % (file.len() - 16));
        let start = pos.saturating_sub(16);
        queries.push(file[start..pos].to_vec());
    }
    queries
}

fn sample_neural_candidates() -> Vec<TreeCandidate> {
    let mut neural = Vec::new();
    let mut state = 0xdead_beef_cafe_f00du64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for i in 0..64u32 {
        let len = 2 + (i as usize % 12);
        let mut tokens = Vec::with_capacity(len);
        let mut base = (next() % 100_000) as u32;
        for d in 0..len {
            base = base.wrapping_add(1 + (d as u32 % 3));
            tokens.push(base);
        }
        neural.push(TreeCandidate::new(tokens, 100.0 - i as f32 * 0.5));
    }
    neural
}

// Do not measure query latency while another test saturates the memory bus.
static LATENCY_BENCH: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn grace_arm64_latency_benchmark() {
    let _guard = LATENCY_BENCH.lock().unwrap_or_else(|e| e.into_inner());
    // Build a ~2M-entry workspace index from bare-engine Rust sources.
    let (corpus, total_tokens) = repo_rust_corpus(140_000);
    assert!(
        !corpus.is_empty(),
        "bare-engine Rust sources must be present"
    );
    let workspace = Arc::new(WorkspaceSuffixIndex::build(&corpus));
    let entries = workspace.entries();
    let mut suffix = MultiSourceSuffix::with_workspace(workspace);
    let session_tail = corpus[0].len().saturating_sub(4_096);
    suffix.push_session_tokens(&corpus[0][session_tail..]);
    let online_tail = corpus[1].len().saturating_sub(1_024);
    suffix.push_online_tokens(&corpus[1][online_tail..]);

    let queries = make_queries(&corpus, 2_000);
    let mut scratch = SuffixQueryScratch::new();
    let mut out = Vec::with_capacity(64);
    for query in queries.iter().take(64) {
        suffix.query_into(query, 8, 8, &mut scratch, &mut out);
    }
    let mut suffix_samples = Vec::with_capacity(queries.len());
    let mut suffix_hits = 0usize;
    for query in &queries {
        let start = Instant::now();
        suffix.query_into(query, 8, 8, &mut scratch, &mut out);
        suffix_samples.push(start.elapsed().as_nanos() as f64);
        if !out.is_empty() {
            suffix_hits += 1;
        }
    }
    let (suffix_mean, suffix_p50, suffix_p95, suffix_p99, _suffix_max) = summarize(suffix_samples);
    println!(
        "Grace CPU MultiSourceSuffix: arch={} tokens={} entries={} queries={} hits={} mean={:.3}us p50={:.3}us p95={:.3}us p99={:.3}us",
        std::env::consts::ARCH,
        total_tokens,
        entries,
        queries.len(),
        suffix_hits,
        suffix_mean,
        suffix_p50,
        suffix_p95,
        suffix_p99
    );

    // Mechanism B: observe_round and 64-node lookup latencies on a real token stream.
    let tokens: Vec<u32> = corpus.iter().flatten().copied().collect();
    let mut calibrator = SessionCalibrator::new();
    let depth = 15usize;
    let nodes = 64usize;
    let mut drafted = [0u32; 15];
    let mut cal_out = Vec::with_capacity(16);
    let mut update_samples = Vec::new();
    let mut lookup_samples = Vec::new();
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut pos = 2usize;
    let mut sink = 0usize;
    while pos + depth + 1 < tokens.len() {
        let mut accepted = 0usize;
        for d in 0..depth {
            let ok = (next() % 100) < 70;
            drafted[d] = if ok {
                tokens[pos + d]
            } else {
                (next() % 202_048) as u32
            };
            if accepted == d && ok {
                accepted += 1;
            }
        }
        let start = Instant::now();
        let mut local_sink = 0usize;
        for i in 0..nodes {
            let d = i % depth;
            let prev2 = tokens[pos + d - 2];
            let prev1 = tokens[pos + d - 1];
            calibrator.lookup_node(prev2, prev1, drafted[d], &mut cal_out);
            local_sink += cal_out.len();
        }
        lookup_samples.push(start.elapsed().as_nanos() as f64);
        sink = sink.wrapping_add(local_sink);

        let rejected = if accepted < depth {
            Some((
                tokens[pos + accepted - 1],
                drafted[accepted],
                tokens[pos + accepted],
            ))
        } else {
            None
        };
        let start = Instant::now();
        calibrator.observe_round(&tokens[pos..pos + accepted + 1], rejected);
        update_samples.push(start.elapsed().as_nanos() as f64);
        pos += accepted + 1;
    }
    let rounds = update_samples.len();
    let (update_us, update_p50_us, update_p95_us, update_p99_us, _) = summarize(update_samples);
    let (lookup_mean, lookup_p50, lookup_p95, lookup_p99, _) = summarize(lookup_samples);
    let update_mean = update_us * 1000.0;
    println!(
        "Grace CPU SessionCalibrator: arch={} stream_tokens={} rounds={} observe_mean={:.1}ns p50={:.1}ns p95={:.1}ns p99={:.1}ns lookup64_mean={:.3}us p50={:.3}us p95={:.3}us p99={:.3}us sink={}",
        std::env::consts::ARCH,
        tokens.len(),
        rounds,
        update_mean,
        update_p50_us * 1000.0,
        update_p95_us * 1000.0,
        update_p99_us * 1000.0,
        lookup_mean,
        lookup_p50,
        lookup_p95,
        lookup_p99,
        sink
    );

    // Wide-tree assembly latency for M = 32 and M = 64.
    let neural = sample_neural_candidates();
    suffix.query_into(&queries[0], 8, 8, &mut scratch, &mut out);
    let tree_suffix: Vec<SuffixCandidate> = out.clone();
    let context = &queries[0];
    for max_nodes in [32usize, 64] {
        let config = TreeBuilderConfig {
            max_nodes,
            max_depth: 15,
            suffix_limit: max_nodes / 4,
            calib_limit: max_nodes / 8,
            calib_per_node: 2,
        };
        let warm = build_draft_tree(&config, context, &neural, &tree_suffix, Some(&calibrator));
        assert!(warm.is_ok());
        let mut samples = Vec::with_capacity(2_000);
        let mut rows_sum = 0usize;
        for _ in 0..2_000 {
            let start = Instant::now();
            let layout =
                build_draft_tree(&config, context, &neural, &tree_suffix, Some(&calibrator))
                    .unwrap();
            samples.push(start.elapsed().as_nanos() as f64);
            rows_sum += layout.rows();
        }
        let (mean, p50, p95, p99, _) = summarize(samples);
        println!(
            "Grace CPU build_draft_tree: arch={} M={} iterations=2000 mean={:.3}us p50={:.3}us p95={:.3}us p99={:.3}us avg_rows={:.1}",
            std::env::consts::ARCH,
            max_nodes,
            mean,
            p50,
            p95,
            p99,
            rows_sum as f64 / 2000.0
        );
    }

    if !cfg!(debug_assertions) {
        assert!(
            entries >= 1_500_000,
            "expected a ~2M-entry workspace index, got {entries}"
        );
        let load = host_load_average();
        let busy = load.is_some_and(|load| load > 4.0);
        if busy {
            println!(
                "Grace CPU benchmark: shared host busy (load average {:.2}); skipping strict wall-clock assertions; measured MultiSourceSuffix mean={suffix_mean:.3}us, observe_round mean={update_mean:.1}ns, lookup64 mean={lookup_mean:.3}us",
                load.unwrap_or(0.0)
            );
        } else {
            assert!(
                suffix_mean < 2.0,
                "MultiSourceSuffix mean query {suffix_mean:.3}us exceeds 2us target"
            );
            assert!(
                update_us < 0.5,
                "observe_round mean {update_mean:.1}ns exceeds 500ns target"
            );
            assert!(
                lookup_mean < 2.0,
                "64-node lookup mean {lookup_mean:.3}us exceeds 2us target"
            );
        }
    }
}

/// Set BARE_SUFFIX_CORPUS to a sequence of documents (u32 LE length then u32 LE IDs)
/// to repeat the measurement with the model tokenizer instead of the Rust lexer.
#[test]
#[cfg_attr(debug_assertions, ignore = "release workspace latency measurement")]
fn workspace_parallel_build_latency() {
    let _guard = LATENCY_BENCH.lock().unwrap_or_else(|e| e.into_inner());
    let corpus = if let Some(path) = std::env::var_os("BARE_SUFFIX_CORPUS") {
        let data = fs::read(path).unwrap();
        let mut words = data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&x| u32::from_le_bytes(x));
        let mut docs = Vec::new();
        while let Some(n) = words.next() {
            let file: Vec<_> = words.by_ref().take(n as usize).collect();
            assert_eq!(file.len(), n as usize);
            docs.push(file);
        }
        docs
    } else {
        repo_rust_corpus(2_190_000).0
    };
    let expected: usize = corpus
        .iter()
        .flat_map(|f| (2..=16).map(move |n| f.len().saturating_sub(n)))
        .sum();
    let queries = make_queries(&corpus, 20_000);
    let start = Instant::now();
    let index = WorkspaceSuffixIndex::build(&corpus);
    let build = start.elapsed().as_secs_f64();
    assert_eq!(index.entries(), expected);
    let mut scratch = SuffixQueryScratch::new();
    let mut out = Vec::with_capacity(8);
    let mut samples = Vec::with_capacity(queries.len());
    let mut checksum = 0u64;
    for q in queries.iter().take(1000) {
        index.query_into(q, 8, 8, &mut scratch, &mut out);
    }
    for q in &queries {
        let now = Instant::now();
        index.query_into(q, 8, 8, &mut scratch, &mut out);
        samples.push(now.elapsed().as_nanos() as f64);
        for c in &out {
            checksum = checksum.wrapping_mul(31).wrapping_add(c.matched_len as u64);
            for &id in c.tokens() {
                checksum = checksum.wrapping_mul(31).wrapping_add(id as u64);
            }
        }
    }
    let (mean, median, p95, _, _) = summarize(samples);
    let status = fs::read_to_string("/proc/self/status").unwrap_or_default();
    println!("workspace files={} tokens={} entries={} build={build:.4}s mean={mean:.3}us median={median:.3}us p95={p95:.3}us checksum={checksum:016x} {:?}",corpus.len(),index.len(),index.entries(),status.lines().filter(|l|l.starts_with("VmRSS:")||l.starts_with("VmHWM:")).collect::<Vec<_>>());
    if cfg!(target_arch = "aarch64")
        && !cfg!(debug_assertions)
        && index.len() <= 2_300_000
        && host_load_average().is_some_and(|load| load < 8.0)
    {
        assert!(build < 4.0 && mean < 2.0);
    }
}

#[test]
fn parallel_workspace_preserves_serial_scan_order_and_boundaries() {
    let mut docs = vec![vec![], vec![0], vec![1, 2]];
    for n in 0..50 {
        let mut doc: Vec<_> = (0..35).map(|i| (i + n) % 7).collect();
        doc.push(100 + n);
        docs.push(doc);
    }
    // Force the large build path with an unrelated first document.
    let mut padded = vec![vec![u32::MAX; 33_000]];
    padded.extend_from_slice(&docs);
    let mut scratch = SuffixQueryScratch::new();
    let mut a = Vec::new();
    let mut b = Vec::new();
    for cap in [0, 1, 4, 32] {
        let small = WorkspaceSuffixIndex::build_with_scan_cap(&docs, cap);
        let large = WorkspaceSuffixIndex::build_with_scan_cap(&padded, cap);
        for doc in &docs {
            for end in 0..=doc.len() {
                small.query_into(&doc[..end], 8, 8, &mut scratch, &mut a);
                large.query_into(&doc[..end], 8, 8, &mut scratch, &mut b);
                assert_eq!(a, b);
                for c in &b {
                    assert!(!c.tokens().contains(&u32::MAX));
                }
            }
        }
        large.query_into(&[u32::MAX, 0], 8, 8, &mut scratch, &mut b);
        assert!(b.is_empty());
    }
}
