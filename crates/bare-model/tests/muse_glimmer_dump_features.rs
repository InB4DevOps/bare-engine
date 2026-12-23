//! CPU-only format tests for the `BAREDF2` v1 teacher-feature dump.

use bare_model::MuseGlimmerEngine;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const H: usize = 6656;
const TAPS: usize = 5;
const HEADER: usize = 64;

static NEXT_TMP: AtomicU64 = AtomicU64::new(0);

fn temp_dir(name: &str) -> PathBuf {
    let id = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "bare-dflash2-dump-{name}-{}-{id}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn put_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn put_f32(bytes: &[u8], at: usize) -> f32 {
    f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

struct Header {
    version: u32,
    num_tokens: u32,
    hidden: u32,
    num_taps: u32,
    top_k: u32,
    flags: u32,
}

fn read_header(bytes: &[u8]) -> Header {
    assert!(bytes.len() >= HEADER);
    assert_eq!(&bytes[..8], b"BAREDF2\0");
    assert_eq!(&bytes[32..HEADER], &[0u8; 32], "reserved header words");
    Header {
        version: put_u32(bytes, 8),
        num_tokens: put_u32(bytes, 12),
        hidden: put_u32(bytes, 16),
        num_taps: put_u32(bytes, 20),
        top_k: put_u32(bytes, 24),
        flags: put_u32(bytes, 28),
    }
}

fn manifest(dir: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap()
}

fn assert_no_partial_files(dir: &Path) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let name = entry.unwrap().file_name();
        let name = name.to_string_lossy();
        assert!(
            !name.ends_with(".part"),
            "atomic writer left a partial file: {name}"
        );
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn pattern_taps(n: usize) -> Vec<u16> {
    let mut taps = Vec::with_capacity(n * TAPS * H);
    for token in 0..n {
        for tap in 0..TAPS {
            for col in 0..H {
                taps.push(((token * 7 + tap * 131 + col * 17) & 0xffff) as u16);
            }
        }
    }
    taps
}

fn topk_pattern(n: usize, k: usize) -> (Vec<u32>, Vec<f32>) {
    let mut ids = Vec::with_capacity(n * k);
    let mut logits = Vec::with_capacity(n * k);
    for token in 0..n {
        for rank in 0..k {
            ids.push((token * 1009 + rank * 17 + 3) as u32);
            let value = 20.0 - (rank as f32) * 0.25 - (token as f32) * 0.001;
            logits.push(value);
        }
    }
    (ids, logits)
}

#[test]
fn baredf2_header_payload_manifest_and_sha256_round_trip() {
    let dir = temp_dir("roundtrip");
    let n = 5;
    let k = 16;
    let tokens = [10u32, 20, 30, 40, 50];
    let next = [11u32, 21, 31, 41, 51];
    let seq = [0u32, 0, 1, 1, 1];
    let pos = [0u32, 1, 0, 1, 2];
    let taps = pattern_taps(n);
    let (topk_ids, topk_logits) = topk_pattern(n, k);
    let written = MuseGlimmerEngine::write_baredf2_dump(
        &dir,
        &tokens,
        &next,
        &seq,
        &pos,
        &taps,
        &topk_ids,
        &topk_logits,
        k,
        3,
        1,
        "/models/muse-glimmer",
    )
    .unwrap();
    assert_eq!(written, n as u64);
    assert_no_partial_files(&dir);

    let m = manifest(&dir);
    assert_eq!(m["format"], "BAREDF2");
    assert_eq!(m["version"], 1);
    assert_eq!(m["mode"], "fast");
    assert_eq!(m["kv_format"], "bf16");
    assert_eq!(m["logits_kind"], "post_softcap_fp32");
    assert_eq!(m["model_path"], "/models/muse-glimmer");
    assert_eq!(m["taps"], serde_json::json!([1, 13, 25, 37, 49]));
    assert_eq!(m["hidden_size"], H);
    assert_eq!(m["top_k"], k);
    assert_eq!(m["shard_tokens"], 3);
    assert_eq!(m["total_tokens"], n);
    let shards = m["shards"].as_array().unwrap();
    assert_eq!(shards.len(), 2);
    assert_eq!(shards[0]["file"], "shard_000000.dflash2");
    assert_eq!(shards[0]["num_tokens"], 3);
    assert_eq!(shards[1]["file"], "shard_000001.dflash2");
    assert_eq!(shards[1]["num_tokens"], 2);

    let record_bytes = 4 * 4 + TAPS * H * 2 + k * 4 * 2;
    for (index, (start, count)) in [(0usize, 3usize), (3, 2)].into_iter().enumerate() {
        let path = dir.join(shards[index]["file"].as_str().unwrap());
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(bytes.len(), HEADER + count * record_bytes);
        assert_eq!(sha256_hex(&bytes), shards[index]["sha256"].as_str().unwrap());
        let header = read_header(&bytes);
        assert_eq!(header.version, 1);
        assert_eq!(header.num_tokens as usize, count);
        assert_eq!(header.hidden, H as u32);
        assert_eq!(header.num_taps, TAPS as u32);
        assert_eq!(header.top_k, k as u32);
        assert_eq!(header.flags, 1);

        let mut at = HEADER;
        let expect = |offset: usize| start + offset;
        for offset in 0..count {
            assert_eq!(put_u32(&bytes, at + offset * 4), tokens[expect(offset)]);
        }
        at += count * 4;
        for offset in 0..count {
            assert_eq!(put_u32(&bytes, at + offset * 4), next[expect(offset)]);
        }
        at += count * 4;
        for offset in 0..count {
            assert_eq!(put_u32(&bytes, at + offset * 4), seq[expect(offset)]);
        }
        at += count * 4;
        for offset in 0..count {
            assert_eq!(put_u32(&bytes, at + offset * 4), pos[expect(offset)]);
        }
        at += count * 4;
        let tap_elems = count * TAPS * H;
        let tap_start = expect(0) * TAPS * H;
        for (i, &value) in taps[tap_start..tap_start + tap_elems].iter().enumerate() {
            let got = u16::from_le_bytes(bytes[at + i * 2..at + i * 2 + 2].try_into().unwrap());
            assert_eq!(got, value);
        }
        at += tap_elems * 2;
        let id_start = expect(0) * k;
        for offset in 0..count * k {
            assert_eq!(
                put_u32(&bytes, at + offset * 4),
                topk_ids[id_start + offset]
            );
        }
        at += count * k * 4;
        for offset in 0..count * k {
            assert_eq!(
                put_f32(&bytes, at + offset * 4).to_bits(),
                topk_logits[id_start + offset].to_bits()
            );
        }
        at += count * k * 4;
        assert_eq!(at, bytes.len());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn baredf2_shards_split_across_sequence_boundaries_and_topk_zero() {
    let dir = temp_dir("split");
    let n = 9;
    let tokens: Vec<u32> = (0..n as u32).map(|i| 100 + i).collect();
    let next: Vec<u32> = (0..n as u32).map(|i| 900 + i).collect();
    let seq = [0u32, 0, 0, 0, 1, 1, 1, 2, 2];
    let pos = [0u32, 1, 2, 3, 0, 1, 2, 0, 1];
    let taps = pattern_taps(n);
    let written = MuseGlimmerEngine::write_baredf2_dump(
        &dir,
        &tokens,
        &next,
        &seq,
        &pos,
        &taps,
        &[],
        &[],
        0,
        4,
        2,
        "target",
    )
    .unwrap();
    assert_eq!(written, n as u64);
    assert_no_partial_files(&dir);

    let m = manifest(&dir);
    assert_eq!(m["mode"], "exact");
    assert_eq!(m["kv_format"], "nvfp4");
    assert_eq!(m["top_k"], 0);
    assert_eq!(m["total_tokens"], n);
    let shards = m["shards"].as_array().unwrap();
    let counts: Vec<u64> = shards
        .iter()
        .map(|s| s["num_tokens"].as_u64().unwrap())
        .collect();
    assert_eq!(counts, vec![4, 4, 1]);

    // The middle shard contains tokens from sequences 1 and 2, while the first
    // shard ends before the boundary and the last shard holds sequence 2's tail.
    let bytes = std::fs::read(dir.join("shard_000001.dflash2")).unwrap();
    let record_bytes = 4 * 4 + TAPS * H * 2;
    assert_eq!(bytes.len(), HEADER + 4 * record_bytes);
    let header = read_header(&bytes);
    assert_eq!(header.num_tokens, 4);
    assert_eq!(header.top_k, 0);
    assert_eq!(header.flags, 2);
    let mut at = HEADER + 2 * 4 * 4;
    let seq_ids: Vec<u32> = (0..4).map(|i| put_u32(&bytes, at + i * 4)).collect();
    assert_eq!(seq_ids, vec![1, 1, 1, 2]);
    at += 4 * 4;
    let positions: Vec<u32> = (0..4).map(|i| put_u32(&bytes, at + i * 4)).collect();
    assert_eq!(positions, vec![0, 1, 2, 0]);
    assert_eq!(sha256_hex(&bytes), shards[1]["sha256"].as_str().unwrap());

    let last = std::fs::read(dir.join("shard_000002.dflash2")).unwrap();
    assert_eq!(last.len(), HEADER + record_bytes);
    let last_header = read_header(&last);
    assert_eq!(last_header.num_tokens, 1);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn baredf2_rejects_malformed_inputs_without_writing_shards() {
    let dir = temp_dir("invalid");
    let base = || {
        MuseGlimmerEngine::write_baredf2_dump(
            &dir, &[1], &[2], &[0], &[0], &vec![0u16; TAPS * H], &[], &[], 0, 4, 0, "t",
        )
    };
    assert!(base().is_ok());

    let dir2 = temp_dir("invalid2");
    let bad_taps = vec![0u16; TAPS * H - 1];
    let err = MuseGlimmerEngine::write_baredf2_dump(
        &dir2, &[1], &[2], &[0], &[0], &bad_taps, &[], &[], 0, 4, 0, "t",
    )
    .unwrap_err();
    assert!(err.contains("taps array"), "{err}");
    assert!(std::fs::read_dir(&dir2).unwrap().next().is_none());

    let err = MuseGlimmerEngine::write_baredf2_dump(
        &dir2, &[1], &[2], &[0], &[0], &vec![0u16; TAPS * H], &[7], &[1.0], 0, 4, 0, "t",
    )
    .unwrap_err();
    assert!(err.contains("top-k arrays must be empty"), "{err}");

    let err = MuseGlimmerEngine::write_baredf2_dump(
        &dir2, &[1], &[2], &[0], &[0], &vec![0u16; TAPS * H], &[], &[], 0, 0, 0, "t",
    )
    .unwrap_err();
    assert!(err.contains("--dump-shard-tokens"), "{err}");
    assert!(std::fs::read_dir(&dir2).unwrap().next().is_none());

    let err = MuseGlimmerEngine::write_baredf2_dump(
        &dir2, &[1], &[2], &[0], &[0], &vec![0u16; TAPS * H], &[], &[], 0, 4, 4, "t",
    )
    .unwrap_err();
    assert!(err.contains("invalid BAREDF2 flags"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
    std::fs::remove_dir_all(&dir2).unwrap();
}
