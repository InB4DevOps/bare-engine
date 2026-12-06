use super::*;
use crate::safetensors::SafetensorsArchive;
use std::{path::PathBuf, time::Instant};

#[test]
fn target_matrix_rejects_wrong_dtype_shape_or_extent() {
    use crate::safetensors::{DType, TensorMeta, TensorView};
    let mut meta = TensorMeta {
        name: "fixture".into(),
        dtype: DType::BF16,
        shape: vec![2, 2],
        data_offsets: (0, 8),
    };
    assert!(weights::check_tensor(
        TensorView {
            meta: &meta,
            data: &[0; 8]
        },
        &[2, 2]
    )
    .is_ok());
    assert!(weights::check_tensor(
        TensorView {
            meta: &meta,
            data: &[0; 8]
        },
        &[4, 1]
    )
    .is_err());
    assert!(weights::check_tensor(
        TensorView {
            meta: &meta,
            data: &[0; 6]
        },
        &[2, 2]
    )
    .is_err());
    meta.dtype = DType::F16;
    assert!(weights::check_tensor(
        TensorView {
            meta: &meta,
            data: &[0; 8]
        },
        &[2, 2]
    )
    .is_err());
}

#[test]
#[ignore = "requires the local RadixArk draft checkpoint, CPU only"]
fn checkpoint_rejects_noncausal_and_different_taps() {
    let dir = PathBuf::from(std::env::var_os("BARE_QWEN4_DRAFT").unwrap());
    validate_checkpoint(&dir).unwrap();
    let original = super::super::read_json(&dir, "config.json").unwrap();
    for (field, wrong) in [
        ("/is_causal", serde_json::json!(false)),
        (
            "/dflash_config/target_layer_ids",
            serde_json::json!([19, 23, 27, 31]),
        ),
        (
            "/dflash_config/final_logit_softcapping",
            serde_json::json!(30.0),
        ),
    ] {
        let mut bad = original.clone();
        *bad.pointer_mut(field).unwrap() = wrong;
        assert!(weights::check_config(&bad).is_err());
    }
}

#[test]
#[ignore = "requires pinned target and draft, CPU only"]
fn admission_accounts_for_already_resident_target() {
    use bare_runtime::mem_guard::{MemoryGuardConfig, GIB};
    let target = PathBuf::from(std::env::var_os("BARE_QWEN4_DIR").unwrap());
    let draft = PathBuf::from(std::env::var_os("BARE_QWEN4_DRAFT").unwrap());
    let embed = SafetensorsArchive::open(target.join("model-00006-of-00011.safetensors")).unwrap();
    let head = SafetensorsArchive::open(target.join("model-00010-of-00011.safetensors")).unwrap();
    let guard = MemoryGuard::new(MemoryGuardConfig {
        max_mem_bytes: Some(10 * GIB),
        os_reserve_bytes: Some(GIB),
    });
    // The ~2.8GB incremental reservation fits on its own. The combined
    // footprint exceeds the configured 9GiB ceiling even on a free GB10.
    let result = Qwen4DFlash2::load_with_target_budget(
        &draft,
        embed
            .get("model.language_model.embed_tokens.weight")
            .unwrap(),
        head.get("lm_head.weight").unwrap(),
        4096,
        &guard,
        8 * GIB,
        64 << 20,
    );
    assert!(matches!(result, Err(e) if e.contains("configured ceiling")));
}

#[test]
#[ignore = "requires GB10"]
fn causal_window_excludes_future_and_old_context() {
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let stream = CudaStream::new().unwrap();
    let upload = |values: &[u16]| {
        let b = DeviceBuffer::alloc(std::mem::size_of_val(values)).unwrap();
        copy_to_device_sync(b.as_device_ptr(), bytes(values)).unwrap();
        b
    };
    let bits = |f: f32| (bf16(f).to_bits() >> 16) as u16;
    let q = upload(&vec![0; 8 * 2048]);
    let ctx = 2048;
    let ck = upload(&vec![0; ctx * 256]);
    let mut cv = vec![0; ctx * 256];
    // At row r, the earliest (r + 1) keys are outside the 2048-wide window.
    for v in &mut cv[..8 * 256] {
        *v = bits(2048.);
    }
    let cv = upload(&cv);
    let bk = upload(&vec![0; 8 * 256]);
    let bv = upload(
        &(0..8)
            .flat_map(|i| std::iter::repeat_n(bits(2048. * (1 + i) as f32), 256))
            .collect::<Vec<_>>(),
    );
    let out = DeviceBuffer::alloc(8 * 2048 * 2).unwrap();
    let attention = CausalBlockAttention::load().unwrap();
    unsafe {
        attention
            .forward(
                &stream,
                q.as_device_ptr(),
                ck.as_device_ptr(),
                cv.as_device_ptr(),
                bk.as_device_ptr(),
                bv.as_device_ptr(),
                ctx as i32,
                out.as_device_ptr(),
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let mut results = vec![0u8; 8 * 2048 * 2];
    copy_from_device_sync(&mut results, out.as_device_ptr()).unwrap();
    for (i, row) in results.as_chunks::<4096>().0.iter().enumerate() {
        let expected = bits(((7 - i) + (i + 1) * (i + 2) / 2) as f32);
        assert!(
            row.as_chunks::<2>()
                .0
                .iter()
                .all(|v| u16::from_ne_bytes(*v) == expected),
            "query row {i}"
        );
    }
}

#[test]
#[ignore = "requires GB10, Qwen4 target/draft and the saved math-prompt mixed-row trace"]
fn saved_trace_proposals() {
    let path = |name| PathBuf::from(std::env::var_os(name).expect(name));
    let target = path("BARE_QWEN4_DIR");
    let draft = path("BARE_QWEN4_DRAFT");
    let trace = path("BARE_QWEN4_TRACE");
    let shard = |n| {
        SafetensorsArchive::open(target.join(format!("model-{n:05}-of-00011.safetensors"))).unwrap()
    };
    let embedding = shard(6);
    let head = shard(10);
    let mut proposer = Qwen4DFlash2::load(
        &draft,
        embedding
            .get("model.language_model.embed_tokens.weight")
            .unwrap(),
        head.get("lm_head.weight").unwrap(),
        4096,
        &bare_runtime::mem_guard::MemoryGuard::new(Default::default()),
    )
    .unwrap();
    let columns: Vec<Vec<f32>> = [20, 24, 28, 32, 36]
        .map(|i| {
            std::fs::read(trace.join(format!("{i}.mixed")))
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        })
        .into();
    let mut rows = Vec::new();
    for r in 0..46 {
        for col in &columns {
            assert_eq!(col.len(), 46 * 2048);
            rows.extend_from_slice(&col[r * 2048..(r + 1) * 2048]);
        }
    }
    // Independent CPU reference: tests/qwen4_dflash2_reference.py.
    let expected = [1156, 6348, 264, 220, 17, 478, 220];
    proposer.append_f32(&rows).unwrap();
    assert_eq!(proposer.propose(760).unwrap(), expected);
    assert_eq!(
        proposer.propose(19).unwrap(),
        [248046, 198, 234, 232, 248046, 198, 17]
    );
    assert_eq!(proposer.len(), 46);
    assert!(proposer.truncate(47).is_err());
    assert!(proposer.append_bf16(&[0]).is_err());
    let mut invalid = vec![0; TAP_WIDTH];
    invalid[TAP_WIDTH - 1] = 0x7fc0;
    assert!(proposer.append_bf16(&invalid).is_err());
    assert_eq!(proposer.len(), 46);
    assert!(proposer.propose(248320).is_err());
    proposer.truncate(33).unwrap();
    assert_eq!(
        proposer.propose(760).unwrap(),
        [1156, 682, 1066, 328, 9008, 234, 232]
    );
    let packed: Vec<_> = rows[33 * 10240..]
        .iter()
        .map(|v| (v.to_bits() >> 16) as u16)
        .collect();
    proposer.append_bf16(&packed).unwrap();
    assert_eq!(proposer.propose(760).unwrap(), expected);
    fn measure(p: &mut Qwen4DFlash2) {
        let expected = p.propose(760).unwrap();
        let start = Instant::now();
        for _ in 0..20 {
            assert_eq!(p.propose(760).unwrap(), expected);
        }
        println!(
            "{} context rows, seven proposals: {:.3} ms/round (20 warm synchronous rounds)",
            p.len(),
            start.elapsed().as_secs_f64() * 50.
        );
    }
    measure(&mut proposer);
    // Cost with a full sliding window. Repeated trace rows are synthetic;
    // only the short prefix above is a proposal correctness fixture.
    while proposer.len() < 2048 {
        let n = 46.min(2048 - proposer.len());
        proposer.append_f32(&rows[..n * TAP_WIDTH]).unwrap();
    }
    measure(&mut proposer);
    let full = proposer.propose(760).unwrap();
    assert!(proposer.reset_for_prompt(4097).is_err());
    assert_eq!(proposer.len(), 2048);
    assert_eq!(proposer.reset_for_prompt(2048).unwrap(), 1);
    assert_eq!(proposer.len(), 1);
    assert!(proposer.propose(760).is_err());
    while proposer.len() < 2048 {
        let from = proposer.len() % 46;
        let n = (46 - from).min(2048 - proposer.len());
        proposer
            .append_f32(&rows[from * TAP_WIDTH..(from + n) * TAP_WIDTH])
            .unwrap();
    }
    assert_eq!(proposer.propose(760).unwrap(), full);
    assert_eq!(proposer.reset_for_prompt(4096).unwrap(), 2049);
    assert!(proposer.truncate(2048).is_err());
    proposer.truncate(0).unwrap();
    proposer.append_f32(&rows).unwrap();
    assert_eq!(proposer.propose(760).unwrap(), expected);
}
