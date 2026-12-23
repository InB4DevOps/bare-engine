//! GB10 regression tests for Muse assistant scoring.
use bare_cuda::{
    copy_from_device_on_stream, copy_to_device_sync, dflash2_kernels::Dflash2Kernels,
    muse_glimmer_kernels::MuseGlimmerKernels, CudaContext, CudaDevice, CudaStream, DeviceBuffer,
};
use bare_model::muse_glimmer::cache::{LaneEngine, LaneRequest, MuseCacheIdentity, MuseLanes};
use bare_model::{BareModelEngine, ExecMode, MuseGlimmerEngine};
use bare_runtime::mem_guard::MemoryGuard;
use std::path::PathBuf;

fn context() -> CudaContext {
    CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap()
}

fn upload(bits: impl Iterator<Item = u16>) -> DeviceBuffer {
    let bytes: Vec<_> = bits.flat_map(u16::to_ne_bytes).collect();
    let buf = DeviceBuffer::alloc(bytes.len()).unwrap();
    copy_to_device_sync(buf.as_device_ptr(), &bytes).unwrap();
    buf
}

fn read(s: &CudaStream, ptr: u64, size: usize) -> Vec<u8> {
    let mut bytes = vec![0; size];
    copy_from_device_on_stream(&mut bytes, ptr, s).unwrap();
    bytes
}

#[test]
#[ignore = "requires GB10"]
fn topk_matches_fp32_logits_and_ids() {
    let _ctx = context();
    let s = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    let dk = Dflash2Kernels::load().unwrap();
    let rows = 15;
    let bytes = rows * 16 * 4;
    let buf = DeviceBuffer::alloc(bytes * 258).unwrap();
    let v = buf.as_device_ptr();
    let (i, sv, si) = (
        v + bytes as u64,
        v + (2 * bytes) as u64,
        v + (130 * bytes) as u64,
    );
    for vocab in [202048, 131072, 4097] {
        let head = upload((0..rows * vocab).map(|j| match j / vocab {
            0 => 0x3f80,
            1 => {
                if j % 2 == 0 {
                    0x8000
                } else {
                    0
                }
            }
            2 if j % 777 == 0 => [0x7fc1, 0xff80, 0x7f80][j / 777 % 3],
            3 => 0xff7f,
            _ => (j.wrapping_mul(31991) % 65536) as u16,
        }));
        let f = DeviceBuffer::alloc(rows * vocab * 4).unwrap();
        let h = head.as_device_ptr();
        mg.draft_logits(&s, h, f.as_device_ptr(), (rows * vocab) as u32)
            .unwrap();
        dk.topk16(
            &s,
            v,
            i,
            sv,
            si,
            f.as_device_ptr(),
            rows as i32,
            vocab as i32,
            128,
        )
        .unwrap();
        let want = read(&s, v, bytes * 2);
        copy_to_device_sync(v, &vec![0xff; bytes * 258]).unwrap();
        dk.topk16_bf16(&s, v, i, sv, si, h, rows as i32, vocab as i32)
            .unwrap();
        assert!(want == read(&s, v, bytes * 2), "TopK {vocab}");
    }
}

#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn plain_and_drafted_logits_match() {
    let dir = PathBuf::from(std::env::var_os("MUSE_GLIMMER_DIR").unwrap());
    let assistant = PathBuf::from(std::env::var_os("MUSE_GLIMMER_ASSISTANT").unwrap());
    let guard = MemoryGuard::new(Default::default());
    let prompt = [954, 7963, 323, 11698, 373];
    let mut plain = MuseGlimmerEngine::load(&dir, context(), &guard, 512).unwrap();
    let cases = [
        (ExecMode::Exact, false),
        (ExecMode::Exact, true),
        (ExecMode::Fast, false),
        (ExecMode::Fast, true),
    ];
    let expected = cases.map(|(mode, kv)| {
        plain.reset_caches().unwrap();
        plain.set_exec_mode(mode).unwrap();
        plain.set_nvfp4_kv(kv).unwrap();
        let mut ids = vec![plain.prefill(&prompt).unwrap()];
        for _ in 0..32 {
            ids.push(plain.decode_step(*ids.last().unwrap()).unwrap());
        }
        let bits: Vec<_> = plain.logits().iter().map(|x| x.to_bits()).collect();
        (ids, bits)
    });
    drop(plain);
    for ((mode, kv), (ids, bits)) in cases.into_iter().zip(expected) {
        let mut e =
            MuseGlimmerEngine::load_with_dflash2(&dir, context(), &guard, 512, &assistant, 0)
                .unwrap();
        e.set_exec_mode(mode).unwrap();
        e.set_nvfp4_kv(kv).unwrap();
        e.configure_lookup(false);
        e.configure_codrafter(false, false);
        for width in [16, 32, 48, 64] {
            if mode == ExecMode::Exact && width != 16 {
                continue;
            }
            e.reset_caches().unwrap();
            e.set_verify_width(Some(width)).unwrap();
            assert_eq!(e.verify_width(), width);
            assert_eq!(e.prefill(&prompt).unwrap(), ids[0]);
            for pair in ids.windows(2) {
                assert_eq!(e.decode_step(pair[0]).unwrap(), pair[1]);
            }
            assert!(e.dflash2_rounds() > 0);
            assert!(e
                .logits()
                .iter()
                .map(|x| x.to_bits())
                .eq(bits.iter().copied()));
        }
        if mode == ExecMode::Exact {
            continue;
        }
        let identity =
            MuseCacheIdentity::from_engine(&dir, &e, mode, kv, Some(&assistant)).unwrap();
        let mut lanes = MuseLanes::new(e, 4, &guard, identity, 1, None).unwrap();
        for n in [2, 4] {
            for lane in 0..n {
                let first = lanes
                    .with_lane(lane, |e, _| {
                        e.reset_caches()?;
                        e.prefill(&prompt)
                    })
                    .unwrap();
                assert_eq!(first, ids[0]);
            }
            let start = lanes.rounds().shared;
            for pair in ids.windows(2) {
                let mut requests = vec![];
                for lane in 0..n {
                    match lanes.follow(lane, pair[0]) {
                        Some(next) => assert_eq!(next, pair[1]),
                        None => requests.push(LaneRequest {
                            lane,
                            token: pair[0],
                            cap: 128,
                        }),
                    }
                }
                if !requests.is_empty() {
                    assert_eq!(
                        lanes.verify(&requests).unwrap(),
                        vec![pair[1]; requests.len()]
                    );
                }
            }
            assert!(lanes.rounds().shared > start);
            for lane in 0..n {
                let mut scores = vec![0.; bits.len()];
                lanes.read_logits(lane, &mut scores).unwrap();
                assert!(scores.iter().map(|x| x.to_bits()).eq(bits.iter().copied()));
            }
        }
    }
}
