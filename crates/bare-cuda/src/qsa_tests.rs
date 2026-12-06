use super::*;
use crate::{copy_from_device_sync, copy_to_device_sync, CudaContext, CudaDevice, DeviceBuffer};

fn upload<T: Copy>(values: &[T]) -> DeviceBuffer {
    let bytes = unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values))
    };
    let buffer = DeviceBuffer::alloc(bytes.len()).unwrap();
    copy_to_device_sync(buffer.as_device_ptr(), bytes).unwrap();
    buffer
}

fn words(buffer: &DeviceBuffer, count: usize) -> Vec<u32> {
    let mut bytes = vec![0; count * 4];
    copy_from_device_sync(&mut bytes, buffer.as_device_ptr()).unwrap();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&w| u32::from_ne_bytes(w))
        .collect()
}

// The ad49b2f iterator reductions, including their -0.0 sum identity.
fn reference(q: &[f32], keys: &[u16]) -> Vec<f32> {
    keys.as_chunks::<128>()
        .0
        .iter()
        .map(|k| {
            q.as_chunks::<128>()
                .0
                .iter()
                .map(|h| {
                    h.iter()
                        .zip(k)
                        .map(|(v, &b)| v * f32::from_bits(u32::from(b) << 16))
                        .sum::<f32>()
                        .max(0.)
                })
                .sum()
        })
        .collect()
}

#[test]
#[ignore = "requires GB10"]
fn qsa_selector_matches_serial_score_bits_and_positions() -> Result<(), CudaError> {
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let stream = CudaStream::new().unwrap();
    let kernels = Qwen4Kernels::load().unwrap();
    let groups = 32769usize;
    // BF16 inputs spanning exponents, subnormals, cancellation, and repeated
    // keys. The first head differs from the others to exercise head order.
    let mut state = 0x12345678u32;
    let mut sample = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        ((state >> 16) as u16 & 0x807f) | ((((state >> 8) % 80 + 73) as u16) << 7)
    };
    let mut keys: Vec<u16> = (0..groups * 128).map(|_| sample()).collect();
    let q: Vec<_> = (0..512)
        .map(|_| f32::from_bits(u32::from(sample()) << 16))
        .collect();
    for g in (0..groups).step_by(2) {
        keys[g * 128..(g + 1) * 128].fill(0);
    }
    keys[128..256].fill(1);
    let ids = DeviceBuffer::alloc(2051 * 4).unwrap();
    let scores = DeviceBuffer::alloc(groups * 4).unwrap();
    for (zero_keys, query) in [(false, &q[..]), (true, &[1.; 512][..])] {
        if zero_keys {
            // All-zero score cutoff; distinguish signed-zero inputs.
            for (i, k) in keys.as_chunks_mut::<128>().0.iter_mut().enumerate() {
                k.fill(if i % 2 == 0 { 0x8000 } else { 0 });
            }
        }
        let kd = upload(&keys);
        let qd = upload(query);
        let expected = reference(query, &keys);
        for (n, tail) in [(513, 0), (513, 1), (1025, 2), (2049, 3), (groups, 2)] {
            kernels.qsa_select(
                &stream,
                1,
                n as u32,
                tail as u32,
                qd.as_device_ptr(),
                kd.as_device_ptr(),
                scores.as_device_ptr(),
                ids.as_device_ptr(),
            )?;
            stream.synchronize().unwrap();
            assert_eq!(
                words(&scores, n),
                expected[..n]
                    .iter()
                    .map(|s| s.to_bits())
                    .collect::<Vec<_>>()
            );
            let mut ranked: Vec<_> = (0..n).collect();
            ranked.sort_by(|&a, &b| expected[b].total_cmp(&expected[a]).then(a.cmp(&b)));
            ranked.truncate(512);
            ranked.sort_unstable();
            let want: Vec<_> = ranked
                .into_iter()
                .flat_map(|g| 4 * g..4 * g + 4)
                .chain(4 * n..4 * n + tail)
                .map(|i| i as u32)
                .collect();
            assert_eq!(words(&ids, want.len()), want);
        }
    }
    // Test the selector ordering itself: even if ReLU on this target
    // collapses -0, ranking uses total_cmp, where +0 outranks -0.
    let zeros: Vec<_> = (0..1024)
        .map(|g| if g % 2 == 0 { -0f32 } else { 0. })
        .collect();
    let zero_scores = upload(&zeros);
    let mut sp = zero_scores.as_device_ptr();
    let mut ip = ids.as_device_ptr();
    let (mut n, mut tail) = (1024u32, 0u32);
    let stream_ref = &stream;
    launch!(
        kernels,
        "q4_qsa_positions",
        stream_ref,
        1,
        256,
        n,
        tail,
        sp,
        ip
    )?;
    stream.synchronize()?;
    assert_eq!(
        words(&ids, 2048),
        (1..1024)
            .step_by(2)
            .flat_map(|g| 4 * g..4 * g + 4)
            .collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
#[ignore = "GB10 selector microbenchmark; run in release mode"]
fn qsa_selector_timing() {
    use std::{hint::black_box, time::Instant};
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let stream = CudaStream::new().unwrap();
    let kernels = Qwen4Kernels::load().unwrap();
    for groups in [4096, 32768] {
        let q = vec![1f32; 512];
        let keys: Vec<u16> = (0..groups * 128)
            .map(|i| (0x3f00 + (i * 421 % 329)) as u16)
            .collect();
        let kd = upload(&keys);
        let qd = upload(&q);
        let ids = DeviceBuffer::alloc(2051 * 4).unwrap();
        let scores = DeviceBuffer::alloc(groups * 4).unwrap();
        let run = || {
            let bytes = unsafe { std::slice::from_raw_parts(q.as_ptr().cast(), q.len() * 4) };
            copy_to_device_sync(qd.as_device_ptr(), bytes).unwrap();
            kernels
                .qsa_select(
                    &stream,
                    1,
                    groups as u32,
                    3,
                    qd.as_device_ptr(),
                    kd.as_device_ptr(),
                    scores.as_device_ptr(),
                    ids.as_device_ptr(),
                )
                .unwrap();
            stream.synchronize().unwrap();
        };
        run();
        let start = Instant::now();
        for _ in 0..100 {
            run();
        }
        let gpu = start.elapsed() / 100;
        let start = Instant::now();
        for _ in 0..100 {
            let mut ranked: Vec<_> = reference(black_box(&q), black_box(&keys))
                .into_iter()
                .enumerate()
                .collect();
            ranked.select_nth_unstable_by(512, |(ia, a), (ib, b)| b.total_cmp(a).then(ia.cmp(ib)));
            let mut chosen: Vec<_> = ranked[..512].iter().map(|(i, _)| *i).collect();
            chosen.sort_unstable();
            black_box(chosen);
        }
        eprintln!(
            "QSA {groups} groups: CPU scores + top-512 {:?}, GPU upload + scores + IDs + sync {:?}",
            start.elapsed() / 100,
            gpu
        );
    }
}
