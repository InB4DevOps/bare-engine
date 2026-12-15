//! Micro-benchmarks for the hot kernels (run explicitly):
//! `cargo test -p bare-cuda --release --test kbench -- --ignored --nocapture`

use bare_cuda::kernels::{
    tree_meta, AttnResNormTargets, AttnResSources, ClipDesc, GemmSegsDesc, InklingKernels, SconvDesc, SegVariant,
    GEMM_MAX_SEGS, KV_PAGE_TOKENS, TREE_META_INTS,
};
use bare_cuda::{CudaContext, CudaDevice, CudaEvent, CudaStream, DeviceBuffer};

fn fill_bf16(buf: &mut DeviceBuffer, n: usize, seed: u32) {
    unsafe {
        let s = buf.as_host_slice_mut::<u16>();
        let mut x = seed | 1;
        for v in s.iter_mut().take(n) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let f = ((x & 0xFFFF) as f32 / 65536.0) - 0.5;
            let bits = (f + 1.5f32).to_bits();
            *v = (bits >> 16) as u16;
        }
    }
}

/// Full-range random bf16 bit patterns (any exponent, any mantissa).
fn fill_bf16_full(buf: &mut DeviceBuffer, n: usize, seed: u32) {
    unsafe {
        let s = buf.as_host_slice_mut::<u16>();
        let mut x = seed | 1;
        for v in s.iter_mut().take(n) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *v = (x & 0xFFFF) as u16;
        }
    }
}

fn time<F: FnMut()>(stream: &CudaStream, iters: usize, mut f: F) -> f32 {
    let start = CudaEvent::new().unwrap();
    let end = CudaEvent::new().unwrap();
    start.record(stream).unwrap();
    for _ in 0..iters {
        f();
    }
    end.record(stream).unwrap();
    end.synchronize().unwrap();
    end.elapsed_ms(&start).unwrap() / iters as f32
}

#[test]
#[ignore = "needs a GB10 GPU"]
fn kbench_conv_commit_slot_bitexact() {
    use bare_cuda::kernels::ConvCommitEntry;

    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let kernels = InklingKernels::load().unwrap();
    let stream = CudaStream::new().unwrap();
    let widths = [144usize, 864]; // 16-byte vectors in KV and hidden conv histories
    let mut table = DeviceBuffer::alloc_managed(widths.len() * size_of::<ConvCommitEntry>()).unwrap();
    let mut states = Vec::new();
    for (i, &vecs) in widths.iter().enumerate() {
        let words = vecs * 8;
        let mut saved = DeviceBuffer::alloc_managed(8 * words * 2).unwrap();
        fill_bf16_full(&mut saved, 8 * words, 17 + 2 * i as u32);
        let cache = DeviceBuffer::alloc_managed(words * 2).unwrap();
        unsafe {
            table.as_host_slice_mut::<ConvCommitEntry>()[i] = ConvCommitEntry {
                saved: saved.as_device_ptr(), cache: cache.as_device_ptr(), vecs: vecs as i32, pad: 0,
            };
        }
        states.push((saved, cache, words));
    }
    for slot in 0..8 {
        kernels.conv_commit_slot(&stream, table.as_device_ptr(), widths.len() as u32, slot as i32).unwrap();
        stream.synchronize().unwrap();
        for (saved, cache, words) in &states {
            unsafe {
                assert_eq!(cache.as_host_slice::<u16>(), &saved.as_host_slice::<u16>()[slot * words..(slot + 1) * words]);
            }
        }
    }
}

#[test]
#[ignore]
fn prefill_short_conv_matches_verify_tiles() {
    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let kernels = InklingKernels::load().unwrap();
    let stream = CudaStream::new().unwrap();
    let alloc = |elements| DeviceBuffer::alloc_managed(elements * 2).unwrap();
    let ptr = |buffer: &DeviceBuffer| buffer.as_device_ptr();
    let dim = 384usize; // includes a partial channel block
    let heads = 3usize;
    for rows in [9usize, 16, 257] {
        let mut x = alloc(rows * dim);
        let mut weights = alloc(4 * dim);
        let mut dynamic_weights = alloc(rows * heads * 4);
        let fill = |buf: &mut DeviceBuffer, n, seed| {
            fill_bf16_full(buf, n, seed);
            for bits in unsafe { buf.as_host_slice_mut::<u16>() } {
                // Preserve random signs/mantissas and use finite mixed exponents.
                *bits = (*bits & 0x807f) | ((120 + ((*bits >> 7) & 15)) << 7);
            }
        };
        fill(&mut x, rows * dim, 11);
        fill(&mut weights, 4 * dim, 21);
        fill(&mut dynamic_weights, rows * heads * 4, 31);
        let mut cache = alloc(3 * dim);
        let expected = alloc(rows * dim);
        let actual = alloc(rows * dim);
        let saved = alloc(8 * 3 * dim);
        for dynamic in [false, true] {
            fill(&mut cache, 3 * dim, 41);
            let run = |start: usize, n: usize, history, output: &DeviceBuffer| {
                let offset = (start * dim * 2) as u64;
                let input = ptr(&x) + offset;
                let out = ptr(output) + offset;
                if dynamic {
                    let dw = ptr(&dynamic_weights) + (start * heads * 4 * 2) as u64;
                    kernels.sconv_dynamic_batch(&stream, input, ptr(&weights), dw, history,
                        n as i32, dim as i32, 128, 1.0 / 3.0, out, ptr(&saved)).unwrap();
                } else {
                    kernels.sconv_static_batch(&stream, input, ptr(&weights), history,
                        n as i32, dim as i32, 5f32.powf(-0.5), out, ptr(&saved)).unwrap();
                }
            };
            for start in (0..rows).step_by(8) {
                let history = if start == 0 { ptr(&cache) } else { ptr(&x) + ((start - 3) * dim * 2) as u64 };
                run(start, (rows - start).min(8), history, &expected);
            }
            run(0, rows, ptr(&cache), &actual);
            stream.synchronize().unwrap();
            unsafe {
                assert_eq!(expected.as_host_slice::<u16>(), actual.as_host_slice::<u16>());
                let last = (rows - 1) % 8 * 3 * dim;
                assert_eq!(cache.as_host_slice::<u16>(), &saved.as_host_slice::<u16>()[last..last + 3 * dim]);
            }
        }
    }
}

#[test]
#[ignore]
fn kbench_seg_bitexact() {
    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let kernels = InklingKernels::load().unwrap();
    let stream = CudaStream::new().unwrap();

    let k = 2304usize;
    for n in [24usize, 64, 384, 1024, 3072] {
        let mut w = DeviceBuffer::alloc_managed(n * k * 2).unwrap();
        fill_bf16_full(&mut w, n * k, 101);
        let mut x = DeviceBuffer::alloc_managed(8 * k * 2).unwrap();
        fill_bf16_full(&mut x, 8 * k, 103);
        let out_a = DeviceBuffer::alloc_managed(8 * n * 2).unwrap();
        let out_b = DeviceBuffer::alloc_managed(8 * n * 2).unwrap();

        kernels
            .linear_bf16_batched(&stream, x.as_device_ptr(), w.as_device_ptr(), 8, k as i32, n as i32, out_a.as_device_ptr())
            .unwrap();
        let mut segs = GemmSegsDesc::default();
        segs.add(w.as_device_ptr(), out_b.as_device_ptr(), n as i32, 0);
        for v in [SegVariant::R2U2, SegVariant::R4U2, SegVariant::R1U4] {
            kernels
                .linear_seg_bf16(&stream, x.as_device_ptr(), 0, 0, k as i32, segs, v)
                .unwrap();
        }
        let out_f = DeviceBuffer::alloc_managed(8 * n * 4).unwrap();
        let out_g = DeviceBuffer::alloc_managed(8 * n * 4).unwrap();
        kernels
            .linear_f32_batched(&stream, x.as_device_ptr(), w.as_device_ptr(), 8, k as i32, n as i32, out_f.as_device_ptr())
            .unwrap();
        let mut segs2 = GemmSegsDesc::default();
        segs2.add(w.as_device_ptr(), out_g.as_device_ptr(), n as i32, 0);
        kernels
            .linear_seg_f32(&stream, x.as_device_ptr(), 0, 0, k as i32, segs2, SegVariant::R2U2)
            .unwrap();
        stream.synchronize().unwrap();

        unsafe {
            let a = out_a.as_host_slice::<u16>();
            let b = out_b.as_host_slice::<u16>();
            let f = out_f.as_host_slice::<f32>();
            let g = out_g.as_host_slice::<f32>();
            let mut bad_bf = 0usize;
            let mut bad_f = 0usize;
            let mut first: Option<(usize, u16, u16)> = None;
            for i in 0..8 * n {
                if a[i] != b[i] {
                    bad_bf += 1;
                    if first.is_none() {
                        first = Some((i, a[i], b[i]));
                    }
                }
                if f[i].to_bits() != g[i].to_bits() {
                    bad_f += 1;
                    if first.is_none() && bad_bf == 0 {
                        first = None;
                    }
                }
            }
            println!(
                "n={n:<5} bf16 mismatches={bad_bf}/{}/  f32 mismatches={bad_f}/{} first={first:?}",
                8 * n, 8 * n
            );
        }
    }
}

#[test]
#[ignore]
fn kbench_seg_fused_bitexact() {
    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let kernels = InklingKernels::load().unwrap();
    let stream = CudaStream::new().unwrap();

    let k = 2304usize;
    let specs: [(usize, usize); 8] = [
        (3072, 0),
        (384, 0),
        (3072, 0),
        (24, 0),
        (1024, 1),
        (1024, 2),
        (32, 1),
        (32, 2),
    ];
    let mut ws = Vec::new();
    let mut outs_a = Vec::new();
    let mut outs_b = Vec::new();
    for (i, &(n, _)) in specs.iter().enumerate() {
        let mut w = DeviceBuffer::alloc_managed(n * k * 2).unwrap();
        fill_bf16_full(&mut w, n * k, 301 + i as u32);
        ws.push(w);
        let oa = DeviceBuffer::alloc_managed(8 * n * 2).unwrap();
        outs_a.push(oa);
        let ob = DeviceBuffer::alloc_managed(8 * n * 2).unwrap();
        outs_b.push(ob);
    }
    let mut xq = DeviceBuffer::alloc_managed(8 * k * 2).unwrap();
    fill_bf16_full(&mut xq, 8 * k, 401);
    let mut xk = DeviceBuffer::alloc_managed(8 * k * 2).unwrap();
    fill_bf16_full(&mut xk, 8 * k, 403);
    let mut xv = DeviceBuffer::alloc_managed(8 * k * 2).unwrap();
    fill_bf16_full(&mut xv, 8 * k, 405);
    let xs = [xq.as_device_ptr(), xk.as_device_ptr(), xv.as_device_ptr()];

    // separate launches (ground truth)
    for (i, (n, xsel)) in specs.iter().enumerate() {
        kernels
            .linear_bf16_batched(&stream, xs[*xsel], ws[i].as_device_ptr(), 8, k as i32, *n as i32, outs_a[i].as_device_ptr())
            .unwrap();
    }
    // fused launch
    let mut segs = GemmSegsDesc::default();
    for (i, (n, xsel)) in specs.iter().enumerate() {
        segs.add(ws[i].as_device_ptr(), outs_b[i].as_device_ptr(), *n as i32, *xsel as i32);
    }
    // aliasing case: for local layers the engine passes the SAME buffer as x0/x1/x2
    let mut outs_c = Vec::new();
    for (n, _) in specs.iter() {
        let o = DeviceBuffer::alloc_managed(8 * n * 2).unwrap();
        outs_c.push(o);
    }
    let mut segs_alias = GemmSegsDesc::default();
    for (i, (n, xsel)) in specs.iter().enumerate() {
        segs_alias.add(ws[i].as_device_ptr(), outs_c[i].as_device_ptr(), *n as i32, *xsel as i32);
    }
    kernels
        .linear_seg_bf16(&stream, xs[0], xs[0], xs[0], k as i32, segs_alias, SegVariant::R2U2)
        .unwrap();
    stream.synchronize().unwrap();
    let mut alias_bad = 0usize;
    for (i, (n, _)) in specs.iter().enumerate() {
        unsafe {
            let a = outs_a[i].as_host_slice::<u16>();
            let c = outs_c[i].as_host_slice::<u16>();
            let bad = (0..8 * n).filter(|j| a[*j] != c[*j]).count();
            if bad > 0 {
                println!("ALIASED x0==x1==x2: segment {i} (n={n}): {bad}/{} mismatches", 8 * n);
            }
            alias_bad += bad;
        }
    }
    println!("aliased-x fused mismatches: {alias_bad}");

    kernels
        .linear_seg_bf16(&stream, xs[0], xs[1], xs[2], k as i32, segs, SegVariant::R2U2)
        .unwrap();
    stream.synchronize().unwrap();

    // determinism check: rerun the fused kernel 10x and diff against itself
    unsafe {
        let base: Vec<u16> = outs_b[0].as_host_slice::<u16>().to_vec();
        let mut variance = 0usize;
        for _ in 0..10 {
            kernels
                .linear_seg_bf16(&stream, xs[0], xs[1], xs[2], k as i32, segs, SegVariant::R2U2)
                .unwrap();
            stream.synchronize().unwrap();
            let cur = outs_b[0].as_host_slice::<u16>();
            variance += (0..base.len()).filter(|j| base[*j] != cur[*j]).count();
        }
        println!("fused rerun variance (segment 0): {variance}");
        assert_eq!(variance, 0, "fused kernel is nondeterministic");
    }

    let mut total_bad = 0usize;
    for (i, (n, _)) in specs.iter().enumerate() {
        unsafe {
            let a = outs_a[i].as_host_slice::<u16>();
            let b = outs_b[i].as_host_slice::<u16>();
            let bad = (0..8 * n).filter(|j| a[*j] != b[*j]).count();
            if bad > 0 {
                println!("segment {i} (n={n}): {bad}/{} mismatches", 8 * n);
            }
            total_bad += bad;
        }
    }
    println!("fused-vs-separate total mismatches: {total_bad}");
    assert_eq!(total_bad, 0, "fused multi-segment GEMM is not bit-exact");
}

#[test]
#[ignore]
fn kbench_m5_vs_m8() {
    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let kernels = InklingKernels::load().unwrap();
    let stream = CudaStream::new().unwrap();
    let k = 2304usize;
    let n = 3072usize;
    let mut w = DeviceBuffer::alloc_managed(n * k * 2).unwrap();
    fill_bf16_full(&mut w, n * k, 201);
    let mut x = DeviceBuffer::alloc_managed(8 * k * 2).unwrap();
    fill_bf16_full(&mut x, 8 * k, 203);
    let out5 = DeviceBuffer::alloc_managed(8 * n * 2).unwrap();
    let out8 = DeviceBuffer::alloc_managed(8 * n * 2).unwrap();
    kernels
        .linear_bf16_batched(&stream, x.as_device_ptr(), w.as_device_ptr(), 5, k as i32, n as i32, out5.as_device_ptr())
        .unwrap();
    kernels
        .linear_bf16_batched(&stream, x.as_device_ptr(), w.as_device_ptr(), 8, k as i32, n as i32, out8.as_device_ptr())
        .unwrap();
    stream.synchronize().unwrap();
    unsafe {
        let a = out5.as_host_slice::<u16>();
        let b = out8.as_host_slice::<u16>();
        let mut bad = 0usize;
        for t in 0..5 {
            for r in 0..n {
                if a[t * n + r] != b[t * n + r] {
                    bad += 1;
                }
            }
        }
        println!("m=5 vs m=8 baseline: {bad}/{} bf16 mismatches in rows 0..4", 5 * n);
    }
}

#[test]
#[ignore]
fn kbench_bw() {
    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let kernels = InklingKernels::load().unwrap();
    let stream = CudaStream::new().unwrap();

    let bytes = 926usize << 20;
    let mut w = DeviceBuffer::alloc_managed(bytes).unwrap();
    fill_bf16(&mut w, bytes / 2, 7);
    stream.synchronize().unwrap();
    let sink = DeviceBuffer::alloc_managed(4).unwrap();
    let dev_w = DeviceBuffer::alloc(bytes).unwrap();

    for blocks in [96u32, 192, 384, 768, 1536, 3072] {
        for unroll in [false, true] {
            let ms = time(&stream, 50, || {
                kernels
                    .bw_read(
                        &stream,
                        w.as_device_ptr(),
                        (bytes / 16) as i32,
                        sink.as_device_ptr(),
                        blocks,
                        unroll,
                    )
                    .unwrap();
            });
            stream.synchronize().unwrap();
            println!(
                "bw_read blocks={blocks:<5} unroll={unroll:<5} {ms:7.3} ms  {:6.1} GB/s",
                bytes as f64 / (ms as f64 * 1e6)
            );
        }
    }
    w.prefetch_to_device(&stream).unwrap();
    stream.synchronize().unwrap();
    for blocks in [192u32, 768, 3072] {
        let ms = time(&stream, 50, || {
            kernels
                .bw_read(
                    &stream,
                    dev_w.as_device_ptr(),
                    (bytes / 16) as i32,
                    sink.as_device_ptr(),
                    blocks,
                    true,
                )
                .unwrap();
        });
        stream.synchronize().unwrap();
        println!(
            "bw_read DEVICE blocks={blocks:<5} {ms:7.3} ms  {:6.1} GB/s",
            bytes as f64 / (ms as f64 * 1e6)
        );
    }
    for blocks in [192u32, 3072] {
        let ms = time(&stream, 50, || {
            kernels
                .bw_read(
                    &stream,
                    w.as_device_ptr(),
                    (bytes / 16) as i32,
                    sink.as_device_ptr(),
                    blocks,
                    true,
                )
                .unwrap();
        });
        stream.synchronize().unwrap();
        println!(
            "bw_read MANAGED+PREFETCH blocks={blocks:<5} {ms:7.3} ms  {:6.1} GB/s",
            bytes as f64 / (ms as f64 * 1e6)
        );
    }
}

#[test]
#[ignore]
fn kbench_linear() {
    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let kernels = InklingKernels::load().unwrap();
    let stream = CudaStream::new().unwrap();

    let k = 2304usize;
    let m = 8usize;

    // ---- single projection, n = 3072 (wq_du / gate_attn) -------------------
    let n = 3072usize;
    let mut w = DeviceBuffer::alloc_managed(n * k * 2).unwrap();
    fill_bf16(&mut w, n * k, 7);
    let mut x = DeviceBuffer::alloc_managed(m * k * 2).unwrap();
    fill_bf16(&mut x, m * k, 11);
    let out = DeviceBuffer::alloc_managed(m * n * 2).unwrap();

    let ms = time(&stream, 20, || {
        kernels
            .linear_bf16_batched(
                &stream,
                x.as_device_ptr(),
                w.as_device_ptr(),
                m as i32,
                k as i32,
                n as i32,
                out.as_device_ptr(),
            )
            .unwrap();
    });
    stream.synchronize().unwrap();
    println!(
        "base  bf16 n={n:<7} {ms:7.3} ms  {:6.1} GB/s",
        (n * k * 2) as f64 / (ms as f64 * 1e6)
    );

    for v in [SegVariant::R2U2, SegVariant::R4U2, SegVariant::R1U4] {
        let mut segs = GemmSegsDesc::default();
        segs.add(w.as_device_ptr(), out.as_device_ptr(), n as i32, 0);
        let ms = time(&stream, 20, || {
            kernels
                .linear_seg_bf16(
                    &stream,
                    x.as_device_ptr(),
                    0,
                    0,
                    k as i32,
                    segs,
                    v,
                )
                .unwrap();
        });
        stream.synchronize().unwrap();
        println!(
            "seg{v:?} n={n:<7} {ms:7.3} ms  {:6.1} GB/s",
            (n * k * 2) as f64 / (ms as f64 * 1e6)
        );
    }

    // ---- lm_head, n = 201024, f32 out --------------------------------------
    let n = 201024usize;
    let mut wh = DeviceBuffer::alloc_managed(n * k * 2).unwrap();
    fill_bf16(&mut wh, n * k, 13);
    let outh = DeviceBuffer::alloc_managed(m * n * 4).unwrap();
    let ms = time(&stream, 10, || {
        kernels
            .linear_f32_batched(
                &stream,
                x.as_device_ptr(),
                wh.as_device_ptr(),
                m as i32,
                k as i32,
                n as i32,
                outh.as_device_ptr(),
            )
            .unwrap();
    });
    stream.synchronize().unwrap();
    println!(
        "base  f32 n={n:<7} {ms:7.3} ms  {:6.1} GB/s",
        (n * k * 2) as f64 / (ms as f64 * 1e6)
    );
    for v in [SegVariant::R2U2, SegVariant::R4U2, SegVariant::R1U4] {
        let mut segs = GemmSegsDesc::default();
        segs.add(wh.as_device_ptr(), outh.as_device_ptr(), n as i32, 0);
        let ms = time(&stream, 10, || {
            kernels
                .linear_seg_f32(&stream, x.as_device_ptr(), 0, 0, k as i32, segs, v)
                .unwrap();
        });
        stream.synchronize().unwrap();
        println!(
            "seg{v:?} f32 n={n:<7} {ms:7.3} ms  {:6.1} GB/s",
            (n * k * 2) as f64 / (ms as f64 * 1e6)
        );
    }

    // ---- lm_head with device-resident weights ------------------------------
    let devw = DeviceBuffer::alloc(n * k * 2).unwrap();
    let mut segs = GemmSegsDesc::default();
    segs.add(devw.as_device_ptr(), outh.as_device_ptr(), n as i32, 0);
    let ms = time(&stream, 10, || {
        kernels
            .linear_seg_f32(&stream, x.as_device_ptr(), 0, 0, k as i32, segs, SegVariant::R2U2)
            .unwrap();
    });
    stream.synchronize().unwrap();
    println!(
        "segR2U2 f32 n={n:<7} DEVICE {ms:7.3} ms  {:6.1} GB/s",
        (n * k * 2) as f64 / (ms as f64 * 1e6)
    );
    let ms = time(&stream, 10, || {
        kernels
            .linear_f32_batched(
                &stream,
                x.as_device_ptr(),
                devw.as_device_ptr(),
                m as i32,
                k as i32,
                n as i32,
                outh.as_device_ptr(),
            )
            .unwrap();
    });
    stream.synchronize().unwrap();
    println!(
        "base   f32 n={n:<7} DEVICE {ms:7.3} ms  {:6.1} GB/s",
        (n * k * 2) as f64 / (ms as f64 * 1e6)
    );

    // ---- full per-layer fusion (all k=2304 projections of one layer) -------
    let specs: [(usize, usize); 8] = [
        (3072, 0),
        (384, 0),
        (3072, 0),
        (24, 0),
        (1024, 1),
        (1024, 2),
        (64, 1),
        (64, 2),
    ];
    let mut ws = Vec::new();
    let mut outs = Vec::new();
    for (i, (nn, _)) in specs.iter().enumerate() {
        let mut b = DeviceBuffer::alloc_managed(nn * k * 2).unwrap();
        fill_bf16(&mut b, nn * k, 17 + i as u32);
        ws.push(b);
        let o = DeviceBuffer::alloc_managed(m * nn * 2).unwrap();
        outs.push(o);
    }
    let mut xk = DeviceBuffer::alloc_managed(m * k * 2).unwrap();
    fill_bf16(&mut xk, m * k, 23);
    let mut xv = DeviceBuffer::alloc_managed(m * k * 2).unwrap();
    fill_bf16(&mut xv, m * k, 29);

    let xs = [x.as_device_ptr(), xk.as_device_ptr(), xv.as_device_ptr()];
    let total: usize = specs.iter().map(|(nn, _)| nn).sum();
    println!("fused layer total rows = {total}");
    for v in [SegVariant::R2U2, SegVariant::R4U2, SegVariant::R1U4] {
        let mut segs = GemmSegsDesc::default();
        for (i, (nn, xsel)) in specs.iter().enumerate() {
            segs.add(ws[i].as_device_ptr(), outs[i].as_device_ptr(), *nn as i32, *xsel as i32);
        }
        let ms = time(&stream, 20, || {
            kernels
                .linear_seg_bf16(&stream, xs[0], xs[1], xs[2], k as i32, segs, v)
                .unwrap();
        });
        stream.synchronize().unwrap();
        println!(
            "seg{v:?} layer      {ms:7.3} ms  {:6.1} GB/s",
            (total * k * 2) as f64 / (ms as f64 * 1e6)
        );
    }
    // baseline: 8 separate launches
    let ms = time(&stream, 20, || {
        for (i, (nn, xsel)) in specs.iter().enumerate() {
            kernels
                .linear_bf16_batched(
                    &stream,
                    xs[*xsel],
                    ws[i].as_device_ptr(),
                    m as i32,
                    k as i32,
                    *nn as i32,
                    outs[i].as_device_ptr(),
                )
                .unwrap();
        }
    });
    stream.synchronize().unwrap();
    println!(
        "base  layer   8x {ms:7.3} ms  {:6.1} GB/s",
        (total * k * 2) as f64 / (ms as f64 * 1e6)
    );

    // ---- attn_res ----------------------------------------------------------
    let hidden = 2304usize;
    let srcs = 9usize;
    let mut src_bufs = Vec::new();
    for i in 0..srcs {
        let mut b = DeviceBuffer::alloc_managed(m * hidden * 2).unwrap();
        fill_bf16(&mut b, m * hidden, 31 + i as u32);
        src_bufs.push(b);
    }
    let mut q = DeviceBuffer::alloc_managed(hidden * 4).unwrap();
    unsafe {
        let s = q.as_host_slice_mut::<f32>();
        for (i, v) in s.iter_mut().enumerate() {
            *v = ((i % 17) as f32 - 8.0) * 0.01;
        }
    }
    let aout = DeviceBuffer::alloc_managed(3 * m * hidden * 4).unwrap();
    let mut sources = AttnResSources { ptrs: [0; GEMM_MAX_SEGS * 2] };
    for (ptr, buf) in sources.ptrs.iter_mut().zip(&src_bufs).take(srcs) {
        *ptr = buf.as_device_ptr();
    }
    let ms = time(&stream, 20, || {
        kernels
            .attn_res_batch(
                &stream,
                sources,
                srcs as i32,
                0,
                q.as_device_ptr(),
                1,
                m as i32,
                hidden as i32,
                1,
                1e-6,
                aout.as_device_ptr(),
            )
            .unwrap();
    });
    stream.synchronize().unwrap();
    println!(
        "attn_res 9srcs  {ms:7.3} ms  {:6.1} GB/s",
        (srcs * m * hidden * 2) as f64 / (ms as f64 * 1e6)
    );
}

/// Batched prefill: one M > 8 launch of the token-tiled warp GEMM must match running the
/// same tokens as separate M <= 8 launches bit for bit (both BF16 and F32 outputs), and
/// the generic (M < 4) path must match the fast 2-row path.
#[test]
#[ignore]
fn kbench_linear_tiled_bitexact() {
    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let kernels = InklingKernels::load().unwrap();
    let stream = CudaStream::new().unwrap();
    let (k, n, m) = (2304usize, 1030usize, 37usize);
    let mut w = DeviceBuffer::alloc_managed(n * k * 2).unwrap();
    fill_bf16_full(&mut w, n * k, 301);
    let mut x = DeviceBuffer::alloc_managed(m * k * 2).unwrap();
    fill_bf16(&mut x, m * k, 303);
    let big_bf = DeviceBuffer::alloc_managed(m * n * 2).unwrap();
    let ref_bf = DeviceBuffer::alloc_managed(m * n * 2).unwrap();
    let big_f = DeviceBuffer::alloc_managed(m * n * 4).unwrap();
    let ref_f = DeviceBuffer::alloc_managed(m * n * 4).unwrap();
    let (xp, wp) = (x.as_device_ptr(), w.as_device_ptr());
    kernels.linear_bf16_batched(&stream, xp, wp, m as i32, k as i32, n as i32, big_bf.as_device_ptr()).unwrap();
    kernels.linear_f32_batched(&stream, xp, wp, m as i32, k as i32, n as i32, big_f.as_device_ptr()).unwrap();
    // Reference: slices of 8 tokens, then the 5-token tail split as 3 + 2 (generic path).
    let mut t0 = 0usize;
    for len in [8usize, 8, 8, 8, 3, 2] {
        let xo = xp + (t0 * k * 2) as u64;
        kernels
            .linear_bf16_batched(&stream, xo, wp, len as i32, k as i32, n as i32, ref_bf.as_device_ptr() + (t0 * n * 2) as u64)
            .unwrap();
        kernels
            .linear_f32_batched(&stream, xo, wp, len as i32, k as i32, n as i32, ref_f.as_device_ptr() + (t0 * n * 4) as u64)
            .unwrap();
        t0 += len;
    }
    assert_eq!(t0, m);
    stream.synchronize().unwrap();
    unsafe {
        assert_eq!(big_bf.as_host_slice::<u16>()[..m * n], ref_bf.as_host_slice::<u16>()[..m * n]);
        let a = &big_f.as_host_slice::<f32>()[..m * n];
        let b = &ref_f.as_host_slice::<f32>()[..m * n];
        assert!(a.iter().zip(b).all(|(p, q)| p.to_bits() == q.to_bits()));
    }
}

fn rel_err(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut num, mut den, mut worst) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let d = (x as f64 - y as f64).abs();
        num += d * d;
        den += (y as f64) * (y as f64);
        worst = worst.max(d / (y.abs() as f64 + 1e-3));
    }
    ((num / den.max(1e-30)).sqrt(), worst)
}

/// Tensor-core prefill GEMM vs the exact CUDA-core kernel on random data.
#[test]
#[ignore]
fn kbench_linear_mma_prefill_accuracy() {
    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let kernels = InklingKernels::load().unwrap();
    let stream = CudaStream::new().unwrap();
    for (m, k, n) in [(200usize, 2304usize, 1030usize), (256, 3072, 2304), (64, 4608, 64), (100, 2304, 24)] {
        let mut w = DeviceBuffer::alloc_managed(n * k * 2).unwrap();
        fill_bf16(&mut w, n * k, 401);
        let mut x = DeviceBuffer::alloc_managed(m * k * 2).unwrap();
        fill_bf16(&mut x, m * k, 403);
        let exact = DeviceBuffer::alloc_managed(m * n * 4).unwrap();
        let mma = DeviceBuffer::alloc_managed(m * n * 4).unwrap();
        kernels.set_mma_prefill(false);
        kernels.linear_f32_batched(&stream, x.as_device_ptr(), w.as_device_ptr(), m as i32, k as i32, n as i32, exact.as_device_ptr()).unwrap();
        kernels.set_mma_prefill(true);
        kernels.linear_f32_batched(&stream, x.as_device_ptr(), w.as_device_ptr(), m as i32, k as i32, n as i32, mma.as_device_ptr()).unwrap();
        stream.synchronize().unwrap();
        let (rms, worst) = unsafe { rel_err(&mma.as_host_slice::<f32>()[..m * n], &exact.as_host_slice::<f32>()[..m * n]) };
        println!("mma gemm m={m} k={k} n={n}: rel rms err={rms:.2e} worst={worst:.2e}");
        assert!(rms < 1e-4, "m={m} k={k} n={n}: rel rms err {rms}");
    }
}

/// Tensor-core NVFP4 MoE prefill (group + W13 + W2 + reduce) vs the exact CUDA-core path
/// on synthetic weights and routing.
#[test]
#[ignore]
fn kbench_moe_mma_prefill_accuracy() {
    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let k = InklingKernels::load().unwrap();
    let s = CudaStream::new().unwrap();
    let (e_n, hidden, inter, m) = (16usize, 256usize, 128usize, 100usize);
    let rows13 = 2 * inter;
    let mut rng = 12345u32;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        rng
    };
    let mk_bytes = |n: usize, f: &mut dyn FnMut() -> u8| {
        let mut b = DeviceBuffer::alloc_managed(n.max(16)).unwrap();
        unsafe {
            for v in b.as_host_slice_mut::<u8>()[..n].iter_mut() {
                *v = f();
            }
        }
        b
    };
    let w13 = mk_bytes(e_n * rows13 * hidden / 2, &mut || (next() & 0xFF) as u8);
    let s13 = mk_bytes(e_n * rows13 * hidden / 16, &mut || 0x30 + (next() % 16) as u8);
    let w2 = mk_bytes(e_n * hidden * inter / 2, &mut || (next() & 0xFF) as u8);
    let s2 = mk_bytes(e_n * hidden * inter / 16, &mut || 0x30 + (next() % 16) as u8);
    let mut amax13 = DeviceBuffer::alloc_managed(e_n * 4).unwrap();
    let mut amax2 = DeviceBuffer::alloc_managed(e_n * 4).unwrap();
    let mut denom = DeviceBuffer::alloc_managed(16).unwrap();
    let mut x = DeviceBuffer::alloc_managed(m * hidden * 2).unwrap();
    fill_bf16(&mut x, m * hidden, 77);
    let mut ids = DeviceBuffer::alloc_managed(m * 8 * 4).unwrap();
    let mut wts = DeviceBuffer::alloc_managed(m * 8 * 4).unwrap();
    unsafe {
        for (i, v) in amax13.as_host_slice_mut::<f32>()[..e_n].iter_mut().enumerate() {
            *v = 1.0 + 0.1 * i as f32;
        }
        for (i, v) in amax2.as_host_slice_mut::<f32>()[..e_n].iter_mut().enumerate() {
            *v = 2.0 - 0.05 * i as f32;
        }
        denom.as_host_slice_mut::<f32>()[0] = 448.0 * 6.0;
        let idv = ids.as_host_slice_mut::<i32>();
        let wv = wts.as_host_slice_mut::<f32>();
        for t in 0..m {
            let mut picked = Vec::new();
            while picked.len() < 8 {
                let e = (next() % e_n as u32) as i32;
                if !picked.contains(&e) {
                    picked.push(e);
                }
            }
            for j in 0..8 {
                idv[t * 8 + j] = picked[j];
                wv[t * 8 + j] = 0.05 + (next() % 100) as f32 / 400.0;
            }
        }
    }
    let alloc = |n: usize| DeviceBuffer::alloc_managed(n.max(16)).unwrap();
    let (act_a, act_b) = (alloc(m * 8 * inter * 2), alloc(m * 8 * inter * 2));
    let (part_a, part_b) = (alloc(m * 8 * hidden * 4), alloc(m * 8 * hidden * 4));
    let (out_a, out_b) = (alloc(m * hidden * 2), alloc(m * hidden * 2));
    let max_groups = e_n + m;
    let (ue, cnt, slots, ng) = (alloc(max_groups * 4), alloc(max_groups * 4), alloc(max_groups * 8 * 4), alloc(4));
    let max_work = InklingKernels::moe_mma_max_work(e_n, m);
    let (sorted, work, nw) = (alloc(m * 8 * 4), alloc(max_work * 16), alloc(4));
    let perm = alloc(m * 8 * 4);
    let d = |b: &DeviceBuffer| b.as_device_ptr();

    // Exact reference.
    k.moe_group_experts_prefill(&s, d(&ids), m as i32, e_n as i32, d(&ue), d(&cnt), d(&slots), d(&ng)).unwrap();
    k.moe_nvfp4_w13_grouped(&s, max_groups as u32, true, d(&x), d(&w13), d(&s13), d(&amax13), d(&denom), d(&ue), d(&cnt), d(&slots), d(&ng), d(&wts), hidden as i32, inter as i32, 0.0, 0.0, d(&act_a)).unwrap();
    k.moe_nvfp4_w2_grouped(&s, max_groups as u32, true, d(&act_a), d(&w2), d(&s2), d(&amax2), d(&denom), d(&ue), d(&cnt), d(&slots), d(&ng), hidden as i32, inter as i32, d(&part_a)).unwrap();
    k.moe_w2_reduce(&s, d(&part_a), d(&perm), m as i32, hidden as i32, d(&out_a)).unwrap();
    // Tensor-core path.
    k.moe_group_experts_mma(&s, d(&ids), m as i32, e_n as i32, d(&sorted), d(&work), d(&nw)).unwrap();
    k.moe_w13_mma(&s, false, max_work as u32, d(&x), d(&w13), d(&s13), d(&amax13), d(&denom), d(&sorted), d(&work), d(&nw), d(&wts), hidden as i32, inter as i32, 0.0, 0.0, d(&act_b)).unwrap();
    k.moe_w2_mma(&s, false, max_work as u32, d(&act_b), d(&w2), d(&s2), d(&amax2), d(&denom), d(&sorted), d(&work), d(&nw), hidden as i32, inter as i32, d(&part_b)).unwrap();
    k.moe_w2_reduce(&s, d(&part_b), d(&perm), m as i32, hidden as i32, d(&out_b)).unwrap();
    s.synchronize().unwrap();

    let to_f32 = |b: &DeviceBuffer, n: usize| -> Vec<f32> {
        unsafe { b.as_host_slice::<u16>()[..n].iter().map(|&v| f32::from_bits((v as u32) << 16)).collect() }
    };
    let (aa, ab) = (to_f32(&act_a, m * 8 * inter), to_f32(&act_b, m * 8 * inter));
    let (pa, pb) = unsafe { (&part_a.as_host_slice::<f32>()[..m * 8 * hidden], &part_b.as_host_slice::<f32>()[..m * 8 * hidden]) };
    let (oa, ob) = (to_f32(&out_a, m * hidden), to_f32(&out_b, m * hidden));
    let (r_act, _) = rel_err(&ab, &aa);
    let (r_part, _) = rel_err(pb, pa);
    let (r_out, _) = rel_err(&ob, &oa);
    println!("moe mma: num_work={} act rel rms={r_act:.2e} w2-part rel rms={r_part:.2e} out rel rms={r_out:.2e}", unsafe { nw.as_host_slice::<i32>()[0] });
    assert!(r_act < 1e-2 && r_part < 1e-2 && r_out < 1e-2);
}

/// Tensor-core prefill attention with the relative-position bias computed in-kernel
/// (`attention_prefill_mma_relproj`) vs `rel_logits_proj_batch` + the precomputed-bias
/// kernel, at Inkling shapes (24 / 8 heads, head_dim 128, d_rel 16, rel_extent 1024):
/// sliding-window and global layers, first chunk and a later one wrapping the ring.
#[test]
#[ignore]
fn kbench_attention_relproj_prefill_accuracy() {
    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let k = InklingKernels::load().unwrap();
    let s = CudaStream::new().unwrap();
    let (heads, kv_heads, rel) = (24usize, 8usize, 1024usize);
    for (m, base, window) in [(200usize, 0i32, 1024i32), (300, 1500, 1024), (257, 0, -1), (130, 2100, -1)] {
        let kv_cap = if window > 0 { window as usize + 1023 } else { base as usize + m + 8 };
        let kv_dim = kv_heads * 128;
        let mut q = DeviceBuffer::alloc_managed(m * heads * 128 * 2).unwrap();
        fill_bf16(&mut q, m * heads * 128, 11);
        let mut kc = DeviceBuffer::alloc_managed(kv_cap * kv_dim * 2).unwrap();
        fill_bf16(&mut kc, kv_cap * kv_dim, 13);
        let mut vc = DeviceBuffer::alloc_managed(kv_cap * kv_dim * 2).unwrap();
        fill_bf16(&mut vc, kv_cap * kv_dim, 17);
        let mut r = DeviceBuffer::alloc_managed(m * heads * 16 * 2).unwrap();
        fill_bf16(&mut r, m * heads * 16, 19);
        let mut proj = DeviceBuffer::alloc_managed(16 * rel * 2).unwrap();
        fill_bf16(&mut proj, 16 * rel, 23);
        let mut pos = DeviceBuffer::alloc_managed(16).unwrap();
        unsafe { pos.as_host_slice_mut::<i32>()[0] = base };
        let bias = DeviceBuffer::alloc_managed(m * heads * rel * 2).unwrap();
        let alloc = |n: usize| DeviceBuffer::alloc_managed(n).unwrap();
        let (out_a, out_b) = (alloc(m * heads * 128 * 4), alloc(m * heads * 128 * 4));
        let (lse_a, lse_b) = (alloc(m * heads * 4), alloc(m * heads * 4));
        let d = |b: &DeviceBuffer| b.as_device_ptr();
        let scale = (128f32).powf(-0.5);
        k.rel_logits_proj_batch(&s, d(&r), d(&proj), m as i32, heads as i32, 16, rel as i32, d(&bias)).unwrap();
        k.attention_prefill_mma(&s, m as i32, d(&q), d(&kc), d(&vc), d(&bias), d(&pos), heads as i32, kv_heads as i32,
            rel as i32, window, kv_cap as i32, scale, d(&out_a), d(&lse_a)).unwrap();
        k.attention_prefill_mma_relproj(&s, m as i32, d(&q), d(&kc), d(&vc), d(&r), d(&proj), d(&pos), heads as i32,
            kv_heads as i32, rel as i32, window, kv_cap as i32, scale, d(&out_b), d(&lse_b)).unwrap();
        let n = m * heads * 128;
        let (mut gate, mut sinks) = (alloc(n * 2), alloc(m * heads * 2));
        fill_bf16(&mut gate, n, 29);
        fill_bf16(&mut sinks, m * heads, 31);
        let (expected, fused) = (alloc(n * 2), alloc(n * 2));
        k.gate_sink_batch(&s, d(&out_b), d(&gate), d(&lse_b), d(&sinks), m as i32,
            heads as i32, 128, d(&expected)).unwrap();
        k.attention_prefill_mma_relproj_gate(&s, m as i32, d(&q), d(&kc), d(&vc), d(&r), d(&proj), d(&pos),
            heads as i32, kv_heads as i32, rel as i32, window, kv_cap as i32, scale, d(&gate), d(&sinks), d(&fused)).unwrap();
        s.synchronize().unwrap();
        let mismatches = unsafe {
            expected.as_host_slice::<u16>()[..n].iter().zip(&fused.as_host_slice::<u16>()[..n])
                .filter(|(a, b)| a != b).count()
        };
        assert_eq!(mismatches, 0, "gated output: m={m} base={base} window={window}");
        let (oa, ob) = unsafe { (&out_a.as_host_slice::<f32>()[..m * heads * 128], &out_b.as_host_slice::<f32>()[..m * heads * 128]) };
        let (la, lb) = unsafe { (&lse_a.as_host_slice::<f32>()[..m * heads], &lse_b.as_host_slice::<f32>()[..m * heads]) };
        let (r_out, _) = rel_err(ob, oa);
        let max_lse = la.iter().zip(lb).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let iters = 20;
        let t_ref = time(&s, iters, || {
            k.rel_logits_proj_batch(&s, d(&r), d(&proj), m as i32, heads as i32, 16, rel as i32, d(&bias)).unwrap();
            k.attention_prefill_mma(&s, m as i32, d(&q), d(&kc), d(&vc), d(&bias), d(&pos), heads as i32, kv_heads as i32,
                rel as i32, window, kv_cap as i32, scale, d(&out_a), d(&lse_a)).unwrap();
        });
        let t_new = time(&s, iters, || {
            k.attention_prefill_mma_relproj(&s, m as i32, d(&q), d(&kc), d(&vc), d(&r), d(&proj), d(&pos), heads as i32,
                kv_heads as i32, rel as i32, window, kv_cap as i32, scale, d(&out_b), d(&lse_b)).unwrap();
        });
        println!("attn relproj m={m} base={base} window={window}: out rel rms={r_out:.2e} max |dlse|={max_lse:.2e} | \
                  proj+attn {t_ref:.3} ms -> fused {t_new:.3} ms");
        assert!(r_out < 1e-4 && max_lse < 1e-3, "m={m} base={base} window={window}: rel {r_out} lse {max_lse}");
    }
}

/// Prefill-only glue kernels (`attn_res_prefill_f32`, `controller_mix_apply_prefill_f32`,
/// selected for M > 8 on the tensor-core path) vs the CUDA-core batch kernels, at Inkling
/// shapes (hidden 2304, controller rank 64).
#[test]
#[ignore]
fn kbench_prefill_glue_accuracy() {
    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let k = InklingKernels::load().unwrap();
    let s = CudaStream::new().unwrap();
    let (m, h, rank) = (1024usize, 2304usize, 64usize);
    let alloc = |n: usize| DeviceBuffer::alloc_managed(n).unwrap();
    let d = |b: &DeviceBuffer| b.as_device_ptr();

    // attn_res: n_sources in {2, 7, 13}, n_queries in {1, 3}, with / without the partial addend.
    let mut srcs = Vec::new();
    for i in 0..13 {
        let mut b = alloc(m * h * 2);
        fill_bf16(&mut b, m * h, 100 + i);
        srcs.push(b);
    }
    let mut partial = alloc(m * h * 2);
    fill_bf16(&mut partial, m * h, 7);
    let mut queries = alloc(3 * h * 4);
    unsafe {
        let mut x = 99u32;
        for v in queries.as_host_slice_mut::<f32>()[..3 * h].iter_mut() {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *v = ((x & 0xFFFF) as f32 / 65536.0 - 0.5) * 0.05;
        }
    }
    let (out_a, out_b) = (alloc(3 * m * h * 4), alloc(3 * m * h * 4));
    for (ns, nq, add, norm) in [(2usize, 1usize, false, 1), (7, 3, true, 1), (13, 3, true, 0)] {
        let mut src = AttnResSources { ptrs: [0; 16] };
        for (ptr, buf) in src.ptrs.iter_mut().zip(&srcs).take(ns) {
            *ptr = d(buf);
        }
        let pa = if add { d(&partial) } else { 0 };
        let run = |out: &DeviceBuffer| {
            k.attn_res_batch(&s, src, ns as i32, pa, d(&queries), nq as i32, m as i32, h as i32, norm, 1e-6, d(out)).unwrap()
        };
        k.set_mma_prefill(false);
        run(&out_a);
        let t_old = time(&s, 10, || run(&out_a));
        k.set_mma_prefill(true);
        run(&out_b);
        let t_new = time(&s, 10, || run(&out_b));
        s.synchronize().unwrap();
        let (a, b) = unsafe { (&out_a.as_host_slice::<f32>()[..nq * m * h], &out_b.as_host_slice::<f32>()[..nq * m * h]) };
        let (rms, _) = rel_err(b, a);
        println!("attn_res m={m} sources={ns} queries={nq} add={add}: rel rms={rms:.2e} | {t_old:.3} -> {t_new:.3} ms");
        assert!(rms < 1e-5, "attn_res sources={ns}: {rms}");
    }

    // controller_mix_apply: dest as f32 and as bf16.
    let mut latent = alloc(m * rank * 2);
    fill_bf16(&mut latent, m * rank, 31);
    let mut gain = alloc(h * rank * 2);
    let mut forget = alloc(h * rank * 2);
    fill_bf16(&mut gain, h * rank, 37);
    fill_bf16(&mut forget, h * rank, 41);
    unsafe {
        // Center the weights around zero so tanh stays in its sensitive range.
        for b in [&mut gain, &mut forget, &mut latent] {
            for v in b.as_host_slice_mut::<u16>().iter_mut() {
                let f = f32::from_bits((*v as u32) << 16) - 1.5;
                *v = (f.to_bits() >> 16) as u16;
            }
        }
    }
    let mut dest_bf = alloc(m * h * 2);
    fill_bf16(&mut dest_bf, m * h, 43);
    let (msg, dest_f) = (alloc(m * h * 4), alloc(m * h * 4));
    unsafe {
        let (mv, dv) = (msg.as_host_slice::<f32>().as_ptr() as *mut f32, dest_f.as_host_slice::<f32>().as_ptr() as *mut f32);
        for i in 0..m * h {
            *mv.add(i) = ((i * 7919 % 1000) as f32 / 1000.0) - 0.5;
            *dv.add(i) = ((i * 104729 % 1000) as f32 / 500.0) - 1.0;
        }
    }
    let (ca, cb) = (alloc(m * h * 4), alloc(m * h * 4));
    for use_f32 in [true, false] {
        let (db, df) = if use_f32 { (0, d(&dest_f)) } else { (d(&dest_bf), 0) };
        let run = |out: &DeviceBuffer| {
            k.controller_mix_apply_batch(&s, db, df, d(&msg), d(&latent), d(&gain), d(&forget), m as i32, h as i32, rank as i32, d(out)).unwrap()
        };
        k.set_mma_prefill(false);
        run(&ca);
        let t_old = time(&s, 10, || run(&ca));
        k.set_mma_prefill(true);
        run(&cb);
        let t_new = time(&s, 10, || run(&cb));
        s.synchronize().unwrap();
        let (a, b) = unsafe { (&ca.as_host_slice::<f32>()[..m * h], &cb.as_host_slice::<f32>()[..m * h]) };
        let (rms, _) = rel_err(b, a);
        println!("controller_mix_apply m={m} dest_f32={use_f32}: rel rms={rms:.2e} | {t_old:.3} -> {t_new:.3} ms");
        assert!(rms < 1e-4, "controller_mix_apply: {rms}");
    }
}

/// Verify-batch (M = 1..8) v2 kernels against the v1 kernels they replace, bit for bit:
/// persistent grouped MoE (NVFP4 / MXFP8, W13 / W2) at Inkling (2304 / 1152) and
/// Qwen3-MoE (2048 / 768) shapes, and the fused attn_res + RMSNorm vs `attn_res_batch`
/// followed by `rms_norm_f32_to_bf16`. Any differing bit would break K-invariance or the
/// 929d64b output hashes.
#[test]
#[ignore]
fn kbench_verify_v2_bitexact() {
    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let k = InklingKernels::load().unwrap();
    let s = CudaStream::new().unwrap();
    let alloc = |n: usize| DeviceBuffer::alloc_managed(n.max(16)).unwrap();
    let d = |b: &DeviceBuffer| b.as_device_ptr();
    let mut rng = 0x9E3779B9u32;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        rng
    };
    let bits_eq = |a: &DeviceBuffer, b: &DeviceBuffer, n: usize| -> usize {
        unsafe {
            let (x, y) = (&a.as_host_slice::<u8>()[..n], &b.as_host_slice::<u8>()[..n]);
            x.iter().zip(y).filter(|(p, q)| p != q).count()
        }
    };
    let poison = |b: &mut DeviceBuffer, n: usize| unsafe {
        for v in b.as_host_slice_mut::<u8>()[..n].iter_mut() {
            *v = 0xA5;
        }
    };

    // ---- grouped MoE ----
    let e_n = 24usize;
    for (hidden, inter) in [(2304usize, 1152usize), (2048, 768)] {
        let mut fill = |n: usize, f: &mut dyn FnMut(u32) -> u8| {
            let mut b = alloc(n);
            unsafe {
                for v in b.as_host_slice_mut::<u8>()[..n].iter_mut() {
                    *v = f(next());
                }
            }
            b
        };
        let nv13 = fill(e_n * 2 * inter * hidden / 2, &mut |r| r as u8);
        let nv13s = fill(e_n * 2 * inter * hidden / 16, &mut |r| 0x30 + (r % 16) as u8);
        let nv2 = fill(e_n * hidden * inter / 2, &mut |r| r as u8);
        let nv2s = fill(e_n * hidden * inter / 16, &mut |r| 0x30 + (r % 16) as u8);
        // e4m3 weights without NaN codes; ue8m0 scales around 2^-5.
        let mx13 = fill(e_n * 2 * inter * hidden, &mut |r| if r & 0x7F == 0x7F { 0x7E } else { r as u8 });
        let mx13s = fill(e_n * 2 * inter * hidden / 32, &mut |r| 120 + (r % 6) as u8);
        let mx2 = fill(e_n * hidden * inter, &mut |r| if r & 0x7F == 0x7F { 0x7E } else { r as u8 });
        let mx2s = fill(e_n * hidden * inter / 32, &mut |r| 120 + (r % 6) as u8);
        let mut amax = alloc(e_n * 4);
        let mut denom = alloc(16);
        unsafe {
            for (i, v) in amax.as_host_slice_mut::<f32>()[..e_n].iter_mut().enumerate() {
                *v = 1.0 + 0.07 * i as f32;
            }
            denom.as_host_slice_mut::<f32>()[0] = 448.0 * 6.0;
        }
        let mut x = alloc(8 * hidden * 2);
        fill_bf16_full(&mut x, 8 * hidden, 5);
        unsafe {
            // Keep activations finite and O(1) (fill_bf16_full also yields inf / NaN).
            for v in x.as_host_slice_mut::<u16>()[..8 * hidden].iter_mut() {
                *v = (*v & 0x807F) | 0x3F00;
            }
        }
        let mut act_in = alloc(64 * inter * 2);
        fill_bf16(&mut act_in, 64 * inter, 9);
        for m in 1..=8usize {
            let (ids, wts) = (alloc(m * 8 * 4), alloc(m * 8 * 4));
            unsafe {
                let (iv, wv) = (ids.as_host_slice::<i32>().as_ptr() as *mut i32, wts.as_host_slice::<f32>().as_ptr() as *mut f32);
                for t in 0..m {
                    let mut picked: Vec<i32> = Vec::new();
                    while picked.len() < 8 {
                        // Skewed: tokens of one verify block share hot experts.
                        let r = next();
                        let e = if r % 3 == 0 { (r >> 8) % 4 } else { (r >> 8) % e_n as u32 } as i32;
                        if !picked.contains(&e) {
                            picked.push(e);
                        }
                    }
                    for (j, &e) in picked.iter().enumerate() {
                        *iv.add(t * 8 + j) = e;
                        *wv.add(t * 8 + j) = 0.05 + (next() % 100) as f32 / 400.0;
                    }
                }
            }
            let (ue, cnt, slots, ng, perm) = (alloc(64 * 4), alloc(64 * 4), alloc(64 * 8 * 4), alloc(4), alloc(m * 8 * 4));
            k.moe_group_experts(&s, d(&ids), m as i32, d(&ue), d(&cnt), d(&slots), d(&ng), d(&perm), 0).unwrap();
            let n_act = m * 8 * inter * 2;
            let n_part = m * 8 * hidden * 4;
            let (mut a1, mut a2, mut p1, mut p2) = (alloc(n_act), alloc(n_act), alloc(n_part), alloc(n_part));
            for (fmt, (w13, s13, w2, s2)) in [("nvfp4", (&nv13, &nv13s, &nv2, &nv2s)), ("mxfp8", (&mx13, &mx13s, &mx2, &mx2s))] {
                for b in [&mut a1, &mut a2] {
                    poison(b, n_act);
                }
                for b in [&mut p1, &mut p2] {
                    poison(b, n_part);
                }
                let grouped = |v2, staged, act: &DeviceBuffer, part: &DeviceBuffer| {
                    k.set_verify_v2(v2);
                    if fmt == "nvfp4" {
                        k.moe_nvfp4_w13_grouped(&s, 64, staged, d(&x), d(w13), d(s13), d(&amax), d(&denom), d(&ue), d(&cnt), d(&slots), d(&ng), d(&wts), hidden as i32, inter as i32, 4.0, 25.0, d(act)).unwrap();
                        k.moe_nvfp4_w2_grouped(&s, 64, staged, d(&act_in), d(w2), d(s2), d(&amax), d(&denom), d(&ue), d(&cnt), d(&slots), d(&ng), hidden as i32, inter as i32, d(part)).unwrap();
                    } else {
                        k.moe_mxfp8_w13_grouped(&s, 64, d(&x), d(w13), d(s13), d(&ue), d(&cnt), d(&slots), d(&ng), d(&wts), hidden as i32, inter as i32, 4.0, 25.0, d(act)).unwrap();
                        k.moe_mxfp8_w2_grouped(&s, 64, d(&act_in), d(w2), d(s2), d(&ue), d(&cnt), d(&slots), d(&ng), hidden as i32, inter as i32, d(part)).unwrap();
                    }
                };
                grouped(false, false, &a1, &p1);
                grouped(true, false, &a2, &p2);
                s.synchronize().unwrap();
                let nu = unsafe { ng.as_host_slice::<i32>()[0] };
                let (da, dp) = (bits_eq(&a1, &a2, n_act), bits_eq(&p1, &p2, n_part));
                println!("moe {fmt} hidden={hidden} inter={inter} M={m} groups={nu}: differing bytes act={da} part={dp}");
                assert_eq!((da, dp), (0, 0), "{fmt} M={m} hidden={hidden}");
                if fmt == "nvfp4" {
                    // Same routing groups, but stage the input rows as in exact prefill.
                    poison(&mut a2, n_act);
                    poison(&mut p2, n_part);
                    grouped(true, true, &a2, &p2);
                    s.synchronize().unwrap();
                    assert_eq!((bits_eq(&a1, &a2, n_act), bits_eq(&p1, &p2, n_part)), (0, 0), "staged NVFP4 M={m} hidden={hidden}");
                }
            }
        }
    }

    // ---- attn_res + RMSNorm ----
    let h = 2304usize;
    let mut srcs = Vec::new();
    for i in 0..16 {
        let mut b = alloc(8 * h * 2);
        fill_bf16(&mut b, 8 * h, 200 + i);
        srcs.push(b);
    }
    let mut addend = alloc(8 * h * 2);
    fill_bf16(&mut addend, 8 * h, 3);
    let mut queries = alloc(3 * h * 4);
    let mut gammas = Vec::new();
    unsafe {
        for v in queries.as_host_slice_mut::<f32>()[..3 * h].iter_mut() {
            *v = ((next() & 0xFFFF) as f32 / 65536.0 - 0.5) * 0.05;
        }
    }
    for i in 0..3 {
        let mut g = alloc(h * 2);
        fill_bf16(&mut g, h, 50 + i);
        gammas.push(g);
    }
    let (o1, o2) = (alloc(3 * 8 * h * 4), alloc(3 * 8 * h * 4));
    let n1: Vec<DeviceBuffer> = (0..3).map(|_| alloc(8 * h * 2)).collect();
    let n2: Vec<DeviceBuffer> = (0..3).map(|_| alloc(8 * h * 2)).collect();
    for m in [1usize, 5, 8] {
        for (ns, nq, add, norm_vals, gamma) in
            [(2usize, 1usize, false, 1, true), (6, 1, true, 1, true), (6, 3, false, 1, true), (10, 3, true, 0, false), (16, 1, false, 1, true)]
        {
            let mut src = AttnResSources { ptrs: [0; 16] };
            for (ptr, buf) in src.ptrs.iter_mut().zip(&srcs).take(ns) {
                *ptr = d(buf);
            }
            let pa = if add { d(&addend) } else { 0 };
            let mut tg = [AttnResNormTargets::default(), AttnResNormTargets::default()];
            for q in 0..nq {
                for (j, outs) in [&n1, &n2].into_iter().enumerate() {
                    tg[j].w[q] = if gamma { d(&gammas[q]) } else { 0 };
                    tg[j].out[q] = d(&outs[q]);
                }
            }
            for (j, (v2, out)) in [(false, &o1), (true, &o2)].into_iter().enumerate() {
                k.set_verify_v2(v2);
                k.attn_res_norm_batch(&s, src, ns as i32, pa, d(&queries), nq as i32, m as i32, h as i32, norm_vals, 1e-6, d(out), tg[j], 1e-6, true).unwrap();
            }
            k.set_verify_v2(true);
            s.synchronize().unwrap();
            let df = bits_eq(&o1, &o2, nq * m * h * 4);
            let dn: usize = (0..nq).map(|q| bits_eq(&n1[q], &n2[q], m * h * 2)).sum();
            println!("attn_res_norm M={m} sources={ns} queries={nq} add={add}: differing bytes f32={df} bf16={dn}");
            assert_eq!((df, dn), (0, 0), "attn_res_norm M={m} sources={ns} queries={nq}");
        }
    }
}

/// Prefill step-3 glue kernels (M > 8, tensor-core path) vs the launches they replace, bit
/// for bit: the vectorized RMSNorms and controller norm vs the scalar inkling2.cu kernels,
/// the fused attn_res + RMSNorm and attn_res + controller norm vs the separate launches,
/// and BF16-output prefill attention vs the F32 kernel + f32_to_bf16. Also reports
/// max |diff| (0 when bit-identical) and timings.
#[test]
#[ignore]
fn kbench_prefill_step3_bitexact() {
    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let k = InklingKernels::load().unwrap();
    let s = CudaStream::new().unwrap();
    let alloc = |n: usize| DeviceBuffer::alloc_managed(n.max(16)).unwrap();
    let d = |b: &DeviceBuffer| b.as_device_ptr();
    let mut rng = 0x2545F491u32;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        rng
    };
    // Centered values in [-scale, scale): bf16 / f32 buffers.
    let mut bf16_buf = |n: usize, scale: f32| {
        let mut b = alloc(n * 2);
        unsafe {
            for v in b.as_host_slice_mut::<u16>()[..n].iter_mut() {
                let f = ((next() & 0xFFFF) as f32 / 32768.0 - 1.0) * scale;
                *v = (f.to_bits() >> 16) as u16;
            }
        }
        b
    };
    let mut seed = 0x1234567u32;
    let mut f32_buf = |n: usize, scale: f32| {
        let mut b = alloc(n * 4);
        unsafe {
            for v in b.as_host_slice_mut::<f32>()[..n].iter_mut() {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                *v = ((seed & 0xFFFFFF) as f32 / 8388608.0 - 1.0) * scale;
            }
        }
        b
    };
    let diff_bits = |a: &DeviceBuffer, b: &DeviceBuffer, bytes: usize| -> usize {
        unsafe {
            let (x, y) = (&a.as_host_slice::<u8>()[..bytes], &b.as_host_slice::<u8>()[..bytes]);
            x.iter().zip(y).filter(|(p, q)| p != q).count()
        }
    };
    let max_abs_bf16 = |a: &DeviceBuffer, b: &DeviceBuffer, n: usize| -> f32 {
        unsafe {
            let (x, y) = (&a.as_host_slice::<u16>()[..n], &b.as_host_slice::<u16>()[..n]);
            let f = |v: u16| f32::from_bits((v as u32) << 16);
            x.iter().zip(y).map(|(&p, &q)| (f(p) - f(q)).abs()).fold(0f32, f32::max)
        }
    };
    let max_abs_f32 = |a: &DeviceBuffer, b: &DeviceBuffer, n: usize| -> f32 {
        unsafe {
            let (x, y) = (&a.as_host_slice::<f32>()[..n], &b.as_host_slice::<f32>()[..n]);
            x.iter().zip(y).map(|(&p, &q)| (p - q).abs()).fold(0f32, f32::max)
        }
    };
    let mut fails = Vec::new();
    let mut check = |name: String, bits: usize, max_abs: f32, tol: f32| {
        println!("{name}: differing bytes {bits}, max |diff| {max_abs:.3e}");
        if bits != 0 || max_abs > tol {
            fails.push(name);
        }
    };

    for (m, h) in [(1024usize, 2304usize), (300, 2048), (2136, 2304)] {
        // ---- rms_norm_f32_to_bf16 / rms_norm_bf16: scalar (mma_prefill off) vs vectorized ----
        let xf = f32_buf(m * h, 3.0);
        let xb = bf16_buf(m * h, 3.0);
        let gamma = bf16_buf(h, 1.5);
        let (oa, ob) = (alloc(m * h * 2), alloc(m * h * 2));
        for g in [true, false] {
            let w = if g { d(&gamma) } else { 0 };
            for f32_in in [true, false] {
                let run = |out: &DeviceBuffer| {
                    if f32_in {
                        k.rms_norm_f32_to_bf16(&s, m as u32, d(&xf), w, h as i32, 1e-6, d(out)).unwrap()
                    } else {
                        k.rms_norm_bf16(&s, m as u32, d(&xb), w, h as i32, 1e-6, d(out)).unwrap()
                    }
                };
                k.set_mma_prefill(false);
                run(&oa);
                let t_old = time(&s, 10, || run(&oa));
                k.set_mma_prefill(true);
                run(&ob);
                let t_new = time(&s, 10, || run(&ob));
                s.synchronize().unwrap();
                let name = format!(
                    "rms_norm_{} m={m} h={h} gamma={g} ({t_old:.3} -> {t_new:.3} ms)",
                    if f32_in { "f32_to_bf16" } else { "bf16" }
                );
                check(name, diff_bits(&oa, &ob, m * h * 2), max_abs_bf16(&oa, &ob, m * h), 1e-2);
            }
        }
        // Per-head norms (n = 128), in place as Qwen runs them.
        let rows = m * 16;
        let heads_src = bf16_buf(rows * 128, 4.0);
        let gamma128 = bf16_buf(128, 1.5);
        let (mut ha, mut hb) = (alloc(rows * 256), alloc(rows * 256));
        for buf in [&mut ha, &mut hb] {
            unsafe { buf.as_host_slice_mut::<u8>()[..rows * 256].copy_from_slice(&heads_src.as_host_slice::<u8>()[..rows * 256]) };
        }
        k.set_mma_prefill(false);
        k.rms_norm_bf16(&s, rows as u32, d(&ha), d(&gamma128), 128, 1e-6, d(&ha)).unwrap();
        k.set_mma_prefill(true);
        k.rms_norm_bf16(&s, rows as u32, d(&hb), d(&gamma128), 128, 1e-6, d(&hb)).unwrap();
        s.synchronize().unwrap();
        check(format!("rms_norm_bf16 rows128 in-place rows={rows}"), diff_bits(&ha, &hb, rows * 256), max_abs_bf16(&ha, &hb, rows * 128), 1e-2);

        // ---- controller_mix_norm_batch: scalar vs vectorized, dest F32 and BF16 ----
        let dest_f = f32_buf(m * h, 2.0);
        let dest_b = bf16_buf(m * h, 2.0);
        let msg = f32_buf(m * h, 0.5);
        let (ca, cb) = (alloc(m * 2 * h * 2), alloc(m * 2 * h * 2));
        for use_f32 in [true, false] {
            let (db, df) = if use_f32 { (0, d(&dest_f)) } else { (d(&dest_b), 0) };
            let run = |out: &DeviceBuffer| k.controller_mix_norm_batch(&s, m as u32, db, df, d(&msg), h as i32, 1e-6, d(out)).unwrap();
            k.set_mma_prefill(false);
            run(&ca);
            let t_old = time(&s, 10, || run(&ca));
            k.set_mma_prefill(true);
            run(&cb);
            let t_new = time(&s, 10, || run(&cb));
            s.synchronize().unwrap();
            check(
                format!("controller_mix_norm m={m} h={h} dest_f32={use_f32} ({t_old:.3} -> {t_new:.3} ms)"),
                diff_bits(&ca, &cb, m * 2 * h * 2),
                max_abs_bf16(&ca, &cb, m * 2 * h),
                1e-2,
            );
        }

        // ---- attn_res + RMSNorm: separate prefill launches vs the fused kernel ----
        let srcs: Vec<DeviceBuffer> = (0..13).map(|_| bf16_buf(m * h, 2.0)).collect();
        let addend = bf16_buf(m * h, 1.0);
        let queries = f32_buf(3 * h, 0.05);
        let gammas: Vec<DeviceBuffer> = (0..3).map(|_| bf16_buf(h, 1.5)).collect();
        let (fa, fb) = (alloc(3 * m * h * 4), alloc(3 * m * h * 4));
        let na: Vec<DeviceBuffer> = (0..3).map(|_| alloc(m * h * 2)).collect();
        let nb: Vec<DeviceBuffer> = (0..3).map(|_| alloc(m * h * 2)).collect();
        // (sources, queries, addend, normalize values, gamma, normalized slots, keep F32)
        let cfgs = [
            (2usize, 1usize, true, 1, true, 0b001u32, false),
            (5, 1, false, 1, false, 0b001, true),
            (7, 3, true, 1, true, 0b111, false),
            (13, 3, false, 0, true, 0b111, true),
            (9, 3, true, 1, true, 0b001, false),
        ];
        for (ns, nq, add, nv, g, slots, keep) in cfgs {
            let mut src = AttnResSources { ptrs: [0; 16] };
            for (ptr, buf) in src.ptrs.iter_mut().zip(&srcs).take(ns) {
                *ptr = d(buf);
            }
            let pa = if add { d(&addend) } else { 0 };
            let mut tg = [AttnResNormTargets::default(), AttnResNormTargets::default()];
            for q in 0..nq {
                if slots & (1 << q) != 0 {
                    for (j, outs) in [&na, &nb].into_iter().enumerate() {
                        tg[j].w[q] = if g { d(&gammas[q]) } else { 0 };
                        tg[j].out[q] = d(&outs[q]);
                    }
                }
            }
            let sep = || {
                k.attn_res_batch(&s, src, ns as i32, pa, d(&queries), nq as i32, m as i32, h as i32, nv, 1e-6, d(&fa)).unwrap();
                for q in 0..nq {
                    if tg[0].out[q] != 0 {
                        k.rms_norm_f32_to_bf16(&s, m as u32, d(&fa) + (q * m * h * 4) as u64, tg[0].w[q], h as i32, 1e-5, tg[0].out[q]).unwrap();
                    }
                }
            };
            let fused = || {
                k.attn_res_norm_batch(&s, src, ns as i32, pa, d(&queries), nq as i32, m as i32, h as i32, nv, 1e-6, d(&fb), tg[1], 1e-5, keep)
                    .unwrap()
            };
            sep();
            let t_old = time(&s, 10, sep);
            fused();
            let t_new = time(&s, 10, fused);
            s.synchronize().unwrap();
            let tag = format!("attn_res_norm m={m} h={h} sources={ns} queries={nq} add={add} slots={slots:03b} keep_f32={keep}");
            let mut bits = 0;
            let mut worst = 0f32;
            for q in 0..nq {
                if slots & (1 << q) != 0 {
                    bits += diff_bits(&na[q], &nb[q], m * h * 2);
                    worst = worst.max(max_abs_bf16(&na[q], &nb[q], m * h));
                }
            }
            // The F32 output is written when asked for or when a slot is not normalized.
            let all_normed = (0..nq).all(|q| slots & (1 << q) != 0);
            if keep || !all_normed {
                bits += diff_bits(&fa, &fb, nq * m * h * 4);
                worst = worst.max(max_abs_f32(&fa, &fb, nq * m * h));
            }
            check(format!("{tag} ({t_old:.3} -> {t_new:.3} ms)"), bits, worst, 1e-5);
        }

        // ---- loop-controller message attn_res + controller norm: separate vs fused ----
        let bank = AttnResSources {
            ptrs: {
                let mut p = [0u64; 16];
                p[0] = d(&srcs[0]);
                p[1] = d(&srcs[1]);
                p
            },
        };
        let (ma, mb) = (alloc(m * h * 4), alloc(m * h * 4));
        for use_f32 in [true, false] {
            let (db, df) = if use_f32 { (0, d(&dest_f)) } else { (d(&dest_b), 0) };
            let sep = || {
                k.attn_res_batch(&s, bank, 2, 0, d(&queries), 1, m as i32, h as i32, 1, 1e-6, d(&ma)).unwrap();
                k.controller_mix_norm_batch(&s, m as u32, db, df, d(&ma), h as i32, 1e-6, d(&ca)).unwrap();
            };
            let fused = || {
                k.attn_res_controller_norm_batch(&s, bank, 2, d(&queries), m as i32, h as i32, 1, 1e-6, d(&mb), db, df, d(&cb)).unwrap()
            };
            sep();
            let t_old = time(&s, 10, sep);
            fused();
            let t_new = time(&s, 10, fused);
            s.synchronize().unwrap();
            let bits = diff_bits(&ma, &mb, m * h * 4) + diff_bits(&ca, &cb, m * 2 * h * 2);
            let worst = max_abs_f32(&ma, &mb, m * h).max(max_abs_bf16(&ca, &cb, m * 2 * h));
            check(format!("attn_res_controller_norm m={m} h={h} dest_f32={use_f32} ({t_old:.3} -> {t_new:.3} ms)"), bits, worst, 1e-5);
        }
    }

    // ---- prefill attention: F32 + f32_to_bf16 vs BF16 output (Qwen3-MoE shape) ----
    let (heads, kv_heads) = (32usize, 4usize);
    for (m, base) in [(300usize, 0i32), (1100, 0), (257, 1500)] {
        let kv_cap = base as usize + m + 8;
        let kv_dim = kv_heads * 128;
        let q = bf16_buf(m * heads * 128, 1.0);
        let kc = bf16_buf(kv_cap * kv_dim, 1.0);
        let vc = bf16_buf(kv_cap * kv_dim, 1.0);
        let mut pos = alloc(16);
        unsafe { pos.as_host_slice_mut::<i32>()[0] = base };
        let (of, oa, ob) = (alloc(m * heads * 128 * 4), alloc(m * heads * 128 * 2), alloc(m * heads * 128 * 2));
        let lse = alloc(m * heads * 4);
        let scale = (128f32).powf(-0.5);
        let sep = || {
            k.attention_prefill_mma(&s, m as i32, d(&q), d(&kc), d(&vc), d(&q), d(&pos), heads as i32, kv_heads as i32, 0, -1,
                kv_cap as i32, scale, d(&of), d(&lse)).unwrap();
            k.f32_to_bf16(&s, d(&of), (m * heads * 128) as i32, d(&oa)).unwrap();
        };
        let fused = || {
            k.attention_prefill_mma_bf16(&s, m as i32, d(&q), d(&kc), d(&vc), d(&q), d(&pos), heads as i32, kv_heads as i32, 0, -1,
                kv_cap as i32, scale, d(&ob), d(&lse)).unwrap()
        };
        sep();
        let t_old = time(&s, 10, sep);
        fused();
        let t_new = time(&s, 10, fused);
        s.synchronize().unwrap();
        check(
            format!("attention_prefill bf16-out m={m} base={base} ({t_old:.3} -> {t_new:.3} ms)"),
            diff_bits(&oa, &ob, m * heads * 128 * 2),
            max_abs_bf16(&oa, &ob, m * heads * 128),
            1e-2,
        );
    }
    assert!(fails.is_empty(), "not bit-identical: {fails:#?}");
}

/// Fused / tree-aware verify kernels (sconv_tree, qk_l2_clip_tree,
/// attention_gqa_flash_splitk_tree, attention_splitk_reduce_gate):
/// (a) chain mode (tree = 0) is byte-identical to the separate launches it replaces;
/// (b) every node of a token tree is byte-identical to the chain kernels run on its
///     root-to-node path (the sequential forward of that path).
#[test]
#[ignore]
fn kbench_tree_verify_bitexact() {
    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let k = InklingKernels::load().unwrap();
    let s = CudaStream::new().unwrap();
    let alloc = |n: usize| DeviceBuffer::alloc_managed(n.max(16)).unwrap();
    let d = |b: &DeviceBuffer| b.as_device_ptr();
    let sync = || s.synchronize().unwrap();
    let bytes = |b: &DeviceBuffer, off: usize, n: usize| -> Vec<u8> {
        unsafe { b.as_host_slice::<u8>()[off..off + n].to_vec() }
    };
    let diff = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(x, y)| x != y).count();
    let copy_into = |dst: &mut DeviceBuffer, doff: usize, src: &DeviceBuffer, soff: usize, n: usize| unsafe {
        let v = src.as_host_slice::<u8>()[soff..soff + n].to_vec();
        dst.as_host_slice_mut::<u8>()[doff..doff + n].copy_from_slice(&v);
    };
    let mut total_bad = 0usize;
    let mut report = |what: &str, bad: usize| {
        if bad != 0 {
            println!("MISMATCH {what}: {bad} bytes");
        }
        total_bad += bad;
    };

    let trees: Vec<Vec<i32>> = vec![
        vec![-1, 0, 1, 2, 3, 4, 5, 6],
        vec![-1, 0, 1, 2, 3, 4, 1, 6],
        vec![-1, 0, 1, 2, 3, 2, 5, 6],
        vec![-1, 0, 1, 2, 3, 4, 5, 4],
        vec![-1, 0, 0, 2, 3, 4, 5, 6],
        vec![-1, 0, 1, 1, 2, 3, 4, 5],
        vec![-1, 0, 0, 1, 2, 3],
        vec![-1, 0, 0],
    ];
    let path_of = |parents: &[i32], j: usize| -> Vec<usize> {
        let mut p = vec![j];
        while parents[*p.last().unwrap()] >= 0 {
            p.push(parents[*p.last().unwrap()] as usize);
        }
        p.reverse();
        p
    };
    let mut meta = alloc(TREE_META_INTS * 4);
    let set_meta = |meta: &mut DeviceBuffer, parents: &[i32]| unsafe {
        meta.as_host_slice_mut::<i32>()[..TREE_META_INTS].copy_from_slice(&tree_meta(parents).unwrap());
    };

    // ---- short convs ----
    for (dim, head_dim, dynamic) in [(2304usize, 2304usize, false), (1024, 128, false), (1024, 128, true)] {
        let n_heads = dim / head_dim;
        let mut x = alloc(8 * dim * 2);
        let mut w = alloc(dim * 4 * 2);
        let mut dw = alloc(8 * n_heads * 4 * 2);
        let mut cache = alloc(3 * dim * 2);
        fill_bf16(&mut x, 8 * dim, 11 + dim as u32);
        fill_bf16(&mut w, dim * 4, 12);
        fill_bf16(&mut dw, 8 * n_heads * 4, 13);
        fill_bf16(&mut cache, 3 * dim, 14);
        let (out_a, sv_a) = (alloc(8 * dim * 2), alloc(8 * 3 * dim * 2));
        let (out_b, sv_b) = (alloc(8 * dim * 2), alloc(8 * 3 * dim * 2));
        let scale = if dynamic { 9f32.powf(-0.5) } else { 5f32.powf(-0.5) };
        let desc = |x: u64, out: u64, saved: u64| SconvDesc {
            x,
            w: d(&w),
            dyn_w: if dynamic { d(&dw) } else { 0 },
            cache: d(&cache),
            out,
            saved,
            scale,
            pad: 0,
        };
        let old = |x: u64, m: i32, out: u64, saved: u64| {
            if dynamic {
                k.sconv_dynamic_batch(&s, x, d(&w), d(&dw), d(&cache), m, dim as i32, head_dim as i32, scale, out, saved)
            } else {
                k.sconv_static_batch(&s, x, d(&w), d(&cache), m, dim as i32, scale, out, saved)
            }
            .unwrap()
        };
        for m in 1..=8usize {
            old(d(&x), m as i32, d(&out_a), d(&sv_a));
            k.sconv_tree(&s, &[desc(d(&x), d(&out_b), d(&sv_b))], m as i32, dim as i32, head_dim as i32, 0).unwrap();
            sync();
            report(
                &format!("sconv chain dim={dim} dyn={dynamic} m={m}"),
                diff(&bytes(&out_a, 0, m * dim * 2), &bytes(&out_b, 0, m * dim * 2))
                    + diff(&bytes(&sv_a, 0, m * 3 * dim * 2), &bytes(&sv_b, 0, m * 3 * dim * 2)),
            );
        }
        // Tree nodes vs the chain kernel on their root path (dynamic weights follow the node).
        let mut xp = alloc(8 * dim * 2);
        for parents in &trees {
            let m = parents.len();
            set_meta(&mut meta, parents);
            k.sconv_tree(&s, &[desc(d(&x), d(&out_b), d(&sv_b))], m as i32, dim as i32, head_dim as i32, d(&meta))
                .unwrap();
            sync();
            for j in 0..m {
                let path = path_of(parents, j);
                let dd = path.len() - 1;
                for (r, &n) in path.iter().enumerate() {
                    copy_into(&mut xp, r * dim * 2, &x, n * dim * 2, dim * 2);
                }
                let mut dwp = alloc(8 * n_heads * 4 * 2);
                for (r, &n) in path.iter().enumerate() {
                    copy_into(&mut dwp, r * n_heads * 8, &dw, n * n_heads * 8, n_heads * 8);
                }
                if dynamic {
                    k.sconv_dynamic_batch(&s, d(&xp), d(&w), d(&dwp), d(&cache), path.len() as i32, dim as i32, head_dim as i32, scale, d(&out_a), d(&sv_a)).unwrap();
                } else {
                    old(d(&xp), path.len() as i32, d(&out_a), d(&sv_a));
                }
                sync();
                report(
                    &format!("sconv tree dim={dim} dyn={dynamic} {parents:?} node {j}"),
                    diff(&bytes(&out_a, dd * dim * 2, dim * 2), &bytes(&out_b, j * dim * 2, dim * 2))
                        + diff(&bytes(&sv_a, dd * 3 * dim * 2, 3 * dim * 2), &bytes(&sv_b, j * 3 * dim * 2, 3 * dim * 2)),
                );
            }
        }
    }

    // ---- L2 clips (q / k / r) ----
    let (hq, hkv, hd, d_rel) = (24usize, 8usize, 128usize, 16usize);
    let (n_floor, alpha, eps) = (8192, 0.1f32, 1e-6f32);
    let (thr_qk, thr_r) = (22.627417f32, 8.0f32);
    let mut q0 = alloc(8 * hq * hd * 2);
    let mut k0 = alloc(8 * hkv * hd * 2);
    let mut r0 = alloc(8 * hq * d_rel * 2);
    let mut qs = alloc(hq * hd * 2);
    let mut rs = alloc(hq * d_rel * 2);
    fill_bf16_full(&mut q0, 8 * hq * hd, 21);
    unsafe {
        for v in q0.as_host_slice_mut::<u16>()[..8 * hq * hd].iter_mut() {
            *v = (*v & 0x80FF) | 0x4000; // finite, ~[2, 4), some norms above threshold
        }
    }
    fill_bf16(&mut k0, 8 * hkv * hd, 22);
    fill_bf16(&mut r0, 8 * hq * d_rel, 23);
    fill_bf16(&mut qs, hq * hd, 24);
    fill_bf16(&mut rs, hq * d_rel, 25);
    let mut bp = alloc(4);
    let mut bp1 = alloc(4);
    for base in [100i32, 9000] {
        unsafe { bp.as_host_slice_mut::<i32>()[0] = base };
        for is_global in [0, 1] {
            for m in 1..=8usize {
                let (mut qa, mut ka, mut ra) = (alloc(8 * hq * hd * 2), alloc(8 * hkv * hd * 2), alloc(8 * hq * d_rel * 2));
                let (mut qb, mut kb, mut rb) = (alloc(8 * hq * hd * 2), alloc(8 * hkv * hd * 2), alloc(8 * hq * d_rel * 2));
                for (dst, src, n) in [(&mut qa, &q0, hq * hd), (&mut ka, &k0, hkv * hd), (&mut ra, &r0, hq * d_rel)] {
                    copy_into(dst, 0, src, 0, 8 * n * 2);
                }
                for (dst, src, n) in [(&mut qb, &q0, hq * hd), (&mut kb, &k0, hkv * hd), (&mut rb, &r0, hq * d_rel)] {
                    copy_into(dst, 0, src, 0, 8 * n * 2);
                }
                k.qk_l2_clip_batch(&s, m as u32, d(&qa), d(&qs), hq as i32, hd as i32, thr_qk, eps, d(&bp), is_global, n_floor, alpha).unwrap();
                k.qk_l2_clip_batch(&s, m as u32, d(&ka), 0, hkv as i32, hd as i32, thr_qk, eps, d(&bp), 0, n_floor, alpha).unwrap();
                k.qk_l2_clip_batch(&s, m as u32, d(&ra), d(&rs), hq as i32, d_rel as i32, thr_r, eps, d(&bp), is_global, n_floor, alpha).unwrap();
                let clips = [
                    ClipDesc { x: d(&qb), scale: d(&qs), n_heads: hq as i32, head_dim: hd as i32, threshold: thr_qk, is_global },
                    ClipDesc { x: d(&kb), scale: 0, n_heads: hkv as i32, head_dim: hd as i32, threshold: thr_qk, is_global: 0 },
                    ClipDesc { x: d(&rb), scale: d(&rs), n_heads: hq as i32, head_dim: d_rel as i32, threshold: thr_r, is_global },
                ];
                k.qk_l2_clip_tree(&s, m as u32, &clips, eps, d(&bp), n_floor, alpha, 0).unwrap();
                sync();
                report(
                    &format!("clip chain base={base} g={is_global} m={m}"),
                    diff(&bytes(&qa, 0, m * hq * hd * 2), &bytes(&qb, 0, m * hq * hd * 2))
                        + diff(&bytes(&ka, 0, m * hkv * hd * 2), &bytes(&kb, 0, m * hkv * hd * 2))
                        + diff(&bytes(&ra, 0, m * hq * d_rel * 2), &bytes(&rb, 0, m * hq * d_rel * 2)),
                );
            }
            for parents in &trees {
                let m = parents.len();
                set_meta(&mut meta, parents);
                let mut qb = alloc(8 * hq * hd * 2);
                copy_into(&mut qb, 0, &q0, 0, 8 * hq * hd * 2);
                let clips = [ClipDesc { x: d(&qb), scale: d(&qs), n_heads: hq as i32, head_dim: hd as i32, threshold: thr_qk, is_global }];
                k.qk_l2_clip_tree(&s, m as u32, &clips, eps, d(&bp), n_floor, alpha, d(&meta)).unwrap();
                sync();
                for j in 0..m {
                    let depth = path_of(parents, j).len() as i32 - 1;
                    let mut qa = alloc(hq * hd * 2);
                    copy_into(&mut qa, 0, &q0, j * hq * hd * 2, hq * hd * 2);
                    unsafe { bp1.as_host_slice_mut::<i32>()[0] = base + depth };
                    k.qk_l2_clip_batch(&s, 1, d(&qa), d(&qs), hq as i32, hd as i32, thr_qk, eps, d(&bp1), is_global, n_floor, alpha).unwrap();
                    sync();
                    report(
                        &format!("clip tree base={base} g={is_global} {parents:?} node {j}"),
                        diff(&bytes(&qa, 0, hq * hd * 2), &bytes(&qb, j * hq * hd * 2, hq * hd * 2)),
                    );
                }
            }
        }
    }

    // ---- split-K attention + gated reduce ----
    let (rel_extent, splits) = (1024usize, 12i32);
    let kv_dim = hkv * hd;
    let scale = (hd as f32).powf(-0.5);
    let mut qa = alloc(8 * hq * hd * 2);
    let mut rel = alloc(8 * hq * rel_extent * 2);
    let mut gate = alloc(8 * hq * hd * 2);
    let mut sinks = alloc(8 * hq * 2);
    fill_bf16(&mut qa, 8 * hq * hd, 31);
    fill_bf16(&mut rel, 8 * hq * rel_extent, 32);
    fill_bf16(&mut gate, 8 * hq * hd, 33);
    fill_bf16(&mut sinks, 8 * hq, 34);
    let part = 8 * hq * splits as usize;
    let (po_a, pm_a, pl_a) = (alloc(part * 128 * 4), alloc(part * 4), alloc(part * 4));
    let (po_b, pm_b, pl_b) = (alloc(part * 128 * 4), alloc(part * 4), alloc(part * 4));
    let (attn_out, lse) = (alloc(8 * hq * hd * 4), alloc(8 * hq * 4));
    let (gated_a, gated_b) = (alloc(8 * hq * hd * 2), alloc(8 * hq * hd * 2));
    // (window, cap, base): global, local ring wrapped, short context (in-block splits).
    for (window, cap, base) in [(-1i32, 12000usize, 9000i32), (1024, 1031, 5000), (-1, 64, 3), (1024, 1031, 17)] {
        let mut kc = alloc(cap * kv_dim * 2);
        let mut vc = alloc(cap * kv_dim * 2);
        fill_bf16(&mut kc, cap * kv_dim, 41 + cap as u32);
        fill_bf16(&mut vc, cap * kv_dim, 42 + cap as u32);
        unsafe { bp.as_host_slice_mut::<i32>()[0] = base };
        let attn = |kc: &DeviceBuffer, vc: &DeviceBuffer, q: u64, rel: u64, m: i32, tree: u64, po: u64, pm: u64, pl: u64| {
            if tree == u64::MAX {
                k.attention_gqa_flash_splitk(&s, m, q, d(kc), d(vc), rel, d(&bp), hq as i32, hkv as i32, rel_extent as i32, window, cap as i32, splits, scale, po, pm, pl)
            } else {
                k.attention_gqa_flash_splitk_tree(&s, m, q, d(kc), d(vc), rel, d(&bp), hq as i32, hkv as i32, rel_extent as i32, window, cap as i32, splits, scale, po, pm, pl, tree)
            }
            .unwrap()
        };
        for m in 1..=8i32 {
            attn(&kc, &vc, d(&qa), d(&rel), m, u64::MAX, d(&po_a), d(&pm_a), d(&pl_a));
            attn(&kc, &vc, d(&qa), d(&rel), m, 0, d(&po_b), d(&pm_b), d(&pl_b));
            k.attention_gqa_splitk_reduce(&s, m as u32, d(&po_a), d(&pm_a), d(&pl_a), hq as i32, splits, d(&attn_out), d(&lse)).unwrap();
            k.gate_sink_batch(&s, d(&attn_out), d(&gate), d(&lse), d(&sinks), m, hq as i32, hd as i32, d(&gated_a)).unwrap();
            k.attention_splitk_reduce_gate(&s, m as u32, d(&po_a), d(&pm_a), d(&pl_a), d(&gate), d(&sinks), hq as i32, splits, d(&gated_b)).unwrap();
            sync();
            let n = m as usize * hq * splits as usize;
            report(
                &format!("attn chain w={window} base={base} m={m}"),
                diff(&bytes(&po_a, 0, n * 512), &bytes(&po_b, 0, n * 512))
                    + diff(&bytes(&pm_a, 0, n * 4), &bytes(&pm_b, 0, n * 4))
                    + diff(&bytes(&pl_a, 0, n * 4), &bytes(&pl_b, 0, n * 4)),
            );
            report(
                &format!("reduce+gate m={m}"),
                diff(&bytes(&gated_a, 0, m as usize * hq * hd * 2), &bytes(&gated_b, 0, m as usize * hq * hd * 2)),
            );
        }
        for parents in &trees {
            let m = parents.len();
            set_meta(&mut meta, parents);
            attn(&kc, &vc, d(&qa), d(&rel), m as i32, d(&meta), d(&po_b), d(&pm_b), d(&pl_b));
            sync();
            for j in 0..m {
                let path = path_of(parents, j);
                let dd = path.len() - 1;
                // Sequential reference: path nodes' KV / q / bias at consecutive rows.
                let mut kr = alloc(cap * kv_dim * 2);
                let mut vr = alloc(cap * kv_dim * 2);
                copy_into(&mut kr, 0, &kc, 0, cap * kv_dim * 2);
                copy_into(&mut vr, 0, &vc, 0, cap * kv_dim * 2);
                let (mut qp, mut rp) = (alloc(8 * hq * hd * 2), alloc(8 * hq * rel_extent * 2));
                for (r, &n) in path.iter().enumerate() {
                    let (src, dst) = ((base as usize + n) % cap, (base as usize + r) % cap);
                    copy_into(&mut kr, dst * kv_dim * 2, &kc, src * kv_dim * 2, kv_dim * 2);
                    copy_into(&mut vr, dst * kv_dim * 2, &vc, src * kv_dim * 2, kv_dim * 2);
                    copy_into(&mut qp, r * hq * hd * 2, &qa, n * hq * hd * 2, hq * hd * 2);
                    copy_into(&mut rp, r * hq * rel_extent * 2, &rel, n * hq * rel_extent * 2, hq * rel_extent * 2);
                }
                attn(&kr, &vr, d(&qp), d(&rp), path.len() as i32, u64::MAX, d(&po_a), d(&pm_a), d(&pl_a));
                sync();
                let n = hq * splits as usize;
                report(
                    &format!("attn tree w={window} base={base} {parents:?} node {j}"),
                    diff(&bytes(&po_a, dd * n * 512, n * 512), &bytes(&po_b, j * n * 512, n * 512))
                        + diff(&bytes(&pm_a, dd * n * 4, n * 4), &bytes(&pm_b, j * n * 4, n * 4))
                        + diff(&bytes(&pl_a, dd * n * 4, n * 4), &bytes(&pl_b, j * n * 4, n * 4)),
                );
            }
        }
    }
    println!("kbench_tree_verify_bitexact: {total_bad} differing bytes");
    assert_eq!(total_bad, 0);
}

// ---- Native block-scaled MoE prefill -----------------------------------------------------

const E2M1_VALS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

fn e4m3_val(b: u8) -> f32 {
    let (s, e, m) = ((b >> 7) & 1, ((b >> 3) & 0xF) as i32, (b & 7) as f32);
    let v = if e == 0 { m / 8.0 * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
    if s == 1 { -v } else { v }
}

fn e2m1_val(n: u8) -> f32 {
    let v = E2M1_VALS[(n & 7) as usize];
    if n & 8 != 0 { -v } else { v }
}

/// Round-to-nearest-even onto a sorted non-negative code table (saturating at the top).
fn rne_code(table: &[f32], a: f32) -> usize {
    if a >= table[table.len() - 1] {
        return table.len() - 1;
    }
    let mut i = 0;
    while table[i + 1] < a {
        i += 1;
    }
    let (lo, hi) = (table[i], table[i + 1]);
    if a - lo < hi - a {
        i
    } else if a - lo > hi - a {
        i + 1
    } else if i % 2 == 0 {
        i
    } else {
        i + 1
    }
}

fn e4m3_rne(x: f32) -> u8 {
    let table: Vec<f32> = (0u8..0x7F).map(e4m3_val).collect();
    let c = rne_code(&table, x.abs()) as u8;
    if x < 0.0 { c | 0x80 } else { c }
}

fn e2m1_rne(x: f32) -> u8 {
    let c = rne_code(&E2M1_VALS, x.abs()) as u8;
    if x.is_sign_negative() { c | 8 } else { c }
}

/// CPU fouroversix_mae reference: (16 nibble codes, scale byte) for one block.
fn fos_block_ref(x: &[f32], unit: f32) -> ([u8; 16], u8) {
    let bmax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let mut best = ([0u8; 16], 0u8, f32::INFINITY);
    for div in [6.0f32, 4.0] {
        let s8 = if unit > 0.0 && bmax > 0.0 { e4m3_rne(bmax / (div * unit)) } else { 0 };
        let denom = e4m3_val(s8) * unit;
        let mut q = [0u8; 16];
        let mut err = 0f32;
        if denom > 0.0 {
            for i in 0..16 {
                q[i] = e2m1_rne(x[i] / denom);
            }
            // Same summation order as the kernel: pairs (2i, 2i+1).
            for i in 0..8 {
                err += (e2m1_val(q[2 * i]) * denom - x[2 * i]).abs() + (e2m1_val(q[2 * i + 1]) * denom - x[2 * i + 1]).abs();
            }
        } else {
            err = x.iter().map(|v| v.abs()).sum();
        }
        if err < best.2 {
            best = (q, s8, err);
        }
    }
    (best.0, best.1)
}

fn xorshift(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

/// Activation quantizers vs CPU references (exact codes), then the native block-scaled
/// MoE GEMMs vs CPU dot products of the same quantized operands, then speed at Inkling
/// shapes against the BF16-MMA prefill MoE.
#[test]
#[ignore]
fn kbench_moe_native_accuracy() {
    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let k = InklingKernels::load().unwrap();
    let s = CudaStream::new().unwrap();
    let d = |b: &DeviceBuffer| b.as_device_ptr();
    let alloc = |n: usize| DeviceBuffer::alloc_managed(n.max(16)).unwrap();
    let bf = |v: u16| f32::from_bits((v as u32) << 16);

    // 1. Quantizers: random magnitudes over many binades, plus an all-zero row.
    let (rows, kq) = (37usize, 2304usize);
    let mut src = alloc(rows * kq * 2);
    let mut st = 99u32;
    unsafe {
        let v = src.as_host_slice_mut::<u16>();
        for r in 0..rows {
            let scale = 2f32.powi((r as i32 % 13) - 6);
            for c in 0..kq {
                let x = xorshift(&mut st);
                let mag = ((x & 0xFFFF) as f32 / 65536.0 - 0.5) * scale * if x >> 28 == 0 { 40.0 } else { 1.0 };
                v[r * kq + c] = if r == 5 { 0 } else { (mag.to_bits() >> 16) as u16 };
            }
        }
    }
    let (q4, s4, u4) = (alloc(rows * kq / 2), alloc(rows * kq / 16), alloc(rows * 4));
    let (q8, s8) = (alloc(rows * kq), alloc(rows * kq / 32));
    k.quantize_nvfp4_fouroversix(&s, rows as u32, d(&src), kq as i32, d(&q4), d(&s4), d(&u4)).unwrap();
    k.quantize_mxfp8(&s, rows as u32, d(&src), kq as i32, d(&q8), d(&s8)).unwrap();
    s.synchronize().unwrap();
    let (mut bad4, mut bad8, mut picks4) = (0usize, 0usize, 0usize);
    unsafe {
        let sv = src.as_host_slice::<u16>();
        let (gq4, gs4, gu4) = (q4.as_host_slice::<u8>(), s4.as_host_slice::<u8>(), u4.as_host_slice::<f32>());
        let (gq8, gs8) = (q8.as_host_slice::<u8>(), s8.as_host_slice::<u8>());
        for r in 0..rows {
            let x: Vec<f32> = sv[r * kq..(r + 1) * kq].iter().map(|&b| bf(b)).collect();
            let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            let unit = amax / 1536.0;
            assert_eq!(gu4[r].to_bits(), unit.to_bits(), "row {r} unit");
            for b in 0..kq / 16 {
                let (qr, sr) = fos_block_ref(&x[b * 16..b * 16 + 16], unit);
                let gs = gs4[r * kq / 16 + b];
                if gs != e4m3_rne(x[b * 16..b * 16 + 16].iter().fold(0f32, |m, v| m.max(v.abs())) / (6.0 * unit)) {
                    picks4 += 1;
                }
                let mut ok = gs == sr;
                for i in 0..16 {
                    let byte = gq4[r * kq / 2 + b * 8 + i / 2];
                    let g = if i % 2 == 0 { byte & 0xF } else { byte >> 4 };
                    ok &= e2m1_val(g) == e2m1_val(qr[i]);
                }
                if !ok {
                    if bad4 < 4 {
                        let gq: Vec<u8> = (0..16).map(|i| { let byte = gq4[r * kq / 2 + b * 8 + i / 2]; if i % 2 == 0 { byte & 0xF } else { byte >> 4 } }).collect();
                        println!("mismatch r={r} b={b} unit={unit:e} gpu s={gs:#x} q={gq:?} ref s={sr:#x} q={qr:?} x={:?}", &x[b * 16..b * 16 + 16]);
                    }
                    bad4 += 1;
                }
            }
            for b in 0..kq / 32 {
                let blk = &x[b * 32..b * 32 + 32];
                let bmax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
                let mut e = -127i32;
                if bmax > 0.0 {
                    while 448.0 * 2f32.powi(e) < bmax {
                        e += 1;
                    }
                }
                let mut ok = gs8[r * kq / 32 + b] == (e + 127) as u8;
                for i in 0..32 {
                    let want = e4m3_rne(blk[i] * 2f32.powi(-e));
                    let got = gq8[r * kq + b * 32 + i];
                    ok &= e4m3_val(want) == e4m3_val(got);
                }
                if !ok {
                    bad8 += 1;
                }
            }
        }
    }
    println!("quantizers: nvfp4 fouroversix blocks bad={bad4}/{} (chose /4 scale in {picks4}), mxfp8 blocks bad={bad8}/{}", rows * kq / 16, rows * kq / 32);
    assert_eq!(bad4 + bad8, 0);

    // 2. Native GEMMs vs CPU on the same quantized operands.
    for mxfp8 in [false, true] {
        let (e_n, hidden, inter, m) = (16usize, 256usize, 128usize, 100usize);
        let rows13 = 2 * inter;
        let mut rng = 4242u32;
        let wbyte = |r: &mut u32| -> u8 {
            let b = (xorshift(r) & 0xFF) as u8;
            if mxfp8 && (b & 0x7F) == 0x7F { b ^ 1 } else { b }
        };
        let wdiv = if mxfp8 { 1 } else { 2 };
        let sdiv = if mxfp8 { 32 } else { 16 };
        let mut w13 = alloc(e_n * rows13 * hidden / wdiv);
        let mut s13 = alloc(e_n * rows13 * hidden / sdiv);
        let mut w2 = alloc(e_n * hidden * inter / wdiv);
        let mut s2 = alloc(e_n * hidden * inter / sdiv);
        unsafe {
            for b in w13.as_host_slice_mut::<u8>()[..e_n * rows13 * hidden / wdiv].iter_mut() {
                *b = wbyte(&mut rng);
            }
            for b in w2.as_host_slice_mut::<u8>()[..e_n * hidden * inter / wdiv].iter_mut() {
                *b = wbyte(&mut rng);
            }
            for b in s13.as_host_slice_mut::<u8>()[..e_n * rows13 * hidden / sdiv].iter_mut() {
                *b = if mxfp8 { 120 + (xorshift(&mut rng) % 6) as u8 } else { 0x30 + (xorshift(&mut rng) % 16) as u8 };
            }
            for b in s2.as_host_slice_mut::<u8>()[..e_n * hidden * inter / sdiv].iter_mut() {
                *b = if mxfp8 { 120 + (xorshift(&mut rng) % 6) as u8 } else { 0x30 + (xorshift(&mut rng) % 16) as u8 };
            }
        }
        let (mut amax13, mut amax2, mut denom) = (alloc(e_n * 4), alloc(e_n * 4), alloc(16));
        let mut x = alloc(m * hidden * 2);
        fill_bf16(&mut x, m * hidden, 77);
        let (mut ids, mut wts) = (alloc(m * 8 * 4), alloc(m * 8 * 4));
        unsafe {
            for (i, v) in amax13.as_host_slice_mut::<f32>()[..e_n].iter_mut().enumerate() {
                *v = 1.0 + 0.1 * i as f32;
            }
            for (i, v) in amax2.as_host_slice_mut::<f32>()[..e_n].iter_mut().enumerate() {
                *v = 2.0 - 0.05 * i as f32;
            }
            denom.as_host_slice_mut::<f32>()[0] = 448.0 * 6.0;
            let (idv, wv) = (ids.as_host_slice_mut::<i32>(), wts.as_host_slice_mut::<f32>());
            for t in 0..m {
                let mut picked = Vec::new();
                while picked.len() < 8 {
                    // Skewed routing: several experts exceed one 64-slot work item.
                    let e = ((xorshift(&mut rng) % 64) as usize % e_n.min(1 + (xorshift(&mut rng) % e_n as u32) as usize)) as i32;
                    if !picked.contains(&e) {
                        picked.push(e);
                    }
                }
                for j in 0..8 {
                    idv[t * 8 + j] = picked[j];
                    wv[t * 8 + j] = 0.05 + (xorshift(&mut rng) % 100) as f32 / 400.0;
                }
            }
        }
        let max_work = InklingKernels::moe_native_max_work(e_n, m);
        let (sorted, work, nw) = (alloc(m * 8 * 4), alloc(max_work * 16), alloc(4));
        let (xq, xs, xu) = (alloc(m * hidden), alloc(m * hidden / 16), alloc(m * 4));
        let act = alloc(m * 8 * inter * 2);
        let (aq, as_, au) = (alloc(m * 8 * inter), alloc(m * 8 * inter / 16), alloc(m * 8 * 4));
        let part = alloc(m * 8 * hidden * 2);
        k.moe_group_experts_native(&s, d(&ids), m as i32, e_n as i32, d(&sorted), d(&work), d(&nw)).unwrap();
        if mxfp8 {
            k.quantize_mxfp8(&s, m as u32, d(&x), hidden as i32, d(&xq), d(&xs)).unwrap();
            k.moe_w13_native(&s, true, max_work as u32, d(&xq), d(&xs), 0, d(&w13), d(&s13), 0, 0, d(&sorted), d(&work), d(&nw), d(&wts), hidden as i32, inter as i32, 0.0, 0.0, d(&act)).unwrap();
            k.quantize_mxfp8(&s, (m * 8) as u32, d(&act), inter as i32, d(&aq), d(&as_)).unwrap();
            k.moe_w2_native(&s, true, max_work as u32, d(&aq), d(&as_), 0, d(&w2), d(&s2), 0, 0, d(&sorted), d(&work), d(&nw), hidden as i32, inter as i32, d(&part)).unwrap();
        } else {
            k.quantize_nvfp4_fouroversix(&s, m as u32, d(&x), hidden as i32, d(&xq), d(&xs), d(&xu)).unwrap();
            k.moe_w13_native(&s, false, max_work as u32, d(&xq), d(&xs), d(&xu), d(&w13), d(&s13), d(&amax13), d(&denom), d(&sorted), d(&work), d(&nw), d(&wts), hidden as i32, inter as i32, 0.0, 0.0, d(&act)).unwrap();
            k.quantize_nvfp4_fouroversix(&s, (m * 8) as u32, d(&act), inter as i32, d(&aq), d(&as_), d(&au)).unwrap();
            k.moe_w2_native(&s, false, max_work as u32, d(&aq), d(&as_), d(&au), d(&w2), d(&s2), d(&amax2), d(&denom), d(&sorted), d(&work), d(&nw), hidden as i32, inter as i32, d(&part)).unwrap();
        }
        s.synchronize().unwrap();
        // Dequantize a [rows][kk] quantized matrix (row-scaled for NVFP4).
        let deq = |q: &[u8], sc: &[u8], unit: Option<&[f32]>, r: usize, kk: usize| -> Vec<f64> {
            (0..kk)
                .map(|c| {
                    if mxfp8 {
                        e4m3_val(q[r * kk + c]) as f64 * 2f64.powi(sc[r * kk / 32 + c / 32] as i32 - 127)
                    } else {
                        let byte = q[r * kk / 2 + c / 2];
                        let n = if c % 2 == 0 { byte & 0xF } else { byte >> 4 };
                        e2m1_val(n) as f64 * e4m3_val(sc[r * kk / 16 + c / 16]) as f64 * unit.map_or(1.0, |u| u[r] as f64)
                    }
                })
                .collect()
        };
        let (mut a_ref, mut a_got, mut p_ref, mut p_got) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        unsafe {
            let (idv, wv) = (ids.as_host_slice::<i32>(), wts.as_host_slice::<f32>());
            let (xqv, xsv, xuv) = (xq.as_host_slice::<u8>(), xs.as_host_slice::<u8>(), xu.as_host_slice::<f32>());
            let (aqv, asv, auv) = (aq.as_host_slice::<u8>(), as_.as_host_slice::<u8>(), au.as_host_slice::<f32>());
            let (w13v, s13v, w2v, s2v) = (w13.as_host_slice::<u8>(), s13.as_host_slice::<u8>(), w2.as_host_slice::<u8>(), s2.as_host_slice::<u8>());
            let (am13, am2, den) = (amax13.as_host_slice::<f32>(), amax2.as_host_slice::<f32>(), denom.as_host_slice::<f32>()[0]);
            let actv = act.as_host_slice::<u16>();
            let partv: Vec<f32> = part.as_host_slice::<u16>()[..m * 8 * hidden].iter().map(|&b| bf(b)).collect();
            for sl in 0..m * 8 {
                let e = idv[sl] as usize;
                let t = sl / 8;
                let xr = deq(xqv, xsv, if mxfp8 { None } else { Some(xuv) }, t, hidden);
                let gs13 = if mxfp8 { 1.0 } else { am13[e] as f64 / den as f64 };
                for j in 0..inter {
                    let mut gu = [0f64; 2];
                    for (h, g) in gu.iter_mut().enumerate() {
                        let wr = deq(w13v, s13v, None, e * rows13 + 2 * j + h, hidden);
                        *g = xr.iter().zip(&wr).map(|(a, b)| a * b).sum::<f64>() * gs13;
                    }
                    let sig = 1.0 / (1.0 + (-gu[0]).exp());
                    a_ref.push((gu[0] * sig * gu[1] * wv[sl] as f64) as f32);
                    a_got.push(bf(actv[sl * inter + j]));
                }
                let ar = deq(aqv, asv, if mxfp8 { None } else { Some(auv) }, sl, inter);
                let gs2 = if mxfp8 { 1.0 } else { am2[e] as f64 / den as f64 };
                for r in 0..hidden {
                    let wr = deq(w2v, s2v, None, e * hidden + r, inter);
                    p_ref.push((ar.iter().zip(&wr).map(|(a, b)| a * b).sum::<f64>() * gs2) as f32);
                    p_got.push(partv[sl * hidden + r]);
                }
            }
        }
        let (ra, _) = rel_err(&a_got, &a_ref);
        let (rp, wp) = rel_err(&p_got, &p_ref);
        println!("native {} gemm: num_work={} w13 act rel rms={ra:.2e}, w2 part rel rms={rp:.2e} worst={wp:.2e} (bf16 outputs)",
            if mxfp8 { "mxfp8" } else { "nvfp4" }, unsafe { nw.as_host_slice::<i32>()[0] });
        assert!(ra < 4e-3 && rp < 4e-3, "native gemm mismatch");
    }
}

/// Speed of one MoE layer at Inkling shapes (128 experts, top-8, hidden 2304, inter 1152):
/// BF16-MMA prefill MoE vs native block-scaled (quantizers included), NVFP4 and MXFP8.
/// Also reports the end-to-end output deviation between the two (activation quantization).
#[test]
#[ignore]
fn kbench_moe_native_speed() {
    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let k = InklingKernels::load().unwrap();
    let s = CudaStream::new().unwrap();
    let d = |b: &DeviceBuffer| b.as_device_ptr();
    let alloc = |n: usize| DeviceBuffer::alloc_managed(n.max(16)).unwrap();
    let (e_n, hidden, inter) = (128usize, 2304usize, 1152usize);
    let rows13 = 2 * inter;
    for m in [512usize, 2048, 4096] {
        for mxfp8 in [false, true] {
            let mut rng = 777u32;
            let wdiv = if mxfp8 { 1 } else { 2 };
            let sdiv = if mxfp8 { 32 } else { 16 };
            // Weights in plain device memory (like the engine's), filled from the host.
            let mk = |n: usize, rng: &mut u32, f: &dyn Fn(u32) -> u8| {
                let host: Vec<u8> = (0..n).map(|_| f(xorshift(rng))).collect();
                let mut b = if std::env::var("KB_MANAGED").is_ok() { alloc(n) } else { DeviceBuffer::alloc(n).unwrap() };
                b.copy_from_host(&host, &s).unwrap();
                s.synchronize().unwrap();
                b
            };
            let wf = |x: u32| -> u8 {
                let b = (x & 0xFF) as u8;
                if mxfp8 { b & 0xB7 } else { b } // small-magnitude e4m3 / any e2m1
            };
            let sf = |x: u32| -> u8 { if mxfp8 { 118 + (x % 4) as u8 } else { 0x28 + (x % 16) as u8 } };
            let w13 = mk(e_n * rows13 * hidden / wdiv, &mut rng, &wf);
            let s13 = mk(e_n * rows13 * hidden / sdiv, &mut rng, &sf);
            let w2 = mk(e_n * hidden * inter / wdiv, &mut rng, &wf);
            let s2 = mk(e_n * hidden * inter / sdiv, &mut rng, &sf);
            let (mut amax, mut denom) = (alloc(e_n * 4), alloc(16));
            let mut x = alloc(m * hidden * 2);
            fill_bf16(&mut x, m * hidden, 5);
            unsafe {
                for v in x.as_host_slice_mut::<u16>()[..m * hidden].iter_mut() {
                    *v = (f32::from_bits((*v as u32) << 16) - 1.0).to_bits().wrapping_shr(16) as u16;
                }
            }
            let (mut ids, mut wts) = (alloc(m * 32), alloc(m * 32));
            unsafe {
                for v in amax.as_host_slice_mut::<f32>()[..e_n].iter_mut() {
                    *v = 3.0;
                }
                denom.as_host_slice_mut::<f32>()[0] = 448.0 * 6.0;
                let (idv, wv) = (ids.as_host_slice_mut::<i32>(), wts.as_host_slice_mut::<f32>());
                for t in 0..m {
                    let mut picked: Vec<i32> = Vec::new();
                    while picked.len() < 8 {
                        let e = (xorshift(&mut rng) % e_n as u32) as i32;
                        if !picked.contains(&e) {
                            picked.push(e);
                        }
                    }
                    for j in 0..8 {
                        idv[t * 8 + j] = picked[j];
                        wv[t * 8 + j] = 0.125;
                    }
                }
            }
            let max_work = InklingKernels::moe_mma_max_work(e_n, m) as u32;
            let (sorted, work, nw) = (alloc(m * 32), alloc(max_work as usize * 16), alloc(4));
            let nmax_work = InklingKernels::moe_native_max_work(e_n, m) as u32;
            let (nsorted, nwork, nnw) = (alloc(m * 32), alloc(nmax_work as usize * 16), alloc(4));
            k.moe_group_experts_native(&s, d(&ids), m as i32, e_n as i32, d(&nsorted), d(&nwork), d(&nnw)).unwrap();
            let (act, part_a, part_b) = (alloc(m * 8 * inter * 2), alloc(m * 8 * hidden * 4), alloc(m * 8 * hidden * 2));
            let (out_a, out_b) = (alloc(m * hidden * 2), alloc(m * hidden * 2));
            let (xq, xs, xu) = (alloc(m * hidden), alloc(m * hidden / 16), alloc(m * 4));
            let (aq, as_, au) = (alloc(m * 8 * inter), alloc(m * 8 * inter / 16), alloc(m * 32));
            let (amx, dnm) = if mxfp8 { (0, 0) } else { (d(&amax), d(&denom)) };
            k.moe_group_experts_mma(&s, d(&ids), m as i32, e_n as i32, d(&sorted), d(&work), d(&nw)).unwrap();
            let bf16_path = || {
                k.moe_w13_mma(&s, mxfp8, max_work, d(&x), d(&w13), d(&s13), amx, dnm, d(&sorted), d(&work), d(&nw), d(&wts), hidden as i32, inter as i32, 0.0, 0.0, d(&act)).unwrap();
                k.moe_w2_mma(&s, mxfp8, max_work, d(&act), d(&w2), d(&s2), amx, dnm, d(&sorted), d(&work), d(&nw), hidden as i32, inter as i32, d(&part_a)).unwrap();
                k.moe_w2_reduce(&s, d(&part_a), 0, m as i32, hidden as i32, d(&out_a)).unwrap();
            };
            let native_path = || {
                if mxfp8 {
                    k.quantize_mxfp8(&s, m as u32, d(&x), hidden as i32, d(&xq), d(&xs)).unwrap();
                } else {
                    k.quantize_nvfp4_fouroversix(&s, m as u32, d(&x), hidden as i32, d(&xq), d(&xs), d(&xu)).unwrap();
                }
                k.moe_w13_native(&s, mxfp8, nmax_work, d(&xq), d(&xs), d(&xu), d(&w13), d(&s13), amx, dnm, d(&nsorted), d(&nwork), d(&nnw), d(&wts), hidden as i32, inter as i32, 0.0, 0.0, d(&act)).unwrap();
                if mxfp8 {
                    k.quantize_mxfp8(&s, (m * 8) as u32, d(&act), inter as i32, d(&aq), d(&as_)).unwrap();
                } else {
                    k.quantize_nvfp4_fouroversix(&s, (m * 8) as u32, d(&act), inter as i32, d(&aq), d(&as_), d(&au)).unwrap();
                }
                k.moe_w2_native(&s, mxfp8, nmax_work, d(&aq), d(&as_), d(&au), d(&w2), d(&s2), amx, dnm, d(&nsorted), d(&nwork), d(&nnw), hidden as i32, inter as i32, d(&part_b)).unwrap();
                k.moe_w2_reduce_bf16parts(&s, d(&part_b), m as u32, hidden as i32, d(&out_b)).unwrap();
            };
            bf16_path();
            native_path();
            s.synchronize().unwrap();
            let bfv = |b: &DeviceBuffer| -> Vec<f32> { unsafe { b.as_host_slice::<u16>()[..m * hidden].iter().map(|&v| f32::from_bits((v as u32) << 16)).collect() } };
            let (pa, pb) = (bfv(&out_a), bfv(&out_b));
            let dot: f64 = pa.iter().zip(&pb).map(|(a, b)| *a as f64 * *b as f64).sum();
            let na: f64 = pa.iter().map(|a| (*a as f64).powi(2)).sum();
            let nb: f64 = pb.iter().map(|a| (*a as f64).powi(2)).sum();
            let t_bf = time(&s, 5, bf16_path);
            let t_nq = time(&s, 5, native_path);
            let tq = time(&s, 5, || {
                if mxfp8 {
                    k.quantize_mxfp8(&s, (m * 8) as u32, d(&act), inter as i32, d(&aq), d(&as_)).unwrap();
                } else {
                    k.quantize_nvfp4_fouroversix(&s, (m * 8) as u32, d(&act), inter as i32, d(&aq), d(&as_), d(&au)).unwrap();
                }
            });
            let t_bf13 = time(&s, 5, || {
                k.moe_w13_mma(&s, mxfp8, max_work, d(&x), d(&w13), d(&s13), amx, dnm, d(&sorted), d(&work), d(&nw), d(&wts), hidden as i32, inter as i32, 0.0, 0.0, d(&act)).unwrap();
            });
            let t_nq13 = time(&s, 5, || {
                k.moe_w13_native(&s, mxfp8, nmax_work, d(&xq), d(&xs), d(&xu), d(&w13), d(&s13), amx, dnm, d(&nsorted), d(&nwork), d(&nnw), d(&wts), hidden as i32, inter as i32, 0.0, 0.0, d(&act)).unwrap();
            });
            let t_nq2 = time(&s, 5, || {
                k.moe_w2_native(&s, mxfp8, nmax_work, d(&aq), d(&as_), d(&au), d(&w2), d(&s2), amx, dnm, d(&nsorted), d(&nwork), d(&nnw), hidden as i32, inter as i32, d(&part_b)).unwrap();
            });
            println!("   w13: bf16 {t_bf13:.3} native {t_nq13:.3} | w2+reduce: bf16 {:.3} | native w2 {t_nq2:.3}", t_bf - t_bf13);
            println!(
                "moe {} m={m}: bf16-mma {t_bf:.3} ms, native {t_nq:.3} ms (act quantizer {tq:.3} ms) -> {:.2}x; moe-out cosine={:.5}",
                if mxfp8 { "mxfp8" } else { "nvfp4" }, t_bf / t_nq, dot / (na.sqrt() * nb.sqrt())
            );
        }
    }
}

/// Shared-KV verify attention v2 vs v1 (`attention_gqa_flash_splitk_tree_f32`): partials
/// byte-identical for M = 1..8, chain and tree visibility, global contexts of 2K / 8K / 16K,
/// a wrapped sliding-window ring and a short context; then v1 / v2 time per call at M = 8.
#[test]
#[ignore]
fn kbench_verify_attn_v2_bitexact() {
    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let k = InklingKernels::load().unwrap();
    let s = CudaStream::new().unwrap();
    let d = |b: &DeviceBuffer| b.as_device_ptr();
    let alloc = |n: usize| DeviceBuffer::alloc_managed(n.max(16)).unwrap();
    let (hq, hkv, hd, rel_extent, splits) = (24usize, 8usize, 128usize, 1024usize, 12i32);
    let kv_dim = hkv * hd;
    let scale = (hd as f32).powf(-0.5);
    let mut qa = alloc(8 * hq * hd * 2);
    let mut rel = alloc(8 * hq * rel_extent * 2);
    fill_bf16(&mut qa, 8 * hq * hd, 131);
    fill_bf16(&mut rel, 8 * hq * rel_extent, 132);
    let mut bp = alloc(4);
    let part = 8 * hq * splits as usize;
    let (po_a, pm_a, pl_a) = (alloc(part * 128 * 4), alloc(part * 4), alloc(part * 4));
    let (po_b, pm_b, pl_b) = (alloc(part * 128 * 4), alloc(part * 4), alloc(part * 4));
    let mut meta = alloc(TREE_META_INTS * 4);
    let trees: Vec<Vec<i32>> = vec![vec![-1, 0, 1, 2, 3, 4, 5, 6], vec![-1, 0, 1, 2, 3, 2, 5, 6], vec![-1, 0, 0, 2, 3, 4, 5, 6], vec![-1, 0, 1, 1]];
    let mut checked = 0usize;
    for (window, cap, base) in [(-1i32, 2100usize, 2048i32), (-1, 8300, 8192), (-1, 16400, 16000), (1024, 1031, 5000), (-1, 64, 3)] {
        let mut kc = DeviceBuffer::alloc(cap * kv_dim * 2).unwrap();
        let mut vc = DeviceBuffer::alloc(cap * kv_dim * 2).unwrap();
        {
            let mut hk = alloc(cap * kv_dim * 2);
            fill_bf16(&mut hk, cap * kv_dim, 141 + cap as u32);
            kc.copy_from_host(unsafe { &hk.as_host_slice::<u8>()[..cap * kv_dim * 2] }, &s).unwrap();
            fill_bf16(&mut hk, cap * kv_dim, 142 + cap as u32);
            vc.copy_from_host(unsafe { &hk.as_host_slice::<u8>()[..cap * kv_dim * 2] }, &s).unwrap();
            s.synchronize().unwrap();
        }
        unsafe { bp.as_host_slice_mut::<i32>()[0] = base };
        let run = |v2: bool, m: i32, tree: u64, po: u64, pm: u64, pl: u64| {
            k.set_attn_v2(v2);
            k.attention_gqa_flash_splitk_tree(&s, m, d(&qa), d(&kc), d(&vc), d(&rel), d(&bp), hq as i32, hkv as i32, rel_extent as i32, window, cap as i32, splits, scale, po, pm, pl, tree).unwrap();
        };
        let mut cases: Vec<(i32, u64)> = (1..=8).map(|m| (m, 0u64)).collect();
        for t in &trees {
            cases.push((t.len() as i32, u64::MAX));
        }
        let mut tree_i = 0;
        for (m, tree_flag) in cases {
            let tree = if tree_flag == u64::MAX {
                let tm = tree_meta(&trees[tree_i]).unwrap();
                tree_i += 1;
                unsafe { meta.as_host_slice_mut::<i32>()[..TREE_META_INTS].copy_from_slice(&tm) };
                d(&meta)
            } else {
                0
            };
            run(false, m, tree, d(&po_a), d(&pm_a), d(&pl_a));
            run(true, m, tree, d(&po_b), d(&pm_b), d(&pl_b));
            s.synchronize().unwrap();
            let n = m as usize * hq * splits as usize;
            unsafe {
                let diff_o = po_a.as_host_slice::<u32>()[..n * 128].iter().zip(&po_b.as_host_slice::<u32>()[..n * 128]).filter(|(a, b)| a != b).count();
                let diff_m = pm_a.as_host_slice::<u32>()[..n].iter().zip(&pm_b.as_host_slice::<u32>()[..n]).filter(|(a, b)| a != b).count();
                let diff_l = pl_a.as_host_slice::<u32>()[..n].iter().zip(&pl_b.as_host_slice::<u32>()[..n]).filter(|(a, b)| a != b).count();
                assert_eq!(diff_o + diff_m + diff_l, 0, "window={window} base={base} m={m} tree={}: {diff_o}/{diff_m}/{diff_l} differing words", tree != 0);
            }
            checked += 1;
        }
        let t1 = time(&s, 20, || run(false, 8, 0, d(&po_a), d(&pm_a), d(&pl_a)));
        let t2 = time(&s, 20, || run(true, 8, 0, d(&po_b), d(&pm_b), d(&pl_b)));
        let t1b = time(&s, 20, || run(false, 2, 0, d(&po_a), d(&pm_a), d(&pl_a)));
        let t2b = time(&s, 20, || run(true, 2, 0, d(&po_b), d(&pm_b), d(&pl_b)));
        println!("attn window={window} ctx={base}: M=8 v1 {:.1} us v2 {:.1} us ({:.2}x) | M=2 v1 {:.1} us v2 {:.1} us ({:.2}x)",
            t1 * 1e3, t2 * 1e3, t1 / t2, t1b * 1e3, t2b * 1e3, t1b / t2b);
    }
    k.set_attn_v2(true);
    println!("verify attention v2: {checked} cases, 0 differing bytes");
}

/// Paged global KV vs a contiguous cache: rows scattered over shuffled 64-token pages
/// (kv_rows_copy), new rows written with kv_cache_write_paged vs kv_cache_write_batch, then
/// attention partials compared byte for byte (M = 1..8 chain and a token tree, 2K / 8K /
/// 32K contexts); plus time per call.
#[test]
#[ignore]
fn kbench_paged_attention_bitexact() {
    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let k = InklingKernels::load().unwrap();
    let s = CudaStream::new().unwrap();
    let d = |b: &DeviceBuffer| b.as_device_ptr();
    let alloc = |n: usize| DeviceBuffer::alloc_managed(n.max(16)).unwrap();
    let (hq, hkv, hd, rel_extent, splits) = (24usize, 8usize, 128usize, 1024usize, 12i32);
    let kv_dim = hkv * hd;
    let scale = (hd as f32).powf(-0.5);
    let mut qa = alloc(8 * hq * hd * 2);
    let mut rel = alloc(8 * hq * rel_extent * 2);
    let mut newk = alloc(8 * kv_dim * 2);
    let mut newv = alloc(8 * kv_dim * 2);
    fill_bf16(&mut qa, 8 * hq * hd, 231);
    fill_bf16(&mut rel, 8 * hq * rel_extent, 232);
    fill_bf16(&mut newk, 8 * kv_dim, 233);
    fill_bf16(&mut newv, 8 * kv_dim, 234);
    let mut bp = alloc(4);
    let part = 8 * hq * splits as usize;
    let (po_a, pm_a, pl_a) = (alloc(part * 128 * 4), alloc(part * 4), alloc(part * 4));
    let (po_b, pm_b, pl_b) = (alloc(part * 128 * 4), alloc(part * 4), alloc(part * 4));
    let mut meta = alloc(TREE_META_INTS * 4);
    let tm = tree_meta(&[-1, 0, 1, 1, 3, 4, 3, 6]).unwrap();
    unsafe { meta.as_host_slice_mut::<i32>()[..TREE_META_INTS].copy_from_slice(&tm) };
    let mut rng = 4321u32;
    let mut checked = 0;
    for ctx_len in [2048usize, 8192, 32768] {
        let cap = ctx_len + 64;
        let pages = cap.div_ceil(KV_PAGE_TOKENS);
        let pool_pages = pages + 37;
        // Contiguous reference cache.
        let mut kc = DeviceBuffer::alloc(cap * kv_dim * 2).unwrap();
        let mut vc = DeviceBuffer::alloc(cap * kv_dim * 2).unwrap();
        {
            let mut hk = alloc(cap * kv_dim * 2);
            fill_bf16(&mut hk, cap * kv_dim, 241 + ctx_len as u32);
            kc.copy_from_host(unsafe { &hk.as_host_slice::<u8>()[..cap * kv_dim * 2] }, &s).unwrap();
            fill_bf16(&mut hk, cap * kv_dim, 242 + ctx_len as u32);
            vc.copy_from_host(unsafe { &hk.as_host_slice::<u8>()[..cap * kv_dim * 2] }, &s).unwrap();
        }
        let kp = DeviceBuffer::alloc(pool_pages * KV_PAGE_TOKENS * kv_dim * 2).unwrap();
        let vp = DeviceBuffer::alloc(pool_pages * KV_PAGE_TOKENS * kv_dim * 2).unwrap();
        // Shuffled page table.
        let mut perm: Vec<i32> = (0..pool_pages as i32).collect();
        for i in (1..perm.len()).rev() {
            let j = (xorshift(&mut rng) as usize) % (i + 1);
            perm.swap(i, j);
        }
        let mut pt = alloc(pages * 4);
        unsafe { pt.as_host_slice_mut::<i32>()[..pages].copy_from_slice(&perm[..pages]) };
        k.kv_rows_copy(&s, d(&kc), d(&vc), cap as i32, 0, d(&kp), d(&vp), 1, d(&pt), 0, ctx_len as u32, kv_dim as i32).unwrap();
        unsafe { bp.as_host_slice_mut::<i32>()[0] = ctx_len as i32 };
        // New rows at ctx_len .. ctx_len + 8 through both write paths.
        k.kv_cache_write_batch(&s, d(&newk), d(&newv), d(&kc), d(&vc), d(&bp), 8, kv_dim as i32, cap as i32).unwrap();
        k.kv_cache_write_paged(&s, d(&newk), d(&newv), d(&kp), d(&vp), d(&bp), 8, kv_dim as i32, d(&pt)).unwrap();
        // Round trip: paged rows back to a contiguous copy must equal the reference.
        let kb = DeviceBuffer::alloc(cap * kv_dim * 2).unwrap();
        let vb = DeviceBuffer::alloc(cap * kv_dim * 2).unwrap();
        k.kv_rows_copy(&s, d(&kp), d(&vp), 1, d(&pt), d(&kb), d(&vb), cap as i32, 0, 0, (ctx_len + 8) as u32, kv_dim as i32).unwrap();
        s.synchronize().unwrap();
        let n = (ctx_len + 8) * kv_dim * 2;
        let (mut a, mut b) = (vec![0u8; n], vec![0u8; n]);
        kc.copy_to_host(&mut a, &s).unwrap();
        kb.copy_to_host(&mut b, &s).unwrap();
        assert!(a == b, "paged K rows differ at ctx {ctx_len}");
        vc.copy_to_host(&mut a, &s).unwrap();
        vb.copy_to_host(&mut b, &s).unwrap();
        assert!(a == b, "paged V rows differ at ctx {ctx_len}");
        for (m, tree) in (1..=8).map(|m| (m, 0u64)).chain(std::iter::once((8, d(&meta)))) {
            k.set_attn_v2(true);
            k.attention_gqa_flash_splitk_tree(&s, m, d(&qa), d(&kc), d(&vc), d(&rel), d(&bp), hq as i32, hkv as i32, rel_extent as i32, -1, cap as i32, splits, scale, d(&po_a), d(&pm_a), d(&pl_a), tree).unwrap();
            k.attention_gqa_flash_splitk_paged(&s, m, d(&qa), d(&kp), d(&vp), d(&rel), d(&bp), hq as i32, hkv as i32, rel_extent as i32, -1, 1, splits, scale, d(&po_b), d(&pm_b), d(&pl_b), tree, d(&pt)).unwrap();
            s.synchronize().unwrap();
            let n = m as usize * hq * splits as usize;
            unsafe {
                let diff = po_a.as_host_slice::<u32>()[..n * 128].iter().zip(&po_b.as_host_slice::<u32>()[..n * 128]).filter(|(x, y)| x != y).count()
                    + pm_a.as_host_slice::<u32>()[..n].iter().zip(&pm_b.as_host_slice::<u32>()[..n]).filter(|(x, y)| x != y).count()
                    + pl_a.as_host_slice::<u32>()[..n].iter().zip(&pl_b.as_host_slice::<u32>()[..n]).filter(|(x, y)| x != y).count();
                assert_eq!(diff, 0, "ctx={ctx_len} m={m} tree={}: {diff} differing words", tree != 0);
            }
            checked += 1;
        }
        let tc_ = time(&s, 20, || {
            k.attention_gqa_flash_splitk_tree(&s, 8, d(&qa), d(&kc), d(&vc), d(&rel), d(&bp), hq as i32, hkv as i32, rel_extent as i32, -1, cap as i32, splits, scale, d(&po_a), d(&pm_a), d(&pl_a), 0).unwrap();
        });
        let tp = time(&s, 20, || {
            k.attention_gqa_flash_splitk_paged(&s, 8, d(&qa), d(&kp), d(&vp), d(&rel), d(&bp), hq as i32, hkv as i32, rel_extent as i32, -1, 1, splits, scale, d(&po_b), d(&pm_b), d(&pl_b), 0, d(&pt)).unwrap();
        });
        println!("paged attention ctx={ctx_len}: contiguous {:.1} us, paged {:.1} us (M=8)", tc_ * 1e3, tp * 1e3);
    }
    println!("paged attention: {checked} cases, 0 differing bytes; paged KV write + row copy round trip identical");
}

#[test]
#[ignore = "needs a GB10 GPU"]
fn kbench_qwen35_projection() {
    use bare_cuda::qwen35_kernels::{ProjectionOutput, ProjectionWeights, Qwen35Kernels};

    fn upload(src: &[u8]) -> DeviceBuffer {
        let buf = DeviceBuffer::alloc(src.len()).unwrap();
        bare_cuda::copy_to_device_sync(buf.as_device_ptr(), src).unwrap();
        buf
    }

    fn check_bytes(label: &str, got: &[u8], expected: &[u8]) {
        assert_eq!(got.len(), expected.len());
        if let Some(i) = got.iter().zip(expected).position(|(a, b)| a != b) {
            panic!("{label}: byte {i}, got {:02x}, expected {:02x}", got[i], expected[i]);
        }
    }

    // Keep the kernel address aligned; check both immediately adjacent guards
    // after synchronization. Quantized rows and scales share one scratch extent.
    const GUARD: usize = 256;
    fn guarded(bytes: usize) -> DeviceBuffer {
        let mut buf = DeviceBuffer::alloc_managed(GUARD + bytes + GUARD).unwrap();
        unsafe { buf.as_host_slice_mut::<u8>() }.fill(0xa5);
        buf
    }
    fn checked_payload<'a>(label: &str, buf: &'a DeviceBuffer) -> &'a [u8] {
        let bytes = unsafe { buf.as_host_slice::<u8>() };
        let end = bytes.len() - GUARD;
        check_bytes(label, &bytes[..GUARD], &[0xa5; GUARD]);
        check_bytes(label, &bytes[end..], &[0xa5; GUARD]);
        &bytes[GUARD..end]
    }

    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let stream = CudaStream::new().unwrap();
    let kernels = Qwen35Kernels::load().unwrap();
    let check = |label: &str, mut data: &[u8], packed: bool, logits: bool, swap: bool, interleaved: bool| {
        let [m, n, k] = std::array::from_fn(|_| {
            u32::from_le_bytes(data.split_off(..4).unwrap().try_into().unwrap()) as usize
        });
        let input_global = upload(data.split_off(..4).unwrap());
        let weight_global = upload(data.split_off(..4).unwrap());
        let input = data.split_off(..m * k * 2).unwrap();
        let x = upload(input);
        let row_bytes = if packed { k / 2 } else { k };
        let weight_bytes = data.split_off(..n * row_bytes).unwrap();
        let w = if interleaved {
            assert!(n.is_multiple_of(8) && row_bytes.is_multiple_of(16));
            let mut tiled = Vec::with_capacity(weight_bytes.len());
            for tile in weight_bytes.chunks_exact(8 * row_bytes) {
                for col in (0..row_bytes).step_by(16) {
                    for row in tile.chunks_exact(row_bytes) {
                        tiled.extend_from_slice(&row[col..col + 16]);
                    }
                }
            }
            upload(&tiled)
        } else if swap {
            upload(&weight_bytes.iter().map(|b| b.rotate_left(4)).collect::<Vec<_>>())
        } else {
            upload(weight_bytes)
        };
        let scales = upload(data.split_off(..n * if packed { k / 16 } else { 2 }).unwrap());
        let weights = if packed {
            ProjectionWeights::Nvfp4 {
                packed: w.as_device_ptr(),
                block_scale: scales.as_device_ptr(),
                input_global_scale: input_global.as_device_ptr(),
                weight_global_scale: weight_global.as_device_ptr(),
            }
        } else {
            ProjectionWeights::Fp8 { weight: w.as_device_ptr(), channel_scale: scales.as_device_ptr() }
        };
        let scale_bytes = if packed { k / 16 } else { 4 };
        let aq = data.split_off(..m * row_bytes).unwrap();
        let a_scales = data.split_off(..m * scale_bytes).unwrap();
        let batch = data.split_off(..m * n * 2).unwrap();
        let single = data.split_off(..n * 2).unwrap();
        assert!(data.is_empty());
        for (rows, expected) in [(1, single), (m, batch)] {
            let scratch = guarded(weights.scratch_bytes(rows as u32, k as u32));
            let out = guarded(rows * n * if logits { 4 } else { 2 });
            let out_ptr = out.as_device_ptr() + GUARD as u64;
            let output = if logits {
                ProjectionOutput::LogitsF32(out_ptr)
            } else {
                ProjectionOutput::Bf16(out_ptr)
            };
            unsafe {
                let project = if interleaved { Qwen35Kernels::project_interleaved } else { Qwen35Kernels::project };
                project(&kernels, &stream, x.as_device_ptr(), weights, rows as u32, k as u32,
                                n as u32, scratch.as_device_ptr() + GUARD as u64, output).unwrap();
            }
            stream.synchronize().unwrap();
            let scratch = checked_payload("projection scratch guard", &scratch);
            let (q, s) = scratch.split_at(rows * row_bytes);
            check_bytes(&format!("{label} m={rows} activation scales"), s, &a_scales[..rows * scale_bytes]);
            check_bytes(&format!("{label} m={rows} packed activations"), q, &aq[..q.len()]);
            let got = checked_payload("projection output guard", &out);
            if logits {
                let expected_f32: Vec<_> = expected.as_chunks::<2>().0.iter()
                    .flat_map(|b| [0, 0, b[0], b[1]]).collect();
                check_bytes(label, got, &expected_f32);
            } else if swap {
                assert_ne!(got, expected, "fixture did not detect swapped nibbles");
            } else {
                check_bytes(label, got, expected);
            }
        }
        println!("{label}: m=1,{m}, n={n}, k={k}");
        // A caller can select its chunk independently of context. CUDA grid.y's
        // 65535-block limit must not be a token limit. Reuse the oracle's
        // first token/channel and check every row, including the final tile.
        if label == "NVFP4" && !interleaved {
            let rows = 65_537;
            let x = upload(&input[..k * 2].repeat(rows));
            let scratch = guarded(weights.scratch_bytes(rows as u32, k as u32));
            let out = guarded(2 * rows);
            unsafe {
                kernels.project(&stream, x.as_device_ptr(), weights, rows as u32, k as u32,
                                1, scratch.as_device_ptr() + GUARD as u64,
                                ProjectionOutput::Bf16(out.as_device_ptr() + GUARD as u64)).unwrap();
            }
            stream.synchronize().unwrap();
            checked_payload("tall projection scratch guard", &scratch);
            check_bytes("tall partial NVFP4 tile", checked_payload("tall projection output guard", &out), &single[..2].repeat(rows));
        }
    };
    let nvfp4 = include_bytes!("fixtures/qwen35/nvfp4.bin");
    let fp8 = include_bytes!("fixtures/qwen35/fp8.bin");
    // Both checked-in fixtures are narrower than a paired tile. Exercise two
    // full tiles with distinct weights, using the checked row-major path as oracle.
    for (packed, fixture) in [(true, nvfp4.as_slice()), (false, fp8.as_slice())] {
        let n = 256usize;
        let k = 128usize;
        let m = 19usize;
        let row_bytes = if packed { k / 2 } else { k };
        let input = upload(&fixture[20..20 + m * k * 2]);
        let ig = upload(&fixture[12..16]);
        let wg = upload(&fixture[16..20]);
        let scale_bytes = if packed { vec![0x38; n * k / 16] } else { [0x80, 0x3f].repeat(n) };
        let scales = upload(&scale_bytes);
        let mut rng = 42u32;
        let logical: Vec<u8> = (0..n * row_bytes).map(|_| {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (rng >> 24) as u8 & 0xbf // finite FP8 values
        }).collect();
        let row_major = upload(&logical);
        let mut paired = Vec::with_capacity(logical.len());
        for tile in logical.chunks_exact(128 * row_bytes) {
            for col in (0..row_bytes).step_by(32) {
                for row in tile.chunks_exact(row_bytes) {
                    for lane in (0..16).step_by(4) {
                        let at = col + lane;
                        paired.extend_from_slice(&row[at..at + 4]);
                        paired.extend_from_slice(&row[at + 16..at + 20]);
                    }
                }
            }
        }
        let paired = upload(&paired);
        for rows in [1, m as u32] {
            for wide in [false, true] {
                let run = |matrix: &DeviceBuffer, use_paired: bool| {
                    let weights = if packed {
                        ProjectionWeights::Nvfp4 { packed: matrix.as_device_ptr(), block_scale: scales.as_device_ptr(),
                            input_global_scale: ig.as_device_ptr(), weight_global_scale: wg.as_device_ptr() }
                    } else {
                        ProjectionWeights::Fp8 { weight: matrix.as_device_ptr(), channel_scale: scales.as_device_ptr() }
                    };
                    let scratch = guarded(weights.scratch_bytes(rows, k as u32));
                    let out = guarded(rows as usize * n * if wide {4} else {2});
                    let ptr = out.as_device_ptr() + GUARD as u64;
                    let output = if wide {ProjectionOutput::LogitsF32(ptr)} else {ProjectionOutput::Bf16(ptr)};
                    let project = if use_paired {Qwen35Kernels::project_paired} else {Qwen35Kernels::project};
                    unsafe { project(&kernels, &stream, input.as_device_ptr(), weights, rows, k as u32, n as u32,
                                     scratch.as_device_ptr() + GUARD as u64, output).unwrap(); }
                    stream.synchronize().unwrap();
                    checked_payload("paired comparison scratch", &scratch);
                    checked_payload("paired comparison output", &out).to_vec()
                };
                check_bytes("paired vs row-major", &run(&paired, true), &run(&row_major, false));
            }
        }
    }
    for interleaved in [false, true] {
        check("NVFP4", nvfp4, true, false, false, interleaved);
        check("FP8", fp8, false, false, false, interleaved);
        check("FP8 logits", fp8, false, true, false, interleaved);
    }
    check("NVFP4 swapped nibbles (negative control)", nvfp4, true, false, true, false);
    if let Some(dir) = std::env::var_os("BARE_QWEN35_PROJECTIONS") {
        for (name, packed, logits) in [
            ("lower-mlp", true, false), ("upper-mlp", false, false), ("lm-head", false, true)
        ] {
            let bytes = std::fs::read(std::path::Path::new(&dir).join(format!("{name}.bin"))).unwrap();
            for interleaved in [false, true] {
                check(name, &bytes, packed, logits, false, interleaved);
            }
        }
    }
}

#[test]
#[ignore = "needs a GB10 GPU"]
fn qwen35_packed_attention_matches_unpacked_appends() {
    use bare_cuda::qwen35_kernels::{AttentionCache, AttentionNorm, Qwen35Kernels};

    const ROWS: usize = 260;
    const Q: usize = 24 * 256;
    const KV: usize = 4 * 256;
    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let stream = CudaStream::new().unwrap();
    let kernels = Qwen35Kernels::load().unwrap();
    let mut fixture = &include_bytes!("fixtures/qwen35/attention.bin")[..];
    let mut upload = |bytes, copies| {
        let data = fixture.split_off(..bytes).unwrap().repeat(copies);
        let buf = DeviceBuffer::alloc(data.len()).unwrap();
        bare_cuda::copy_to_device_sync(buf.as_device_ptr(), &data).unwrap();
        buf
    };
    let scales = upload(4, 1);
    let qw = upload(512, 1);
    let kw = upload(512, 1);
    let norm = AttentionNorm {
        q_weight: qw.as_device_ptr(),
        k_weight: kw.as_device_ptr(),
        eps: 1e-6,
        rope_theta: 10_000_000.,
    };
    // Repeat the fixture's four projected rows. The long batches cross a
    // split-width boundary and end in a partial stripe. At 4576 + 64, the
    // last 128-query tile crosses the end of the packed planes, with only
    // 4 KiB of scratch left after V (less than one 16 KiB stripe).
    let qg = upload(4 * 4 * Q, ROWS / 4);
    let k = upload(4 * 2 * KV, ROWS / 4);
    let v = upload(4 * 2 * KV, ROWS / 4);
    for (base, rows) in [(257, ROWS), (2048, 64), (4576, 64), (16_387, ROWS)] {
        let scratch =
            DeviceBuffer::alloc(Qwen35Kernels::attention_scratch_bytes(rows as u32)).unwrap();
        let capacity = base + rows;
        let planes = [0, 1].map(|plane| {
            let mut buf = DeviceBuffer::alloc_managed(capacity * KV).unwrap();
            let host = unsafe { buf.as_host_slice_mut::<u8>() };
            for (i, byte) in host[..base * KV].iter_mut().enumerate() {
                // Finite E4M3 values that vary across stripes and channels.
                *byte = ((i / KV + i * (plane + 1)) % 121) as u8;
            }
            buf
        });
        let cache = AttentionCache {
            key: planes[0].as_device_ptr(),
            value: planes[1].as_device_ptr(),
            k_scale: scales.as_device_ptr(),
            v_scale: scales.as_device_ptr() + 2,
            capacity: capacity as u32,
        };
        let append = |batch: usize| {
            let out = DeviceBuffer::alloc_managed(rows * 2 * Q).unwrap();
            for row in (0..rows).step_by(batch) {
                unsafe {
                    kernels.full_attention(
                        &stream,
                        qg.as_device_ptr() + (row * 4 * Q) as u64,
                        k.as_device_ptr() + (row * 2 * KV) as u64,
                        v.as_device_ptr() + (row * 2 * KV) as u64,
                        norm,
                        cache,
                        (base + row) as u32,
                        batch.min(rows - row) as u32,
                        scratch.as_device_ptr(),
                        out.as_device_ptr() + (row * 2 * Q) as u64,
                    )
                }
                .unwrap();
            }
            stream.synchronize().unwrap();
            unsafe { out.as_host_slice::<u16>() }.to_vec()
        };
        // 52-row appends use the unpacked kernel with the same absolute positions.
        let reference = append(52);
        assert!(append(1) == reference, "decode attention differs at base {base}");
        let packed = append(rows);
        if let Some(i) = packed.iter().zip(reference).position(|(a, b)| *a != b) {
            panic!(
                "packed attention differs at token {}, channel {}",
                base + i / Q,
                i % Q
            );
        }
    }
}

#[test]
#[ignore = "needs a GB10 GPU"]
fn kbench_qwen35_full_attention() {
    check_qwen35_full_attention(
        include_bytes!("fixtures/qwen35/attention.bin"),
        &[0, 3, 63, 131_068],
        2,
    );
    if let Some(path) = std::env::var_os("BARE_QWEN35_ATTENTION_BOUNDARY") {
        check_qwen35_full_attention(&std::fs::read(path).unwrap(), &[255], 255);
    }
}

fn check_qwen35_full_attention(mut fixture: &[u8], bases: &[usize], prefix_rows: usize) {
    use bare_cuda::qwen35_kernels::{AttentionCache, AttentionNorm, Qwen35Kernels};

    const ROWS: usize = 4;
    const Q: usize = 24 * 256;
    const KV: usize = 4 * 256;
    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let stream = CudaStream::new().unwrap();
    let kernels = Qwen35Kernels::load().unwrap();
    let mut take = |n: usize| fixture.split_off(..n).unwrap();
    let upload = |src: &[u8]| {
        let b = DeviceBuffer::alloc(src.len()).unwrap();
        bare_cuda::copy_to_device_sync(b.as_device_ptr(), src).unwrap();
        b
    };
    let scales = upload(take(4));
    let qw = upload(take(512));
    let kw = upload(take(512));
    let norm = AttentionNorm {
        q_weight: qw.as_device_ptr(),
        k_weight: kw.as_device_ptr(),
        eps: 1e-6,
        rope_theta: 10_000_000.,
    };
    let qg = upload(take(ROWS * 4 * Q));
    let k = upload(take(ROWS * 2 * KV));
    let v = upload(take(ROWS * 2 * KV));
    let prefixes = [take(prefix_rows * KV), take(prefix_rows * KV)];
    let widen = |s: &[u8]| {
        s.as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
            .collect::<Vec<_>>()
    };
    for &base in bases {
        // The large-context fixture stores two runs. The boundary fixture
        // stores every prefix row independently.
        let prefix_index = |row: usize| match prefix_rows {
            2 => usize::from(row >= base / 2),
            n if n == base => row,
            _ => panic!("prefix fixture has {prefix_rows} rows for base {base}"),
        };
        let expected = [take(ROWS * KV), take(ROWS * KV)];
        let ideal = widen(take(ROWS * 2 * Q));
        let flash = widen(take(ROWS * 2 * Q));
        let xqa = widen(take(ROWS * 2 * Q));
        let stats = |a: &[f32], b: &[f32]| {
            let mut max = 0f32;
            let mut sum = 0f64;
            for (&a, &b) in a.iter().zip(b) {
                assert!(a.is_finite() && b.is_finite());
                let diff = (a - b).abs();
                max = max.max(diff);
                sum += f64::from(diff);
            }
            (max, sum / a.len() as f64)
        };
        let prefill_variation = stats(&ideal, &flash);
        let decode_variation = stats(&ideal, &xqa);
        let shape_variation = stats(&flash, &xqa);
        let budget = (
            prefill_variation
                .0
                .max(decode_variation.0)
                .max(shape_variation.0),
            prefill_variation
                .1
                .max(decode_variation.1)
                .max(shape_variation.1),
        );
        let mut batch = Vec::new();
        for chunks in [&[4][..], &[2, 1, 1], &[1, 1, 1, 1]] {
            let capacity = base + ROWS;
            let planes = prefixes.map(|prefix| {
                let mut b = DeviceBuffer::alloc_managed(capacity * KV).unwrap();
                let host = unsafe { b.as_host_slice_mut::<u8>() };
                for (i, dst) in host[..base * KV].as_chunks_mut::<KV>().0.iter_mut().enumerate() {
                    let start = prefix_index(i) * KV;
                    dst.copy_from_slice(&prefix[start..start + KV]);
                }
                host[base * KV..].fill(0x7f);
                b
            });
            let cache = AttentionCache {
                key: planes[0].as_device_ptr(),
                value: planes[1].as_device_ptr(),
                k_scale: scales.as_device_ptr(),
                v_scale: scales.as_device_ptr() + 2,
                capacity: capacity as u32,
            };
            let out = DeviceBuffer::alloc_managed(ROWS * 2 * Q).unwrap();
            let scratch = DeviceBuffer::alloc(Qwen35Kernels::attention_scratch_bytes(
                *chunks.iter().max().unwrap() as u32,
            ))
            .unwrap();
            let call = |row: usize, pos: usize, count: usize| unsafe {
                kernels.full_attention(
                    &stream,
                    qg.as_device_ptr() + (row * 4 * Q) as u64,
                    k.as_device_ptr() + (row * 2 * KV) as u64,
                    v.as_device_ptr() + (row * 2 * KV) as u64,
                    norm,
                    cache,
                    pos as u32,
                    count as u32,
                    scratch.as_device_ptr(),
                    out.as_device_ptr() + (row * 2 * Q) as u64,
                )
            };
            assert!(call(0, capacity, 1).is_err());
            assert!(call(0, u32::MAX as usize, 2).is_err());
            assert!(call(0, base, 0).is_err());
            let mut row = 0;
            for &count in chunks {
                call(row, base + row, count).unwrap();
                stream.synchronize().unwrap();
                row += count;
                for (plane, (b, reference)) in planes.iter().zip(expected).enumerate() {
                    let host = unsafe { b.as_host_slice::<u8>() };
                    let appended = &host[base * KV..(base + row) * KV];
                    if let Some(i) = appended.iter().zip(reference).position(|(a, b)| a != b) {
                        panic!(
                            "base={base} plane={plane} appended byte {i}: {} vs {}",
                            appended[i], reference[i]
                        );
                    }
                    assert!(host[(base + row) * KV..].iter().all(|&b| b == 0x7f));
                }
            }
            for (b, prefix) in planes.iter().zip(prefixes) {
                let host = unsafe { b.as_host_slice::<u8>() };
                for (i, token) in host[..base * KV].as_chunks::<KV>().0.iter().enumerate() {
                    let start = prefix_index(i) * KV;
                    assert_eq!(token, &prefix[start..start + KV]);
                }
            }
            let bytes = unsafe { out.as_host_slice::<u8>() };
            if batch.is_empty() {
                let got = widen(bytes);
                let error = stats(&got, &ideal);
                let prefill_error = stats(&got, &flash);
                let decode_error = stats(&got, &xqa);
                println!("base={base}: max/mean vs dense {error:?}, FlashInfer {prefill_error:?}, XQA {decode_error:?}; ref envelope {budget:?}");
                if prefix_rows == base {
                    for row in 0..ROWS {
                        let r = row * Q..(row + 1) * Q;
                        let dense_error = stats(&got[r.clone()], &ideal[r.clone()]);
                        let dense_limit = stats(&flash[r.clone()], &ideal[r.clone()]);
                        println!("visible={} vs dense {:?}, vs XQA {:?}", base + row + 1,
                            dense_error, stats(&got[r.clone()], &xqa[r]));
                        assert!(dense_error.0 <= dense_limit.0 && dense_error.1 <= dense_limit.1);
                    }
                }
                assert!(error.0 <= prefill_variation.0 && error.1 <= prefill_variation.1);
                for (max, mean) in [prefill_error, decode_error] {
                    assert!(max <= budget.0 && mean <= budget.1);
                }
                if base < 4 {
                    assert_eq!(decode_error.0, 0.0, "single-tile XQA oracle");
                }
                if base == 0 {
                    assert_eq!(&got[..Q], &ideal[..Q], "one visible key: exact gated V");
                }
                batch.extend_from_slice(bytes);
            } else {
                assert!(bytes == batch, "chunking changed output at base={base}");
            }
            if base == 131_068 && chunks.iter().all(|&count| count == chunks[0]) {
                let count = chunks[0];
                call(0, base, count).unwrap(); // migrate managed pages before timing
                let ms = time(&stream, 8, || call(0, base, count).unwrap());
                println!("base={base} rows={count}: {ms:.3} ms/append (one layer)");
            }
        }
    }
    assert!(fixture.is_empty());
}

#[test]
#[ignore = "requires GB10 for prefill vs decode delta comparison"]
fn qwen35_delta_tail_matches_decode() {
    use bare_cuda::qwen35_kernels::{DeltaInputs, DeltaState, DeltaWeights, Qwen35Kernels};

    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let stream = CudaStream::new().unwrap();
    let kernels = Qwen35Kernels::load().unwrap();
    let input = |n: usize, seed: usize| {
        let host: Vec<u8> = (0..n)
            .flat_map(|i| {
                let f = ((i * 13 + i / 11 + seed) % 79) as f32 - 39.;
                (((f / 256.).to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        let buf = DeviceBuffer::alloc(host.len()).unwrap();
        bare_cuda::copy_to_device_sync(buf.as_device_ptr(), &host).unwrap();
        buf
    };
    // At 79 rows the gate projection has 15 rows left and recurrence has 7.
    const ROWS: usize = 79;
    let x = input(ROWS * 5120, 1);
    let wa = input(48 * 5120, 2);
    let wb = input(48 * 5120, 3);
    // Channel zero sums the inputs. In each 32-row block, cancel 1 and -1
    // before adding 2^-26, first within lane 0 and then across lanes 0/16.
    // Reversing either reduction loses the small term even before BF16 rounding.
    let bf16 = |v: f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
    bare_cuda::copy_to_device_sync(wa.as_device_ptr(), &bf16(1.).repeat(5120)).unwrap();
    let small = bf16(2.0f32.powi(-26));
    let mut rows = vec![[0; 2]; 2 * 5120];
    for (row, negative, tiny) in [(0, 32, 64), (1, 16, 1)] {
        rows[row * 5120] = bf16(1.);
        rows[row * 5120 + negative] = bf16(-1.);
        rows[row * 5120 + tiny] = small;
    }
    for offset in [0, 32 * 5120 * 2] {
        bare_cuda::copy_to_device_sync(x.as_device_ptr() + offset, rows.as_flattened()).unwrap();
    }
    let qkv = input(ROWS * 10240, 4);
    let z = input(ROWS * 6144, 5);
    let conv = input(10240 * 4, 6);
    let log = input(48, 7);
    let bias = input(48, 8);
    let norm = input(128, 9);
    let weights = DeltaWeights {
        conv: conv.as_device_ptr(),
        a_log: log.as_device_ptr(),
        dt_bias: bias.as_device_ptr(),
        norm: norm.as_device_ptr(),
        eps: 1e-6,
    };
    let scratch = DeviceBuffer::alloc(Qwen35Kernels::delta_scratch_bytes(ROWS as u32)).unwrap();
    let initial_matrix = (0..6144 * 128)
        .flat_map(|i| (((i % 31) as f32 - 15.) / 128.).to_le_bytes())
        .collect::<Vec<_>>();
    let run = |chunk: usize, total: usize, snapshots: [Option<DeltaState>; 3]| {
        // Distinct initial contents expose skipped output rows.
        let a = input(ROWS * 48, chunk);
        let b = input(ROWS * 48, chunk + 1);
        let out = input(ROWS * 6144, chunk + 2);
        let matrix = DeviceBuffer::alloc(initial_matrix.len()).unwrap();
        bare_cuda::copy_to_device_sync(matrix.as_device_ptr(), &initial_matrix).unwrap();
        let history = input(3 * 10240, 10);
        let state = DeltaState {
            matrix: matrix.as_device_ptr(),
            history: history.as_device_ptr(),
        };
        for start in (0..total).step_by(chunk) {
            let rows = (total - start).min(chunk) as u32;
            let at =
                |buf: &DeviceBuffer, width: usize| buf.as_device_ptr() + (start * width * 2) as u64;
            let inputs = DeltaInputs {
                qkv: at(&qkv, 10240),
                z: at(&z, 6144),
                a: at(&a, 48),
                b: at(&b, 48),
            };
            unsafe {
                kernels
                    .delta_ab(
                        &stream,
                        rows,
                        at(&x, 5120),
                        wa.as_device_ptr(),
                        wb.as_device_ptr(),
                        inputs.a,
                        inputs.b,
                    )
                    .unwrap();
                kernels
                    .delta_checkpoint(
                        &stream,
                        inputs,
                        weights,
                        state,
                        rows,
                        scratch.as_device_ptr(),
                        at(&out, 6144),
                        snapshots,
                    )
                    .unwrap();
            }
        }
        stream.synchronize().unwrap();
        [a, b, out, matrix, history].map(|buf| {
            let mut bytes = vec![0; buf.len_bytes()];
            bare_cuda::copy_from_device_sync(&mut bytes, buf.as_device_ptr()).unwrap();
            bytes
        })
    };
    let decode = run(1, ROWS, [None; 3]);
    for row in [0, 1, 32, 33] {
        let start = row * 48 * 2;
        assert_eq!(decode[0][start..start + 2], small);
    }
    let matrix = DeviceBuffer::alloc(initial_matrix.len()).unwrap();
    let history = DeviceBuffer::alloc(3 * 10240 * 2).unwrap();
    let third = DeltaState {
        matrix: matrix.as_device_ptr(),
        history: history.as_device_ptr(),
    };
    for (chunk, snapshot) in [
        (32, None),
        (65, None),
        (72, None),
        (ROWS, None),
        (ROWS, Some(third)),
    ] {
        let names = ["a", "b", "output", "matrix", "history"];
        let result = run(chunk, ROWS, [None, None, snapshot]);
        for ((name, actual), expected) in names.into_iter().zip(result).zip(&decode) {
            assert!(
                &actual == expected,
                "delta {name} differs for chunk {chunk}"
            );
        }
    }
    // A checkpoint is relative to the whole call, not the seven-row tail.
    let [_, _, _, m, h] = run(1, 3, [None; 3]);
    for (buf, expected) in [(matrix, m), (history, h)] {
        let mut bytes = vec![0; buf.len_bytes()];
        bare_cuda::copy_from_device_sync(&mut bytes, buf.as_device_ptr()).unwrap();
        assert!(bytes == expected, "wrong state at the third token");
    }
}

#[test]
#[ignore = "GB10; optionally set BARE_QWEN35_DELTA to the pinned layer fixture directory"]
fn kbench_qwen35_delta() {
    use std::collections::BTreeMap;

    use bare_cuda::qwen35_kernels::{
        DeltaInputs, DeltaState, DeltaWeights, ProjectionOutput, ProjectionWeights, Qwen35Kernels,
    };

    const H: usize = 48;
    const D: usize = 128;
    const K: usize = 16 * D;
    const V: usize = H * D;
    const C: usize = 2 * K + V;
    const T: usize = 9;
    const LENGTHS: [usize; 5] = [1, 3, 4, 5, T];

    fn bf(x: f32) -> u16 {
        let bits = x.to_bits();
        ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    }
    fn widen(x: u16) -> f32 {
        f32::from_bits(u32::from(x) << 16)
    }
    fn words(v: &[u16]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
    fn floats(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    // Independent scalar recurrence. Embed six distinct 5x4 matrices in the
    // actual layout so a transposition or cyclic (instead of grouped) K-head
    // expansion changes the answer. All other matrix entries remain zero.
    fn tiny() -> BTreeMap<String, Vec<u8>> {
        let mut data = BTreeMap::new();
        let sample =
            |i: usize, salt: usize| bf((((i * 13 + salt * 23 + i / 5) % 79) as f32 - 38.) / 51.);
        let mut qkv = vec![0; T * C];
        let mut history = vec![0; 3 * C];
        let mut state = vec![0f32; V * D];
        let mut channels = Vec::new();
        for kh in 0..2 {
            for d in 0..4 {
                channels.extend([kh * D + d, K + kh * D + d]);
            }
        }
        for h in 0..6 {
            for v in 0..5 {
                channels.push(2 * K + h * D + v);
                for k in 0..4 {
                    let i = (h * D + v) * D + k;
                    state[i] = (i % 29) as f32 * 0.0012345 - 0.019;
                }
            }
        }
        for &c in &channels {
            for r in 0..T {
                qkv[r * C + c] = sample(r * C + c, 1);
            }
            for r in 0..3 {
                history[r * C + c] = sample(r * C + c, 2);
            }
        }
        let field = |n, salt| (0..n).map(|i| sample(i, salt)).collect::<Vec<_>>();
        let conv = field(C * 4, 4);
        let a = field(T * H, 5);
        let b = field(T * H, 6);
        let alog = field(H, 7);
        let bias = field(H, 8);
        let z = field(T * V, 9);
        let norm = field(D, 10);
        for (name, tensor) in [
            ("qkv", &qkv),
            ("a", &a),
            ("b", &b),
            ("alog", &alog),
            ("bias", &bias),
            ("z", &z),
            ("norm", &norm),
            ("conv", &conv),
            ("history.0", &history),
        ] {
            data.insert(name.into(), words(tensor));
        }
        data.insert("state.0".into(), floats(&state));
        let mut output = vec![0; T * V];
        let f = |x| f64::from(widen(x));
        for row in 0..T {
            let raw = &qkv[row * C..][..C];
            let mut filtered = vec![0.; C];
            for &c in &channels {
                let samples = [history[c], history[C + c], history[2 * C + c], raw[c]];
                let x: f64 = samples
                    .iter()
                    .enumerate()
                    .map(|(tap, &s)| f(bf(widen(s) * widen(conv[4 * c + tap]))))
                    .sum();
                filtered[c] = f(bf((x / (1. + (-x).exp())) as f32));
            }
            history.copy_within(C.., 0);
            history[2 * C..].copy_from_slice(raw);
            for h in 0..6 {
                let head = (h / 3) * D;
                let normalized = |offset: usize| {
                    let x = &filtered[offset + head..][..4];
                    let length = (1e-6 + x.iter().map(|v| v * v).sum::<f64>()).sqrt();
                    x.iter().map(|v| v / length).collect::<Vec<_>>()
                };
                let q = normalized(0);
                let k = normalized(K);
                let dt = (f(a[row * H + h]) + f(bias[h])).exp().ln_1p();
                let decay = (-f(alog[h]).exp() * dt).exp();
                let beta = 1. / (1. + (-f(b[row * H + h])).exp());
                let mut core = [0.; 5];
                for (v, y) in core.iter_mut().enumerate() {
                    let s = &mut state[(h * D + v) * D..][..4];
                    let prediction = k
                        .iter()
                        .zip(s.iter())
                        .map(|(k, s)| k * decay * f64::from(*s))
                        .sum::<f64>();
                    let correction = beta * (filtered[2 * K + h * D + v] - prediction);
                    for (s, k) in s.iter_mut().zip(&k) {
                        *s = (decay * f64::from(*s) + correction * k) as f32;
                    }
                    let dot = q.iter().zip(s).map(|(q, s)| q * f64::from(*s)).sum::<f64>();
                    *y = f(bf((dot / (D as f64).sqrt()) as f32));
                }
                let rms = (core.iter().map(|v| v * v).sum::<f64>() / D as f64 + 1e-6).sqrt();
                for (v, y) in core.iter().enumerate() {
                    let index = row * V + h * D + v;
                    let gate = f(z[index]);
                    output[index] = bf((y / rms * f(norm[v]) * gate / (1. + (-gate).exp())) as f32);
                }
            }
            let n = row + 1;
            if LENGTHS.contains(&n) {
                data.insert(format!("state.{n}"), floats(&state));
                data.insert(format!("history.{n}"), words(&history));
            }
        }
        data.insert("gated".into(), words(&output));
        data
    }

    let dev = CudaDevice::get(0).unwrap();
    let _ctx = CudaContext::primary(&dev).unwrap();
    let stream = CudaStream::new().unwrap();
    let kernels = Qwen35Kernels::load().unwrap();
    let run = |read: &dyn Fn(&str) -> Vec<u8>, real| {
        let rows = if real { 65 } else { T };
        // Check every raw file extent before exposing device addresses.
        let upload = |name, bytes| {
            let host = read(name);
            assert_eq!(host.len(), bytes, "{name}");
            let buf = DeviceBuffer::alloc(bytes).unwrap();
            bare_cuda::copy_to_device_sync(buf.as_device_ptr(), &host).unwrap();
            buf
        };
        let download = |buf: &DeviceBuffer, bytes| {
            let mut dst = vec![0u8; bytes];
            buf.copy_to_host(&mut dst, &stream).unwrap();
            stream.synchronize().unwrap();
            dst
        };
        let qkv = upload("qkv", rows * C * 2);
        let z = upload("z", rows * V * 2);
        let a = upload("a", rows * H * 2);
        let b = upload("b", rows * H * 2);
        let conv = upload("conv", C * 4 * 2);
        let alog = upload("alog", H * 2);
        let bias = upload("bias", H * 2);
        let norm = upload("norm", D * 2);
        let weights = DeltaWeights {
            conv: conv.as_device_ptr(),
            a_log: alog.as_device_ptr(),
            dt_bias: bias.as_device_ptr(),
            norm: norm.as_device_ptr(),
            eps: 1e-6,
        };
        let scratch = DeviceBuffer::alloc(Qwen35Kernels::delta_scratch_bytes(rows as u32)).unwrap();
        let out = DeviceBuffer::alloc(rows * V * 2).unwrap();
        let output = read("gated");
        assert_eq!(output.len(), rows * V * 2);
        let call = |matrix: &DeviceBuffer, history: &DeviceBuffer, start: usize, rows: usize| {
            let address =
                |buf: &DeviceBuffer, stride| buf.as_device_ptr() + (start * stride * 2) as u64;
            unsafe {
                kernels.delta(
                    &stream,
                    DeltaInputs {
                        qkv: address(&qkv, C),
                        z: address(&z, V),
                        a: address(&a, H),
                        b: address(&b, H),
                    },
                    weights,
                    DeltaState {
                        matrix: matrix.as_device_ptr(),
                        history: history.as_device_ptr(),
                    },
                    rows as u32,
                    scratch.as_device_ptr(),
                    address(&out, V),
                )
            }
        };
        let seeded = || (upload("state.0", V * D * 4), upload("history.0", 3 * C * 2));
        let poison = vec![0xff; out.len_bytes()];
        for n in LENGTHS.into_iter().chain(real.then_some(rows)) {
            let expected_matrix = read(&format!("state.{n}"));
            let expected_history = read(&format!("history.{n}"));
            assert_eq!(expected_matrix.len(), V * D * 4);
            let mut baseline = None;
            for split in 0..=n {
                let (matrix, history) = seeded();
                bare_cuda::copy_to_device_sync(out.as_device_ptr(), &poison).unwrap();
                // 0 = one chunk; n = all single-token decode; otherwise every binary split.
                if split == n {
                    for r in 0..n {
                        call(&matrix, &history, r, 1).unwrap();
                    }
                } else {
                    if split != 0 {
                        call(&matrix, &history, 0, split).unwrap();
                    }
                    call(&matrix, &history, split, n - split).unwrap();
                }
                let y = download(&out, n * V * 2);
                let s = download(&matrix, V * D * 4);
                let hist = download(&history, 3 * C * 2);
                assert!(hist == expected_history, "history length={n} split={split}");
                if let Some((first_y, first_s)) = &baseline {
                    assert!(
                        &y == first_y && &s == first_s,
                        "split-dependent result {n}/{split}"
                    );
                } else {
                    for (i, (x, r)) in y
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(output.as_chunks::<2>().0)
                        .enumerate()
                    {
                        let got = widen(u16::from_le_bytes(*x));
                        let expected = widen(u16::from_le_bytes(*r));
                        assert_eq!(got, expected, "gated output {i} length={n}");
                    }
                    let mut max_error = 0f32;
                    for (x, r) in s
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(expected_matrix.as_chunks::<4>().0)
                    {
                        let diff = (f32::from_le_bytes(*x) - f32::from_le_bytes(*r)).abs();
                        assert!(diff <= 2e-6, "matrix diff {diff} length {n}");
                        max_error = max_error.max(diff);
                    }
                    println!("real={real} n={n}: max state error {max_error:e}");
                    if real {
                        assert!(s == expected_matrix, "vLLM FP32 matrix length={n}");
                        assert!(y == output[..n * V * 2], "vLLM BF16 gated length={n}");
                    }
                    baseline = Some((y, s));
                }
            }
        }
        if real {
            let w = upload("out_w", 5120 * V);
            let scale = upload("out_scale", 5120 * 2);
            let projection = ProjectionWeights::Fp8 {
                weight: w.as_device_ptr(),
                channel_scale: scale.as_device_ptr(),
            };
            let projected = DeviceBuffer::alloc(rows * 5120 * 2).unwrap();
            assert!(scratch.len_bytes() >= projection.scratch_bytes(rows as u32, V as u32));
            unsafe {
                kernels
                    .project(
                        &stream,
                        out.as_device_ptr(),
                        projection,
                        rows as u32,
                        V as u32,
                        5120,
                        scratch.as_device_ptr(),
                        ProjectionOutput::Bf16(projected.as_device_ptr()),
                    )
                    .unwrap();
            }
            assert!(
                download(&projected, projected.len_bytes()) == read("projected"),
                "out_proj"
            );
        }
        let (mut matrix, mut history) = seeded();
        assert!(call(&matrix, &history, 0, 0).is_err());
        call(&matrix, &history, 0, 4).unwrap(); // A
        let collect_b = |matrix: &DeviceBuffer, history: &DeviceBuffer, poison: u16| {
            // Distinct BF16 NaN sentinels detect skipped stores even if the same
            // lanes are skipped on fresh and reset. Only overwrite B's five rows.
            stream.synchronize().unwrap();
            let b_start = out.as_device_ptr() + (4 * V * 2) as u64;
            bare_cuda::copy_to_device_sync(b_start, &poison.to_le_bytes().repeat(5 * V)).unwrap();
            call(matrix, history, 4, 5).unwrap();
            let b = download(&out, T * V * 2)[4 * V * 2..].to_vec();
            assert!(b.as_chunks::<2>().0.iter().all(|w| *w != poison.to_le_bytes()), "unwritten B output");
            (
                b,
                download(matrix, V * D * 4),
                download(history, 3 * C * 2),
            )
        };
        let continued = collect_b(&matrix, &history, 0x7fc1);
        let (mut fresh_m, mut fresh_h) = (
            DeviceBuffer::alloc(V * D * 4).unwrap(),
            DeviceBuffer::alloc(3 * C * 2).unwrap(),
        );
        fresh_m.memset_zero(&stream).unwrap();
        fresh_h.memset_zero(&stream).unwrap();
        let fresh = collect_b(&fresh_m, &fresh_h, 0x7fc2);
        assert!(continued.0 != fresh.0, "nonzero state must affect prompt B");
        matrix.memset_zero(&stream).unwrap();
        history.memset_zero(&stream).unwrap();
        assert!(collect_b(&matrix, &history, 0x7fc3) == fresh, "reset vs fresh");
        for n in [1, rows] {
            let ms = time(&stream, 20, || call(&matrix, &history, 0, n).unwrap());
            println!("real={real}: {ms:.4} ms / {n}-row chunk");
        }
    };
    let synthetic = tiny();
    run(&|key| synthetic[key].clone(), false);
    if let Some(dir) = std::env::var_os("BARE_QWEN35_DELTA") {
        run(
            &|name| std::fs::read(std::path::Path::new(&dir).join(name)).unwrap(),
            true,
        );
    }
}
