//! Micro-benchmarks for the hot kernels (run explicitly):
//! `cargo test -p bare-cuda --release --test kbench -- --ignored --nocapture`

use bare_cuda::kernels::{
    AttnResSources, GemmSegsDesc, InklingKernels, SegVariant, GEMM_MAX_SEGS,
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
    for i in 0..specs.len() {
        let (n, _) = specs[i];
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
    for i in 0..srcs {
        sources.ptrs[i] = src_bufs[i].as_device_ptr();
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
