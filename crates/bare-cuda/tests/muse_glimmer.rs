use bare_cuda::muse_glimmer_kernels::{Attention, FastProjection, KvFormat, MuseGlimmerKernels};
use bare_cuda::{
    copy_from_device_sync, copy_to_device_sync, CudaContext, CudaDevice, CudaStream, DeviceBuffer,
};

fn buffer(values: &[f32]) -> DeviceBuffer {
    let b = DeviceBuffer::alloc(2 * values.len()).unwrap();
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    copy_to_device_sync(b.as_device_ptr(), &bytes).unwrap();
    b
}
fn buffer_u8(bytes: &[u8]) -> DeviceBuffer {
    let b = DeviceBuffer::alloc(bytes.len()).unwrap();
    copy_to_device_sync(b.as_device_ptr(), bytes).unwrap();
    b
}
/// Deterministic xorshift bytes.
fn random_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed | 1;
    (0..n.div_ceil(8))
        .flat_map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x.to_le_bytes()
        })
        .take(n)
        .collect()
}
fn random(n: usize) -> DeviceBuffer {
    buffer_u8(&random_bytes(n, 0x9e3779b97f4a7c15))
}
fn read(b: &DeviceBuffer, bytes: usize) -> Vec<u8> {
    let mut v = vec![0; bytes];
    copy_from_device_sync(&mut v, b.as_device_ptr()).unwrap();
    v
}
/// Best of `n` runs in milliseconds.
fn timed(s: &CudaStream, n: usize, mut f: impl FnMut()) -> f64 {
    (0..n)
        .map(|_| {
            s.synchronize().unwrap();
            let t = std::time::Instant::now();
            f();
            s.synchronize().unwrap();
            t.elapsed().as_secs_f64() * 1e3
        })
        .fold(f64::INFINITY, f64::min)
}
fn first(b: &DeviceBuffer) -> f32 {
    at(b, 0)
}
fn at(b: &DeviceBuffer, index: usize) -> f32 {
    let mut bytes = [0; 2];
    copy_from_device_sync(&mut bytes, b.as_device_ptr() + index as u64 * 2).unwrap();
    f32::from_bits((u16::from_le_bytes(bytes) as u32) << 16)
}

#[test]
fn muse_glimmer_causal_tile_across_wraps() {
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let m = MuseGlimmerKernels::load().unwrap();
    let q = buffer(&vec![0.; 8 * 4096]);
    let out = buffer(&vec![0.; 8 * 4096]);
    let k = buffer(&vec![1.; 8 * 256]);
    let mut tile = vec![0.; 8 * 256];
    for row in tile.chunks_mut(256) {
        row[..128].fill(4096.);
        row[128..].fill(-8192.);
    }
    let v = buffer(&tile);
    const CAP: usize = 2048 + 7;
    for pos in [CAP - 4, 3 * CAP - 4] {
        let keys = buffer(&vec![0.; CAP * 256]);
        let mut history = vec![0.; CAP * 256];
        // Oldest key in row zero's window expires before row one.
        history[((pos - 2047) % CAP) * 256] = 16384.;
        let values = buffer(&history);
        m.qkv(
            &s,
            q.as_device_ptr(),
            k.as_device_ptr(),
            v.as_device_ptr(),
            keys.as_device_ptr(),
            values.as_device_ptr(),
            pos as u32,
            CAP as u32,
            500000.,
            8,
        )
        .unwrap();
        m.attention(
            &s,
            q.as_device_ptr(),
            keys.as_device_ptr(),
            values.as_device_ptr(),
            q.as_device_ptr(),
            out.as_device_ptr(),
            pos as u32,
            CAP as u32,
            2048,
            8,
        )
        .unwrap();
        s.synchronize().unwrap();
        let angle = pos as f32;
        assert!((at(&keys, pos % CAP * 256) - (angle.cos() - angle.sin())).abs() < 0.01);
        for row in 0..8 {
            let count = (row + 1) as f32;
            for h in 0..32 {
                let expected = if h >= 16 {
                    -2. * count
                } else if row == 0 {
                    5.
                } else {
                    count
                };
                assert_eq!(at(&out, row * 4096 + h * 128), expected);
            }
        }
    }
}

#[test]
fn muse_glimmer_branch_skips_sibling_keys_across_ring_wrap() {
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let m = MuseGlimmerKernels::load().unwrap();
    // [anchor, A, B, C, alt-A, alt-B]. Uniform attention, sigmoid gate = 1/2.
    let q = buffer(&vec![0.; 6 * 4096]);
    let k = buffer(&vec![1.; 6 * 256]);
    let v = buffer(
        &[2., 4., 6., 8., 10., 12.]
            .into_iter()
            .flat_map(|x| [x; 256])
            .collect::<Vec<_>>(),
    );
    let keys = buffer(&[0.; 16 * 256]);
    let values = buffer(&[0.; 16 * 256]);
    let out = buffer(&[0.; 6 * 4096]);
    m.tree(
        &s,
        q.as_device_ptr(),
        k.as_device_ptr(),
        v.as_device_ptr(),
        keys.as_device_ptr(),
        values.as_device_ptr(),
        q.as_device_ptr(),
        out.as_device_ptr(),
        13,
        16,
        500000.,
        4,
        6,
        4,
        1,
    )
    .unwrap();
    s.synchronize().unwrap();
    for (i, expected) in [0.25, 0.75, 1.5, 2.5, 1.5, 3.].into_iter().enumerate() {
        assert_eq!(at(&out, i * 4096), expected);
    }
    // Siblings use the same RoPE position, but occupy distinct physical slots.
    assert_eq!(at(&keys, 14 * 256), at(&keys, 256));
}

#[test]
fn muse_glimmer_window_boundary() {
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let m = MuseGlimmerKernels::load().unwrap();
    let z = buffer(&vec![0.; 4096]);
    let keys = buffer(&vec![0.; 2049 * 256]);
    let mut vals = vec![0.; 2049 * 256];
    vals[..128].fill(4096.);
    let values = buffer(&vals);
    let out = buffer(&vec![0.; 4096]);
    for (window, want) in [(0, 1.), (2048, 0.)] {
        m.attention(
            &s,
            z.as_device_ptr(),
            keys.as_device_ptr(),
            values.as_device_ptr(),
            z.as_device_ptr(),
            out.as_device_ptr(),
            2048,
            2049,
            window,
            1,
        )
        .unwrap();
        s.synchronize().unwrap();
        // Uniform attention on 2049 keys, followed by sigmoid(0).
        assert_eq!(first(&out), want);
    }
}

#[test]
fn muse_glimmer_packed_projections_match_reference_at_every_tile_width() {
    const WIDE: usize = 512;
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let stream = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    let reference = bare_cuda::qwen_kernels::QwenKernels::load().unwrap();
    let upload = |bytes: &[u8]| {
        let b = DeviceBuffer::alloc(bytes.len()).unwrap();
        copy_to_device_sync(b.as_device_ptr(), bytes).unwrap();
        b
    };
    for k in [6656usize, 4096, 19968] {
        let n = 64usize;
        let x = buffer(
            &(0..WIDE * k)
                .map(|i| ((i * 71 % 509) as f32 - 254.) / 32.)
                .collect::<Vec<_>>(),
        );
        let weights = upload(
            &(0..k * n / 2)
                .map(|i| (i * 137 + i / 31) as u8)
                .collect::<Vec<_>>(),
        );
        let scales = upload(
            &(0..k * n / 16)
                .map(|i| (1 + i * 29 % 126) as u8)
                .collect::<Vec<_>>(),
        );
        let global = upload(&0.125f32.to_le_bytes());
        let quant = DeviceBuffer::alloc(WIDE * k * 2).unwrap();
        let packed = DeviceBuffer::alloc(WIDE * k * 2).unwrap();
        let wide = DeviceBuffer::alloc(WIDE * k * 2).unwrap();
        let output = DeviceBuffer::alloc(WIDE * n * 2).unwrap();
        let expected = DeviceBuffer::alloc(WIDE * n * 2).unwrap();
        let w = weights.as_device_ptr();
        let sc = scales.as_device_ptr();
        let g = global.as_device_ptr();
        for rows in (1..=8).chain([16, 32, 64, 128, 512]) {
            let len = rows * k as u32;
            mg.quantize(&stream, x.as_device_ptr(), quant.as_device_ptr(), len, 0.5)
                .unwrap();
            mg.pack_int(
                &stream,
                x.as_device_ptr(),
                packed.as_device_ptr(),
                k as u32,
                rows,
                0.5,
            )
            .unwrap();
            let mut plain = x.as_device_ptr();
            if rows >= 32 {
                plain = wide.as_device_ptr();
                mg.pack_wide(&stream, x.as_device_ptr(), plain, k as u32, rows)
                    .unwrap();
            }
            for (src, input, is_packed) in [
                (x.as_device_ptr(), plain, false),
                (quant.as_device_ptr(), packed.as_device_ptr(), true),
            ] {
                for start in (0..rows).step_by(8) {
                    reference
                        .linear_nvfp4_batched(
                            &stream,
                            src + u64::from(start) * k as u64 * 2,
                            w,
                            sc,
                            g,
                            rows.min(8) as i32,
                            k as i32,
                            n as i32,
                            expected.as_device_ptr() + u64::from(start) * n as u64 * 2,
                        )
                        .unwrap();
                }
                mg.projection(
                    &stream,
                    input,
                    w,
                    sc,
                    g,
                    k as i32,
                    n as i32,
                    output.as_device_ptr(),
                    rows,
                    is_packed,
                )
                .unwrap();
                stream.synchronize().unwrap();
                let mut want = vec![0; rows as usize * n * 2];
                let mut got = want.clone();
                copy_from_device_sync(&mut want, expected.as_device_ptr()).unwrap();
                copy_from_device_sync(&mut got, output.as_device_ptr()).unwrap();
                assert_eq!(got, want, "k={k}, rows={rows}, packed={is_packed}");
            }
        }
        // Reject unsupported dimensions rather than truncating the grid or indexing
        // a nonexistent specialization.
        for (width, outputs, rows) in [(6656, 15, 1), (6655, 16, 1), (6656, 16, 0), (6656, 16, 9)] {
            assert!(mg
                .projection(
                    &stream,
                    x.as_device_ptr(),
                    w,
                    sc,
                    g,
                    width,
                    outputs,
                    output.as_device_ptr(),
                    rows,
                    false
                )
                .is_err());
        }
        for (width, rows) in [(255, 1), (256, 32)] {
            assert!(mg
                .pack_int(
                    &stream,
                    x.as_device_ptr(),
                    packed.as_device_ptr(),
                    width,
                    rows,
                    0.5
                )
                .is_err());
        }
        assert!(mg
            .projection(
                &stream,
                packed.as_device_ptr(),
                w,
                sc,
                g,
                256,
                16,
                output.as_device_ptr(),
                32,
                true
            )
            .is_err());
    }
}

#[test]
fn muse_glimmer_scaled_input_norm_and_logits() {
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let m = MuseGlimmerKernels::load().unwrap();
    let x = buffer(&[3.; 256]);
    let w = buffer(&[0.5; 256]);
    let out = buffer(&[0.; 256]);
    m.norm(
        &s,
        x.as_device_ptr(),
        w.as_device_ptr(),
        out.as_device_ptr(),
        256,
        1,
        1e-5,
        true,
        false,
    )
    .unwrap();
    s.synchronize().unwrap();
    assert_eq!(first(&out), 1.5);
    // amax / (6 * input_scale) = 1; global scale folded into the linear.
    m.quantize(&s, x.as_device_ptr(), out.as_device_ptr(), 256, 0.5)
        .unwrap();
    s.synchronize().unwrap();
    assert_eq!(first(&out), 6.);
    let mut data = [0.; 256];
    data[..5].copy_from_slice(&[3., -0.75, 0.125, 0.375, 2.5]);
    data[16] = 4096.;
    let mixed = buffer(&data);
    for (scale, factor) in [(0.5, 1.), (0.25, 2.)] {
        m.quantize(&s, mixed.as_device_ptr(), out.as_device_ptr(), 256, scale)
            .unwrap();
        s.synchronize().unwrap();
        // Ties round to even E2M1. E4M3 block scales saturate at 448.
        for (i, expected) in [6., -1.5, 0., 1., 4.].into_iter().enumerate() {
            assert_eq!(at(&out, i), expected * factor);
        }
        assert_eq!(at(&out, 16), 6. * 448.);
    }
    let logits = DeviceBuffer::alloc(256 * 4).unwrap();
    m.logits(&s, x.as_device_ptr(), logits.as_device_ptr(), 256)
        .unwrap();
    s.synchronize().unwrap();
    let mut bytes = [0; 4];
    copy_from_device_sync(&mut bytes, logits.as_device_ptr()).unwrap();
    assert!((f32::from_le_bytes(bytes) - 20. * (3_f32 / 26_f32.sqrt() / 20.).tanh()).abs() < 1e-5);
}

/// BF16 values spread over `[-scale, scale]`.
fn noise(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    random_bytes(n * 2, seed)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| (i16::from_le_bytes(*b) as f32 / 32768.) * scale)
        .map(|x| f32::from_bits(x.to_bits() & 0xffff0000))
        .collect()
}
fn bf16s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16))
        .collect()
}
/// Root-mean-square difference relative to the reference.
fn relative_rms(a: &[f32], b: &[f32]) -> f64 {
    let sq = |x: f32| f64::from(x) * f64::from(x);
    let err: f64 = a.iter().zip(b).map(|(x, y)| sq(x - y)).sum();
    (err / b.iter().map(|&x| sq(x)).sum::<f64>()).sqrt()
}

/// The NVFP4 KV format on the host: E4M3 block scale, then E2M1 to nearest even.
fn fake_quantize(x: &[f32]) -> Vec<f32> {
    let e4m3 = |x: f32| {
        let e = x.log2().floor().max(-6.) as i32;
        let ulp = 2f32.powi(e - 3);
        ((x / ulp).round_ties_even() * ulp).min(448.)
    };
    const E2M1: [f32; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
    x.chunks(16)
        .flat_map(|block| {
            let max = block.iter().fold(0f32, |m, x| m.max(x.abs()));
            let scale = e4m3((max / 6.).max(1. / 512.));
            block.iter().map(move |&x| {
                let v = (x / scale).abs();
                let best = (0..8)
                    .min_by(|&a, &b| {
                        let d = |i: usize| (E2M1[i] - v).abs();
                        // Even encodings win ties.
                        d(a).total_cmp(&d(b)).then((a % 2).cmp(&(b % 2)))
                    })
                    .unwrap();
                E2M1[best].copysign(x) * scale
            })
        })
        .collect()
}

#[test]
fn muse_glimmer_grouped_attention_matches_reference() {
    const T: usize = 128;
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    let q = buffer(&noise(T * 4096, 1, 8.));
    let gate = buffer(&noise(T * 4096, 2, 4.));
    let want = DeviceBuffer::alloc(T * 4096 * 2).unwrap();
    let got = DeviceBuffer::alloc(T * 4096 * 2).unwrap();
    let partials = DeviceBuffer::alloc(MuseGlimmerKernels::partial_bytes(T, 8)).unwrap();
    // (position, ring capacity, window, rows)
    let causal = [
        (0, 4096, 0, 1),
        (0, 4096, 0, 128),
        (5, 4096, 0, 7),
        (31, 4096, 0, 33),
        (2048, 4096, 0, 8),
        (3968, 4096, 0, 128),
        (0, 2175, 2048, 128),
        (1, 2175, 2048, 15),
        (1984, 2175, 2048, 128),
        (2047, 2175, 2048, 2),
        (2100, 2175, 2048, 64),
        (4301, 2175, 2048, 127),
        (6525, 2175, 2048, 1),
    ];
    for nvfp4 in [false, true] {
        let cap = 4096;
        let (k, v) = (noise(cap * 256, 3, 3.), noise(cap * 256, 4, 2.));
        let (bk, bv) = if nvfp4 {
            (buffer(&fake_quantize(&k)), buffer(&fake_quantize(&v)))
        } else {
            (buffer(&k), buffer(&v))
        };
        for (pos, capacity, window, rows) in causal {
            let (mut keys, mut values) = (bk.as_device_ptr(), bv.as_device_ptr());
            mg.attention(
                &s,
                q.as_device_ptr(),
                keys,
                values,
                gate.as_device_ptr(),
                want.as_device_ptr(),
                pos,
                capacity,
                window,
                rows,
            )
            .unwrap();
            let format = if nvfp4 {
                KvFormat::Nvfp4
            } else {
                KvFormat::Bf16
            };
            let bytes = format.plane_bytes(capacity as usize);
            let planes = [(&k, &keys), (&v, &values)].map(|(x, _)| {
                let plane = DeviceBuffer::alloc(bytes).unwrap();
                if nvfp4 {
                    let x = buffer(&x[..capacity as usize * 256]);
                    // Start mid-ring so that the packer wraps.
                    let ring = DeviceBuffer::alloc(capacity as usize * 512).unwrap();
                    let start = 100usize;
                    let head = (capacity as usize - start) * 512;
                    for (dst, src, n) in [(0, start * 512, head), (head, 0, start * 512)] {
                        bare_cuda::copy_device_async(
                            ring.as_device_ptr() + dst as u64,
                            x.as_device_ptr() + src as u64,
                            n,
                            &s,
                        )
                        .unwrap();
                    }
                    mg.pack_kv(
                        &s,
                        ring.as_device_ptr(),
                        plane.as_device_ptr(),
                        start as u32,
                        capacity,
                        capacity,
                    )
                    .unwrap();
                    s.synchronize().unwrap();
                }
                plane
            });
            if nvfp4 {
                keys = planes[0].as_device_ptr();
                values = planes[1].as_device_ptr();
            }
            let a = Attention {
                q: q.as_device_ptr(),
                keys,
                values,
                gate: gate.as_device_ptr(),
                out: got.as_device_ptr(),
                partials: partials.as_device_ptr(),
                pos: pos as i32,
                capacity: capacity as i32,
                window: window as i32,
                main_rows: rows as i32,
                branch: 0,
            };
            let len = rows as usize * 4096 * 2;
            for split in [false, true] {
                mg.gqa_attention(&s, &a, format, rows, split).unwrap();
                s.synchronize().unwrap();
                assert!(
                    read(&got, len) == read(&want, len),
                    "pos={pos} rows={rows} split={split} nvfp4={nvfp4}"
                );
            }
            for splits in [1, 3, 6] {
                mg.flash_attention(&s, &a, format, rows, splits).unwrap();
                s.synchronize().unwrap();
                let err = relative_rms(&bf16s(&read(&got, len)), &bf16s(&read(&want, len)));
                // BF16 output rounding alone is 2^-9 relative at worst.
                assert!(err < 1.5e-3, "flash error {err} at pos={pos} rows={rows}");
            }
        }
        if nvfp4 {
            continue;
        }
        // Speculative tree tiles, across a ring wrap.
        for (pos, capacity, window, rows, main, branch) in [
            (13, 4096, 0, 6, 4, 1),
            (2172, 2175, 2048, 6, 4, 2),
            (4348, 2175, 2048, 8, 4, 3),
        ] {
            let (tk, tv) = (
                buffer(&noise(8 * 256, 7, 3.)),
                buffer(&noise(8 * 256, 8, 2.)),
            );
            // `tree` writes normalized queries in place, so both see the same.
            mg.tree(
                &s,
                q.as_device_ptr(),
                tk.as_device_ptr(),
                tv.as_device_ptr(),
                bk.as_device_ptr(),
                bv.as_device_ptr(),
                gate.as_device_ptr(),
                want.as_device_ptr(),
                pos,
                capacity,
                500000.,
                window,
                rows,
                main,
                branch,
            )
            .unwrap();
            let a = Attention {
                q: q.as_device_ptr(),
                keys: bk.as_device_ptr(),
                values: bv.as_device_ptr(),
                gate: gate.as_device_ptr(),
                out: got.as_device_ptr(),
                partials: partials.as_device_ptr(),
                pos: pos as i32,
                capacity: capacity as i32,
                window: window as i32,
                main_rows: main as i32,
                branch: branch as i32,
            };
            for split in [false, true] {
                mg.gqa_attention(&s, &a, KvFormat::Bf16, rows, split)
                    .unwrap();
                s.synchronize().unwrap();
                let len = rows as usize * 4096 * 2;
                assert!(
                    read(&got, len) == read(&want, len),
                    "tree pos={pos} {split}"
                );
            }
        }
    }
}

#[test]
fn muse_glimmer_fast_projections_stay_within_bf16_rounding() {
    const T: usize = 300;
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    for (k, n) in [(6656usize, 256usize), (19968, 128), (33280, 64)] {
        let x = buffer(&noise(T * k, 11, 3.));
        let w: Vec<_> = (0..2)
            .map(|i| buffer_u8(&random_bytes(k * n / 2, 12 + i)))
            .collect();
        // Block scales between 2^-4 and 2^3, including E4M3 subnormals.
        let sc: Vec<_> = (0..2)
            .map(|i| {
                buffer_u8(
                    &random_bytes(k * n / 16, 14 + i)
                        .iter()
                        .map(|b| if b % 64 == 0 { 3 } else { 24 + b % 56 })
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let global = buffer_u8(&0.003f32.to_le_bytes());
        let sized = || DeviceBuffer::alloc(T * k * 2).unwrap();
        let (packed, tmp) = (sized(), sized());
        let out = |i: usize| DeviceBuffer::alloc((T + i) * n * 2).unwrap();
        let (want, gate, up, got) = (out(0), out(0), out(0), [out(0), out(0)]);
        let matrix = |i: usize| FastProjection {
            weights: w[i].as_device_ptr(),
            scales: sc[i].as_device_ptr(),
            global: global.as_device_ptr(),
            out: got[i].as_device_ptr(),
        };
        let exact = |i: usize, dst: &DeviceBuffer, input: bool| {
            for row in (0..T).step_by(8) {
                let rows = (T - row).min(8) as u32;
                let mut src = x.as_device_ptr() + (row * k * 2) as u64;
                if input {
                    mg.pack_int(&s, src, tmp.as_device_ptr(), k as u32, rows, 0.5)
                        .unwrap();
                    src = tmp.as_device_ptr();
                }
                mg.projection(
                    &s,
                    src,
                    w[i].as_device_ptr(),
                    sc[i].as_device_ptr(),
                    global.as_device_ptr(),
                    k as i32,
                    n as i32,
                    dst.as_device_ptr() + (row * n * 2) as u64,
                    rows,
                    input,
                )
                .unwrap();
            }
        };
        let len = T * n * 2;
        for rows in [1usize, 127, 128, T] {
            mg.fast_projections(
                &s,
                x.as_device_ptr(),
                &[(matrix(0), n as u32), (matrix(1), n as u32)],
                k as u32,
                rows as u32,
            )
            .unwrap();
            for (i, got) in got.iter().enumerate() {
                exact(i, &want, false);
                s.synchronize().unwrap();
                let len = rows * n * 2;
                let err = relative_rms(&bf16s(&read(got, len)), &bf16s(&read(&want, len)));
                println!("BF16 k={k} rows={rows} matrix={i}: {err:.2e}");
                assert!(err < 1e-3, "BF16 k={k} rows={rows}: {err}");
            }
        }
        if k == 33280 {
            continue;
        }
        mg.pack_nvfp4(
            &s,
            x.as_device_ptr(),
            packed.as_device_ptr(),
            k as u32,
            T as u32,
            0.5,
        )
        .unwrap();
        for fused in [false, true] {
            mg.fast_mlp(
                &s,
                packed.as_device_ptr(),
                matrix(0),
                fused.then(|| matrix(1)),
                k as u32,
                n as u32,
                T as u32,
            )
            .unwrap();
            exact(0, &gate, true);
            exact(1, &up, true);
            s.synchronize().unwrap();
            let mut want = bf16s(&read(&gate, len));
            if fused {
                for (g, u) in want.iter_mut().zip(bf16s(&read(&up, len))) {
                    *g = *g / (1. + (-*g).exp()) * u;
                }
            }
            let err = relative_rms(&bf16s(&read(&got[0], len)), &want);
            println!("MLP k={k} fused={fused}: {err:.2e}");
            assert!(err < 4e-3, "MLP k={k} fused={fused}: {err}");
        }
    }
}

/// The exact MLP takes block products from the FP4 MMA. Extreme operands and
/// scales must still give the bits of the integer kernels' fused multiply-add.
#[test]
fn muse_glimmer_wide_mlp_is_exact_for_extreme_blocks() {
    const T: usize = 96;
    let (k, n) = (6656usize, 64usize);
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    // Random BF16 bit patterns: magnitudes from 2^-20 to 2^20, many per block.
    let x: Vec<f32> = random_bytes(T * k * 4, 31)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| {
            let bits = u32::from_le_bytes(*b);
            f32::from_bits((bits & 0x807f0000) | ((107 + (bits & 0xffff) % 41) << 23))
        })
        .collect();
    let x = buffer(&x);
    // Mostly +-6 weights, then arbitrary ones, with every finite E4M3 scale.
    let mut w = random_bytes(k * n / 2, 32);
    for b in &mut w[..k * n / 4] {
        *b = (*b & 0x88) | 0x77;
    }
    let sc: Vec<u8> = random_bytes(k * n / 16, 33)
        .iter()
        .map(|b| b % 127)
        .collect();
    let (w, sc) = (buffer_u8(&w), buffer_u8(&sc));
    let g = buffer_u8(&1e-9f32.to_le_bytes());
    let packed = DeviceBuffer::alloc(T * k * 2).unwrap();
    let (want, got) = (
        DeviceBuffer::alloc(T * n * 2).unwrap(),
        DeviceBuffer::alloc(T * n * 2).unwrap(),
    );
    for global in [1e-3f32, 0.5, 100.] {
        let run = |first: usize, rows: usize, dst: &DeviceBuffer| {
            let at = |p: u64, width: usize| p + (first * width * 2) as u64;
            let src = at(x.as_device_ptr(), k);
            mg.pack_int(
                &s,
                src,
                packed.as_device_ptr(),
                k as u32,
                rows as u32,
                global,
            )
            .unwrap();
            mg.projection(
                &s,
                packed.as_device_ptr(),
                w.as_device_ptr(),
                sc.as_device_ptr(),
                g.as_device_ptr(),
                k as i32,
                n as i32,
                at(dst.as_device_ptr(), n),
                rows as u32,
                true,
            )
            .unwrap();
        };
        for row in (0..T).step_by(8) {
            run(row, 8, &want);
        }
        run(0, T, &got);
        s.synchronize().unwrap();
        let want = read(&want, T * n * 2);
        assert!(bf16s(&want).iter().any(|&v| v != 0.));
        assert!(read(&got, T * n * 2) == want, "global={global}");
    }
}

/// Real layer shapes, for kernel timing: `-- --ignored --nocapture kbench`.
#[test]
#[ignore = "timing only"]
fn muse_glimmer_kbench_projections() {
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let s = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    const T: usize = 512;
    let weights = random(6656 * 19968 / 2);
    let scales = buffer_u8(&vec![0x38; 6656 * 19968 / 16]);
    let global = buffer_u8(&0.125f32.to_le_bytes());
    let x = buffer(&vec![1.; T * 19968]);
    let packed = DeviceBuffer::alloc(T * 19968 * 2).unwrap();
    let y = DeviceBuffer::alloc(T * 19968 * 2).unwrap();
    for (k, n, input) in [
        (6656usize, 4096usize, false),
        (4096, 6656, false),
        (6656, 19968, true),
        (19968, 6656, true),
    ] {
        for rows in [16u32, 32, 128, 512] {
            let mut src = x.as_device_ptr();
            if input {
                mg.pack_int(&s, src, packed.as_device_ptr(), k as u32, rows, 0.5)
                    .unwrap();
                src = packed.as_device_ptr();
            } else if rows >= 32 {
                mg.pack_wide(&s, src, packed.as_device_ptr(), k as u32, rows)
                    .unwrap();
                src = packed.as_device_ptr();
            }
            let reps = 2048 / rows;
            let ms = timed(&s, 3, || {
                for _ in 0..reps {
                    mg.projection(
                        &s,
                        src,
                        weights.as_device_ptr(),
                        scales.as_device_ptr(),
                        global.as_device_ptr(),
                        k as i32,
                        n as i32,
                        y.as_device_ptr(),
                        rows,
                        input,
                    )
                    .unwrap();
                }
            });
            let gmac = (2048 * k * n) as f64 / ms / 1e6;
            println!("k={k} n={n} mlp={input} rows={rows}: {ms:.2} ms/2K tokens, {gmac:.0} GMAC/s");
        }
    }
}
