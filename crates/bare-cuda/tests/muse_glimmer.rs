use bare_cuda::muse_glimmer_kernels::MuseGlimmerKernels;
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
    let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
    let stream = CudaStream::new().unwrap();
    let mg = MuseGlimmerKernels::load().unwrap();
    let reference = bare_cuda::qwen_kernels::QwenKernels::load().unwrap();
    let upload = |bytes: &[u8]| {
        let b = DeviceBuffer::alloc(bytes.len()).unwrap();
        copy_to_device_sync(b.as_device_ptr(), bytes).unwrap();
        b
    };
    for k in [6656usize, 19968] {
        let n = 64usize;
        let x = buffer(
            &(0..32 * k)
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
        let quant = DeviceBuffer::alloc(32 * k * 2).unwrap();
        let packed = DeviceBuffer::alloc(32 * k * 2).unwrap();
        let output = DeviceBuffer::alloc(32 * n * 2).unwrap();
        let expected = DeviceBuffer::alloc(32 * n * 2).unwrap();
        let w = weights.as_device_ptr();
        let sc = scales.as_device_ptr();
        let g = global.as_device_ptr();
        for rows in (1..=8).chain([16, 32]) {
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
            for (src, input, is_packed) in [
                (x.as_device_ptr(), x.as_device_ptr(), false),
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
