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
