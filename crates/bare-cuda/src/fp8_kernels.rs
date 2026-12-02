use std::ffi::c_void;

use crate::{CudaError, CudaModule, CudaStream};

pub const FP8_DENSE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fp8_dense.cubin"));

pub const FP8_GEMM_MAX_SEGS: usize = 8;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GemmSegsFp8Desc {
    pub w: [u64; FP8_GEMM_MAX_SEGS],
    pub s: [u64; FP8_GEMM_MAX_SEGS],
    pub o: [u64; FP8_GEMM_MAX_SEGS],
    pub n: [i32; FP8_GEMM_MAX_SEGS],
    pub xsel: [i32; FP8_GEMM_MAX_SEGS],
    pub start: [i32; FP8_GEMM_MAX_SEGS],
    pub count: i32,
}

impl Default for GemmSegsFp8Desc {
    fn default() -> Self {
        Self {
            w: [0; FP8_GEMM_MAX_SEGS],
            s: [0; FP8_GEMM_MAX_SEGS],
            o: [0; FP8_GEMM_MAX_SEGS],
            n: [0; FP8_GEMM_MAX_SEGS],
            xsel: [0; FP8_GEMM_MAX_SEGS],
            start: [0; FP8_GEMM_MAX_SEGS],
            count: 0,
        }
    }
}

impl GemmSegsFp8Desc {
    pub fn add(&mut self, w: u64, scale: u64, out: u64, n: i32, xsel: i32) -> &mut Self {
        let idx = self.count as usize;
        assert!(idx < FP8_GEMM_MAX_SEGS, "too many FP8 GEMM segments");
        let start = if idx == 0 {
            0
        } else {
            let prev = idx - 1;
            self.start[prev] + ((self.n[prev] + 1) & !1)
        };
        self.w[idx] = w;
        self.s[idx] = scale;
        self.o[idx] = out;
        self.n[idx] = n;
        self.xsel[idx] = xsel;
        self.start[idx] = start;
        self.count += 1;
        self
    }

    pub fn total_padded_rows(&self) -> u32 {
        if self.count == 0 {
            return 0;
        }
        let last = (self.count - 1) as usize;
        (self.start[last] + ((self.n[last] + 1) & !1)) as u32
    }
}

pub struct Fp8DenseKernels {
    _module: CudaModule,
    quantize_bf16_to_fp8_rowwise: *mut c_void,
    linear_fp8_batched_bf16: *mut c_void,
    linear_fp8_batched_f32: *mut c_void,
    linear_seg_fp8: [*mut c_void; 8],
}

// SAFETY: `Fp8DenseKernels` holds its `CudaModule`(s) (`Send + Sync`) plus `CUfunction`
// handles looked up from it at construction; they are never mutated afterwards and
// remain valid until the owned module(s) unload on drop. Launching a function handle
// from several threads is thread-safe in the driver; launches carry their own
// parameters and stream.
unsafe impl Send for Fp8DenseKernels {}
unsafe impl Sync for Fp8DenseKernels {}

fn launch_raw(
    func: *mut c_void,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    stream: &CudaStream,
    params: &mut [*mut c_void],
) -> Result<(), CudaError> {
    let code = unsafe {
        crate::ffi::cuLaunchKernel(
            func,
            grid.0,
            grid.1,
            grid.2,
            block.0,
            block.1,
            block.2,
            0,
            stream.raw(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if code == crate::ffi::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CudaError {
            code,
            name: format!("CUresult({code})"),
            message: String::from("fp8_dense kernel launch failed"),
            op: "cuLaunchKernel",
        })
    }
}

impl Fp8DenseKernels {
    pub fn load() -> Result<Self, CudaError> {
        let module = CudaModule::from_cubin(FP8_DENSE_CUBIN)?;
        let get = |name: &str| module.function(name).map(|f| f.raw());
        Ok(Self {
            quantize_bf16_to_fp8_rowwise: get("quantize_bf16_to_fp8_rowwise")?,
            linear_fp8_batched_bf16: get("linear_fp8_batched_bf16")?,
            linear_fp8_batched_f32: get("linear_fp8_batched_f32")?,
            linear_seg_fp8: [
                get("linear_seg_fp8_m1")?,
                get("linear_seg_fp8_m2")?,
                get("linear_seg_fp8_m3")?,
                get("linear_seg_fp8_m4")?,
                get("linear_seg_fp8_m5")?,
                get("linear_seg_fp8_m6")?,
                get("linear_seg_fp8_m7")?,
                get("linear_seg_fp8_m8")?,
            ],
            _module: module,
        })
    }

    pub fn quantize_bf16_to_fp8_rowwise(
        &self,
        stream: &CudaStream,
        mut w_bf16: u64,
        mut n: i32,
        mut k: i32,
        mut w_fp8: u64,
        mut row_scales: u64,
    ) -> Result<(), CudaError> {
        let mut p = [
            &mut w_bf16 as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut w_fp8 as *mut _ as *mut c_void,
            &mut row_scales as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.quantize_bf16_to_fp8_rowwise,
            (n as u32, 1, 1),
            (128, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn linear_fp8_batched_bf16(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut w: u64,
        mut row_scales: u64,
        mut m_tokens: i32,
        mut k: i32,
        mut n: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let grid_x = (n as u32).div_ceil(2);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut row_scales as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.linear_fp8_batched_bf16,
            (grid_x, 1, 1),
            (32, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn linear_fp8_batched_f32(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut w: u64,
        mut row_scales: u64,
        mut m_tokens: i32,
        mut k: i32,
        mut n: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let grid_x = (n as u32).div_ceil(2);
        let mut p = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut row_scales as *mut _ as *mut c_void,
            &mut m_tokens as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        launch_raw(
            self.linear_fp8_batched_f32,
            (grid_x, 1, 1),
            (32, 1, 1),
            stream,
            &mut p,
        )
    }

    pub fn linear_seg_fp8_for_m(
        &self,
        stream: &CudaStream,
        m_tokens: usize,
        mut x0: u64,
        mut x1: u64,
        mut x2: u64,
        mut k: i32,
        mut segs: GemmSegsFp8Desc,
    ) -> Result<(), CudaError> {
        assert!((1..=8).contains(&m_tokens), "invalid m_tokens {m_tokens}");
        let func = self.linear_seg_fp8[m_tokens - 1];
        let grid_x = segs.total_padded_rows().div_ceil(2);
        let mut p = [
            &mut x0 as *mut _ as *mut c_void,
            &mut x1 as *mut _ as *mut c_void,
            &mut x2 as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut segs as *mut _ as *mut c_void,
        ];
        launch_raw(func, (grid_x, 1, 1), (32, 1, 1), stream, &mut p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::InklingKernels;
    use crate::{CudaContext, CudaDevice, DeviceBuffer};

    #[test]
    fn fp8_dense_quantize_and_gemm_matches_bf16() {
        let dev = CudaDevice::get(0).unwrap();
        let _ctx = CudaContext::primary(&dev).unwrap();
        let fp8k = Fp8DenseKernels::load().unwrap();
        let ik = InklingKernels::load().unwrap();
        let stream = CudaStream::new().unwrap();

        let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let bf16_to_f32 = |u: u16| -> f32 { f32::from_bits((u as u32) << 16) };

        let n = 256usize;
        let k = 2304usize;
        let m = 8usize;

        let mut w_bf16 = DeviceBuffer::alloc_managed(n * k * 2).unwrap();
        let mut x_bf16 = DeviceBuffer::alloc_managed(m * k * 2).unwrap();
        let w_fp8 = DeviceBuffer::alloc_managed(n * k).unwrap();
        let scales = DeviceBuffer::alloc_managed(n * 4).unwrap();
        let out_ref = DeviceBuffer::alloc_managed(m * n * 4).unwrap();
        let out_fp8_f32 = DeviceBuffer::alloc_managed(m * n * 4).unwrap();
        let out_fp8_bf16 = DeviceBuffer::alloc_managed(m * n * 2).unwrap();
        let out_seg_m8 = DeviceBuffer::alloc_managed(m * n * 2).unwrap();
        let out_seg_m5 = DeviceBuffer::alloc_managed(5 * n * 2).unwrap();

        unsafe {
            let ws = w_bf16.as_host_slice_mut::<u16>();
            for (i, v) in ws.iter_mut().enumerate() {
                *v = f32_to_bf16((((i * 13 + 7) % 199) as f32 - 99.0) * 0.005);
            }
            let xs = x_bf16.as_host_slice_mut::<u16>();
            for (i, v) in xs.iter_mut().enumerate() {
                *v = f32_to_bf16((((i * 17 + 3) % 127) as f32 - 63.0) * 0.01);
            }
        }

        fp8k.quantize_bf16_to_fp8_rowwise(
            &stream,
            w_bf16.as_device_ptr(),
            n as i32,
            k as i32,
            w_fp8.as_device_ptr(),
            scales.as_device_ptr(),
        )
        .unwrap();

        ik.linear_f32_batched(
            &stream,
            x_bf16.as_device_ptr(),
            w_bf16.as_device_ptr(),
            m as i32,
            k as i32,
            n as i32,
            out_ref.as_device_ptr(),
        )
        .unwrap();
        fp8k.linear_fp8_batched_f32(
            &stream,
            x_bf16.as_device_ptr(),
            w_fp8.as_device_ptr(),
            scales.as_device_ptr(),
            m as i32,
            k as i32,
            n as i32,
            out_fp8_f32.as_device_ptr(),
        )
        .unwrap();
        fp8k.linear_fp8_batched_bf16(
            &stream,
            x_bf16.as_device_ptr(),
            w_fp8.as_device_ptr(),
            scales.as_device_ptr(),
            m as i32,
            k as i32,
            n as i32,
            out_fp8_bf16.as_device_ptr(),
        )
        .unwrap();

        let mut seg8 = GemmSegsFp8Desc::default();
        seg8.add(
            w_fp8.as_device_ptr(),
            scales.as_device_ptr(),
            out_seg_m8.as_device_ptr(),
            n as i32,
            0,
        );
        fp8k.linear_seg_fp8_for_m(
            &stream,
            8,
            x_bf16.as_device_ptr(),
            x_bf16.as_device_ptr(),
            x_bf16.as_device_ptr(),
            k as i32,
            seg8,
        )
        .unwrap();

        let mut seg5 = GemmSegsFp8Desc::default();
        seg5.add(
            w_fp8.as_device_ptr(),
            scales.as_device_ptr(),
            out_seg_m5.as_device_ptr(),
            n as i32,
            0,
        );
        fp8k.linear_seg_fp8_for_m(
            &stream,
            5,
            x_bf16.as_device_ptr(),
            x_bf16.as_device_ptr(),
            x_bf16.as_device_ptr(),
            k as i32,
            seg5,
        )
        .unwrap();

        stream.synchronize().unwrap();

        unsafe {
            let r = out_ref.as_host_slice::<f32>();
            let f = out_fp8_f32.as_host_slice::<f32>();
            let mut dot = 0.0f64;
            let mut nr = 0.0f64;
            let mut nf = 0.0f64;
            for i in 0..r.len() {
                dot += (r[i] as f64) * (f[i] as f64);
                nr += (r[i] as f64) * (r[i] as f64);
                nf += (f[i] as f64) * (f[i] as f64);
            }
            let cos = dot / (nr.sqrt() * nf.sqrt());
            assert!(cos > 0.999, "cosine similarity too low: {cos}");

            let b = out_fp8_bf16.as_host_slice::<u16>();
            for i in 0..b.len() {
                let diff = (bf16_to_f32(b[i]) - f[i]).abs();
                assert!(diff <= 0.15, "bf16 vs f32 mismatch at {i}: {diff}");
            }

            // K-invariance: M=5 and M=8 must match bit-for-bit on rows 0..5
            let s8 = out_seg_m8.as_host_slice::<u16>();
            let s5 = out_seg_m5.as_host_slice::<u16>();
            assert_eq!(&s8[..(5 * n)], s5);
        }
    }
}
