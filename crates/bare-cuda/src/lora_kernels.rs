//! BF16 LoRA side-branch kernels (`kernels/lora.cu`): `y += scale * (B (A x) + bias)`.
//!
//! Every launch takes a **device** pointer to a [`GpuLoraLinearSlot`] (one entry of an
//! engine's `d_active_lora` table), so a CUDA graph captures a fixed address and switching
//! adapters is a host -> device copy of the table: no recapture. A slot with `rank == 0`
//! makes the kernels exit immediately (bit-identical to not launching), except the
//! [`LoraOut::Bf16Write`] mode, which writes zeros so a pre-activation delta scratch is
//! never stale.
//!
//! * `M <= 8` (decode / verify): row-independent shrink GEMV into an f32 `[8, 128]` scratch
//!   and expand GEMV; row 0 at `M = 1` is bit-identical to row 0 at `M = 8`.
//! * `M > 8` (prefill): two BF16 tensor-core passes through a BF16 `[M, 128]` scratch.
//! * Static merge: `W += scale * B A` into BF16 or rowwise-E4M3 weights.

use std::ffi::c_void;

use crate::{CudaError, CudaModule, CudaStream};

pub const LORA_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/lora.cubin"));

/// Largest supported rank (row stride of the `tmp` scratch buffers).
pub const LORA_MAX_RANK: usize = 128;
/// Rows handled by the decode / verify GEMV path.
pub const LORA_MAX_DECODE_M: usize = 8;
/// Largest `K` accepted by the rowwise-FP8 merge kernel.
pub const LORA_MERGE_FP8_MAX_K: usize = 64 * 256;

/// Device descriptor of one LoRA-adapted linear (layout shared with `lora.cu`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuLoraLinearSlot {
    /// `[r_pad, in_features]` BF16 row-major (0 when inactive).
    pub a_ptr: u64,
    /// `[out_rows, r_pad]` BF16 row-major (0 when inactive).
    pub b_ptr: u64,
    /// `[out_rows]` BF16 `lora_B.bias` (0 when absent).
    pub bias_ptr: u64,
    /// 0 = inactive, else `1..=128`; `r_pad = (rank + 15) & !15`.
    pub rank: i32,
    pub in_features: i32,
    /// Destination channel offset inside `y`.
    pub row_offset: i32,
    pub out_rows: i32,
    /// Row stride of `y` (elements).
    pub ld_out: i32,
    pub scale: f32,
}

const _: () = assert!(std::mem::size_of::<GpuLoraLinearSlot>() == 48);

impl GpuLoraLinearSlot {
    /// An inactive slot that still carries the hook geometry (used by the write mode).
    pub fn inactive(in_features: usize, row_offset: usize, out_rows: usize, ld_out: usize) -> Self {
        Self {
            in_features: in_features as i32,
            row_offset: row_offset as i32,
            out_rows: out_rows as i32,
            ld_out: ld_out as i32,
            ..Self::default()
        }
    }

    pub fn r_pad(&self) -> usize {
        pad_rank(self.rank.max(0) as usize)
    }
}

/// Rank padded to the 16-wide MMA K step.
pub fn pad_rank(r: usize) -> usize {
    (r + 15) & !15
}

/// Raw bytes of a slot table (for the host -> device copy).
pub fn slots_as_bytes(slots: &[GpuLoraLinearSlot]) -> &[u8] {
    // SAFETY: `GpuLoraLinearSlot` is `repr(C)`, 48 bytes, made of u64 / i32 / f32 without
    // padding; the view is read-only and lives as long as `slots`.
    unsafe { std::slice::from_raw_parts(slots.as_ptr().cast(), std::mem::size_of_val(slots)) }
}

/// How the expand stage writes `y`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoraOut {
    /// `y = bf16(float(y) + scale * acc)` (BF16 activations).
    Bf16Add,
    /// `y += scale * acc` (f32 logits).
    F32Add,
    /// `y = bf16(scale * acc)` (zeros when inactive).
    Bf16Write,
}

impl LoraOut {
    fn code(self) -> i32 {
        match self {
            LoraOut::Bf16Add => 0,
            LoraOut::F32Add => 1,
            LoraOut::Bf16Write => 2,
        }
    }
}

/// Scratch for [`LoraKernels::apply`]: f32 `[8, 128]` and BF16 `[max_rows, 128]`.
#[derive(Clone, Copy, Debug)]
pub struct LoraScratch {
    pub tmp_f32: u64,
    pub tmp_bf16: u64,
    pub max_rows: usize,
}

impl LoraScratch {
    pub fn f32_bytes() -> usize {
        LORA_MAX_DECODE_M * LORA_MAX_RANK * 4
    }
    pub fn bf16_bytes(max_rows: usize) -> usize {
        max_rows * LORA_MAX_RANK * 2
    }
}

#[derive(Clone, Copy)]
enum Arg {
    P(u64),
    I(i32),
    L(i64),
    F(f32),
}

impl Arg {
    fn ptr(&mut self) -> *mut c_void {
        match self {
            Arg::P(v) => v as *mut u64 as *mut c_void,
            Arg::I(v) => v as *mut i32 as *mut c_void,
            Arg::L(v) => v as *mut i64 as *mut c_void,
            Arg::F(v) => v as *mut f32 as *mut c_void,
        }
    }
}

fn cdiv(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

fn bad(msg: String) -> CudaError {
    CudaError {
        code: 1,
        name: String::from("CUDA_ERROR_INVALID_VALUE"),
        message: msg,
        op: "lora_kernels",
    }
}

pub struct LoraKernels {
    _module: CudaModule,
    shrink: *mut c_void,
    expand: *mut c_void,
    pre_shrink: *mut c_void,
    pre_expand: *mut c_void,
    merge_bf16: *mut c_void,
    merge_fp8: *mut c_void,
}

// SAFETY: the module is owned and immutable; function handles are looked up once and stay
// valid until the module unloads on drop. Driver launches are thread-safe.
unsafe impl Send for LoraKernels {}
unsafe impl Sync for LoraKernels {}

impl LoraKernels {
    pub fn load() -> Result<Self, CudaError> {
        let module = CudaModule::from_cubin(LORA_CUBIN)?;
        let get = |name: &str| module.function(name).map(|f| f.raw());
        Ok(Self {
            shrink: get("lora_shrink_gemv_f32")?,
            expand: get("lora_expand_gemv")?,
            pre_shrink: get("lora_prefill_shrink_mma")?,
            pre_expand: get("lora_prefill_expand_mma")?,
            merge_bf16: get("lora_merge_bf16")?,
            merge_fp8: get("lora_merge_fp8_rowwise")?,
            _module: module,
        })
    }

    fn launch<const N: usize>(
        &self,
        func: *mut c_void,
        grid: (u32, u32, u32),
        block: u32,
        stream: &CudaStream,
        mut args: [Arg; N],
    ) -> Result<(), CudaError> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        let mut ptrs = [std::ptr::null_mut::<c_void>(); N];
        for (p, a) in ptrs.iter_mut().zip(args.iter_mut()) {
            *p = a.ptr();
        }
        // SAFETY: `func` is a live handle of the owned module; `ptrs` points at `args`, which
        // outlive the call and match the kernel's parameter list.
        let code = unsafe {
            crate::ffi::cuLaunchKernel(
                func,
                grid.0,
                grid.1,
                grid.2,
                block,
                1,
                1,
                0,
                stream.raw(),
                ptrs.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if code == crate::ffi::CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CudaError {
                code,
                name: format!("CUresult({code})"),
                message: String::from("lora kernel launch failed"),
                op: "cuLaunchKernel",
            })
        }
    }

    /// `tmp_f32[m, j] = x_m . A_j` for `m < M <= 8`, `j < rank <= r_max`.
    pub fn shrink_gemv(
        &self,
        stream: &CudaStream,
        slot_dev: u64,
        x: u64,
        ldx: usize,
        tmp_f32: u64,
        m: usize,
        r_max: usize,
    ) -> Result<(), CudaError> {
        if m > LORA_MAX_DECODE_M {
            return Err(bad(format!("lora shrink GEMV takes M <= 8, got {m}")));
        }
        self.launch(
            self.shrink,
            (cdiv(r_max, 8), 1, 1),
            256,
            stream,
            [
                Arg::P(slot_dev),
                Arg::P(x),
                Arg::L(ldx as i64),
                Arg::P(tmp_f32),
                Arg::I(m as i32),
            ],
        )
    }

    /// `y[m, off + n] (+)= scale * (tmp_m . B_n + bias_n)` for `n < out_rows <= n_max`.
    pub fn expand_gemv(
        &self,
        stream: &CudaStream,
        slot_dev: u64,
        tmp_f32: u64,
        y: u64,
        m: usize,
        n_max: usize,
        out: LoraOut,
    ) -> Result<(), CudaError> {
        if m > LORA_MAX_DECODE_M {
            return Err(bad(format!("lora expand GEMV takes M <= 8, got {m}")));
        }
        self.launch(
            self.expand,
            (cdiv(n_max, 256), 1, 1),
            256,
            stream,
            [
                Arg::P(slot_dev),
                Arg::P(tmp_f32),
                Arg::P(y),
                Arg::I(m as i32),
                Arg::I(out.code()),
            ],
        )
    }

    /// Tensor-core prefill: `tmp_bf16 = bf16(X A^T)`, then `y (+)= scale (tmp B^T + bias)`.
    pub fn prefill_mma(
        &self,
        stream: &CudaStream,
        slot_dev: u64,
        x: u64,
        ldx: usize,
        tmp_bf16: u64,
        y: u64,
        m: usize,
        r_max: usize,
        n_max: usize,
        out: LoraOut,
    ) -> Result<(), CudaError> {
        let gy = cdiv(m, 64);
        self.launch(
            self.pre_shrink,
            (cdiv(pad_rank(r_max), 64), gy, 1),
            128,
            stream,
            [
                Arg::P(slot_dev),
                Arg::P(x),
                Arg::L(ldx as i64),
                Arg::P(tmp_bf16),
                Arg::I(m as i32),
            ],
        )?;
        self.launch(
            self.pre_expand,
            (cdiv(n_max, 64), gy, 1),
            128,
            stream,
            [
                Arg::P(slot_dev),
                Arg::P(tmp_bf16),
                Arg::P(y),
                Arg::I(m as i32),
                Arg::I(out.code()),
            ],
        )
    }

    /// Dispatches `M <= 8` to the GEMV pair and larger `M` to the tensor-core pair.
    pub fn apply(
        &self,
        stream: &CudaStream,
        slot_dev: u64,
        x: u64,
        ldx: usize,
        y: u64,
        m: usize,
        r_max: usize,
        n_max: usize,
        out: LoraOut,
        scratch: &LoraScratch,
    ) -> Result<(), CudaError> {
        if m == 0 || r_max == 0 {
            return Ok(());
        }
        if r_max > LORA_MAX_RANK {
            return Err(bad(format!("LoRA rank {r_max} exceeds {LORA_MAX_RANK}")));
        }
        if m <= LORA_MAX_DECODE_M {
            self.shrink_gemv(stream, slot_dev, x, ldx, scratch.tmp_f32, m, r_max)?;
            self.expand_gemv(stream, slot_dev, scratch.tmp_f32, y, m, n_max, out)
        } else {
            if m > scratch.max_rows {
                return Err(bad(format!(
                    "LoRA prefill of {m} rows exceeds the {} row scratch",
                    scratch.max_rows
                )));
            }
            self.prefill_mma(
                stream,
                slot_dev,
                x,
                ldx,
                scratch.tmp_bf16,
                y,
                m,
                r_max,
                n_max,
                out,
            )
        }
    }

    /// `W[off + n, k] = bf16(W + scale * sum_j B[n, j] A[j, k])` (BF16 weights, row stride `ldw`).
    pub fn merge_bf16(
        &self,
        stream: &CudaStream,
        w: u64,
        ldw: usize,
        a: u64,
        b: u64,
        rank: usize,
        out_rows: usize,
        k: usize,
        row_offset: usize,
        scale: f32,
    ) -> Result<(), CudaError> {
        if rank == 0 || rank > LORA_MAX_RANK {
            return Err(bad(format!("LoRA merge rank {rank} out of range")));
        }
        self.launch(
            self.merge_bf16,
            (out_rows as u32, cdiv(k, 256), 1),
            256,
            stream,
            [
                Arg::P(w),
                Arg::L(ldw as i64),
                Arg::P(a),
                Arg::P(b),
                Arg::I(rank as i32),
                Arg::I(pad_rank(rank) as i32),
                Arg::I(k as i32),
                Arg::I(row_offset as i32),
                Arg::F(scale),
            ],
        )
    }

    /// Rowwise-E4M3 merge: dequantize each touched row, add the delta, requantize
    /// (`scale = amax / 448`, zero rows 1.0).
    pub fn merge_fp8_rowwise(
        &self,
        stream: &CudaStream,
        w: u64,
        ldw: usize,
        wscale: u64,
        a: u64,
        b: u64,
        rank: usize,
        out_rows: usize,
        k: usize,
        row_offset: usize,
        scale: f32,
    ) -> Result<(), CudaError> {
        if rank == 0 || rank > LORA_MAX_RANK || k > LORA_MERGE_FP8_MAX_K {
            return Err(bad(format!(
                "LoRA FP8 merge rank {rank} / K {k} out of range"
            )));
        }
        self.launch(
            self.merge_fp8,
            (out_rows as u32, 1, 1),
            256,
            stream,
            [
                Arg::P(w),
                Arg::L(ldw as i64),
                Arg::P(wscale),
                Arg::P(a),
                Arg::P(b),
                Arg::I(rank as i32),
                Arg::I(pad_rank(rank) as i32),
                Arg::I(k as i32),
                Arg::I(row_offset as i32),
                Arg::F(scale),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{copy_from_device_sync, CudaContext, CudaDevice, CudaGraphExec, DeviceBuffer};

    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    fn f2bf(v: f32) -> u16 {
        let b = v.to_bits();
        ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
    }
    fn bf2f(v: u16) -> f32 {
        f32::from_bits((v as u32) << 16)
    }
    fn up(bytes: &[u8]) -> DeviceBuffer {
        let mut b = DeviceBuffer::alloc(bytes.len().max(16)).unwrap();
        crate::copy_to_device_sync(b.as_device_ptr(), bytes).unwrap();
        let _ = &mut b;
        b
    }
    fn bf_bytes(v: &[u16]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
    fn dl(ptr: u64, n: usize) -> Vec<u8> {
        let mut v = vec![0u8; n];
        copy_from_device_sync(&mut v, ptr).unwrap();
        v
    }
    fn cosine(a: &[f64], b: &[f64]) -> f64 {
        let (mut d, mut na, mut nb) = (0.0, 0.0, 0.0);
        for (x, y) in a.iter().zip(b) {
            d += x * y;
            na += x * x;
            nb += y * y;
        }
        d / (na.sqrt() * nb.sqrt()).max(1e-30)
    }

    fn gpu() -> Option<CudaContext> {
        crate::init().ok()?;
        let dev = CudaDevice::get(0).ok()?;
        let ctx = CudaContext::primary(&dev).ok()?;
        ctx.set_current().ok()?;
        Some(ctx)
    }

    /// One synthetic adapter on the device.
    struct Adapter {
        a: Vec<u16>,
        b: Vec<u16>,
        bias: Option<Vec<u16>>,
        rank: usize,
        k: usize,
        n: usize,
        scale: f32,
        _bufs: Vec<DeviceBuffer>,
        slot: GpuLoraLinearSlot,
    }

    fn adapter(
        rng: &mut Rng,
        rank: usize,
        k: usize,
        n: usize,
        off: usize,
        ld: usize,
        scale: f32,
        bias: bool,
    ) -> Adapter {
        let rp = pad_rank(rank);
        let mut a = vec![0u16; rp * k];
        for j in 0..rank {
            for kk in 0..k {
                a[j * k + kk] = f2bf(rng.f() * 0.1);
            }
        }
        let mut b = vec![0u16; n * rp];
        for nn in 0..n {
            for j in 0..rank {
                b[nn * rp + j] = f2bf(rng.f() * 0.1);
            }
        }
        let bias_v = bias.then(|| (0..n).map(|_| f2bf(rng.f() * 0.05)).collect::<Vec<_>>());
        let (da, db) = (up(&bf_bytes(&a)), up(&bf_bytes(&b)));
        let dbias = bias_v.as_ref().map(|v| up(&bf_bytes(v)));
        let slot = GpuLoraLinearSlot {
            a_ptr: da.as_device_ptr(),
            b_ptr: db.as_device_ptr(),
            bias_ptr: dbias.as_ref().map_or(0, |d| d.as_device_ptr()),
            rank: rank as i32,
            in_features: k as i32,
            row_offset: off as i32,
            out_rows: n as i32,
            ld_out: ld as i32,
            scale,
        };
        let mut bufs = vec![da, db];
        bufs.extend(dbias);
        Adapter {
            a,
            b,
            bias: bias_v,
            rank,
            k,
            n,
            scale,
            _bufs: bufs,
            slot,
        }
    }

    impl Adapter {
        /// fp64 CPU reference delta for row `x`.
        fn delta(&self, x: &[u16]) -> Vec<f64> {
            let rp = pad_rank(self.rank);
            let t: Vec<f64> = (0..self.rank)
                .map(|j| {
                    (0..self.k)
                        .map(|kk| bf2f(self.a[j * self.k + kk]) as f64 * bf2f(x[kk]) as f64)
                        .sum()
                })
                .collect();
            (0..self.n)
                .map(|nn| {
                    let s: f64 = (0..self.rank)
                        .map(|j| t[j] * bf2f(self.b[nn * rp + j]) as f64)
                        .sum();
                    let bias = self.bias.as_ref().map_or(0.0, |b| bf2f(b[nn]) as f64);
                    self.scale as f64 * (s + bias)
                })
                .collect()
        }
    }

    struct Fixture {
        k: LoraKernels,
        s: CudaStream,
        slot: DeviceBuffer,
        _tf: DeviceBuffer,
        _tb: DeviceBuffer,
        sc: LoraScratch,
    }

    fn fixture(max_rows: usize) -> Fixture {
        let k = LoraKernels::load().unwrap();
        let s = CudaStream::new().unwrap();
        let slot = DeviceBuffer::alloc(48).unwrap();
        let tf = DeviceBuffer::alloc(LoraScratch::f32_bytes()).unwrap();
        let tb = DeviceBuffer::alloc(LoraScratch::bf16_bytes(max_rows)).unwrap();
        let sc = LoraScratch {
            tmp_f32: tf.as_device_ptr(),
            tmp_bf16: tb.as_device_ptr(),
            max_rows,
        };
        Fixture {
            k,
            s,
            slot,
            _tf: tf,
            _tb: tb,
            sc,
        }
    }

    impl Fixture {
        fn set(&mut self, slot: &GpuLoraLinearSlot) {
            self.slot
                .copy_from_host(slots_as_bytes(std::slice::from_ref(slot)), &self.s)
                .unwrap();
        }
        /// Runs the hook on fresh copies of `y0` and returns the output bytes.
        fn run(
            &self,
            x: u64,
            ldx: usize,
            y0: &[u8],
            m: usize,
            r_max: usize,
            n_max: usize,
            out: LoraOut,
        ) -> Vec<u8> {
            let y = up(y0);
            self.k
                .apply(
                    &self.s,
                    self.slot.as_device_ptr(),
                    x,
                    ldx,
                    y.as_device_ptr(),
                    m,
                    r_max,
                    n_max,
                    out,
                    &self.sc,
                )
                .unwrap();
            self.s.synchronize().unwrap();
            dl(y.as_device_ptr(), y0.len())
        }
    }

    #[test]
    fn lora_decode_row_independent_and_parity() {
        let Some(_ctx) = gpu() else { return };
        let mut f = fixture(8);
        let mut rng = Rng(0x1234_5678_9abc);
        // (rank, K, N, row_offset, ld, rslora-style scale, bias)
        let cases = [
            (8usize, 2048usize, 512usize, 0usize, 512usize, 2.0f32, false),
            (32, 4096, 2048, 2048, 8192, 16.0 / 32f32.sqrt(), true),
            (5, 300, 77, 13, 100, 0.7, false),
            (128, 2304, 1024, 0, 1024, 0.25, true),
        ];
        for (ci, &(rank, k, n, off, ld, scale, bias)) in cases.iter().enumerate() {
            let ad = adapter(&mut rng, rank, k, n, off, ld, scale, bias);
            f.set(&ad.slot);
            let xs: Vec<u16> = (0..8 * k).map(|_| f2bf(rng.f())).collect();
            let x = up(&bf_bytes(&xs));
            for out in [LoraOut::Bf16Add, LoraOut::F32Add, LoraOut::Bf16Write] {
                let esz = if out == LoraOut::F32Add { 4 } else { 2 };
                let y0: Vec<u8> = (0..8 * ld)
                    .flat_map(|_| {
                        let v = rng.f();
                        if esz == 4 {
                            v.to_le_bytes().to_vec()
                        } else {
                            f2bf(v).to_le_bytes().to_vec()
                        }
                    })
                    .collect();
                let y8 = f.run(x.as_device_ptr(), k, &y0, 8, rank, n, out);
                for r in 0..8 {
                    let xr = x.as_device_ptr() + (r * k * 2) as u64;
                    let y1 = f.run(
                        xr,
                        k,
                        &y0[r * ld * esz..(r + 1) * ld * esz],
                        1,
                        rank,
                        n,
                        out,
                    );
                    assert_eq!(
                        y1,
                        y8[r * ld * esz..(r + 1) * ld * esz],
                        "case {ci} {out:?}: M=1 != row {r} of M=8"
                    );
                    let d = ad.delta(&xs[r * k..(r + 1) * k]);
                    let got: Vec<f64> = (0..n)
                        .map(|nn| {
                            let i = (r * ld + off + nn) * esz;
                            let (new, old) = if esz == 4 {
                                (
                                    f32::from_le_bytes(y8[i..i + 4].try_into().unwrap()) as f64,
                                    f32::from_le_bytes(y0[i..i + 4].try_into().unwrap()) as f64,
                                )
                            } else {
                                (
                                    bf2f(u16::from_le_bytes([y8[i], y8[i + 1]])) as f64,
                                    bf2f(u16::from_le_bytes([y0[i], y0[i + 1]])) as f64,
                                )
                            };
                            if out == LoraOut::Bf16Write {
                                new
                            } else {
                                new - old
                            }
                        })
                        .collect();
                    let cos = cosine(&got, &d);
                    let tol = if esz == 4 { 0.999999 } else { 0.999 };
                    assert!(cos >= tol, "case {ci} {out:?} row {r}: cos {cos}");
                }
                // untouched columns outside [off, off + n)
                for r in 0..8 {
                    for c in (0..ld).filter(|c| *c < off || *c >= off + n) {
                        let i = (r * ld + c) * esz;
                        assert_eq!(
                            y8[i..i + esz],
                            y0[i..i + esz],
                            "case {ci}: column {c} touched"
                        );
                    }
                }
            }
            println!("lora decode case {ci} (r {rank}, K {k}, N {n}, off {off}): M=1 == M=8 rows (0 ULP), parity ok");
        }
    }

    #[test]
    fn lora_prefill_mma_parity() {
        let Some(_ctx) = gpu() else { return };
        let mut f = fixture(513);
        let mut rng = Rng(0xfeed_beef);
        for &(m, rank, k, n, off, ld) in &[
            (64usize, 16usize, 2048usize, 512usize, 0usize, 512usize),
            (513, 32, 2304, 3072, 0, 3072),
            (100, 7, 333, 70, 5, 90),
        ] {
            let ad = adapter(&mut rng, rank, k, n, off, ld, 0.5, true);
            f.set(&ad.slot);
            let xs: Vec<u16> = (0..m * k).map(|_| f2bf(rng.f())).collect();
            let x = up(&bf_bytes(&xs));
            let y0: Vec<u8> = (0..m * ld).flat_map(|_| rng.f().to_le_bytes()).collect();
            let y = f.run(x.as_device_ptr(), k, &y0, m, rank, n, LoraOut::F32Add);
            let mut got = Vec::new();
            let mut want = Vec::new();
            for r in 0..m {
                let d = ad.delta(&xs[r * k..(r + 1) * k]);
                for (nn, &dn) in d.iter().enumerate().take(n) {
                    let i = (r * ld + off + nn) * 4;
                    let new = f32::from_le_bytes(y[i..i + 4].try_into().unwrap()) as f64;
                    let old = f32::from_le_bytes(y0[i..i + 4].try_into().unwrap()) as f64;
                    got.push(new - old);
                    want.push(dn);
                }
            }
            let cos = cosine(&got, &want);
            println!("lora prefill MMA M={m} r={rank} K={k} N={n}: cos {cos:.8}");
            assert!(cos >= 0.99999, "prefill cos {cos}");
        }
    }

    #[test]
    fn lora_graph_slot_swap_bitexact() {
        let Some(_ctx) = gpu() else { return };
        let mut f = fixture(64);
        let mut rng = Rng(0xabcdef);
        let (k, n) = (2048usize, 1024usize);
        let a1 = adapter(&mut rng, 16, k, n, 0, n, 1.0, false);
        let a2 = adapter(&mut rng, 32, k, n, 0, n, 0.5, true);
        let base = GpuLoraLinearSlot::inactive(k, 0, n, n);
        for m in [1usize, 8, 37] {
            let xs: Vec<u16> = (0..m * k).map(|_| f2bf(rng.f())).collect();
            let x = up(&bf_bytes(&xs));
            let y0 = bf_bytes(&(0..m * n).map(|_| f2bf(rng.f())).collect::<Vec<_>>());
            let mut y = up(&y0);
            let yp = y.as_device_ptr();
            let graph = CudaGraphExec::capture(&f.s, || {
                f.k.apply(
                    &f.s,
                    f.slot.as_device_ptr(),
                    x.as_device_ptr(),
                    k,
                    yp,
                    m,
                    32,
                    n,
                    LoraOut::Bf16Add,
                    &f.sc,
                )
            })
            .unwrap();
            for (name, slot) in [
                ("a1", &a1.slot),
                ("base", &base),
                ("a2", &a2.slot),
                ("a1", &a1.slot),
            ] {
                f.set(slot);
                let eager = f.run(x.as_device_ptr(), k, &y0, m, 32, n, LoraOut::Bf16Add);
                y.copy_from_host(&y0, &f.s).unwrap();
                graph.launch(&f.s).unwrap();
                f.s.synchronize().unwrap();
                let got = dl(yp, y0.len());
                assert_eq!(got, eager, "M={m} {name}: graph != eager");
                if name == "base" {
                    assert_eq!(got, y0, "M={m}: rank 0 touched y");
                } else {
                    assert_ne!(got, y0, "M={m} {name}: adapter had no effect");
                }
            }
            println!("lora graph M={m}: a1 -> base -> a2 -> a1 slot swaps == eager (0 ULP), base untouched");
        }
    }

    /// Device time of one LoRA side branch (shrink + expand) per shape, measured over a
    /// CUDA graph of 100 back-to-back hooks (no launch gaps).
    #[test]
    fn lora_kernel_timings() {
        let Some(_ctx) = gpu() else { return };
        let mut f = fixture(512);
        let mut rng = Rng(4242);
        for (k, n, rank) in [
            (2048usize, 8192usize, 16usize),
            (2304, 3072, 16),
            (2304, 3072, 64),
        ] {
            let ad = adapter(&mut rng, rank, k, n, 0, n, 1.0, false);
            f.set(&ad.slot);
            let mut line = format!("lora K={k} N={n} r={rank}:");
            for m in [1usize, 8, 512] {
                let xs: Vec<u16> = (0..m * k).map(|_| f2bf(rng.f())).collect();
                let x = up(&bf_bytes(&xs));
                let y = up(&vec![0u8; m * n * 2]);
                let graph = CudaGraphExec::capture(&f.s, || {
                    for _ in 0..100 {
                        f.k.apply(
                            &f.s,
                            f.slot.as_device_ptr(),
                            x.as_device_ptr(),
                            k,
                            y.as_device_ptr(),
                            m,
                            rank,
                            n,
                            LoraOut::Bf16Add,
                            &f.sc,
                        )?;
                    }
                    Ok(())
                })
                .unwrap();
                graph.launch(&f.s).unwrap();
                let (t0, t1) = (
                    crate::CudaEvent::new().unwrap(),
                    crate::CudaEvent::new().unwrap(),
                );
                t0.record(&f.s).unwrap();
                for _ in 0..5 {
                    graph.launch(&f.s).unwrap();
                }
                t1.record(&f.s).unwrap();
                t1.synchronize().unwrap();
                let us = t1.elapsed_ms(&t0).unwrap() as f64 * 1000.0 / 500.0;
                line.push_str(&format!(" M={m} {us:.2} us"));
            }
            println!("{line}");
        }
    }

    #[test]
    fn lora_merge_matches_reference() {
        let Some(_ctx) = gpu() else { return };
        let f = fixture(8);
        let mut rng = Rng(77);
        let (k, n_total, n, off, rank) = (512usize, 96usize, 64usize, 16usize, 8usize);
        let ad = adapter(&mut rng, rank, k, n, off, n_total, 0.75, false);
        let w: Vec<u16> = (0..n_total * k).map(|_| f2bf(rng.f() * 0.2)).collect();
        let dw = up(&bf_bytes(&w));
        f.k.merge_bf16(
            &f.s,
            dw.as_device_ptr(),
            k,
            ad.slot.a_ptr,
            ad.slot.b_ptr,
            rank,
            n,
            k,
            off,
            0.75,
        )
        .unwrap();
        f.s.synchronize().unwrap();
        let got = dl(dw.as_device_ptr(), w.len() * 2);
        let rp = pad_rank(rank);
        let mut max_err = 0f64;
        for row in 0..n_total {
            for kk in 0..k {
                let g = bf2f(u16::from_le_bytes([
                    got[(row * k + kk) * 2],
                    got[(row * k + kk) * 2 + 1],
                ])) as f64;
                let mut want = bf2f(w[row * k + kk]) as f64;
                if (off..off + n).contains(&row) {
                    let nn = row - off;
                    let d: f64 = (0..rank)
                        .map(|j| bf2f(ad.b[nn * rp + j]) as f64 * bf2f(ad.a[j * k + kk]) as f64)
                        .sum();
                    want += 0.75 * d;
                } else {
                    assert_eq!(g, want, "untouched row {row} changed");
                }
                max_err = max_err.max((g - want).abs() / want.abs().max(1e-2));
            }
        }
        assert!(max_err < 1e-2, "merge rel err {max_err}");
    }
}
