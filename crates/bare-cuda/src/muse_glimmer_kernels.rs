//! Launch wrappers for `kernels/muse_glimmer.cu`.
use crate::{CudaError, CudaModule, CudaStream};
use std::ffi::c_void;

pub struct MuseGlimmerKernels {
    _module: CudaModule,
    embed: *mut c_void,
    norm: *mut c_void,
    quantize: *mut c_void,
    swiglu: *mut c_void,
    qkv: *mut c_void,
    attention: *mut c_void,
    logits: *mut c_void,
}

// SAFETY: immutable function handles are owned by the module and can be
// launched on another thread after making the CUDA context current.
unsafe impl Send for MuseGlimmerKernels {}

macro_rules! launch {
    ($f:expr,$stream:expr,$x:expr,$y:expr,$threads:expr,$($arg:ident),+) => {{
        let mut params=[$(std::ptr::addr_of!($arg).cast_mut().cast::<c_void>()),+];
        // SAFETY: the driver copies these arguments during launch. Types and
        // order match the corresponding extern "C" kernel.
        crate::check(unsafe {crate::ffi::cuLaunchKernel($f,$x,$y,1,$threads,1,1,0,
            $stream.raw(),params.as_mut_ptr(),std::ptr::null_mut())},stringify!($f))
    }};
}
impl MuseGlimmerKernels {
    pub fn load() -> Result<Self, CudaError> {
        let module = CudaModule::from_cubin(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/muse_glimmer.cubin"
        )))?;
        let get = |name: &str| module.function(name).map(|f| f.raw());
        Ok(Self {
            embed: get("mg_embed")?,
            norm: get("mg_norm")?,
            quantize: get("mg_quantize")?,
            swiglu: get("mg_swiglu")?,
            qkv: get("mg_qkv")?,
            attention: get("mg_attention")?,
            logits: get("mg_logits")?,
            _module: module,
        })
    }

    pub fn embed(
        &self,
        s: &CudaStream,
        w: u64,
        sc: u64,
        global: u64,
        out: u64,
    ) -> Result<(), CudaError> {
        launch!(self.embed, s, 13, 1, 256, w, sc, global, out)
    }
    pub fn norm(
        &self,
        s: &CudaStream,
        x: u64,
        w: u64,
        out: u64,
        width: u32,
        rows: u32,
        eps: f32,
        centered: bool,
        residual: bool,
    ) -> Result<(), CudaError> {
        let centered = i32::from(centered);
        let residual = i32::from(residual);
        launch!(self.norm, s, rows, 1, 256, x, w, out, width, eps, centered, residual)
    }
    pub fn quantize(
        &self,
        s: &CudaStream,
        x: u64,
        out: u64,
        n: u32,
        global: f32,
    ) -> Result<(), CudaError> {
        launch!(self.quantize, s, n.div_ceil(256), 1, 256, x, out, n, global)
    }
    pub fn swiglu(&self, s: &CudaStream, gate: u64, up: u64, rows: u32) -> Result<(), CudaError> {
        launch!(self.swiglu, s, rows * (19968 / 256), 1, 256, gate, up)
    }
    pub fn qkv(
        &self,
        s: &CudaStream,
        q: u64,
        k: u64,
        v: u64,
        keys: u64,
        values: u64,
        pos: u32,
        capacity: u32,
        theta: f32,
        rows: u32,
    ) -> Result<(), CudaError> {
        launch!(self.qkv, s, 34, rows, 32, q, k, v, keys, values, pos, capacity, theta)
    }
    pub fn attention(
        &self,
        s: &CudaStream,
        q: u64,
        keys: u64,
        values: u64,
        gate: u64,
        out: u64,
        pos: u32,
        capacity: u32,
        window: u32,
        rows: u32,
    ) -> Result<(), CudaError> {
        launch!(
            self.attention,
            s,
            32,
            rows,
            256,
            q,
            keys,
            values,
            gate,
            out,
            pos,
            capacity,
            window
        )
    }
    pub fn logits(&self, s: &CudaStream, x: u64, out: u64, n: u32) -> Result<(), CudaError> {
        launch!(self.logits, s, n.div_ceil(256), 1, 256, x, out, n)
    }
}
