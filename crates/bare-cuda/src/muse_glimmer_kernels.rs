//! Launch wrappers for `kernels/muse_glimmer.cu`.
use crate::{CudaError, CudaModule, CudaStream};
use std::ffi::c_void;

pub struct MuseGlimmerKernels {
    _module: CudaModule,
    projections: [*mut c_void; 8],
    dp: [*mut c_void; 8],
    pack_int: *mut c_void,
    norm_fast: *mut c_void,
    tree_att: *mut c_void,
    draft_att: *mut c_void,
    draft_logits: *mut c_void,
    winners: *mut c_void,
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
        let specialized = |prefix: &str| -> Result<_, CudaError> {
            let mut funcs = [std::ptr::null_mut(); 8];
            for (i, dst) in funcs.iter_mut().enumerate() {
                *dst = get(&format!("{prefix}{}", i + 1))?;
            }
            Ok(funcs)
        };
        Ok(Self {
            projections: specialized("projection")?,
            dp: specialized("dp")?,
            pack_int: get("pack_int")?,
            norm_fast: get("norm_fast")?,
            tree_att: get("tree_att")?,
            draft_att: get("draft_att")?,
            draft_logits: get("draft_logits")?,
            winners: get("winners")?,
            embed: get("mg_embed")?,
            norm: get("mg_norm")?,
            quantize: get("mg_quantize")?,
            swiglu: get("mg_swiglu")?,
            qkv: get("mg_qkv")?,
            attention: get("fast_att")?,
            logits: get("mg_logits")?,
            _module: module,
        })
    }

    /// One warp per output. `packed` selects the activation layout from `pack_int`.
    pub fn projection(
        &self,
        s: &CudaStream,
        x: u64,
        w: u64,
        sc: u64,
        g: u64,
        k: i32,
        n: i32,
        y: u64,
        rows: u32,
        packed: bool,
    ) -> Result<(), CudaError> {
        // Each warp computes a full output and each scale covers 16 inputs.
        // Neither the grid nor the specialized CUDA loops handle a tail.
        if !(1..=8).contains(&rows) || k <= 0 || k % 16 != 0 || n <= 0 || n % 8 != 0 {
            return Err(CudaError {
                code: -1,
                name: "SHAPE".into(),
                message: format!("expected 1..=8 rows, k multiple of 16, n multiple of 8 (rows={rows}, k={k}, n={n})"),
                op: "muse_glimmer_projection",
            });
        }
        let funcs = if packed { &self.dp } else { &self.projections };
        let f = funcs[rows as usize - 1];
        launch!(f, s, n as u32 / 8, 1, 256, x, w, sc, g, k, n, y)
    }

    pub fn pack_int(
        &self,
        s: &CudaStream,
        x: u64,
        out: u64,
        n: u32,
        global: f32,
    ) -> Result<(), CudaError> {
        if n == 0 || !n.is_multiple_of(256) {
            return Err(CudaError {
                code: -1,
                name: "SHAPE".into(),
                message: format!("expected a positive multiple of 256 elements (n={n})"),
                op: "muse_glimmer_pack_int",
            });
        }
        launch!(self.pack_int, s, n / 256, 1, 256, x, out, n, global)
    }

    /// `branch` is the first logical row replaced by the alternative at `main`.
    pub fn tree(
        &self,
        s: &CudaStream,
        q: u64,
        k: u64,
        v: u64,
        keys: u64,
        values: u64,
        gate: u64,
        out: u64,
        pos: u32,
        cap: u32,
        theta: f32,
        window: u32,
        rows: u32,
        main: u32,
        branch: u32,
    ) -> Result<(), CudaError> {
        let skip = main - branch;
        launch!(self.qkv, s, 34, rows, 32, q, k, v, keys, values, pos, cap, theta, main, skip)?;
        launch!(
            self.tree_att,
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
            cap,
            window,
            main,
            branch
        )
    }
    pub fn draft_att(
        &self,
        s: &CudaStream,
        q: u64,
        k: u64,
        v: u64,
        out: u64,
        pos: i32,
        cap: i32,
        window: i32,
        rows: u32,
    ) -> Result<(), CudaError> {
        let gate = 0u64;
        launch!(
            self.draft_att,
            s,
            32,
            rows,
            256,
            q,
            k,
            v,
            gate,
            out,
            pos,
            cap,
            window
        )
    }
    pub fn draft_logits(&self, s: &CudaStream, x: u64, out: u64, n: u32) -> Result<(), CudaError> {
        launch!(self.draft_logits, s, n.div_ceil(256), 1, 256, x, out, n)
    }
    pub fn winners(
        &self,
        s: &CudaStream,
        x: u64,
        out: u64,
        n: u32,
        rows: u32,
    ) -> Result<(), CudaError> {
        launch!(self.winners, s, rows, 1, 1024, x, out, n)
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
        let f = if width == 6656 {
            self.norm_fast
        } else {
            self.norm
        };
        launch!(f, s, rows, 1, 256, x, w, out, width, eps, centered, residual)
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
        let skip = 0u32;
        launch!(self.qkv, s, 34, rows, 32, q, k, v, keys, values, pos, capacity, theta, rows, skip)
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
