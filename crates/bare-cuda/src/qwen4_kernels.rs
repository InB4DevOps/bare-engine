use crate::{CudaError, CudaModule, CudaStream};
use std::ffi::c_void;

pub struct Qwen4Kernels(CudaModule);

// Keep each typed signature adjacent to its grid and CUDA symbol. All launches
// copy these scalar parameters before the driver call returns.
macro_rules! launch {
    ($self:ident, $name:literal, $stream:ident, $grid:expr, $block:expr, $($arg:ident),+) => {{
        let mut args = [$(std::ptr::addr_of_mut!($arg).cast::<c_void>()),+];
        let function = $self.0.function($name)?;
        unsafe { function.launch(($grid, 1, 1), ($block, 1, 1), 0, $stream, &mut args) }
    }};
}

impl Qwen4Kernels {
    pub fn recurrent(
        &self,
        stream: &CudaStream,
        mut x: u64,
        mut state: u64,
        mut out: u64,
    ) -> Result<(), CudaError> {
        launch!(self, "q4_recurrent", stream, 512, 256, x, state, out)
    }

    pub fn attention(
        &self,
        stream: &CudaStream,
        mut n: u32,
        mut ids: u64,
        mut q: u64,
        mut keys: u64,
        mut values: u64,
        mut scores: u64,
        mut out: u64,
    ) -> Result<(), CudaError> {
        launch!(
            self,
            "q4_scores",
            stream,
            (16 * n).div_ceil(8),
            256,
            n,
            ids,
            q,
            keys,
            scores
        )?;
        launch!(self, "q4_softmax", stream, 16, 256, n, scores)?;
        launch!(
            self,
            "q4_values",
            stream,
            16,
            256,
            n,
            ids,
            scores,
            values,
            out
        )
    }
    pub fn load() -> Result<Self, CudaError> {
        CudaModule::from_cubin(include_bytes!(concat!(env!("OUT_DIR"), "/qwen4.cubin"))).map(Self)
    }

    pub fn dense(
        &self,
        stream: &CudaStream,
        mut rows: u32,
        mut cols: u32,
        mut x: u64,
        mut w: u64,
        mut out: u64,
    ) -> Result<(), CudaError> {
        launch!(
            self,
            "q4_dense",
            stream,
            rows.div_ceil(8),
            256,
            rows,
            cols,
            x,
            w,
            out
        )
    }

    pub fn quantize(
        &self,
        stream: &CudaStream,
        mut cols: u32,
        mut x: u64,
        mut scale: f32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        launch!(
            self,
            "q4_quantize",
            stream,
            cols.div_ceil(256),
            256,
            cols,
            x,
            scale,
            out
        )
    }

    pub fn expert(
        &self,
        stream: &CudaStream,
        mut rows: u32,
        mut cols: u32,
        mut x: u64,
        mut w: u64,
        mut scales: u64,
        mut global: f32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        launch!(
            self,
            "q4_expert",
            stream,
            rows.div_ceil(8),
            256,
            rows,
            cols,
            x,
            w,
            scales,
            global,
            out
        )
    }
}
