use crate::{CudaError, CudaModule, CudaStream};
use std::ffi::c_void;

pub struct CausalBlockAttention(CudaModule);

impl CausalBlockAttention {
    pub fn load() -> Result<Self, CudaError> {
        Ok(Self(CudaModule::from_cubin(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/qwen4_dflash2.cubin"
        )))?))
    }

    /// # Safety
    /// All addresses must remain valid on `stream`: BF16 Q/out [8,16,128],
    /// context K/V [len,2,128] and block K/V [8,2,128]. Output must be disjoint.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward(
        &self,
        stream: &CudaStream,
        mut q: u64,
        mut ck: u64,
        mut cv: u64,
        mut bk: u64,
        mut bv: u64,
        mut len: i32,
        mut out: u64,
    ) -> Result<(), CudaError> {
        let mut args = [
            &raw mut q as *mut c_void,
            (&raw mut ck).cast(),
            (&raw mut cv).cast(),
            (&raw mut bk).cast(),
            (&raw mut bv).cast(),
            (&raw mut len).cast(),
            (&raw mut out).cast(),
        ];
        unsafe {
            self.0.function("qwen4_dflash_attention")?.launch(
                (16, 8, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
    }
}
