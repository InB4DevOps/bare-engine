//! Glimmer image kernels. All pitches except linear and norm are fixed by ViT-G/14.
use crate::{CudaModule, CudaStream};

pub struct VisionKernels(CudaModule);
impl VisionKernels {
    pub fn load() -> Result<Self, String> {
        CudaModule::from_cubin(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/muse_glimmer_vision.cubin"
        )))
        .map(Self)
        .map_err(|e| e.to_string())
    }
}

macro_rules! kernel {
    ($name:ident ($($arg:ident:$ty:ty),*) => $grid:expr, $threads:expr) => {
        impl VisionKernels {
            /// # Safety
            /// All addresses must refer to buffers of the kernel's declared shape
            /// on the current device and remain valid until stream completion.
            pub unsafe fn $name(
                &self, stream: &CudaStream, $(mut $arg: $ty),*
            ) -> Result<(), String> {
                let f = self.0.function(stringify!($name)).map_err(|e| e.to_string())?;
                unsafe {
                    f.launch($grid, ($threads, 1, 1), 0, stream,
                        &mut [$(std::ptr::addr_of_mut!($arg).cast()),*])
                }.map_err(|e| e.to_string())
            }
        }
    }
}

kernel!(linear(x:u64,w:u64,scale:u64,global:u64,bias:u64,out:u64,m:u32,n:u32,k:u32,gelu:u32,skip:u64) => (n.div_ceil(64),m.div_ceil(64),1),128);
kernel!(position(x:u64,table:u64,h:u32,w:u32) => (h*w,1,1),256);
kernel!(flash(q:u64,k:u64,v:u64,out:u64,start:u32,len:u32) => (len.div_ceil(64),16,1),128);
kernel!(mg_norm(x:u64,out:u64,w:u64,bias:u64,width:u32,gather:u64,scatter:u64,rows:u32,error:u64) => (rows,1,1),256);
kernel!(split_rotate(src:u64,q:u64,k:u64,value:u64,idx:u64,width:u32,rows:u32) => (rows,1,1),192);
kernel!(split_activation(x:u64,packed:u64,count:u32) => (count.div_ceil(256),1,1),256);
kernel!(mx_linear(x:u64,w:u64,scale:u64,bias:u64,out:u64,m:u32,n:u32,k:u32,error:u64) => (n.div_ceil(128),m.div_ceil(128),1),256);
kernel!(expand_fc1(w:u64,scales:u64,global:u64,out:u64) => (8960*1536/(32*256),1,1),256);
kernel!(dense(x:u64,w:u64,bias:u64,out:u64,m:u32,n:u32,k:u32,gelu:u32,error:u64) => (n.div_ceil(128),m.div_ceil(128),1),256);
kernel!(expand_fc2(w:u64,scales:u64,out:u64) => (8960*1536/(4*256),1,1),256);
