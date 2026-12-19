use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Every kernel is built for exactly this target: NVIDIA GB10 (DGX Spark), compute
/// capability 12.1 with the architecture-specific feature set ("a"). `prefill_mma.cu`'s
/// block-scaled `mma.sync ... block_scale` paths exist only under
/// `__CUDA_ARCH_FEAT_SM121_ALL` and would compile to `__trap()` on plain `sm_121`, so
/// there is deliberately no fallback target.
const GENCODE: &str = "-gencode=arch=compute_121a,code=sm_121a";

fn cuda_home() -> PathBuf {
    env::var_os("CUDA_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/usr/local/cuda"))
}

fn find_nvcc() -> PathBuf {
    let candidate = cuda_home().join("bin/nvcc");
    if candidate.is_file() {
        return candidate;
    }
    let default_nvcc = Path::new("/usr/local/cuda/bin/nvcc");
    if default_nvcc.is_file() {
        return default_nvcc.to_path_buf();
    }
    PathBuf::from("nvcc")
}

fn compile_kernel(nvcc: &Path, src_rel: &str, cubin_name: &str, out_dir: &Path) {
    println!("cargo:rerun-if-changed={src_rel}");
    let out = out_dir.join(cubin_name);
    let status = Command::new(nvcc)
        .arg("-cubin")
        .arg(GENCODE)
        .arg("-O3")
        .arg(src_rel)
        .arg("-o")
        .arg(&out)
        .status()
        .unwrap_or_else(|e| {
            panic!(
                "failed to run nvcc ({}): {e}\n\
                 BARE needs CUDA 12.9+ (13.0 recommended; sm_121 first shipped in 12.9) for NVIDIA GB10 sm_121a; \
                 set CUDA_HOME or put nvcc on PATH.",
                nvcc.display()
            )
        });
    if !status.success() {
        panic!(
            "nvcc {GENCODE} failed for {src_rel} ({status}).\n\
             BARE targets only NVIDIA GB10 (sm_121a) and needs CUDA 12.9+ / 13.0 (12.8 and older lack sm_121); \
             there is no sm_121 fallback because the block-scaled MMA kernels require the \
             architecture-specific feature set."
        );
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=BARE_CUDA_STUBS");
    println!("cargo:rerun-if-changed=kernels/nvfp4_mma.cuh");
    println!("cargo:rerun-if-changed=kernels/qwen35_nvfp4_tma.cuh");
    println!("cargo:rerun-if-changed=kernels/qwen35_fp8_cache.cuh");
    println!("cargo:rerun-if-changed=kernels/qwen35_flash.cuh");
    println!("cargo:rerun-if-changed=kernels/qwen35_solo.cuh");
    println!("cargo:rerun-if-changed=kernels/muse_glimmer_decode.cuh");
    println!("cargo:rerun-if-changed=kernels/muse_glimmer_dp4a.cuh");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let nvcc = find_nvcc();

    compile_kernel(&nvcc, "kernels/smoke.cu", "smoke.cubin", &out_dir);
    compile_kernel(&nvcc, "kernels/inkling2.cu", "inkling2.cubin", &out_dir);
    compile_kernel(&nvcc, "kernels/fp8_dense.cu", "fp8_dense.cubin", &out_dir);
    compile_kernel(&nvcc, "kernels/prefill_mma.cu", "prefill_mma.cubin", &out_dir);
    compile_kernel(&nvcc, "kernels/qwen.cu", "qwen.cubin", &out_dir);
    compile_kernel(&nvcc, "kernels/qwen35.cu", "qwen35.cubin", &out_dir);
    compile_kernel(&nvcc, "kernels/dspark.cu", "dspark.cubin", &out_dir);
    compile_kernel(&nvcc, "kernels/dflash2.cu", "dflash2.cubin", &out_dir);
    compile_kernel(&nvcc, "kernels/vision.cu", "vision.cubin", &out_dir);
    compile_kernel(&nvcc, "kernels/qwen4.cu", "qwen4.cubin", &out_dir);
    compile_kernel(&nvcc, "kernels/lora.cu", "lora.cubin", &out_dir);
    compile_kernel(&nvcc, "kernels/muse_glimmer.cu", "muse_glimmer.cubin", &out_dir);

    // Headless CI (no GPU driver installed): link against the toolkit's libcuda.so stub.
    // The resulting binaries build and link but need a real driver to run.
    if env::var("BARE_CUDA_STUBS").is_ok_and(|v| v == "1") {
        println!(
            "cargo:rustc-link-search=native={}",
            cuda_home().join("lib64/stubs").display()
        );
        println!("cargo:rustc-link-search=native=/usr/local/cuda/targets/sbsa-linux/lib/stubs");
    }
    println!("cargo:rustc-link-search=native=/lib/aarch64-linux-gnu");
    println!("cargo:rustc-link-search=native=/usr/lib/aarch64-linux-gnu");
    println!("cargo:rustc-link-lib=cuda");
}
