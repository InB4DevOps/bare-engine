use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_nvcc() -> PathBuf {
    if let Ok(cuda_home) = env::var("CUDA_HOME") {
        let candidate = Path::new(&cuda_home).join("bin/nvcc");
        if candidate.is_file() {
            return candidate;
        }
    }
    let default_nvcc = Path::new("/usr/local/cuda/bin/nvcc");
    if default_nvcc.is_file() {
        return default_nvcc.to_path_buf();
    }
    PathBuf::from("nvcc")
}

fn compile_cubin(nvcc: &Path, src: &Path, out: &Path, arch_num: &str) -> Result<(), String> {
    let status = Command::new(nvcc)
        .arg("-cubin")
        .arg(format!("-gencode=arch=compute_{arch_num},code=sm_{arch_num}"))
        .arg("-O3")
        .arg(src)
        .arg("-o")
        .arg(out)
        .status()
        .map_err(|e| format!("failed to invoke nvcc ({}): {e}", nvcc.display()))?;

    if status.success() {
        Ok(())
    } else {
        Err(format!(
            "nvcc -gencode=arch=compute_{arch_num},code=sm_{arch_num} exited with {status}"
        ))
    }
}

fn compile_kernel(nvcc: &Path, src_rel: &str, cubin_name: &str, out_dir: &Path) {
    println!("cargo:rerun-if-changed={src_rel}");
    let src = PathBuf::from(src_rel);
    let out = out_dir.join(cubin_name);
    if let Err(err_121a) = compile_cubin(nvcc, &src, &out, "121a") {
        println!(
            "cargo:warning=nvcc sm_121a failed for {src_rel} ({err_121a}); falling back to sm_121"
        );
        if let Err(err_121) = compile_cubin(nvcc, &src, &out, "121") {
            panic!("failed to compile {src_rel} for sm_121a or sm_121: {err_121}");
        }
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=CUDA_HOME");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let nvcc = find_nvcc();

    compile_kernel(&nvcc, "kernels/smoke.cu", "smoke.cubin", &out_dir);
    compile_kernel(&nvcc, "kernels/inkling2.cu", "inkling2.cubin", &out_dir);
    compile_kernel(&nvcc, "kernels/fp8_dense.cu", "fp8_dense.cubin", &out_dir);
    compile_kernel(&nvcc, "kernels/prefill_mma.cu", "prefill_mma.cubin", &out_dir);
    compile_kernel(&nvcc, "kernels/qwen.cu", "qwen.cubin", &out_dir);
    compile_kernel(&nvcc, "kernels/dspark.cu", "dspark.cubin", &out_dir);
    compile_kernel(&nvcc, "kernels/dflash2.cu", "dflash2.cubin", &out_dir);
    compile_kernel(&nvcc, "kernels/vision.cu", "vision.cubin", &out_dir);

    println!("cargo:rustc-link-search=native=/lib/aarch64-linux-gnu");
    println!("cargo:rustc-link-search=native=/usr/lib/aarch64-linux-gnu");
    println!("cargo:rustc-link-lib=cuda");
}
