#[cfg(target_os = "linux")]
use std::path::{Path, PathBuf};

#[cfg(target_os = "linux")]
fn find_subdir_with(base: &Path, sub: &str, file: &str) -> Option<PathBuf> {
    let entries = std::fs::read_dir(base).ok()?;
    for entry in entries.flatten() {
        let cand = entry.path().join(sub);
        if cand.join(file).is_file() {
            return Some(cand);
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn find_cudart_so(nvidia_root: &Path) -> Option<(PathBuf, String)> {
    let entries = std::fs::read_dir(nvidia_root).ok()?;
    for entry in entries.flatten() {
        let lib_dir = entry.path().join("lib");
        if let Ok(files) = std::fs::read_dir(&lib_dir) {
            for f in files.flatten() {
                let name = f.file_name().to_string_lossy().into_owned();
                if name.starts_with("libcudart.so.") && !name.ends_with(".a") {
                    return Some((lib_dir, name));
                }
            }
        }
    }
    None
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(has_cuda_graph)");
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    println!("cargo:rerun-if-env-changed=LIBTORCH_CXX11_ABI");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-changed=src/bridge.cpp");

    #[cfg(target_os = "linux")]
    {
        let Some(libtorch_env) = std::env::var_os("LIBTORCH") else {
            println!(
                "cargo:warning=pukey-cuda: LIBTORCH not set; building without CUDA Graph support"
            );
            return;
        };
        let libtorch = PathBuf::from(&libtorch_env);
        let inc = libtorch.join("include");
        if !inc.join("ATen/cuda/CUDAGraph.h").is_file() {
            println!(
                "cargo:warning=pukey-cuda: {}/ATen/cuda/CUDAGraph.h not found; building without CUDA Graph support",
                inc.display()
            );
            return;
        }

        let cxx11_abi = std::env::var("LIBTORCH_CXX11_ABI").unwrap_or_else(|_| "1".to_string());
        let mut build = cc::Build::new();
        build
            .cpp(true)
            .file("src/bridge.cpp")
            .flag("-std=c++20")
            .flag("-O2")
            .flag("-Wno-interference-size")
            .flag("-Wno-unused-parameter")
            .warnings(false)
            .define("_GLIBCXX_USE_CXX11_ABI", cxx11_abi.as_str())
            .include(&inc)
            .include(inc.join("torch/csrc/api/include"));

        // Prefer matching CUDA headers shipped inside the Python `.venv` `nvidia/` package,
        // falling back to system CUDA headers (`crt/host_config.h`, etc.).
        let nvidia_root = libtorch.parent().map(|p| p.join("nvidia"));
        let mut found_cuda_runtime_h = false;
        if let Some(ref nv) = nvidia_root
            && let Some(cu_inc) = find_subdir_with(nv, "include", "cuda_runtime.h")
        {
            build.include(cu_inc);
            found_cuda_runtime_h = true;
        }
        if let Ok(cuda_home) = std::env::var("CUDA_HOME") {
            let p = PathBuf::from(cuda_home).join("include");
            if p.is_dir() {
                if p.join("cuda_runtime.h").is_file() {
                    found_cuda_runtime_h = true;
                }
                build.include(p);
            }
        }
        let sys_cuda_inc = Path::new("/usr/local/cuda/include");
        if sys_cuda_inc.is_dir() {
            if sys_cuda_inc.join("cuda_runtime.h").is_file() {
                found_cuda_runtime_h = true;
            }
            build.include(sys_cuda_inc);
        }
        if !found_cuda_runtime_h {
            println!(
                "cargo:warning=pukey-cuda: cuda_runtime.h not found; building without CUDA Graph support"
            );
            return;
        }

        build.compile("pukey_cuda_bridge");

        println!("cargo:rustc-cfg=has_cuda_graph");
        println!(
            "cargo:rustc-link-search=native={}",
            libtorch.join("lib").display()
        );
        println!("cargo:rustc-link-lib=dylib=torch_cuda");
        println!("cargo:rustc-link-lib=dylib=c10_cuda");
        println!("cargo:rustc-link-lib=dylib=torch_cpu");
        println!("cargo:rustc-link-lib=dylib=c10");

        if let Some(ref nv) = nvidia_root
            && let Some((lib_dir, soname)) = find_cudart_so(nv)
        {
            println!("cargo:rustc-link-search=native={}", lib_dir.display());
            println!("cargo:rustc-link-lib=dylib:+verbatim={soname}");
        } else {
            if let Ok(cuda_home) = std::env::var("CUDA_HOME") {
                let lib64 = PathBuf::from(cuda_home).join("lib64");
                if lib64.is_dir() {
                    println!("cargo:rustc-link-search=native={}", lib64.display());
                }
            }
            println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
            println!("cargo:rustc-link-lib=dylib=cudart");
        }
    }
}
