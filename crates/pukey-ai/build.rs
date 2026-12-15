fn main() {
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    #[cfg(target_os = "linux")]
    if let Ok(libtorch) = std::env::var("LIBTORCH") {
        let lib_dir = std::path::Path::new(&libtorch).join("lib");
        if lib_dir.join("libtorch_cuda.so").is_file() {
            // GNU ld defaults to --as-needed, which strips libtorch_cuda.so because torch-sys
            // only references libtorch_cpu symbols directly, causing tch::Cuda::is_available() == false.
            // Scoped to bins/tests (never proc-macro .so plugins loaded by rustc).
            let dir_arg = format!("-L{}", lib_dir.display());
            for flag in [&dir_arg, "-Wl,--no-as-needed", "-ltorch_cuda", "-ltorch"] {
                println!("cargo:rustc-link-arg={flag}");
            }
        }
    }
}
