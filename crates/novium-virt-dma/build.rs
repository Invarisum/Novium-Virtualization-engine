use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let cxx_dir = workspace_root.join("cxx");
    let include_dir = workspace_root.join("include");

    let mut build = cc::Build::new();
    build
        .file(cxx_dir.join("nve_dma.cc"))
        .file(cxx_dir.join("nve_kvcache.cc"))
        .include(&include_dir)
        .cpp(true)
        .flag_if_supported("-std=c++17")
        .flag_if_supported("-O3");

    if cfg!(target_os = "linux") {
        build.flag_if_supported("-pthread");
    }

    build.compile("novium_virt_cpp");

    println!(
        "cargo:rerun-if-changed={}",
        cxx_dir.join("nve_dma.cc").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        cxx_dir.join("nve_kvcache.cc").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        include_dir.join("novium_virt.h").display()
    );
}
