fn main() {
    println!("cargo:rerun-if-changed=src/ceres_fit.cc");
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .opt_level(3)
        .include("/usr/include/eigen3")
        .file("src/ceres_fit.cc")
        .warnings(false)
        .compile("rival_ceres");
    println!("cargo:rustc-link-lib=ceres");
    println!("cargo:rustc-link-lib=glog");
}
