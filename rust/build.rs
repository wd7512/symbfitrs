//! Builds the native Ceres baseline (rust/ceres/) when the `ceres` feature is on.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(feature = "ceres")]
    {
        println!("cargo:rerun-if-changed=ceres/ceres_fit.cc");
        cc::Build::new()
            .cpp(true)
            .std("c++17")
            .opt_level(3)
            .include("/usr/include/eigen3")
            .file("ceres/ceres_fit.cc")
            .warnings(false)
            .compile("symbfitrs_ceres");
        println!("cargo:rustc-link-lib=ceres");
        println!("cargo:rustc-link-lib=glog");
    }
}
