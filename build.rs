//! Keeps each fitting function at a fixed place in its 64-byte block (diagnostic only).
fn main() {
    println!("cargo:rerun-if-changed=fit-layout.ld");
    let target = std::env::var("TARGET").unwrap_or_default();
    if target.starts_with("x86_64") && target.contains("linux") {
        let root = env!("CARGO_MANIFEST_DIR");
        println!("cargo:rustc-link-arg-cdylib=-Wl,-T,{root}/fit-layout.ld");
    }
}
