//! Keeps each fitting function at a chosen place in its 64-byte block of memory, and the sections
//! they use at chosen places in the library. Without this, any code change moves them, which
//! alone made some fits up to 4% slower. Linux on x86-64 only.

/// Where in its block each function starts, and its name in the compiled library. A name that
/// matches nothing leaves that function unpinned, which `tests/unit/test_rust_gate.py` rejects.
const FIT: [(u32, &str); 52] = [
    (48, "7problem*7Problem3new"),
    (32, "26extract_arguments_fastcall*9NoVarargs*Cs*_9symbfitrs"),
    (48, "39ad_solve_lower_triangular_unchecked_mut"),
    (48, "43solve_lower_triangular_vector_unchecked_mut"),
    (48, "8Cholesky*5solve"),
    (48, "6tr_mulB11_B11_"),
    (32, "6tr_mulB11_INtB13_5ConstKj1_"),
    (48, "9drop_glueNtNtCs*_9symbfitrs4tape5Bound"),
    (48, "9drop_glueNtNtCs*_9symbfitrs7problem7Problem"),
    (0, "7solvers4core5solve*6varpro6VarPro"),
    (32, "5Bound11output_into"),
    (32, "5Bound3new"),
    (48, "5Bound4eval"),
    (48, "7tracker*7Tracker6record"),
    (16, "7Problem16separable_target"),
    (48, "8Compiled3fit"),
    (32, "8StartCtx3run"),
    (48, "6pythonNtB5_5Model3fit"),
    (0, "16___pymethod_fit__"),
    (32, "11finish_growCs*_9symbfitrs"),
    (16, "8LmFactor3new"),
    (32, "8LmFactor4step"),
    (16, "6Matrix*8cholesky"),
    (16, "21IntoPyObjectConverter*6StringEIB1K_d*13wrap_into_ptr"),
    (32, "11shape_start9loss_over"),
    (16, "3fit8fit_with"),
    (32, "4tape6decode"),
    (16, "6driver12fit_deadline"),
    (0, "6linalg10linear_fit"),
    (0, "6linalg10normal_fit"),
    (32, "6linalg16checked_cholesky"),
    (48, "6linalg4gram"),
    (0, "6python3out"),
    (0, "6python4data"),
    (16, "6python4f64s"),
    (32, "4core20scale_and_max_cosine"),
    (0, "3VecNtNtBR_6string6StringE*13into_pyobject"),
    (48, "3VecIBQ_hEE*7extract"),
    (16, "3VecdE*7extract"),
    (32, "3VechE*7extract"),
    (32, "3MulRIB*5ConstKj1_"),
    (16, "5tuple*6python6Starts*7extract"),
    (48, "5tuple*6StringEIBG_d*13into_pyobject"),
    (48, "6VarPro*3Lsq8jacobian"),
    (32, "6VarPro*3Lsq8residual"),
    (32, "3Vec*6string6StringE*5Clone5clone"),
    (48, "3VecdE*17into_bound_py_any"),
    (0, "12___rust_alloc"),
    (48, "19___rust_alloc_zeroed"),
    (32, "8Timespec12sub_timespec"),
    (32, "8Timespec3now"),
    (0, "7Instant7elapsed"),
];

/// Where in its 64 KiB each section starts: the fitting code, and what follows the other code.
const HOLD: [(&str, u32); 2] = [(".text.fit", 0xb980), (".plt", 0x94f0)];

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let var = |name| std::env::var(name).unwrap_or_default();
    let target = var("CARGO_CFG_TARGET_ARCH") + "-" + &var("CARGO_CFG_TARGET_OS");
    // Only the Python library is laid out, and the gold and mold linkers cannot read the script.
    let linker = var("CARGO_ENCODED_RUSTFLAGS") + &var("RUSTC_LINKER");
    let unreadable = linker.contains("gold") || linker.contains("mold");
    if target != "x86_64-linux" || var("CARGO_FEATURE_PYTHON").is_empty() || unreadable {
        return;
    }
    let place = |(offset, name)| format!(". = ALIGN(64) + {offset}; *(.text.*{name}*)\n");
    let functions: String = FIT.map(place).concat();
    let [fit, plt] = HOLD.map(|(name, at)| format!("{name} . + (({at} - .) & 0xffff)"));
    let script = format!(
        "SECTIONS {{ {fit} : {{ {functions} }} }} INSERT BEFORE .text;
        SECTIONS {{ {plt} : {{ *(.plt) }} }} INSERT AFTER .text;"
    );
    let path = var("OUT_DIR") + "/fit.ld";
    std::fs::write(&path, script).expect("write the linker script");
    println!("cargo:rustc-link-arg-cdylib=-T{path}");
}
