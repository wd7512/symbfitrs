use symbfitrs::special::erfcx;

#[test]
fn large_arguments_match_high_precision_values() {
    // exp(x²) * erfc(x), evaluated at 60 decimal digits.
    for (x, expected) in [
        (7.999_999_999, 0.069_985_166_209_497_44),
        (8.0, 0.069_985_166_200_880_93),
        (8.000_000_001, 0.069_985_166_192_264_42),
        (9.0, 0.062_307_724_037_774_68),
        (12.0, 0.046_854_221_014_893_76),
        (26.0, 0.021_683_584_850_562_906),
        (100.0, 0.005_641_613_782_989_433),
    ] {
        assert!((erfcx(x) / expected - 1.0).abs() < 2e-15, "x={x}");
    }
}
