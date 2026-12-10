use symbfitrs::special::expwerfc;

#[test]
fn finite_product_survives_intermediate_exponential_overflow() {
    // exp(711) * erfc(1), evaluated at 60 decimal digits.
    let expected = 9.552_194_712_287_802e307;
    let actual = expwerfc(711.0, 1.0);
    assert!(actual.is_finite());
    assert!((actual / expected - 1.0).abs() < 1e-13);
    assert!(expwerfc(710.0, 0.0).is_infinite());
}
