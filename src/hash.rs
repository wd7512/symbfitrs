//! A fixed multiply-rotate hasher for the expression memo tables. Their keys are built here, so
//! SipHash's guard against hostile keys is not needed, and SipHash was 40% of compile time.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default)]
pub(crate) struct Fx(u64);

impl Hasher for Fx {
    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|&b| self.write_u64(u64::from(b)));
    }
    fn write_u32(&mut self, x: u32) {
        self.write_u64(u64::from(x));
    }
    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64);
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x ^ (x >> 32)).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }
}

pub(crate) type Memo<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;

#[cfg(test)]
mod tests {
    use super::Fx;
    use std::hash::Hasher;

    #[test]
    fn keys_differing_only_in_high_bits_spread_over_buckets() {
        // Small integers and powers of two as f64 bit patterns differ only in their high bits.
        let buckets: std::collections::HashSet<u64> = (0..4096u64)
            .map(|k| {
                let mut h = Fx::default();
                h.write_u64((k as f64 + 1.0).to_bits());
                h.finish() & 4095
            })
            .collect();
        assert!(
            buckets.len() > 2000,
            "only {} of 4096 buckets used",
            buckets.len()
        );
        let powers: std::collections::HashSet<u64> = (0..64)
            .map(|k| {
                let mut h = Fx::default();
                h.write_u64((2f64).powi(k).to_bits());
                h.finish() & 63
            })
            .collect();
        assert!(
            powers.len() > 30,
            "only {} of 64 buckets used",
            powers.len()
        );
    }
}
