//! The lower triangle of a symmetric matrix, each row from its first non-zero column on. The
//! Cholesky factor fills nothing outside it.

#[derive(Clone)]
pub(super) struct Skyline {
    pub(super) first: Vec<usize>,
    /// Where each row starts in `v`.
    start: Vec<usize>,
    v: Vec<f64>,
}

impl Skyline {
    pub(super) fn zeros(first: Vec<usize>) -> Self {
        let mut size = 0;
        let start = (first.iter().enumerate())
            .map(|(i, f)| {
                size += i - f + 1;
                size - (i - f + 1)
            })
            .collect();
        let v = vec![0.0; size];
        Skyline { first, start, v }
    }

    fn row(&self, i: usize) -> &[f64] {
        &self.v[self.start[i]..=self.start[i] + i - self.first[i]]
    }

    /// Entry (i, j), with j between `first[i]` and i.
    pub(super) fn at(&mut self, i: usize, j: usize) -> &mut f64 {
        &mut self.v[self.start[i] + j - self.first[i]]
    }

    /// xᵀ A x for the matrix `self` holds.
    pub(super) fn quadratic(&self, x: &[f64]) -> f64 {
        (0..x.len())
            .map(|i| {
                let (f, row) = (self.first[i], self.row(i));
                let below: f64 = row[..i - f].iter().zip(&x[f..i]).map(|(a, b)| a * b).sum();
                x[i] * (row[i - f] * x[i] + 2.0 * below)
            })
            .sum()
    }

    /// Overwrite with the Cholesky factor L; false if not positive definite.
    pub(super) fn factorise(&mut self) -> bool {
        for i in 0..self.first.len() {
            for j in self.first[i]..=i {
                let (fi, fj) = (self.first[i], self.first[j]);
                let from = fi.max(fj);
                let (li, lj) = (self.row(i), self.row(j));
                let dot: f64 = (li[from - fi..j - fi].iter())
                    .zip(&lj[from - fj..])
                    .map(|(a, b)| a * b)
                    .sum();
                let v = li[j - fi] - dot;
                *self.at(i, j) = if i != j {
                    v / self.row(j)[j - fj]
                } else if v > 0.0 {
                    v.sqrt()
                } else {
                    return false;
                };
            }
        }
        true
    }

    /// Solve `L · y = b` in place, for a factor `L` and `b` zero before `from`.
    fn forward(&self, b: &mut [f64], from: usize) {
        for i in from..b.len() {
            let (f, row) = (self.first[i], self.row(i));
            let k = f.max(from);
            let dot: f64 = row[k - f..].iter().zip(&b[k..i]).map(|(l, v)| l * v).sum();
            b[i] = (b[i] - dot) / row[i - f];
        }
    }

    /// bᵀ (L Lᵀ)⁻¹ b for a factor `L` and `b` zero before `from`; `b` is used up.
    pub(super) fn inverse_norm(&self, b: &mut [f64], from: usize) -> f64 {
        self.forward(b, from);
        b[from..].iter().map(|v| v * v).sum()
    }

    /// Solve `self · x = b` in place by Cholesky; false if not positive definite.
    pub(super) fn solve(mut self, b: &mut [f64]) -> bool {
        if !self.factorise() {
            return false;
        }
        self.forward(b, 0);
        for i in (0..b.len()).rev() {
            let (f, row) = (self.first[i], self.row(i));
            b[i] /= row[i - f];
            let x = b[i];
            b[f..i].iter_mut().zip(row).for_each(|(v, l)| *v -= l * x);
        }
        true
    }
}
