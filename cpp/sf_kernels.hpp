// Small dense kernels for the shapes the engine meets (m up to a few thousand,
// n up to a few dozen). Vendor libraries pay a fixed call overhead at these
// sizes, and the reference BLAS/LAPACK shipped by Linux distributions is not
// optimised at all, so the engine carries its own. All matrices are
// column-major.
#pragma once

namespace sfk {

double dot(int m, const double *x, const double *y);
// y += alpha * x
void axpy(int m, double alpha, const double *x, double *y);
// (p, q) = (c p - s q, s p + c q)
void rotate(int m, double c, double s, double *p, double *q);
// Both triangles of ata (n x n) = a^T a, with a (m x n).
void gram(const double *a, int m, int n, double *ata);
// out (n) = a^T x, with a (m x n, leading dimension lda).
void gemv_t(int m, int n, const double *a, int lda, const double *x, double *out);
// c (k x n, ldc) = a^T b, with a (m x k) and b (m x n).
void gemm_tn(int k, int n, int m, const double *a, int lda, const double *b, int ldb, double *c,
             int ldc);
// c (m x n, ldc) += alpha * a b, with a (m x k) and b (k x n).
void gemm_nn(int m, int n, int k, double alpha, const double *a, int lda, const double *b, int ldb,
             double *c, int ldc);
// Lower Cholesky factor in place (n x n); false if not positive definite.
bool cholesky(double *a, int n);
// Reciprocal 1-norm condition number of the lower triangle of l (n x n).
double tri_rcond(const double *l, int n, double *work);
// Householder QR in place (m x n, m >= n), LAPACK storage: R above the
// diagonal, reflectors (implicit unit head) below, scales in tau.
void qr(double *a, int m, int n, double *tau);
// c (m x k, ldc) = Q c for the Q stored by qr().
void apply_q(const double *qr_a, const double *tau, int m, int n, double *c, int k, int ldc);
// SVD a = u diag(s) vt of a square n x n matrix, singular values descending
// (one-sided Jacobi). a is overwritten by u. Returns false if it did not
// converge. v is n x n column-major (not transposed); a column of v whose
// singular value is exactly zero is zero.
bool svd_square(double *a, int n, double *s, double *v);

}  // namespace sfk
