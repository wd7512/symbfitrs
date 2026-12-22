! Rank-revealing least-squares factorisation (LAPACK SVD), normal-equations
! fast paths, and the LM damped-step factor. Mirrors src/linalg.rs.
module sf_linalg
  use sf_model
  use iso_fortran_env, only: real64
  implicit none
  private

  type, public :: sf_factor
    logical :: ok = .false.
    integer :: m = 0, n = 0, r = 0
    real(real64), allocatable :: s(:), v(:,:), g(:), u(:,:)
    logical :: has_u = .false.
    real(real64) :: smax = 0.0_real64
    real(real64) :: tol = 0.0_real64
    ! Deferred U for the tall QR path: reflectors/tau/Ur are kept instead of
    ! forming U = Q*Ur on every (possibly rejected) trial; U is formed only
    ! when a Jacobian actually needs it (factor_form_u), as in Rust where
    ! Basis::Tall keeps (QR, Ur) and forms U on demand in jacobian().
    logical :: has_qr = .false.
    real(real64), allocatable :: qr_a(:,:), qr_tau(:), qr_ur(:,:)
    ! True when s/v/g hold an orthogonal decomposition from the previous
    ! factorisation of this shape: the square path then warm-starts a
    ! one-sided Jacobi SVD from v instead of a cold LAPACK call.
    logical :: warm = .false.
    ! Warm-start right vectors for the projected R-SVD Jacobi. Deliberately
    ! survives factor_free (like ws/iws): projected_fit frees its factor at the
    ! start of every call, but the basis changes little between calls, so the
    ! previous right vectors are still an excellent start.
    real(real64), allocatable :: v_warm(:,:)
    ! Cached LAPACK workspace + optimal lwork per routine for (ws_m, ws_n):
    ! factor_svd_tall/form_u otherwise pay a query call and two alloc cycles
    ! per routine per factorisation. Kept across factor_free (the fac objects
    ! live for a whole lm_solve); invalidated when (m, n) changes. Workspace
    ! size does not affect LAPACK arithmetic, so results are unchanged.
    real(real64), allocatable :: ws(:)
    integer, allocatable :: iws(:)
    integer :: ws_m = 0, ws_n = 0
    integer :: lw_qrf = 0, lw_svd = 0, lw_org = 0
    integer :: lw_psvd = 0  ! projected_svd's DGESDD workspace size
  end type sf_factor

  type, public :: sf_projection
    integer :: kind = 0  ! 0 none, 1 normal, 2 svd
    real(real64), allocatable :: L(:,:)
    type(sf_factor) :: fac
    integer, allocatable :: keep(:)
  end type sf_projection

  type, public :: sf_lmfac
    integer :: kind = 0  ! 1 normal, 2 svd
    real(real64), allocatable :: ata(:,:), g(:)
    logical :: refine = .false.
    type(sf_factor) :: fac
    ! Reused step workspaces (allocated in lmfac_new's normal branch):
    ! lmfac_step is called once per trial, so allocating these per call was
    ! pure malloc churn.
    real(real64), allocatable :: damped(:,:), wl(:,:), rhs(:), rvec(:)
  end type sf_lmfac

  real(real64), parameter, public :: FAST_PIVOT = 1.0e-2_real64
  real(real64), parameter, public :: NORMAL_PIVOT = 1.0e-5_real64

  public :: factor_free, proj_free, lmfac_free, lmfac_dispose
  public :: gram_mat, chol_factor, cho_solve_vec, cho_solve_mat
  public :: factor_svd, factor_solve_with_g, factor_step, factor_form_u, dot8
  public :: factor_form_u_blocked
  public :: normal_fit, projected_fit, linear_fit
  public :: lmfac_new, lmfac_step

  integer, parameter :: TINY_SVD_N = 6

contains

  ! Grow the cached workspace buffers to at least need doubles / needi ints.
  subroutine fac_ws_grow(f, need, needi)
    type(sf_factor), intent(inout) :: f
    integer, intent(in) :: need, needi
    if (allocated(f%ws) .and. size(f%ws) >= need) then
      if (needi <= 0 .or. (allocated(f%iws) .and. size(f%iws) >= needi)) return
    end if
    if (.not. allocated(f%ws) .or. size(f%ws) < need) then
      if (allocated(f%ws)) deallocate(f%ws)
      allocate(f%ws(need))
    end if
    if (needi > 0 .and. (.not. allocated(f%iws) .or. size(f%iws) < needi)) then
      if (allocated(f%iws)) deallocate(f%iws)
      allocate(f%iws(needi))
    end if
  end subroutine fac_ws_grow

  subroutine factor_free(f)
    type(sf_factor), intent(inout) :: f
    ! NOTE: f%ws/f%iws and the lw_* cache intentionally survive (see sf_factor).
    if (allocated(f%s)) deallocate(f%s)
    if (allocated(f%v)) deallocate(f%v)
    if (allocated(f%g)) deallocate(f%g)
    if (allocated(f%u)) deallocate(f%u)
    if (allocated(f%qr_a)) deallocate(f%qr_a)
    if (allocated(f%qr_tau)) deallocate(f%qr_tau)
    if (allocated(f%qr_ur)) deallocate(f%qr_ur)
    f%ok = .false.; f%has_u = .false.; f%has_qr = .false.; f%warm = .false.
  end subroutine factor_free

  ! Form U = Q * Ur from the stored QR reflectors (tall path only): thin Q
  ! via DORGQR (into a copy, keeping qr_a intact), then DGEMM Q*Ur. Measured
  ! faster than applying Q to [Ur; 0] via DORMQR at these sizes.
  subroutine factor_form_u(fac)
    type(sf_factor), intent(inout) :: fac
    integer :: m, n, lwork, info
    real(real64), allocatable :: work(:), qthin(:,:)
    if (fac%has_u .or. .not. fac%has_qr) return
    m = fac%m; n = fac%n
    allocate(qthin(m, n))
    qthin = fac%qr_a
    if (fac%lw_org == 0 .or. fac%ws_m /= m .or. fac%ws_n /= n) then
      fac%ws_m = m; fac%ws_n = n; fac%lw_org = 0
      allocate(work(1)); lwork = -1
      call dorgqr(m, n, n, qthin, m, fac%qr_tau, work, lwork, info)
      fac%lw_org = int(work(1)) + 1; deallocate(work)
    end if
    call fac_ws_grow(fac, fac%lw_org, 0)
    call dorgqr(m, n, n, qthin, m, fac%qr_tau, fac%ws, size(fac%ws), info)

    if (info /= 0) then; deallocate(qthin); return; end if
    allocate(fac%u(m, n))
    call dgemm('N', 'N', m, n, n, 1.0_real64, qthin, m, fac%qr_ur, n, 0.0_real64, fac%u, m)

    deallocate(qthin)
    fac%has_u = .true.

  end subroutine factor_form_u

  ! Form only the first ncol columns of U = Q * [Ur(:,1:ncol); 0] by applying
  ! the stored Householder reflectors in WY blocks (V T V^T via DGEMM, T from
  ! the standard recurrence), blocks processed last-to-first. Columns beyond
  ! ncol stay zero, exactly as in jac_cb's DORMQR prefix path. Measured vs
  ! DORMQR (cached workspace, ncol kept columns): (256,32,12) 19us vs 37us,
  ! (128,16,8) 4.7us vs 4.6us, (396,50,13) 43us vs 31us -- DORMQR takes its
  ! blocked DGEMM path only above its internal block size, so the hand
  ! blocked apply wins in the nn3 < 40 regime and loses at nn3 = 50; jac_cb
  ! therefore gates this to 24 <= nn3 < 40. Result agrees with DORMQR to
  ! rounding (~1e-15 max entry diff in the microbenchmark). Falls back to
  ! factor_form_u (full U) on any allocation failure.
  subroutine factor_form_u_blocked(fac, ncol)
    type(sf_factor), intent(inout) :: fac
    integer, intent(in) :: ncol
    integer, parameter :: nb = 16
    integer :: m, n, j1, j2, jb, mm, k, ii, jj1, stat
    real(real64) :: f
    real(real64), allocatable :: vv(:,:), tt(:,:), zz(:,:), z2(:,:), ww(:)
    if (fac%has_u .or. .not. fac%has_qr) return
    m = fac%m; n = fac%n
    allocate(fac%u(m, n), stat=stat)
    if (stat /= 0) then; call factor_form_u(fac); return; end if
    fac%u = 0.0_real64
    if (ncol > 0) fac%u(1:n, 1:ncol) = fac%qr_ur(:, 1:ncol)
    if (ncol <= 0 .or. n <= 0) then; fac%has_u = .true.; return; end if
    allocate(vv(m, nb), tt(nb, nb), zz(nb, ncol), z2(nb, ncol), ww(nb), stat=stat)
    if (stat /= 0) then
      deallocate(fac%u); call factor_form_u(fac); return
    end if
    j2 = n
    do while (j2 >= 1)
      j1 = max(1, j2 - nb + 1)
      jb = j2 - j1 + 1
      mm = m - j1 + 1
      if (any(fac%qr_tau(j1:j2) /= 0.0_real64)) then
        vv(1:mm, 1:jb) = 0.0_real64
        do k = 1, jb
          vv(k, k) = 1.0_real64
          do ii = k + 1, mm
            vv(ii, k) = fac%qr_a(j1 - 1 + ii, j1 - 1 + k)
          end do
        end do
        tt(1:jb, 1:jb) = 0.0_real64
        do k = 1, jb
          tt(k, k) = fac%qr_tau(j1 - 1 + k)
          if (k > 1) then
            call dgemv('T', mm, k - 1, 1.0_real64, vv, m, vv(1, k), 1, 0.0_real64, ww, 1)
            do jj1 = 1, k - 1
              f = 0.0_real64
              do ii = jj1, k - 1
                f = f + tt(jj1, ii) * ww(ii)
              end do
              tt(jj1, k) = -fac%qr_tau(j1 - 1 + k) * f
            end do
          end if
        end do
        call dgemm('T', 'N', jb, ncol, mm, 1.0_real64, vv, m, fac%u(j1, 1), m, &
          0.0_real64, zz, nb)
        call dgemm('N', 'N', jb, ncol, jb, 1.0_real64, tt, nb, zz, nb, &
          0.0_real64, z2, nb)
        call dgemm('N', 'N', mm, ncol, jb, -1.0_real64, vv, m, z2, nb, &
          1.0_real64, fac%u(j1, 1), m)
      end if
      j2 = j1 - 1
    end do
    deallocate(vv, tt, zz, z2, ww)
    fac%has_u = .true.
  end subroutine factor_form_u_blocked

  subroutine proj_free(p)
    type(sf_projection), intent(inout) :: p
    if (allocated(p%L)) deallocate(p%L)
    if (allocated(p%keep)) deallocate(p%keep)
    call factor_free(p%fac)
    p%kind = 0
  end subroutine proj_free

  ! Reset only: the normal-branch workspaces (ata/g/damped/wl/rhs/rvec)
  ! stay allocated for reuse by the next lmfac_new on this factor (lm_solve
  ! factors once per outer iteration, so freeing them here meant five
  ! mallocs per iteration). The SVD result arrays (s/v/g) survive too, so
  ! the next factorisation can warm-start from the previous right vectors.
  ! lmfac_dispose releases everything for good.
  subroutine lmfac_free(f)
    type(sf_lmfac), intent(inout) :: f
    f%fac%ok = .false.
    f%fac%has_u = .false.
    f%fac%has_qr = .false.
    f%kind = 0
    f%refine = .false.
  end subroutine lmfac_free

  subroutine lmfac_dispose(f)
    type(sf_lmfac), intent(inout) :: f
    if (allocated(f%ata)) deallocate(f%ata)
    if (allocated(f%g)) deallocate(f%g)
    if (allocated(f%damped)) deallocate(f%damped)
    if (allocated(f%wl)) deallocate(f%wl)
    if (allocated(f%rhs)) deallocate(f%rhs)
    if (allocated(f%rvec)) deallocate(f%rvec)
    call factor_free(f%fac)
    f%kind = 0
    f%refine = .false.
  end subroutine lmfac_dispose

  subroutine ensure_r2(a, n1, n2)
    real(real64), allocatable, intent(inout) :: a(:,:)
    integer, intent(in) :: n1, n2
    if (allocated(a) .and. size(a, 1) == n1 .and. size(a, 2) == n2) return
    if (allocated(a)) deallocate(a)
    allocate(a(n1, n2))
  end subroutine ensure_r2

  subroutine ensure_r1(a, n1)
    real(real64), allocatable, intent(inout) :: a(:)
    integer, intent(in) :: n1
    if (allocated(a) .and. size(a) == n1) return
    if (allocated(a)) deallocate(a)
    allocate(a(n1))
  end subroutine ensure_r1

  ! Dot product of two length-m columns with eight independent accumulators.
  ! A plain sequential reduction is bound by fmadd latency (one dependent
  ! chain); eight chains give the out-of-order core (and the compiler) eight
  ! independent fmadds per step. Summation is blocked pairwise, as in BLAS
  ! DDOT, rather than strictly sequential.
  real(real64) function dot8(m, x, y) result(s)
    integer, intent(in) :: m
    real(real64), intent(in) :: x(:), y(:)
    real(real64) :: s0, s1, s2, s3, s4, s5, s6, s7
    integer :: k, kend
    s0 = 0.0_real64; s1 = 0.0_real64; s2 = 0.0_real64; s3 = 0.0_real64
    s4 = 0.0_real64; s5 = 0.0_real64; s6 = 0.0_real64; s7 = 0.0_real64
    kend = m - mod(m, 8)
    do k = 1, kend, 8
      s0 = s0 + x(k) * y(k)
      s1 = s1 + x(k + 1) * y(k + 1)
      s2 = s2 + x(k + 2) * y(k + 2)
      s3 = s3 + x(k + 3) * y(k + 3)
      s4 = s4 + x(k + 4) * y(k + 4)
      s5 = s5 + x(k + 5) * y(k + 5)
      s6 = s6 + x(k + 6) * y(k + 6)
      s7 = s7 + x(k + 7) * y(k + 7)
    end do
    s = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))
    do k = kend + 1, m
      s = s + x(k) * y(k)
    end do
  end function dot8

  subroutine gram_mat(a, ata)
    real(real64), intent(in) :: a(:,:)
    real(real64), intent(out) :: ata(:,:)
    integer :: m, n, i, j
    m = size(a, 1); n = size(a, 2)
    if (n >= 8 .and. m >= 32) then
      call gram_syrk(a, ata, m, n)
    else
      do j = 1, n
        do i = j, n
          ata(i, j) = dot8(m, a(:, i), a(:, j))
          ata(j, i) = ata(i, j)
        end do
      end do
    end if

  end subroutine gram_mat

  ! BLAS syrk computes the lower triangle ~9x faster than the hand dot loop
  ! at 396x50; mirror it into the strict upper (callers read both triangles).
  ! Explicit-shape dummies: the compiler copies if an actual arrives
  ! non-contiguous, so the lda=m assumption always holds.
  subroutine gram_syrk(a, ata, m, n)
    integer, intent(in) :: m, n
    real(real64), intent(in) :: a(m, n)
    real(real64), intent(out) :: ata(n, n)
    integer :: i, j
    call dsyrk('L', 'T', n, m, 1.0_real64, a, m, 0.0_real64, ata, n)
    do j = 1, n
      do i = j + 1, n
        ata(j, i) = ata(i, j)
      end do
    end do
  end subroutine gram_syrk

  subroutine chol_factor(ata, L, ok)
    real(real64), intent(in) :: ata(:,:)
    real(real64), intent(out) :: L(:,:)
    logical, intent(out) :: ok
    integer :: n, info
    n = size(ata, 1)
    L = ata
    call dpotrf('L', n, L, n, info)
    ok = info == 0
    if (.not. ok) then; return; end if
    ! Strict upper keeps the input values: every consumer reads only the
    ! lower triangle/diagonal (cho_solve_*, dtrcon 'L'), so zeroing it was
    ! pure overhead.

  end subroutine chol_factor

  subroutine cho_solve_vec(L, b, x)
    real(real64), intent(in) :: L(:,:), b(:)
    real(real64), intent(out) :: x(:)
    integer :: n, i
    n = size(b)
    ! In place in x (formerly a heap-allocated y copy): forward row i reads
    ! only x(1:i-1), already solved, and backward row i reads only
    ! x(i+1:n), already solved -- identical arithmetic, no allocation.
    x(1:n) = b(1:n)
    do i = 1, n
      x(i) = (x(i) - dot_product(L(i, 1:i - 1), x(1:i - 1))) / L(i, i)
    end do
    do i = n, 1, -1
      x(i) = (x(i) - dot_product(L(i + 1:n, i), x(i + 1:n))) / L(i, i)
    end do
  end subroutine cho_solve_vec

  subroutine cho_solve_mat(L, B, X)
    real(real64), intent(in) :: L(:,:), B(:,:)
    real(real64), intent(out) :: X(:,:)
    integer :: n, k, i
    n = size(B, 1); k = size(B, 2)
    ! In place in X (formerly a heap-allocated Y): forward row i reads only
    ! X(1:i-1,:), backward row i only X(i+1:n,:) -- identical arithmetic.
    X(1:n, 1:k) = B(1:n, 1:k)
    do i = 1, n
      X(i, :) = (X(i, :) - matmul(L(i, 1:i - 1), X(1:i - 1, :))) / L(i, i)
    end do
    do i = n, 1, -1
      X(i, :) = (X(i, :) - matmul(L(i + 1:n, i), X(i + 1:n, :))) / L(i, i)
    end do
  end subroutine cho_solve_mat

  subroutine factor_svd(a, b, want_u, fac)
    real(real64), intent(in) :: a(:,:), b(:)
    logical, intent(in) :: want_u
    type(sf_factor), intent(inout) :: fac
    integer :: m, n, r, lwork, info, i, j
    real(real64), allocatable :: work(:), awork(:,:), u(:,:), vt(:,:)
    logical :: finite, ok
    m = size(a, 1); n = size(a, 2)
    ! Soft reset: keep ws/iws/lw_* and the cached result arrays when the
    ! shape is unchanged (lm_solve factors once per outer iteration; the
    ! old factor_free+realloc here was pure churn on small square fits).
    fac%ok = .false.; fac%has_u = .false.; fac%has_qr = .false.
    fac%m = m; fac%n = n
    if (allocated(fac%u)) deallocate(fac%u)
    if (allocated(fac%qr_a)) deallocate(fac%qr_a)
    if (allocated(fac%qr_tau)) deallocate(fac%qr_tau)
    if (allocated(fac%qr_ur)) deallocate(fac%qr_ur)
    if (n == 0) return
    ! Finiteness scan, branchless form of the same predicate (abs <= huge
    ! excludes Inf, a == a excludes NaN): measured ~1.7x faster than the
    ! branchy form at the p99 shape (396x50), identical accept/reject.
    finite = .true.
    do j = 1, n
      do i = 1, m
        finite = finite .and. (abs(a(i, j)) <= huge(1.0_real64)) .and. (a(i, j) == a(i, j))
      end do
    end do
    do i = 1, size(b)
      finite = finite .and. (abs(b(i)) <= huge(1.0_real64)) .and. (b(i) == b(i))
    end do
    if (.not. finite) return
    if (m > n) then
      ! tall path owns its own allocations; drop the cached square-path
      ! arrays so factor_svd_tall can allocate fresh (it does not call
      ! factor_free). The tall path is already the fast one (Cholesky is
      ! tried first by lmfac_new) so this does not affect the mgh square
      ! cases this change targets.
      if (allocated(fac%s)) deallocate(fac%s)
      if (allocated(fac%v)) deallocate(fac%v)
      if (allocated(fac%g)) deallocate(fac%g)
      call factor_svd_tall(a, b, want_u, fac)
      return
    end if
    ! Square, small, well-conditioned: the LM step only needs the singular
    ! values and right vectors, which the symmetric eigensolver of A^T A
    ! (dsyevd) delivers ~2.5x faster than dgesvd on these shapes. The
    ! condition guard keeps the SVD for ill-conditioned/rank-deficient A.
    if (m == n .and. n <= 32) then
      call factor_svd_jacobi(a, b, fac, ok)
      if (ok) return
      call factor_svd_eig(a, b, fac, ok)
      if (ok) return
    end if
    r = min(m, n)
    call ensure_r1(fac%s, r)
    call ensure_r2(fac%v, n, r)
    call ensure_r1(fac%g, r)
    allocate(awork(m, n), u(m, r), vt(r, n))
    awork = a
    if (fac%ws_m /= m .or. fac%ws_n /= n .or. fac%lw_svd == 0) then
      fac%ws_m = m; fac%ws_n = n; fac%lw_qrf = 0; fac%lw_svd = 0; fac%lw_org = 0
      lwork = -1
      allocate(work(1))
      call dgesvd('S', 'S', m, n, awork, m, fac%s, u, m, vt, r, work, lwork, info)
      fac%lw_svd = int(work(1)) + 1
      deallocate(work)
      awork = a
    end if
    call fac_ws_grow(fac, fac%lw_svd, 0)
    call dgesvd('S', 'S', m, n, awork, m, fac%s, u, m, vt, r, fac%ws, fac%lw_svd, info)
    deallocate(awork)
    if (info /= 0) then
      deallocate(u, vt); fac%ok = .false.; return
    end if
    do i = 1, r
      if (.not. is_finite(fac%s(i))) then
        deallocate(u, vt); fac%ok = .false.; return
      end if
    end do
    fac%r = r
    do j = 1, r
      fac%v(:, j) = vt(j, :)
      fac%g(j) = dot8(m, u(:, j), b)
    end do
    fac%smax = maxval(fac%s)
    fac%tol = fac%smax * real(max(m, n), real64) * RANK_RTOL_CONST
    if (want_u) then
      allocate(fac%u(m, r))
      fac%u = u
      fac%has_u = .true.
    end if
    deallocate(u, vt)
    fac%ok = .true.
    fac%warm = .true.
  end subroutine factor_svd

  ! Square A (m = n, small): A = U S V^T via the symmetric eigendecomposition
  ! of A^T A = V diag(ev) V^T, so S = sqrt(ev) and g = U^T b = S^-1 V^T (A^T b).
  ! Only the singular values and right vectors are needed by the LM step, and
  ! U is never formed. Fails (ok = .false.) when A is rank-deficient or too
  ! ill-conditioned for the squared spectrum, leaving the caller to run the
  ! regular dgesvd path unchanged.
  subroutine factor_svd_eig(a, b, fac, ok)
    real(real64), intent(in) :: a(:,:), b(:)
    type(sf_factor), intent(inout) :: fac
    logical, intent(out) :: ok
    integer :: m, n, i, j, info
    real(real64) :: ata(size(a, 2), size(a, 2)), ev(size(a, 2)), gr(size(a, 2))
    real(real64) :: lch(size(a, 2), size(a, 2))
    real(real64) :: work(1 + 6 * size(a, 2) + 2 * size(a, 2) * size(a, 2))
    integer :: iwork(3 + 5 * size(a, 2))
    real(real64) :: smax, s, lo, hi
    logical :: okc
    ok = .false.
    m = size(a, 1); n = size(a, 2)
    call gram_mat(a, ata)
    ! Cheap conditioning pre-check before the eigensolver: a Cholesky pivot
    ! ratio below 1e-10 means cond(A) >= 1e5, where the squared spectrum is
    ! too inaccurate to be worth the dsyevd call - fall back to dgesvd now.
    call chol_factor(ata, lch, okc)
    if (.not. okc) return
    lo = lch(1, 1); hi = lch(1, 1)
    do i = 2, n
      lo = min(lo, lch(i, i)); hi = max(hi, lch(i, i))
    end do
    if (.not. is_finite(hi) .or. lo <= 1.0e-10_real64 * hi) return
    call dsyevd('V', 'L', n, ata, n, ev, work, size(work), iwork, size(iwork), info)
    if (info /= 0) return
    if (.not. is_finite(ev(n)) .or. ev(n) <= 0.0_real64) return
    if (.not. is_finite(ev(1)) .or. ev(1) <= 1.0e-10_real64 * ev(n)) return
    smax = sqrt(ev(n))
    do j = 1, n
      gr(j) = dot8(m, a(:, j), b)
    end do
    call ensure_r1(fac%s, n)
    call ensure_r2(fac%v, n, n)
    call ensure_r1(fac%g, n)
    fac%r = n
    do j = n, 1, -1
      i = n - j + 1
      s = sqrt(max(0.0_real64, ev(j)))
      fac%s(i) = s
      fac%v(:, i) = ata(:, j)
      if (s > 0.0_real64) then
        fac%g(i) = dot_product(ata(:, j), gr) / s
      else
        fac%g(i) = 0.0_real64
      end if
    end do
    fac%smax = smax
    fac%tol = smax * real(max(m, n), real64) * RANK_RTOL_CONST
    fac%has_u = .false.
    fac%has_qr = .false.
    fac%ok = .true.
    fac%warm = .true.
    ok = .true.
  end subroutine factor_svd_eig

  ! Warm-started one-sided Jacobi SVD for the square path: the right vectors
  ! from the previous outer iteration are an excellent start because the
  ! Jacobian changes little between LM steps. W = A V is orthogonalised by
  ! plane rotations (sweeps stop as soon as a sweep makes no rotation), with
  ! V accumulated; S = column norms and g = U^T b = (W^T b)/S. Compared with
  ! a cold dgesvd this is both faster and Jacobi-accurate; if it does not
  ! converge in five sweeps the caller falls back to LAPACK unchanged.
  subroutine factor_svd_jacobi(a, b, fac, ok)
    real(real64), intent(in) :: a(:,:), b(:)
    type(sf_factor), intent(inout) :: fac
    logical, intent(out) :: ok
    integer, parameter :: max_sweeps = 5
    integer :: n, m, i, p, q, sweep, rot
    real(real64) :: w(size(a, 1), size(a, 2)), vv(size(a, 2), size(a, 2))
    real(real64) :: nrm(size(a, 2)), c, ap, aq, zeta, t, cs, sn, wp, wq, vp, vq, s
    ok = .false.
    m = size(a, 1); n = size(a, 2)
    if (n > 24) return
    if (.not. fac%warm .or. .not. allocated(fac%v)) return
    if (size(fac%v, 1) /= n .or. size(fac%v, 2) /= n) return
    vv = fac%v
    w = matmul(a, vv)
    do q = 1, n
      nrm(q) = dot8(m, w(:, q), w(:, q))
    end do
    do sweep = 1, max_sweeps
      rot = 0
      do p = 1, n - 1
        do q = p + 1, n
          c = dot8(m, w(:, p), w(:, q))
          ap = nrm(p); aq = nrm(q)
          if (abs(c) <= 1.0e-14_real64 * sqrt(max(0.0_real64, ap * aq))) cycle
          zeta = (aq - ap) / (2.0_real64 * c)
          t = sign(1.0_real64, zeta) / (abs(zeta) + sqrt(1.0_real64 + zeta * zeta))
          cs = 1.0_real64 / sqrt(1.0_real64 + t * t); sn = cs * t
          do i = 1, m
            wp = w(i, p); wq = w(i, q)
            w(i, p) = cs * wp - sn * wq
            w(i, q) = sn * wp + cs * wq
          end do
          do i = 1, n
            vp = vv(i, p); vq = vv(i, q)
            vv(i, p) = cs * vp - sn * vq
            vv(i, q) = sn * vp + cs * vq
          end do
          nrm(p) = cs * cs * ap - 2.0_real64 * cs * sn * c + sn * sn * aq
          nrm(q) = sn * sn * ap + 2.0_real64 * cs * sn * c + cs * cs * aq
          rot = rot + 1
        end do
      end do
      if (rot == 0) then; ok = .true.; exit; end if
    end do
    if (.not. ok) return
    call ensure_r1(fac%s, n)
    call ensure_r2(fac%v, n, n)
    call ensure_r1(fac%g, n)
    fac%r = n
    do q = 1, n
      s = sqrt(max(0.0_real64, nrm(q)))
      fac%s(q) = s
      fac%v(:, q) = vv(:, q)
      if (s > 0.0_real64) then
        fac%g(q) = dot8(m, w(:, q), b) / s
      else
        fac%g(q) = 0.0_real64
      end if
    end do
    fac%smax = maxval(fac%s)
    fac%tol = fac%smax * real(max(m, n), real64) * RANK_RTOL_CONST
    fac%has_u = .false.
    fac%has_qr = .false.
    fac%ok = .true.
  end subroutine factor_svd_jacobi

  ! One-sided Jacobi SVD of projected_svd's small triangular factor R (n x n,
  ! n = n_linear <= 24). Unlike bidiagonalisation (dgesdd/dgesvd, nalgebra's
  ! GolubReinsch) one-sided Jacobi computes small singular values and their
  ! right vectors to high *relative* accuracy, so a near-null direction of an
  ! ill-conditioned projected basis is decided by the rotations instead of by
  ! eps*cond noise. W = R V is orthogonalised by plane rotations with V
  ! accumulated; S = column norms, Ur = W/S and g = Ur^T (Q^T b). The previous
  ! call's V warm-starts the sweeps (fac%v_warm survives factor_free). Returns
  ! ok = .false. (caller keeps its LAPACK path) if it does not converge in
  ! max_sweeps or a column norm is not strictly positive/finite.
  subroutine factor_rsvd_jacobi(rmat, qtb, fac, ok)
    real(real64), intent(in) :: rmat(:,:), qtb(:)
    type(sf_factor), intent(inout) :: fac
    logical, intent(out) :: ok
    integer, parameter :: max_sweeps = 30
    real(real64), parameter :: jtol = 1.0e-15_real64
    integer :: n, i, p, q, sweep, rot
    real(real64) :: w(size(rmat,1), size(rmat,2)), vv(size(rmat,2), size(rmat,2))
    real(real64) :: sloc(size(rmat,2)), nrm(size(rmat,2))
    real(real64) :: c, ap, aq, zeta, t, cs, sn, wp, wq, vp, vq, s
    ok = .false.
    n = size(rmat, 1)
    if (n == 0 .or. size(rmat, 2) /= n) return
    if (n > 24) return
    if (allocated(fac%v_warm)) then
      if (size(fac%v_warm, 1) == n .and. size(fac%v_warm, 2) == n) then
        vv = fac%v_warm
      else
        vv = 0.0_real64
        do i = 1, n; vv(i, i) = 1.0_real64; end do
      end if
    else
      vv = 0.0_real64
      do i = 1, n; vv(i, i) = 1.0_real64; end do
    end if
    w = matmul(rmat, vv)
    do sweep = 1, max_sweeps
      ! Refresh the column norms exactly each sweep: the rotation update below
      ! is cheap but drifts, and the convergence test compares against them.
      do q = 1, n
        nrm(q) = dot8(n, w(:, q), w(:, q))
      end do
      rot = 0
      do p = 1, n - 1
        do q = p + 1, n
          c = dot8(n, w(:, p), w(:, q))
          ap = nrm(p); aq = nrm(q)
          if (ap <= 0.0_real64 .or. aq <= 0.0_real64) cycle
          if (abs(c) <= jtol * sqrt(ap) * sqrt(aq)) cycle
          zeta = (aq - ap) / (2.0_real64 * c)
          if (abs(zeta) > 1.0e150_real64) then
            t = 0.5_real64 / zeta
          else
            t = sign(1.0_real64, zeta) / (abs(zeta) + sqrt(1.0_real64 + zeta * zeta))
          end if
          cs = 1.0_real64 / sqrt(1.0_real64 + t * t); sn = cs * t
          do i = 1, n
            wp = w(i, p); wq = w(i, q)
            w(i, p) = cs * wp - sn * wq
            w(i, q) = sn * wp + cs * wq
          end do
          do i = 1, n
            vp = vv(i, p); vq = vv(i, q)
            vv(i, p) = cs * vp - sn * vq
            vv(i, q) = sn * vp + cs * vq
          end do
          nrm(p) = cs * cs * ap - 2.0_real64 * cs * sn * c + sn * sn * aq
          nrm(q) = sn * sn * ap + 2.0_real64 * cs * sn * c + cs * cs * aq
          rot = rot + 1
        end do
      end do
      if (rot == 0) then; ok = .true.; exit; end if
    end do
    if (.not. ok) return
    do q = 1, n
      sloc(q) = sqrt(max(0.0_real64, nrm(q)))
      ! one column needs no rotations, and squaring it can underflow
      if (n == 1) sloc(q) = abs(w(1, q))
      if (.not. is_finite(sloc(q)) .or. sloc(q) <= 0.0_real64) then
        ok = .false.; return
      end if
    end do
    ! Descending order, matching LAPACK: the solver's keep list assumes the
    ! kept singular indices are a leading prefix.
    do p = 1, n - 1
      q = p
      do i = p + 1, n
        if (sloc(i) > sloc(q)) q = i
      end do
      if (q /= p) then
        s = sloc(p); sloc(p) = sloc(q); sloc(q) = s
        do i = 1, n
          s = w(i, p); w(i, p) = w(i, q); w(i, q) = s
          s = vv(i, p); vv(i, p) = vv(i, q); vv(i, q) = s
        end do
      end if
    end do
    call ensure_r1(fac%s, n)
    call ensure_r2(fac%v, n, n)
    call ensure_r1(fac%g, n)
    call ensure_r2(fac%qr_ur, n, n)
    fac%r = n
    do q = 1, n
      s = sloc(q)
      fac%s(q) = s
      fac%v(:, q) = vv(:, q)
      fac%qr_ur(:, q) = w(:, q) / s
      if (n == 1) then
        fac%g(q) = fac%qr_ur(1, q) * qtb(1)
      else
        fac%g(q) = dot8(n, w(:, q), qtb) / s
      end if
    end do
    if (allocated(fac%v_warm)) then
      if (size(fac%v_warm, 1) /= n .or. size(fac%v_warm, 2) /= n) then
        deallocate(fac%v_warm)
      end if
    end if
    if (.not. allocated(fac%v_warm)) allocate(fac%v_warm(n, n))
    fac%v_warm = vv
    fac%smax = maxval(fac%s)
    fac%tol = fac%smax * real(max(fac%m, fac%n), real64) * RANK_RTOL_CONST
    fac%has_u = .false.
    fac%has_qr = .true.
    fac%ok = .true.
    ok = .true.
  end subroutine factor_rsvd_jacobi

  ! Reciprocal 1-norm condition number of a small lower-triangular matrix,
  ! from its explicit inverse: what dtrcon estimates, without its overhead.
  real(real64) function tiny_rcond(n, l) result(rc)
    integer, intent(in) :: n
    real(real64), intent(in) :: l(n, n)
    real(real64) :: x(TINY_SVD_N), anorm, inorm, colsum
    integer :: i, j
    rc = 0.0_real64
    anorm = 0.0_real64; inorm = 0.0_real64
    do j = 1, n
      anorm = max(anorm, sum(abs(l(j:n, j))))
      x(j) = 1.0_real64 / l(j, j)
      colsum = abs(x(j))
      do i = j + 1, n
        x(i) = -dot_product(l(i, j:i - 1), x(j:i - 1)) / l(i, i)
        colsum = colsum + abs(x(i))
      end do
      inorm = max(inorm, colsum)
    end do
    if (anorm > 0.0_real64 .and. inorm > 0.0_real64) rc = (1.0_real64 / inorm) / anorm
  end function tiny_rcond

  ! One-sided Jacobi SVD of a small square matrix: r = ur diag(s) vt with s
  ! descending, as LAPACK returns it. ok = .false. (rank deficient, non-finite
  ! or not converged) leaves the caller to use LAPACK; r is never modified.
  subroutine tiny_svd(n, r, s, ur, vt, ok)
    integer, intent(in) :: n
    real(real64), intent(in) :: r(n, n)
    real(real64), intent(out) :: s(n), ur(n, n), vt(n, n)
    logical, intent(out) :: ok
    integer, parameter :: max_sweeps = 30
    real(real64) :: w(TINY_SVD_N, TINY_SVD_N), v(TINY_SVD_N, TINY_SVD_N), tmp(TINY_SVD_N)
    real(real64) :: c, ap, aq, zeta, t, cs, sn, sv
    integer :: p, q, i, sweep
    logical :: rotated
    ok = .false.
    w(1:n, 1:n) = r
    v = 0.0_real64
    do i = 1, n
      v(i, i) = 1.0_real64
    end do
    do sweep = 1, max_sweeps
      rotated = .false.
      do p = 1, n - 1
        do q = p + 1, n
          c = dot_product(w(1:n, p), w(1:n, q))
          ap = dot_product(w(1:n, p), w(1:n, p))
          aq = dot_product(w(1:n, q), w(1:n, q))
          if (.not. abs(c) > 1.0e-15_real64 * sqrt(ap) * sqrt(aq)) cycle
          zeta = (aq - ap) / (2.0_real64 * c)
          if (abs(zeta) > 1.0e150_real64) then
            t = 0.5_real64 / zeta
          else
            t = sign(1.0_real64, zeta) / (abs(zeta) + sqrt(1.0_real64 + zeta * zeta))
          end if
          cs = 1.0_real64 / sqrt(1.0_real64 + t * t); sn = cs * t
          tmp(1:n) = w(1:n, p)
          w(1:n, p) = cs * tmp(1:n) - sn * w(1:n, q)
          w(1:n, q) = sn * tmp(1:n) + cs * w(1:n, q)
          tmp(1:n) = v(1:n, p)
          v(1:n, p) = cs * tmp(1:n) - sn * v(1:n, q)
          v(1:n, q) = sn * tmp(1:n) + cs * v(1:n, q)
          rotated = .true.
        end do
      end do
      if (.not. rotated) exit
    end do
    if (rotated) return
    do q = 1, n
      s(q) = norm2(w(1:n, q))
      if (.not. (s(q) > 0.0_real64 .and. s(q) <= huge(1.0_real64))) return
    end do
    do p = 1, n
      q = p
      do i = p + 1, n
        if (s(i) > s(q)) q = i
      end do
      if (q /= p) then
        sv = s(p); s(p) = s(q); s(q) = sv
        tmp(1:n) = w(1:n, p); w(1:n, p) = w(1:n, q); w(1:n, q) = tmp(1:n)
        tmp(1:n) = v(1:n, p); v(1:n, p) = v(1:n, q); v(1:n, q) = tmp(1:n)
      end if
      ur(:, p) = w(1:n, p) / s(p)
      vt(p, :) = v(1:n, p)
    end do
    ok = .true.
  end subroutine tiny_svd

  ! Tall path (m > n), mirroring Rust factor(): Householder QR of A, then an
  ! SVD of the small n x n triangular factor R instead of a full SVD of the
  ! tall A. A = Q R with R = Ur S Vt, so U = Q Ur and g = Ur^T (Q^T b)[1:n].
  ! The wide path above keeps the direct SVD, as Rust does.
  subroutine factor_svd_tall(a, b, want_u, fac)
    real(real64), intent(in) :: a(:,:), b(:)
    logical, intent(in) :: want_u
    type(sf_factor), intent(inout) :: fac
    integer :: m, n, lwork, info, i, j
    real(real64), allocatable :: work(:), awork(:,:), rwork(:,:), ur(:,:), vt(:,:)
    real(real64), allocatable :: tau(:), qtb(:)
    integer, allocatable :: iwork(:)
    real(real64) :: dqtb
    logical :: tiny
    m = size(a, 1); n = size(a, 2)
    allocate(awork(m, n), tau(n), qtb(m), rwork(n, n), ur(n, n), vt(n, n), &
      fac%s(n), fac%v(n, n), fac%g(n))
    awork = a
    qtb = b
    if (fac%ws_m /= m .or. fac%ws_n /= n) then
      fac%ws_m = m; fac%ws_n = n; fac%lw_qrf = 0; fac%lw_svd = 0; fac%lw_org = 0
    end if
    ! QR: A = Q R (reflectors in awork, R in its upper triangle)
    if (fac%lw_qrf == 0) then
      allocate(work(1)); lwork = -1
      call dgeqrf(m, n, awork, m, tau, work, lwork, info)
      fac%lw_qrf = int(work(1)) + 1; deallocate(work)
    end if
    call fac_ws_grow(fac, fac%lw_qrf, 0)
    call dgeqrf(m, n, awork, m, tau, fac%ws, size(fac%ws), info)

    if (info /= 0) then
      deallocate(awork, tau, qtb, rwork, ur, vt); call factor_free(fac); return
    end if
    ! Extract R (n x n upper triangle) before awork is overwritten by Q.
    rwork = 0.0_real64
    do j = 1, n
      do i = 1, j
        rwork(i, j) = awork(i, j)
      end do
    end do
    ! qtb <- Q^T b by direct reflector application
    do j = 1, n
      if (tau(j) == 0.0_real64) cycle
      dqtb = tau(j) * (qtb(j) + dot8(m - j, awork(j + 1:m, j), qtb(j + 1:m)))
      qtb(j) = qtb(j) - dqtb
      qtb(j + 1:m) = qtb(j + 1:m) - dqtb * awork(j + 1:m, j)
    end do

    ! Tiny factors: LAPACK's argument checks and workspace queries cost far
    ! more than the rotations, so decompose them in place.
    tiny = .false.; info = 0
    if (n <= TINY_SVD_N) call tiny_svd(n, rwork, fac%s, ur, vt, tiny)
    if (.not. tiny) then
      ! SVD of R: R = Ur S Vt (dgesdd: ~2x faster on these factors)
      if (fac%lw_svd == 0) then
        allocate(iwork(8 * n))
        allocate(work(1)); lwork = -1
        call dgesdd('S', n, n, rwork, n, fac%s, ur, n, vt, n, work, lwork, iwork, info)
        fac%lw_svd = int(work(1)) + 1; deallocate(work, iwork)
        do j = 1, n
          do i = 1, n
            rwork(i, j) = 0.0_real64
            if (i <= j) rwork(i, j) = awork(i, j)
          end do
        end do
      end if
      call fac_ws_grow(fac, fac%lw_svd, 8 * n)
      call dgesdd('S', n, n, rwork, n, fac%s, ur, n, vt, n, fac%ws, size(fac%ws), fac%iws, info)
    end if
    deallocate(rwork)

    if (info /= 0) then
      deallocate(awork, tau, qtb, ur, vt); call factor_free(fac); return
    end if
    do i = 1, n
      if (.not. (fac%s(i) == fac%s(i)) .or. abs(fac%s(i)) > huge(1.0_real64)) then
        deallocate(awork, tau, qtb, ur, vt); call factor_free(fac); return
      end if
    end do
    fac%r = n
    do j = 1, n
      fac%v(:, j) = vt(j, :)
      fac%g(j) = dot8(n, ur(:, j), qtb(1:n))
    end do
    fac%smax = maxval(fac%s)
    fac%tol = fac%smax * real(max(m, n), real64) * RANK_RTOL_CONST
    if (want_u) then
      ! Defer U = Q*Ur: keep the reflectors, tau and Ur in fac (Rust's
      ! Basis::Tall does the same); factor_form_u builds U only if a
      ! Jacobian needs it, which rejected trials never do.
      call move_alloc(awork, fac%qr_a)
      call move_alloc(tau, fac%qr_tau)
      call move_alloc(ur, fac%qr_ur)
      fac%has_qr = .true.
      deallocate(qtb, vt)
    else
      deallocate(awork, tau, qtb, ur, vt)
    end if
    fac%ok = .true.

  end subroutine factor_svd_tall

  subroutine factor_solve_with_g(fac, out)
    type(sf_factor), intent(in) :: fac
    real(real64), intent(inout) :: out(:)
    integer :: i
    out = 0.0_real64
    do i = 1, fac%r
      if (fac%s(i) > fac%tol) then
        out = out + (fac%g(i) / fac%s(i)) * fac%v(:, i)
      end if
    end do
  end subroutine factor_solve_with_g

  real(real64) function factor_step(fac, lam, out) result(pred)
    type(sf_factor), intent(in) :: fac
    real(real64), intent(in) :: lam
    real(real64), intent(inout) :: out(:)
    integer :: i
    real(real64) :: coef, resid, s, g
    out = 0.0_real64
    pred = 0.0_real64
    do i = 1, fac%r
      s = fac%s(i); g = fac%g(i)
      if (s <= fac%tol) cycle
      coef = s / (s * s + lam)
      out = out - (coef * g) * fac%v(:, i)
      resid = g * lam / (s * s + lam)
      pred = pred + g * g - resid * resid
    end do
  end function factor_step

  subroutine normal_fit(a, b, x, L, ok)
    real(real64), intent(in) :: a(:,:), b(:)
    real(real64), intent(out) :: x(:), L(:,:)
    logical, intent(out) :: ok
    integer :: m, n
    real(real64), allocatable :: ata(:,:), g(:), dr(:), tmp(:)
    m = size(a, 1); n = size(a, 2)
    ok = .false.
    if (n == 0 .or. m <= n) return
    ! Stack scratch for the usual sizes: this runs on every VarPro trial
    ! (and every tanh linear-fit fallback), and four heap allocations per
    ! call were measurable on small fits. Large problems keep the heap path.
    if (n <= 32 .and. m <= 2048) then
      block
        real(real64) :: ata_s(n, n), g_s(n), dr_s(n), tmp_s(m)
        call normal_fit_body(a, b, x, L, ata_s, g_s, dr_s, tmp_s, ok)
      end block
    else
      allocate(ata(n, n), g(n), dr(n), tmp(m))
      call normal_fit_body(a, b, x, L, ata, g, dr, tmp, ok)
      deallocate(ata, g, dr, tmp)
    end if
  end subroutine normal_fit

  subroutine normal_fit_body(a, b, x, L, ata, g, dr, tmp, ok)
    real(real64), intent(in) :: a(:,:), b(:)
    real(real64), intent(out) :: x(:), L(:,:)
    real(real64), intent(out) :: ata(:,:), g(:), dr(:), tmp(:)
    logical, intent(out) :: ok
    integer :: m, n, i
    real(real64) :: lo, hi
    m = size(a, 1); n = size(a, 2)
    ok = .false.
    ! Gram matrix via gram_mat: DSYRK (lower triangle; chol_factor reads
    ! 'L' only) at larger sizes, per-entry dot8 loops below its threshold.
    ! A direct DSYRK here cost a measured 0.3-0.4 us of call overhead even
    ! at n=2, which dominated small fits' normal-equation attempts.
    call gram_mat(a, ata)
    call chol_factor(ata, L, ok)
    if (.not. ok) then; return; end if
    lo = L(1, 1); hi = L(1, 1)
    do i = 2, n
      lo = min(lo, L(i, i)); hi = max(hi, L(i, i))
    end do
    do i = 1, n
      if (.not. is_finite(L(i, i))) then; ok = .false.; return; end if
    end do
    if (lo <= NORMAL_PIVOT * hi) then
      ok = .false.; return
    end if
    do i = 1, n
      g(i) = dot8(m, a(:, i), b)
    end do
    call cho_solve_vec(L, g, x)
    tmp = 0.0_real64
    do i = 1, n
      tmp = tmp + x(i) * a(:, i)
    end do
    do i = 1, n
      dr(i) = dot8(m, a(:, i), tmp)
    end do
    dr = g - dr
    call cho_solve_vec(L, dr, tmp(1:n))
    x = x + tmp(1:n)
    do i = 1, n
      if (.not. is_finite(x(i))) then; ok = .false.; return; end if
    end do
    ok = .true.
  end subroutine normal_fit_body

  ! Tall SVD for the projection path only: Householder QR of A (as in
  ! factor_svd_tall), then DGESDD of the small triangular factor R with
  ! JOBZ='O' so Ur overwrites R (as on the tall path, DGESDD is much
  ! cheaper than DGESVD('O') at these sizes: measured 307 -> 198 us at
  ! n=50, 77 -> 67 us at n=32; DGESVD 'S' is the fallback if DGESDD fails
  ! to converge). R's singular values are A's, so the RANK_RTOL truncation
  ! in factor_solve_with_g / the keep list is unchanged. Q^T b is applied
  ! reflector-by-reflector instead of dormqr. U is deferred exactly as on
  ! the tall path (qr_a/qr_tau/qr_ur kept, U = Q*Ur formed on demand).
  ! LAPACK workspaces are cached in fac (ws_m/ws_n/lw_*, as in
  ! factor_svd_tall) instead of a query call plus fresh allocations.
  subroutine projected_svd(a, b, fac)
    real(real64), intent(in) :: a(:,:), b(:)
    type(sf_factor), intent(inout) :: fac
    integer :: m, n, lwork, info, i, j
    real(real64), allocatable :: work(:), awork(:,:), rwork(:,:), ur(:,:), vt(:,:)
    real(real64), allocatable :: tau(:), qtb(:)
    logical :: finite, use_o
    call factor_free(fac)
    m = size(a, 1); n = size(a, 2)
    fac%m = m; fac%n = n
    if (n == 0) return
    ! Finiteness scan, branchless form of the same predicate (abs <= huge
    ! excludes Inf, a == a excludes NaN): measured ~1.7x faster than the
    ! branchy form at the p99 shape (396x50), identical accept/reject.
    finite = .true.
    do j = 1, n
      do i = 1, m
        finite = finite .and. (abs(a(i, j)) <= huge(1.0_real64)) .and. (a(i, j) == a(i, j))
      end do
    end do
    do i = 1, size(b)
      finite = finite .and. (abs(b(i)) <= huge(1.0_real64)) .and. (b(i) == b(i))
    end do
    if (.not. finite) return
    if (m <= n) then
      call factor_svd(a, b, .true., fac)
      return
    end if
    allocate(awork(m, n), tau(n), qtb(m), rwork(n, n), ur(n, n), vt(n, n), &
      fac%s(n), fac%v(n, n), fac%g(n))
    awork = a
    qtb = b
    if (fac%ws_m /= m .or. fac%ws_n /= n) then
      fac%ws_m = m; fac%ws_n = n; fac%lw_qrf = 0; fac%lw_svd = 0; fac%lw_org = 0
    end if
    if (fac%lw_qrf == 0) then
      allocate(work(1)); lwork = -1
      call dgeqrf(m, n, awork, m, tau, work, lwork, info)
      fac%lw_qrf = int(work(1)) + 1; deallocate(work)
    end if
    call fac_ws_grow(fac, fac%lw_qrf, 8 * n)
    call dgeqrf(m, n, awork, m, tau, fac%ws, size(fac%ws), info)
    if (info /= 0) then
      deallocate(awork, tau, qtb, rwork, ur, vt); call factor_free(fac); return
    end if
    ! qtb <- Q^T b by applying the stored reflectors directly (the vector
    ! case; dormqr's blocked machinery costs more than the O(mn) apply)
    block
      integer :: j
      real(real64) :: f
      do j = 1, n
        if (tau(j) == 0.0_real64) cycle
        f = tau(j) * (qtb(j) + dot8(m - j, awork(j+1:m, j), qtb(j+1:m)))
        qtb(j) = qtb(j) - f
        qtb(j+1:m) = qtb(j+1:m) - f * awork(j+1:m, j)
      end do
    end block
    ! Extract R (n x n upper triangle)
    rwork = 0.0_real64
    do j = 1, n
      do i = 1, j
        rwork(i, j) = awork(i, j)
      end do
    end do
    ! High-relative-accuracy R-SVD: one-sided Jacobi decides near-null
    ! directions from the rotations rather than from eps*cond noise, and the
    ! warm start makes it cheap. Falls through to LAPACK below if it does not
    ! converge (fac is untouched on failure).
    block
      logical :: okj
      call factor_rsvd_jacobi(rwork, qtb(1:n), fac, okj)
      if (okj) then
        call move_alloc(awork, fac%qr_a)
        call move_alloc(tau, fac%qr_tau)
        deallocate(qtb, vt, ur, rwork)
        return
      end if
    end block
    ! SVD of R with Ur overwriting R ('O'), falling back to DGESVD 'S' on
    ! failure. DGESDD is measured ~1.5x faster than DGESVD('O') at n=50 on
    ! this machine (307 -> 198 us in isolation, QR of Phi held fixed) and is
    ! already the R-SVD used by factor_svd_tall; singular values agree to
    ! rounding, but the divide-and-conquer vectors round differently, so
    ! trajectories can shift where singular values sit at the rank tol.
    use_o = .true.
    if (fac%ws_m /= m .or. fac%ws_n /= n) then
      fac%ws_m = m; fac%ws_n = n; fac%lw_psvd = 0
    end if
    if (fac%lw_psvd == 0) then
      if (allocated(work)) deallocate(work)
      allocate(work(1)); lwork = -1
      block
        real(real64), allocatable :: qbuf(:,:)
        integer, allocatable :: qiwork(:)
        allocate(qbuf(n, n), qiwork(8 * n)); qbuf = rwork
        call dgesdd('O', n, n, qbuf, n, fac%s, ur, n, vt, n, work, lwork, qiwork, info)
        deallocate(qbuf, qiwork)
      end block
      if (info /= 0 .or. .not. (work(1) > 0.0_real64)) then
        fac%lw_psvd = max(1, 4 * n * n + 64 * n)
      else
        fac%lw_psvd = int(work(1)) + 1
      end if
      deallocate(work)
    end if
    call fac_ws_grow(fac, fac%lw_psvd, 8 * n)
    call dgesdd('O', n, n, rwork, n, fac%s, ur, n, vt, n, fac%ws, fac%lw_psvd, fac%iws, info)
    if (info /= 0) then
      use_o = .false.
      rwork = 0.0_real64
      do j = 1, n
        do i = 1, j
          rwork(i, j) = awork(i, j)
        end do
      end do
      if (allocated(work)) deallocate(work)
      allocate(work(1)); lwork = -1
      call dgesvd('S', 'S', n, n, rwork, n, fac%s, ur, n, vt, n, work, lwork, info)
      lwork = int(work(1)) + 1; deallocate(work); allocate(work(lwork))
      call dgesvd('S', 'S', n, n, rwork, n, fac%s, ur, n, vt, n, work, lwork, info)
      deallocate(work)
    end if
    if (use_o) then
      ! rwork now holds Ur; ur was only a dummy
      call move_alloc(rwork, ur)
    else
      deallocate(rwork)
    end if
    if (info /= 0) then
      deallocate(awork, tau, qtb, ur, vt); call factor_free(fac); return
    end if
    do i = 1, n
      if (.not. (fac%s(i) == fac%s(i)) .or. abs(fac%s(i)) > huge(1.0_real64)) then
        deallocate(awork, tau, qtb, ur, vt); call factor_free(fac); return
      end if
    end do
    fac%r = n
    do j = 1, n
      fac%v(:, j) = vt(j, :)
      fac%g(j) = dot8(n, ur(:, j), qtb(1:n))
    end do
    fac%smax = maxval(fac%s)
    fac%tol = fac%smax * real(max(m, n), real64) * RANK_RTOL_CONST
    call move_alloc(awork, fac%qr_a)
    call move_alloc(tau, fac%qr_tau)
    call move_alloc(ur, fac%qr_ur)
    fac%has_qr = .true.
    deallocate(qtb, vt)
    fac%ok = .true.
  end subroutine projected_svd

  subroutine projected_fit(a, b, alpha, proj, ok)
    real(real64), intent(in) :: a(:,:), b(:)
    real(real64), intent(out) :: alpha(:)
    type(sf_projection), intent(inout) :: proj
    logical, intent(out) :: ok
    integer :: n, i, cnt
    real(real64), allocatable :: L(:,:)
    call proj_free(proj)
    n = size(a, 2)
    ! Match Rust: always try the normal-equations projection first and fall
    ! back to the SVD only when it fails. A skip-retry heuristic here (after a
    ! failure, skip the attempt for the next calls) saved the wasted
    ! gram+chol work on ill-conditioned bases but made the normal-vs-SVD
    ! choice diverge from Rust's projected_fit, and the two paths solve a
    ! different alpha whenever a singular value sits near the rank tol.
    ok = .false.
    allocate(L(n, n))
    call normal_fit(a, b, alpha, L, ok)
    if (ok) then
      allocate(proj%L(n, n))
      proj%L = L
      proj%kind = 1
      deallocate(L)
      return
    end if
    deallocate(L)
    call projected_svd(a, b, proj%fac)
    if (.not. proj%fac%ok) then; ok = .false.; return; end if
    call factor_solve_with_g(proj%fac, alpha)
    cnt = 0
    do i = 1, proj%fac%r
      if (proj%fac%s(i) > proj%fac%tol) cnt = cnt + 1
    end do
    allocate(proj%keep(cnt))
    cnt = 0
    do i = 1, proj%fac%r
      if (proj%fac%s(i) > proj%fac%tol) then
        cnt = cnt + 1; proj%keep(cnt) = i - 1  ! 0-based singular index
      end if
    end do
    proj%kind = 2
    ok = .true.
  end subroutine projected_fit

  subroutine linear_fit(a, b, residual, x, ok)
    real(real64), intent(in) :: a(:,:), b(:)
    real(real64), intent(inout) :: residual(:)
    real(real64), intent(out) :: x(:)
    logical, intent(out) :: ok
    integer :: m, n, i
    real(real64), allocatable :: L(:,:)
    type(sf_factor) :: fac
    m = size(a, 1); n = size(a, 2)
    allocate(L(n, n))
    call normal_fit(a, b, x, L, ok)
    deallocate(L)
    if (.not. ok) then
      call factor_svd(a, b, .false., fac)
      if (.not. fac%ok) then; ok = .false.; return; end if
      call factor_solve_with_g(fac, x)
      call factor_free(fac)
    end if
    residual(1:m) = b - matmul(a, x)
    ok = .true.
    do i = 1, n
      if (.not. is_finite(x(i))) ok = .false.
    end do
  end subroutine linear_fit

  subroutine lmfac_new(a, b, grad, has_grad, scale, fac)
    real(real64), intent(in) :: a(:,:), b(:), grad(:)
    logical, intent(in) :: has_grad
    real(real64), intent(out) :: scale
    type(sf_lmfac), intent(inout) :: fac
    integer :: m, n, i, j, info_d
    logical :: ok, accept1
    real(real64) :: lo, hi, smax2, rowsum, thresh, rcond
    real(real64), allocatable :: dwork_a(:)
    integer, allocatable :: diwork_a(:)
    call lmfac_free(fac)
    scale = 0.0_real64
    m = size(a, 1); n = size(a, 2)
    if (m > n .and. n > 0) then
      ! reuse fac's workspaces across iterations (sizes are fixed within
      ! one lm_solve); fac%wl doubles as the pivot-check Cholesky scratch
      call ensure_r2(fac%ata, n, n)
      call gram_mat(a, fac%ata)
      call ensure_r2(fac%wl, n, n)
      call chol_factor(fac%ata, fac%wl, ok)
      if (ok) then
        lo = fac%wl(1, 1); hi = fac%wl(1, 1)
        do i = 2, n
          lo = min(lo, fac%wl(i, i)); hi = max(hi, fac%wl(i, i))
        end do
        ! EXPERIMENT (band): restore the dtrcon tier that wsM removed --
        ! accept normal equations down to a much looser pivot spread when the
        ! 1-norm condition estimate says the Cholesky factor is usable.
        thresh = max(1.0e-7_real64, 1.0e5_real64 * real(max(m, n), real64) * RANK_RTOL_CONST)
        accept1 = is_finite(hi) .and. lo > thresh * hi
        if (accept1 .and. lo <= FAST_PIVOT * hi) then
          if (n <= TINY_SVD_N) then
            rcond = tiny_rcond(n, fac%wl)
            info_d = 0
          else if (n <= 512) then
            block
              real(real64) :: dwork_s(3 * n)
              integer :: diwork_s(n)
              call dtrcon('1', 'L', 'N', n, fac%wl, n, rcond, dwork_s, diwork_s, info_d)
            end block
          else
            allocate(dwork_a(3 * n), diwork_a(n))
            call dtrcon('1', 'L', 'N', n, fac%wl, n, rcond, dwork_a, diwork_a, info_d)
            deallocate(dwork_a, diwork_a)
          end if
          accept1 = info_d == 0 .and. rcond > 1.0e-8_real64
        end if
        if (accept1) then
          call ensure_r1(fac%g, n)
          call ensure_r2(fac%damped, n, n)
          call ensure_r1(fac%rhs, n)
          call ensure_r1(fac%rvec, m)
          if (has_grad) then; fac%g = grad(1:n)
          else
            do i = 1, n
              fac%g(i) = dot8(m, a(:, i), b)
            end do
          end if
          fac%refine = n < 4
          fac%kind = 1
          smax2 = 0.0_real64
          do i = 1, n
            rowsum = 0.0_real64
            do j = 1, n
              rowsum = rowsum + abs(fac%ata(i, j))
            end do
            smax2 = max(smax2, rowsum)
          end do
          scale = sqrt(smax2)

          return
        end if
      end if
    end if
    call factor_svd(a, b, .false., fac%fac)
    if (.not. fac%fac%ok) then; fac%kind = 0; return; end if
    fac%kind = 2
    scale = fac%fac%smax

  end subroutine lmfac_new

  real(real64) function lmfac_step(fac, a, lam, out) result(pred)
    type(sf_lmfac), intent(inout) :: fac
    real(real64), intent(in) :: a(:,:), lam
    real(real64), intent(inout) :: out(:)
    integer :: n, i, m, info_lm
    logical :: ok
    pred = 0.0_real64
    if (fac%kind == 2) then
      pred = factor_step(fac%fac, lam, out)

      return
    end if
    if (fac%kind /= 1) then
      out = 0.0_real64; return
    end if
    n = size(fac%g); m = size(a, 1)
    if (.not. allocated(fac%damped)) then
      allocate(fac%damped(n, n), fac%wl(n, n), fac%rhs(n), fac%rvec(m))
    end if
    ! Build the damped matrix directly in wl (the old code copied ata
    ! into damped, added lam, then copied damped into wl: one redundant
    ! n*n copy per trial). Nothing reads fac%damped after this;
    ! dpotrf 'L' and cho_solve_vec read only wl's lower triangle, which
    ! is bit-identical to the old two-copy version.
    fac%wl = fac%ata
    do i = 1, n
      fac%wl(i, i) = fac%wl(i, i) + lam
    end do
    ! dpotrf in place on the scratch copy (chol_factor would copy it again);
    ! cho_solve_vec below reads only the lower triangle.
    call dpotrf('L', n, fac%wl, n, info_lm)
    ok = info_lm == 0
    if (.not. ok) then
      out = 0.0_real64; return
    end if
    fac%rhs = -fac%g
    call cho_solve_vec(fac%wl, fac%rhs, out)
    if (fac%refine) then
      fac%rvec = 0.0_real64
      do i = 1, n
        fac%rvec = fac%rvec + out(i) * a(:, i)
      end do
      do i = 1, n
        fac%rhs(i) = dot8(m, a(:, i), fac%rvec)
      end do
      fac%rhs = (-fac%rhs - fac%g) - out * lam
      call cho_solve_vec(fac%wl, fac%rhs, fac%rvec(1:n))
      out = out + fac%rvec(1:n)
    end if
    pred = -dot_product(fac%g, out) + lam * dot_product(out, out)
    if (.not. is_finite(pred)) then
      out = 0.0_real64; pred = 0.0_real64
    end if

  end function lmfac_step

end module sf_linalg
