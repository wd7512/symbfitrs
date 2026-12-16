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
  end type sf_lmfac

  real(real64), parameter, public :: FAST_PIVOT = 1.0e-2_real64
  real(real64), parameter, public :: NORMAL_PIVOT = 1.0e-5_real64

  public :: factor_free, proj_free, lmfac_free
  public :: gram_mat, chol_factor, cho_solve_vec, cho_solve_mat
  public :: factor_svd, factor_solve_with_g, factor_step
  public :: normal_fit, projected_fit, linear_fit
  public :: lmfac_new, lmfac_step

contains

  subroutine factor_free(f)
    type(sf_factor), intent(inout) :: f
    if (allocated(f%s)) deallocate(f%s)
    if (allocated(f%v)) deallocate(f%v)
    if (allocated(f%g)) deallocate(f%g)
    if (allocated(f%u)) deallocate(f%u)
    f%ok = .false.; f%has_u = .false.
  end subroutine factor_free

  subroutine proj_free(p)
    type(sf_projection), intent(inout) :: p
    if (allocated(p%L)) deallocate(p%L)
    if (allocated(p%keep)) deallocate(p%keep)
    call factor_free(p%fac)
    p%kind = 0
  end subroutine proj_free

  subroutine lmfac_free(f)
    type(sf_lmfac), intent(inout) :: f
    if (allocated(f%ata)) deallocate(f%ata)
    if (allocated(f%g)) deallocate(f%g)
    call factor_free(f%fac)
    f%kind = 0
  end subroutine lmfac_free

  subroutine gram_mat(a, ata)
    real(real64), intent(in) :: a(:,:)
    real(real64), intent(out) :: ata(:,:)
    integer :: m, n, i, j
    m = size(a, 1); n = size(a, 2)
    do j = 1, n
      do i = j, n
        ata(i, j) = dot_product(a(:, i), a(:, j))
        ata(j, i) = ata(i, j)
      end do
    end do
    m = m  ! silence
  end subroutine gram_mat

  subroutine chol_factor(ata, L, ok)
    real(real64), intent(in) :: ata(:,:)
    real(real64), intent(out) :: L(:,:)
    logical, intent(out) :: ok
    integer :: n, info, lwork, i, j
    real(real64), allocatable :: work(:)
    n = size(ata, 1)
    L = ata
    lwork = max(1, 3 * n)
    allocate(work(lwork))
    call dpotrf('L', n, L, n, info)
    deallocate(work)
    ok = info == 0
    if (.not. ok) return
    ! dpotrf fills lower triangle; zero the strict upper for clarity of diag use.
    do i = 1, n
      do j = i + 1, n
        L(i, j) = 0.0_real64
      end do
    end do
  end subroutine chol_factor

  subroutine cho_solve_vec(L, b, x)
    real(real64), intent(in) :: L(:,:), b(:)
    real(real64), intent(out) :: x(:)
    real(real64), allocatable :: y(:)
    integer :: n, i
    n = size(b)
    allocate(y(n))
    do i = 1, n
      y(i) = (b(i) - dot_product(L(i, 1:i - 1), y(1:i - 1))) / L(i, i)
    end do
    do i = n, 1, -1
      x(i) = (y(i) - dot_product(L(i + 1:n, i), x(i + 1:n))) / L(i, i)
    end do
    deallocate(y)
  end subroutine cho_solve_vec

  subroutine cho_solve_mat(L, B, X)
    real(real64), intent(in) :: L(:,:), B(:,:)
    real(real64), intent(out) :: X(:,:)
    real(real64), allocatable :: Y(:,:)
    integer :: n, k, i
    n = size(B, 1); k = size(B, 2)
    allocate(Y(n, k))
    do i = 1, n
      Y(i, :) = (B(i, :) - matmul(L(i, 1:i - 1), Y(1:i - 1, :))) / L(i, i)
    end do
    do i = n, 1, -1
      X(i, :) = (Y(i, :) - matmul(L(i + 1:n, i), X(i + 1:n, :))) / L(i, i)
    end do
    deallocate(Y)
  end subroutine cho_solve_mat

  subroutine factor_svd(a, b, want_u, fac)
    real(real64), intent(in) :: a(:,:), b(:)
    logical, intent(in) :: want_u
    type(sf_factor), intent(inout) :: fac
    integer :: m, n, r, lwork, info, i, j
    real(real64), allocatable :: work(:), awork(:,:), u(:,:), vt(:,:)
    logical :: finite
    call factor_free(fac)
    m = size(a, 1); n = size(a, 2)
    fac%m = m; fac%n = n
    if (n == 0) return
    finite = .true.
    do j = 1, n
      do i = 1, m
        if (.not. is_finite(a(i, j))) finite = .false.
      end do
    end do
    do i = 1, size(b)
      if (.not. is_finite(b(i))) finite = .false.
    end do
    if (.not. finite) return
    r = min(m, n)
    allocate(awork(m, n), fac%s(r), u(m, r), vt(r, n), fac%v(n, r), fac%g(r))
    awork = a
    lwork = -1
    allocate(work(1))
    call dgesvd('S', 'S', m, n, awork, m, fac%s, u, m, vt, r, work, lwork, info)
    lwork = int(work(1)) + 1
    deallocate(work)
    allocate(work(lwork))
    awork = a
    call dgesvd('S', 'S', m, n, awork, m, fac%s, u, m, vt, r, work, lwork, info)
    deallocate(work, awork)
    if (info /= 0) then
      deallocate(u, vt); call factor_free(fac); return
    end if
    do i = 1, r
      if (.not. is_finite(fac%s(i))) then
        deallocate(u, vt); call factor_free(fac); return
      end if
    end do
    fac%r = r
    do j = 1, r
      fac%v(:, j) = vt(j, :)
      fac%g(j) = dot_product(u(:, j), b)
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
  end subroutine factor_svd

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
    integer :: m, n, i
    real(real64), allocatable :: ata(:,:), g(:), dr(:), tmp(:)
    real(real64) :: lo, hi
    m = size(a, 1); n = size(a, 2)
    ok = .false.
    if (n == 0 .or. m <= n) return
    allocate(ata(n, n), g(n), dr(n), tmp(m))
    call gram_mat(a, ata)
    call chol_factor(ata, L, ok)
    if (.not. ok) then; deallocate(ata, g, dr, tmp); return; end if
    lo = L(1, 1); hi = L(1, 1)
    do i = 2, n
      lo = min(lo, L(i, i)); hi = max(hi, L(i, i))
    end do
    do i = 1, n
      if (.not. is_finite(L(i, i))) then; ok = .false.; deallocate(ata, g, dr, tmp); return; end if
    end do
    if (lo <= NORMAL_PIVOT * hi) then
      ok = .false.; deallocate(ata, g, dr, tmp); return
    end if
    g = matmul(transpose(a), b)
    call cho_solve_vec(L, g, x)
    tmp = matmul(a, x)
    dr = matmul(transpose(a), tmp)
    dr = g - dr
    call cho_solve_vec(L, dr, tmp(1:n))
    x = x + tmp(1:n)
    do i = 1, n
      if (.not. is_finite(x(i))) then; ok = .false.; deallocate(ata, g, dr, tmp); return; end if
    end do
    deallocate(ata, g, dr, tmp)
    ok = .true.
  end subroutine normal_fit

  subroutine projected_fit(a, b, alpha, proj, ok)
    real(real64), intent(in) :: a(:,:), b(:)
    real(real64), intent(out) :: alpha(:)
    type(sf_projection), intent(inout) :: proj
    logical, intent(out) :: ok
    integer :: n, i, cnt
    real(real64), allocatable :: L(:,:)
    call proj_free(proj)
    n = size(a, 2)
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
    call factor_svd(a, b, .true., proj%fac)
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
    integer :: m, n, i, j
    real(real64), allocatable :: ata(:,:), L(:,:)
    logical :: ok
    real(real64) :: lo, hi, smax2, rowsum
    call lmfac_free(fac)
    scale = 0.0_real64
    m = size(a, 1); n = size(a, 2)
    if (m > n .and. n > 0) then
      allocate(ata(n, n), L(n, n))
      call gram_mat(a, ata)
      call chol_factor(ata, L, ok)
      if (ok) then
        lo = L(1, 1); hi = L(1, 1)
        do i = 2, n
          lo = min(lo, L(i, i)); hi = max(hi, L(i, i))
        end do
        if (is_finite(hi) .and. lo > FAST_PIVOT * hi) then
          allocate(fac%ata(n, n), fac%g(n))
          fac%ata = ata
          if (has_grad) then; fac%g = grad(1:n)
          else; fac%g = matmul(transpose(a), b); end if
          fac%refine = n < 4
          fac%kind = 1
          smax2 = 0.0_real64
          do i = 1, n
            rowsum = 0.0_real64
            do j = 1, n
              rowsum = rowsum + abs(ata(i, j))
            end do
            smax2 = max(smax2, rowsum)
          end do
          scale = sqrt(smax2)
          deallocate(ata, L)
          return
        end if
      end if
      deallocate(ata, L)
    end if
    call factor_svd(a, b, .false., fac%fac)
    if (.not. fac%fac%ok) then; fac%kind = 0; return; end if
    fac%kind = 2
    scale = fac%fac%smax
  end subroutine lmfac_new

  real(real64) function lmfac_step(fac, a, lam, out) result(pred)
    type(sf_lmfac), intent(in) :: fac
    real(real64), intent(in) :: a(:,:), lam
    real(real64), intent(inout) :: out(:)
    integer :: n, i, m
    real(real64), allocatable :: damped(:,:), L(:,:), rhs(:), r(:)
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
    allocate(damped(n, n), L(n, n), rhs(n), r(m))
    damped = fac%ata
    do i = 1, n
      damped(i, i) = damped(i, i) + lam
    end do
    call chol_factor(damped, L, ok)
    deallocate(damped)
    if (.not. ok) then
      out = 0.0_real64; deallocate(L, rhs, r); return
    end if
    rhs = -fac%g
    call cho_solve_vec(L, rhs, out)
    if (fac%refine) then
      r = matmul(a, out)
      rhs = matmul(transpose(a), r)
      rhs = (-rhs - fac%g) - out * lam
      call cho_solve_vec(L, rhs, r(1:n))
      out = out + r(1:n)
    end if
    deallocate(L, rhs, r)
    pred = -dot_product(fac%g, out) + lam * dot_product(out, out)
    if (.not. is_finite(pred)) then
      out = 0.0_real64; pred = 0.0_real64
    end if
  end function lmfac_step

end module sf_linalg
