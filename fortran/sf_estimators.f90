! Start estimators: spectral (Hankel pencil), shape (peak/chirp/AM), tanh.
module sf_estimators
  use sf_model
  use sf_eval
  use sf_linalg
  use sf_solver, only: sf_opts
  use iso_fortran_env, only: real64, int64
  implicit none
  private

  public :: now_seconds, fit_deadline_seconds, est_expired
  public :: spectral_apply, shape_staged_start, tanh_root_sign, tanh_try_start
  public :: linfit_solve

contains

  real(real64) function now_seconds() result(s)
    s = mono_now_seconds()
  end function now_seconds

  real(real64) function fit_deadline_seconds(t0, budget_ms) result(d)
    real(real64), intent(in) :: t0, budget_ms
    real(real64) :: b
    b = budget_ms
    if (.not. (b == b)) b = 0.0_real64
    if (b < 0.0_real64) b = 0.0_real64
    if (.not. is_finite(b)) then
      d = huge(1.0_real64)
    else
      d = t0 + b / 1000.0_real64
    end if
  end function fit_deadline_seconds

  logical function est_expired(deadline) result(r)
    real(real64), intent(in) :: deadline
    r = now_seconds() >= deadline
  end function est_expired

  subroutine sort_indices(x, idx)
    real(real64), intent(in) :: x(:)
    integer, intent(out) :: idx(:)
    integer :: i, j, tmp
    do i = 1, size(x)
      idx(i) = i
    end do
    ! Already non-decreasing (the bench panels' linspace grids): the
    ! identity is the sorted order, matching a stable sort's output.
    do i = 2, size(x)
      if (x(i) < x(i - 1)) then
        call quicksort_idx(x, idx, 1, size(x))
        j = 0; tmp = 0
        return
      end if
    end do
    j = 0; tmp = 0
  end subroutine sort_indices

  recursive subroutine quicksort_idx(x, idx, lo, hi)
    real(real64), intent(in) :: x(:)
    integer, intent(inout) :: idx(:)
    integer, intent(in) :: lo, hi
    integer :: i, j, piv, tmp
    real(real64) :: pv
    if (hi - lo < 1) return
    piv = idx((lo + hi) / 2)
    pv = x(piv)
    i = lo; j = hi
    do while (i <= j)
      do while (x(idx(i)) < pv); i = i + 1; end do
      do while (x(idx(j)) > pv); j = j - 1; end do
      if (i <= j) then
        tmp = idx(i); idx(i) = idx(j); idx(j) = tmp
        i = i + 1; j = j - 1
      end if
    end do
    if (lo < j) call quicksort_idx(x, idx, lo, j)
    if (i < hi) call quicksort_idx(x, idx, i, hi)
  end subroutine quicksort_idx

  subroutine solve_square(a, b, x, ok)
    real(real64), intent(in) :: a(:,:), b(:)
    real(real64), intent(out) :: x(:)
    logical, intent(out) :: ok
    integer :: n, i, j, k, piv
    real(real64), allocatable :: m(:,:), rhs(:)
    real(real64) :: best, tmp, factor
    n = size(b)
    ok = .false.
    allocate(m(n, n), rhs(n))
    m = a; rhs = b; x = 0.0_real64
    do k = 1, n
      piv = k; best = abs(m(k, k))
      do i = k + 1, n
        if (abs(m(i, k)) > best) then; best = abs(m(i, k)); piv = i; end if
      end do
      if (best == 0.0_real64) then; deallocate(m, rhs); return; end if
      if (piv /= k) then
        do j = 1, n
          tmp = m(k, j); m(k, j) = m(piv, j); m(piv, j) = tmp
        end do
        tmp = rhs(k); rhs(k) = rhs(piv); rhs(piv) = tmp
      end if
      do i = k + 1, n
        factor = m(i, k) / m(k, k)
        do j = k, n
          m(i, j) = m(i, j) - factor * m(k, j)
        end do
        rhs(i) = rhs(i) - factor * rhs(k)
      end do
    end do
    do i = n, 1, -1
      tmp = rhs(i)
      do j = i + 1, n
        tmp = tmp - m(i, j) * x(j)
      end do
      x(i) = tmp / m(i, i)
    end do
    do i = 1, n
      if (.not. is_finite(x(i))) then; deallocate(m, rhs); return; end if
    end do
    deallocate(m, rhs)
    ok = .true.
  end subroutine solve_square

  subroutine linfit_solve(cols, y, coef, sse, ok)
    real(real64), intent(in) :: cols(:,:), y(:)
    real(real64), intent(out) :: coef(:), sse
    logical, intent(out) :: ok
    integer :: nc, i
    real(real64), allocatable :: gram(:,:), rhs(:)
    nc = size(cols, 2)
    ok = .false.; sse = huge(1.0_real64); coef = 0.0_real64
    if (nc == 0) return
    allocate(gram(nc, nc), rhs(nc))
    call gram_mat(cols, gram)
    rhs = matmul(transpose(cols), y)
    call solve_square(gram, rhs, coef, ok)
    if (ok) sse = max(dot_product(y, y) - dot_product(coef, rhs), 0.0_real64)
    deallocate(gram, rhs)
    if (.not. ok) return
    i = 0
  end subroutine linfit_solve

  ! ---------------- spectral ----------------

  logical function spectral_ordered(x, y, seq, step) result(ok)
    real(real64), intent(in) :: x(:), y(:)
    real(real64), allocatable, intent(out) :: seq(:)
    real(real64), intent(out) :: step
    integer, allocatable :: idx(:)
    real(real64), allocatable :: xs(:), ys(:)
    integer :: n, stride, i, cnt
    ok = .false.; step = 0.0_real64
    n = size(x)
    if (n /= size(y) .or. n < 4) return
    do i = 1, n
      if (.not. is_finite(x(i)) .or. .not. is_finite(y(i))) return
    end do
    allocate(idx(n), xs(n), ys(n))
    call sort_indices(x, idx)
    do i = 1, n
      xs(i) = x(idx(i)); ys(i) = y(idx(i))
    end do
    step = xs(2) - xs(1)
    if (.not. (step > 0.0_real64)) then; deallocate(idx, xs, ys); return; end if
    do i = 2, n
      if (abs((xs(i) - xs(i - 1)) - step) > abs(step) * 1.0e-7_real64 + 1.0e-12_real64) then
        deallocate(idx, xs, ys); return
      end if
    end do
    stride = int(ceiling(real(n, real64) / 256.0_real64))
    cnt = (n + stride - 1) / stride
    allocate(seq(cnt))
    do i = 1, cnt
      seq(i) = ys((i - 1) * stride + 1)
    end do
    step = step * real(stride, real64)
    deallocate(idx, xs, ys)
    ok = .true.
  end function spectral_ordered

  logical function pencil_modes(seq, rank, deadline, wr, wi, nmodes) result(ok)
    real(real64), intent(in) :: seq(:)
    integer, intent(in) :: rank
    real(real64), intent(in) :: deadline
    real(real64), intent(out) :: wr(:), wi(:)
    integer, intent(out) :: nmodes
    integer :: m, rows, cols, i, j, lwork, info
    real(real64), allocatable :: hankel(:,:), bvec(:), sub(:,:), top(:,:), lower(:,:)
    real(real64), allocatable :: gram(:,:), press(:,:), psi(:,:), L(:,:), work(:), rhs(:,:)
    real(real64), allocatable :: ht(:,:), tau(:), rt(:,:), ur(:,:), vt(:,:), svals(:)
    integer, allocatable :: iwork(:)
    type(sf_factor) :: fac
    logical :: finite_h
    ok = .false.; nmodes = 0
    m = size(seq)
    rows = max(m / 3, 2 * rank + 2)
    if (rank == 0 .or. rows + rank > m) return
    cols = m - rows + 1
    allocate(sub(rows, rank))
    ! Dominant left singular subspace of the (rows x cols) Hankel matrix.
    ! The usual window is wide (cols > rows) and a direct wide SVD costs
    ! ~35 us in Accelerate at 21x44, while Householder QR of the transpose
    ! (cols x rows, ~2 us) plus an SVD of the small rows x rows triangular
    ! factor (~25 us) is measurably cheaper: H = R^T Q^T with H^T = Q R, so
    ! with R^T = Ur S Vt the left singular vectors of H are exactly Ur
    ! (descending order, same singular values to rounding; the Gram-matrix
    ! route is not accurate enough here -- s(rank)/s(1) ~ 3e-8 for
    ! exp_mixture_p8, so squaring loses the weak modes). The tall case
    ! keeps the generic path.
    if (cols >= rows) then
      block
        allocate(ht(cols, rows), tau(rows))
        finite_h = .true.
        do i = 1, rows
          do j = 1, cols
            ht(j, i) = seq(i + j - 1)
            if (.not. is_finite(ht(j, i))) finite_h = .false.
          end do
        end do
        if (.not. finite_h) then
          deallocate(ht, tau, sub); return
        end if
        if (est_expired(deadline)) then
          deallocate(ht, tau, sub); return
        end if
        allocate(work(1)); lwork = -1
        call dgeqrf(cols, rows, ht, cols, tau, work, lwork, info)
        lwork = int(work(1)) + 1; deallocate(work); allocate(work(lwork))
        call dgeqrf(cols, rows, ht, cols, tau, work, lwork, info)
        deallocate(work)
        if (info /= 0) then; deallocate(ht, tau, sub); return; end if
        allocate(rt(rows, rows), ur(rows, rows), vt(rows, rows), svals(rows), iwork(8 * rows))
        rt = 0.0_real64
        do j = 1, rows
          do i = j, rows
            rt(i, j) = ht(j, i)
          end do
        end do
        deallocate(ht, tau)
        allocate(work(1)); lwork = -1
        call dgesdd('S', rows, rows, rt, rows, svals, ur, rows, vt, rows, work, lwork, iwork, info)
        lwork = int(work(1)) + 1; deallocate(work); allocate(work(lwork))
        ! keep a copy for the DGESVD fallback: DGESDD destroys its input
        allocate(ht(rows, rows)); ht = rt
        call dgesdd('S', rows, rows, rt, rows, svals, ur, rows, vt, rows, work, lwork, iwork, info)
        deallocate(work)
        if (info /= 0) then
          allocate(work(1)); lwork = -1
          call dgesvd('S', 'S', rows, rows, ht, rows, svals, ur, rows, vt, rows, work, lwork, info)
          lwork = int(work(1)) + 1; deallocate(work); allocate(work(lwork))
          call dgesvd('S', 'S', rows, rows, ht, rows, svals, ur, rows, vt, rows, work, lwork, info)
          deallocate(work)
        end if
        deallocate(ht)
        if (info /= 0) then
          deallocate(rt, ur, vt, svals, iwork, sub); return
        end if
        deallocate(rt, vt, iwork)
        if (.not. (svals(rank) > 0.0_real64)) then
          deallocate(ur, svals, sub); return
        end if
        sub = ur(:, 1:rank)
        deallocate(ur, svals)
      end block
    else
      allocate(hankel(rows, cols), bvec(rows))
      do j = 1, cols
        do i = 1, rows
          hankel(i, j) = seq(i + j - 1)
        end do
      end do
      if (est_expired(deadline)) then; deallocate(hankel, bvec, sub); return; end if
      bvec = 0.0_real64
      call factor_svd(hankel, bvec, .true., fac)
      deallocate(hankel, bvec)
      if (.not. fac%ok .or. fac%r < rank) then; call factor_free(fac); deallocate(sub); return; end if
      if (.not. (fac%s(rank) > 0.0_real64)) then; call factor_free(fac); deallocate(sub); return; end if
      sub = fac%u(:, 1:rank)
      call factor_free(fac)
    end if
    allocate(top(rows - 1, rank), lower(rows - 1, rank))
    top = sub(1:rows - 1, :); lower = sub(2:rows, :)
    deallocate(sub)
    allocate(gram(rank, rank), psi(rank, rank), L(rank, rank), rhs(rank, rank))
    call gram_mat(top, gram)
    call chol_factor(gram, L, ok)
    if (.not. ok) then; deallocate(top, lower, gram, psi, L, rhs); return; end if
    do j = 1, rank
      do i = 1, rank
        rhs(i, j) = dot8(rows - 1, top(:, i), lower(:, j))
      end do
    end do
    call cho_solve_mat(L, rhs, psi)
    deallocate(top, lower, gram, L, rhs)
    if (est_expired(deadline)) then; deallocate(psi); return; end if
    ! eigenvalues via LAPACK dgeev ('N','N')
    allocate(press(rank, rank), work(1))
    press = psi
    lwork = -1
    call dgeev('N', 'N', rank, press, rank, wr, wi, press, rank, press, rank, work, lwork, info)
    if (info /= 0) then; deallocate(press, work, psi); return; end if
    lwork = int(work(1)) + 1
    deallocate(work); allocate(work(lwork))
    press = psi
    call dgeev('N', 'N', rank, press, rank, wr, wi, press, rank, press, rank, work, lwork, info)
    deallocate(press, work, psi)
    if (info /= 0) return
    nmodes = rank
    ok = .true.
  end function pencil_modes

  logical function spectral_readings(wr, wi, nmodes, det, step, vals) result(ok)
    real(real64), intent(in) :: wr(:), wi(:), step
    integer, intent(inout) :: nmodes
    type(sf_detected), intent(in) :: det
    real(real64), intent(out) :: vals(:)
    integer :: nvals, i, j, besti
    real(real64) :: dist, bd, tmp, re, im
    real(real64), allocatable :: mwr(:), mwi(:)
    ok = .false.
    allocate(mwr(nmodes), mwi(nmodes))
    mwr = wr(1:nmodes); mwi = wi(1:nmodes)
    if (det%offset) then
      bd = huge(1.0_real64); besti = 1
      do i = 1, nmodes
        dist = (mwr(i) - 1.0_real64)**2 + mwi(i)**2
        if (dist < bd) then; bd = dist; besti = i; end if
      end do
      do i = besti, nmodes - 1
        mwr(i) = mwr(i + 1); mwi(i) = mwi(i + 1)
      end do
      nmodes = nmodes - 1
    end if
    nvals = 0
    if (det%is_sin) then
      do i = 1, nmodes
        if (mwi(i) > 1.0e-9_real64) then
          nvals = nvals + 1
          if (nvals <= size(vals)) vals(nvals) = atan2(mwi(i), mwr(i)) / step
        end if
      end do
    else
      do i = 1, nmodes
        re = mwr(i); im = mwi(i)
        if (re <= 0.0_real64 .or. abs(im) > 1.0e-6_real64 * (1.0_real64 + sqrt(re*re + im*im))) then
          deallocate(mwr, mwi); return
        end if
        nvals = nvals + 1
        if (nvals <= size(vals)) vals(nvals) = -log(re) / step
      end do
    end if
    deallocate(mwr, mwi)
    if (nvals /= size(det%slots)) return
    do i = 2, nvals
      tmp = vals(i); j = i - 1
      do while (j >= 1 .and. vals(j) > tmp)
        vals(j + 1) = vals(j); j = j - 1
      end do
      vals(j + 1) = tmp
    end do
    do i = 1, nvals
      if (.not. is_finite(vals(i))) return
    end do
    ok = .true.
  end function spectral_readings

  subroutine spectral_apply(prob, theta, det, opts, x, y, deadline)
    type(sf_problem), intent(inout) :: prob
    real(real64), intent(inout) :: theta(:)
    type(sf_detected), intent(in) :: det
    type(sf_opts), intent(in) :: opts
    real(real64), intent(in) :: x(:), y(:), deadline
    real(real64), allocatable :: buf(:), seq(:), wr(:), wi(:), est(:)
    real(real64) :: sse0, loss0, mean, scale, step, loss
    integer :: i, j, rank, nmodes, best_order
    logical :: ok
    real(real64), allocatable :: cand(:), best_cand(:)
    if (est_expired(deadline)) return
    if (.not. det%has) return
    allocate(buf(prob%m))
    call prob_residual(prob, theta, buf, sse0)
    loss0 = prob_loss(prob, sse0)
    mean = sum(prob%y_eff) / max(1, prob%m)
    scale = sum((prob%y_eff - mean)**2) / max(1, prob%m)
    if (is_finite(loss0) .and. is_finite(scale) .and. loss0 <= 1.0e-4_real64 * scale) then
      deallocate(buf); return
    end if
    ok = spectral_ordered(x, y, seq, step)
    if (.not. ok) then; deallocate(buf); return; end if
    rank = size(det%slots) * merge(2, 1, det%is_sin) + merge(1, 0, det%offset)
    allocate(wr(rank), wi(rank), est(size(det%slots)))
    ok = pencil_modes(seq, rank, deadline, wr, wi, nmodes)
    deallocate(seq)
    if (.not. ok) then; deallocate(buf, wr, wi, est); return; end if
    ok = spectral_readings(wr, wi, nmodes, det, step, est)
    deallocate(wr, wi)
    if (.not. ok .or. est_expired(deadline)) then; deallocate(buf, est); return; end if
    allocate(cand(prob%p), best_cand(prob%p))
    ! Evaluate both slot orders explicitly and take the best. (An earlier
    ! pass evaluated both orders first and then discarded them in favour
    ! of this block: two wasted full residual evaluations per start.)
    block
      real(real64) :: bl, cl
      logical :: hb
      integer, allocatable :: ord2(:)
      allocate(ord2(size(det%slots)))
      ord2 = det%slots
      hb = .false.; bl = huge(1.0_real64)
      do best_order = 1, 2
        if (best_order == 2) then
          ord2 = det%slots
          do i = 2, size(ord2)
            block
              integer :: kk, jj
              real(real64) :: tv
              jj = ord2(i); tv = theta(jj + 1); kk = i - 1
              do while (kk >= 1 .and. theta(ord2(kk) + 1) > tv)
                ord2(kk + 1) = ord2(kk); kk = kk - 1
              end do
              ord2(kk + 1) = jj
            end block
          end do
          if (all(ord2 == det%slots)) exit
        end if
        cand = theta
        do i = 1, size(det%slots)
          if (best_order == 1) then; cand(det%slots(i) + 1) = est(i)
          else; cand(ord2(i) + 1) = est(i); end if
        end do
        if (opts%has_lo .or. opts%has_hi) then
          do i = 1, size(det%slots)
            j = det%slots(i) + 1
            if (opts%has_lo) cand(j) = max(cand(j), opts%lo(j))
            if (opts%has_hi) cand(j) = min(cand(j), opts%hi(j))
          end do
        end if
        call prob_residual(prob, cand, buf, sse0)
        cl = prob_loss(prob, sse0)
        if (.not. hb .or. cl < bl) then
          hb = .true.; bl = cl; best_cand = cand
        end if
      end do
      deallocate(ord2)
      loss = bl
    end block
    if (all([(is_finite(best_cand(i)), i = 1, prob%p)])) then
      if (is_finite(loss) .and. ((.not. is_finite(loss0)) .or. loss < loss0)) then
        theta = best_cand
      end if
    end if
    deallocate(buf, est, cand, best_cand)
  end subroutine spectral_apply

  ! ---------------- shape ----------------

  subroutine shape_value(shape, th, x, vals)
    type(sf_shape), intent(in) :: shape
    real(real64), intent(in) :: th(:), x(:)
    real(real64), intent(out) :: vals(:)
    integer :: i, n
    real(real64) :: u
    n = size(x)
    select case (shape%kind)
    case (SHAPE_PEAK)
      do i = 1, n
        u = (x(i) - th(shape%roles(1) + 1)) / th(shape%roles(2) + 1)
        vals(i) = th(shape%roles(3) + 1)
        if (shape%roles(4) /= ROLE_NONE) then
          vals(i) = vals(i) + th(shape%roles(4) + 1) * exp(shape%alpha(1) * u * u)
        end if
        if (shape%roles(5) /= ROLE_NONE) then
          vals(i) = vals(i) + th(shape%roles(5) + 1) / (1.0_real64 + shape%alpha(2) * u * u)
        end if
      end do
    case (SHAPE_CHIRP)
      do i = 1, n
        vals(i) = th(shape%roles(1) + 1) * sin(th(shape%roles(2) + 1) * x(i) + &
          th(shape%roles(3) + 1) * x(i) * x(i) + th(shape%roles(4) + 1))
      end do
    case default
      do i = 1, n
        vals(i) = th(shape%roles(1) + 1) * (1.0_real64 + th(shape%roles(2) + 1) * &
          cos(th(shape%roles(3) + 1) * x(i))) * sin(th(shape%roles(4) + 1) * x(i))
      end do
    end select
  end subroutine shape_value

  real(real64) function shape_loss_over(shape, th, xcol, y, stride, m) result(r)
    ! Fused form of shape_value + mean squared residual over the strided
    ! samples: per-element expressions and the accumulation order are
    ! exactly shape_value's, without the two per-call allocations and the
    ! strided-x copy the unfused version made.
    type(sf_shape), intent(in) :: shape
    real(real64), intent(in) :: th(:), xcol(:), y(:)
    integer, intent(in) :: stride, m
    integer :: i, cnt
    real(real64) :: u, v
    cnt = 0
    r = 0.0_real64
    select case (shape%kind)
    case (SHAPE_PEAK)
      do i = 1, m, stride
        cnt = cnt + 1
        u = (xcol(i) - th(shape%roles(1) + 1)) / th(shape%roles(2) + 1)
        v = th(shape%roles(3) + 1)
        if (shape%roles(4) /= ROLE_NONE) then
          v = v + th(shape%roles(4) + 1) * exp(shape%alpha(1) * u * u)
        end if
        if (shape%roles(5) /= ROLE_NONE) then
          v = v + th(shape%roles(5) + 1) / (1.0_real64 + shape%alpha(2) * u * u)
        end if
        r = r + (v - y(i))**2
      end do
    case (SHAPE_CHIRP)
      do i = 1, m, stride
        cnt = cnt + 1
        v = th(shape%roles(1) + 1) * sin(th(shape%roles(2) + 1) * xcol(i) + &
          th(shape%roles(3) + 1) * xcol(i) * xcol(i) + th(shape%roles(4) + 1))
        r = r + (v - y(i))**2
      end do
    case default
      do i = 1, m, stride
        cnt = cnt + 1
        v = th(shape%roles(1) + 1) * (1.0_real64 + th(shape%roles(2) + 1) * &
          cos(th(shape%roles(3) + 1) * xcol(i))) * sin(th(shape%roles(4) + 1) * xcol(i))
        r = r + (v - y(i))**2
      end do
    end select
    r = r / real(max(1, cnt), real64)
  end function shape_loss_over

  real(real64) function var_over(vals, stride) result(r)
    real(real64), intent(in) :: vals(:)
    integer, intent(in) :: stride
    integer :: i, cnt
    real(real64) :: s, sq
    cnt = 0; s = 0.0_real64; sq = 0.0_real64
    do i = 1, size(vals), stride
      cnt = cnt + 1; s = s + vals(i); sq = sq + vals(i) * vals(i)
    end do
    r = sq / max(1, cnt) - (s / max(1, cnt))**2
    if (r < 0.0_real64) r = 0.0_real64
  end function var_over

  subroutine sorted_xy(x, y, xs, ys)
    real(real64), intent(in) :: x(:), y(:)
    real(real64), allocatable, intent(out) :: xs(:), ys(:)
    integer, allocatable :: idx(:)
    integer :: i
    allocate(idx(size(x)), xs(size(x)), ys(size(x)))
    call sort_indices(x, idx)
    do i = 1, size(x)
      xs(i) = x(idx(i)); ys(i) = y(idx(i))
    end do
    deallocate(idx)
  end subroutine sorted_xy

  logical function uniform_sorted(x, y, xs, ys) result(ok)
    real(real64), intent(in) :: x(:), y(:)
    real(real64), allocatable, intent(out) :: xs(:), ys(:)
    real(real64) :: dx
    integer :: i
    call sorted_xy(x, y, xs, ys)
    ok = .false.
    if (size(xs) < 2) then; deallocate(xs, ys); return; end if
    dx = xs(2) - xs(1)
    if (size(xs) >= 8 .and. dx > 0.0_real64) then
      ok = .true.
      do i = 2, size(xs)
        if (abs((xs(i) - xs(i - 1)) - dx) > 1.0e-6_real64 * dx) ok = .false.
      end do
    end if
    if (.not. ok) then; deallocate(xs, ys); end if
  end function uniform_sorted

  subroutine compute_extrema(xs, ys, ex, ey, nex)
    real(real64), intent(in) :: xs(:), ys(:)
    real(real64), allocatable, intent(out) :: ex(:), ey(:)
    integer, intent(out) :: nex
    integer :: i, cap
    real(real64) :: dx, t, denom
    allocate(ex(max(1, size(xs))), ey(max(1, size(xs))))
    cap = size(ex); nex = 0
    dx = xs(2) - xs(1)
    do i = 2, size(ys) - 1
      if ((ys(i) - ys(i - 1)) * (ys(i + 1) - ys(i)) < 0.0_real64) then
        denom = ys(i - 1) - 2.0_real64 * ys(i) + ys(i + 1)
        t = 0.5_real64 * (ys(i - 1) - ys(i + 1)) / denom
        nex = nex + 1
        if (nex > cap) exit
        ex(nex) = xs(i) + t * dx
        ey(nex) = ys(i) - 0.25_real64 * (ys(i - 1) - ys(i + 1)) * t
      end if
    end do
  end subroutine compute_extrema

  real(real64) function crossing_val(xs, ys, idx0, level, dir) result(r)
    real(real64), intent(in) :: xs(:), ys(:), level
    integer, intent(in) :: idx0, dir
    real(real64) :: sign0
    integer :: j
    r = 0.0_real64
    sign0 = sign(1.0_real64, ys(idx0) - level)
    if (ys(idx0) - level == 0.0_real64) sign0 = 1.0_real64
    j = idx0 + dir
    do while (j >= 1 .and. j <= size(ys))
      block
        real(real64) :: sj
        sj = sign(1.0_real64, ys(j) - level)
        if (ys(j) - level == 0.0_real64) sj = 1.0_real64
        if (sj /= sign0) then
          if (ys(j) == ys(j - dir)) then
            r = xs(j); return
          end if
          r = xs(j - dir) + (level - ys(j - dir)) * (xs(j) - xs(j - dir)) / &
            (ys(j) - ys(j - dir))
          return
        end if
      end block
      j = j + dir
    end do
    r = huge(1.0_real64)
  end function crossing_val

  logical function peak_start(shape, x, y, p0, out)
    type(sf_shape), intent(in) :: shape
    real(real64), intent(in) :: x(:), y(:), p0(:)
    real(real64), intent(out) :: out(:)
    real(real64), allocatable :: xs(:), ys(:), ends(:), basis(:,:), coef(:)
    integer :: i, k, idx0, nterms
    real(real64) :: b0, level, left, right, half, width, factor, centre, u2
    logical :: ok
    logical :: has_g, has_l
    peak_start = .false.
    if (shape%kind /= SHAPE_PEAK) return
    call sorted_xy(x, y, xs, ys)
    has_g = shape%roles(4) /= ROLE_NONE
    has_l = shape%roles(5) /= ROLE_NONE
    if (has_l) then
      factor = sqrt(1.0_real64 / shape%alpha(2))
    else
      factor = sqrt(log(2.0_real64) / abs(shape%alpha(1)))
    end if
    if (size(ys) < 8) then; deallocate(xs, ys); return; end if
    k = max(3, min(size(ys) / 2, size(ys) / 16))
    allocate(ends(2 * k))
    ends(1:k) = ys(1:k); ends(k + 1:2 * k) = ys(size(ys) - k + 1:size(ys))
    call sort_values(ends)
    b0 = ends(2 * k / 2 + 1)
    deallocate(ends)
    idx0 = 1
    do i = 2, size(ys)
      if (abs(ys(i) - b0) > abs(ys(idx0) - b0)) idx0 = i
    end do
    level = b0 + 0.5_real64 * (ys(idx0) - b0)
    left = crossing_val(xs, ys, idx0, level, -1)
    right = crossing_val(xs, ys, idx0, level, 1)
    if (left < huge(1.0_real64) .and. right < huge(1.0_real64)) then
      half = (right - left) / 2.0_real64
    else if (left < huge(1.0_real64)) then
      half = abs(xs(idx0) - left)
    else if (right < huge(1.0_real64)) then
      half = abs(right - xs(idx0))
    else
      deallocate(xs, ys); return
    end if
    width = half / factor
    if (.not. (width > 0.0_real64 .and. is_finite(width))) then
      deallocate(xs, ys); return
    end if
    centre = xs(idx0)
    if (width > 0.25_real64 * (xs(size(xs)) - xs(1))) then
      deallocate(xs, ys); return
    end if
    nterms = merge(1, 0, has_g) + merge(1, 0, has_l)
    allocate(basis(size(xs), nterms + 1), coef(nterms + 1))
    do i = 1, size(xs)
      u2 = ((xs(i) - centre) / width)**2
      block
        integer :: cidx
        cidx = 0
        if (has_g) then
          cidx = cidx + 1; basis(i, cidx) = exp(shape%alpha(1) * u2)
        end if
        if (has_l) then
          cidx = cidx + 1; basis(i, cidx) = 1.0_real64 / (1.0_real64 + shape%alpha(2) * u2)
        end if
        basis(i, nterms + 1) = 1.0_real64
      end block
    end do
    block
      real(real64) :: sse
      call linfit_solve(basis, ys, coef, sse, ok)
    end block
    deallocate(xs, ys)
    if (.not. ok) then; deallocate(basis, coef); return; end if
    out = p0
    out(shape%roles(1) + 1) = centre
    out(shape%roles(2) + 1) = width
    block
      integer :: cidx
      cidx = 0
      if (has_g) then
        cidx = cidx + 1; out(shape%roles(4) + 1) = coef(cidx)
      end if
      if (has_l) then
        cidx = cidx + 1; out(shape%roles(5) + 1) = coef(cidx)
      end if
    end block
    out(shape%roles(3) + 1) = coef(nterms + 1)
    deallocate(basis, coef)
    peak_start = .true.
  end function peak_start

  subroutine sort_values(v)
    real(real64), intent(inout) :: v(:)
    integer :: i, j
    real(real64) :: tmp
    do i = 2, size(v)
      tmp = v(i); j = i - 1
      do while (j >= 1 .and. v(j) > tmp)
        v(j + 1) = v(j); j = j - 1
      end do
      v(j + 1) = tmp
    end do
  end subroutine sort_values

  logical function chirp_start(shape, x, y, p0, out)
    type(sf_shape), intent(in) :: shape
    real(real64), intent(in) :: x(:), y(:), p0(:)
    real(real64), intent(out) :: out(:)
    real(real64), allocatable :: xs(:), ys(:), ex(:), ey(:), cols(:,:), coef(:), target(:), pq(:)
    integer :: nex, i
    real(real64) :: b, c, amp, phase, ssum, flip, sse
    logical :: ok
    chirp_start = .false.
    if (shape%kind /= SHAPE_CHIRP) return
    ok = uniform_sorted(x, y, xs, ys)
    if (.not. ok) return
    call compute_extrema(xs, ys, ex, ey, nex)
    if (nex < 5) then; deallocate(xs, ys, ex, ey); return; end if
    allocate(cols(nex, 3), coef(3), target(nex))
    do i = 1, nex
      cols(i, 1) = ex(i)**2; cols(i, 2) = ex(i); cols(i, 3) = 1.0_real64
      target(i) = PI_CONST / 2.0_real64 + real(i - 1, real64) * PI_CONST
    end do
    call linfit_solve(cols, target, coef, sse, ok)
    deallocate(ex, ey)
    if (.not. ok) then; deallocate(xs, ys, cols, coef, target); return; end if
    b = coef(2); c = coef(1)
    deallocate(cols, coef, target)
    allocate(cols(size(xs), 2), pq(2))
    do i = 1, size(xs)
      cols(i, 1) = sin(b * xs(i) + c * xs(i)**2)
      cols(i, 2) = cos(b * xs(i) + c * xs(i)**2)
    end do
    call linfit_solve(cols, ys, pq, sse, ok)
    deallocate(cols)
    if (.not. ok) then; deallocate(xs, ys, pq); return; end if
    amp = sqrt(pq(1)**2 + pq(2)**2)
    phase = atan2(pq(2), pq(1))
    deallocate(pq)
    ssum = b + c * (xs(1) + xs(size(xs)))
    if (ssum > 0.0_real64) then; flip = 1.0_real64
    else if (ssum < 0.0_real64) then; flip = -1.0_real64
    else if (.not. (ssum == ssum)) then; flip = ssum
    else; flip = 1.0_real64; end if
    b = b * flip; c = c * flip; phase = phase * flip; amp = amp * flip
    if (amp < 0.0_real64) then
      amp = abs(amp); phase = phase + PI_CONST
    else
      amp = abs(amp)
    end if
    out = p0
    out(shape%roles(1) + 1) = amp
    out(shape%roles(2) + 1) = b
    out(shape%roles(3) + 1) = c
    out(shape%roles(4) + 1) = atan2(sin(phase), cos(phase))
    deallocate(xs, ys)
    chirp_start = .true.
  end function chirp_start

  logical function carrier_freq(xs, ys, freq) result(ok)
    real(real64), intent(in) :: xs(:), ys(:)
    real(real64), intent(out) :: freq
    real(real64), allocatable :: cross(:), cols(:,:), coef(:)
    integer :: i, nc
    real(real64) :: sse, slope
    ok = .false.; freq = 0.0_real64
    allocate(cross(size(ys)))
    nc = 0
    do i = 1, size(ys) - 1
      if (ys(i) == 0.0_real64) then
        nc = nc + 1; cross(nc) = xs(i)
      else if (ys(i) * ys(i + 1) < 0.0_real64) then
        nc = nc + 1
        cross(nc) = xs(i) + (xs(i + 1) - xs(i)) * ys(i) / (ys(i) - ys(i + 1))
      end if
    end do
    if (nc < 5) then; deallocate(cross); return; end if
    allocate(cols(nc, 2), coef(2))
    do i = 1, nc
      cols(i, 1) = real(i - 1, real64); cols(i, 2) = 1.0_real64
    end do
    call linfit_solve(cols, cross(1:nc), coef, sse, ok)
    deallocate(cross, cols)
    if (.not. ok) return
    slope = coef(1); deallocate(coef)
    if (slope > 0.0_real64) then
      freq = PI_CONST / slope; ok = .true.
    end if
  end function carrier_freq

  logical function am_start(shape, x, y, p0, deadline, out)
    type(sf_shape), intent(in) :: shape
    real(real64), intent(in) :: x(:), y(:), p0(:), deadline
    real(real64), intent(out) :: out(:)
    real(real64), allocatable :: xs(:), ys(:), ex(:), ey(:), cols(:,:), pq(:)
    integer :: nex, i, nn, best_i
    real(real64) :: d0, step, f, bestf, cmod, carrier, sse
    logical :: ok
    am_start = .false.
    if (shape%kind /= SHAPE_AM) return
    ok = uniform_sorted(x, y, xs, ys)
    if (.not. ok) return
    ok = carrier_freq(xs, ys, d0)
    if (.not. ok) then; deallocate(xs, ys); return; end if
    call compute_extrema(xs, ys, ex, ey, nex)
    if (nex < 5) then; deallocate(xs, ys, ex, ey); return; end if
    nn = max(1, min(48, int(ceiling(d0 / 0.25_real64))))
    step = d0 / real(nn, real64)
    bestf = huge(1.0_real64); best_i = 1
    do i = 1, nn
      if (mod(i, 16) == 0 .and. est_expired(deadline)) then
        deallocate(xs, ys, ex, ey); return
      end if
      allocate(cols(nex, 3))
      block
        integer :: r
        real(real64) :: coef3(3)
        do r = 1, nex
          cols(r, 1) = 1.0_real64
          cols(r, 2) = cos(real(i, real64) * step * ex(r))
          cols(r, 3) = sin(real(i, real64) * step * ex(r))
        end do
        call linfit_solve(cols, abs(ey(1:nex)), coef3, f, ok)
        if (.not. ok) f = huge(1.0_real64)
      end block
      deallocate(cols)
      if (f < bestf) then; bestf = f; best_i = i; end if
    end do
    cmod = real(best_i, real64) * step
    carrier = d0
    deallocate(ex, ey)
    allocate(cols(size(xs), 2), pq(2))
    do i = 1, size(xs)
      cols(i, 1) = sin(carrier * xs(i))
      cols(i, 2) = cos(cmod * xs(i)) * sin(carrier * xs(i))
    end do
    call linfit_solve(cols, ys, pq, sse, ok)
    deallocate(cols)
    if (.not. ok) then; deallocate(xs, ys, pq); return; end if
    if (abs(pq(1)) < 1.0e-300_real64) then; deallocate(xs, ys, pq); return; end if
    out = p0
    out(shape%roles(1) + 1) = pq(1)
    out(shape%roles(2) + 1) = pq(2) / pq(1)
    out(shape%roles(3) + 1) = cmod
    out(shape%roles(4) + 1) = carrier
    deallocate(xs, ys, pq)
    am_start = .true.
  end function am_start

  logical function shape_staged(shape, prob, p0, deadline, cand)
    type(sf_shape), intent(in) :: shape
    type(sf_problem), intent(inout) :: prob
    real(real64), intent(in) :: p0(:), deadline
    real(real64), intent(out) :: cand(:)
    integer :: stride, ii
    real(real64) :: var_sub, sub_ratio, var_full, loss0, cand_loss
    shape_staged = .false.
    if (est_expired(deadline)) return
    if (prob%has_w) return
    stride = max(prob%m / 32, 1)
    var_sub = var_over(prob%y_eff, stride)
    if (var_sub == 0.0_real64) then; sub_ratio = huge(1.0_real64)
    else; sub_ratio = shape_loss_over(shape, p0, prob%xmat(:, 1), prob%y_eff, stride, prob%m) / var_sub
    end if
    if (.not. (var_sub > 0.0_real64 .and. is_finite(var_sub) .and. sub_ratio >= 0.25_real64)) return
    var_full = var_over(prob%y_eff, 1)
    loss0 = shape_loss_over(shape, p0, prob%xmat(:, 1), prob%y_eff, 1, prob%m)
    if (.not. (var_full > 0.0_real64 .and. is_finite(var_full))) return
    if (.not. is_finite(loss0) .or. loss0 / var_full < 0.75_real64) return
    select case (shape%kind)
    case (SHAPE_PEAK)
      if (.not. peak_start(shape, prob%xmat(:, 1), prob%y_eff, p0, cand)) return
    case (SHAPE_CHIRP)
      if (.not. chirp_start(shape, prob%xmat(:, 1), prob%y_eff, p0, cand)) return
    case default
      if (.not. am_start(shape, prob%xmat(:, 1), prob%y_eff, p0, deadline, cand)) return
    end select
    cand_loss = shape_loss_over(shape, cand, prob%xmat(:, 1), prob%y_eff, 1, prob%m)
    if (all([(is_finite(cand(ii)), ii = 1, size(cand))]) .and. is_finite(cand_loss) .and. &
        cand_loss < loss0) then
      shape_staged = .true.
    end if
  end function shape_staged

  subroutine shape_staged_start(model, prob, theta0, opts, deadline)
    type(sf_model_state), intent(in) :: model
    type(sf_problem), intent(inout) :: prob
    real(real64), intent(inout) :: theta0(:)
    type(sf_opts), intent(in) :: opts
    real(real64), intent(in) :: deadline
    real(real64), allocatable :: cand(:), clamped(:), buf(:)
    logical :: changed
    real(real64) :: sc, s0
    integer :: i
    if (.not. model%shape%has) return
    if (prob%m * size(theta0) < 384) return
    allocate(cand(size(theta0)), clamped(size(theta0)))
    if (.not. shape_staged(model%shape, prob, theta0, deadline, cand)) then
      deallocate(cand, clamped); return
    end if
    clamped = cand
    if (opts%has_lo .or. opts%has_hi) then
      do i = 1, size(theta0)
        if (opts%has_lo) clamped(i) = max(clamped(i), opts%lo(i))
        if (opts%has_hi) clamped(i) = min(clamped(i), opts%hi(i))
      end do
    end if
    changed = any(clamped /= cand)
    if (changed) then
      cand = clamped
      allocate(buf(prob%m))
      call prob_residual(prob, cand, buf, sc)
      call prob_residual(prob, theta0, buf, s0)
      deallocate(buf)
      if (.not. (is_finite(prob_loss(prob, sc)) .and. prob_loss(prob, sc) < prob_loss(prob, s0))) then
        deallocate(cand, clamped); return
      end if
    end if
    theta0 = cand
    deallocate(cand, clamped)
  end subroutine shape_staged_start

  ! ---------------- tanh ----------------

  subroutine dependence_prog(prog, dep)
    type(sf_program), intent(in) :: prog
    integer, intent(out) :: dep(:)
    integer :: i, sa, sb, ex_kind, cl_a, cl_b
    real(real64) :: ex_val
    logical :: has_ex
    do i = 1, prog%nops
      select case (prog%kind(i))
      case (OP_CONST, OP_VAR)
        dep(i) = 0
      case (OP_PARAM)
        dep(i) = 1
      case (OP_UN)
        if (prog%sub(i) == UN_NEG) then
          if (prog%a(i) < i) then; dep(i) = dep(prog%a(i)); else; dep(i) = 2; end if
        else
          if (prog%a(i) < i) then; cl_a = dep(prog%a(i)); else; cl_a = 2; end if
          if (cl_a /= 0) then; dep(i) = 2; else; dep(i) = 0; end if
        end if
      case (OP_POWI)
        if (prog%a(i) < i) then; cl_a = dep(prog%a(i)); else; cl_a = 2; end if
        if (cl_a == 0 .or. prog%sub(i) == 0) then
          dep(i) = 0
        else if (prog%sub(i) == 1) then
          dep(i) = cl_a
        else
          dep(i) = 2
        end if
      case (OP_SELECT)
        dep(i) = 2
      case (OP_BIN)
        if (prog%a(i) < i) then; sa = dep(prog%a(i)); else; sa = 2; end if
        if (prog%b(i) < i) then; sb = dep(prog%b(i)); else; sb = 2; end if
        ex_kind = 0; ex_val = 0.0_real64; has_ex = .false.
        if (prog%b(i) >= 1 .and. prog%b(i) <= prog%nops) then
          if (prog%kind(prog%b(i)) == OP_CONST) then
            ex_kind = 1; ex_val = prog%konst(prog%b(i)); has_ex = .true.
          end if
        end if
        select case (prog%sub(i))
        case (BIN_ADD, BIN_SUB)
          dep(i) = max(sa, sb)
        case (BIN_MUL, BIN_MULZ)
          dep(i) = min(sa + sb, 2)
        case (BIN_DIV)
          if (sb == 0) then; dep(i) = sa; else; dep(i) = 2; end if
        case (BIN_POW)
          if (has_ex .and. ex_val == 0.0_real64) then
            dep(i) = 0
          else if (sa == 0 .and. sb == 0) then
            dep(i) = 0
          else if (sb == 0 .and. has_ex .and. ex_val == 1.0_real64) then
            dep(i) = sa
          else
            dep(i) = 2
          end if
        case default
          if (sa == 0 .and. sb == 0) then; dep(i) = 0; else; dep(i) = 2; end if
        end select
      end select
    end do
    i = ex_kind
  end subroutine dependence_prog

  logical function tanh_root_sign(prog, sign_out) result(ok)
    type(sf_program), intent(in) :: prog
    real(real64), intent(out) :: sign_out
    integer, allocatable :: dep(:)
    integer :: out_reg, arg, inner
    ok = .false.; sign_out = 1.0_real64
    if (prog%nout /= 1) return
    out_reg = prog%out_reg(1)
    if (out_reg < 1 .or. out_reg > prog%nops) return
    if (prog%kind(out_reg) == OP_UN .and. prog%sub(out_reg) == UN_TANH) then
      sign_out = 1.0_real64; arg = prog%a(out_reg)
    else if (prog%kind(out_reg) == OP_UN .and. prog%sub(out_reg) == UN_NEG) then
      inner = prog%a(out_reg)
      if (inner < 1 .or. inner > prog%nops) return
      if (prog%kind(inner) /= OP_UN .or. prog%sub(inner) /= UN_TANH) return
      sign_out = -1.0_real64; arg = prog%a(inner)
    else
      return
    end if
    allocate(dep(prog%nops))
    call dependence_prog(prog, dep)
    if (arg >= 1 .and. arg <= prog%nops .and. dep(arg) == 1) ok = .true.
    deallocate(dep)
  end function tanh_root_sign

  subroutine tanh_values(prob, theta, w, has_w, dead, vals)
    type(sf_problem), intent(inout) :: prob
    real(real64), intent(in) :: theta(:), w(:)
    logical, intent(in) :: has_w
    logical, intent(in) :: dead(:)
    real(real64), intent(out) :: vals(:)
    real(real64), allocatable :: out(:)
    integer :: i
    allocate(out(prob%m))
    call prob_residual(prob, theta, out, vals(1))
    do i = 1, prob%m
      if (.not. dead(i)) then
        if (has_w) then
          vals(i) = (out(i) + prob%y_eff(i)) / w(i)
        else
          vals(i) = (out(i) + prob%y_eff(i))
        end if
      else
        vals(i) = out(i)
      end if
    end do
    deallocate(out)
  end subroutine tanh_values

  subroutine probe_point(seed, p, pt)
    integer(int64), intent(in) :: seed
    integer, intent(in) :: p
    real(real64), intent(out) :: pt(:)
    integer(int64) :: s
    integer :: i
    s = seed
    do i = 1, p
      s = ieor(s, ishft(s, 13))
      s = ieor(s, ishft(s, -7))
      s = ieor(s, ishft(s, 17))
      ! (s >> 11) as a logical shift is the top 53 bits, in [0, 2^53); the
      ! mask just makes that explicit. NB 2**53 as an integer literal would
      ! overflow default-integer arithmetic (it folds to a wrapped value),
      ! so the divisor must be written as a real: 2.0_real64**53 == 2^53.
      pt(i) = 2.0_real64 * &
        (real(iand(ishft(s, -11), int(z'001FFFFFFFFFFFFF', int64)), real64) / (2.0_real64**53)) - &
        1.0_real64
    end do
  end subroutine probe_point

  logical function cgls_solve(a, b, deadline, x) result(ok)
    real(real64), intent(in) :: a(:,:), b(:), deadline
    real(real64), intent(out) :: x(:)
    integer :: m, p, iter, maxit, ii, jj, kk2
    real(real64), allocatable :: r(:), s(:), dir(:), q(:), sn(:)
    real(real64) :: gamma, s0, qq, alpha, gn, beta, hj
    ok = .false.
    m = size(a, 1); p = size(a, 2)
    if (p == 0 .or. size(b) /= m) return
    allocate(r(m), s(p), dir(p), q(m), sn(p))
    x = 0.0_real64; r = b
    ! Column dots/dgemv by hand: matmul(transpose(a), r) materialised an
    ! m x p transpose temporary on every CGLS iteration.
    do jj = 1, p
      s(jj) = dot8(m, a(:, jj), r)
    end do
    gamma = dot_product(s, s)
    if (.not. is_finite(gamma)) then; deallocate(r, s, dir, q, sn); return; end if
    s0 = sqrt(gamma)
    dir = s
    maxit = min(4 * p, 200)
    do iter = 1, maxit
      if (est_expired(deadline)) then; deallocate(r, s, dir, q, sn); return; end if
      q = 0.0_real64
      do jj = 1, p
        hj = dir(jj)
        if (hj /= 0.0_real64) then
          do kk2 = 1, m
            q(kk2) = q(kk2) + hj * a(kk2, jj)
          end do
        end if
      end do
      qq = dot_product(q, q)
      if (qq == 0.0_real64) then; deallocate(r, s, dir, q, sn); return; end if
      alpha = gamma / qq
      if (.not. is_finite(alpha)) then; deallocate(r, s, dir, q, sn); return; end if
      x = x + alpha * dir
      r = r - alpha * q
      do jj = 1, p
        sn(jj) = dot8(m, a(:, jj), r)
      end do
      gn = dot_product(sn, sn)
      if (.not. is_finite(gn)) then; deallocate(r, s, dir, q, sn); return; end if
      if (sqrt(gn) <= 1.0e-12_real64 * s0) then
        ok = all([(is_finite(x(ii)), ii = 1, p)])
        deallocate(r, s, dir, q, sn); return
      end if
      beta = gn / gamma
      dir = sn + beta * dir
      s = sn
      gamma = gn
    end do
    deallocate(r, s, dir, q, sn)
  end function cgls_solve

  logical function tanh_candidate(prob, y, w, has_w, sign, deadline, cand) result(ok)
    type(sf_problem), intent(inout) :: prob
    real(real64), intent(in) :: y(:), w(:), sign, deadline
    logical, intent(in) :: has_w
    real(real64), intent(out) :: cand(:)
    integer :: m, p, i, j, probes, kk
    real(real64), allocatable :: dead_b(:), f0(:), z0(:), a(:,:), vals(:), pt(:), bvec(:), resid(:)
    logical, allocatable :: dead(:)
    real(real64) :: energy, slope, diff, norm, pred, zp
    ok = .false.
    m = prob%m; p = prob%p
    if (p < 16 .or. size(prob%model%nonlin) == 0 .or. size(y) /= m) return
    if (est_expired(deadline)) return
    if (has_w) then
      if (size(w) /= m) return
      do i = 1, m
        if (.not. is_finite(w(i))) return
      end do
    end if
    allocate(dead(m), f0(m), z0(m), vals(m))
    if (has_w) then; dead = (w == 0.0_real64); else; dead = .false.; end if
    block
      real(real64), allocatable :: zero(:)
      allocate(zero(p)); zero = 0.0_real64
      call tanh_values(prob, zero, w, has_w, dead, f0)
      deallocate(zero)
    end block
    do i = 1, m
      if (dead(i)) then; z0(i) = 0.0_real64
      else; z0(i) = atanh(max(-0.999_real64, min(0.999_real64, sign * f0(i)))); end if
    end do
    allocate(a(m, p))
    block
      real(real64), allocatable :: zero(:)
      allocate(zero(p)); zero = 0.0_real64
      call prob_jacobian(prob, zero, a)
      deallocate(zero)
    end block
    energy = 0.0_real64
    ! Per-row scale factor (in vals, reused later for probe values):
    ! fac(i) = 1/(w(i)*slope(i)), or 1/slope(i) unweighted, 0 on dead rows
    ! (which also zeroes the row). The old row-major loop divided every
    ! element by slope and walked a column-major matrix row by row
    ! (stride-m access): 45 us at p=64. Column-major order with one
    ! reciprocal per row is the same design to ~1 ulp per element.
    do i = 1, m
      if (dead(i)) then
        vals(i) = 0.0_real64
      else
        slope = sign * (1.0_real64 - f0(i) * f0(i))
        if (has_w) then
          vals(i) = 1.0_real64 / (w(i) * slope)
        else
          vals(i) = 1.0_real64 / slope
        end if
      end if
    end do
    do j = 1, p
      if (mod(j - 1, 16) == 0 .and. est_expired(deadline)) then
        deallocate(dead, f0, z0, vals, a); return
      end if
      do i = 1, m
        a(i, j) = a(i, j) * vals(i)
      end do
    end do
    ! Dead rows were zeroed outright before scaling (0 * inf would be NaN).
    if (any(dead)) then
      do i = 1, m
        if (dead(i)) a(i, :) = 0.0_real64
      end do
    end if
    ! Energy via per-column dot8 (the old in-loop serial accumulation was
    ! a latency chain over all m*p entries). Non-finite design entries
    ! surface here exactly as the old per-element check caught them:
    ! inf/nan entries make a column dot inf/nan, failing the gate below.
    do j = 1, p
      energy = energy + dot8(m, a(:, j), a(:, j))
    end do
    if (.not. (is_finite(energy) .and. energy > 0.0_real64)) then
      deallocate(dead, f0, z0, vals, a); return
    end if
    if (p >= 64) then; probes = 3; else; probes = 1; end if
    allocate(pt(p))
    do kk = 0, probes - 1
      if (est_expired(deadline)) then
        deallocate(dead, f0, z0, vals, a, pt); return
      end if
      call probe_point(int(z'0A0761D6478BD642F', int64) + int(kk, int64), p, pt)
      call tanh_values(prob, pt, w, has_w, dead, vals)
      ! pred accumulated column by column into f0 (dead since the design
      ! scaling): contiguous column access instead of strided row dots
      ! (10 us per probe at p=64). Sequential over j per row, as a plain
      ! dot product; differs from dot_product(a(i,:)) at rounding level.
      f0 = z0
      do j = 1, p
        do i = 1, m
          f0(i) = f0(i) + a(i, j) * pt(j)
        end do
      end do
      diff = 0.0_real64; norm = 0.0_real64
      do i = 1, m
        if (dead(i)) cycle
        pred = f0(i)
        zp = atanh(max(-0.999_real64, min(0.999_real64, sign * vals(i))))
        diff = diff + (zp - pred)**2
        norm = norm + zp**2
      end do
      if (.not. is_finite(diff) .or. sqrt(diff) / (1.0_real64 + sqrt(norm)) >= 1.0e-10_real64) then
        deallocate(dead, f0, z0, vals, a, pt); return
      end if
    end do
    deallocate(pt)
    allocate(bvec(m))
    do i = 1, m
      if (has_w) then
        if (dead(i)) then
          bvec(i) = 0.0_real64
        else
          bvec(i) = w(i) * (atanh(max(-0.999_real64, min(0.999_real64, sign * y(i)))) - z0(i))
        end if
        a(i, :) = a(i, :) * w(i)
      else
        bvec(i) = atanh(max(-0.999_real64, min(0.999_real64, sign * y(i)))) - z0(i)
      end if
    end do
    ok = cgls_solve(a, bvec, deadline, cand)
    if (.not. ok .and. .not. est_expired(deadline)) then
      allocate(resid(m))
      call linear_fit(a, bvec, resid, cand, ok)
      deallocate(resid)
    end if
    deallocate(dead, f0, z0, vals, a, bvec)
    if (ok) then
      do i = 1, size(cand)
        if (.not. is_finite(cand(i))) ok = .false.
      end do
    end if
  end function tanh_candidate

  subroutine tanh_try_start(prob, theta0, opts, has_gate, sign, y, w, has_w, deadline)
    type(sf_problem), intent(inout) :: prob
    real(real64), intent(inout) :: theta0(:)
    type(sf_opts), intent(in) :: opts
    logical, intent(in) :: has_gate, has_w
    real(real64), intent(in) :: sign, y(:), w(:), deadline
    real(real64), allocatable :: cand(:), buf(:)
    real(real64) :: sc, s0, lc, l0
    integer :: i, ii
    logical :: ok
    if (.not. has_gate) return
    allocate(cand(size(theta0)), buf(prob%m))
    ok = tanh_candidate(prob, y, w, has_w, sign, deadline, cand)
    if (.not. ok) then; deallocate(cand, buf); return; end if
    if (opts%has_lo .or. opts%has_hi) then
      do i = 1, size(theta0)
        if (opts%has_lo) cand(i) = max(cand(i), opts%lo(i))
        if (opts%has_hi) cand(i) = min(cand(i), opts%hi(i))
      end do
    end if
    call prob_residual(prob, cand, buf, sc)
    call prob_residual(prob, theta0, buf, s0)
    lc = prob_loss(prob, sc); l0 = prob_loss(prob, s0)
    if (all([(is_finite(cand(ii)), ii = 1, size(cand))]) .and. is_finite(lc) .and. lc < l0 .and. &
        lc <= 1.0e-6_real64 * l0) then
      theta0 = cand
    end if
    deallocate(cand, buf)
  end subroutine tanh_try_start

end module sf_estimators
