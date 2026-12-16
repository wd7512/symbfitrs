! Tracker (deadline, best-so-far, counters, history), the LM loop, variable
! projection, and solver routing. Mirrors tracker.rs / solvers / fit.rs.
module sf_solver
  use sf_model
  use sf_eval
  use sf_linalg
  use iso_fortran_env, only: real64, int64
  implicit none
  private

  type, public :: sf_opts
    real(real64) :: ftol = FTOL_CONST
    real(real64) :: xtol = XTOL_CONST
    real(real64) :: gtol = GTOL_CONST
    real(real64) :: tau = TAU_CONST
    real(real64) :: loss_floor = LOSS_FLOOR_CONST
    logical :: has_lo = .false.
    logical :: has_hi = .false.
    real(real64), allocatable :: lo(:), hi(:)
  end type sf_opts

  type, public :: sf_tracker
    integer(int64) :: t0_count = 0
    integer(int64) :: rate = 1000000000_int64
    integer(int64) :: deadline_ns = 0
    integer :: check_every = 0  ! 0 = unsized
    integer :: checks_to_skip = 0
    real(real64) :: inv_scale = 1.0_real64
    real(real64) :: best_loss = huge(1.0_real64)
    logical :: has_best = .false.
    real(real64), allocatable :: best_theta(:)
    real(real64), allocatable :: hist_t(:), hist_loss(:)
    integer :: hist_n = 0
    integer :: hist_cap = 0
    integer :: nfev = 0
    integer :: steps = 0
    integer :: n_nonfinite = 0
    logical :: record_history = .true.
    integer :: reason = RS_NONE
  end type sf_tracker

  integer, parameter, public :: MODE_FULL = 1, MODE_VARPRO = 2

  public :: tracker_init, tracker_free, tracker_size_check, tracker_sampled_check
  public :: tracker_check_now, tracker_record, tracker_elapsed_ms
  public :: opts_free, lm_solve, fit_with_opts, clock_count

contains

  subroutine clock_count(cnt, rate)
    integer(int64), intent(out) :: cnt, rate
    cnt = mono_now_ns()
    rate = 1000000000_int64
  end subroutine clock_count

  integer(int64) function elapsed_ns(tr) result(ns)
    type(sf_tracker), intent(in) :: tr
    integer(int64) :: cnt, rate, diff
    call clock_count(cnt, rate)
    diff = cnt - tr%t0_count
    ns = (diff / rate) * 1000000000_int64 + ((diff - (diff / rate) * rate) * 1000000000_int64) / rate
  end function elapsed_ns

  real(real64) function tracker_elapsed_ms(tr) result(ms)
    type(sf_tracker), intent(in) :: tr
    ms = real(elapsed_ns(tr), real64) / 1.0e6_real64
  end function tracker_elapsed_ms

  integer(int64) function deadline_ns_from_ms(ms) result(ns)
    real(real64), intent(in) :: ms
    real(real64) :: prod
    if (.not. (ms == ms) .or. ms <= 0.0_real64) then
      ns = 0; return
    end if
    prod = ms * 1.0e6_real64
    if (.not. is_finite(prod) .or. prod >= 1.8446744073709552e19_real64) then
      ns = huge(1_int64); return
    end if
    ns = int(prod, int64)
  end function deadline_ns_from_ms

  subroutine tracker_init(tr, deadline_ms, inv_scale)
    type(sf_tracker), intent(inout) :: tr
    real(real64), intent(in) :: deadline_ms, inv_scale
    integer(int64) :: cnt
    call clock_count(tr%t0_count, tr%rate)
    cnt = tr%t0_count
    tr%deadline_ns = deadline_ns_from_ms(deadline_ms)
    tr%check_every = 0; tr%checks_to_skip = 0
    tr%inv_scale = inv_scale
    tr%best_loss = huge(1.0_real64); tr%has_best = .false.
    if (allocated(tr%best_theta)) deallocate(tr%best_theta)
    if (allocated(tr%hist_t)) deallocate(tr%hist_t)
    if (allocated(tr%hist_loss)) deallocate(tr%hist_loss)
    tr%hist_n = 0; tr%hist_cap = 0
    tr%nfev = 0; tr%steps = 0; tr%n_nonfinite = 0
    tr%record_history = .true.; tr%reason = RS_NONE
  end subroutine tracker_init

  subroutine tracker_free(tr)
    type(sf_tracker), intent(inout) :: tr
    if (allocated(tr%best_theta)) deallocate(tr%best_theta)
    if (allocated(tr%hist_t)) deallocate(tr%hist_t)
    if (allocated(tr%hist_loss)) deallocate(tr%hist_loss)
  end subroutine tracker_free

  subroutine tracker_size_check(tr, m, p)
    type(sf_tracker), intent(inout) :: tr
    integer, intent(in) :: m, p
    integer :: w
    if (tr%check_every /= 0) return
    w = m * p
    if (w <= 128) then; tr%check_every = 8
    else if (w <= 512) then; tr%check_every = 4
    else if (w <= 2048) then; tr%check_every = 2
    else; tr%check_every = 1
    end if
    tr%checks_to_skip = 0
  end subroutine tracker_size_check

  subroutine tracker_check_now(tr, hit)
    type(sf_tracker), intent(in) :: tr
    logical, intent(out) :: hit
    hit = elapsed_ns(tr) >= tr%deadline_ns
  end subroutine tracker_check_now

  subroutine tracker_sampled_check(tr, hit)
    type(sf_tracker), intent(inout) :: tr
    logical, intent(out) :: hit
    integer :: every
    hit = .false.
    if (tr%checks_to_skip > 0) then
      tr%checks_to_skip = tr%checks_to_skip - 1
      return
    end if
    call tracker_check_now(tr, hit)
    if (hit) return
    every = tr%check_every
    if (every <= 0) every = 1
    tr%checks_to_skip = every - 1
  end subroutine tracker_sampled_check

  subroutine hist_append(tr, tms, loss)
    type(sf_tracker), intent(inout) :: tr
    real(real64), intent(in) :: tms, loss
    real(real64), allocatable :: nt(:), nl(:)
    if (tr%hist_n >= tr%hist_cap) then
      tr%hist_cap = max(16, 2 * tr%hist_cap)
      allocate(nt(tr%hist_cap), nl(tr%hist_cap))
      if (allocated(tr%hist_t)) then
        nt(1:tr%hist_n) = tr%hist_t(1:tr%hist_n)
        nl(1:tr%hist_n) = tr%hist_loss(1:tr%hist_n)
        deallocate(tr%hist_t, tr%hist_loss)
      end if
      call move_alloc(nt, tr%hist_t); call move_alloc(nl, tr%hist_loss)
    end if
    tr%hist_n = tr%hist_n + 1
    tr%hist_t(tr%hist_n) = tms
    tr%hist_loss(tr%hist_n) = loss
  end subroutine hist_append

  real(real64) function tracker_record(tr, theta, sse) result(loss)
    type(sf_tracker), intent(inout) :: tr
    real(real64), intent(in) :: theta(:), sse
    integer :: i
    loss = sse * tr%inv_scale
    if (.not. is_finite(loss)) then
      tr%n_nonfinite = tr%n_nonfinite + 1
      return
    end if
    if (loss < tr%best_loss) then
      if (tr%record_history) call hist_append(tr, tracker_elapsed_ms(tr), loss)
      tr%best_loss = loss
      if (.not. tr%has_best .or. .not. allocated(tr%best_theta)) then
        allocate(tr%best_theta(size(theta)))
        tr%has_best = .true.
      end if
      if (size(tr%best_theta) /= size(theta)) then
        deallocate(tr%best_theta)
        allocate(tr%best_theta(size(theta)))
      end if
      do i = 1, size(theta)
        tr%best_theta(i) = theta(i)
      end do
    end if
  end function tracker_record

  subroutine opts_free(o)
    type(sf_opts), intent(inout) :: o
    if (allocated(o%lo)) deallocate(o%lo)
    if (allocated(o%hi)) deallocate(o%hi)
    o%has_lo = .false.; o%has_hi = .false.
  end subroutine opts_free

  subroutine lm_solve(prob, tr, mode, x0, o, status, reason, msg, zero_rank)
    type(sf_problem), intent(inout) :: prob
    type(sf_tracker), intent(inout) :: tr
    integer, intent(in) :: mode
    real(real64), intent(in) :: x0(:)
    type(sf_opts), intent(in) :: o
    integer, intent(out) :: status, reason
    character(len=*), intent(out) :: msg
    logical, intent(out) :: zero_rank
    integer :: n, m, p, k
    integer, pointer :: nl(:)
    real(real64), allocatable, target :: x(:), r(:), js(:,:), d(:), cnorm(:), grad(:)
    real(real64), allocatable :: step(:), xt(:), rt(:), delta(:)
    real(real64) :: sse, sse_t, floor_sse, pred, rho, cosine, xs_norm
    real(real64) :: lambda, growth, scale
    logical :: progressed, bounded, hit, ok, clipped, small_f
    logical, allocatable :: lo_arr(:)
    type(sf_lmfac) :: fac
    integer :: free_list(1024)
    integer :: nfree
    ! VarPro state
    real(real64), allocatable :: theta_full(:), phi(:,:), alpha_cur(:), alpha_trial(:)
    ! Reusable per-trial / per-Jacobian scratch (jac_cb and the clipped
    ! branch used to allocate these on every call)
    real(real64), allocatable :: xtd_buf(:,:), bmat_buf(:,:), utd_buf(:,:), jd(:), sub_buf(:)
    type(sf_projection) :: proj_cur, proj_trial
    logical :: has_cur, has_trial
    integer :: i, j

    msg = ''
    reason = RS_NONE
    status = ST_FAILURE
    zero_rank = .false.
    nl => prob%model%nonlin
    p = prob%p; m = prob%m; k = size(prob%model%linear)
    if (mode == MODE_VARPRO) then; n = size(nl); else; n = p; end if
    bounded = o%has_lo .or. o%has_hi
    allocate(x(n), r(m), js(m, n), d(n), cnorm(n), grad(n), step(n), xt(n), rt(m), delta(n))
    ! r/js/step/xt/rt/delta are fully overwritten by resid_cb/jac_cb before
    ! any read; only d needs its zero start (scale_cosine keeps a running
    ! maximum in it). The old bulk zeroing touched O(m*n) per solve.
    x = x0; d = 0.0_real64
    allocate(theta_full(p), phi(m, max(1, k)))
    allocate(xtd_buf(max(1, k), max(1, n)), bmat_buf(max(1, k), max(1, n)), &
      utd_buf(max(1, k), max(1, n)), jd(m), sub_buf(max(1, n)))
    if (k > 0) then
      allocate(alpha_cur(k), alpha_trial(k))
    else
      allocate(alpha_cur(1), alpha_trial(1))
    end if
    has_cur = .false.; has_trial = .false.

    call resid_cb(x, r, sse, hit)
    if (hit) then
      status = ST_DEADLINE
      go to 900
    end if
    if (.not. is_finite(sse)) then
      status = ST_FAILURE; msg = 'non-finite initial residual'
      go to 900
    end if
    call accept_cb()
    if (tr%inv_scale /= 0.0_real64) then
      floor_sse = o%loss_floor / tr%inv_scale
    else
      floor_sse = huge(1.0_real64)
    end if
    lambda = -1.0_real64; growth = 2.0_real64
    progressed = .false.
    outer: do while (.true.)
      if (sse <= floor_sse) then
        status = ST_CONVERGED; reason = RS_EXACT; tr%reason = RS_EXACT
        exit outer
      end if
      call jac_cb(x, js, ok, hit)
      if (hit) then; status = ST_DEADLINE; exit outer; end if
      if (.not. ok) then
        call nonfinite_abort(progressed, status, msg); exit outer
      end if
      call scale_cosine(js, d, r, sse, cnorm, grad, cosine, ok)
      if (.not. ok) then
        call nonfinite_abort(progressed, status, msg); exit outer
      end if
      nfree = n
      if (bounded) then
        call free_cosine(x, js, r, grad, o, free_list, nfree, cosine)
      end if
      if (cosine <= o%gtol) then
        status = ST_CONVERGED; reason = RS_GTOL; tr%reason = RS_GTOL
        exit outer
      end if
      ! factorise selected columns
      block
        real(real64), allocatable, target :: jsr(:,:)
        real(real64), pointer :: jmat(:,:)
        logical :: use_grad
        integer :: sel_n
        if (bounded .and. nfree < n) then
          sel_n = nfree
          allocate(jsr(m, sel_n))
          do j = 1, sel_n
            jsr(:, j) = js(:, free_list(j) + 1)
          end do
          jmat => jsr
          use_grad = .false.
        else
          sel_n = n
          jmat => js
          use_grad = .true.
        end if
        ! lmfac_new / lmfac_step only read the Jacobian, so the common
        ! all-columns case factors js in place instead of copying m*n
        call lmfac_new(jmat, r, grad, use_grad, scale, fac)
        if (fac%kind == 0) then
          status = ST_FAILURE; msg = 'factorisation failed'
          if (allocated(jsr)) deallocate(jsr)
          exit outer
        end if
        ! Rust: x.component_mul(&d).norm(); dot8 keeps this on the same
        ! summation kernel as the SSE/gradient dots it is compared against
        delta = x * d
        xs_norm = sqrt(dot8(n, delta, delta))
        if (lambda < 0.0_real64) lambda = o%tau * scale * scale
        inner: do while (.true.)
          if (bounded .and. nfree < n) then
            block
              integer :: jj
              pred = lmfac_step(fac, jmat, lambda, sub_buf(1:sel_n))
              step = 0.0_real64
              do jj = 1, sel_n
                step(free_list(jj) + 1) = sub_buf(jj)
              end do
            end block
          else
            pred = lmfac_step(fac, jmat, lambda, step)
          end if
          if (sqrt(dot8(n, step, step)) <= o%xtol * (o%xtol + xs_norm)) then
            status = ST_CONVERGED; reason = RS_XTOL; tr%reason = RS_XTOL
            if (allocated(jsr)) deallocate(jsr)
            exit outer
          end if
          xt = x + step / d
          clipped = .false.
          if (bounded) then
            do j = 1, nfree
              i = free_list(j) + 1
              block
                real(real64) :: lo, hi, v
                lo = -huge(1.0_real64); hi = huge(1.0_real64)
                if (o%has_lo) lo = o%lo(i)
                if (o%has_hi) hi = o%hi(i)
                v = min(max(xt(i), lo), hi)
                if (v /= xt(i)) clipped = .true.
                xt(i) = v
              end block
            end do
          end if
          if (clipped) then
            delta = xt - x
            step = delta * d
            jd = matmul(js, step)
            pred = -2.0_real64 * dot_product(r, jd) - dot_product(jd, jd)
          end if
          call resid_cb(xt, rt, sse_t, hit)
          if (hit) then
            status = ST_DEADLINE
            if (allocated(jsr)) deallocate(jsr)
            exit outer
          end if
          if (is_finite(sse_t) .and. sse_t < sse) then
            if (clipped .and. pred <= 0.0_real64) then
              rho = 0.0_real64
            else if (pred == 0.0_real64) then
              rho = huge(1.0_real64)
            else
              rho = (sse - sse_t) / pred
            end if
            block
              real(real64) :: t, cube
              t = 2.0_real64 * rho - 1.0_real64
              cube = t * t * t
              lambda = lambda * max(1.0_real64 / 3.0_real64, 1.0_real64 - cube)
              growth = 2.0_real64
            end block
            exit inner
          end if
          lambda = lambda * growth
          growth = growth * 2.0_real64
          if (.not. is_finite(lambda) .or. lambda > LAMBDA_CEIL_CONST * scale * scale) then
            status = ST_STALLED; reason = RS_NONE
            if (allocated(jsr)) deallocate(jsr)
            exit outer
          end if
        end do inner
        call lmfac_free(fac)
        if (allocated(jsr)) deallocate(jsr)
      end block
      small_f = (sse - sse_t <= o%ftol * sse) .and. (pred <= o%ftol * sse)
      x = xt; r = rt; sse = sse_t
      call accept_cb()
      tr%steps = tr%steps + 1
      progressed = .true.
      if (small_f) then
        status = ST_CONVERGED; reason = RS_FTOL; tr%reason = RS_FTOL
        exit outer
      end if
    end do outer

    if (mode == MODE_VARPRO) then
      if (has_cur .and. proj_cur%kind == 2) then
        zero_rank = .not. allocated(proj_cur%keep) .or. size(proj_cur%keep) == 0
        if (allocated(proj_cur%keep)) zero_rank = size(proj_cur%keep) == 0
      end if
    end if

900 continue
    call proj_free(proj_cur)
    call proj_free(proj_trial)
    call lmfac_dispose(fac)
    deallocate(x, r, js, d, cnorm, grad, step, xt, rt, delta)
    deallocate(theta_full, phi, xtd_buf, bmat_buf, utd_buf, jd, sub_buf)
    if (allocated(alpha_cur)) deallocate(alpha_cur)
    if (allocated(alpha_trial)) deallocate(alpha_trial)
    if (allocated(lo_arr)) deallocate(lo_arr)

  contains

    subroutine nonfinite_abort(prog_flag, st, ms)
      logical, intent(in) :: prog_flag
      integer, intent(out) :: st
      character(len=*), intent(out) :: ms
      tr%n_nonfinite = tr%n_nonfinite + 1
      if (prog_flag) then
        st = ST_STALLED; ms = ''
      else
        st = ST_FAILURE; ms = 'non-finite Jacobian'
      end if
    end subroutine nonfinite_abort

    subroutine resid_cb(xv, rv, ssev, hitv)
      real(real64), intent(in) :: xv(:)
      real(real64), intent(inout) :: rv(:)
      real(real64), intent(out) :: ssev
      logical, intent(out) :: hitv
      integer :: ii, jj
      logical :: okp
      real(real64) :: dummy_loss
      ssev = 0.0_real64; hitv = .false.
      if (mode == MODE_FULL) then
        call tracker_sampled_check(tr, hitv)
        if (hitv) return
        tr%nfev = tr%nfev + 1
        call prob_residual(prob, xv, rv, ssev)
        dummy_loss = tracker_record(tr, xv, ssev)
      else
        call tracker_sampled_check(tr, hitv)
        if (hitv) return
        do ii = 1, size(nl)
          theta_full(nl(ii) + 1) = xv(ii)
        end do
        do ii = 1, k
          theta_full(prob%model%linear(ii) + 1) = 0.0_real64
        end do
        call prob_sep_target(prob, theta_full, rv, phi)
        call proj_free(proj_trial)
        ! projected_fit only reads b, so rv itself is the target buffer
        call projected_fit(phi, rv, alpha_trial, proj_trial, okp)
        if (.not. okp) then
          has_trial = .false.
          rv = huge(1.0_real64)
          ssev = huge(1.0_real64)
          ! use inf via 1/0 style: huge is finite; force inf:
          ssev = inf_value()
          rv = ssev
        else
          has_trial = .true.
          rv = -rv
          do ii = 1, k
            rv = rv + alpha_trial(ii) * phi(:, ii)
          end do
          ssev = dot8(m, rv, rv)
          do ii = 1, k
            theta_full(prob%model%linear(ii) + 1) = alpha_trial(ii)
          end do
        end if
        tr%nfev = tr%nfev + 1
        if (has_trial) then
          jj = 0
          dummy_loss = tracker_record(tr, theta_full, ssev)
        else
          tr%n_nonfinite = tr%n_nonfinite + 1
          ssev = inf_value()
        end if
      end if
    end subroutine resid_cb

    subroutine accept_cb()
      if (mode /= MODE_VARPRO) return
      if (has_trial) then
        ! move the trial projection into proj_cur component-wise instead of
        ! derived-type assignment, which deep-copied every factor array
        call proj_free(proj_cur)
        proj_cur%kind = proj_trial%kind
        if (allocated(proj_trial%L)) call move_alloc(proj_trial%L, proj_cur%L)
        if (allocated(proj_trial%keep)) call move_alloc(proj_trial%keep, proj_cur%keep)
        proj_cur%fac%ok = proj_trial%fac%ok
        proj_cur%fac%m = proj_trial%fac%m
        proj_cur%fac%n = proj_trial%fac%n
        proj_cur%fac%r = proj_trial%fac%r
        if (allocated(proj_trial%fac%s)) call move_alloc(proj_trial%fac%s, proj_cur%fac%s)
        if (allocated(proj_trial%fac%v)) call move_alloc(proj_trial%fac%v, proj_cur%fac%v)
        if (allocated(proj_trial%fac%g)) call move_alloc(proj_trial%fac%g, proj_cur%fac%g)
        if (allocated(proj_trial%fac%u)) call move_alloc(proj_trial%fac%u, proj_cur%fac%u)
        proj_cur%fac%has_u = proj_trial%fac%has_u
        proj_cur%fac%smax = proj_trial%fac%smax
        proj_cur%fac%tol = proj_trial%fac%tol
        proj_cur%fac%has_qr = proj_trial%fac%has_qr
        if (allocated(proj_trial%fac%qr_a)) call move_alloc(proj_trial%fac%qr_a, proj_cur%fac%qr_a)
        if (allocated(proj_trial%fac%qr_tau)) call move_alloc(proj_trial%fac%qr_tau, proj_cur%fac%qr_tau)
        if (allocated(proj_trial%fac%qr_ur)) call move_alloc(proj_trial%fac%qr_ur, proj_cur%fac%qr_ur)
        proj_trial%fac%ok = .false.; proj_trial%fac%has_u = .false.; proj_trial%fac%has_qr = .false.
        alpha_cur = alpha_trial
        has_cur = .true.
        has_trial = .false.
      end if
    end subroutine accept_cb

    subroutine jac_cb(xv, jac, okv, hitv)
      real(real64), intent(in) :: xv(:)
      real(real64), intent(inout) :: jac(:,:)
      logical, intent(out) :: okv, hitv
      integer :: ii, jj, nn2
      okv = .true.; hitv = .false.
      call tracker_sampled_check(tr, hitv)
      if (hitv) return
      if (mode == MODE_FULL) then
        call prob_jacobian(prob, xv, jac)
        return
      end if
      if (.not. has_cur) then; okv = .false.; return; end if
      do ii = 1, size(nl)
        theta_full(nl(ii) + 1) = xv(ii)
      end do
      do ii = 1, k
        theta_full(prob%model%linear(ii) + 1) = alpha_cur(ii)
      end do
      ! projected Jacobian is built in place in jac: the cross-products
      ! below only read the raw D columns before subtracting, so the old
      ! separate dnl buffer + full copy into jac is unnecessary
      call prob_jacobian_nonlin(prob, theta_full, jac)
      nn2 = size(nl)
      if (proj_cur%kind == 1) then
        block
          integer :: ii2, jj2, kk2
          ! bmat = Phi^T D (phi still holds the accepted trial's Phi here);
          ! both products are DGEMMs on (m, k) buffers, replacing per-entry
          ! dot8 loops (same values to rounding)
          call dgemm('T', 'N', k, nn2, m, 1.0_real64, phi, m, jac, m, 0.0_real64, &
            bmat_buf, size(bmat_buf, 1))
          call cho_solve_mat(proj_cur%L, bmat_buf(1:k, 1:nn2), xtd_buf(1:k, 1:nn2))
          call dgemm('N', 'N', m, nn2, k, -1.0_real64, phi, m, xtd_buf, size(xtd_buf, 1), &
            1.0_real64, jac, m)
        end block
      else if (proj_cur%kind == 2) then
        ! Form U only now (deferred from the trial that produced it).
        ! U = Q*[Ur;0]: applying the reflectors to the padded Ur with
        ! dormqr is far cheaper than forming thin Q (dorgqr) + DGEMM.
        ! Only the kept columns are ever read below, and keep is a leading
        ! prefix whenever its last entry is size-1 (singular values are
        ! descending), so when that holds we form just those columns:
        ! dormqr with N=nk instead of N=nn3 (e.g. nk~12 of 50 for the
        ! exp_mixture Phi, whose spectrum decays ~10x per index; this
        ! also enables the dormqr path at nn3<40, where the prefix
        ! truncation makes it cheaper than dorgqr+DGEMM). Columns beyond
        ! nk stay zero and are unread on the prefix branch below; the
        ! columns that are formed differ from the full-N call at most by
        ! GEMM blocking at rounding level.
        if (.not. proj_cur%fac%has_u) then
          block
            integer :: nn3, mm3, lw, inf3, ncol3, nk3
            real(real64), allocatable :: wk(:)
            mm3 = proj_cur%fac%m; nn3 = proj_cur%fac%n
            ncol3 = nn3
            if (allocated(proj_cur%keep)) then
              nk3 = size(proj_cur%keep)
              if (nk3 > 0 .and. nk3 < nn3 .and. proj_cur%keep(nk3) == nk3 - 1) ncol3 = nk3
            end if
            if (proj_cur%fac%has_qr .and. ncol3 < nn3 .and. nn3 >= 24 .and. nn3 < 40) then
              ! Hand WY-blocked reflector apply (factor_form_u_blocked):
              ! DORMQR takes its unblocked path below its block size and
              ! measured ~2x slower than the blocked apply at (256,32)
              ! (19us vs 37us); at nn3=50 DORMQR wins (31us vs 43us) and
              ! at nn3=16 they tie, hence the 24 <= nn3 < 40 gate.
              call factor_form_u_blocked(proj_cur%fac, ncol3)
            else if (proj_cur%fac%has_qr .and. (nn3 >= 40 .or. ncol3 < nn3)) then
              allocate(proj_cur%fac%u(mm3, nn3))
              proj_cur%fac%u = 0.0_real64
              proj_cur%fac%u(1:nn3, 1:ncol3) = proj_cur%fac%qr_ur(:, 1:ncol3)
              allocate(wk(1)); lw = -1
              call dormqr('L', 'N', mm3, ncol3, nn3, proj_cur%fac%qr_a, mm3, &
                proj_cur%fac%qr_tau, proj_cur%fac%u, mm3, wk, lw, inf3)
              lw = int(wk(1)) + 1; deallocate(wk); allocate(wk(lw))
              call dormqr('L', 'N', mm3, ncol3, nn3, proj_cur%fac%qr_a, mm3, &
                proj_cur%fac%qr_tau, proj_cur%fac%u, mm3, wk, lw, inf3)
              deallocate(wk)
              if (inf3 == 0) then
                proj_cur%fac%has_u = .true.
              else
                deallocate(proj_cur%fac%u)
                call factor_form_u(proj_cur%fac)
              end if
            else
              call factor_form_u(proj_cur%fac)
            end if
          end block
        end if
        if (.not. proj_cur%fac%has_u) then; okv = .false.; return; end if
        block
          integer :: nk, kk2, ii2, jj2
          nk = size(proj_cur%keep)
          if (nk > 0) then
            if (proj_cur%keep(nk) == nk - 1) then
              ! keep is the leading prefix (singular values are descending)
              call dgemm('T', 'N', nk, nn2, m, 1.0_real64, proj_cur%fac%u, m, jac, m, &
                0.0_real64, utd_buf, size(utd_buf, 1))
              call dgemm('N', 'N', m, nn2, nk, -1.0_real64, proj_cur%fac%u, m, utd_buf, &
                size(utd_buf, 1), 1.0_real64, jac, m)
            else
              do jj2 = 1, nn2
                do ii2 = 1, nk
                  utd_buf(ii2, jj2) = dot8(m, proj_cur%fac%u(:, proj_cur%keep(ii2) + 1), jac(:, jj2))
                end do
              end do
              do jj2 = 1, nn2
                do kk2 = 1, nk
                  jac(:, jj2) = jac(:, jj2) - utd_buf(kk2, jj2) * &
                    proj_cur%fac%u(:, proj_cur%keep(kk2) + 1)
                end do
              end do
            end if
          end if
          jj = 0
        end block
      else
        okv = .false.
      end if
    end subroutine jac_cb

    subroutine scale_cosine(jsv, dv, rv, ssev, cnv, grv, cosv, okv)
      real(real64), intent(inout) :: jsv(:,:), dv(:)
      real(real64), intent(in) :: rv(:), ssev
      real(real64), intent(out) :: cnv(:), grv(:), cosv
      logical, intent(out) :: okv
      integer :: jj, nn3, mm3, ii
      real(real64) :: norm, big, rn, v
      okv = .true.; cosv = 0.0_real64
      nn3 = size(jsv, 2); mm3 = size(jsv, 1)
      do jj = 1, nn3
        norm = sqrt(dot8(mm3, jsv(:, jj), jsv(:, jj)))
        if (.not. is_finite(norm)) then
          big = maxval(abs(jsv(:, jj)))
          if (any(.not. [(is_finite(jsv(ii, jj)), ii = 1, mm3)])) then
            okv = .false.; return
          end if
          if (big == 0.0_real64) then; okv = .false.; return; end if
          norm = big * sqrt(sum((jsv(:, jj) / big)**2))
        end if
        if (norm > 0.0_real64) then
          if (norm > dv(jj)) dv(jj) = norm
        else
          if (1.0_real64 > dv(jj)) dv(jj) = 1.0_real64
        end if
        jsv(:, jj) = jsv(:, jj) / dv(jj)
        if (norm > 0.0_real64) then; cnv(jj) = norm / dv(jj)
        else; cnv(jj) = 0.0_real64; end if
        ! gradient dot on the just-scaled column (still cache-hot);
        ! same dot8, same values as the separate second pass this replaces
        grv(jj) = dot8(mm3, jsv(:, jj), rv)
      end do
      rn = sqrt(ssev)
      do jj = 1, nn3
        if (cnv(jj) > 0.0_real64) then
          v = abs(grv(jj)) / (cnv(jj) * rn)
          if (v > cosv) cosv = v
        end if
      end do
    end subroutine scale_cosine

    subroutine free_cosine(xv, jsv, rv, grv, ov, freev, nfreev, cosv)
      real(real64), intent(in) :: xv(:), jsv(:,:), rv(:), grv(:)
      type(sf_opts), intent(in) :: ov
      integer, intent(out) :: freev(:), nfreev
      real(real64), intent(out) :: cosv
      integer :: jj, nn4
      real(real64) :: rn, lo, hi, cn, v
      ! grv is scale_cosine's gradient on the same scaled js: identical
      ! dots, so reuse instead of recomputing (and allocating) them here
      nn4 = size(xv)
      ! Rust: r.norm() in free_and_cosine; dot8 keeps rn^2 on the same kernel
      ! (and value) as the SSE the cosine is tested against
      rn = sqrt(dot8(size(rv), rv, rv))
      nfreev = 0; cosv = 0.0_real64
      do jj = 1, nn4
        lo = -huge(1.0_real64); hi = huge(1.0_real64)
        if (ov%has_lo) lo = ov%lo(jj)
        if (ov%has_hi) hi = ov%hi(jj)
        if ((xv(jj) <= lo .and. grv(jj) > 0.0_real64) .or. &
            (xv(jj) >= hi .and. grv(jj) < 0.0_real64)) cycle
        nfreev = nfreev + 1; freev(nfreev) = jj - 1
        cn = sqrt(dot8(size(rv), jsv(:, jj), jsv(:, jj)))
        if (cn > 0.0_real64 .and. rn > 0.0_real64) then
          v = abs(grv(jj)) / (cn * rn)
          if (v > cosv) cosv = v
        end if
      end do
    end subroutine free_cosine

  end subroutine lm_solve

  subroutine solve_linear(prob, tr, status, reason, msg)
    type(sf_problem), intent(inout) :: prob
    type(sf_tracker), intent(inout) :: tr
    integer, intent(out) :: status, reason
    character(len=*), intent(out) :: msg
    integer :: m, k, i
    real(real64), allocatable :: theta0(:), target(:), phi(:,:), residual(:), alpha(:), theta(:)
    logical :: hit, ok
    real(real64) :: sse, dummy_loss
    msg = ''; reason = RS_NONE; status = ST_FAILURE
    call tracker_sampled_check(tr, hit)
    if (hit) then; status = ST_DEADLINE; return; end if
    tr%nfev = tr%nfev + 1
    m = prob%m; k = size(prob%model%linear)
    allocate(theta0(prob%p), target(m), phi(m, k), residual(m), alpha(k), theta(prob%p))
    theta0 = 0.0_real64; theta = 0.0_real64
    call prob_sep_target(prob, theta0, target, phi)
    call linear_fit(phi, target, residual, alpha, ok)
    if (.not. ok) then
      tr%n_nonfinite = tr%n_nonfinite + 1
      status = ST_FAILURE; msg = 'non-finite linear solve'
      deallocate(theta0, target, phi, residual, alpha, theta); return
    end if
    do i = 1, k
      theta(prob%model%linear(i) + 1) = alpha(i)
    end do
    sse = dot_product(residual, residual)
    dummy_loss = tracker_record(tr, theta, sse)
    if (is_finite(sse)) then
      status = ST_CONVERGED; reason = RS_LINEAR; tr%reason = RS_LINEAR
    else
      status = ST_FAILURE; msg = 'non-finite linear solve'
    end if
    deallocate(theta0, target, phi, residual, alpha, theta)
  end subroutine solve_linear

  subroutine fit_with_opts(prob, theta0, tr, o, status, reason, msg)
    type(sf_problem), intent(inout) :: prob
    type(sf_tracker), intent(inout) :: tr
    real(real64), intent(in) :: theta0(:)
    type(sf_opts), intent(in) :: o
    integer, intent(out) :: status, reason
    character(len=*), intent(out) :: msg
    integer, pointer :: nl(:)
    logical :: lin_bounded, zr
    integer :: i, k
    real(real64), allocatable :: beta0(:)
    type(sf_opts) :: vp_opts
    msg = ''; reason = RS_NONE; status = ST_FAILURE
    call tracker_size_check(tr, prob%m, prob%p)
    lin_bounded = .false.
    do i = 1, size(prob%model%linear)
      k = prob%model%linear(i) + 1
      ! ±Inf (from the Python bounds lists) and the ±huge sentinel for an
      ! absent side both mean "unbounded" here; Rust tests != ±INFINITY.
      if (o%has_lo .and. o%lo(k) /= -huge(1.0_real64) .and. &
          o%lo(k) /= -inf_value()) lin_bounded = .true.
      if (o%has_hi .and. o%hi(k) /= huge(1.0_real64) .and. &
          o%hi(k) /= inf_value()) lin_bounded = .true.
    end do
    if (size(prob%model%linear) == 0 .or. .not. prob%model%has_sep .or. lin_bounded) then
      call lm_solve(prob, tr, MODE_FULL, theta0, o, status, reason, msg, zr)
      return
    end if
    nl => prob%model%nonlin
    if (size(nl) == 0) then
      call solve_linear(prob, tr, status, reason, msg)
      return
    end if
    vp_opts = o
    ! subset bounds to nonlinear indices (allocatables reassigned)
    if (o%has_lo) then
      if (allocated(vp_opts%lo)) deallocate(vp_opts%lo)
      allocate(vp_opts%lo(size(nl)))
      do i = 1, size(nl)
        vp_opts%lo(i) = o%lo(nl(i) + 1)
      end do
    end if
    if (o%has_hi) then
      if (allocated(vp_opts%hi)) deallocate(vp_opts%hi)
      allocate(vp_opts%hi(size(nl)))
      do i = 1, size(nl)
        vp_opts%hi(i) = o%hi(nl(i) + 1)
      end do
    end if
    allocate(beta0(size(nl)))
    do i = 1, size(nl)
      beta0(i) = theta0(nl(i) + 1)
    end do
    call lm_solve(prob, tr, MODE_VARPRO, beta0, vp_opts, status, reason, msg, zr)
    deallocate(beta0)
    call opts_free(vp_opts)
    if ((status == ST_CONVERGED .or. status == ST_STALLED) .and. zr) then
      call lm_solve(prob, tr, MODE_FULL, theta0, o, status, reason, msg, zr)
    end if
  end subroutine fit_with_opts

end module sf_solver
