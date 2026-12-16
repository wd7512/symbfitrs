! Compile orchestration and the single-fit driver (fit_one), evaluate.
module sf_driver
  use sf_model
  use sf_graph
  use sf_eval
  use sf_linalg
  use sf_solver
  use sf_estimators
  use iso_fortran_env, only: real64, int64
  implicit none
  private

  public :: compile_model, model_free, fit_one, evaluate_arrays
  public :: nan_value

contains

  real(real64) function nan_value() result(v)
    integer(int64) :: bits
    bits = int(z'7FF8000000000000', int64)
    v = transfer(bits, v)
  end function nan_value

  subroutine model_free(model)
    type(sf_model_state), pointer, intent(inout) :: model
    if (.not. associated(model)) return
    call program_free(model%prog_f)
    call program_free(model%prog_fj)
    call program_free(model%prog_fj_nonlin)
    call program_free(model%prog_sep)
    if (allocated(model%params)) deallocate(model%params)
    if (allocated(model%variables)) deallocate(model%variables)
    if (allocated(model%linear)) deallocate(model%linear)
    if (allocated(model%nonlin)) deallocate(model%nonlin)
    if (allocated(model%spectral%slots)) deallocate(model%spectral%slots)
    if (allocated(model%hist_t)) deallocate(model%hist_t)
    if (allocated(model%hist_loss)) deallocate(model%hist_loss)
    deallocate(model)
  end subroutine model_free

  subroutine compile_model(expr, vars128, nvars, has_params, params128, nparams_in, model, err, ok)
    character(len=*), intent(in) :: expr
    integer, intent(in) :: nvars, nparams_in
    character(len=128), intent(in) :: vars128(*), params128(*)
    logical, intent(in) :: has_params
    type(sf_model_state), pointer, intent(out) :: model
    character(len=*), intent(out) :: err
    logical, intent(out) :: ok
    type(sf_graph_t), target :: g
    type(sf_parser) :: parser
    integer, allocatable :: grads(:), outs(:), mkeys(:), mvals(:), linall(:), nouts(:)
    integer :: f, i, j, n, nlin, nmemo, c_id, cnt, kk
    logical :: lexok
    logical, allocatable :: zero(:), islin(:)
    ok = .false.
    err = ''
    nullify(model)
    if (has_params) then
      do i = 1, nparams_in
        do j = 1, nvars
          if (trim(params128(i)) == trim(vars128(j))) then
            err = "'" // trim(params128(i)) // "' is both a variable and a parameter"
            return
          end if
        end do
      end do
    end if
    call graph_init(g)
    call parser_init(parser, g, len(expr) + 16, vars128, nvars, params128, &
      merge(nparams_in, 0, has_params), has_params)
    call lex_expr(expr, len(expr), parser, lexok)
    if (.not. lexok) then
      err = parser%err
      call parser_free(parser)
      call graph_dealloc(g)
      return
    end if
    f = parser_expression(parser)
    if (parser%failed) then
      err = parser%err
      call parser_free(parser)
      call graph_dealloc(g)
      return
    end if
    if (parser%pos <= parser%ntok) then
      err = 'unexpected token after the expression'
      call parser_free(parser)
      call graph_dealloc(g)
      return
    end if
    n = parser%nparams
    if (n == 0) then
      err = 'the expression has no parameters'
      call parser_free(parser)
      call graph_dealloc(g)
      return
    end if
    allocate(model)
    allocate(character(len=128) :: model%params(n), model%variables(max(1, nvars)))
    do i = 1, n
      model%params(i) = trim(parser%params(i))
    end do
    do i = 1, nvars
      model%variables(i) = trim(vars128(i))
    end do
    model%nparams = n
    model%nvars = nvars
    call parser_free(parser)
    allocate(grads(n))
    do j = 0, n - 1
      nmemo = 0
      grads(j + 1) = graph_diff(g, f, j, mkeys, mvals, nmemo)
      if (allocated(mkeys)) deallocate(mkeys, mvals)
    end do
    call graph_linear_params(g, f, grads, n, linall, nlin)
    allocate(model%linear(nlin))
    if (nlin > 0) model%linear = linall(1:nlin)
    deallocate(linall)
    ! complement (nonlinear) parameter list, computed once at compile:
    ! prob_jacobian_nonlin / lm_solve / fit_with_opts used to rebuild this
    ! (two allocations + an O(p) scan) on every Jacobian / solve.
    block
      logical, allocatable :: islin(:)
      integer :: cnt2, kk2
      allocate(islin(n)); islin = .false.
      do i = 1, nlin
        islin(model%linear(i) + 1) = .true.
      end do
      cnt2 = 0
      do i = 1, n
        if (.not. islin(i)) cnt2 = cnt2 + 1
      end do
      allocate(model%nonlin(cnt2))
      kk2 = 0
      do i = 1, n
        if (.not. islin(i)) then; kk2 = kk2 + 1; model%nonlin(kk2) = i - 1; end if
      end do
      deallocate(islin)
    end block
    if (nlin > 0) then
      allocate(zero(n), outs(nlin + 1))
      zero = .false.
      do i = 1, nlin
        zero(model%linear(i) + 1) = .true.
      end do
      nmemo = 0
      c_id = graph_zeroed(g, f, zero, mkeys, mvals, nmemo)
      if (allocated(mkeys)) deallocate(mkeys, mvals)
      outs(1) = c_id
      do i = 1, nlin
        outs(i + 1) = grads(model%linear(i) + 1)
      end do
      call build_program(g, outs, nlin + 1, model%prog_sep)
      model%has_sep = .true.
      deallocate(zero, outs)
    end if
    if (nlin >= 4 .and. nlin < n) then
      allocate(islin(n)); islin = .false.
      do i = 1, nlin
        islin(model%linear(i) + 1) = .true.
      end do
      cnt = 0
      do i = 1, n
        if (.not. islin(i)) cnt = cnt + 1
      end do
      allocate(nouts(cnt))
      kk = 0
      do i = 1, n
        if (.not. islin(i)) then
          kk = kk + 1; nouts(kk) = grads(i)
        end if
      end do
      call build_program(g, nouts, cnt, model%prog_fj_nonlin)
      model%has_fj_nonlin = .true.
      deallocate(nouts, islin)
    end if
    allocate(outs(1))
    outs(1) = f
    call build_program(g, outs, 1, model%prog_f)
    deallocate(outs)
    allocate(outs(n + 1))
    outs(1) = f
    outs(2:n + 1) = grads
    call build_program(g, outs, n + 1, model%prog_fj)
    deallocate(outs, grads)
    call detect_spectral_prog(model%prog_f, n, model%spectral)
    call detect_shape_prog(model%prog_f, nvars, n, model%shape)
    model%tanh_has = tanh_root_sign(model%prog_f, model%tanh_sign)
    call graph_dealloc(g)
    ok = .true.
    err = ''
  contains
    subroutine graph_dealloc(gg)
      type(sf_graph_t), intent(inout) :: gg
      if (allocated(gg%kind)) deallocate(gg%kind, gg%sub, gg%a, gg%b, gg%c, gg%konst)
      gg%n = 0; gg%cap = 0
    end subroutine graph_dealloc
  end subroutine compile_model

  logical function make_opts(p, has_lo, lo_len, lo, has_hi, hi_len, hi, opts, err) result(ok)
    integer, intent(in) :: p, lo_len, hi_len
    logical, intent(in) :: has_lo, has_hi
    real(real64), intent(in) :: lo(*), hi(*)
    type(sf_opts), intent(out) :: opts
    character(len=*), intent(out) :: err
    integer :: i
    ok = .false.; err = ''
    if (has_lo .and. lo_len /= p) then
      err = 'lower bounds must have ' // trim(itoa2(p)) // ' values, one per parameter'
      return
    end if
    if (has_hi .and. hi_len /= p) then
      err = 'upper bounds must have ' // trim(itoa2(p)) // ' values, one per parameter'
      return
    end if
    if (has_lo .and. has_hi) then
      do i = 1, p
        if (.not. (lo(i) == lo(i)) .or. .not. (hi(i) == hi(i)) .or. lo(i) > hi(i) .or. &
            (lo(i) == hi(i) .and. .not. is_finite(lo(i)))) then
          err = 'invalid bounds for parameter ' // trim(itoa2(i - 1)) // ': ' // &
            trim(rust_float(lo(i))) // '..' // trim(rust_float(hi(i)))
          return
        end if
      end do
    else if (has_lo) then
      do i = 1, p
        if (.not. (lo(i) == lo(i))) then
          err = 'bounds for parameter ' // trim(itoa2(i - 1)) // ' are NaN'
          return
        end if
      end do
    else if (has_hi) then
      do i = 1, p
        if (.not. (hi(i) == hi(i))) then
          err = 'bounds for parameter ' // trim(itoa2(i - 1)) // ' are NaN'
          return
        end if
      end do
    end if
    opts%has_lo = has_lo; opts%has_hi = has_hi
    if (has_lo .or. has_hi) then
      allocate(opts%lo(p), opts%hi(p))
      opts%lo = -huge(1.0_real64); opts%hi = huge(1.0_real64)
      if (has_lo) opts%lo = lo(1:p)
      if (has_hi) opts%hi = hi(1:p)
    end if
    ok = .true.
  end function make_opts

  function itoa2(n) result(s)
    integer, intent(in) :: n
    character(len=16) :: s
    write(s, '(I0)') n
    s = adjustl(s)
  end function itoa2

  function rust_float(v) result(s)
    real(real64), intent(in) :: v
    character(len=32) :: s
    if (.not. (v == v)) then
      s = 'NaN'
    else if (.not. is_finite(v)) then
      if (v > 0.0_real64) then; s = 'inf'; else; s = '-inf'; end if
    else
      write(s, '(G24.16)') v
      s = adjustl(s)
    end if
  end function rust_float

  subroutine fit_one(model, ncols, col_lens, xflat, ylen, y, has_w, wlen, w, &
      has_p0, p0len, p0, budget_ms, history, has_lo, lo_len, lo, has_hi, hi_len, hi, &
      params_out, loss, status, reason, msg, nfev, time_ms, steps, nonfinite, err, okrun)
    type(sf_model_state), pointer, intent(in) :: model
    integer, intent(in) :: ncols, col_lens(*), ylen, wlen, p0len, lo_len, hi_len
    real(real64), intent(in) :: xflat(*), y(*), w(*), p0(*), lo(*), hi(*)
    real(real64), intent(in) :: budget_ms
    logical, intent(in) :: has_w, has_p0, history, has_lo, has_hi
    real(real64), intent(out) :: params_out(:), loss, time_ms
    integer, intent(out) :: status, reason, nfev, steps, nonfinite
    character(len=*), intent(out) :: msg, err
    logical, intent(out) :: okrun
    type(sf_opts) :: opts
    type(sf_problem) :: prob
    type(sf_tracker) :: tr
    real(real64), allocatable :: theta0(:), yw(:), ww(:)
    real(real64) :: t0s, deadline_s, left_ms
    integer :: p, m, i, j, off
    logical :: needs_opts, has_gate
    real(real64) :: gate_sign
    okrun = .false.
    err = ''; msg = ''
    status = ST_FAILURE; reason = RS_NONE; loss = nan_value()
    nfev = 0; steps = 0; nonfinite = 0; time_ms = 0.0_real64
    p = model%nparams
    t0s = now_seconds()
    allocate(theta0(p))
    if (has_p0) then
      if (p0len /= p) then
        err = 'p0 has ' // trim(itoa2(p0len)) // ' values, the model has ' // trim(itoa2(p)) // &
          ' parameters'
        deallocate(theta0); return
      end if
      theta0 = p0(1:p)
    else
      theta0 = 1.0_real64
    end if
    needs_opts = has_lo .or. has_hi
    if (needs_opts) then
      if (.not. make_opts(p, has_lo, lo_len, lo, has_hi, hi_len, hi, opts, err)) then
        deallocate(theta0); return
      end if
    else
      opts%has_lo = .false.; opts%has_hi = .false.
    end if
    if (needs_opts) then
      do i = 1, p
        if (has_lo) theta0(i) = max(theta0(i), opts%lo(i))
        if (has_hi) theta0(i) = min(theta0(i), opts%hi(i))
      end do
    end if
    deadline_s = fit_deadline_seconds(t0s, budget_ms)
    ! Problem validation
    if (ncols /= model%nvars) then
      err = 'expected ' // trim(itoa2(model%nvars)) // ' variable columns, got ' // trim(itoa2(ncols))
      deallocate(theta0); call opts_free(opts); return
    end if
    m = ylen
    do i = 1, ncols
      if (col_lens(i) /= m) then
        err = 'x has a column of length ' // trim(itoa2(col_lens(i))) // ', y has length ' // &
          trim(itoa2(m))
        deallocate(theta0); call opts_free(opts); return
      end if
    end do
    if (has_w .and. wlen /= m) then
      err = 'weights must have length ' // trim(itoa2(m))
      deallocate(theta0); call opts_free(opts); return
    end if
    if (m == 0) then
      err = 'no data points'
      deallocate(theta0); call opts_free(opts); return
    end if
    allocate(yw(m))
    yw = y(1:m)
    if (has_w) then
      allocate(ww(m)); ww = w(1:m)
    end if
    block
      real(real64), allocatable :: xm2(:,:)
      ! one copy flat -> 2D; problem_init takes ownership (move_alloc), so
      ! x is copied once per fit instead of three times
      allocate(xm2(m, ncols))
      off = 0
      do j = 1, ncols
        xm2(:, j) = xflat(off + 1:off + m)
        off = off + col_lens(j)
      end do
      if (has_w) then
        call problem_init(prob, model, xm2, yw, ww, .true.)
      else
        call problem_init(prob, model, xm2, yw, ww, .false.)
      end if
    end block
    ! spectral start
    if (p >= 2 .and. p <= 10 .and. model%nvars == 1 .and. model%spectral%has) then
      call spectral_apply(prob, theta0, model%spectral, opts, prob%xmat(:, 1), yw, deadline_s)
    end if
    ! tanh gate (detected at compile; yw still holds y, untouched above)
    has_gate = .false.; gate_sign = 1.0_real64
    if (p >= 16 .and. size(model%linear) < p) then
      has_gate = model%tanh_has; gate_sign = model%tanh_sign
    end if
    if (has_w) then
      call tanh_try_start(prob, theta0, opts, has_gate, gate_sign, yw, ww, .true., deadline_s)
    else
      call tanh_try_start(prob, theta0, opts, has_gate, gate_sign, yw, yw, .false., deadline_s)
    end if
    deallocate(yw)
    call shape_staged_start(model, prob, theta0, opts, deadline_s)
    left_ms = budget_ms - (now_seconds() - t0s) * 1000.0_real64
    call tracker_init(tr, left_ms, prob%inv_scale)
    tr%record_history = history
    call fit_with_opts(prob, theta0, tr, opts, status, reason, msg)
    if (status == ST_CONVERGED) then
      tr%reason = reason
    else
      reason = RS_NONE
    end if
    if (status /= ST_FAILURE) msg = ''
    if (tr%has_best) then
      loss = tr%best_loss
      params_out = tr%best_theta
    else
      loss = nan_value()
      params_out = theta0
    end if
    ! store history on model for C copy-out
    if (allocated(model%hist_t)) deallocate(model%hist_t)
    if (allocated(model%hist_loss)) deallocate(model%hist_loss)
    model%hist_n = tr%hist_n
    if (tr%hist_n > 0) then
      allocate(model%hist_t(tr%hist_n), model%hist_loss(tr%hist_n))
      model%hist_t = tr%hist_t(1:tr%hist_n)
      model%hist_loss = tr%hist_loss(1:tr%hist_n)
    end if
    nfev = tr%nfev; steps = tr%steps; nonfinite = tr%n_nonfinite
    time_ms = (now_seconds() - t0s) * 1000.0_real64
    call tracker_free(tr)
    call problem_free(prob)
    if (allocated(ww)) deallocate(ww)
    call opts_free(opts)
    deallocate(theta0)
    okrun = .true.
  end subroutine fit_one

  subroutine evaluate_arrays(model, ncols, col_lens, xflat, params, plen, jac, &
      outflat, outcount, err, ok)
    type(sf_model_state), pointer, intent(in) :: model
    integer, intent(in) :: ncols, col_lens(*), plen
    real(real64), intent(in) :: xflat(*), params(*)
    logical, intent(in) :: jac
    real(real64), intent(out) :: outflat(*)
    integer, intent(out) :: outcount
    character(len=*), intent(out) :: err
    logical, intent(out) :: ok
    type(sf_workspace) :: ws
    type(sf_program), pointer :: prog
    real(real64), allocatable :: xmat(:,:), theta(:), outmat(:,:)
    integer :: m, i, j, off, nout
    ok = .false.; err = ''; outcount = 0
    m = 1
    if (ncols > 0) m = col_lens(1)
    if (plen /= model%nparams) then
      err = 'inconsistent parameter count or column lengths'; return
    end if
    do i = 1, ncols
      if (col_lens(i) /= m) then
        err = 'inconsistent parameter count or column lengths'; return
      end if
    end do
    allocate(theta(plen))
    if (plen > 0) theta = params(1:plen)
    allocate(xmat(max(1, m), max(1, ncols)))
    xmat = 0.0_real64
    off = 0
    do j = 1, ncols
      if (m > 0) xmat(1:m, j) = xflat(off + 1:off + m)
      off = off + col_lens(j)
    end do
    if (jac) then
      prog => model%prog_fj
    else
      prog => model%prog_f
    end if
    call ws_init(ws, prog, m)
    allocate(outmat(max(1, m), prog%nout))
    call eval_prog(ws, prog, xmat, theta, outmat)
    nout = prog%nout - merge(1, 0, jac)
    outcount = nout
    do i = 1, nout
      if (m > 0) outflat((i - 1) * m + 1:i * m) = outmat(1:m, i + merge(1, 0, jac))
    end do
    deallocate(xmat, theta, outmat)
    call ws_free(ws)
    ok = .true.
  end subroutine evaluate_arrays


end module sf_driver
