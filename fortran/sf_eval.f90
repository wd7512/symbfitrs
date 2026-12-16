! Tape evaluation and the bound fitting problem (residual / Jacobian assembly).
module sf_eval
  use sf_model
  use iso_fortran_env, only: real64
  implicit none
  private

  type, public :: sf_workspace
    integer :: m = 0
    integer :: nops = 0
    logical, allocatable :: is_scal(:)
    real(real64), allocatable :: regs(:,:)  ! (m, nops) vector registers
    real(real64), allocatable :: sval(:)    ! scalar registers
  end type sf_workspace

  type, public :: sf_problem
    type(sf_model_state), pointer :: model => null()
    integer :: m = 0
    integer :: p = 0
    real(real64), allocatable :: xmat(:,:)  ! (m, nvars)
    real(real64), allocatable :: y(:), y_eff(:), raw_y(:), w(:)
    logical :: has_w = .false.
    real(real64) :: inv_scale = 0.0_real64
    integer, allocatable :: lin(:), nonlin(:)
    type(sf_workspace) :: ws_f, ws_fj, ws_fjn, ws_sep
    ! Workspaces are bound lazily on first use (Rust Tape::get does the same):
    ! a VarPro fit never needs ws_fj, a Full fit never needs ws_sep/ws_fjn,
    ! and allocating all four register files up front cost megabytes of
    ! malloc + page faults per fit. outmat buffers are likewise reused
    ! across evaluations instead of allocated per call.
    logical :: ws_f_ready = .false., ws_fj_ready = .false.
    logical :: ws_fjn_ready = .false., ws_sep_ready = .false.
    real(real64), allocatable :: outmat_f(:,:), outmat_fj(:,:), outmat_fjn(:,:), outmat_sep(:,:)
  end type sf_problem

  public :: ws_init, ws_free, eval_prog
  public :: problem_init, problem_free, prob_residual, prob_jacobian
  public :: prob_jacobian_nonlin, prob_sep_target, prob_loss
  public :: prob_weighted_sse

contains

  subroutine ws_init(ws, prog, m)
    type(sf_workspace), intent(inout) :: ws
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: m
    integer :: i
    ws%m = m; ws%nops = prog%nops
    allocate(ws%is_scal(prog%nops), ws%sval(prog%nops))
    if (m > 0 .and. prog%nops > 0) then
      allocate(ws%regs(m, prog%nops))
    else
      allocate(ws%regs(max(1, m), max(1, prog%nops)))
    end if
    ws%is_scal = .false.; ws%sval = 0.0_real64
    do i = 1, prog%nops
      select case (prog%kind(i))
      case (OP_CONST, OP_PARAM)
        ws%is_scal(i) = .true.
      case (OP_VAR)
        ws%is_scal(i) = .false.
      case (OP_UN, OP_POWI)
        ws%is_scal(i) = ws%is_scal(prog%a(i))
      case (OP_BIN)
        ws%is_scal(i) = ws%is_scal(prog%a(i)) .and. ws%is_scal(prog%b(i))
      case (OP_SELECT)
        ws%is_scal(i) = ws%is_scal(prog%a(i)) .and. ws%is_scal(prog%b(i)) .and. &
          ws%is_scal(prog%c(i))
      end select
    end do
  end subroutine ws_init

  subroutine ws_free(ws)
    type(sf_workspace), intent(inout) :: ws
    if (allocated(ws%is_scal)) deallocate(ws%is_scal)
    if (allocated(ws%sval)) deallocate(ws%sval)
    if (allocated(ws%regs)) deallocate(ws%regs)
    ws%m = 0; ws%nops = 0
  end subroutine ws_free

  subroutine eval_prog(ws, prog, xmat, theta, outmat)
    type(sf_workspace), intent(inout) :: ws
    type(sf_program), intent(in) :: prog
    real(real64), intent(in) :: xmat(:,:), theta(:)
    real(real64), intent(out) :: outmat(:,:)
    integer :: i, r, a, b, c, m
    real(real64) :: av, bv, cv
    m = ws%m
    do i = 1, prog%nops
      select case (prog%kind(i))
      case (OP_CONST)
        ws%sval(i) = prog%konst(i)
      case (OP_PARAM)
        ws%sval(i) = theta(prog%sub(i) + 1)
      case (OP_VAR)
        if (m > 0) ws%regs(:, i) = xmat(:, prog%sub(i) + 1)
      case (OP_UN)
        ! Switch on the op once per register, not per element: the common
        ! ops become bare loops the compiler can vectorise, with semantics
        ! identical to un_scalar (same intrinsic per element).
        a = prog%a(i)
        if (ws%is_scal(i)) then
          ws%sval(i) = un_scalar(prog%sub(i), ws%sval(a))
        else
          select case (prog%sub(i))
          case (UN_NEG)
            do r = 1, m; ws%regs(r, i) = -ws%regs(r, a); end do
          case (UN_SQRT)
            do r = 1, m; ws%regs(r, i) = sqrt(ws%regs(r, a)); end do
          case (UN_EXP)
            do r = 1, m; ws%regs(r, i) = exp(ws%regs(r, a)); end do
          case (UN_LOG)
            do r = 1, m; ws%regs(r, i) = log(ws%regs(r, a)); end do
          case (UN_SIN)
            do r = 1, m; ws%regs(r, i) = sin(ws%regs(r, a)); end do
          case (UN_COS)
            do r = 1, m; ws%regs(r, i) = cos(ws%regs(r, a)); end do
          case (UN_TAN)
            do r = 1, m; ws%regs(r, i) = tan(ws%regs(r, a)); end do
          case (UN_TANH)
            do r = 1, m; ws%regs(r, i) = tanh(ws%regs(r, a)); end do
          case (UN_SINH)
            do r = 1, m; ws%regs(r, i) = sinh(ws%regs(r, a)); end do
          case (UN_COSH)
            do r = 1, m; ws%regs(r, i) = cosh(ws%regs(r, a)); end do
          case (UN_ATAN)
            do r = 1, m; ws%regs(r, i) = atan(ws%regs(r, a)); end do
          case (UN_ASIN)
            do r = 1, m; ws%regs(r, i) = asin(ws%regs(r, a)); end do
          case (UN_ACOS)
            do r = 1, m; ws%regs(r, i) = acos(ws%regs(r, a)); end do
          case (UN_ABS)
            do r = 1, m; ws%regs(r, i) = abs(ws%regs(r, a)); end do
          case default
            do r = 1, m; ws%regs(r, i) = un_scalar(prog%sub(i), ws%regs(r, a)); end do
          end select
        end if
      case (OP_POWI)
        a = prog%a(i)
        if (ws%is_scal(i)) then
          ws%sval(i) = powi_scalar(ws%sval(a), prog%sub(i))
        else
          select case (prog%sub(i))
          case (2)
            do r = 1, m; ws%regs(r, i) = ws%regs(r, a) * ws%regs(r, a); end do
          case (3)
            do r = 1, m; ws%regs(r, i) = ws%regs(r, a) * ws%regs(r, a) * ws%regs(r, a); end do
          case (-1)
            do r = 1, m; ws%regs(r, i) = 1.0_real64 / ws%regs(r, a); end do
          case (-2)
            do r = 1, m; ws%regs(r, i) = 1.0_real64 / (ws%regs(r, a) * ws%regs(r, a)); end do
          case default
            do r = 1, m; ws%regs(r, i) = powi_scalar(ws%regs(r, a), prog%sub(i)); end do
          end select
        end if
      case (OP_BIN)
        a = prog%a(i); b = prog%b(i)
        if (ws%is_scal(i)) then
          ws%sval(i) = bin_scalar(prog%sub(i), ws%sval(a), ws%sval(b))
        else if (ws%is_scal(a)) then
          av = ws%sval(a)
          if (ws%is_scal(b)) then
            ! unreachable (both scalar => scal(i)), kept for safety
            do r = 1, m; ws%regs(r, i) = bin_scalar(prog%sub(i), av, ws%sval(b)); end do
          else
            select case (prog%sub(i))
            case (BIN_ADD)
              do r = 1, m; ws%regs(r, i) = av + ws%regs(r, b); end do
            case (BIN_SUB)
              do r = 1, m; ws%regs(r, i) = av - ws%regs(r, b); end do
            case (BIN_MUL)
              do r = 1, m; ws%regs(r, i) = av * ws%regs(r, b); end do
            case (BIN_MULZ)
              do r = 1, m
                if (av == 0.0_real64) then; ws%regs(r, i) = 0.0_real64
                else; ws%regs(r, i) = av * ws%regs(r, b); end if
              end do
            case (BIN_DIV)
              do r = 1, m; ws%regs(r, i) = av / ws%regs(r, b); end do
            case default
              do r = 1, m; ws%regs(r, i) = bin_scalar(prog%sub(i), av, ws%regs(r, b)); end do
            end select
          end if
        else if (ws%is_scal(b)) then
          bv = ws%sval(b)
          select case (prog%sub(i))
          case (BIN_ADD)
            do r = 1, m; ws%regs(r, i) = ws%regs(r, a) + bv; end do
          case (BIN_SUB)
            do r = 1, m; ws%regs(r, i) = ws%regs(r, a) - bv; end do
          case (BIN_MUL)
            do r = 1, m; ws%regs(r, i) = ws%regs(r, a) * bv; end do
          case (BIN_MULZ)
            do r = 1, m
              if (ws%regs(r, a) == 0.0_real64) then; ws%regs(r, i) = 0.0_real64
              else; ws%regs(r, i) = ws%regs(r, a) * bv; end if
            end do
          case (BIN_DIV)
            do r = 1, m; ws%regs(r, i) = ws%regs(r, a) / bv; end do
          case default
            do r = 1, m; ws%regs(r, i) = bin_scalar(prog%sub(i), ws%regs(r, a), bv); end do
          end select
        else
          select case (prog%sub(i))
          case (BIN_ADD)
            do r = 1, m; ws%regs(r, i) = ws%regs(r, a) + ws%regs(r, b); end do
          case (BIN_SUB)
            do r = 1, m; ws%regs(r, i) = ws%regs(r, a) - ws%regs(r, b); end do
          case (BIN_MUL)
            do r = 1, m; ws%regs(r, i) = ws%regs(r, a) * ws%regs(r, b); end do
          case (BIN_MULZ)
            do r = 1, m
              if (ws%regs(r, a) == 0.0_real64) then; ws%regs(r, i) = 0.0_real64
              else; ws%regs(r, i) = ws%regs(r, a) * ws%regs(r, b); end if
            end do
          case (BIN_DIV)
            do r = 1, m; ws%regs(r, i) = ws%regs(r, a) / ws%regs(r, b); end do
          case default
            do r = 1, m; ws%regs(r, i) = bin_scalar(prog%sub(i), ws%regs(r, a), ws%regs(r, b)); end do
          end select
        end if
      case (OP_SELECT)
        ! prog operands are (a=condition, b=true branch, c=false branch),
        ! matching Rust Op::Select(c, a, b) built in build_program.
        a = prog%a(i); b = prog%b(i); c = prog%c(i)
        if (ws%is_scal(i)) then
          cv = ws%sval(a)
          if (.not. (cv == cv)) then
            ws%sval(i) = cv
          else if (cv /= 0.0_real64) then
            ws%sval(i) = ws%sval(b)
          else
            ws%sval(i) = ws%sval(c)
          end if
        else
          do r = 1, m
            if (ws%is_scal(a)) then; cv = ws%sval(a); else; cv = ws%regs(r, a); end if
            if (.not. (cv == cv)) then
              ws%regs(r, i) = cv
            else if (cv /= 0.0_real64) then
              if (ws%is_scal(b)) then; ws%regs(r, i) = ws%sval(b)
              else; ws%regs(r, i) = ws%regs(r, b); end if
            else
              if (ws%is_scal(c)) then; ws%regs(r, i) = ws%sval(c)
              else; ws%regs(r, i) = ws%regs(r, c); end if
            end if
          end do
        end if
      end select
    end do
    do i = 1, prog%nout
      a = prog%out_reg(i)
      if (ws%is_scal(a)) then
        outmat(:, i) = ws%sval(a)
      else
        outmat(:, i) = ws%regs(:, a)
      end if
    end do
  end subroutine eval_prog

  real(real64) function weighted_diff(a, b, w) result(r)
    real(real64), intent(in) :: a, b, w
    real(real64) :: d
    d = a - b
    if (is_finite(d)) then
      r = d * w
    else
      r = a * w - b * w
    end if
  end function weighted_diff

  subroutine problem_init(prob, model, xmat, y, w, has_w)
    type(sf_problem), intent(inout) :: prob
    type(sf_model_state), pointer, intent(in) :: model
    real(real64), intent(in) :: xmat(:,:), y(:)
    real(real64), intent(in), optional :: w(:)
    logical, intent(in) :: has_w
    integer :: i, m
    prob%model => model
    prob%p = model%nparams
    prob%m = size(y)
    m = prob%m
    prob%has_w = has_w
    allocate(prob%xmat(m, model%nvars))
    if (model%nvars > 0 .and. m > 0) prob%xmat = xmat(1:m, 1:model%nvars)
    allocate(prob%y(m), prob%y_eff(m))
    prob%y = y
    if (has_w) then
      allocate(prob%raw_y(m), prob%w(m))
      prob%raw_y = y
      prob%w = w(1:m)
      prob%y_eff = y * prob%w
    else
      prob%y_eff = y
    end if
    prob%inv_scale = 1.0_real64 / real(m, real64)
    allocate(prob%lin(model%nparams), prob%nonlin(model%nparams))
    prob%lin = 0; prob%nonlin = 0
    do i = 1, size(model%linear)
      prob%lin(i) = model%linear(i)
    end do
    ! Workspaces bind lazily on first use (see sf_problem); nothing to do here.
    prob%ws_f_ready = .false.; prob%ws_fj_ready = .false.
    prob%ws_fjn_ready = .false.; prob%ws_sep_ready = .false.
  end subroutine problem_init

  subroutine problem_free(prob)
    type(sf_problem), intent(inout) :: prob
    if (allocated(prob%xmat)) deallocate(prob%xmat)
    if (allocated(prob%y)) deallocate(prob%y)
    if (allocated(prob%y_eff)) deallocate(prob%y_eff)
    if (allocated(prob%raw_y)) deallocate(prob%raw_y)
    if (allocated(prob%w)) deallocate(prob%w)
    if (allocated(prob%lin)) deallocate(prob%lin)
    if (allocated(prob%nonlin)) deallocate(prob%nonlin)
    call ws_free(prob%ws_f); call ws_free(prob%ws_fj)
    call ws_free(prob%ws_fjn); call ws_free(prob%ws_sep)
    if (allocated(prob%outmat_f)) deallocate(prob%outmat_f)
    if (allocated(prob%outmat_fj)) deallocate(prob%outmat_fj)
    if (allocated(prob%outmat_fjn)) deallocate(prob%outmat_fjn)
    if (allocated(prob%outmat_sep)) deallocate(prob%outmat_sep)
    prob%ws_f_ready = .false.; prob%ws_fj_ready = .false.
    prob%ws_fjn_ready = .false.; prob%ws_sep_ready = .false.
    prob%model => null()
  end subroutine problem_free

  integer function prob_nlin(prob) result(n)
    type(sf_problem), intent(in) :: prob
    n = size(prob%model%linear)
  end function prob_nlin

  integer function prob_lin_idx(prob, k) result(idx)  ! k 1-based over linear set
    type(sf_problem), intent(in) :: prob
    integer, intent(in) :: k
    idx = prob%model%linear(k)
  end function prob_lin_idx

  function prob_nonlin_list(prob) result(list)
    type(sf_problem), intent(in) :: prob
    integer, allocatable :: list(:)
    integer :: i, j, cnt
    logical, allocatable :: islin(:)
    allocate(islin(prob%p)); islin = .false.
    do i = 1, size(prob%model%linear)
      islin(prob%model%linear(i) + 1) = .true.
    end do
    cnt = 0
    do i = 1, prob%p
      if (.not. islin(i)) cnt = cnt + 1
    end do
    allocate(list(cnt))
    j = 0
    do i = 1, prob%p
      if (.not. islin(i)) then; j = j + 1; list(j) = i - 1; end if
    end do
    deallocate(islin)
  end function prob_nonlin_list

  real(real64) function prob_loss(prob, sse) result(r)
    type(sf_problem), intent(in) :: prob
    real(real64), intent(in) :: sse
    r = sse * prob%inv_scale
  end function prob_loss

  real(real64) function prob_weighted_sse(prob, arr) result(sse)
    type(sf_problem), intent(in) :: prob
    real(real64), intent(inout) :: arr(:)
    integer :: i
    sse = 0.0_real64
    if (prob%has_w) then
      do i = 1, prob%m
        arr(i) = weighted_diff(arr(i), prob%raw_y(i), prob%w(i))
        sse = sse + arr(i) * arr(i)
      end do
    else
      do i = 1, prob%m
        arr(i) = arr(i) - prob%y_eff(i)
        sse = sse + arr(i) * arr(i)
      end do
    end if
  end function prob_weighted_sse

  subroutine ensure_ws_f(prob)
    type(sf_problem), intent(inout) :: prob
    if (prob%ws_f_ready) return
    call ws_init(prob%ws_f, prob%model%prog_f, prob%m)
    allocate(prob%outmat_f(prob%m, prob%model%prog_f%nout))
    prob%ws_f_ready = .true.
  end subroutine ensure_ws_f

  subroutine ensure_ws_fj(prob)
    type(sf_problem), intent(inout) :: prob
    if (prob%ws_fj_ready) return
    call ws_init(prob%ws_fj, prob%model%prog_fj, prob%m)
    allocate(prob%outmat_fj(prob%m, prob%model%prog_fj%nout))
    prob%ws_fj_ready = .true.
  end subroutine ensure_ws_fj

  subroutine ensure_ws_fjn(prob)
    type(sf_problem), intent(inout) :: prob
    if (prob%ws_fjn_ready) return
    call ws_init(prob%ws_fjn, prob%model%prog_fj_nonlin, prob%m)
    allocate(prob%outmat_fjn(prob%m, prob%model%prog_fj_nonlin%nout))
    prob%ws_fjn_ready = .true.
  end subroutine ensure_ws_fjn

  subroutine ensure_ws_sep(prob)
    type(sf_problem), intent(inout) :: prob
    if (prob%ws_sep_ready) return
    call ws_init(prob%ws_sep, prob%model%prog_sep, prob%m)
    allocate(prob%outmat_sep(prob%m, prob%model%prog_sep%nout))
    prob%ws_sep_ready = .true.
  end subroutine ensure_ws_sep

  subroutine prob_residual(prob, theta, out, sse)
    type(sf_problem), intent(inout) :: prob
    real(real64), intent(in) :: theta(:)
    real(real64), intent(inout) :: out(:)
    real(real64), intent(out) :: sse
    call ensure_ws_f(prob)
    call eval_prog(prob%ws_f, prob%model%prog_f, prob%xmat, theta, prob%outmat_f)
    out(1:prob%m) = prob%outmat_f(:, 1)
    sse = prob_weighted_sse(prob, out)
  end subroutine prob_residual

  subroutine prob_jacobian(prob, theta, jac)
    type(sf_problem), intent(inout) :: prob
    real(real64), intent(in) :: theta(:)
    real(real64), intent(inout) :: jac(:,:)  ! (m,p)
    integer :: j
    call ensure_ws_fj(prob)
    call eval_prog(prob%ws_fj, prob%model%prog_fj, prob%xmat, theta, prob%outmat_fj)
    do j = 1, prob%p
      jac(:, j) = prob%outmat_fj(:, j + 1)
    end do
    if (prob%has_w) then
      do j = 1, prob%p
        jac(:, j) = jac(:, j) * prob%w
      end do
    end if
  end subroutine prob_jacobian

  subroutine prob_jacobian_nonlin(prob, theta, out)
    type(sf_problem), intent(inout) :: prob
    real(real64), intent(in) :: theta(:)
    real(real64), intent(inout) :: out(:,:)  ! (m, n_nonlin)
    integer, allocatable :: nl(:)
    integer :: k, nn
    nl = prob_nonlin_list(prob)
    nn = size(nl)
    if (prob%model%has_fj_nonlin) then
      call ensure_ws_fjn(prob)
      call eval_prog(prob%ws_fjn, prob%model%prog_fj_nonlin, prob%xmat, theta, prob%outmat_fjn)
      do k = 1, nn
        out(:, k) = prob%outmat_fjn(:, k)
      end do
    else
      call ensure_ws_fj(prob)
      call eval_prog(prob%ws_fj, prob%model%prog_fj, prob%xmat, theta, prob%outmat_fj)
      do k = 1, nn
        out(:, k) = prob%outmat_fj(:, nl(k) + 2)
      end do
    end if
    deallocate(nl)
    if (prob%has_w) then
      do k = 1, nn
        out(:, k) = out(:, k) * prob%w
      end do
    end if
  end subroutine prob_jacobian_nonlin

  subroutine prob_sep_target(prob, theta, target, phi)
    type(sf_problem), intent(inout) :: prob
    real(real64), intent(in) :: theta(:)
    real(real64), intent(out) :: target(:)
    real(real64), intent(inout) :: phi(:,:)  ! (m, k)
    integer :: k, kk
    kk = size(prob%model%linear)
    call ensure_ws_sep(prob)
    call eval_prog(prob%ws_sep, prob%model%prog_sep, prob%xmat, theta, prob%outmat_sep)
    do k = 1, kk
      phi(:, k) = prob%outmat_sep(:, k + 1)
    end do
    if (prob%has_w) then
      do k = 1, prob%m
        target(k) = weighted_diff(prob%raw_y(k), prob%outmat_sep(k, 1), prob%w(k))
      end do
      do k = 1, kk
        phi(:, k) = phi(:, k) * prob%w
      end do
    else
      target(1:prob%m) = prob%y_eff - prob%outmat_sep(:, 1)
    end if
  end subroutine prob_sep_target


end module sf_eval
