! Tape evaluation and the bound fitting problem (residual / Jacobian assembly).
module sf_eval
  use sf_model
  use iso_fortran_env, only: real64
  use iso_c_binding, only: c_double, c_int, c_int64_t
  implicit none
  private

  ! Vectorised exp/sin/cos over one register column (fortran/sf_vec.c).
  ! Offsets are element offsets into the flat register file.
  interface
    pure subroutine c_add_vv(x, y, z, n) bind(C, name="sf_add_vv")
      import :: c_int, c_double
      real(c_double), intent(in) :: x(*), y(*)
      real(c_double), intent(inout) :: z(*)
      integer(c_int), value :: n
    end subroutine c_add_vv
    pure subroutine c_mul_vv(x, y, z, n) bind(C, name="sf_mul_vv")
      import :: c_int, c_double
      real(c_double), intent(in) :: x(*), y(*)
      real(c_double), intent(inout) :: z(*)
      integer(c_int), value :: n
    end subroutine c_mul_vv
    pure subroutine c_sub_vv(x, y, z, n) bind(C, name="sf_sub_vv")
      import :: c_int, c_double
      real(c_double), intent(in) :: x(*), y(*)
      real(c_double), intent(inout) :: z(*)
      integer(c_int), value :: n
    end subroutine c_sub_vv
    pure subroutine c_add_vs(x, s, z, n) bind(C, name="sf_add_vs")
      import :: c_int, c_double
      real(c_double), intent(in) :: x(*)
      real(c_double), value :: s
      real(c_double), intent(inout) :: z(*)
      integer(c_int), value :: n
    end subroutine c_add_vs
    pure subroutine c_mul_vs(x, s, z, n) bind(C, name="sf_mul_vs")
      import :: c_int, c_double
      real(c_double), intent(in) :: x(*)
      real(c_double), value :: s
      real(c_double), intent(inout) :: z(*)
      integer(c_int), value :: n
    end subroutine c_mul_vs
    subroutine c_sf_vec_exp(base, out_off, in_off, n) bind(C, name="sf_vec_exp")
      import c_double, c_int, c_int64_t
      real(c_double), intent(inout) :: base(*)
      integer(c_int64_t), value :: out_off, in_off
      integer(c_int), value :: n
    end subroutine c_sf_vec_exp
    subroutine c_sf_vec_sin(base, out_off, in_off, n) bind(C, name="sf_vec_sin")
      import c_double, c_int, c_int64_t
      real(c_double), intent(inout) :: base(*)
      integer(c_int64_t), value :: out_off, in_off
      integer(c_int), value :: n
    end subroutine c_sf_vec_sin
    subroutine c_sf_vec_cos(base, out_off, in_off, n) bind(C, name="sf_vec_cos")
      import c_double, c_int, c_int64_t
      real(c_double), intent(inout) :: base(*)
      integer(c_int64_t), value :: out_off, in_off
      integer(c_int), value :: n
    end subroutine c_sf_vec_cos
  end interface

  type, public :: sf_workspace
    integer :: m = 0
    integer :: nops = 0
    ! Copy of the program's compile-time is_scal table (see ws_init);
    ! owns_scal tracks whether ws_free may deallocate it.
    logical, pointer :: is_scal(:) => null()
    logical :: owns_scal = .false.
    real(real64), allocatable :: regs(:,:)  ! (m, nops) vector registers
    real(real64), allocatable :: sval(:)    ! scalar registers
    ! Donor reuse across programs of the same model: reg_of_gid maps a graph
    ! node id to the register holding it in this workspace (0 = absent), and
    ! last_theta/theta_valid stamp the theta the registers were computed at.
    ! When a later evaluation at the identical theta needs a node that is
    ! already in a donor workspace (e.g. exp(b*x) computed by the separable
    ! tape and again by the nonlinear-Jacobian tape), the column is copied
    ! instead of recomputing the special function: bit-identical values.
    integer, allocatable :: reg_of_gid(:)
    real(real64), allocatable :: last_theta(:)
    logical :: theta_valid = .false.
    ! Per-register parameter-dependency bitsets (dep_words x nops, built in
    ! ws_init): bit k+1 set iff the register's subgraph reads theta(k+1).
    ! Donor reuse only needs the donor's theta to agree on the bits a
    ! register depends on (exp(b*x) is reusable when b agrees even if the
    ! linear params differ, as in a VarPro trial vs its Jacobian), so a
    ! donor copy stays bit-identical whenever it fires.
    integer(c_int64_t), allocatable :: dep(:,:)
    integer :: dep_words = 0
    integer(c_int64_t), allocatable :: mism_words(:)  ! scratch, sized dep_words of a donor
  end type sf_workspace

  type, public :: sf_problem
    type(sf_model_state), pointer :: model => null()
    integer :: m = 0
    integer :: p = 0
    real(real64), allocatable :: xmat(:,:)  ! (m, nvars)
    real(real64), allocatable :: y(:), y_eff(:), raw_y(:), w(:)
    logical :: has_w = .false.
    real(real64) :: inv_scale = 0.0_real64
    type(sf_workspace) :: ws_f, ws_fj, ws_fjn, ws_sep
    ! Workspaces are bound lazily on first use (Rust Tape::get does the same):
    ! a VarPro fit never needs ws_fj, a Full fit never needs ws_sep/ws_fjn,
    ! and allocating all four register files up front cost megabytes of
    ! malloc + page faults per fit. Tape outputs are emitted straight into
    ! the caller's buffers (no intermediate outmat copy).
    logical :: ws_f_ready = .false., ws_fj_ready = .false.
    logical :: ws_fjn_ready = .false., ws_sep_ready = .false.
    integer, allocatable :: nl_list(:)  ! cached non-linear parameter indices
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
    allocate(ws%sval(prog%nops))
    if (m > 0 .and. prog%nops > 0) then
      allocate(ws%regs(m, prog%nops))
    else
      allocate(ws%regs(max(1, m), max(1, prog%nops)))
    end if
    ws%sval = 0.0_real64
    if (allocated(prog%is_scal)) then
      allocate(ws%is_scal(prog%nops))
      ws%owns_scal = .true.
      ws%is_scal = prog%is_scal
    else
      ! fallback for a hand-built program: propagate here as before
      allocate(ws%is_scal(prog%nops))
      ws%owns_scal = .true.
      ws%is_scal = .false.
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
    end if
    if (allocated(ws%reg_of_gid)) deallocate(ws%reg_of_gid)
    if (allocated(prog%gid) .and. prog%nops > 0) then
      allocate(ws%reg_of_gid(maxval(prog%gid)))
      ws%reg_of_gid = 0
      do i = 1, prog%nops
        ws%reg_of_gid(prog%gid(i)) = i
      end do
    else
      allocate(ws%reg_of_gid(1))
      ws%reg_of_gid = 0
    end if
    ! Parameter-dependency bitsets per register (for donor reuse).
    if (allocated(ws%dep)) deallocate(ws%dep)
    block
      integer :: maxpar, widx
      integer(c_int64_t) :: bit
      maxpar = 0
      do i = 1, prog%nops
        if (prog%kind(i) == OP_PARAM) maxpar = max(maxpar, prog%sub(i) + 1)
      end do
      ws%dep_words = max(1, (maxpar + 63) / 64)
      allocate(ws%dep(ws%dep_words, max(1, prog%nops)))
      ws%dep = 0
      do i = 1, prog%nops
        select case (prog%kind(i))
        case (OP_PARAM)
          widx = prog%sub(i) / 64 + 1
          bit = ishft(1_c_int64_t, mod(prog%sub(i), 64))
          ws%dep(widx, i) = ior(ws%dep(widx, i), bit)
        case (OP_UN, OP_POWI)
          ws%dep(:, i) = ws%dep(:, prog%a(i))
        case (OP_BIN)
          ws%dep(:, i) = ior(ws%dep(:, prog%a(i)), ws%dep(:, prog%b(i)))
        case (OP_SELECT)
          ws%dep(:, i) = ior(ior(ws%dep(:, prog%a(i)), ws%dep(:, prog%b(i))), &
            ws%dep(:, prog%c(i)))
        end select
      end do
    end block
    ws%theta_valid = .false.
  end subroutine ws_init

  subroutine ws_free(ws)
    type(sf_workspace), intent(inout) :: ws
    if (ws%owns_scal) then
      if (associated(ws%is_scal)) deallocate(ws%is_scal)
      ws%owns_scal = .false.
    end if
    nullify(ws%is_scal)
    if (allocated(ws%sval)) deallocate(ws%sval)
    if (allocated(ws%regs)) deallocate(ws%regs)
    if (allocated(ws%reg_of_gid)) deallocate(ws%reg_of_gid)
    if (allocated(ws%dep)) deallocate(ws%dep)
    if (allocated(ws%mism_words)) deallocate(ws%mism_words)
    ws%dep_words = 0
    if (allocated(ws%last_theta)) deallocate(ws%last_theta)
    ws%theta_valid = .false.
    ws%m = 0; ws%nops = 0
  end subroutine ws_free

  logical function op_expensive(kind, sub) result(r)
    ! Ops whose per-element cost is a libm call: worth a donor copy instead
    ! of recomputation (a column copy is a few streaming accesses).
    integer, intent(in) :: kind, sub
    r = .false.
    if (kind == OP_UN) then
      select case (sub)
      case (UN_EXP, UN_LOG, UN_SIN, UN_COS, UN_TAN, UN_TANH, UN_SINH, UN_COSH, &
            UN_ATAN, UN_ASIN, UN_ACOS, UN_ERF, UN_ERFC)
        r = .true.
      end select
    else if (kind == OP_BIN) then
      if (sub == BIN_POW .or. sub == BIN_ATAN2 .or. sub == BIN_EXPWERFC) r = .true.
    else if (kind == OP_POWI) then
      if (sub > 3 .or. sub < -2) r = .true.
    end if
  end function op_expensive

  logical function ws_theta_matches(ws, theta) result(ok)
    type(sf_workspace), intent(in) :: ws
    real(real64), intent(in) :: theta(:)
    ok = .false.
    if (.not. ws%theta_valid) return
    if (.not. allocated(ws%last_theta)) return
    if (size(ws%last_theta) /= size(theta)) return
    if (size(theta) == 0) then; ok = .true.; return; end if
    ok = all(ws%last_theta == theta)
  end function ws_theta_matches

  ! Elementwise binary ops over whole registers. Explicit-shape arguments
  ! give the compiler plain contiguous, non-overlapping loops (z is never x
  ! or y: an op's register differs from its operands').
  subroutine bin_vv(m, op, x, y, z)
    integer, intent(in) :: m, op
    real(real64), intent(in) :: x(m), y(m)
    real(real64), intent(inout) :: z(m)
    integer :: r
    select case (op)
    case (BIN_ADD)
      call c_add_vv(x, y, z, m)
    case (BIN_SUB)
      call c_sub_vv(x, y, z, m)
    case (BIN_MUL)
      call c_mul_vv(x, y, z, m)
    case (BIN_MULZ)
      do r = 1, m; z(r) = merge(0.0_real64, x(r) * y(r), x(r) == 0.0_real64); end do
    case (BIN_DIV)
      do r = 1, m; z(r) = x(r) / y(r); end do
    case default
      do r = 1, m; z(r) = bin_scalar(op, x(r), y(r)); end do
    end select
  end subroutine bin_vv

  subroutine bin_sv(m, op, x, y, z)
    integer, intent(in) :: m, op
    real(real64), intent(in) :: x, y(m)
    real(real64), intent(inout) :: z(m)
    integer :: r
    select case (op)
    case (BIN_ADD)
      call c_add_vs(y, x, z, m)
    case (BIN_SUB)
      do r = 1, m; z(r) = x - y(r); end do
    case (BIN_MUL)
      call c_mul_vs(y, x, z, m)
    case (BIN_MULZ)
      if (x == 0.0_real64) then
        do r = 1, m; z(r) = 0.0_real64; end do
      else
        do r = 1, m; z(r) = x * y(r); end do
      end if
    case (BIN_DIV)
      do r = 1, m; z(r) = x / y(r); end do
    case default
      do r = 1, m; z(r) = bin_scalar(op, x, y(r)); end do
    end select
  end subroutine bin_sv

  subroutine bin_vs(m, op, x, y, z)
    integer, intent(in) :: m, op
    real(real64), intent(in) :: x(m), y
    real(real64), intent(inout) :: z(m)
    integer :: r
    select case (op)
    case (BIN_ADD)
      call c_add_vs(x, y, z, m)
    case (BIN_SUB)
      do r = 1, m; z(r) = x(r) - y; end do
    case (BIN_MUL)
      call c_mul_vs(x, y, z, m)
    case (BIN_MULZ)
      do r = 1, m; z(r) = merge(0.0_real64, x(r) * y, x(r) == 0.0_real64); end do
    case (BIN_DIV)
      do r = 1, m; z(r) = x(r) / y; end do
    case default
      do r = 1, m; z(r) = bin_scalar(op, x(r), y); end do
    end select
  end subroutine bin_vs

  subroutine eval_tape(ws, prog, xmat, theta, donor, use_donor)
    type(sf_workspace), intent(inout) :: ws
    type(sf_program), intent(in) :: prog
    real(real64), intent(in) :: xmat(:,:), theta(:)
    type(sf_workspace), intent(in) :: donor
    logical, intent(in) :: use_donor
    integer :: i, r, a, b, c, m, dreg, kk, widx
    real(real64) :: av, bv, cv
    logical :: reuse, donor_ok
    m = ws%m
    ! Donor mismatch words: params where the donor's theta differs from the
    ! current one. A donor register may be copied iff its dependency bits
    ! avoid every mismatched param (bit-identical by construction).
    donor_ok = .false.
    if (use_donor .and. donor%theta_valid .and. allocated(donor%dep) .and. &
        allocated(donor%last_theta) .and. size(donor%last_theta) == size(theta)) then
      donor_ok = .true.
      if (.not. allocated(ws%mism_words) .or. size(ws%mism_words) /= donor%dep_words) then
        if (allocated(ws%mism_words)) deallocate(ws%mism_words)
        allocate(ws%mism_words(donor%dep_words))
      end if
      ws%mism_words = 0_c_int64_t
      do kk = 1, size(theta)
        if (donor%last_theta(kk) /= theta(kk)) then
          widx = (kk - 1) / 64 + 1
          if (widx <= donor%dep_words) &
            ws%mism_words(widx) = ior(ws%mism_words(widx), ishft(1_c_int64_t, mod(kk - 1, 64)))
        end if
      end do
    end if
    do i = 1, prog%nops
      ! Only libm-backed ops are worth copying, so test that first: most ops
      ! are cheap arithmetic and must not pay for the donor lookup.
      if (donor_ok) then
        if (op_expensive(prog%kind(i), prog%sub(i))) then
          reuse = .false.; dreg = 0
          if (allocated(prog%gid) .and. allocated(donor%reg_of_gid)) then
            if (prog%gid(i) >= 1 .and. prog%gid(i) <= size(donor%reg_of_gid)) then
              dreg = donor%reg_of_gid(prog%gid(i))
              if (dreg > 0) then
                if (donor%is_scal(dreg) .eqv. ws%is_scal(i)) then
                  reuse = .true.
                  do widx = 1, donor%dep_words
                    if (iand(donor%dep(widx, dreg), ws%mism_words(widx)) /= 0_c_int64_t) then
                      reuse = .false.; exit
                    end if
                  end do
                end if
              end if
            end if
          end if
          if (reuse) then
            if (ws%is_scal(i)) then
              ws%sval(i) = donor%sval(dreg)
            else if (m > 0) then
              ws%regs(:, i) = donor%regs(:, dreg)
            end if
            cycle
          end if
        end if
      end if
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
            if (m >= 16) then
              call c_sf_vec_exp(ws%regs, int((i - 1) * m, c_int64_t), &
                int((a - 1) * m, c_int64_t), int(m, c_int))
            else
              do r = 1, m; ws%regs(r, i) = exp(ws%regs(r, a)); end do
            end if
          case (UN_LOG)
            do r = 1, m; ws%regs(r, i) = log(ws%regs(r, a)); end do
          case (UN_SIN)
            if (m >= 16) then
              call c_sf_vec_sin(ws%regs, int((i - 1) * m, c_int64_t), &
                int((a - 1) * m, c_int64_t), int(m, c_int))
            else
              do r = 1, m; ws%regs(r, i) = sin(ws%regs(r, a)); end do
            end if
          case (UN_COS)
            if (m >= 16) then
              call c_sf_vec_cos(ws%regs, int((i - 1) * m, c_int64_t), &
                int((a - 1) * m, c_int64_t), int(m, c_int))
            else
              do r = 1, m; ws%regs(r, i) = cos(ws%regs(r, a)); end do
            end if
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
          case (UN_SIGN)
            do r = 1, m; ws%regs(r, i) = sign_sf(ws%regs(r, a)); end do
          case (UN_ERF)
            do r = 1, m; ws%regs(r, i) = erf(ws%regs(r, a)); end do
          case (UN_ERFC)
            do r = 1, m; ws%regs(r, i) = erfc(ws%regs(r, a)); end do
          case (UN_STEP)
            do r = 1, m; ws%regs(r, i) = step_sf(ws%regs(r, a)); end do
          case (UN_WRAP)
            do r = 1, m; ws%regs(r, i) = wrap_sf(ws%regs(r, a)); end do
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
          ! constant subexpressions are common: keep + - * / out of a call
          av = ws%sval(a); bv = ws%sval(b)
          select case (prog%sub(i))
          case (BIN_ADD); ws%sval(i) = av + bv
          case (BIN_SUB); ws%sval(i) = av - bv
          case (BIN_MUL); ws%sval(i) = av * bv
          case (BIN_DIV); ws%sval(i) = av / bv
          case default; ws%sval(i) = bin_scalar(prog%sub(i), av, bv)
          end select
        else if (m > 0) then
          if (ws%is_scal(a)) then
            av = ws%sval(a)
            call bin_sv(m, prog%sub(i), av, ws%regs(1, b), ws%regs(1, i))
          else if (ws%is_scal(b)) then
            bv = ws%sval(b)
            call bin_vs(m, prog%sub(i), ws%regs(1, a), bv, ws%regs(1, i))
          else
            call bin_vv(m, prog%sub(i), ws%regs(1, a), ws%regs(1, b), ws%regs(1, i))
          end if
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
    if (.not. allocated(ws%last_theta) .or. size(ws%last_theta) /= size(theta)) then
      if (allocated(ws%last_theta)) deallocate(ws%last_theta)
      allocate(ws%last_theta(size(theta)))
    end if
    ws%last_theta = theta
    ws%theta_valid = .true.
  end subroutine eval_tape

  subroutine eval_prog(ws, prog, xmat, theta, outmat)
    type(sf_workspace), intent(inout) :: ws
    type(sf_program), intent(in) :: prog
    real(real64), intent(in) :: xmat(:,:), theta(:)
    real(real64), intent(out) :: outmat(:,:)
    integer :: i, a
    call eval_tape(ws, prog, xmat, theta, ws, .false.)
    do i = 1, prog%nout
      a = prog%out_reg(i)
      if (ws%is_scal(a)) then
        outmat(:, i) = ws%sval(a)
      else
        outmat(:, i) = ws%regs(:, a)
      end if
    end do
  end subroutine eval_prog

  subroutine emit_col(ws, reg, dest)
    ! Copy register reg (length ws%m) into dest(1:ws%m).
    type(sf_workspace), intent(in) :: ws
    integer, intent(in) :: reg
    real(real64), intent(out) :: dest(:)
    integer :: r
    if (ws%is_scal(reg)) then
      do r = 1, ws%m; dest(r) = ws%sval(reg); end do
    else
      do r = 1, ws%m; dest(r) = ws%regs(r, reg); end do
    end if

  end subroutine emit_col

  subroutine emit_col_scaled(ws, reg, dest, w)
    type(sf_workspace), intent(in) :: ws
    integer, intent(in) :: reg
    real(real64), intent(out) :: dest(:)
    real(real64), intent(in) :: w(:)
    integer :: r
    if (ws%is_scal(reg)) then
      do r = 1, ws%m; dest(r) = ws%sval(reg) * w(r); end do
    else
      do r = 1, ws%m; dest(r) = ws%regs(r, reg) * w(r); end do
    end if

  end subroutine emit_col_scaled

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
    ! xmat is taken over by move_alloc when allocated (fit_one builds it
    ! once, at the right shape); the fallbacks keep the old copy semantics.
    real(real64), allocatable, intent(inout) :: xmat(:,:)
    real(real64), intent(in) :: y(:)
    real(real64), intent(in), optional :: w(:)
    logical, intent(in) :: has_w
    integer :: m
    prob%model => model
    prob%p = model%nparams
    prob%m = size(y)
    m = prob%m
    prob%has_w = has_w
    if (allocated(xmat) .and. size(xmat, 1) == m .and. size(xmat, 2) == model%nvars) then
      call move_alloc(xmat, prob%xmat)
    else
      allocate(prob%xmat(m, model%nvars))
      if (model%nvars > 0 .and. m > 0) prob%xmat = xmat(1:m, 1:model%nvars)
    end if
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
    ! Workspaces bind lazily on first use (see sf_problem); nothing to do here.
    prob%ws_f_ready = .false.; prob%ws_fj_ready = .false.
    prob%ws_fjn_ready = .false.; prob%ws_sep_ready = .false.
    ! nl_list is copied on demand by prob_jacobian_nonlin (VarPro only);
    ! copying it here would allocate on every fit for no benefit in the
    ! common MODE_FULL / no-linear path.
  end subroutine problem_init

  subroutine problem_free(prob)
    type(sf_problem), intent(inout) :: prob
    if (allocated(prob%xmat)) deallocate(prob%xmat)
    if (allocated(prob%y)) deallocate(prob%y)
    if (allocated(prob%y_eff)) deallocate(prob%y_eff)
    if (allocated(prob%raw_y)) deallocate(prob%raw_y)
    if (allocated(prob%w)) deallocate(prob%w)
    call ws_free(prob%ws_f); call ws_free(prob%ws_fj)
    call ws_free(prob%ws_fjn); call ws_free(prob%ws_sep)
    if (allocated(prob%nl_list)) deallocate(prob%nl_list)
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
    prob%ws_f_ready = .true.
  end subroutine ensure_ws_f

  subroutine ensure_ws_fj(prob)
    type(sf_problem), intent(inout) :: prob
    if (prob%ws_fj_ready) return
    call ws_init(prob%ws_fj, prob%model%prog_fj, prob%m)
    prob%ws_fj_ready = .true.
  end subroutine ensure_ws_fj

  subroutine ensure_ws_fjn(prob)
    type(sf_problem), intent(inout) :: prob
    if (prob%ws_fjn_ready) return
    call ws_init(prob%ws_fjn, prob%model%prog_fj_nonlin, prob%m)
    prob%ws_fjn_ready = .true.
  end subroutine ensure_ws_fjn

  subroutine ensure_ws_sep(prob)
    type(sf_problem), intent(inout) :: prob
    if (prob%ws_sep_ready) return
    call ws_init(prob%ws_sep, prob%model%prog_sep, prob%m)
    prob%ws_sep_ready = .true.
  end subroutine ensure_ws_sep

  subroutine prob_residual(prob, theta, out, sse)
    type(sf_problem), intent(inout) :: prob
    real(real64), intent(in) :: theta(:)
    real(real64), intent(inout) :: out(:)
    real(real64), intent(out) :: sse
    call ensure_ws_f(prob)
    if (.not. ws_theta_matches(prob%ws_f, theta)) then
      if (prob%ws_fj_ready .and. prob%ws_fj%theta_valid) then
        call eval_tape(prob%ws_f, prob%model%prog_f, prob%xmat, theta, prob%ws_fj, .true.)
      else if (prob%ws_sep_ready .and. prob%ws_sep%theta_valid) then
        call eval_tape(prob%ws_f, prob%model%prog_f, prob%xmat, theta, prob%ws_sep, .true.)
      else if (prob%ws_fjn_ready .and. prob%ws_fjn%theta_valid) then
        call eval_tape(prob%ws_f, prob%model%prog_f, prob%xmat, theta, prob%ws_fjn, .true.)
      else
        call eval_tape(prob%ws_f, prob%model%prog_f, prob%xmat, theta, prob%ws_f, .false.)
      end if
    end if
    call emit_col(prob%ws_f, prob%model%prog_f%out_reg(1), out)
    sse = prob_weighted_sse(prob, out)

  end subroutine prob_residual

  subroutine prob_jacobian(prob, theta, jac)
    type(sf_problem), intent(inout) :: prob
    real(real64), intent(in) :: theta(:)
    real(real64), intent(inout) :: jac(:,:)  ! (m,p)
    integer :: j
    call ensure_ws_fj(prob)
    if (.not. ws_theta_matches(prob%ws_fj, theta)) then
      if (prob%ws_f_ready .and. prob%ws_f%theta_valid) then
        call eval_tape(prob%ws_fj, prob%model%prog_fj, prob%xmat, theta, prob%ws_f, .true.)
      else if (prob%ws_sep_ready .and. prob%ws_sep%theta_valid) then
        call eval_tape(prob%ws_fj, prob%model%prog_fj, prob%xmat, theta, prob%ws_sep, .true.)
      else if (prob%ws_fjn_ready .and. prob%ws_fjn%theta_valid) then
        call eval_tape(prob%ws_fj, prob%model%prog_fj, prob%xmat, theta, prob%ws_fjn, .true.)
      else
        call eval_tape(prob%ws_fj, prob%model%prog_fj, prob%xmat, theta, prob%ws_fj, .false.)
      end if
    end if
    if (prob%has_w) then
      do j = 1, prob%p
        call emit_col_scaled(prob%ws_fj, prob%model%prog_fj%out_reg(j + 1), jac(:, j), prob%w)
      end do
    else
      do j = 1, prob%p
        call emit_col(prob%ws_fj, prob%model%prog_fj%out_reg(j + 1), jac(:, j))
      end do
    end if

  end subroutine prob_jacobian

  subroutine prob_jacobian_nonlin(prob, theta, out)
    type(sf_problem), intent(inout) :: prob
    real(real64), intent(in) :: theta(:)
    real(real64), intent(inout) :: out(:,:)  ! (m, n_nonlin)
    integer :: k, nn
    if (.not. allocated(prob%nl_list)) prob%nl_list = prob%model%nonlin
    nn = size(prob%nl_list)
    if (prob%model%has_fj_nonlin) then
      call ensure_ws_fjn(prob)
      if (.not. ws_theta_matches(prob%ws_fjn, theta)) then
        if (prob%ws_sep_ready .and. prob%ws_sep%theta_valid) then
          call eval_tape(prob%ws_fjn, prob%model%prog_fj_nonlin, prob%xmat, theta, &
            prob%ws_sep, .true.)
        else if (prob%ws_fj_ready .and. prob%ws_fj%theta_valid) then
          call eval_tape(prob%ws_fjn, prob%model%prog_fj_nonlin, prob%xmat, theta, &
            prob%ws_fj, .true.)
        else if (prob%ws_f_ready .and. prob%ws_f%theta_valid) then
          call eval_tape(prob%ws_fjn, prob%model%prog_fj_nonlin, prob%xmat, theta, &
            prob%ws_f, .true.)
        else
          call eval_tape(prob%ws_fjn, prob%model%prog_fj_nonlin, prob%xmat, theta, &
            prob%ws_fjn, .false.)
        end if
      end if
      if (prob%has_w) then
        do k = 1, nn
          call emit_col_scaled(prob%ws_fjn, prob%model%prog_fj_nonlin%out_reg(k), &
            out(:, k), prob%w)
        end do
      else
        do k = 1, nn
          call emit_col(prob%ws_fjn, prob%model%prog_fj_nonlin%out_reg(k), out(:, k))
        end do
      end if
    else
      call ensure_ws_fj(prob)
      if (.not. ws_theta_matches(prob%ws_fj, theta)) then
        if (prob%ws_sep_ready .and. prob%ws_sep%theta_valid) then
          call eval_tape(prob%ws_fj, prob%model%prog_fj, prob%xmat, theta, prob%ws_sep, .true.)
        else if (prob%ws_f_ready .and. prob%ws_f%theta_valid) then
          call eval_tape(prob%ws_fj, prob%model%prog_fj, prob%xmat, theta, prob%ws_f, .true.)
        else
          call eval_tape(prob%ws_fj, prob%model%prog_fj, prob%xmat, theta, prob%ws_fj, .false.)
        end if
      end if
      if (prob%has_w) then
        do k = 1, nn
          call emit_col_scaled(prob%ws_fj, &
            prob%model%prog_fj%out_reg(prob%nl_list(k) + 2), out(:, k), prob%w)
        end do
      else
        do k = 1, nn
          call emit_col(prob%ws_fj, prob%model%prog_fj%out_reg(prob%nl_list(k) + 2), out(:, k))
        end do
      end if
    end if

  end subroutine prob_jacobian_nonlin

  subroutine prob_sep_target(prob, theta, target, phi)
    type(sf_problem), intent(inout) :: prob
    real(real64), intent(in) :: theta(:)
    real(real64), intent(out) :: target(:)
    real(real64), intent(inout) :: phi(:,:)  ! (m, k)
    integer :: k, kk, reg1, r
    kk = size(prob%model%linear)
    call ensure_ws_sep(prob)
    if (.not. ws_theta_matches(prob%ws_sep, theta)) then
      if (prob%ws_fj_ready .and. ws_theta_matches(prob%ws_fj, theta)) then
        call eval_tape(prob%ws_sep, prob%model%prog_sep, prob%xmat, theta, prob%ws_fj, .true.)
      else if (prob%ws_f_ready .and. ws_theta_matches(prob%ws_f, theta)) then
        call eval_tape(prob%ws_sep, prob%model%prog_sep, prob%xmat, theta, prob%ws_f, .true.)
      else if (prob%ws_fjn_ready .and. ws_theta_matches(prob%ws_fjn, theta)) then
        call eval_tape(prob%ws_sep, prob%model%prog_sep, prob%xmat, theta, prob%ws_fjn, .true.)
      else
        call eval_tape(prob%ws_sep, prob%model%prog_sep, prob%xmat, theta, prob%ws_sep, .false.)
      end if
    end if
    reg1 = prob%model%prog_sep%out_reg(1)
    if (prob%has_w) then
      if (prob%ws_sep%is_scal(reg1)) then
        do r = 1, prob%m
          target(r) = weighted_diff(prob%raw_y(r), prob%ws_sep%sval(reg1), prob%w(r))
        end do
      else
        do r = 1, prob%m
          target(r) = weighted_diff(prob%raw_y(r), prob%ws_sep%regs(r, reg1), prob%w(r))
        end do
      end if
      do k = 1, kk
        call emit_col_scaled(prob%ws_sep, prob%model%prog_sep%out_reg(k + 1), phi(:, k), prob%w)
      end do
    else
      if (prob%ws_sep%is_scal(reg1)) then
        do r = 1, prob%m
          target(r) = prob%y_eff(r) - prob%ws_sep%sval(reg1)
        end do
      else
        do r = 1, prob%m
          target(r) = prob%y_eff(r) - prob%ws_sep%regs(r, reg1)
        end do
      end if
      do k = 1, kk
        call emit_col(prob%ws_sep, prob%model%prog_sep%out_reg(k + 1), phi(:, k))
      end do
    end if
  end subroutine prob_sep_target


end module sf_eval
