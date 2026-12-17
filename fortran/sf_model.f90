! Shared types and scalar special functions for the symbfitrs Fortran core.
module sf_model
  use iso_fortran_env, only: real64, int64
  use iso_c_binding, only: c_int64_t, c_double
  implicit none
  private

  real(real64), parameter, public :: RANK_RTOL_CONST = 2.220446049250313e-16_real64
  real(real64), parameter, public :: FTOL_CONST = 1.0e-12_real64
  real(real64), parameter, public :: XTOL_CONST = 1.0e-12_real64
  real(real64), parameter, public :: GTOL_CONST = 1.0e-15_real64
  real(real64), parameter, public :: TAU_CONST = 1.0e-3_real64
  real(real64), parameter, public :: LOSS_FLOOR_CONST = 1.0e-32_real64
  real(real64), parameter, public :: LAMBDA_CEIL_CONST = 1.0e32_real64
  real(real64), parameter, public :: POWI_MAX_CONST = 64.0_real64
  real(real64), parameter, public :: PI_CONST = 3.14159265358979323846264338327950288_real64
  real(real64), parameter, public :: SQRT_PI_CONST = 1.7724538509055160272981674833411462_real64

  integer, parameter, public :: OP_CONST = 1, OP_VAR = 2, OP_PARAM = 3, OP_UN = 4, &
    OP_BIN = 5, OP_POWI = 6, OP_SELECT = 7
  ! unary codes
  integer, parameter, public :: UN_NEG = 1, UN_SQRT = 2, UN_EXP = 3, UN_LOG = 4, UN_SIN = 5, &
    UN_COS = 6, UN_TAN = 7, UN_TANH = 8, UN_SINH = 9, UN_COSH = 10, UN_ATAN = 11, &
    UN_ASIN = 12, UN_ACOS = 13, UN_ABS = 14, UN_SIGN = 15, UN_ERF = 16, UN_ERFC = 17, &
    UN_STEP = 18, UN_WRAP = 19
  ! binary codes
  integer, parameter, public :: BIN_ADD = 1, BIN_SUB = 2, BIN_MUL = 3, BIN_MULZ = 4, &
    BIN_DIV = 5, BIN_POW = 6, BIN_MAX = 7, BIN_MIN = 8, BIN_ATAN2 = 9, BIN_EXPWERFC = 10, &
    BIN_LT = 11, BIN_LE = 12

  integer, parameter, public :: ST_CONVERGED = 0, ST_STALLED = 1, ST_DEADLINE = 2, ST_FAILURE = 3
  integer, parameter, public :: RS_NONE = 0, RS_FTOL = 1, RS_XTOL = 2, RS_GTOL = 3, &
    RS_EXACT = 4, RS_LINEAR = 5

  integer, parameter, public :: SHAPE_PEAK = 0, SHAPE_CHIRP = 1, SHAPE_AM = 2
  integer, parameter, public :: ROLE_NONE = -1

  type, public :: sf_program
    integer :: nops = 0
    integer, allocatable :: kind(:)   ! OP_*
    integer, allocatable :: sub(:)    ! un/bin code, var/param index, powi exponent
    integer, allocatable :: a(:), b(:), c(:)
    real(real64), allocatable :: konst(:)
    integer, allocatable :: gid(:)    ! graph node id (1-based) per register
    integer :: nout = 0
    integer, allocatable :: out_reg(:)
    ! Per-register scalar flag, computed once at compile (build_program):
    ! depends only on the program, not on m, so workspaces alias it instead
    ! of re-propagating it on every fit / evaluate.
    logical, allocatable :: is_scal(:)
  contains
    procedure :: free => program_free
  end type sf_program

  type, public :: sf_detected
    logical :: has = .false.
    logical :: is_sin = .false.
    logical :: offset = .false.
    integer, allocatable :: slots(:)  ! 0-based parameter indices, program order
  end type sf_detected

  type, public :: sf_shape
    logical :: has = .false.
    integer :: kind = -1
    integer :: roles(5) = ROLE_NONE  ! 0-based parameter indices; ROLE_NONE = absent
    real(real64) :: alpha(2) = 0.0_real64
  end type sf_shape

  type, public :: sf_model_state
    integer :: nparams = 0
    integer :: nvars = 0
    character(len=:), allocatable :: params(:)
    character(len=:), allocatable :: variables(:)
    integer, allocatable :: linear(:)  ! 0-based parameter indices
    integer, allocatable :: nonlin(:)  ! 0-based complement of linear, ascending
    ! tanh root gate for the p>=16 start estimator, detected once at compile
    ! (was re-walked over prog_f on every fit)
    logical :: tanh_has = .false.
    real(real64) :: tanh_sign = 1.0_real64
    type(sf_program) :: prog_f, prog_fj
    type(sf_program) :: prog_fj_nonlin
    logical :: has_fj_nonlin = .false.
    type(sf_program) :: prog_sep
    logical :: has_sep = .false.
    type(sf_detected) :: spectral
    type(sf_shape) :: shape
    ! last fit history (for the C ABI history copy-out)
    integer :: hist_n = 0
    real(real64), allocatable :: hist_t(:), hist_loss(:)
  end type sf_model_state

  public :: program_free, erfcx_sf, expwerfc_sf, sign_sf, step_sf, wrap_sf
  public :: un_scalar, bin_scalar, powi_scalar, is_finite, inf_value
  public :: mono_now_ns, mono_now_seconds

contains

  integer(int64) function mono_now_ns() result(ns)
    interface
      integer(c_int64_t) function c_sf_mono_now_ns() bind(C, name="sf_mono_now_ns")
        import c_int64_t
      end function c_sf_mono_now_ns
    end interface
    ns = int(c_sf_mono_now_ns(), int64)
  end function mono_now_ns

  real(real64) function mono_now_seconds() result(s)
    interface
      real(c_double) function c_sf_mono_now_seconds() bind(C, name="sf_mono_now_seconds")
        import c_double
      end function c_sf_mono_now_seconds
    end interface
    s = real(c_sf_mono_now_seconds(), real64)
  end function mono_now_seconds

  real(real64) function inf_value() result(v)
    integer(int64) :: bits
    bits = int(z'7FF0000000000000', int64)
    v = transfer(bits, v)
  end function inf_value

  subroutine program_free(self)
    class(sf_program), intent(inout) :: self
    if (allocated(self%kind)) deallocate(self%kind)
    if (allocated(self%sub)) deallocate(self%sub)
    if (allocated(self%a)) deallocate(self%a)
    if (allocated(self%b)) deallocate(self%b)
    if (allocated(self%c)) deallocate(self%c)
    if (allocated(self%konst)) deallocate(self%konst)
    if (allocated(self%gid)) deallocate(self%gid)
    if (allocated(self%out_reg)) deallocate(self%out_reg)
    if (allocated(self%is_scal)) deallocate(self%is_scal)
    self%nops = 0
    self%nout = 0
  end subroutine program_free

  logical function is_finite(x) result(r)
    real(real64), intent(in) :: x
    r = (x == x) .and. (x <= huge(1.0_real64)) .and. (x >= -huge(1.0_real64))
  end function is_finite

  real(real64) function erfcx_sf(x) result(r)
    real(real64), intent(in) :: x
    integer :: n, terms
    real(real64) :: k
    if (x < 2.0_real64) then
      r = exp(x * x) * erfc(x)
      return
    end if
    k = x
    if (x >= 8.0_real64) then
      terms = 12
    else
      terms = 80
    end if
    do n = terms, 1, -1
      k = x + (real(n, real64) * 0.5_real64) / k
    end do
    r = 1.0_real64 / (SQRT_PI_CONST * k)
  end function erfcx_sf

  real(real64) function expwerfc_sf(a, b) result(r)
    real(real64), intent(in) :: a, b
    if (b >= 0.0_real64) then
      r = exp(a - b * b) * erfcx_sf(b)
    else
      r = exp(a) * erfc(b)
    end if
  end function expwerfc_sf

  real(real64) function sign_sf(x) result(r)
    real(real64), intent(in) :: x
    if (x == 0.0_real64) then
      r = 0.0_real64
    else if (.not. (x == x)) then
      r = x
    else if (x > 0.0_real64) then
      r = 1.0_real64
    else
      r = -1.0_real64
    end if
  end function sign_sf

  real(real64) function step_sf(x) result(r)
    real(real64), intent(in) :: x
    if (.not. (x == x)) then
      r = x
    else if (x >= 0.0_real64) then
      r = 1.0_real64
    else
      r = 0.0_real64
    end if
  end function step_sf

  real(real64) function wrap_sf(x) result(r)
    real(real64), intent(in) :: x
    real(real64) :: y, tau
    tau = 2.0_real64 * PI_CONST
    if (.not. is_finite(x)) then
      r = atan2(sin(x), cos(x))
      return
    end if
    y = x - tau * floor((x + PI_CONST) / tau)
    if (abs(x) <= 1.0e6_real64 .and. y >= -PI_CONST .and. y < PI_CONST) then
      r = y
    else
      r = atan2(sin(x), cos(x))
    end if
  end function wrap_sf

  real(real64) function un_scalar(op, x) result(r)
    integer, intent(in) :: op
    real(real64), intent(in) :: x
    select case (op)
    case (UN_NEG); r = -x
    case (UN_SQRT); r = sqrt(x)
    case (UN_EXP); r = exp(x)
    case (UN_LOG); r = log(x)
    case (UN_SIN); r = sin(x)
    case (UN_COS); r = cos(x)
    case (UN_TAN); r = tan(x)
    case (UN_TANH); r = tanh(x)
    case (UN_SINH); r = sinh(x)
    case (UN_COSH); r = cosh(x)
    case (UN_ATAN); r = atan(x)
    case (UN_ASIN); r = asin(x)
    case (UN_ACOS); r = acos(x)
    case (UN_ABS); r = abs(x)
    case (UN_SIGN); r = sign_sf(x)
    case (UN_ERF); r = erf(x)
    case (UN_ERFC); r = erfc(x)
    case (UN_STEP); r = step_sf(x)
    case (UN_WRAP); r = wrap_sf(x)
    case default; r = x
    end select
  end function un_scalar

  real(real64) function bin_scalar(op, a, b) result(r)
    integer, intent(in) :: op
    real(real64), intent(in) :: a, b
    select case (op)
    case (BIN_ADD); r = a + b
    case (BIN_SUB); r = a - b
    case (BIN_MUL); r = a * b
    case (BIN_MULZ); if (a == 0.0_real64) then; r = 0.0_real64; else; r = a * b; end if
    case (BIN_DIV); r = a / b
    case (BIN_POW); r = a**b
    case (BIN_MAX)
      if (.not. (a == a)) then; r = b
      else if (.not. (b == b)) then; r = a
      else; r = max(a, b); end if
    case (BIN_MIN)
      if (.not. (a == a)) then; r = b
      else if (.not. (b == b)) then; r = a
      else; r = min(a, b); end if
    case (BIN_ATAN2); r = atan2(a, b)
    case (BIN_EXPWERFC); r = expwerfc_sf(a, b)
    case (BIN_LT)
      if (.not. (a == a) .or. .not. (b == b)) then; r = a / a + b / b
      else if (a < b) then; r = 1.0_real64; else; r = 0.0_real64; end if
    case (BIN_LE)
      if (.not. (a == a) .or. .not. (b == b)) then; r = a / a + b / b
      else if (a <= b) then; r = 1.0_real64; else; r = 0.0_real64; end if
    case default; r = a
    end select
  end function bin_scalar

  real(real64) function powi_scalar(x, n) result(r)
    real(real64), intent(in) :: x
    integer, intent(in) :: n
    if (n == 2) then
      r = x * x
    else if (n == 3) then
      r = x * x * x
    else if (n == -1) then
      r = 1.0_real64 / x
    else if (n == -2) then
      r = 1.0_real64 / (x * x)
    else
      r = x**n
    end if
  end function powi_scalar

end module sf_model
