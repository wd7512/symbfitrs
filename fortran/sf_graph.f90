! Expression DAG (hash-consed), parser, symbolic differentiation, program
! building, and compile-time structure detection (spectral / shape).
module sf_graph
  use sf_model
  use iso_fortran_env, only: real64, int64
  implicit none
  private

  integer, parameter, public :: TOK_NUM = 1, TOK_NAME = 2, TOK_CMP = 3, TOK_OP = 4

  type, public :: sf_graph_t
    integer :: n = 0
    integer :: cap = 0
    integer, allocatable :: kind(:), sub(:), a(:), b(:), c(:)
    real(real64), allocatable :: konst(:)
    ! hash-consing index: open addressing, 0 = empty, else 1-based node index
    integer, allocatable :: slot(:)
  end type sf_graph_t

  type, public :: sf_parser
    integer :: ntok = 0
    integer, allocatable :: tkind(:)
    real(real64), allocatable :: tval(:)
    character(len=128), allocatable :: tname(:)
    character(len=1), allocatable :: tch(:)
    logical, allocatable :: tinc(:)
    integer :: pos = 1  ! next token (1-based)
    type(sf_graph_t), pointer :: g => null()
    character(len=128), allocatable :: vars(:)
    integer :: nvars = 0
    character(len=128), allocatable :: params(:)
    integer :: nparams = 0
    integer :: pcap = 0
    logical :: fixed = .false.
    logical :: failed = .false.
    character(len=512) :: err = ""
  end type sf_parser

  public :: graph_init, graph_add, graph_const, graph_konst, graph_un, graph_select, graph_neg
  public :: graph_bin, graph_powi, graph_diff, graph_zeroed, graph_linear_params
  public :: build_program, lex_expr, parser_init, parser_expression, parser_fail, parser_free
  public :: detect_spectral_prog, detect_shape_prog

contains

  subroutine graph_init(g)
    type(sf_graph_t), intent(inout) :: g
    g%n = 0
    g%cap = 64
    allocate(g%kind(g%cap), g%sub(g%cap), g%a(g%cap), g%b(g%cap), g%c(g%cap), g%konst(g%cap))
    if (allocated(g%slot)) deallocate(g%slot)
    allocate(g%slot(0:4 * g%cap - 1))  ! power of two, load factor <= 1/4
    g%slot = 0
  end subroutine graph_init

  subroutine graph_grow(g)
    type(sf_graph_t), intent(inout) :: g
    integer, allocatable :: ik(:), isub(:), ia(:), ib(:), ic(:)
    real(real64), allocatable :: kk(:)
    integer :: ncap
    ncap = max(1, 2 * g%cap)
    allocate(ik(ncap), isub(ncap), ia(ncap), ib(ncap), ic(ncap), kk(ncap))
    ik(1:g%n) = g%kind(1:g%n); isub(1:g%n) = g%sub(1:g%n)
    ia(1:g%n) = g%a(1:g%n); ib(1:g%n) = g%b(1:g%n); ic(1:g%n) = g%c(1:g%n)
    kk(1:g%n) = g%konst(1:g%n)
    call move_alloc(ik, g%kind); call move_alloc(isub, g%sub)
    call move_alloc(ia, g%a); call move_alloc(ib, g%b); call move_alloc(ic, g%c)
    call move_alloc(kk, g%konst)
    g%cap = ncap
    call graph_rehash(g)
  end subroutine graph_grow

  subroutine graph_rehash(g)
    type(sf_graph_t), intent(inout) :: g
    integer :: i, h, mask
    deallocate(g%slot)
    allocate(g%slot(0:4 * g%cap - 1))
    g%slot = 0
    mask = size(g%slot) - 1
    do i = 1, g%n
      h = node_hash(g%kind(i), g%sub(i), g%a(i), g%b(i), g%c(i), g%konst(i), mask)
      do while (g%slot(h) /= 0)
        h = iand(h + 1, mask)
      end do
      g%slot(h) = i
    end do
  end subroutine graph_rehash

  ! Bucket of a node. Constants hash their bits (the caller has already
  ! folded -0.0 into 0.0), other nodes their operands, matching the equality
  ! test in graph_add.
  integer function node_hash(kind, sub, a, b, c, v, mask) result(h)
    integer, intent(in) :: kind, sub, a, b, c, mask
    real(real64), intent(in) :: v
    integer(int64), parameter :: low = int(z'FFFFF', int64), mul = 2654435761_int64
    integer(int64) :: x, bits
    x = int(kind, int64)
    if (kind == OP_CONST) then
      bits = transfer(v, bits)
      x = mix(x, iand(bits, low))
      x = mix(x, iand(ishft(bits, -20), low))
      x = mix(x, iand(ishft(bits, -40), low))
    else
      x = mix(x, int(sub, int64))
      x = mix(x, int(a, int64))
      x = mix(x, int(b, int64))
      x = mix(x, int(c, int64))
    end if
    h = int(iand(ishft(x, -8), int(mask, int64)))
  contains
    pure integer(int64) function mix(acc, value) result(out)
      integer(int64), intent(in) :: acc, value
      ! acc stays below 2**31, so the product cannot overflow int64
      out = iand(ieor(acc, value) * mul, int(z'7FFFFFFF', int64))
    end function mix
  end function node_hash

  logical function const_eq(x, y) result(r)
    real(real64), intent(in) :: x, y
    integer(int64) :: bx, by
    if (x == 0.0_real64 .and. y == 0.0_real64) then
      r = .true.; return
    end if
    bx = transfer(x, bx); by = transfer(y, by)
    r = (bx == by)
  end function const_eq

  ! kind/sub/a/b/c operands are 0-based node ids; konst used for OP_CONST.
  integer function graph_add(g, kind, sub, a, b, c, val) result(id)
    type(sf_graph_t), intent(inout) :: g
    integer, intent(in) :: kind, sub, a, b, c
    real(real64), intent(in) :: val
    integer :: i, h, mask
    real(real64) :: v
    v = val
    if (kind == OP_CONST .and. v == 0.0_real64) v = 0.0_real64
    if (g%n >= g%cap) call graph_grow(g)
    mask = size(g%slot) - 1
    h = node_hash(kind, sub, a, b, c, v, mask)
    do while (g%slot(h) /= 0)
      i = g%slot(h)
      if (g%kind(i) == kind) then
        if (kind == OP_CONST) then
          if (const_eq(g%konst(i), v)) then; id = i - 1; return; end if
        else if (g%sub(i) == sub .and. g%a(i) == a .and. g%b(i) == b .and. g%c(i) == c) then
          id = i - 1; return
        end if
      end if
      h = iand(h + 1, mask)
    end do
    g%n = g%n + 1
    g%slot(h) = g%n
    id = g%n - 1
    g%kind(g%n) = kind; g%sub(g%n) = sub; g%a(g%n) = a; g%b(g%n) = b; g%c(g%n) = c
    g%konst(g%n) = v
  end function graph_add

  integer function graph_const(g, v) result(id)
    type(sf_graph_t), intent(inout) :: g
    real(real64), intent(in) :: v
    real(real64) :: vv
    vv = v
    if (vv == 0.0_real64) vv = 0.0_real64
    id = graph_add(g, OP_CONST, 0, 0, 0, 0, vv)
  end function graph_const

  real(real64) function graph_konst(g, id) result(v)
    type(sf_graph_t), intent(in) :: g
    integer, intent(in) :: id
    if (id >= 0 .and. id < g%n .and. g%kind(id + 1) == OP_CONST) then
      v = g%konst(id + 1)
    else
      v = 0.0_real64
    end if
  end function graph_konst

  logical function graph_is_konst(g, id) result(r)
    type(sf_graph_t), intent(in) :: g
    integer, intent(in) :: id
    r = id >= 0 .and. id < g%n .and. g%kind(id + 1) == OP_CONST
  end function graph_is_konst

  integer function graph_un(g, op, a) result(id)
    type(sf_graph_t), intent(inout) :: g
    integer, intent(in) :: op, a
    real(real64) :: ka
    if (graph_is_konst(g, a)) then
      ka = graph_konst(g, a)
      id = graph_const(g, un_scalar(op, ka)); return
    end if
    if (op == UN_NEG) then
      if (g%kind(a + 1) == OP_UN .and. g%sub(a + 1) == UN_NEG) then
        id = g%a(a + 1); return
      end if
    end if
    id = graph_add(g, OP_UN, op, a, 0, 0, 0.0_real64)
  end function graph_un

  integer function graph_neg(g, a) result(id)
    type(sf_graph_t), intent(inout) :: g
    integer, intent(in) :: a
    id = graph_un(g, UN_NEG, a)
  end function graph_neg

  integer function graph_select(g, c, a, b) result(id)
    type(sf_graph_t), intent(inout) :: g
    integer, intent(in) :: c, a, b
    real(real64) :: kc
    if (graph_is_konst(g, c)) then
      kc = graph_konst(g, c)
      if (kc == 0.0_real64) then; id = b; return; end if
      if (.not. (kc == kc)) then; id = c; return; end if
      id = a; return
    end if
    if (g%kind(c + 1) == OP_BIN .and. (g%sub(c + 1) == BIN_LT .or. g%sub(c + 1) == BIN_LE)) then
      if (graph_is_konst(g, a) .and. graph_konst(g, a) == 1.0_real64 .and. &
          graph_is_konst(g, b) .and. graph_konst(g, b) == 0.0_real64) then
        id = c; return
      end if
    end if
    id = graph_add(g, OP_SELECT, 0, c, a, b, 0.0_real64)
  end function graph_select

  integer function graph_powi(g, a, n) result(id)
    type(sf_graph_t), intent(inout) :: g
    integer, intent(in) :: a, n
    if (n == 0) then; id = graph_const(g, 1.0_real64); return; end if
    if (n == 1) then; id = a; return; end if
    if (graph_is_konst(g, a)) then
      id = graph_const(g, powi_scalar(graph_konst(g, a), n)); return
    end if
    id = graph_add(g, OP_POWI, n, a, 0, 0, 0.0_real64)
  end function graph_powi

  integer function graph_bin(g, op, a, b) result(id)
    type(sf_graph_t), intent(inout) :: g
    integer, intent(in) :: op, a, b
    logical :: ha, hb
    real(real64) :: ka, kb
    integer :: t, aa, bb
    ha = graph_is_konst(g, a); hb = graph_is_konst(g, b)
    if (ha) ka = graph_konst(g, a)
    if (hb) kb = graph_konst(g, b)
    if (ha .and. hb) then
      id = graph_const(g, bin_scalar(op, ka, kb)); return
    end if
    if (op == BIN_ADD .and. ha .and. ka == 0.0_real64) then; id = b; return; end if
    if ((op == BIN_ADD .or. op == BIN_SUB) .and. hb .and. kb == 0.0_real64) then
      id = a; return
    end if
    if (op == BIN_SUB .and. ha .and. ka == 0.0_real64) then
      id = graph_neg(g, b); return
    end if
    if (op == BIN_SUB .and. a == b) then; id = graph_const(g, 0.0_real64); return; end if
    if ((op == BIN_MUL .or. op == BIN_MULZ) .and. ((ha .and. ka == 0.0_real64) .or. &
        (hb .and. kb == 0.0_real64))) then
      id = graph_const(g, 0.0_real64); return
    end if
    if (op == BIN_MUL .and. ha .and. ka == 1.0_real64) then; id = b; return; end if
    if (op == BIN_MUL .and. hb .and. kb == 1.0_real64) then; id = a; return; end if
    if (op == BIN_MUL .and. ha .and. ka == -1.0_real64) then
      id = graph_neg(g, b); return
    end if
    if (op == BIN_MUL .and. hb .and. kb == -1.0_real64) then
      id = graph_neg(g, a); return
    end if
    if (op == BIN_DIV .and. ha .and. ka == 0.0_real64) then
      id = graph_const(g, 0.0_real64); return
    end if
    if (op == BIN_DIV .and. hb .and. kb == 1.0_real64) then; id = a; return; end if
    if (op == BIN_DIV .and. hb .and. kb == -1.0_real64) then
      id = graph_neg(g, a); return
    end if
    if (op == BIN_POW) then
      if (hb) then
        if (kb == floor(kb) .and. abs(kb) <= POWI_MAX_CONST) then
          id = graph_powi(g, a, int(kb)); return
        end if
        if (kb == 0.5_real64) then
          id = graph_un(g, UN_SQRT, a); return
        end if
      end if
    end if
    aa = a; bb = b
    if ((op == BIN_ADD .or. op == BIN_MUL .or. op == BIN_MAX .or. op == BIN_MIN) .and. bb < aa) then
      t = aa; aa = bb; bb = t
    end if
    id = graph_add(g, OP_BIN, op, aa, bb, 0, 0.0_real64)
  end function graph_bin

  ! memo helpers (open lists)
  subroutine memo_put(keys, vals, n, key, val)
    integer, allocatable, intent(inout) :: keys(:), vals(:)
    integer, intent(inout) :: n
    integer, intent(in) :: key, val
    integer, allocatable :: nk(:), nv(:)
    integer :: i
    do i = 1, n
      if (keys(i) == key) then; vals(i) = val; return; end if
    end do
    if (.not. allocated(keys)) then
      allocate(keys(16), vals(16))
    else if (n >= size(keys)) then
      allocate(nk(2 * size(keys)), nv(2 * size(keys)))
      nk(1:n) = keys(1:n); nv(1:n) = vals(1:n)
      call move_alloc(nk, keys); call move_alloc(nv, vals)
    end if
    n = n + 1
    keys(n) = key; vals(n) = val
  end subroutine memo_put

  logical function memo_get(keys, vals, n, key, val) result(found)
    integer, allocatable, intent(in) :: keys(:), vals(:)
    integer, intent(in) :: n, key
    integer, intent(out) :: val
    integer :: i
    found = .false.; val = 0
    if (.not. allocated(keys)) return
    do i = 1, n
      if (keys(i) == key) then; val = vals(i); found = .true.; return; end if
    end do
  end function memo_get

  integer function graph_un_deriv(g, op, a, f) result(id)
    type(sf_graph_t), intent(inout) :: g
    integer, intent(in) :: op, a, f
    integer :: one, tmp
    real(real64) :: kk
    one = graph_const(g, 1.0_real64)
    select case (op)
    case (UN_NEG); id = graph_const(g, -1.0_real64)
    case (UN_SQRT)
      tmp = graph_bin(g, BIN_MUL, graph_const(g, 2.0_real64), f)
      id = graph_bin(g, BIN_DIV, one, tmp)
    case (UN_EXP); id = f
    case (UN_LOG); id = graph_bin(g, BIN_DIV, one, a)
    case (UN_SIN); id = graph_un(g, UN_COS, a)
    case (UN_COS); id = graph_neg(g, graph_un(g, UN_SIN, a))
    case (UN_TAN)
      tmp = graph_powi(g, graph_un(g, UN_COS, a), 2)
      id = graph_bin(g, BIN_DIV, one, tmp)
    case (UN_TANH)
      tmp = graph_powi(g, f, 2)
      id = graph_bin(g, BIN_SUB, one, tmp)
    case (UN_SINH); id = graph_un(g, UN_COSH, a)
    case (UN_COSH); id = graph_un(g, UN_SINH, a)
    case (UN_ATAN)
      tmp = graph_bin(g, BIN_ADD, one, graph_powi(g, a, 2))
      id = graph_bin(g, BIN_DIV, one, tmp)
    case (UN_ASIN, UN_ACOS)
      tmp = graph_bin(g, BIN_SUB, one, graph_powi(g, a, 2))
      tmp = graph_bin(g, BIN_DIV, one, graph_un(g, UN_SQRT, tmp))
      if (op == UN_ASIN) then; id = tmp; else; id = graph_neg(g, tmp); end if
    case (UN_ABS); id = graph_un(g, UN_SIGN, a)
    case (UN_SIGN, UN_STEP); id = graph_const(g, 0.0_real64)
    case (UN_WRAP); id = one
    case (UN_ERF, UN_ERFC)
      if (op == UN_ERF) then; kk = 2.0_real64 / sqrt(PI_CONST)
      else; kk = -2.0_real64 / sqrt(PI_CONST); end if
      tmp = graph_un(g, UN_EXP, graph_neg(g, graph_powi(g, a, 2)))
      id = graph_bin(g, BIN_MUL, graph_const(g, kk), tmp)
    case default; id = graph_const(g, 0.0_real64)
    end select
  end function graph_un_deriv

  integer function graph_special_deriv(g, op, a, b, da, db, f) result(id)
    type(sf_graph_t), intent(inout) :: g
    integer, intent(in) :: op, a, b, da, db, f
    integer :: b2, num, den, slope
    b2 = graph_powi(g, b, 2)
    if (op == BIN_ATAN2) then
      num = graph_bin(g, BIN_SUB, graph_bin(g, BIN_MUL, b, da), graph_bin(g, BIN_MUL, a, db))
      den = graph_bin(g, BIN_ADD, graph_powi(g, a, 2), b2)
      id = graph_bin(g, BIN_DIV, num, den)
    else
      slope = graph_bin(g, BIN_MUL, graph_const(g, -2.0_real64 / sqrt(PI_CONST)), &
        graph_un(g, UN_EXP, graph_bin(g, BIN_SUB, a, b2)))
      id = graph_bin(g, BIN_ADD, graph_bin(g, BIN_MUL, f, da), graph_bin(g, BIN_MUL, slope, db))
    end if
  end function graph_special_deriv

  integer function graph_bin_deriv(g, op, a, b, da, db, f) result(id)
    type(sf_graph_t), intent(inout) :: g
    integer, intent(in) :: op, a, b, da, db, f
    integer :: x, y, s, d, tmp
    if (op == BIN_LT .or. op == BIN_LE) then
      id = graph_const(g, 0.0_real64); return
    else if (op == BIN_ADD) then
      id = graph_bin(g, BIN_ADD, da, db); return
    else if (op == BIN_SUB) then
      id = graph_bin(g, BIN_SUB, da, db); return
    else if (op == BIN_MUL .or. op == BIN_MULZ) then
      id = graph_bin(g, BIN_ADD, graph_bin(g, BIN_MUL, da, b), graph_bin(g, BIN_MUL, a, db))
      return
    else if (op == BIN_DIV) then
      tmp = graph_bin(g, BIN_MULZ, f, db)
      id = graph_bin(g, BIN_DIV, graph_bin(g, BIN_SUB, da, tmp), b); return
    else if (op == BIN_POW) then
      if (graph_is_konst(g, db) .and. graph_konst(g, db) == 0.0_real64) then
        x = graph_const(g, 0.0_real64)
      else
        x = graph_bin(g, BIN_MUL, db, graph_un(g, UN_LOG, a))
      end if
      if (graph_is_konst(g, da) .and. graph_konst(g, da) == 0.0_real64) then
        y = graph_const(g, 0.0_real64)
      else
        y = graph_bin(g, BIN_DIV, graph_bin(g, BIN_MUL, b, da), a)
      end if
      id = graph_bin(g, BIN_MULZ, f, graph_bin(g, BIN_ADD, x, y)); return
    else if (op == BIN_ATAN2 .or. op == BIN_EXPWERFC) then
      id = graph_special_deriv(g, op, a, b, da, db, f); return
    else if (op == BIN_MAX .or. op == BIN_MIN) then
      if (op == BIN_MAX) then; d = graph_bin(g, BIN_SUB, a, b)
      else; d = graph_bin(g, BIN_SUB, b, a); end if
      s = graph_un(g, UN_STEP, d)
      x = graph_bin(g, BIN_MUL, s, da)
      y = graph_bin(g, BIN_MUL, graph_bin(g, BIN_SUB, graph_const(g, 1.0_real64), s), db)
      id = graph_bin(g, BIN_ADD, x, y); return
    end if
    id = graph_const(g, 0.0_real64)
  end function graph_bin_deriv

  recursive integer function graph_diff(g, id0, j, mkeys, mvals, nmemo) result(d)
    type(sf_graph_t), intent(inout) :: g
    integer, intent(in) :: id0, j
    integer, allocatable, intent(inout) :: mkeys(:), mvals(:)
    integer, intent(inout) :: nmemo
    integer :: hit, a, b, da, db, kp, nn
    logical :: found
    found = memo_get(mkeys, mvals, nmemo, id0, hit)
    if (found) then; d = hit; return; end if
    select case (g%kind(id0 + 1))
    case (OP_CONST, OP_VAR)
      d = graph_const(g, 0.0_real64)
    case (OP_PARAM)
      if (g%sub(id0 + 1) == j) then; d = graph_const(g, 1.0_real64)
      else; d = graph_const(g, 0.0_real64); end if
    case (OP_POWI)
      a = g%a(id0 + 1); nn = g%sub(id0 + 1)
      da = graph_diff(g, a, j, mkeys, mvals, nmemo)
      kp = graph_bin(g, BIN_MUL, graph_const(g, real(nn, real64)), graph_powi(g, a, nn - 1))
      d = graph_bin(g, BIN_MUL, kp, da)
    case (OP_UN)
      a = g%a(id0 + 1)
      da = graph_diff(g, a, j, mkeys, mvals, nmemo)
      if (graph_is_konst(g, da) .and. graph_konst(g, da) == 0.0_real64) then
        d = da
      else
        d = graph_bin(g, BIN_MUL, graph_un_deriv(g, g%sub(id0 + 1), a, id0), da)
      end if
    case (OP_SELECT)
      da = graph_diff(g, g%b(id0 + 1), j, mkeys, mvals, nmemo)
      db = graph_diff(g, g%c(id0 + 1), j, mkeys, mvals, nmemo)
      if (da == db) then; d = da
      else; d = graph_select(g, g%a(id0 + 1), da, db); end if
    case (OP_BIN)
      a = g%a(id0 + 1); b = g%b(id0 + 1)
      da = graph_diff(g, a, j, mkeys, mvals, nmemo)
      db = graph_diff(g, b, j, mkeys, mvals, nmemo)
      d = graph_bin_deriv(g, g%sub(id0 + 1), a, b, da, db, id0)
    case default
      d = graph_const(g, 0.0_real64)
    end select
    call memo_put(mkeys, mvals, nmemo, id0, d)
  end function graph_diff

  recursive integer function graph_zeroed(g, id0, zero, mkeys, mvals, nmemo) result(r)
    type(sf_graph_t), intent(inout) :: g
    integer, intent(in) :: id0
    logical, intent(in) :: zero(:)
    integer, allocatable, intent(inout) :: mkeys(:), mvals(:)
    integer, intent(inout) :: nmemo
    integer :: hit
    logical :: found
    found = memo_get(mkeys, mvals, nmemo, id0, hit)
    if (found) then; r = hit; return; end if
    select case (g%kind(id0 + 1))
    case (OP_SELECT)
      r = graph_select(g, g%a(id0 + 1), &
        graph_zeroed(g, g%b(id0 + 1), zero, mkeys, mvals, nmemo), &
        graph_zeroed(g, g%c(id0 + 1), zero, mkeys, mvals, nmemo))
    case (OP_PARAM)
      if (zero(g%sub(id0 + 1) + 1)) then; r = graph_const(g, 0.0_real64)
      else; r = id0; end if
    case (OP_CONST, OP_VAR)
      r = id0
    case (OP_UN)
      r = graph_un(g, g%sub(id0 + 1), graph_zeroed(g, g%a(id0 + 1), zero, mkeys, mvals, nmemo))
    case (OP_BIN)
      r = graph_bin(g, g%sub(id0 + 1), &
        graph_zeroed(g, g%a(id0 + 1), zero, mkeys, mvals, nmemo), &
        graph_zeroed(g, g%b(id0 + 1), zero, mkeys, mvals, nmemo))
    case (OP_POWI)
      r = graph_powi(g, graph_zeroed(g, g%a(id0 + 1), zero, mkeys, mvals, nmemo), g%sub(id0 + 1))
    case default
      r = id0
    end select
    call memo_put(mkeys, mvals, nmemo, id0, r)
  end function graph_zeroed

  subroutine graph_linear_params(g, f, grads, n, linear, nlin)
    type(sf_graph_t), intent(in) :: g
    integer, intent(in) :: f, n
    integer, allocatable, intent(in) :: grads(:)
    integer, allocatable, intent(out) :: linear(:)
    integer, intent(out) :: nlin
    logical, allocatable :: deps(:,:), switches(:)
    integer :: i, j, k, nn
    nn = g%n
    allocate(deps(nn, max(1, n)), switches(n))
    switches = .false.
    do i = 1, nn
      deps(i, :) = .false.
      if (g%kind(i) == OP_PARAM) deps(i, g%sub(i) + 1) = .true.
      select case (g%kind(i))
      case (OP_UN, OP_POWI)
        deps(i, :) = deps(i, :) .or. deps(g%a(i) + 1, :)
      case (OP_BIN)
        deps(i, :) = deps(i, :) .or. deps(g%a(i) + 1, :) .or. deps(g%b(i) + 1, :)
      case (OP_SELECT)
        deps(i, :) = deps(i, :) .or. deps(g%a(i) + 1, :) .or. deps(g%b(i) + 1, :) .or. &
          deps(g%c(i) + 1, :)
      end select
    end do
    do i = 1, f + 1
      if (g%kind(i) == OP_SELECT) then
        switches = switches .or. deps(g%a(i) + 1, :)
      else if (g%kind(i) == OP_BIN .and. (g%sub(i) == BIN_LT .or. g%sub(i) == BIN_LE)) then
        switches = switches .or. deps(i, :)
      end if
    end do
    allocate(linear(n))
    nlin = 0
    outer: do j = 0, n - 1
      if (switches(j + 1)) cycle
      if (deps(grads(j + 1) + 1, j + 1)) cycle
      do k = 1, nlin
        if (deps(grads(j + 1) + 1, linear(k) + 1)) cycle outer
      end do
      nlin = nlin + 1
      linear(nlin) = j
    end do outer
  end subroutine graph_linear_params

  subroutine build_program(g, outs, nout, prog)
    type(sf_graph_t), intent(in) :: g
    integer, intent(in) :: nout
    integer, allocatable, intent(in) :: outs(:)
    type(sf_program), intent(out) :: prog
    logical, allocatable :: needed(:)
    integer, allocatable :: reg(:), stack(:)
    integer :: i, sp, nsp, cur, nops
    allocate(needed(g%n), reg(g%n), stack(4 * g%n + 16))
    needed = .false.; reg = 0; sp = 0
    do i = 1, nout
      sp = sp + 1; stack(sp) = outs(i)
    end do
    do while (sp > 0)
      cur = stack(sp); sp = sp - 1
      if (needed(cur + 1)) cycle
      needed(cur + 1) = .true.
      select case (g%kind(cur + 1))
      case (OP_UN, OP_POWI)
        sp = sp + 1; stack(sp) = g%a(cur + 1)
      case (OP_BIN)
        sp = sp + 1; stack(sp) = g%a(cur + 1)
        sp = sp + 1; stack(sp) = g%b(cur + 1)
      case (OP_SELECT)
        sp = sp + 1; stack(sp) = g%a(cur + 1)
        sp = sp + 1; stack(sp) = g%b(cur + 1)
        sp = sp + 1; stack(sp) = g%c(cur + 1)
      end select
    end do
    nops = count(needed)
    prog%nops = nops
    prog%nout = nout
    allocate(prog%kind(nops), prog%sub(nops), prog%a(nops), prog%b(nops), prog%c(nops), &
      prog%konst(nops), prog%gid(nops), prog%out_reg(nout), prog%is_scal(nops))
    nsp = 0
    do i = 1, g%n
      if (.not. needed(i)) cycle
      nsp = nsp + 1
      reg(i) = nsp
      prog%kind(nsp) = g%kind(i)
      prog%sub(nsp) = g%sub(i)
      prog%konst(nsp) = g%konst(i)
      prog%gid(nsp) = i
      prog%a(nsp) = 0; prog%b(nsp) = 0; prog%c(nsp) = 0
      select case (g%kind(i))
      case (OP_UN, OP_POWI)
        prog%a(nsp) = reg(g%a(i) + 1)
      case (OP_BIN)
        prog%a(nsp) = reg(g%a(i) + 1); prog%b(nsp) = reg(g%b(i) + 1)
      case (OP_SELECT)
        prog%a(nsp) = reg(g%a(i) + 1); prog%b(nsp) = reg(g%b(i) + 1); prog%c(nsp) = reg(g%c(i) + 1)
      end select
    end do
    do i = 1, nout
      prog%out_reg(i) = reg(outs(i) + 1)
    end do
    ! scalar-register propagation, once at compile (was ws_init, per fit)
    prog%is_scal = .false.
    do i = 1, nops
      select case (prog%kind(i))
      case (OP_CONST, OP_PARAM)
        prog%is_scal(i) = .true.
      case (OP_UN, OP_POWI)
        prog%is_scal(i) = prog%is_scal(prog%a(i))
      case (OP_BIN)
        prog%is_scal(i) = prog%is_scal(prog%a(i)) .and. prog%is_scal(prog%b(i))
      case (OP_SELECT)
        prog%is_scal(i) = prog%is_scal(prog%a(i)) .and. prog%is_scal(prog%b(i)) .and. &
          prog%is_scal(prog%c(i))
      end select
    end do
    deallocate(needed, reg, stack)
  end subroutine build_program

  ! ---------------- lexing ----------------

  logical function is_alpha_ch(ch) result(r)
    character(len=1), intent(in) :: ch
    integer :: code
    code = iachar(ch)
    r = (code >= iachar('A') .and. code <= iachar('Z')) .or. &
        (code >= iachar('a') .and. code <= iachar('z')) .or. ch == '_' .or. code >= 128
  end function is_alpha_ch

  logical function is_alnum_ch(ch) result(r)
    character(len=1), intent(in) :: ch
    r = is_alpha_ch(ch) .or. (ch >= '0' .and. ch <= '9')
  end function is_alnum_ch

  subroutine parser_fail(p, msg)
    type(sf_parser), intent(inout) :: p
    character(len=*), intent(in) :: msg
    if (.not. p%failed) then
      p%failed = .true.
      p%err = trim(msg)
    end if
  end subroutine parser_fail

  subroutine lex_expr(s, slen, p, ok)
    character(len=*), intent(in) :: s
    integer, intent(in) :: slen
    type(sf_parser), intent(inout) :: p
    logical, intent(out) :: ok
    integer :: i, start, k, ios
    character(len=128) :: tname
    real(real64) :: val
    ok = .true.
    p%ntok = 0
    i = 1
    do while (i <= slen)
      if (p%ntok >= size(p%tkind)) exit
      if (s(i:i) == ' ' .or. s(i:i) == char(9) .or. s(i:i) == char(10) .or. s(i:i) == char(13)) then
        i = i + 1; cycle
      end if
      if ((s(i:i) >= '0' .and. s(i:i) <= '9') .or. &
          (s(i:i) == '.' .and. i < slen .and. s(i + 1:i + 1) >= '0' .and. s(i + 1:i + 1) <= '9')) then
        start = i
        do while (i <= slen .and. ((s(i:i) >= '0' .and. s(i:i) <= '9') .or. s(i:i) == '.'))
          i = i + 1
        end do
        if (i <= slen .and. (s(i:i) == 'e' .or. s(i:i) == 'E')) then
          k = i + 1
          if (k <= slen .and. (s(k:k) == '+' .or. s(k:k) == '-')) k = k + 1
          if (k <= slen .and. s(k:k) >= '0' .and. s(k:k) <= '9') then
            i = k
            do while (i <= slen .and. s(i:i) >= '0' .and. s(i:i) <= '9')
              i = i + 1
            end do
          end if
        end if
        p%ntok = p%ntok + 1
        p%tkind(p%ntok) = TOK_NUM
        read(s(start:i - 1), *, iostat=ios) val
        if (ios /= 0) then
          call parser_fail(p, "bad number '" // trim(s(start:i - 1)) // "'")
          ok = .false.; return
        end if
        p%tval(p%ntok) = val
        cycle
      end if
      if (is_alpha_ch(s(i:i))) then
        start = i
        do while (i <= slen .and. is_alnum_ch(s(i:i)))
          i = i + 1
        end do
        tname = ' '
        k = min(128, i - start)
        tname(1:k) = s(start:start + k - 1)
        p%ntok = p%ntok + 1
        p%tkind(p%ntok) = TOK_NAME
        p%tname(p%ntok) = tname
        cycle
      end if
      if (s(i:i) == '*' .and. i < slen .and. s(i + 1:i + 1) == '*') then
        p%ntok = p%ntok + 1; p%tkind(p%ntok) = TOK_OP; p%tch(p%ntok) = '^'
        i = i + 2; cycle
      end if
      if (s(i:i) == '<' .or. s(i:i) == '>') then
        p%ntok = p%ntok + 1; p%tkind(p%ntok) = TOK_CMP; p%tch(p%ntok) = s(i:i)
        p%tinc(p%ntok) = .false.
        if (i < slen .and. s(i + 1:i + 1) == '=') then
          p%tinc(p%ntok) = .true.; i = i + 1
        end if
        i = i + 1; cycle
      end if
      if (index('+-*/^(),', s(i:i)) > 0) then
        p%ntok = p%ntok + 1; p%tkind(p%ntok) = TOK_OP; p%tch(p%ntok) = s(i:i)
        i = i + 1; cycle
      end if
      call parser_fail(p, "unexpected character '" // s(i:i) // "'")
      ok = .false.; return
    end do
  end subroutine lex_expr

  subroutine parser_init(p, g, ntok_cap, vars, nvars, params, nparams, fixed)
    type(sf_parser), intent(inout) :: p
    type(sf_graph_t), pointer, intent(in) :: g
    integer, intent(in) :: ntok_cap, nvars, nparams
    character(len=128), intent(in) :: vars(*)
    character(len=128), intent(in) :: params(*)
    logical, intent(in) :: fixed
    integer :: i
    p%g => g
    allocate(p%tkind(ntok_cap), p%tval(ntok_cap), p%tname(ntok_cap), p%tch(ntok_cap), p%tinc(ntok_cap))
    p%ntok = 0; p%pos = 1; p%failed = .false.; p%err = ''
    p%nvars = nvars
    p%pcap = max(16, 2 * (nparams + 64))
    allocate(p%vars(max(1, nvars)), p%params(p%pcap))
    do i = 1, nvars; p%vars(i) = vars(i); end do
    do i = 1, nparams; p%params(i) = params(i); end do
    p%nparams = nparams
    p%fixed = fixed
  end subroutine parser_init

  subroutine parser_free(p)
    type(sf_parser), intent(inout) :: p
    if (allocated(p%tkind)) deallocate(p%tkind, p%tval, p%tname, p%tch, p%tinc)
    if (allocated(p%vars)) deallocate(p%vars)
    if (allocated(p%params)) deallocate(p%params)
  end subroutine parser_free

  integer function tok_kind(p) result(k)
    type(sf_parser), intent(in) :: p
    if (p%pos > p%ntok) then; k = 0
    else; k = p%tkind(p%pos); end if
  end function tok_kind

  logical function peek_op(p, ch) result(r)
    type(sf_parser), intent(in) :: p
    character(len=1), intent(in) :: ch
    r = p%pos <= p%ntok .and. p%tkind(p%pos) == TOK_OP .and. p%tch(p%pos) == ch
  end function peek_op

  logical function eat_op(p, ch) result(r)
    type(sf_parser), intent(inout) :: p
    character(len=1), intent(in) :: ch
    r = peek_op(p, ch)
    if (r) p%pos = p%pos + 1
  end function eat_op

  function found_str(p) result(s)
    type(sf_parser), intent(in) :: p
    character(len=128) :: s
    if (p%pos > p%ntok) then
      s = 'end of expression'
    else if (p%tkind(p%pos) == TOK_NUM) then
      write(s, *) p%tval(p%pos); s = adjustl(s)
    else if (p%tkind(p%pos) == TOK_NAME) then
      s = "'" // trim(p%tname(p%pos)) // "'"
    else if (p%tkind(p%pos) == TOK_CMP) then
      s = 'comparison'
    else
      s = "'" // p%tch(p%pos) // "'"
    end if
  end function found_str

  subroutine expect_op(p, ch)
    type(sf_parser), intent(inout) :: p
    character(len=1), intent(in) :: ch
    if (.not. eat_op(p, ch)) then
      call parser_fail(p, "expected '" // ch // "', found " // trim(found_str(p)))
    end if
  end subroutine expect_op

  integer function func_un_code(name) result(code)
    character(len=*), intent(in) :: name
    code = 0
    select case (trim(name))
    case ('exp'); code = UN_EXP
    case ('log', 'ln'); code = UN_LOG
    case ('sqrt'); code = UN_SQRT
    case ('sin'); code = UN_SIN
    case ('cos'); code = UN_COS
    case ('tan'); code = UN_TAN
    case ('tanh'); code = UN_TANH
    case ('sinh'); code = UN_SINH
    case ('cosh'); code = UN_COSH
    case ('atan', 'arctan'); code = UN_ATAN
    case ('asin', 'arcsin'); code = UN_ASIN
    case ('acos', 'arccos'); code = UN_ACOS
    case ('abs'); code = UN_ABS
    case ('sign'); code = UN_SIGN
    case ('erf'); code = UN_ERF
    case ('erfc'); code = UN_ERFC
    case ('step'); code = UN_STEP
    case ('wrap'); code = UN_WRAP
    end select
  end function func_un_code

  integer function func_bin_code(name) result(code)
    character(len=*), intent(in) :: name
    code = 0
    select case (trim(name))
    case ('max'); code = BIN_MAX
    case ('min'); code = BIN_MIN
    case ('pow'); code = BIN_POW
    case ('atan2'); code = BIN_ATAN2
    case ('expwerfc'); code = BIN_EXPWERFC
    end select
  end function func_bin_code

  logical function is_special_name(name) result(r)
    character(len=*), intent(in) :: name
    r = func_un_code(name) /= 0 .or. func_bin_code(name) /= 0 .or. &
        trim(name) == 'where' .or. trim(name) == 'clip'
  end function is_special_name

  recursive integer function parser_call(p, name) result(id)
    type(sf_parser), intent(inout) :: p
    character(len=128), intent(in) :: name
    integer :: args(64), nargs, bcode, ucode, nmark
    type(sf_parser) :: saved
    ! snapshot position via manual save (parser type contains pointers; copy scalars only
    ! is complex, so parse inline without snapshot)
    id = 0
    call expect_op(p, '(')
    if (p%failed) return
    nargs = 0
    args(1) = parser_expression(p)
    nargs = 1
    if (p%failed) return
    do while (eat_op(p, ','))
      nargs = nargs + 1
      if (nargs > 64) then
        call parser_fail(p, 'too many arguments'); return
      end if
      args(nargs) = parser_expression(p)
      if (p%failed) return
    end do
    call expect_op(p, ')')
    if (p%failed) return
    nmark = nargs
    if (trim(name) == 'where' .or. trim(name) == 'clip') then
      if (nmark /= 3) then
        call parser_fail(p, trim(name) // ' takes 3 arguments, got ' // trim(itoa(nmark))); return
      end if
      if (trim(name) == 'where') then
        id = graph_select(p%g, args(1), args(2), args(3))
      else
        id = graph_bin(p%g, BIN_MIN, graph_bin(p%g, BIN_MAX, args(1), args(2)), args(3))
      end if
      return
    end if
    bcode = func_bin_code(name)
    if (bcode /= 0) then
      if (nmark /= 2) then
        call parser_fail(p, trim(name) // ' takes 2 arguments, got ' // trim(itoa(nmark))); return
      end if
      id = graph_bin(p%g, bcode, args(1), args(2)); return
    end if
    ucode = func_un_code(name)
    if (ucode == 0) then
      call parser_fail(p, "unknown function '" // trim(name) // "'"); return
    end if
    if (nmark /= 1) then
      call parser_fail(p, trim(name) // ' takes 1 argument, got ' // trim(itoa(nmark))); return
    end if
    id = graph_un(p%g, ucode, args(1))
    saved%ntok = 0
  end function parser_call

  function itoa(n) result(s)
    integer, intent(in) :: n
    character(len=16) :: s
    write(s, '(I0)') n
    s = adjustl(s)
  end function itoa

  recursive integer function parser_atom(p) result(id)
    type(sf_parser), intent(inout) :: p
    character(len=128) :: name
    integer :: i, j
    logical :: found
    id = 0
    if (p%pos > p%ntok) then
      call parser_fail(p, 'expected a value, found ' // trim(found_str(p))); return
    end if
    if (p%tkind(p%pos) == TOK_NUM) then
      id = graph_const(p%g, p%tval(p%pos)); p%pos = p%pos + 1; return
    end if
    if (peek_op(p, '(')) then
      p%pos = p%pos + 1
      id = parser_expression(p)
      if (p%failed) return
      call expect_op(p, ')'); return
    end if
    if (p%tkind(p%pos) == TOK_NAME) then
      name = p%tname(p%pos)
      p%pos = p%pos + 1
      if (peek_op(p, '(')) then
        id = parser_call(p, name); return
      end if
      found = .false.; j = -1
      do i = 1, p%nvars
        if (trim(p%vars(i)) == trim(name)) then; j = i - 1; found = .true.; exit; end if
      end do
      if (found) then
        id = graph_add(p%g, OP_VAR, j, 0, 0, 0, 0.0_real64); return
      end if
      if (trim(name) == 'pi') then
        found = .false.
        do i = 1, p%nparams
          if (trim(p%params(i)) == 'pi') then; found = .true.; exit; end if
        end do
        if (.not. found) then
          id = graph_const(p%g, PI_CONST); return
        end if
      end if
      found = .false.; j = -1
      do i = 1, p%nparams
        if (trim(p%params(i)) == trim(name)) then; j = i - 1; found = .true.; exit; end if
      end do
      if (.not. found) then
        if (is_special_name(name)) then
          call parser_fail(p, trim(name) // ' is a function: write ' // trim(name) // '(...)')
          return
        end if
        if (p%fixed) then
          call parser_fail(p, "unknown name '" // trim(name) // "'"); return
        end if
        if (p%nparams >= p%pcap) then
          call parser_fail(p, 'too many parameters'); return
        end if
        p%nparams = p%nparams + 1
        p%params(p%nparams) = name
        j = p%nparams - 1
      end if
      id = graph_add(p%g, OP_PARAM, j, 0, 0, 0, 0.0_real64); return
    end if
    call parser_fail(p, 'expected a value, found ' // trim(found_str(p)))
  end function parser_atom

  recursive integer function parser_arith(p, minimum) result(left)
    type(sf_parser), intent(inout) :: p
    integer, intent(in) :: minimum
    integer :: op, prec, right
    character(len=1) :: ch
    if (eat_op(p, '-')) then
      left = graph_neg(p%g, parser_arith(p, 2))
      if (p%failed) return
    else if (eat_op(p, '+')) then
      left = parser_arith(p, 2)
      if (p%failed) return
    else
      left = parser_atom(p)
      if (p%failed) return
    end if
    do while (.true.)
      if (p%pos > p%ntok .or. p%tkind(p%pos) /= TOK_OP) exit
      ch = p%tch(p%pos)
      select case (ch)
      case ('+'); op = BIN_ADD; prec = 0
      case ('-'); op = BIN_SUB; prec = 0
      case ('*'); op = BIN_MUL; prec = 1
      case ('/'); op = BIN_DIV; prec = 1
      case ('^'); op = BIN_POW; prec = 2
      case default; exit
      end select
      if (prec < minimum) exit
      p%pos = p%pos + 1
      if (op == BIN_POW) then
        right = parser_arith(p, prec)
      else
        right = parser_arith(p, prec + 1)
      end if
      if (p%failed) return
      left = graph_bin(p%g, op, left, right)
    end do
  end function parser_arith

  recursive integer function parser_expression(p) result(id)
    type(sf_parser), intent(inout) :: p
    integer :: a, b, x, y
    character(len=1) :: ch
    logical :: inc
    a = parser_arith(p, 0)
    if (p%failed) then; id = a; return; end if
    if (p%pos > p%ntok .or. p%tkind(p%pos) /= TOK_CMP) then
      id = a; return
    end if
    ch = p%tch(p%pos); inc = p%tinc(p%pos)
    p%pos = p%pos + 1
    b = parser_arith(p, 0)
    if (p%failed) then; id = a; return; end if
    if (p%pos <= p%ntok .and. p%tkind(p%pos) == TOK_CMP) then
      call parser_fail(p, 'chained comparisons are not supported'); id = a; return
    end if
    if (ch == '<') then; x = a; y = b; else; x = b; y = a; end if
    if (inc) then
      id = graph_bin(p%g, BIN_LE, x, y)
    else
      id = graph_bin(p%g, BIN_LT, x, y)
    end if
  end function parser_expression

  ! -------- program-structure detection (spectral + shape) --------
  ! Program registers are 1-based here.

  integer function prog_param(prog, r) result(v)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: r
    v = -1
    if (r >= 1 .and. r <= prog%nops .and. prog%kind(r) == OP_PARAM) v = prog%sub(r)
  end function prog_param

  integer function prog_neg_inner(prog, r) result(v)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: r
    v = -1
    if (r >= 1 .and. r <= prog%nops .and. prog%kind(r) == OP_UN .and. prog%sub(r) == UN_NEG) then
      v = prog%a(r)
    end if
  end function prog_neg_inner

  subroutine unneg_prog(prog, r, neg)
    type(sf_program), intent(in) :: prog
    integer, intent(inout) :: r
    logical, intent(out) :: neg
    integer :: inner
    neg = .false.
    do while (.true.)
      inner = prog_neg_inner(prog, r)
      if (inner < 0) exit
      r = inner; neg = .not. neg
    end do
  end subroutine unneg_prog

  logical function prog_param_signed(prog, r, idx, neg) result(ok)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: r
    integer, intent(out) :: idx
    logical, intent(inout) :: neg
    integer :: rr
    logical :: ng
    rr = r
    call unneg_prog(prog, rr, ng)
    neg = ng
    idx = prog_param(prog, rr)
    ok = idx >= 0
  end function prog_param_signed

  logical function prog_is_var0(prog, r) result(ok)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: r
    ok = r >= 1 .and. r <= prog%nops .and. prog%kind(r) == OP_VAR .and. prog%sub(r) == 0
  end function prog_is_var0

  ! spectral detection
  recursive subroutine spec_collect(prog, r, leaves, nleaf, budget, ok)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: r
    integer, allocatable, intent(inout) :: leaves(:)
    integer, intent(inout) :: nleaf, budget
    logical, intent(inout) :: ok
    if (.not. ok) return
    if (budget == 0) then; ok = .false.; return; end if
    budget = budget - 1
    if (r < 1 .or. r > prog%nops) then; ok = .false.; return; end if
    if (prog%kind(r) == OP_BIN .and. (prog%sub(r) == BIN_ADD .or. prog%sub(r) == BIN_SUB)) then
      call spec_collect(prog, prog%a(r), leaves, nleaf, budget, ok)
      if (ok) call spec_collect(prog, prog%b(r), leaves, nleaf, budget, ok)
    else
      if (nleaf < size(leaves)) then
        nleaf = nleaf + 1; leaves(nleaf) = r
      else
        ok = .false.
      end if
    end if
  end subroutine spec_collect

  logical function spec_product_arg(prog, arg, slot, var, negative) result(ok)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: arg
    integer, intent(out) :: slot, var
    logical, intent(out) :: negative
    integer :: prod, a1, b1, s1, v1, s2, v2
    logical :: outer, n1, n2, n3, n4
    ok = .false.; slot = -1; var = -1; negative = .false.
    prod = arg
    call unneg_prog(prog, prod, outer)
    if (prod < 1 .or. prod > prog%nops) return
    if (prog%kind(prod) /= OP_BIN .or. prog%sub(prod) /= BIN_MUL) return
    a1 = prog%a(prod); b1 = prog%b(prod)
    if (prog_param_signed(prog, a1, s1, n1)) then
      if (prog_var_signed(prog, b1, v1, n3)) then
        slot = s1; var = v1; negative = outer .neqv. n1 .neqv. n3; ok = .true.; return
      end if
    end if
    if (prog_param_signed(prog, b1, s2, n2)) then
      if (prog_var_signed(prog, a1, v2, n4)) then
        slot = s2; var = v2; negative = outer .neqv. n2 .neqv. n4; ok = .true.; return
      end if
    end if
  end function spec_product_arg

  logical function prog_var_signed(prog, r, idx, neg) result(ok)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: r
    integer, intent(out) :: idx
    logical, intent(inout) :: neg
    integer :: rr
    logical :: ng
    rr = r
    call unneg_prog(prog, rr, ng)
    neg = ng
    idx = -1
    if (rr >= 1 .and. rr <= prog%nops .and. prog%kind(rr) == OP_VAR) idx = prog%sub(rr)
    ok = idx >= 0
  end function prog_var_signed

  ! leaf_kind: 0 none, 1 offset(param in leaf_param), 2 term
  logical function spec_parse_leaf(prog, reg, leaf_kind, leaf_param, leaf_amp, leaf_slot, &
      leaf_var, leaf_sin) result(ok)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: reg
    integer, intent(out) :: leaf_kind, leaf_param, leaf_amp, leaf_slot, leaf_var
    logical, intent(out) :: leaf_sin
    integer :: r, a1, b1, amp, slot, var
    logical :: neg, ng, negative
    ok = .false.; leaf_kind = 0; leaf_param = -1; leaf_amp = -1; leaf_slot = -1; leaf_var = -1
    leaf_sin = .false.
    r = reg
    call unneg_prog(prog, r, ng)
    if (r < 1 .or. r > prog%nops) return
    if (prog%kind(r) == OP_PARAM) then
      leaf_kind = 1; leaf_param = prog%sub(r); ok = .true.; return
    end if
    if (prog%kind(r) == OP_UN .and. (prog%sub(r) == UN_SIN .or. prog%sub(r) == UN_EXP)) then
      leaf_amp = -1
      if (spec_carrier(prog, r, leaf_amp, leaf_slot, leaf_var, leaf_sin)) then
        leaf_kind = 2; ok = .true.
      end if
      return
    end if
    if (prog%kind(r) == OP_BIN .and. prog%sub(r) == BIN_MUL) then
      a1 = prog%a(r); b1 = prog%b(r)
      do amp = 1, 2
        if (amp == 1) then
          if (prog_param_signed(prog, a1, slot, neg)) then
            if (spec_carrier(prog, b1, slot, leaf_slot, leaf_var, leaf_sin)) then
              leaf_kind = 2; leaf_amp = slot; ok = .true.; return
            end if
          end if
        else
          if (prog_param_signed(prog, b1, slot, neg)) then
            if (spec_carrier(prog, a1, slot, leaf_slot, leaf_var, leaf_sin)) then
              leaf_kind = 2; leaf_amp = slot; ok = .true.; return
            end if
          end if
        end if
      end do
      return
    end if
    var = 0; negative = .false.
  end function spec_parse_leaf

  logical function spec_carrier(prog, reg, amp_in, slot, var, is_sin) result(ok)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: reg, amp_in
    integer, intent(out) :: slot, var
    logical, intent(out) :: is_sin
    logical :: negative
    ok = .false.; slot = -1; var = -1; is_sin = .false.
    if (reg < 1 .or. reg > prog%nops) return
    if (prog%kind(reg) /= OP_UN) return
    if (prog%sub(reg) == UN_SIN) then
      is_sin = .true.
    else if (prog%sub(reg) == UN_EXP) then
      is_sin = .false.
    else
      return
    end if
    if (.not. spec_product_arg(prog, prog%a(reg), slot, var, negative)) return
    if (.not. is_sin .and. .not. negative) return
    ok = .true.
    slot = slot; var = var
  end function spec_carrier

  subroutine detect_spectral_prog(prog, nparams, det)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: nparams
    type(sf_detected), intent(out) :: det
    integer, allocatable :: leaves(:), slots(:)
    logical, allocatable :: seen(:)
    integer :: nleaf, budget, i, kind, lparam, lamp, lslot, lvar, nslots, kvar
    logical :: ok, lsin, have_kind
    det%has = .false.
    if (prog%nout /= 1 .or. prog%out_reg(1) < 1) return
    allocate(leaves(512))
    nleaf = 0; budget = 4096; ok = .true.
    call spec_collect(prog, prog%out_reg(1), leaves, nleaf, budget, ok)
    if (.not. ok) then; deallocate(leaves); return; end if
    allocate(seen(nparams), slots(nleaf))
    seen = .false.; nslots = 0; det%offset = .false.; have_kind = .false.; kvar = -1
    do i = 1, nleaf
      if (.not. spec_parse_leaf(prog, leaves(i), kind, lparam, lamp, lslot, lvar, lsin)) then
        ok = .false.; exit
      end if
      if (kind == 1) then
        if (lparam < 0 .or. lparam >= nparams .or. seen(lparam + 1)) then; ok = .false.; exit; end if
        seen(lparam + 1) = .true.; det%offset = .true.
      else
        ! NB: .NEQV. binds looser than .AND. in Fortran, so parenthesise:
        ! (have_kind .AND. det%is_sin) .NEQV. lsin would reject the first leaf.
        if (have_kind .and. (det%is_sin .neqv. lsin)) then; ok = .false.; exit; end if
        if (kvar >= 0 .and. kvar /= lvar) then; ok = .false.; exit; end if
        have_kind = .true.; det%is_sin = lsin; kvar = lvar
        if (lamp >= 0) then
          if (lamp >= nparams .or. seen(lamp + 1)) then; ok = .false.; exit; end if
          seen(lamp + 1) = .true.
        end if
        if (lslot < 0 .or. lslot >= nparams .or. seen(lslot + 1)) then; ok = .false.; exit; end if
        seen(lslot + 1) = .true.
        nslots = nslots + 1; slots(nslots) = lslot
      end if
    end do
    deallocate(leaves)
    if (.not. ok .or. nslots < 2 .or. .not. all(seen) .or. .not. have_kind) then
      deallocate(seen, slots); return
    end if
    deallocate(seen)
    allocate(det%slots(nslots))
    det%slots = slots(1:nslots)
    deallocate(slots)
    det%has = .true.
  end subroutine detect_spectral_prog

  ! shape detection helpers
  recursive subroutine prog_flatten(prog, r, bop, leaves, nleaf)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: r, bop
    integer, allocatable, intent(inout) :: leaves(:)
    integer, intent(inout) :: nleaf
    if (r < 1 .or. r > prog%nops) return
    if (prog%kind(r) == OP_BIN .and. prog%sub(r) == bop) then
      call prog_flatten(prog, prog%a(r), bop, leaves, nleaf)
      call prog_flatten(prog, prog%b(r), bop, leaves, nleaf)
    else
      if (nleaf < size(leaves)) then
        nleaf = nleaf + 1; leaves(nleaf) = r
      end if
    end if
  end subroutine prog_flatten

  logical function prog_konst_is(prog, r, val) result(ok)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: r
    real(real64), intent(in) :: val
    ok = r >= 1 .and. r <= prog%nops .and. prog%kind(r) == OP_CONST .and. prog%konst(r) == val
  end function prog_konst_is

  integer function prog_neg_param(prog, r) result(v)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: r
    v = -1
    if (r >= 1 .and. r <= prog%nops .and. prog%kind(r) == OP_UN .and. prog%sub(r) == UN_NEG) then
      v = prog_param(prog, prog%a(r))
    end if
  end function prog_neg_param

  integer function prog_diff_centre(prog, r) result(v)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: r
    v = -1
    if (r < 1 .or. r > prog%nops) return
    if (prog%kind(r) == OP_BIN .and. prog%sub(r) == BIN_ADD) then
      if (prog_is_var0(prog, prog%b(r))) then; v = prog_neg_param(prog, prog%a(r)); return; end if
      if (prog_is_var0(prog, prog%a(r))) then; v = prog_neg_param(prog, prog%b(r)); return; end if
    end if
  end function prog_diff_centre

  integer function prog_pow2_centre(prog, r) result(v)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: r
    v = -1
    if (r >= 1 .and. r <= prog%nops .and. prog%kind(r) == OP_POWI .and. prog%sub(r) == 2) then
      v = prog_diff_centre(prog, prog%a(r))
    end if
  end function prog_pow2_centre

  logical function prog_mul_const(prog, r, kval, other) result(ok)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: r
    real(real64), intent(out) :: kval
    integer, intent(out) :: other
    ok = .false.; kval = 0.0_real64; other = -1
    if (r < 1 .or. r > prog%nops) return
    if (prog%kind(r) /= OP_BIN .or. prog%sub(r) /= BIN_MUL) return
    if (prog%kind(prog%a(r)) == OP_CONST) then
      kval = prog%konst(prog%a(r)); other = prog%b(r); ok = .true.; return
    end if
    if (prog%kind(prog%b(r)) == OP_CONST) then
      kval = prog%konst(prog%b(r)); other = prog%a(r); ok = .true.; return
    end if
  end function prog_mul_const

  logical function prog_quad(prog, r, centre, width, alpha) result(ok)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: r
    integer, intent(out) :: centre, width
    real(real64), intent(out) :: alpha
    integer :: den, w, c2, core
    real(real64) :: kval
    ok = .false.; centre = -1; width = -1; alpha = 0.0_real64
    if (r < 1 .or. r > prog%nops) return
    if (prog%kind(r) /= OP_BIN .or. prog%sub(r) /= BIN_DIV) return
    den = prog%b(r)
    if (den < 1 .or. den > prog%nops) return
    if (prog%kind(den) /= OP_POWI .or. prog%sub(den) /= 2) return
    w = prog_param(prog, prog%a(den))
    if (w < 0) return
    c2 = prog_pow2_centre(prog, prog%a(r))
    if (c2 >= 0) then
      centre = c2; width = w; alpha = 1.0_real64; ok = .true.; return
    end if
    if (prog_mul_const(prog, prog%a(r), kval, core)) then
      c2 = prog_pow2_centre(prog, core)
      if (c2 >= 0) then
        centre = c2; width = w; alpha = kval; ok = .true.; return
      end if
    end if
  end function prog_quad

  logical function prog_lorentz(prog, r, amp, centre, width, alpha) result(ok)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: r
    integer, intent(out) :: amp, centre, width
    real(real64), intent(out) :: alpha
    integer :: den, q
    ok = .false.; amp = -1; centre = -1; width = -1; alpha = 0.0_real64
    if (r < 1 .or. r > prog%nops) return
    if (prog%kind(r) /= OP_BIN .or. prog%sub(r) /= BIN_DIV) return
    den = prog%b(r)
    if (den < 1 .or. den > prog%nops .or. prog%kind(den) /= OP_BIN .or. &
        prog%sub(den) /= BIN_ADD) return
    if (prog_konst_is(prog, prog%a(den), 1.0_real64)) then
      q = prog%b(den)
    else if (prog_konst_is(prog, prog%b(den), 1.0_real64)) then
      q = prog%a(den)
    else
      return
    end if
    if (.not. prog_quad(prog, q, centre, width, alpha)) return
    if (.not. (alpha > 0.0_real64 .and. is_finite(alpha))) return
    amp = prog_param(prog, prog%a(r))
    ok = amp >= 0
  end function prog_lorentz

  logical function prog_gauss(prog, r, amp, centre, width, alpha) result(ok)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: r
    integer, intent(out) :: amp, centre, width
    real(real64), intent(out) :: alpha
    integer, allocatable :: f(:)
    integer :: nf, i, other, e
    ok = .false.; amp = -1; centre = -1; width = -1; alpha = 0.0_real64
    allocate(f(16)); nf = 0
    call prog_flatten(prog, r, BIN_MUL, f, nf)
    if (nf /= 2) then; deallocate(f); return; end if
    other = -1
    do i = 1, nf
      if (prog_param(prog, f(i)) >= 0 .and. amp < 0) then
        amp = prog_param(prog, f(i))
      else if (other < 0) then
        other = f(i)
      end if
    end do
    deallocate(f)
    if (amp < 0 .or. other < 0) return
    e = other
    if (prog%kind(e) /= OP_UN .or. prog%sub(e) /= UN_EXP) return
    if (.not. prog_quad(prog, prog%a(e), centre, width, alpha)) return
    ok = alpha < 0.0_real64 .and. is_finite(alpha)
  end function prog_gauss

  integer function prog_lin_param(prog, r) result(v)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: r
    v = -1
    if (r < 1 .or. r > prog%nops) return
    if (prog%kind(r) /= OP_BIN .or. prog%sub(r) /= BIN_MUL) return
    if (prog_is_var0(prog, prog%a(r))) then; v = prog_param(prog, prog%b(r)); return; end if
    if (prog_is_var0(prog, prog%b(r))) then; v = prog_param(prog, prog%a(r)); return; end if
  end function prog_lin_param

  integer function prog_quad_param(prog, r) result(v)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: r
    logical :: x2a, x2b
    v = -1
    if (r < 1 .or. r > prog%nops) return
    if (prog%kind(r) /= OP_BIN .or. prog%sub(r) /= BIN_MUL) return
    x2a = prog%kind(prog%a(r)) == OP_POWI .and. prog%sub(prog%a(r)) == 2 .and. &
      prog_is_var0(prog, prog%a(prog%a(r)))
    x2b = prog%kind(prog%b(r)) == OP_POWI .and. prog%sub(prog%b(r)) == 2 .and. &
      prog_is_var0(prog, prog%a(prog%b(r)))
    if (x2a) then; v = prog_param(prog, prog%b(r)); return; end if
    if (x2b) then; v = prog_param(prog, prog%a(r)); return; end if
  end function prog_quad_param

  integer function prog_cos_mod(prog, r) result(v)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: r
    v = -1
    if (r >= 1 .and. r <= prog%nops .and. prog%kind(r) == OP_UN .and. prog%sub(r) == UN_COS) then
      v = prog_lin_param(prog, prog%a(r))
    end if
  end function prog_cos_mod

  integer function prog_sin_arg(prog, r) result(v)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: r
    v = -1
    if (r >= 1 .and. r <= prog%nops .and. prog%kind(r) == OP_UN .and. prog%sub(r) == UN_SIN) then
      v = prog%a(r)
    end if
  end function prog_sin_arg

  logical function prog_cos_term(prog, r, depth, modu) result(ok)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: r
    integer, intent(out) :: depth, modu
    integer, allocatable :: f(:)
    integer :: nf, i, p
    ok = .false.; depth = -1; modu = -1
    allocate(f(16)); nf = 0
    call prog_flatten(prog, r, BIN_MUL, f, nf)
    if (nf /= 2) then; deallocate(f); return; end if
    do i = 1, nf
      p = prog_param(prog, f(i))
      if (p >= 0 .and. depth < 0) depth = p
      p = prog_cos_mod(prog, f(i))
      if (p >= 0 .and. modu < 0) modu = p
    end do
    deallocate(f)
    ok = depth >= 0 .and. modu >= 0
  end function prog_cos_term

  logical function roles_distinct(roles, nroles, nparams) result(ok)
    integer, intent(in) :: roles(:), nroles, nparams
    integer :: i, j, cnt
    ok = .true.
    cnt = 0
    do i = 1, nroles
      if (roles(i) == ROLE_NONE) cycle
      cnt = cnt + 1
      do j = 1, i - 1
        if (roles(j) == roles(i)) then; ok = .false.; return; end if
      end do
    end do
    ok = ok .and. cnt == nparams
  end function roles_distinct

  subroutine detect_shape_prog(prog, nvars, nparams, shape)
    type(sf_program), intent(in) :: prog
    integer, intent(in) :: nvars, nparams
    type(sf_shape), intent(out) :: shape
    integer, allocatable :: terms(:)
    integer :: root, nterms, i, base, ga, gc, gw, la, lc, lw, amp, lin, quadp, phase
    integer :: depth, modu, carrier, env, ones, argsreg, amp2
    real(real64) :: galpha, lalpha, alpha
    logical :: hg, hl, ok
    shape%has = .false.
    if (nvars /= 1 .or. prog%nout < 1) return
    root = prog%out_reg(1)
    if (root < 1 .or. root > prog%nops) return
    allocate(terms(1024))
    if (prog%kind(root) == OP_BIN .and. prog%sub(root) == BIN_ADD) then
      nterms = 0
      call prog_flatten(prog, root, BIN_ADD, terms, nterms)
      base = -1; hg = .false.; hl = .false.; ga = -1; la = -1
      gc = -1; gw = -1; lc = -1; lw = -1; galpha = 0.0_real64; lalpha = 0.0_real64
      do i = 1, nterms
        if (base < 0) base = prog_param(prog, terms(i))
        if (.not. hg) then
          if (prog_gauss(prog, terms(i), amp, gc, gw, galpha)) then
            hg = .true.; ga = amp
          end if
        end if
        if (.not. hl) then
          if (prog_lorentz(prog, terms(i), amp, lc, lw, lalpha)) then
            hl = .true.; la = amp
          end if
        end if
      end do
      if (nterms == (merge(1, 0, base >= 0) + merge(1, 0, hg) + merge(1, 0, hl))) then
        if (hg .and. hl) then
          if (gc == lc .and. gw == lw .and. base >= 0) then
            shape%roles = [gc, gw, base, ga, la]
            shape%alpha = [galpha, lalpha]
            if (roles_distinct(shape%roles, 5, nparams)) then
              shape%kind = SHAPE_PEAK; shape%has = .true.
            end if
          end if
        else if (hg .and. base >= 0) then
          shape%roles = [gc, gw, base, ga, ROLE_NONE]
          shape%alpha = [galpha, 0.0_real64]
          if (roles_distinct(shape%roles, 5, nparams)) then
            shape%kind = SHAPE_PEAK; shape%has = .true.
          end if
        else if (hl .and. base >= 0) then
          shape%roles = [lc, lw, base, ROLE_NONE, la]
          shape%alpha = [0.0_real64, lalpha]
          if (roles_distinct(shape%roles, 5, nparams)) then
            shape%kind = SHAPE_PEAK; shape%has = .true.
          end if
        end if
      end if
      deallocate(terms); return
    end if
    if (prog%kind(root) /= OP_BIN .or. prog%sub(root) /= BIN_MUL) then
      deallocate(terms); return
    end if
    ! chirp first
    nterms = 0
    call prog_flatten(prog, root, BIN_MUL, terms, nterms)
    if (nterms == 2) then
      amp = -1; argsreg = -1
      do i = 1, nterms
        if (amp < 0) amp = prog_param(prog, terms(i))
        if (argsreg < 0) argsreg = prog_sin_arg(prog, terms(i))
      end do
      if (amp >= 0 .and. argsreg > 0) then
        block
          integer, allocatable :: tt(:)
          integer :: nt, j
          allocate(tt(64)); nt = 0
          call prog_flatten(prog, argsreg, BIN_ADD, tt, nt)
          if (nt == 3) then
            lin = -1; quadp = -1; phase = -1
            do j = 1, nt
              if (lin < 0) lin = prog_lin_param(prog, tt(j))
              if (quadp < 0) quadp = prog_quad_param(prog, tt(j))
              if (phase < 0) phase = prog_param(prog, tt(j))
            end do
            if (lin >= 0 .and. quadp >= 0 .and. phase >= 0) then
              shape%roles = [amp, lin, quadp, phase, ROLE_NONE]
              if (roles_distinct(shape%roles, 5, nparams)) then
                shape%kind = SHAPE_CHIRP; shape%has = .true.
              end if
            end if
          end if
          deallocate(tt)
        end block
      end if
    end if
    if (shape%has) then; deallocate(terms); return; end if
    ! AM
    if (nterms /= 3) then; deallocate(terms); return; end if
    amp = -1; carrier = -1; env = -1
    do i = 1, nterms
      if (amp < 0) amp = prog_param(prog, terms(i))
      argsreg = prog_sin_arg(prog, terms(i))
      if (argsreg > 0 .and. carrier < 0) carrier = prog_lin_param(prog, argsreg)
      if (prog_param(prog, terms(i)) < 0 .and. prog_sin_arg(prog, terms(i)) < 0 .and. env < 0) &
        env = terms(i)
    end do
    if (amp < 0 .or. carrier < 0 .or. env < 0) then; deallocate(terms); return; end if
    block
      integer, allocatable :: tt(:)
      integer :: nt, j
      allocate(tt(64)); nt = 0
      call prog_flatten(prog, env, BIN_ADD, tt, nt)
      ones = 0
      depth = -1; modu = -1
      do j = 1, nt
        if (prog_konst_is(prog, tt(j), 1.0_real64)) ones = ones + 1
        if (depth < 0) then
          if (prog_cos_term(prog, tt(j), amp2, modu)) then; depth = amp2; end if
        end if
      end do
      deallocate(tt)
      if (nt == 2 .and. ones == 1 .and. depth >= 0) then
        shape%roles = [amp, depth, modu, carrier, ROLE_NONE]
        shape%alpha = [0.0_real64, 0.0_real64]
        if (roles_distinct(shape%roles, 5, nparams)) then
          shape%kind = SHAPE_AM; shape%has = .true.
        end if
      end if
      alpha = 0.0_real64
    end block
    deallocate(terms)
    ok = shape%has
    if (ok) return
  end subroutine detect_shape_prog

end module sf_graph
