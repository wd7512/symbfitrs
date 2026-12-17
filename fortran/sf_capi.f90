! C ABI (iso_c_binding) between the CPython shim and the Fortran core.
module sf_capi
  use iso_c_binding
  use sf_model
  use sf_driver
  use iso_fortran_env, only: real64
  implicit none
  private

  public :: sf_rank_rtol, sf_compile, sf_free, sf_param_count, sf_var_count
  public :: sf_linear_count, sf_linear_index, sf_get_name
  public :: sf_evaluate, sf_fit, sf_fit_history_count, sf_copy_history

contains

  function sf_rank_rtol() bind(C, name="sf_rank_rtol") result(r)
    real(c_double) :: r
    r = real(RANK_RTOL_CONST, c_double)
  end function sf_rank_rtol

  subroutine write_err(buf, cap, msg)
    type(c_ptr), value, intent(in) :: buf
    integer(c_int), value, intent(in) :: cap
    character(len=*), intent(in) :: msg
    character(kind=c_char), pointer :: arr(:)
    integer :: n, i, lim
    if (cap <= 0 .or. .not. c_associated(buf)) return
    call c_f_pointer(buf, arr, [cap])
    n = len_trim(msg)
    lim = min(n, int(cap) - 1)
    do i = 1, lim
      arr(i) = msg(i:i)
    end do
    arr(lim + 1) = c_null_char
  end subroutine write_err

  subroutine buf_to_string(ptr, n, s)
    type(c_ptr), value, intent(in) :: ptr
    integer(c_int), value, intent(in) :: n
    character(len=:), allocatable, intent(out) :: s
    character(kind=c_char), pointer :: arr(:)
    integer :: i
    if (n <= 0) then
      allocate(character(len=0) :: s)
      s = ''
      return
    end if
    call c_f_pointer(ptr, arr, [int(n)])
    allocate(character(len=int(n)) :: s)
    do i = 1, int(n)
      s(i:i) = arr(i)
    end do
  end subroutine buf_to_string

  subroutine packed_names(bufptr, lensptr, count, names128)
    type(c_ptr), value, intent(in) :: bufptr, lensptr
    integer(c_int), value, intent(in) :: count
    character(len=128), intent(out) :: names128(*)
    character(kind=c_char), pointer :: arr(:)
    integer(c_int), pointer :: lens(:)
    integer :: total, i, off, ln, lim, k
    total = 0
    if (count <= 0) return
    call c_f_pointer(lensptr, lens, [int(count)])
    do i = 1, int(count)
      total = total + lens(i)
    end do
    if (total <= 0) return
    call c_f_pointer(bufptr, arr, [total])
    off = 0
    do i = 1, int(count)
      ln = lens(i)
      lim = min(ln, 128)
      names128(i) = ''
      do k = 1, lim
        names128(i)(k:k) = arr(off + k)
      end do
      off = off + ln
    end do
  end subroutine packed_names

  integer(c_int) function sf_compile(expr_ptr, expr_len, nvars, vars_buf, vars_lens, &
      has_params, nparams, params_buf, params_lens, handle_out, err_buf, err_cap) &
      bind(C, name="sf_compile") result(rc)
    type(c_ptr), value, intent(in) :: expr_ptr, vars_buf, vars_lens, params_buf, params_lens
    integer(c_int), value, intent(in) :: expr_len, nvars, has_params, nparams, err_cap
    type(c_ptr), intent(inout) :: handle_out
    type(c_ptr), value, intent(in) :: err_buf
    character(len=:), allocatable :: expr
    character(len=128), allocatable :: vars128(:), params128(:)
    type(sf_model_state), pointer :: model
    character(len=1024) :: err
    logical :: ok
    rc = 1
    handle_out = c_null_ptr
    call buf_to_string(expr_ptr, expr_len, expr)
    allocate(vars128(max(1, nvars)), params128(max(1, nparams)))
    vars128 = ''; params128 = ''
    if (nvars > 0) call packed_names(vars_buf, vars_lens, nvars, vars128)
    if (has_params /= 0 .and. nparams > 0) &
      call packed_names(params_buf, params_lens, nparams, params128)
    call compile_model(expr, vars128, int(nvars), has_params /= 0, params128, int(nparams), &
      model, err, ok)
    deallocate(vars128, params128)
    if (allocated(expr)) deallocate(expr)
    if (.not. ok) then
      call write_err(err_buf, err_cap, trim(err))
      if (associated(model)) call model_free(model)
      return
    end if
    handle_out = c_loc(model)
    rc = 0
  end function sf_compile

  subroutine sf_free(handle) bind(C, name="sf_free")
    type(c_ptr), value, intent(in) :: handle
    type(sf_model_state), pointer :: model
    if (.not. c_associated(handle)) return
    call c_f_pointer(handle, model)
    call model_free(model)
  end subroutine sf_free

  integer(c_int) function sf_param_count(handle) bind(C, name="sf_param_count") result(n)
    type(c_ptr), value, intent(in) :: handle
    type(sf_model_state), pointer :: model
    n = 0
    if (.not. c_associated(handle)) return
    call c_f_pointer(handle, model)
    n = int(model%nparams, c_int)
  end function sf_param_count

  integer(c_int) function sf_var_count(handle) bind(C, name="sf_var_count") result(n)
    type(c_ptr), value, intent(in) :: handle
    type(sf_model_state), pointer :: model
    n = 0
    if (.not. c_associated(handle)) return
    call c_f_pointer(handle, model)
    n = int(model%nvars, c_int)
  end function sf_var_count

  integer(c_int) function sf_linear_count(handle) bind(C, name="sf_linear_count") result(n)
    type(c_ptr), value, intent(in) :: handle
    type(sf_model_state), pointer :: model
    n = 0
    if (.not. c_associated(handle)) return
    call c_f_pointer(handle, model)
    n = int(size(model%linear), c_int)
  end function sf_linear_count

  integer(c_int) function sf_linear_index(handle, idx) bind(C, name="sf_linear_index") result(v)
    type(c_ptr), value, intent(in) :: handle
    integer(c_int), value, intent(in) :: idx
    type(sf_model_state), pointer :: model
    v = -1
    if (.not. c_associated(handle)) return
    call c_f_pointer(handle, model)
    if (idx >= 0 .and. int(idx) < size(model%linear)) v = int(model%linear(int(idx) + 1), c_int)
  end function sf_linear_index

  integer(c_int) function sf_get_name(handle, which, idx, buf, cap) &
      bind(C, name="sf_get_name") result(n)
    type(c_ptr), value, intent(in) :: handle
    integer(c_int), value, intent(in) :: which, idx, cap
    type(c_ptr), value, intent(in) :: buf
    type(sf_model_state), pointer :: model
    character(len=:), allocatable :: s
    character(kind=c_char), pointer :: arr(:)
    integer :: lim, i
    n = 0
    if (.not. c_associated(handle)) return
    call c_f_pointer(handle, model)
    if (which == 0) then
      if (idx < 0 .or. int(idx) >= model%nparams) return
      allocate(character(len=len_trim(model%params(int(idx) + 1))) :: s)
      s = trim(model%params(int(idx) + 1))
    else
      if (idx < 0 .or. int(idx) >= model%nvars) return
      allocate(character(len=len_trim(model%variables(int(idx) + 1))) :: s)
      s = trim(model%variables(int(idx) + 1))
    end if
    n = int(len(s), c_int)
    if (cap > 0 .and. c_associated(buf)) then
      call c_f_pointer(buf, arr, [int(cap)])
      lim = min(len(s), int(cap) - 1)
      do i = 1, lim
        arr(i) = s(i:i)
      end do
      arr(lim + 1) = c_null_char
    end if
    deallocate(s)
  end function sf_get_name

  subroutine doubles_from_ptr(ptr, n, arr)
    type(c_ptr), value, intent(in) :: ptr
    integer(c_int), value, intent(in) :: n
    real(c_double), pointer, intent(out) :: arr(:)
    if (n <= 0 .or. .not. c_associated(ptr)) then
      nullify(arr); return
    end if
    call c_f_pointer(ptr, arr, [int(n)])
  end subroutine doubles_from_ptr

  integer(c_int) function sf_evaluate(handle, ncols, col_lens_ptr, cols_ptr, params_ptr, plen, &
      jac, out_ptr, out_cap, out_count_ptr, err_buf, err_cap) bind(C, name="sf_evaluate") result(rc)
    type(c_ptr), value, intent(in) :: handle, col_lens_ptr, cols_ptr, params_ptr, out_ptr, err_buf
    integer(c_int), value, intent(in) :: ncols, plen, jac, out_cap, err_cap
    type(c_ptr), value, intent(in) :: out_count_ptr
    type(sf_model_state), pointer :: model
    integer(c_int), pointer :: col_lens(:), out_count(:)
    real(c_double), pointer :: cols(:), params(:), outp(:)
    real(real64), allocatable :: outflat(:), outf(:)
    integer :: total, i, oc
    character(len=1024) :: err
    logical :: ok
    rc = 1
    if (.not. c_associated(handle)) then
      call write_err(err_buf, err_cap, 'null model handle'); return
    end if
    call c_f_pointer(handle, model)
    if (ncols > 0) then
      call c_f_pointer(col_lens_ptr, col_lens, [int(ncols)])
    else
      nullify(col_lens)
    end if
    total = 0
    do i = 1, int(ncols)
      total = total + col_lens(i)
    end do
    call doubles_from_ptr(cols_ptr, int(total, c_int), cols)
    call doubles_from_ptr(params_ptr, plen, params)
    oc = 0
    if (jac /= 0) then; oc = model%nparams; else; oc = 1; end if
    ! evaluate straight into the caller's buffer when it fits (the C shim
    ! sizes it exactly); the allocatable path is the fallback
    if (out_cap >= oc * max(1, total) .and. c_associated(out_ptr)) then
      call c_f_pointer(out_ptr, outp, [int(out_cap)])
      call evaluate_arrays(model, int(ncols), col_lens, cols, params, int(plen), jac /= 0, &
        outp, oc, err, ok)
      if (.not. ok) then
        call write_err(err_buf, err_cap, trim(err))
        if (associated(cols)) nullify(cols)
        if (associated(params)) nullify(params)
        if (associated(col_lens)) nullify(col_lens)
        return
      end if
    else
      allocate(outflat(max(1, oc * max(1, total))))
      call evaluate_arrays(model, int(ncols), col_lens, cols, params, int(plen), jac /= 0, &
        outflat, oc, err, ok)
      if (.not. ok) then
        call write_err(err_buf, err_cap, trim(err))
        if (associated(cols)) nullify(cols)
        if (associated(params)) nullify(params)
        if (associated(col_lens)) nullify(col_lens)
        deallocate(outflat)
        return
      end if
      if (out_cap > 0 .and. c_associated(out_ptr)) then
        call c_f_pointer(out_ptr, outp, [int(out_cap)])
        outp(1:min(int(out_cap), size(outflat))) = outflat(1:min(int(out_cap), size(outflat)))
      end if
      deallocate(outflat)
    end if
    call c_f_pointer(out_count_ptr, out_count, [1])
    out_count(1) = int(oc, c_int)
    if (associated(cols)) nullify(cols)
    if (associated(params)) nullify(params)
    if (associated(col_lens)) nullify(col_lens)
    rc = 0
  end function sf_evaluate

  integer(c_int) function sf_fit(handle, ncols, col_lens_ptr, cols_ptr, &
      y_ptr, y_len, w_ptr, w_len, p0_ptr, p0_len, budget_ms, history, &
      has_lo, lo_len, lo_ptr, has_hi, hi_len, hi_ptr, &
      params_ptr, params_cap, loss_ptr, status_ptr, reason_ptr, msg_buf, msg_cap, &
      nfev_ptr, time_ptr, steps_ptr, nonfinite_ptr, err_buf, err_cap) &
      bind(C, name="sf_fit") result(rc)
    type(c_ptr), value, intent(in) :: handle, col_lens_ptr, cols_ptr, y_ptr, w_ptr, p0_ptr
    type(c_ptr), value, intent(in) :: lo_ptr, hi_ptr, params_ptr, loss_ptr, status_ptr
    type(c_ptr), value, intent(in) :: reason_ptr, msg_buf, nfev_ptr, time_ptr, steps_ptr
    type(c_ptr), value, intent(in) :: nonfinite_ptr, err_buf
    integer(c_int), value, intent(in) :: ncols, y_len, w_len, p0_len, history
    integer(c_int), value, intent(in) :: has_lo, lo_len, has_hi, hi_len
    integer(c_int), value, intent(in) :: params_cap, msg_cap, err_cap
    real(c_double), value, intent(in) :: budget_ms
    type(sf_model_state), pointer :: model
    integer(c_int), pointer :: col_lens(:), status_p(:), reason_p(:), nfev_p(:), steps_p(:), nonf_p(:)
    real(c_double), pointer :: cols(:), yarr(:), warr(:), p0arr(:), loarr(:), hiarr(:), params_out(:), loss_p(:), time_p(:)
    real(real64), allocatable :: out_params(:)
    character(len=1024) :: err, msg
    integer :: total, i, st, rs, nf, steps_i, nonf_i
    real(real64) :: loss_v, time_v
    logical :: okrun
    rc = 1
    if (.not. c_associated(handle)) then
      call write_err(err_buf, err_cap, 'null model handle'); return
    end if
    call c_f_pointer(handle, model)
    if (ncols > 0) then
      call c_f_pointer(col_lens_ptr, col_lens, [int(ncols)])
    else
      nullify(col_lens)
    end if
    total = 0
    do i = 1, int(ncols)
      total = total + col_lens(i)
    end do
    call doubles_from_ptr(cols_ptr, int(total, c_int), cols)
    call doubles_from_ptr(y_ptr, y_len, yarr)
    if (w_len > 0) then; call doubles_from_ptr(w_ptr, w_len, warr)
    else; nullify(warr); end if
    if (p0_len > 0) then; call doubles_from_ptr(p0_ptr, p0_len, p0arr)
    else; nullify(p0arr); end if
    if (has_lo /= 0) then; call doubles_from_ptr(lo_ptr, lo_len, loarr)
    else; nullify(loarr); end if
    if (has_hi /= 0) then; call doubles_from_ptr(hi_ptr, hi_len, hiarr)
    else; nullify(hiarr); end if
    ! fit straight into the caller's params buffer when it fits (the C shim
    ! sizes it to nparams); the allocatable is the fallback
    if (params_cap >= model%nparams .and. c_associated(params_ptr)) then
      call c_f_pointer(params_ptr, params_out, [model%nparams])
      call fit_one(model, int(ncols), col_lens, cols, int(y_len), yarr, w_len > 0, int(w_len), warr, &
        p0_len > 0, int(p0_len), p0arr, real(budget_ms, real64), history /= 0, &
        has_lo /= 0, int(lo_len), loarr, has_hi /= 0, int(hi_len), hiarr, &
        params_out, loss_v, st, rs, msg, nf, time_v, &
        steps_i, nonf_i, err, okrun)
    else
      allocate(out_params(model%nparams))
      call fit_one(model, int(ncols), col_lens, cols, int(y_len), yarr, w_len > 0, int(w_len), warr, &
        p0_len > 0, int(p0_len), p0arr, real(budget_ms, real64), history /= 0, &
        has_lo /= 0, int(lo_len), loarr, has_hi /= 0, int(hi_len), hiarr, &
        out_params, loss_v, st, rs, msg, nf, time_v, &
        steps_i, nonf_i, err, okrun)
    end if
    if (associated(cols)) nullify(cols)
    if (associated(yarr)) nullify(yarr)
    if (associated(warr)) nullify(warr)
    if (associated(p0arr)) nullify(p0arr)
    if (associated(loarr)) nullify(loarr)
    if (associated(hiarr)) nullify(hiarr)
    if (associated(col_lens)) nullify(col_lens)
    if (.not. okrun) then
      call write_err(err_buf, err_cap, trim(err))
      if (allocated(out_params)) deallocate(out_params)
      return
    end if
    if (allocated(out_params) .and. params_cap > 0 .and. c_associated(params_ptr)) then
      call c_f_pointer(params_ptr, params_out, [int(params_cap)])
      params_out(1:min(int(params_cap), model%nparams)) = &
        out_params(1:min(int(params_cap), model%nparams))
    end if
    call c_f_pointer(loss_ptr, loss_p, [1]); loss_p(1) = loss_v
    call c_f_pointer(status_ptr, status_p, [1]); status_p(1) = int(st, c_int)
    call c_f_pointer(reason_ptr, reason_p, [1]); reason_p(1) = int(rs, c_int)
    call c_f_pointer(nfev_ptr, nfev_p, [1]); nfev_p(1) = int(nf, c_int)
    call c_f_pointer(time_ptr, time_p, [1]); time_p(1) = time_v
    call c_f_pointer(steps_ptr, steps_p, [1]); steps_p(1) = int(steps_i, c_int)
    call c_f_pointer(nonfinite_ptr, nonf_p, [1]); nonf_p(1) = int(nonf_i, c_int)
    call write_err(msg_buf, msg_cap, trim(msg))
    if (allocated(out_params)) deallocate(out_params)
    rc = 0
  end function sf_fit

  integer(c_int) function sf_fit_history_count(handle) bind(C, name="sf_fit_history_count") result(n)
    type(c_ptr), value, intent(in) :: handle
    type(sf_model_state), pointer :: model
    n = 0
    if (.not. c_associated(handle)) return
    call c_f_pointer(handle, model)
    n = int(model%hist_n, c_int)
  end function sf_fit_history_count

  integer(c_int) function sf_copy_history(handle, t_ptr, l_ptr, cap) &
      bind(C, name="sf_copy_history") result(n)
    type(c_ptr), value, intent(in) :: handle, t_ptr, l_ptr
    integer(c_int), value, intent(in) :: cap
    type(sf_model_state), pointer :: model
    real(c_double), pointer :: tp(:), lp(:)
    integer :: lim
    n = 0
    if (.not. c_associated(handle)) return
    call c_f_pointer(handle, model)
    n = int(model%hist_n, c_int)
    lim = min(model%hist_n, int(cap))
    if (lim > 0) then
      call c_f_pointer(t_ptr, tp, [lim])
      call c_f_pointer(l_ptr, lp, [lim])
      tp = model%hist_t(1:lim)
      lp = model%hist_loss(1:lim)
    end if
  end function sf_copy_history


end module sf_capi
