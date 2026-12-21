cmake_minimum_required(VERSION 3.22)

# This machine's gfortran lives in Homebrew; prefer it when no compiler was chosen.
if(NOT DEFINED CMAKE_Fortran_COMPILER AND EXISTS "/opt/homebrew/bin/gfortran")
  set(CMAKE_Fortran_COMPILER "/opt/homebrew/bin/gfortran" CACHE FILEPATH "Fortran compiler" FORCE)
endif()

project(symbfitrs LANGUAGES C Fortran)

find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(symbfitrs_core STATIC
  fortran/sf_clock.c
  fortran/sf_vec.c
  fortran/sf_model.f90
  fortran/sf_graph.f90
  fortran/sf_eval.f90
  fortran/sf_linalg.f90
  fortran/sf_solver.f90
  fortran/sf_estimators.f90
  fortran/sf_driver.f90
  fortran/sf_capi.f90
)
target_compile_options(symbfitrs_core PRIVATE
  $<$<COMPILE_LANGUAGE:Fortran>:-O3 -funroll-loops -std=gnu>
  $<$<COMPILE_LANGUAGE:C>:-O3>)

# Cross-file inlining (LTO), and no errno/trap bookkeeping around libm calls.
# No -ffast-math and no -march, so the build stays portable. GCC may pick its
# vector libm (libmvec) in more loops, so last-bit results can differ.
include(CheckIPOSupported)
check_ipo_supported(RESULT _sf_ipo LANGUAGES C Fortran)
if(_sf_ipo)
  set_property(TARGET symbfitrs_core PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
endif()
if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
  target_compile_options(symbfitrs_core PRIVATE -fno-semantic-interposition
    -fno-math-errno -fno-trapping-math)
endif()

# LAPACK (dgesvd / dgeev / dpotrf) via the Accelerate framework on macOS,
# plain -llapack elsewhere.
if(APPLE)
  find_library(ACCELERATE_FRAMEWORK Accelerate)
  if(ACCELERATE_FRAMEWORK)
    target_link_libraries(symbfitrs_core PUBLIC "-framework Accelerate")
  endif()
else()
  find_library(LAPACK_LIBRARY NAMES lapack)
  if(LAPACK_LIBRARY)
    target_link_libraries(symbfitrs_core PUBLIC ${LAPACK_LIBRARY})
  endif()
  find_library(BLAS_LIBRARY NAMES blas)
  if(BLAS_LIBRARY)
    target_link_libraries(symbfitrs_core PUBLIC ${BLAS_LIBRARY})
  endif()
endif()

add_library(_core MODULE csrc/_core.c)
target_link_libraries(_core PRIVATE symbfitrs_core Python3::Module)
if(_sf_ipo)
  set_property(TARGET _core PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
endif()
if(DEFINED Python3_EXTENSION_SUFFIX AND Python3_EXTENSION_SUFFIX)
  set(_sf_suffix "${Python3_EXTENSION_SUFFIX}")
else()
  set(_sf_suffix ".so")
endif()
set_target_properties(_core PROPERTIES OUTPUT_NAME "_core" PREFIX "" SUFFIX "${_sf_suffix}")

install(TARGETS _core LIBRARY DESTINATION symbfitrs)
# The Python sources themselves are installed by scikit-build-core
# (wheel.packages discovery of python/symbfitrs), not by CMake, so that
# editable installs map symbfitrs.__file__ into the source tree.
