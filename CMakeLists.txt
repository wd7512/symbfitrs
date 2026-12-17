cmake_minimum_required(VERSION 3.22)

project(symbfitrs LANGUAGES C CXX)

find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# The engine is translated module-for-module from the Fortran branch.
# Rounds 2-3 add sf_linalg, sf_solver, sf_estimators, sf_driver and sf_capi;
# they are deliberately absent here (no stubs), so the link of _core against
# the full C ABI is expected to fail until those modules land.
add_library(symbfitrs_core STATIC
  cpp/sf_clock.c
  cpp/sf_vec.c
  cpp/sf_model.cpp
  cpp/sf_graph.cpp
  cpp/sf_eval.cpp
  cpp/sf_linalg.cpp
  cpp/sf_solver.cpp
  cpp/sf_estimators.cpp
  cpp/sf_driver.cpp
  cpp/sf_capi.cpp
)
target_compile_features(symbfitrs_core PRIVATE cxx_std_17)
target_compile_options(symbfitrs_core PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -std=c++17>
  $<$<COMPILE_LANGUAGE:C>:-O3>)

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
