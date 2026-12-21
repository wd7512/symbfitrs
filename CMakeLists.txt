cmake_minimum_required(VERSION 3.22)

project(symbfitrs LANGUAGES C CXX)

find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(symbfitrs_core STATIC
  cpp/sf_clock.c
  cpp/sf_vec.c
  cpp/sf_kernels.cpp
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
# No semantic interposition and hidden visibility let the small cross-module
# helpers inline, as they do in the Rust build.
set(SF_FLAGS -O3 -fno-math-errno -fno-semantic-interposition -ffp-contract=off)
target_compile_options(symbfitrs_core PRIVATE ${SF_FLAGS})
set_target_properties(symbfitrs_core PROPERTIES
  CXX_VISIBILITY_PRESET hidden C_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

include(CheckIPOSupported)
check_ipo_supported(RESULT SF_IPO)

# LAPACK (dgeev only; the dense kernels are in sf_kernels.cpp) via the Accelerate framework on macOS,
# plain -llapack elsewhere.
if(APPLE)
  find_library(ACCELERATE_FRAMEWORK Accelerate)
  if(ACCELERATE_FRAMEWORK)
    target_link_libraries(symbfitrs_core PUBLIC "-framework Accelerate")
  endif()
else()
  # Required: without it the module builds but fails to import.
  find_library(LAPACK_LIBRARY NAMES lapack REQUIRED)
  target_link_libraries(symbfitrs_core PUBLIC ${LAPACK_LIBRARY})
  find_library(BLAS_LIBRARY NAMES blas)
  if(BLAS_LIBRARY)
    target_link_libraries(symbfitrs_core PUBLIC ${BLAS_LIBRARY})
  endif()
endif()

add_library(_core MODULE csrc/_core.c)
target_link_libraries(_core PRIVATE symbfitrs_core Python3::Module)
target_compile_options(_core PRIVATE ${SF_FLAGS})
set_target_properties(_core PROPERTIES C_VISIBILITY_PRESET hidden)
if(SF_IPO)
  set_target_properties(symbfitrs_core _core PROPERTIES INTERPROCEDURAL_OPTIMIZATION ON)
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
