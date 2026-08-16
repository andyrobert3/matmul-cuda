cmake_minimum_required(VERSION 3.18)

# Set this before CUDA language detection so CMake does not select a compiler-specific
# architecture as the default. Callers can override it with -D at configure time.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  set(CMAKE_CUDA_ARCHITECTURES 80 CACHE STRING
      "CUDA architectures to build (80 targets the benchmark A100)" FORCE)
endif()

project(matmul_cuda LANGUAGES CXX)

include(CheckLanguage)
check_language(CUDA)
if(NOT CMAKE_CUDA_COMPILER)
  message(FATAL_ERROR
    "matmul-cuda requires nvcc; see AGENTS.md for the remote CUDA/GPU workflow")
endif()
enable_language(CUDA)

if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 11.0)
  message(FATAL_ERROR "matmul-cuda requires CUDA 11 or newer")
endif()

find_package(CUDAToolkit 11.0 REQUIRED)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

add_executable(matmul_bench src/benchmark.cu)
target_include_directories(matmul_bench PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(matmul_bench PRIVATE CUDA::cudart CUDA::cublas)
target_compile_options(matmul_bench PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-march=native>)
