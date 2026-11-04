cmake_minimum_required(VERSION 3.20)
project(KireiStrataDS41_CUDA3090 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Force Ampere sm_86 native code generation (RTX 3090 / GA102)
set(CMAKE_CUDA_ARCHITECTURES "86")

# Enable aggressive math optimizations and architecture features
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math -Xcompiler -O3,-march=native,-fPIC")

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/cuda
)

file(GLOB_RECURSE CUDA_SOURCES
    src/cuda/*.cu
    src/cuda/*.cpp
)

add_library(kirei_cuda_sm86 STATIC ${CUDA_SOURCES})
target_compile_definitions(kirei_cuda_sm86 PUBLIC
    STRIX_ENABLE_CUDA_DS41=1
    STRIX_ENABLE_CUDA_TRELLIS=1
    STRIX_AMPERE_SM86=1
)

message(STATUS "Configured KireiStrataDS41 for NVIDIA RTX 3090 (sm_86 Ampere)")

