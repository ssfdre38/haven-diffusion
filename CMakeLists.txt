cmake_minimum_required(VERSION 3.20)
project(haven_diffusion VERSION 0.7.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(HAVEN_DIFF_ENABLE_OPENMP "Enable OpenMP parallel loops" ON)
option(HAVEN_DIFF_ENABLE_AVX2 "Enable x86_64 AVX2/FMA/F16C SIMD kernels" ON)
option(HAVEN_DIFF_BUILD_TESTS "Build unit and numerical parity tests" ON)

if(MSVC)
    add_compile_options(/W4 /O2 /utf-8)
    if(HAVEN_DIFF_ENABLE_AVX2)
        add_compile_options(/arch:AVX2)
    endif()
    add_compile_definitions(NOMINMAX _CRT_SECURE_NO_WARNINGS)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -O3)
    if(HAVEN_DIFF_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        add_compile_options(-mavx2 -mfma -mf16c)
    endif()
    if(WIN32)
        add_compile_definitions(NOMINMAX)
    endif()
endif()

if(HAVEN_DIFF_ENABLE_OPENMP)
    find_package(OpenMP)
endif()

add_library(haven_diff_core STATIC
    src/arena.cpp
    src/tensor.cpp
    src/weights.cpp
    src/compute.cpp
    src/quant.cpp
    src/backend.cpp
    src/haven_memory.cpp
    src/lora.cpp
    src/tokenizer.cpp
    src/clip.cpp
    src/t5.cpp
    src/vae.cpp
    src/unet.cpp
    src/diffusion_forge.cpp
    src/flux.cpp
    src/scheduler.cpp
    src/image_io.cpp
    src/pipeline.cpp
    src/haven_features.cpp
)

target_include_directories(haven_diff_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(haven_diff_core PUBLIC OpenMP::OpenMP_CXX)
endif()

add_executable(haven-diff-cli src/cli_main.cpp)
target_link_libraries(haven-diff-cli PRIVATE haven_diff_core)

add_executable(haven-diff-server src/server_main.cpp)
target_link_libraries(haven-diff-server PRIVATE haven_diff_core)
if(WIN32)
    target_link_libraries(haven-diff-server PRIVATE ws2_32)
else()
    find_package(Threads REQUIRED)
    target_link_libraries(haven-diff-server PRIVATE Threads::Threads)
endif()

if(HAVEN_DIFF_BUILD_TESTS)
    enable_testing()
    add_executable(haven_diff_tests tests/test_framework.cpp)
    target_link_libraries(haven_diff_tests PRIVATE haven_diff_core)
    add_test(NAME haven_diff_core_tests COMMAND haven_diff_tests)
endif()
