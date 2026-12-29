cmake_minimum_required(VERSION 3.28)
project(jax_llvm_runtime LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(Threads REQUIRED)

add_library(jax_llvm_runtime SHARED
  runtime/barrier.cc
  runtime/blas_threads.cc
  runtime/foreign_calls.cc
  runtime/memory.cc
  runtime/program.cc
  runtime/shared_memory.cc
  runtime/symbols.cc
  runtime/thread_pool.cc)
target_include_directories(jax_llvm_runtime PRIVATE runtime)
target_compile_features(jax_llvm_runtime PRIVATE cxx_std_20)
set_target_properties(jax_llvm_runtime PROPERTIES CXX_SCAN_FOR_MODULES OFF)
target_link_libraries(jax_llvm_runtime PRIVATE Threads::Threads)
set_target_properties(jax_llvm_runtime PROPERTIES CXX_VISIBILITY_PRESET hidden CXX_EXTENSIONS OFF)
if(WIN32)
  set_target_properties(jax_llvm_runtime PROPERTIES PREFIX "")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_options(jax_llvm_runtime PRIVATE
    -Wl,--gc-sections -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/runtime/exports.map)
endif()
if(MSVC)
  target_compile_options(jax_llvm_runtime PRIVATE /W4)
else()
  target_compile_options(jax_llvm_runtime PRIVATE -Wall -Wextra)
endif()

# Mathematical functions for SIMD registers, which are needed wherever the C library has none.  An installed version
# is preferred to a download.
option(JAX_LLVM_WITH_SLEEF "Include functions of the SLEEF library" ON)
if(JAX_LLVM_WITH_SLEEF)
  enable_language(C)
  include(FetchContent)
  FetchContent_Declare(sleef
    URL https://github.com/shibatch/sleef/archive/refs/tags/3.9.0.tar.gz
    URL_HASH SHA256=af60856abac08a3b5e72a8d156dd71fec1f7ac23de8ee67793f45f9edcdf0908
    DOWNLOAD_EXTRACT_TIMESTAMP OFF EXCLUDE_FROM_ALL
    FIND_PACKAGE_ARGS 3.9)
  set(SLEEF_BUILD_SHARED_LIBS OFF)
  foreach(part GNUABI_LIBS TESTS)
    set(SLEEF_BUILD_${part} OFF)
  endforeach()
  foreach(extension AVX FMA4 SVE)
    set(SLEEF_DISABLE_${extension} ON)
  endforeach()
  if(NOT MSVC)
    string(APPEND CMAKE_C_FLAGS " -ffunction-sections -fdata-sections")  # lets the linker omit unused functions
  endif()
  FetchContent_MakeAvailable(sleef)
  target_compile_definitions(jax_llvm_runtime PRIVATE JAX_LLVM_WITH_SLEEF)
  target_link_libraries(jax_llvm_runtime PRIVATE $<IF:$<TARGET_EXISTS:sleef::sleef>,sleef::sleef,sleef>)
endif()

install(TARGETS jax_llvm_runtime LIBRARY DESTINATION jax_llvm RUNTIME DESTINATION jax_llvm)
if(JAX_LLVM_BILL_OF_MATERIALS)  # written by packaging/build_wheels.py
  install(FILES ${JAX_LLVM_BILL_OF_MATERIALS} DESTINATION ${SKBUILD_METADATA_DIR}/sboms)
endif()
