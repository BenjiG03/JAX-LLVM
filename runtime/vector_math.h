// Mathematical functions of the SLEEF library for SIMD registers, under the names that glibc gives to its own.
//
// Generated code calls them wherever the C library has no such functions: with other operating systems than Linux, and
// with old versions of glibc.
#pragma once

// The versions of a function for different registers.  ``u10`` stands for errors of up to 1.0 units in the last place.
#if defined(__aarch64__) || defined(_M_ARM64)
#define JAX_LLVM_VERSIONS(USE, name, accuracy, arguments) \
  USE("_ZGVnN2" #arguments "_" #name, Sleef_##name##d2_##accuracy##advsimd) \
  USE("_ZGVnN4" #arguments "_" #name "f", Sleef_##name##f4_##accuracy##advsimd)
#else
#define JAX_LLVM_VERSIONS(USE, name, accuracy, arguments) \
  USE("_ZGVdN4" #arguments "_" #name, Sleef_##name##d4_##accuracy##avx2) \
  USE("_ZGVdN8" #arguments "_" #name "f", Sleef_##name##f8_##accuracy##avx2) \
  USE("_ZGVeN8" #arguments "_" #name, Sleef_##name##d8_##accuracy##avx512f) \
  USE("_ZGVeN16" #arguments "_" #name "f", Sleef_##name##f16_##accuracy##avx512f)
#endif

#define JAX_LLVM_VECTOR_FUNCTIONS(USE) \
  JAX_LLVM_VERSIONS(USE, acos, u10, v) JAX_LLVM_VERSIONS(USE, acosh, u10, v) JAX_LLVM_VERSIONS(USE, asin, u10, v) \
  JAX_LLVM_VERSIONS(USE, asinh, u10, v) JAX_LLVM_VERSIONS(USE, atan, u10, v) JAX_LLVM_VERSIONS(USE, atanh, u10, v) \
  JAX_LLVM_VERSIONS(USE, cbrt, u10, v) JAX_LLVM_VERSIONS(USE, cos, u10, v) JAX_LLVM_VERSIONS(USE, cosh, u10, v) \
  JAX_LLVM_VERSIONS(USE, erf, u10, v) JAX_LLVM_VERSIONS(USE, erfc, u15, v) JAX_LLVM_VERSIONS(USE, exp2, u10, v) \
  JAX_LLVM_VERSIONS(USE, expm1, u10, v) JAX_LLVM_VERSIONS(USE, log, u10, v) JAX_LLVM_VERSIONS(USE, log10, u10, v) \
  JAX_LLVM_VERSIONS(USE, log1p, u10, v) JAX_LLVM_VERSIONS(USE, log2, u10, v) JAX_LLVM_VERSIONS(USE, sin, u10, v) \
  JAX_LLVM_VERSIONS(USE, sinh, u10, v) JAX_LLVM_VERSIONS(USE, tan, u10, v) JAX_LLVM_VERSIONS(USE, atan2, u10, vv) \
  JAX_LLVM_VERSIONS(USE, hypot, u05, vv) JAX_LLVM_VERSIONS(USE, pow, u10, vv)

// SLEEF's header only declares functions for the instructions that the compiler may use, but addresses need no types.
#define JAX_LLVM_DECLARE(name, function) void function();
extern "C" {
JAX_LLVM_VECTOR_FUNCTIONS(JAX_LLVM_DECLARE)
}
