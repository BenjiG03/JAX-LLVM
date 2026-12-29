// The functions that generated code can refer to by name.
//
// Looking up symbols in the whole process works differently on every operating system, and some libraries
// do not have all of these functions.
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstring>

#include "barrier.h"
#include "blas_threads.h"
#include "export.h"
#include "program.h"
#include "thread_pool.h"

#if defined(JAX_LLVM_WITH_SLEEF)
#include "vector_math.h"
#endif

extern "C" {
void jax_llvm_parallel_for(jax_llvm::ChunkFunction*, void*, int64_t, int64_t, int64_t);
void jax_llvm_run_team(jax_llvm::ChunkFunction*, void*, int64_t);
int32_t jax_llvm_arrive(jax_llvm::Barrier*, int64_t);
void jax_llvm_open_barrier(jax_llvm::Barrier*);
void jax_llvm_wait_for_team(jax_llvm::Barrier*, int64_t);
int32_t jax_llvm_enter_blas(int32_t);
void jax_llvm_leave_blas(int32_t);
void jax_llvm_prefer_huge_pages(void*, int64_t);
void jax_llvm_call_handler(jax_llvm::Execution*, const void*, void* const*, int64_t);
void jax_llvm_call_python(jax_llvm::Execution*, int64_t, void* const*);
#if defined(_WIN32)
void __chkstk();  // code with large stack frames touches their pages by means of this function
#endif
}

namespace jax_llvm {
namespace {

using Complex = std::complex<double>;

// The number is replaced by the result.  Passing complex numbers by value differs between platforms.
template <Complex (*function)(const Complex&)>
void ApplyComplex(Complex* z) {
  *z = function(*z);
}

// The C library stores the sign of the gamma function in a global variable, for which threads would compete.
double LogGamma(double x) {
#if defined(__GLIBC__) || defined(__APPLE__)
  int sign;
  return lgamma_r(x, &sign);
#else
  return std::lgamma(x);
#endif
}

// Tangents of infinite real numbers are undefined, but C libraries disagree about the imaginary part.
Complex Tangent(const Complex& z) {
  const bool is_undefined = std::isinf(z.real()) && std::isfinite(z.imag());
  return is_undefined ? Complex(std::nan(""), std::nan("")) : std::tan(z);
}

void ComplexPower(Complex* base, const Complex* exponent) { *base = std::pow(*base, *exponent); }

// Programs take random numbers from a common stream; returns the position of the first one.
int64_t TakeRandomNumbers(int64_t count) {
  static std::atomic<int64_t> position = 0;
  return position.fetch_add(count, std::memory_order_relaxed);
}

struct Symbol {
  const char* name;
  const void* address;
};

template <typename Function>
constexpr const void* AddressOf(Function* function) {
  return reinterpret_cast<const void*>(function);
}

using Unary = double(double);
using UnaryFloat = float(float);
using Binary = double(double, double);
using BinaryFloat = float(float, float);

#define UNARY(name) {#name, AddressOf<Unary>(std::name)}, {#name "f", AddressOf<UnaryFloat>(std::name)}
#define BINARY(name) {#name, AddressOf<Binary>(std::name)}, {#name "f", AddressOf<BinaryFloat>(std::name)}
#define COMPLEX(name) {"jax_llvm_complex_" #name, AddressOf(ApplyComplex<std::name<double>>)}
#define RUNTIME(name) {#name, AddressOf(name)}

#if defined(_WIN32)
const int uses_floating_point = 1;
#endif

const Symbol symbols[] = {
    UNARY(acos), UNARY(acosh), UNARY(asin), UNARY(asinh), UNARY(atan), UNARY(atanh), UNARY(cbrt), UNARY(ceil),
    UNARY(cos), UNARY(cosh), UNARY(erf), UNARY(erfc), UNARY(exp), UNARY(exp2), UNARY(expm1), UNARY(floor),
    UNARY(log), UNARY(log10), UNARY(log1p), UNARY(log2), UNARY(nearbyint), UNARY(rint), UNARY(round), UNARY(sin),
    UNARY(sinh), UNARY(sqrt), UNARY(tan), UNARY(tanh), UNARY(trunc),
    BINARY(atan2), BINARY(fmod), BINARY(hypot), BINARY(nextafter), BINARY(pow),
    {"fma", AddressOf<double(double, double, double)>(std::fma)},
    {"fmaf", AddressOf<float(float, float, float)>(std::fma)},
    {"ldexp", AddressOf<double(double, int)>(std::ldexp)},
    {"ldexpf", AddressOf<float(float, int)>(std::ldexp)},
    COMPLEX(acos), COMPLEX(acosh), COMPLEX(asin), COMPLEX(asinh), COMPLEX(atan), COMPLEX(atanh), COMPLEX(cos),
    COMPLEX(cosh), COMPLEX(exp), COMPLEX(log), COMPLEX(sin), COMPLEX(sinh), COMPLEX(sqrt), COMPLEX(tanh),
    {"jax_llvm_complex_tan", AddressOf(ApplyComplex<Tangent>)},
    {"jax_llvm_complex_pow", AddressOf(ComplexPower)}, {"jax_llvm_log_gamma", AddressOf(LogGamma)},
    {"jax_llvm_take_random_numbers", AddressOf(TakeRandomNumbers)},
    {"memcpy", AddressOf(std::memcpy)}, {"memmove", AddressOf(std::memmove)}, {"memset", AddressOf(std::memset)},
    RUNTIME(jax_llvm_parallel_for), RUNTIME(jax_llvm_run_team), RUNTIME(jax_llvm_arrive),
    RUNTIME(jax_llvm_open_barrier), RUNTIME(jax_llvm_wait_for_team), RUNTIME(jax_llvm_enter_blas),
    RUNTIME(jax_llvm_leave_blas), RUNTIME(jax_llvm_call_handler), RUNTIME(jax_llvm_call_python),
    RUNTIME(jax_llvm_prefer_huge_pages),
#if defined(_WIN32)
    {"__chkstk", AddressOf(__chkstk)}, {"_fltused", &uses_floating_point},
#endif
#if defined(JAX_LLVM_WITH_SLEEF)
#define VECTOR_FUNCTION(name, function) {name, AddressOf(function)},
    JAX_LLVM_VECTOR_FUNCTIONS(VECTOR_FUNCTION)
#endif
};

}  // namespace
}  // namespace jax_llvm

JAX_LLVM_EXPORT const void* jax_llvm_symbols(int64_t* count) {
  *count = static_cast<int64_t>(std::size(jax_llvm::symbols));
  return jax_llvm::symbols;
}
