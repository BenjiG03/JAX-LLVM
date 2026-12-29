// What differs between processors and operating systems.
#ifndef JAX_LLVM_RUNTIME_PROCESSOR_H_
#define JAX_LLVM_RUNTIME_PROCESSOR_H_

#include <cstdint>
#include <string>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(_M_ARM64)
#include <intrin.h>
#endif
#if defined(__linux__)
#include <pthread.h>
#endif

namespace jax_llvm {

// Tells the processor that this thread is waiting, which saves energy and helps the other thread of the core.
inline void PauseProcessor() {
#if defined(__x86_64__) || defined(_M_X64)
  _mm_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("isb");  // "yield" does not take any time on most processors
#elif defined(_M_ARM64)
  __isb(_ARM64_BARRIER_SY);
#else
  std::this_thread::yield();
#endif
}

// How a thread rounds and whether it treats subnormal numbers as zero.  XLA chooses this for the thread that
// executes a program, and all threads that help it have to compute in the same way.
class FloatingPointMode {
 public:
  FloatingPointMode() = default;  // that of threads which do not choose another one

  static FloatingPointMode OfThisThread() {
    FloatingPointMode mode;
#if defined(__x86_64__) || defined(_M_X64)
    mode.control_ = _mm_getcsr();
#elif defined(__aarch64__)
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(mode.control_));
#elif defined(_M_ARM64)
    mode.control_ = _ReadStatusReg(ARM64_FPCR);
#endif
    return mode;
  }

  void Apply() const {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_setcsr(static_cast<unsigned int>(control_));
#elif defined(__aarch64__)
    __asm__ __volatile__("msr fpcr, %0" : : "r"(control_));
#elif defined(_M_ARM64)
    _WriteStatusReg(ARM64_FPCR, control_);
#endif
  }

 private:
#if defined(__x86_64__) || defined(_M_X64)
  uint64_t control_ = 0x1F80;  // no exceptions, round to nearest
#else
  uint64_t control_ = 0;
#endif
};

// Shown by debuggers and profilers.
inline void SetThreadName([[maybe_unused]] const std::string& name) {
#if defined(__linux__)
  pthread_setname_np(pthread_self(), name.substr(0, 15).c_str());
#endif
}

}  // namespace jax_llvm

#endif  // JAX_LLVM_RUNTIME_PROCESSOR_H_
