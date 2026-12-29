// How threads wait for each other.
#ifndef JAX_LLVM_RUNTIME_WAITING_H_
#define JAX_LLVM_RUNTIME_WAITING_H_

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <thread>

#include "processor.h"

namespace jax_llvm {

// Data that different threads modify should not share a cache line.  This is not
// std::hardware_destructive_interference_size, because generated code relies on the layout of Barrier.
inline constexpr std::size_t kCacheLine = 64;

using Clock = std::chrono::steady_clock;

// How long threads wait actively before they sleep, in nanoseconds.  Parallel loops often follow each other
// closely, and it takes time to wake threads.  In addition, some processors reduce their clock frequency for
// several milliseconds if all cores wake up at once and have a lot to do.
inline std::atomic<int64_t> active_waiting_time{0};

// After this time, in nanoseconds, a waiting thread leaves the processor to others.
inline std::atomic<int64_t> yielding_time{50'000};

// Returns whether the condition was fulfilled in time.
template <typename Condition>
bool WaitActively(Condition is_fulfilled, int64_t nanoseconds = active_waiting_time) {
  if (is_fulfilled()) return true;
  const std::chrono::nanoseconds time_until_yielding(yielding_time.load(std::memory_order_relaxed));
  const Clock::time_point start = Clock::now();
  const Clock::time_point deadline = start + std::chrono::nanoseconds(nanoseconds);
  Clock::time_point next_yield = start + time_until_yielding;
  for (Clock::time_point now = start; now < deadline; now = Clock::now()) {
    if (now >= next_yield) {  // other threads may need this processor
      std::this_thread::yield();
      next_yield = now + time_until_yielding;
    }
    for (int attempt = 0; attempt < 64; ++attempt) {
      PauseProcessor();
      if (is_fulfilled()) return true;
    }
  }
  return false;
}

// Whoever changes the counter has to notify the waiting threads.
inline void WaitUntilEqual(const std::atomic<int32_t>& counter, int32_t target) {
  if (WaitActively([&] { return counter.load(std::memory_order_acquire) == target; })) return;
  for (int32_t value; (value = counter.load(std::memory_order_acquire)) != target;) counter.wait(value);
}

}  // namespace jax_llvm

#endif  // JAX_LLVM_RUNTIME_WAITING_H_
