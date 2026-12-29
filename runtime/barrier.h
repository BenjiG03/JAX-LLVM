// Lets the members of a team wait for each other.
#ifndef JAX_LLVM_RUNTIME_BARRIER_H_
#define JAX_LLVM_RUNTIME_BARRIER_H_

#include <atomic>
#include <cstdint>

#include "waiting.h"

namespace jax_llvm {

// Generated code reserves memory for barriers and fills it with zeros.
struct Barrier {
  alignas(kCacheLine) std::atomic<int32_t> arrived_count;
  alignas(kCacheLine) std::atomic<int32_t> passed_count;  // how often the barrier has been opened
};

// The last member returns true at once and has to open the barrier, so that it can process what the others
// have prepared before they continue.  All others wait until this happens.
bool Arrive(Barrier& barrier, int64_t member_count);
void Open(Barrier& barrier);

}  // namespace jax_llvm

#endif  // JAX_LLVM_RUNTIME_BARRIER_H_
