#include "barrier.h"

#include "export.h"

namespace jax_llvm {

bool Arrive(Barrier& barrier, int64_t member_count) {
  const int32_t passed = barrier.passed_count.load(std::memory_order_acquire);
  if (barrier.arrived_count.fetch_add(1, std::memory_order_acq_rel) + 1 == member_count) return true;
  WaitUntilEqual(barrier.passed_count, passed + 1);
  return false;
}

void Open(Barrier& barrier) {
  barrier.arrived_count.store(0, std::memory_order_relaxed);
  barrier.passed_count.fetch_add(1, std::memory_order_release);
  barrier.passed_count.notify_all();
}

}  // namespace jax_llvm

JAX_LLVM_EXPORT int32_t jax_llvm_arrive(jax_llvm::Barrier* barrier, int64_t member_count) {
  return jax_llvm::Arrive(*barrier, member_count);
}

JAX_LLVM_EXPORT void jax_llvm_open_barrier(jax_llvm::Barrier* barrier) { jax_llvm::Open(*barrier); }

JAX_LLVM_EXPORT void jax_llvm_wait_for_team(jax_llvm::Barrier* barrier, int64_t member_count) {
  if (jax_llvm::Arrive(*barrier, member_count)) jax_llvm::Open(*barrier);
}
