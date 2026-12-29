// Takes the place of runtime/thread_pool.cc while ThreadSanitizer looks for mistakes of generated code.
//
// In the real pool, one thread may execute all chunks of a short loop, and threads wait for each other more
// often than they have to.  Here the chunks are divided among new threads, so that all conflicts are found.
#include <algorithm>
#include <thread>
#include <vector>

#include "export.h"
#include "thread_pool.h"

namespace jax_llvm {
namespace {

int64_t thread_count = 1;

}  // namespace

void ParallelFor(ChunkFunction* function, void* context, int64_t chunk_count, int64_t slot_count, int64_t /*time*/) {
  const int64_t threads_of_loop = std::min(chunk_count, slot_count);
  const auto execute_share = [=](int64_t slot) {
    for (int64_t chunk = slot; chunk < chunk_count; chunk += threads_of_loop) function(context, chunk, slot);
  };
  std::vector<std::thread> threads;
  for (int64_t slot = 1; slot < threads_of_loop; ++slot) threads.emplace_back(execute_share, slot);
  if (chunk_count > 0) execute_share(0);
  for (std::thread& thread : threads) thread.join();
}

void RunTeam(ChunkFunction* function, void* context, int64_t member_count) {
  ParallelFor(function, context, member_count, member_count, 0);
}

int64_t ThreadCount() { return thread_count; }

}  // namespace jax_llvm

JAX_LLVM_EXPORT void jax_llvm_parallel_for(jax_llvm::ChunkFunction* function, void* context, int64_t chunk_count,
                                           int64_t slot_count, int64_t estimated_nanoseconds) {
  jax_llvm::ParallelFor(function, context, chunk_count, slot_count, estimated_nanoseconds);
}

JAX_LLVM_EXPORT void jax_llvm_run_team(jax_llvm::ChunkFunction* function, void* context, int64_t member_count) {
  jax_llvm::RunTeam(function, context, member_count);
}

JAX_LLVM_EXPORT int64_t jax_llvm_thread_count() { return jax_llvm::ThreadCount(); }
JAX_LLVM_EXPORT void jax_llvm_set_thread_count(int64_t count) { jax_llvm::thread_count = count; }
JAX_LLVM_EXPORT void jax_llvm_set_active_waiting(int64_t /*nanoseconds*/, int64_t /*core_count*/) {}
JAX_LLVM_EXPORT void jax_llvm_set_waiting_times(int64_t, int64_t, int64_t, int64_t) {}
JAX_LLVM_EXPORT void jax_llvm_reset_after_fork() {}
