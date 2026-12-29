// Threads that share the work of parallel loops.
//
// A parallel loop is a job that consists of chunks.  The calling thread announces it, executes chunks
// itself, and finally waits for the workers that have joined.  Idle workers join any open job, so loops
// can be nested, and several threads can start loops at the same time.
#ifndef JAX_LLVM_RUNTIME_THREAD_POOL_H_
#define JAX_LLVM_RUNTIME_THREAD_POOL_H_

#include <cstdint>

namespace jax_llvm {

// Executes one chunk of a loop.  Threads that work on the same loop at the same time have different
// slots, so a slot can stand for temporary memory.
using ChunkFunction = void(void* context, int64_t chunk, int64_t slot);

// Calls function(context, chunk, slot) for all chunks, using at most slot_count threads.  The time is an
// estimate of how long a single thread would need for the whole loop.
void ParallelFor(ChunkFunction* function, void* context, int64_t chunk_count, int64_t slot_count,
                 int64_t estimated_nanoseconds);

// Calls function(context, member, slot) for all members at the same time, each in a thread of its own, so
// that they may wait for each other.
void RunTeam(ChunkFunction* function, void* context, int64_t member_count);

// How many threads a loop can use, including the one that starts it.
int64_t ThreadCount();

}  // namespace jax_llvm

#endif  // JAX_LLVM_RUNTIME_THREAD_POOL_H_
