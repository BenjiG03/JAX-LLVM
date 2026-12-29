// Memory by means of which devices communicate while they execute the same program.
#ifndef JAX_LLVM_RUNTIME_SHARED_MEMORY_H_
#define JAX_LLVM_RUNTIME_SHARED_MEMORY_H_

#include <cstdint>
#include <utility>

namespace jax_llvm {

// The executions that belong together: the address of their program, and the number of the run.
using RunKey = std::pair<const void*, int64_t>;

// The first device that arrives allocates the memory, which is filled with zeros, and the last one that
// leaves releases it.  All devices have to create such an object.
class SharedMemory {
 public:
  SharedMemory(RunKey run, int64_t byte_size, int64_t device_count);
  ~SharedMemory();
  SharedMemory(const SharedMemory&) = delete;
  SharedMemory& operator=(const SharedMemory&) = delete;

  void* address() const { return address_; }

 private:
  RunKey run_;
  void* address_;
};

}  // namespace jax_llvm

#endif  // JAX_LLVM_RUNTIME_SHARED_MEMORY_H_
