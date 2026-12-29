// Memory for the temporary arrays and the results of a program.
#ifndef JAX_LLVM_RUNTIME_MEMORY_H_
#define JAX_LLVM_RUNTIME_MEMORY_H_

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "waiting.h"

namespace jax_llvm {

// Lets the operating system provide new memory in large pieces, if the block is big enough for them.  Preparing
// millions of small pages can take longer than computing the numbers that are stored there.
void PreferHugePages(void* address, std::size_t byte_size);

// From this number of bytes on, blocks are big enough.
inline std::atomic<std::size_t> smallest_huge_block{std::size_t{4} << 20};

// A block of memory that belongs to one execution.  Its content is undefined.
class TemporaryMemory {
 public:
  explicit TemporaryMemory(int64_t byte_size);
  ~TemporaryMemory();
  TemporaryMemory(const TemporaryMemory&) = delete;
  TemporaryMemory& operator=(const TemporaryMemory&) = delete;

  // Null if there is not enough memory.
  void* address() const { return address_; }

 private:
  static constexpr std::size_t kInlineBytes = 4096;
  alignas(kCacheLine) char inline_[kInlineBytes];  // sufficient for most small programs
  void* address_;
  std::size_t block_bytes_ = 0;
};

}  // namespace jax_llvm

#endif  // JAX_LLVM_RUNTIME_MEMORY_H_
