#include "memory.h"

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "export.h"

namespace jax_llvm {

void PreferHugePages([[maybe_unused]] void* address, [[maybe_unused]] std::size_t byte_size) {
#if defined(__linux__)
  static const auto page_size = static_cast<std::uintptr_t>(sysconf(_SC_PAGESIZE));
  if (byte_size < smallest_huge_block.load(std::memory_order_relaxed)) return;
  const auto start = reinterpret_cast<std::uintptr_t>(address);
  const std::uintptr_t first_page = (start + page_size - 1) / page_size * page_size;
  // This is only a hint, so it does not matter if the kernel does not support it.
  madvise(reinterpret_cast<void*>(first_page), start + byte_size - first_page, MADV_HUGEPAGE);
#endif
}

namespace {

struct Block {
  void* address;
  std::size_t byte_size;
};

void* Allocate(std::size_t byte_size) {
#if defined(_WIN32)
  return _aligned_malloc(byte_size, kCacheLine);
#else
  return std::aligned_alloc(kCacheLine, byte_size);
#endif
}

void Free(void* address) {
#if defined(_WIN32)
  _aligned_free(address);
#else
  std::free(address);
#endif
}

// Keeps blocks for later executions.  The operating system would have to clear every page of new memory,
// which can take longer than computing the numbers that are stored there.
class BlockCache {
 public:
  Block Take(std::size_t byte_size) {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      auto best = blocks_.end();
      for (auto block = blocks_.begin(); block != blocks_.end(); ++block) {
        const bool is_sufficient = block->byte_size >= byte_size;
        if (is_sufficient && (best == blocks_.end() || block->byte_size < best->byte_size)) best = block;
      }
      if (best != blocks_.end()) {
        const Block block = *best;
        blocks_.erase(best);
        cached_bytes_ -= block.byte_size;
        return block;
      }
    }
    const Block block{Allocate(byte_size), byte_size};
    if (block.address != nullptr) PreferHugePages(block.address, byte_size);
    return block;
  }

  void Return(Block block) {
    std::vector<Block> superfluous;
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      blocks_.push_back(block);
      cached_bytes_ += block.byte_size;
      auto oldest_to_keep = blocks_.begin();
      for (; cached_bytes_ > capacity_; ++oldest_to_keep) cached_bytes_ -= oldest_to_keep->byte_size;
      superfluous.assign(blocks_.begin(), oldest_to_keep);
      blocks_.erase(blocks_.begin(), oldest_to_keep);
    }
    for (const Block& old_block : superfluous) Free(old_block.address);
  }

  void set_capacity(std::size_t byte_size) {
    const std::lock_guard<std::mutex> lock(mutex_);
    capacity_ = byte_size;
  }

 private:
  std::mutex mutex_;
  std::size_t capacity_ = 0;  // how much is kept at most
  std::vector<Block> blocks_;  // in the order in which they have been returned
  std::size_t cached_bytes_ = 0;
};

BlockCache& Cache() {
  static BlockCache* cache = new BlockCache;  // never destroyed, because programs may run until the process ends
  return *cache;
}

}  // namespace

TemporaryMemory::TemporaryMemory(int64_t byte_size) : address_(inline_) {
  if (static_cast<std::size_t>(byte_size) <= kInlineBytes) return;
  const Block block = Cache().Take((static_cast<std::size_t>(byte_size) + kCacheLine - 1) / kCacheLine * kCacheLine);
  address_ = block.address;
  block_bytes_ = block.address == nullptr ? 0 : block.byte_size;
}

TemporaryMemory::~TemporaryMemory() {
  if (block_bytes_ > 0) Cache().Return({address_, block_bytes_});
}

}  // namespace jax_llvm

JAX_LLVM_EXPORT void jax_llvm_set_cache_capacity(int64_t byte_size) {
  jax_llvm::Cache().set_capacity(static_cast<std::size_t>(byte_size));
}

JAX_LLVM_EXPORT void jax_llvm_prefer_huge_pages(void* address, int64_t byte_size) {
  jax_llvm::PreferHugePages(address, static_cast<std::size_t>(byte_size));
}

JAX_LLVM_EXPORT void jax_llvm_set_huge_pages(int64_t smallest_block) {
  jax_llvm::smallest_huge_block.store(static_cast<std::size_t>(smallest_block), std::memory_order_relaxed);
}
