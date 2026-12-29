#include "shared_memory.h"

#include <map>
#include <mutex>
#include <vector>

#include "waiting.h"

namespace jax_llvm {
namespace {

struct alignas(kCacheLine) CacheLine {
  char content[kCacheLine];
};

struct Block {
  std::vector<CacheLine> lines;
  int64_t remaining_devices;
};

struct Blocks {
  std::mutex mutex;
  std::map<RunKey, Block> by_run;
};

Blocks& AllBlocks() {
  static Blocks* blocks = new Blocks;  // never destroyed, because programs may run until the process ends
  return *blocks;
}

}  // namespace

SharedMemory::SharedMemory(RunKey run, int64_t byte_size, int64_t device_count) : run_(run) {
  const auto line_count = (static_cast<std::size_t>(byte_size) + kCacheLine - 1) / kCacheLine;
  Blocks& blocks = AllBlocks();
  const std::lock_guard<std::mutex> lock(blocks.mutex);
  const auto [entry, is_new] = blocks.by_run.try_emplace(run);
  if (is_new) entry->second = {std::vector<CacheLine>(line_count), device_count};
  address_ = entry->second.lines.data();
}

SharedMemory::~SharedMemory() {
  Blocks& blocks = AllBlocks();
  const std::lock_guard<std::mutex> lock(blocks.mutex);
  const auto entry = blocks.by_run.find(run_);
  if (--entry->second.remaining_devices == 0) blocks.by_run.erase(entry);
}

}  // namespace jax_llvm
