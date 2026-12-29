#include "blas_threads.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>

#include "export.h"
#include "thread_pool.h"

namespace jax_llvm {
namespace {

// Functions and variables of the library; null if it does not have them.
struct BlasLibrary {
  int (*get_thread_limit)();  // of OpenMP or MKL
  void (*set_thread_limit)(int);
  int (*exchange_thread_limit)(int);  // of MKL: returns the previous one, which is 0 if a thread has none of its own
  int (*get_process_limit)();
  void (*set_process_limit)(int);
  // OpenBLAS with OpenMP: whether it ignores the limits of threads, and the limit that it uses instead.  The
  // function for changing the latter would also release memory which other threads may be using.
  const volatile int* ignores_thread_limits;
  volatile int* process_limit;

  bool HasThreadLimits() const {
    return get_thread_limit != nullptr && (ignores_thread_limits == nullptr || *ignores_thread_limits == 0);
  }
  int ExchangeThreadLimit(int limit) const {
    if (exchange_thread_limit != nullptr) return exchange_thread_limit(limit);
    const int previous_limit = get_thread_limit();
    set_thread_limit(limit);
    return previous_limit;
  }
  bool HasProcessLimit() const {
    return !HasThreadLimits() && (process_limit != nullptr || get_process_limit != nullptr);
  }
  int ProcessLimit() const { return process_limit != nullptr ? *process_limit : get_process_limit(); }
  void SetProcessLimit(int limit) const {
    if (process_limit != nullptr) {
      *process_limit = limit;
    } else {
      set_process_limit(limit);
    }
  }
};

constexpr BlasLibrary kNoLibrary = {};
std::atomic<const BlasLibrary*> current_library{&kNoLibrary};  // set as soon as a program needs the library

const BlasLibrary& Library() { return *current_library.load(std::memory_order_acquire); }

// What a call or a loop has to undo: one of these, or the previous limit of its thread, to which 1 is added.
constexpr int32_t kNothing = 0;
constexpr int32_t kOneThread = -1;    // the whole process may only use one thread
constexpr int32_t kAsManyAsWe = -2;  // it may use as many threads as the pool

// The state of the whole library, which depends on all the loops and calls that are active at the same time.
class ProcessState {
 public:
  int32_t Add(const BlasLibrary& library, int32_t use) {
    Change(library, use, 1);
    return use;
  }
  void Remove(const BlasLibrary& library, int32_t use) { Change(library, use, -1); }

 private:
  void Change(const BlasLibrary& library, int32_t use, int difference) {
    const std::lock_guard lock(mutex_);
    if (one_thread_count_ + parallel_count_ == 0) original_limit_ = library.ProcessLimit();
    const int previous_limit = Limit();
    (use == kOneThread ? one_thread_count_ : parallel_count_) += difference;
    // If somebody else has chosen another limit in the meantime, it remains.
    if (Limit() != previous_limit && library.ProcessLimit() == previous_limit) library.SetProcessLimit(Limit());
  }

  int Limit() const {
    if (one_thread_count_ > 0) return std::min(original_limit_, 1);
    return parallel_count_ > 0 ? std::min(original_limit_, static_cast<int>(ThreadCount())) : original_limit_;
  }

  std::mutex mutex_;
  int one_thread_count_ = 0;  // how many loops and calls allow only one thread
  int parallel_count_ = 0;    // how many calls allow more
  int original_limit_ = 0;
};

ProcessState process_state;

int32_t LimitToOneThread(const BlasLibrary& library) {
  if (library.HasThreadLimits()) {
    return library.get_thread_limit() > 1 ? library.ExchangeThreadLimit(1) + 1 : kNothing;
  }
  return library.HasProcessLimit() ? process_state.Add(library, kOneThread) : kNothing;
}

int32_t LimitToSizeOfPool(const BlasLibrary& library) {
  if (library.HasProcessLimit()) return process_state.Add(library, kAsManyAsWe);
  if (!library.HasThreadLimits() || library.get_thread_limit() <= ThreadCount()) return kNothing;
  if (library.exchange_thread_limit != nullptr) return library.ExchangeThreadLimit(ThreadCount()) + 1;
  // OpenBLAS releases memory when the limit of a thread is smaller than that of the previous call, even if other
  // threads are using it.  Therefore this limit cannot be adapted to the number of workers.
  return LimitToOneThread(library);
}

void Undo(int32_t change) {
  if (change == kNothing) return;
  const BlasLibrary& library = Library();
  if (change > 0) {
    library.ExchangeThreadLimit(change - 1);
  } else {
    process_state.Remove(library, change);
  }
}

}  // namespace

SingleThreadedBlas::SingleThreadedBlas() : change_(LimitToOneThread(Library())) {}
SingleThreadedBlas::~SingleThreadedBlas() { Undo(change_); }

void LimitBlasOfThisWorker() {
  thread_local const BlasLibrary* limited_library = &kNoLibrary;
  const BlasLibrary& library = Library();
  if (limited_library == &library) return;
  limited_library = &library;
  if (library.get_thread_limit != nullptr) library.ExchangeThreadLimit(1);
}

}  // namespace jax_llvm

JAX_LLVM_EXPORT void jax_llvm_set_blas_functions(int (*get_thread_limit)(), void (*set_thread_limit)(int),
                                                 int (*exchange_thread_limit)(int), int (*get_process_limit)(),
                                                 void (*set_process_limit)(int),
                                                 const volatile int* ignores_thread_limits,
                                                 volatile int* process_limit) {
  // Threads may still be using the previous one, therefore it is never deleted.
  jax_llvm::current_library =
      new jax_llvm::BlasLibrary{get_thread_limit,  set_thread_limit,      exchange_thread_limit, get_process_limit,
                                set_process_limit, ignores_thread_limits, process_limit};
}

// Has to surround every call of the library.  Returns what jax_llvm_leave_blas has to undo.
JAX_LLVM_EXPORT int32_t jax_llvm_enter_blas(int32_t may_use_threads) {
  using namespace jax_llvm;
  const BlasLibrary& library = Library();
  if (may_use_threads) return LimitToSizeOfPool(library);
  // Calls inside of a parallel loop do not have to wait for each other to change what the loop has already changed.
  if (library.HasProcessLimit() && library.ProcessLimit() <= 1) return kNothing;
  return LimitToOneThread(library);
}

JAX_LLVM_EXPORT void jax_llvm_leave_blas(int32_t change) { jax_llvm::Undo(change); }
