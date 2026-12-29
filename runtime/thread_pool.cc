#include "thread_pool.h"

#include <algorithm>
#include <bit>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "barrier.h"
#include "blas_threads.h"
#include "export.h"
#include "processor.h"
#include "waiting.h"

namespace jax_llvm {
namespace {

// How long it takes until sleeping threads work, in nanoseconds.
std::atomic<int64_t> waking_time{50'000};

// The members of a team often wait for each other, so two of them should not share a processor core.  The operating
// system takes care of this, but not before some milliseconds have passed.  Therefore teams consist of the same workers
// again and again, unless these do not come within this time.
std::atomic<int64_t> team_waiting_time{50'000};

// One thread for each processor core is enough to begin with the next loop at once.  The other idle workers only
// wait actively for a short time to make room for threads that do not belong to the pool.
std::atomic<int64_t> patient_thread_count{0};
std::atomic<int64_t> surplus_waiting_time{50'000};

std::chrono::nanoseconds WakingTime() {
  return std::chrono::nanoseconds(waking_time.load(std::memory_order_relaxed));
}

std::chrono::nanoseconds TimeForUsualMembers() {
  return std::chrono::nanoseconds(team_waiting_time.load(std::memory_order_relaxed));
}

// Consecutive chunks that one of the threads begins with.
struct alignas(kCacheLine) ChunkRange {
  std::atomic<int64_t> next;  // the first chunk that nobody has started yet
  int64_t end;
};

struct Job {
  ChunkFunction* function;
  void* context;
  std::unique_ptr<ChunkRange[]> ranges;
  int64_t range_capacity = 0;
  int64_t slot_count;  // there is one range for each slot
  FloatingPointMode floating_point_mode;
  std::atomic<bool> wakes_workers;
  Clock::time_point waking_time;  // when to wake workers if the loop has not come to an end by then
  // Numbers of the workers that usually belong to a team; the first one is 0 if anybody may join.
  std::atomic<int64_t> first_member{0};
  std::atomic<int64_t> last_member{0};
  std::atomic<Clock::rep> time_for_others{0};  // when all other workers may join as well
  alignas(kCacheLine) std::atomic<int64_t> free_slots{0};  // not positive if nobody may join
  alignas(kCacheLine) std::atomic<int32_t> departed_workers{0};

  bool IsOpenFor(int64_t thread_number) const {
    const int64_t first = first_member.load(std::memory_order_relaxed);
    if (first == 0) return true;
    if (first <= thread_number && thread_number <= last_member.load(std::memory_order_relaxed)) return true;
    return Clock::now().time_since_epoch().count() >= time_for_others.load(std::memory_order_relaxed);
  }
};

class ThreadPool {
 public:
  void ParallelFor(ChunkFunction* function, void* context, int64_t chunk_count, int64_t slot_count,
                   int64_t estimated_nanoseconds);
  void RunTeam(ChunkFunction* function, void* context, int64_t member_count);

  int64_t thread_count() const { return thread_count_.load(std::memory_order_relaxed); }
  void set_thread_count(int64_t count) { thread_count_.store(count, std::memory_order_relaxed); }

 private:
  // Jobs that exist at the same time.  Workers may look at a job although it is just being closed, so
  // the memory of jobs is reused but never released.
  static constexpr int kJobCapacity = 64;

  uint64_t BitOf(const Job& job) const { return uint64_t{1} << (&job - jobs_); }
  Job* ClaimJob();
  void Run(Job& job, ChunkFunction* function, void* context, int64_t chunk_count, int64_t slot_count,
           int64_t estimated_nanoseconds, int64_t first_member = 0);
  void ExecuteChunks(Job& job, int64_t slot, int64_t thread_number);

  void CreateWorkers(int64_t wanted_count);
  void Work(int64_t thread_number);
  Job* JoinOpenJob(int64_t thread_number, int64_t& slot, bool& has_left_out_team);
  void WaitForNewJob(int64_t thread_number, uint32_t seen_job_number, bool may_sleep);
  Clock::duration TimeOfPrecedingLoops(Clock::time_point start) const;
  void WakeWorkersIfLate(Job& job);
  void WakeWorkersFor(const Job& job);

  std::atomic<int64_t> thread_count_{1};
  Job jobs_[kJobCapacity];
  alignas(kCacheLine) std::atomic<uint64_t> claimed_jobs_{0};  // one bit for each job
  alignas(kCacheLine) std::atomic<uint64_t> open_jobs_{0};     // jobs that may have chunks left to start
  alignas(kCacheLine) std::atomic<uint32_t> job_number_{0};    // grows with every new job
  alignas(kCacheLine) std::atomic<int32_t> sleeping_count_{0};

  // Loops that sleeping workers could have joined: how long the latest ones took together, and when the last ended.
  alignas(kCacheLine) std::atomic<Clock::rep> unshared_time_{0};
  std::atomic<Clock::rep> latest_unshared_end_{0};

  std::mutex creation_mutex_;
  std::atomic<int64_t> worker_count_{0};           // changed only while holding the mutex
  std::atomic<int64_t> team_worker_count_{0};      // workers that all current teams need together
};

// Never destroyed: workers may still be waiting for jobs when the process ends.
ThreadPool* pool = new ThreadPool;

// -- jobs --------------------------------------------------------------------------------------------

Job* ThreadPool::ClaimJob() {
  uint64_t claimed = claimed_jobs_.load(std::memory_order_relaxed);
  while (~claimed != 0) {
    const int index = std::countr_one(claimed);
    if (claimed_jobs_.compare_exchange_weak(claimed, claimed | uint64_t{1} << index, std::memory_order_acquire)) {
      return &jobs_[index];
    }
  }
  return nullptr;
}

void ThreadPool::Run(Job& job, ChunkFunction* function, void* context, int64_t chunk_count, int64_t slot_count,
                     int64_t estimated_nanoseconds, int64_t first_member) {
  if (job.range_capacity < slot_count) {
    job.ranges = std::make_unique<ChunkRange[]>(slot_count);
    job.range_capacity = slot_count;
  }
  for (int64_t index = 0; index < slot_count; ++index) {
    job.ranges[index].next.store(index * chunk_count / slot_count, std::memory_order_relaxed);
    job.ranges[index].end = (index + 1) * chunk_count / slot_count;
  }
  // Waking a thread takes longer than a short loop.  Therefore this thread does so at once only if the loop seems to be
  // long.  Otherwise it waits until this loop and those before it have really taken some time.
  const bool seems_long = estimated_nanoseconds >= WakingTime().count();
  const bool is_measured = !seems_long && sleeping_count_.load(std::memory_order_relaxed) > 0;
  const Clock::time_point start = is_measured ? Clock::now() : Clock::time_point::max();
  const Clock::duration earlier = is_measured ? TimeOfPrecedingLoops(start) : Clock::duration::zero();
  job.waking_time = is_measured ? start + (WakingTime() - earlier) : start;
  job.wakes_workers.store(seems_long, std::memory_order_relaxed);
  job.function = function;
  job.context = context;
  job.slot_count = slot_count;
  job.floating_point_mode = FloatingPointMode::OfThisThread();
  job.departed_workers.store(0, std::memory_order_relaxed);
  job.first_member.store(first_member, std::memory_order_relaxed);
  if (first_member > 0) {
    const Clock::time_point time_for_others = Clock::now() + TimeForUsualMembers();
    job.last_member.store(first_member + slot_count - 2, std::memory_order_relaxed);
    job.time_for_others.store(time_for_others.time_since_epoch().count(), std::memory_order_relaxed);
  }
  job.free_slots.store(slot_count - 1, std::memory_order_release);  // this thread has slot 0
  open_jobs_.fetch_or(BitOf(job), std::memory_order_release);
  job_number_.fetch_add(1, std::memory_order_seq_cst);
  if (seems_long) WakeWorkersFor(job);

  ExecuteChunks(job, /*slot=*/0, /*thread_number=*/0);

  // From here on nobody can join.  Workers may have tried to take more slots than there were.
  const int64_t free_slots = std::max<int64_t>(0, job.free_slots.exchange(0, std::memory_order_acq_rel));
  WaitUntilEqual(job.departed_workers, static_cast<int32_t>(slot_count - 1 - free_slots));
  if (is_measured) {
    const Clock::time_point end = Clock::now();
    const bool is_unshared = free_slots > 0 && !job.wakes_workers.load(std::memory_order_relaxed);
    unshared_time_.store(is_unshared ? (earlier + (end - start)).count() : 0, std::memory_order_relaxed);
    latest_unshared_end_.store(end.time_since_epoch().count(), std::memory_order_relaxed);
  }
  claimed_jobs_.fetch_and(~BitOf(job), std::memory_order_release);
}

// Threads begin with the same part of the chunks in all loops, because loops often work on the same data one
// after the other, which a thread still has in its cache then.  Afterwards they help the other threads.
void ThreadPool::ExecuteChunks(Job& job, int64_t slot, int64_t thread_number) {
  const int64_t first_member = job.first_member.load(std::memory_order_relaxed);
  int64_t own_range = thread_number * job.slot_count / thread_count();
  if (first_member > 0) own_range = std::max<int64_t>(0, thread_number - first_member + 1);
  own_range = std::min(own_range, job.slot_count - 1);
  for (int64_t visited = 0; visited < job.slot_count; ++visited) {
    if (!(open_jobs_.load(std::memory_order_relaxed) & BitOf(job))) return;
    ChunkRange& range = job.ranges[(own_range + visited) % job.slot_count];
    while (range.next.load(std::memory_order_relaxed) < range.end) {
      const int64_t chunk = range.next.fetch_add(1, std::memory_order_relaxed);
      if (chunk >= range.end) break;
      job.function(job.context, chunk, slot);
      if (slot == 0) WakeWorkersIfLate(job);
    }
  }
  open_jobs_.fetch_and(~BitOf(job), std::memory_order_relaxed);
}

void ThreadPool::ParallelFor(ChunkFunction* function, void* context, int64_t chunk_count, int64_t slot_count,
                             int64_t estimated_nanoseconds) {
  const int64_t useful_threads = std::min({thread_count(), slot_count, chunk_count});
  Job* job = useful_threads > 1 ? ClaimJob() : nullptr;
  if (job == nullptr) {
    for (int64_t chunk = 0; chunk < chunk_count; ++chunk) function(context, chunk, 0);
    return;
  }
  CreateWorkers(thread_count() - 1);
  const SingleThreadedBlas limit;
  // If a long loop needs only some of the threads, these should not share processor cores either.
  const bool is_like_team = useful_threads < thread_count() && estimated_nanoseconds >= WakingTime().count() &&
                            claimed_jobs_.load(std::memory_order_relaxed) == BitOf(*job);
  Run(*job, function, context, chunk_count, useful_threads, estimated_nanoseconds, /*first_member=*/is_like_team);
}

void ThreadPool::RunTeam(ChunkFunction* function, void* context, int64_t member_count) {
  // Without the barrier, a thread could finish the work of one member and continue with the next one, whose
  // own thread would never come.
  struct Team {
    ChunkFunction* function;
    void* context;
    int64_t member_count;
    Barrier barrier;

    static void RunMember(void* team_address, int64_t member, int64_t slot) {
      Team& team = *static_cast<Team*>(team_address);
      if (Arrive(team.barrier, team.member_count)) Open(team.barrier);
      team.function(team.context, member, slot);
    }
  };
  Team team{function, context, member_count, {}};
  const SingleThreadedBlas limit;
  if (Job* job = ClaimJob()) {
    // There have to be enough workers for all teams, even if a member of one starts another one.
    const int64_t own_workers = member_count - 1;
    const int64_t first_member = team_worker_count_.fetch_add(own_workers) + 1;
    CreateWorkers(first_member + own_workers - 1);
    Run(*job, Team::RunMember, &team, member_count, member_count, WakingTime().count(), first_member);
    team_worker_count_.fetch_sub(own_workers);
    return;
  }
  std::vector<std::thread> threads;
  for (int64_t member = 1; member < member_count; ++member) {
    threads.emplace_back(Team::RunMember, &team, member, member);
  }
  Team::RunMember(&team, 0, 0);
  for (std::thread& thread : threads) thread.join();
}

// -- workers -----------------------------------------------------------------------------------------

void ThreadPool::CreateWorkers(int64_t wanted_count) {
  if (worker_count_.load(std::memory_order_acquire) >= wanted_count) return;
  const std::lock_guard<std::mutex> lock(creation_mutex_);
  for (int64_t count = worker_count_.load(std::memory_order_relaxed); count < wanted_count; ++count) {
    try {
      std::thread(&ThreadPool::Work, this, count + 1).detach();
    } catch (const std::system_error&) {
      if (count < team_worker_count_) throw;  // the members of a team would wait for each other forever
      return;
    }
    worker_count_.store(count + 1, std::memory_order_release);
  }
}

void ThreadPool::Work(int64_t thread_number) {
  SetThreadName("jax-llvm-" + std::to_string(thread_number));
  while (true) {
    // The number is read first, so that a job which is added during the search is noticed below.
    const uint32_t seen_job_number = job_number_.load(std::memory_order_seq_cst);
    int64_t slot;
    bool has_left_out_team = false;
    Job* job = JoinOpenJob(thread_number, slot, has_left_out_team);
    if (job == nullptr) {
      WaitForNewJob(thread_number, seen_job_number, /*may_sleep=*/!has_left_out_team);
      continue;
    }
    if (job->wakes_workers.load(std::memory_order_relaxed)) WakeWorkersFor(*job);
    job->floating_point_mode.Apply();
    LimitBlasOfThisWorker();
    ExecuteChunks(*job, slot, thread_number);
    job->departed_workers.fetch_add(1, std::memory_order_release);  // the context may cease to exist from here on
    job->departed_workers.notify_one();
  }
}

Job* ThreadPool::JoinOpenJob(int64_t thread_number, int64_t& slot, bool& has_left_out_team) {
  // Threads look at the jobs in different orders to spread over them.
  const int first = static_cast<int>(thread_number % kJobCapacity);
  uint64_t open = std::rotr(open_jobs_.load(std::memory_order_acquire), first);
  for (; open != 0; open &= open - 1) {
    Job& job = jobs_[(std::countr_zero(open) + first) % kJobCapacity];
    if (job.free_slots.load(std::memory_order_relaxed) <= 0) continue;
    if (!job.IsOpenFor(thread_number)) {
      has_left_out_team = true;
      WakeWorkersFor(job);  // the usual members may be among those that still sleep
      continue;
    }
    slot = job.free_slots.fetch_sub(1, std::memory_order_acquire);
    if (slot > 0) return &job;
  }
  return nullptr;
}

void ThreadPool::WaitForNewJob(int64_t thread_number, uint32_t seen_job_number, bool may_sleep) {
  int64_t waiting_time = active_waiting_time.load(std::memory_order_relaxed);
  if (thread_number >= patient_thread_count.load(std::memory_order_relaxed)) {
    waiting_time = std::min(waiting_time, surplus_waiting_time.load(std::memory_order_relaxed));
  }
  if (!may_sleep) waiting_time = team_waiting_time.load(std::memory_order_relaxed);
  const auto has_new_job = [&] { return job_number_.load(std::memory_order_relaxed) != seen_job_number; };
  if (WaitActively(has_new_job, waiting_time) || !may_sleep) return;
  sleeping_count_.fetch_add(1, std::memory_order_seq_cst);
  job_number_.wait(seen_job_number, std::memory_order_seq_cst);
  sleeping_count_.fetch_sub(1, std::memory_order_seq_cst);
}

// Zero after a long pause.
Clock::duration ThreadPool::TimeOfPrecedingLoops(Clock::time_point start) const {
  const Clock::duration latest_end(latest_unshared_end_.load(std::memory_order_relaxed));
  if (start.time_since_epoch() - latest_end > WakingTime()) return Clock::duration::zero();
  return Clock::duration(unshared_time_.load(std::memory_order_relaxed));
}

// The estimated time may be far too short, because the compiler does not always know how often loops are repeated.
void ThreadPool::WakeWorkersIfLate(Job& job) {
  if (job.wakes_workers.load(std::memory_order_relaxed)) return;
  if (job.free_slots.load(std::memory_order_relaxed) <= 0) return;
  if (sleeping_count_.load(std::memory_order_relaxed) == 0 || Clock::now() < job.waking_time) return;
  job.wakes_workers.store(true, std::memory_order_relaxed);
  WakeWorkersFor(job);
}

// Those that wake up wake others in turn, which is faster than having the calling thread wake all of them.
void ThreadPool::WakeWorkersFor(const Job& job) {
  if (job.free_slots.load(std::memory_order_relaxed) <= 0) return;
  if (sleeping_count_.load(std::memory_order_seq_cst) == 0) return;
  job_number_.notify_one();
  job_number_.notify_one();
}

}  // namespace

void ParallelFor(ChunkFunction* function, void* context, int64_t chunk_count, int64_t slot_count,
                 int64_t estimated_nanoseconds) {
  pool->ParallelFor(function, context, chunk_count, slot_count, estimated_nanoseconds);
}

void RunTeam(ChunkFunction* function, void* context, int64_t member_count) {
  pool->RunTeam(function, context, member_count);
}

int64_t ThreadCount() { return pool->thread_count(); }

}  // namespace jax_llvm

JAX_LLVM_EXPORT void jax_llvm_parallel_for(jax_llvm::ChunkFunction* function, void* context, int64_t chunk_count,
                                           int64_t slot_count, int64_t estimated_nanoseconds) {
  jax_llvm::ParallelFor(function, context, chunk_count, slot_count, estimated_nanoseconds);
}

JAX_LLVM_EXPORT void jax_llvm_run_team(jax_llvm::ChunkFunction* function, void* context, int64_t member_count) {
  jax_llvm::RunTeam(function, context, member_count);
}

JAX_LLVM_EXPORT int64_t jax_llvm_thread_count() { return jax_llvm::ThreadCount(); }

JAX_LLVM_EXPORT void jax_llvm_set_thread_count(int64_t count) { jax_llvm::pool->set_thread_count(count); }

JAX_LLVM_EXPORT void jax_llvm_set_active_waiting(int64_t nanoseconds, int64_t core_count) {
  jax_llvm::active_waiting_time.store(nanoseconds, std::memory_order_relaxed);
  jax_llvm::patient_thread_count.store(core_count, std::memory_order_relaxed);
}

// All of these times are nanoseconds.
JAX_LLVM_EXPORT void jax_llvm_set_waiting_times(int64_t waking, int64_t surplus, int64_t team, int64_t yielding) {
  jax_llvm::waking_time.store(waking, std::memory_order_relaxed);
  jax_llvm::surplus_waiting_time.store(surplus, std::memory_order_relaxed);
  jax_llvm::team_waiting_time.store(team, std::memory_order_relaxed);
  jax_llvm::yielding_time.store(yielding, std::memory_order_relaxed);
}


// A process created by fork() has none of the threads of its parent.  The old pool cannot be destroyed,
// because it may have been in use at that moment.
JAX_LLVM_EXPORT void jax_llvm_reset_after_fork() {
  const int64_t thread_count = jax_llvm::ThreadCount();
  jax_llvm::pool = new jax_llvm::ThreadPool;
  jax_llvm::pool->set_thread_count(thread_count);
}
