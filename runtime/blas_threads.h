// Shares the processors with the BLAS library.
//
// BLAS libraries have threads of their own.  These would compete with the workers of the thread pool and
// slow everything down enormously.  Therefore the library may only use one thread while a parallel loop is
// executed, and in almost all other calls, too.
//
// There are two kinds of limits for the number of threads that a call may use.  OpenBLAS with threads of
// its own has a limit for the whole process.  MKL and libraries that are based on OpenMP have a separate
// limit for each thread.  However, OpenBLAS with OpenMP only looks at the limit for the process as soon as
// anybody has changed that one, which threadpoolctl (and therefore scikit-learn) does.
#ifndef JAX_LLVM_RUNTIME_BLAS_THREADS_H_
#define JAX_LLVM_RUNTIME_BLAS_THREADS_H_

#include <cstdint>

namespace jax_llvm {

// Permits the library only one thread as long as this object exists.
class SingleThreadedBlas {
 public:
  SingleThreadedBlas();
  ~SingleThreadedBlas();
  SingleThreadedBlas(const SingleThreadedBlas&) = delete;
  SingleThreadedBlas& operator=(const SingleThreadedBlas&) = delete;

 private:
  int32_t change_;  // what has to be undone
};

// Permits calls from this thread only one thread from now on, if the library has a limit for each thread.
// Workers do this before every job, because a library may become known long after they have been created.
void LimitBlasOfThisWorker();

}  // namespace jax_llvm

#endif  // JAX_LLVM_RUNTIME_BLAS_THREADS_H_
