// Programs that XLA executes through its foreign function interface.
//
// The compiler replaces the module of a program by one that merely contains a custom call, whose attribute
// holds the machine code.  XLA instantiates the handler once for every executable, which loads the code, and
// owns the result: programs live exactly as long as their executables, however these have been created.
//
// If several devices execute a program, the first operand of the call is the number of the current one.
#ifndef JAX_LLVM_RUNTIME_PROGRAM_H_
#define JAX_LLVM_RUNTIME_PROGRAM_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

#include "third_party/xla/ffi/api/c_api.h"

namespace jax_llvm {

struct Program;

// The state of one execution, which is accessible to all threads that take part.  Generated code relies on
// the positions of the first members, see ``parallel.py``.
struct Execution {
  // Set by the first call of a foreign function that fails.  Generated code stops as soon as it is not null.
  std::atomic<XLA_FFI_Error*> error;
  // For programs that several devices execute: the number of this one, and what they use to communicate.
  int64_t device;
  void* shared_memory;

  const XLA_FFI_CallFrame* frame;
  const Program* program;

  bool HasFailed() const { return error.load(std::memory_order_acquire) != nullptr; }
  void Fail(XLA_FFI_Error* new_error);  // only the first error is kept
};
static_assert(offsetof(Execution, error) == 0 && offsetof(Execution, device) == 8 &&
              offsetof(Execution, shared_memory) == 16);

// The function that generated code consists of.  Inputs and outputs are arrays in row-major order.
using EntryPoint = void(Execution* execution, void* const* inputs, void* const* outputs, void* temporary_memory);

// Filled in by Python when it loads a program.
struct Program {
  EntryPoint* entry_point;
  int64_t temporary_bytes;
  int64_t device_count;  // how many devices execute the program at the same time
  int64_t shared_bytes;  // memory for their communication
  int64_t number;        // identifies the program in Python
};

XLA_FFI_Error* CreateError(const XLA_FFI_Api* api, XLA_FFI_Error_Code code, const std::string& message);

}  // namespace jax_llvm

#endif  // JAX_LLVM_RUNTIME_PROGRAM_H_
