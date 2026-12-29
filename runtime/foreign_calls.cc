// Calls functions that other libraries have registered with XLA, for example the solvers of jaxlib.
#include <cstring>
#include <numeric>
#include <vector>

#include "export.h"
#include "program.h"

namespace jax_llvm {

// Describes a call; generated code contains it as constant data.  Arrays are listed in the order of the
// arguments followed by the results.
struct ForeignCall {
  XLA_FFI_Handler* handler;
  int64_t argument_count;
  int64_t result_count;
  int64_t batch_rank;         // number of leading dimensions of every array that number independent problems
  const int32_t* types;       // XLA_FFI_DataType
  const int64_t* byte_sizes;  // of the part of an array that belongs to one problem
  const int64_t* ranks;
  const int64_t* dimensions;  // of all arrays for one problem, one array after the other
  const XLA_FFI_Attrs* attributes;
};

namespace {

XLA_FFI_Error* Call(const Execution& execution, const ForeignCall& call, void* const* addresses,
                    int64_t problem_count) {
  const int64_t count = call.argument_count + call.result_count;
  std::vector<int64_t> all_dimensions(call.dimensions,
                                      call.dimensions + std::accumulate(call.ranks, call.ranks + count, int64_t{0}));
  std::vector<XLA_FFI_Buffer> buffers(count);
  std::vector<void*> buffer_addresses(count);
  std::vector<XLA_FFI_ArgType> argument_types(call.argument_count, XLA_FFI_ArgType_BUFFER);
  std::vector<XLA_FFI_RetType> result_types(call.result_count, XLA_FFI_RetType_BUFFER);
  int64_t* dimensions = all_dimensions.data();
  for (int64_t index = 0; index < count; ++index) {
    buffers[index] = {XLA_FFI_Buffer_STRUCT_SIZE,
                      nullptr,
                      static_cast<XLA_FFI_DataType>(call.types[index]),
                      addresses[index],
                      call.ranks[index],
                      dimensions};
    buffer_addresses[index] = &buffers[index];
    if (call.batch_rank > 0 && call.types[index] != XLA_FFI_DataType_TOKEN) {
      dimensions[call.batch_rank - 1] = problem_count;
    }
    dimensions += call.ranks[index];
  }
  XLA_FFI_CallFrame frame = {};
  frame.struct_size = XLA_FFI_CallFrame_STRUCT_SIZE;
  frame.api = execution.frame->api;
  frame.ctx = execution.frame->ctx;
  frame.stage = XLA_FFI_ExecutionStage_EXECUTE;
  frame.args = {XLA_FFI_Args_STRUCT_SIZE, nullptr, call.argument_count, argument_types.data(),
                buffer_addresses.data()};
  frame.rets = {XLA_FFI_Rets_STRUCT_SIZE, nullptr, call.result_count, result_types.data(),
                buffer_addresses.data() + call.argument_count};
  frame.attrs = *call.attributes;
  XLA_FFI_Error* error = call.handler(&frame);
  if (error == nullptr && frame.future != nullptr) {
    return CreateError(frame.api, XLA_FFI_Error_Code_UNIMPLEMENTED,
                       "JAX-LLVM: custom calls that continue in the background are not supported");
  }
  return error;
}

}  // namespace
}  // namespace jax_llvm

// Solves ``problem_count`` neighboring problems of a batch.  If the call fails, its error becomes the error of
// the whole execution.  Results are zero then, because some threads may have to continue until all of them can
// stop.
JAX_LLVM_EXPORT void jax_llvm_call_handler(jax_llvm::Execution* execution, const jax_llvm::ForeignCall* call,
                                           void* const* addresses, int64_t problem_count) {
  if (!execution->HasFailed()) {
    XLA_FFI_Error* error = jax_llvm::Call(*execution, *call, addresses, problem_count);
    if (error == nullptr) return;
    execution->Fail(error);
  }
  for (int64_t index = call->argument_count; index < call->argument_count + call->result_count; ++index) {
    std::memset(addresses[index], 0, static_cast<size_t>(call->byte_sizes[index] * problem_count));
  }
}
