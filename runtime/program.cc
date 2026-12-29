#include "program.h"

#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <vector>

#include "export.h"
#include "memory.h"
#include "processor.h"
#include "shared_memory.h"

namespace jax_llvm {
namespace {

// Functions of Python.  If they fail, they describe the failure by means of jax_llvm_set_text.
using LoadProgram = void(std::string* failure, const char* code, int64_t code_size, Program* program);
using CallPython = void(std::string* failure, int64_t program_number, int64_t call_number, void* const* addresses);
LoadProgram* load_program = nullptr;
CallPython* call_python = nullptr;

// Programs whose executables no longer exist.  XLA may destroy them at any time, even while Python shuts
// down, so their code is only released when Python asks for them.
std::mutex released_mutex;
std::vector<int64_t> released_programs;

void ReleaseProgram(void* state) {
  const std::unique_ptr<Program> program(static_cast<Program*>(state));
  const std::lock_guard<std::mutex> lock(released_mutex);
  released_programs.push_back(program->number);
}

XLA_FFI_TypeId program_type_id = XLA_FFI_UNKNOWN_TYPE_ID;  // chosen by XLA when Python registers the type
XLA_FFI_TypeInfo program_type_info = {XLA_FFI_TypeInfo_STRUCT_SIZE, nullptr, ReleaseProgram};

// XLA asks handlers for their properties before it uses them.
bool AnswerMetadataQuery(XLA_FFI_CallFrame* frame) {
  XLA_FFI_Extension_Base* extension = frame->extension_start;
  if (extension == nullptr || extension->type != XLA_FFI_Extension_Metadata) return false;
  XLA_FFI_Metadata* metadata = reinterpret_cast<XLA_FFI_Metadata_Extension*>(extension)->metadata;
  metadata->api_version.major_version = XLA_FFI_API_MAJOR;
  metadata->api_version.minor_version = XLA_FFI_API_MINOR;
  metadata->state_type_id = program_type_id;
  return true;
}

const XLA_FFI_ByteSpan* FindString(const XLA_FFI_Attrs& attributes, std::string_view name) {
  for (int64_t index = 0; index < attributes.size; ++index) {
    const XLA_FFI_ByteSpan& candidate = *attributes.names[index];
    if (attributes.types[index] == XLA_FFI_AttrType_STRING && name == std::string_view(candidate.ptr, candidate.len)) {
      return static_cast<const XLA_FFI_ByteSpan*>(attributes.attrs[index]);
    }
  }
  return nullptr;
}

// Addresses of the arrays that a call receives or returns.  Tokens only determine the order of calls.
class AddressTable {
 public:
  AddressTable(void* const* buffers, int64_t count) {
    if (count > kInlineCapacity) heap_.resize(count);
    addresses_ = count > kInlineCapacity ? heap_.data() : inline_;
    void** next = addresses_;
    for (int64_t index = 0; index < count; ++index) {
      const XLA_FFI_Buffer& buffer = *static_cast<const XLA_FFI_Buffer*>(buffers[index]);
      if (buffer.dtype != XLA_FFI_DataType_TOKEN) *next++ = buffer.data;
    }
  }
  AddressTable(const AddressTable&) = delete;
  AddressTable& operator=(const AddressTable&) = delete;

  void* const* get() const { return addresses_; }

 private:
  static constexpr int64_t kInlineCapacity = 32;
  void* inline_[kInlineCapacity];
  std::vector<void*> heap_;
  void** addresses_;
};

}  // namespace

XLA_FFI_Error* CreateError(const XLA_FFI_Api* api, XLA_FFI_Error_Code code, const std::string& message) {
  XLA_FFI_Error_Create_Args arguments = {XLA_FFI_Error_Create_Args_STRUCT_SIZE, nullptr, message.c_str(), code};
  return api->XLA_FFI_Error_Create(&arguments);
}

void Execution::Fail(XLA_FFI_Error* new_error) {
  XLA_FFI_Error* earlier_error = nullptr;
  if (error.compare_exchange_strong(earlier_error, new_error, std::memory_order_acq_rel)) return;
  XLA_FFI_Error_Destroy_Args arguments = {XLA_FFI_Error_Destroy_Args_STRUCT_SIZE, nullptr, new_error};
  frame->api->XLA_FFI_Error_Destroy(&arguments);
}

}  // namespace jax_llvm

// Called by XLA when an executable is created, whether it has just been compiled or comes from a cache.
JAX_LLVM_EXPORT XLA_FFI_Error* jax_llvm_instantiate(XLA_FFI_CallFrame* frame) {
  using namespace jax_llvm;
  if (AnswerMetadataQuery(frame)) return nullptr;
  const XLA_FFI_ByteSpan* code = FindString(frame->attrs, "program");
  if (code == nullptr) {
    return CreateError(frame->api, XLA_FFI_Error_Code_INVALID_ARGUMENT, "JAX-LLVM: the call contains no program");
  }
  auto program = std::make_unique<Program>();
  std::string failure;
  load_program(&failure, code->ptr, static_cast<int64_t>(code->len), program.get());
  if (!failure.empty()) {
    return CreateError(frame->api, XLA_FFI_Error_Code_INTERNAL, "JAX-LLVM cannot load a program: " + failure);
  }
  XLA_FFI_State_Set_Args arguments = {XLA_FFI_State_Set_Args_STRUCT_SIZE, nullptr, frame->ctx,
                                      XLA_FFI_ExecutionStage_INSTANTIATE, &program_type_id, program.get()};
  XLA_FFI_Error* error = frame->api->XLA_FFI_State_Set(&arguments);
  if (error == nullptr) program.release();  // belongs to XLA now, which will call ReleaseProgram
  return error;
}

// Called by XLA for every execution.
JAX_LLVM_EXPORT XLA_FFI_Error* jax_llvm_execute(XLA_FFI_CallFrame* frame) {
  using namespace jax_llvm;
  if (AnswerMetadataQuery(frame)) return nullptr;
  XLA_FFI_State_Get_Args arguments = {XLA_FFI_State_Get_Args_STRUCT_SIZE, nullptr, frame->ctx,
                                      XLA_FFI_ExecutionStage_INSTANTIATE, &program_type_id, nullptr};
  if (XLA_FFI_Error* error = frame->api->XLA_FFI_State_Get(&arguments)) return error;
  const Program& program = *static_cast<const Program*>(arguments.state);

  const AddressTable inputs(frame->args.args, frame->args.size);
  const AddressTable outputs(frame->rets.rets, frame->rets.size);
  const TemporaryMemory temporary_memory(program.temporary_bytes);
  if (temporary_memory.address() == nullptr) {
    return CreateError(frame->api, XLA_FFI_Error_Code_RESOURCE_EXHAUSTED,
                       "JAX-LLVM: out of memory while allocating temporary arrays");
  }
  Execution execution = {nullptr, 0, nullptr, frame, &program};
  void* const* arrays = inputs.get();
  if (program.device_count > 1) execution.device = *static_cast<const uint32_t*>(*arrays++);
  std::optional<SharedMemory> shared_memory;
  if (program.shared_bytes > 0) {
    XLA_FFI_RunId_Get_Args run = {};
    run.struct_size = XLA_FFI_RunId_Get_Args_STRUCT_SIZE;
    run.ctx = frame->ctx;
    if (XLA_FFI_Error* error = frame->api->XLA_FFI_RunId_Get(&run)) return error;
    shared_memory.emplace(RunKey{&program, run.run_id}, program.shared_bytes, program.device_count);
    execution.shared_memory = shared_memory->address();
  }
  program.entry_point(&execution, arrays, outputs.get(), temporary_memory.address());
  return execution.error.load(std::memory_order_acquire);
}

// Called by programs.  The addresses are those of the arguments, followed by those of the results.
JAX_LLVM_EXPORT void jax_llvm_call_python(jax_llvm::Execution* execution, int64_t call_number,
                                          void* const* addresses) {
  using namespace jax_llvm;
  std::string failure;
  const FloatingPointMode mode_of_program = FloatingPointMode::OfThisThread();
  FloatingPointMode().Apply();  // Python expects that subnormal numbers are not treated as zero
  call_python(&failure, execution->program->number, call_number, addresses);
  mode_of_program.Apply();
  if (!failure.empty()) {
    // The words that XLA uses, because some libraries look for them.
    execution->Fail(CreateError(execution->frame->api, XLA_FFI_Error_Code_INTERNAL,
                                "CpuCallback error calling callback: " + failure));
  }
}

JAX_LLVM_EXPORT void jax_llvm_set_text(std::string* destination, const char* text) { *destination = text; }

JAX_LLVM_EXPORT void jax_llvm_set_python_functions(jax_llvm::LoadProgram* load, jax_llvm::CallPython* call) {
  jax_llvm::load_program = load;
  jax_llvm::call_python = call;
}

JAX_LLVM_EXPORT XLA_FFI_TypeId* jax_llvm_program_type_id() { return &jax_llvm::program_type_id; }
JAX_LLVM_EXPORT XLA_FFI_TypeInfo* jax_llvm_program_type_info() { return &jax_llvm::program_type_info; }

// Hands over the number of a program that is no longer needed, or returns -1 if there is none.
JAX_LLVM_EXPORT int64_t jax_llvm_take_released_program() {
  using namespace jax_llvm;
  const std::lock_guard<std::mutex> lock(released_mutex);
  if (released_programs.empty()) return -1;
  const int64_t number = released_programs.back();
  released_programs.pop_back();
  return number;
}
