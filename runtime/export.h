// Marks functions that generated code or Python calls.
#ifndef JAX_LLVM_RUNTIME_EXPORT_H_
#define JAX_LLVM_RUNTIME_EXPORT_H_

#if defined(_WIN32)
#define JAX_LLVM_EXPORT extern "C" __declspec(dllexport)
#else
#define JAX_LLVM_EXPORT extern "C" __attribute__((visibility("default")))
#endif

#endif  // JAX_LLVM_RUNTIME_EXPORT_H_
