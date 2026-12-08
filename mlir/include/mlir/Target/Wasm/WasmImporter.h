//===- WasmImporter.h - Helpers to create WebAssembly emitter ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines helpers to import WebAssembly code using the WebAssembly
// dialect.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_TARGET_WASM_WASMIMPORTER_H
#define MLIR_TARGET_WASM_WASMIMPORTER_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/SourceMgr.h"

#include <cstdint>

namespace mlir::wasm {
struct WasmImportOptions {
  /// Called synchronously before importing each function-body instruction.
  /// The callback may insert bookkeeping operations at the current insertion
  /// point. It must not alter guest operations or control flow, and its
  /// callable must outlive the import. An empty callback preserves the default
  /// import.
  ///
  /// Offsets identify opcode bytes relative to the function's CODE body,
  /// including the local-declaration vector but excluding the body-size ULEB.
  /// They are scoped by function. Local declarations and global initializers
  /// have no callbacks. Block/loop opcodes do; else/end delimiters do not.
  ///
  /// A synthesized fallthrough return has opcode 0x0f, syntheticReturn=true,
  /// and the final end byte's offset. Explicit exits get no extra callback.
  /// Consumers choose which events represent executable instruction boundaries.
  using InstructionCallback =
      llvm::function_ref<void(OpBuilder &, Location, uint64_t offset,
                              uint8_t opcode, bool syntheticReturn)>;
  InstructionCallback instructionCallback;
};

/// If `source` contains a valid Wasm binary file, this function returns a
/// a ModuleOp containing the representation of the Wasm module encoded in
/// the source file in the `wasmssa` dialect.
OwningOpRef<ModuleOp>
importWebAssemblyToModule(llvm::SourceMgr &source, MLIRContext *context,
                          const WasmImportOptions &options = {});
} // namespace mlir::wasm

#endif // MLIR_TARGET_WASM_WASMIMPORTER_H
