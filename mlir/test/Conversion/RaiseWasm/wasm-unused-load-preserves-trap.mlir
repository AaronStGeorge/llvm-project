// Eliminating an unused memory value must retain its observable bounds trap.
// RUN: mlir-opt %s --raise-wasm-mlir --mem2reg --canonicalize | FileCheck %s

wasmssa.memory @memory !wasmssa<limit[1:1]>

// CHECK-LABEL: func.func @unused(
wasmssa.func exported @unused(%arg: !wasmssa<local ref to i32>) -> i32 {
  %address = wasmssa.local_get %arg : ref to i32
  %unused = wasmssa.load @memory[%address] bytes 4 offset 0 align 0 signed false : i32
  %zero = wasmssa.const 0 : i32
  wasmssa.return %zero : i32
}
// CHECK: arith.extui
// CHECK: arith.cmpi ule
// CHECK: cf.assert %{{.*}}, "WebAssembly memory access out of bounds"
// CHECK: return
