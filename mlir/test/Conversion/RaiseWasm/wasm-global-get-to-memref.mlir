// Global reads refer to the same rank-one storage used by global writes.
// RUN: mlir-opt %s --raise-wasm-mlir | FileCheck %s

wasmssa.global @global_i32 i32 mutable : {
  %initial = wasmssa.const 66560 : i32
  wasmssa.return %initial : i32
}

// CHECK-LABEL: func.func @read_global()
wasmssa.func exported @read_global() -> i32 {
  // CHECK: %[[REF:.*]] = memref.get_global @global_i32 : memref<1xi32>
  // CHECK: %[[ZERO:.*]] = arith.constant 0 : index
  // CHECK: %[[VALUE:.*]] = memref.load %[[REF]][%[[ZERO]]] : memref<1xi32>
  // CHECK: return %[[VALUE]] : i32
  %value = wasmssa.global_get @global_i32 : i32
  wasmssa.return %value : i32
}
