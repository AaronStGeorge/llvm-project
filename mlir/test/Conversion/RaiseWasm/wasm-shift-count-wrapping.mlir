// Counts at and beyond the width, including negative bit patterns, wrap in Wasm.
// RUN: mlir-opt %s --raise-wasm-mlir --canonicalize | FileCheck %s

// CHECK-LABEL: func.func @shl32()
// CHECK: %[[ONE:.*]] = arith.constant 1 : i32
// CHECK-NEXT: return %[[ONE]] : i32
wasmssa.func @shl32() -> i32 {
  %value = wasmssa.const 1 : i32
  %count = wasmssa.const 32 : i32
  %result = wasmssa.shl %value by %count bits : i32
  wasmssa.return %result : i32
}

// CHECK-LABEL: func.func @shrs32()
// CHECK: %[[RESULT:.*]] = arith.constant -4 : i32
// CHECK-NEXT: return %[[RESULT]] : i32
wasmssa.func @shrs32() -> i32 {
  %value = wasmssa.const -8 : i32
  %count = wasmssa.const 33 : i32
  %result = wasmssa.shr_s %value by %count bits : i32
  wasmssa.return %result : i32
}

// CHECK-LABEL: func.func @shru32()
// CHECK: %[[ONE:.*]] = arith.constant 1 : i32
// CHECK-NEXT: return %[[ONE]] : i32
wasmssa.func @shru32() -> i32 {
  %value = wasmssa.const -1 : i32
  %count = wasmssa.const -1 : i32
  %result = wasmssa.shr_u %value by %count bits : i32
  wasmssa.return %result : i32
}

// CHECK-LABEL: func.func @shl64()
// CHECK: %[[ONE:.*]] = arith.constant 1 : i64
// CHECK-NEXT: return %[[ONE]] : i64
wasmssa.func @shl64() -> i64 {
  %value = wasmssa.const 1 : i64
  %count = wasmssa.const 64 : i64
  %result = wasmssa.shl %value by %count bits : i64
  wasmssa.return %result : i64
}

// CHECK-LABEL: func.func @shrs64()
// CHECK: %[[RESULT:.*]] = arith.constant -4 : i64
// CHECK-NEXT: return %[[RESULT]] : i64
wasmssa.func @shrs64() -> i64 {
  %value = wasmssa.const -8 : i64
  %count = wasmssa.const 65 : i64
  %result = wasmssa.shr_s %value by %count bits : i64
  wasmssa.return %result : i64
}

// CHECK-LABEL: func.func @shru64()
// CHECK: %[[ONE:.*]] = arith.constant 1 : i64
// CHECK-NEXT: return %[[ONE]] : i64
wasmssa.func @shru64() -> i64 {
  %value = wasmssa.const -1 : i64
  %count = wasmssa.const -1 : i64
  %result = wasmssa.shr_u %value by %count bits : i64
  wasmssa.return %result : i64
}
