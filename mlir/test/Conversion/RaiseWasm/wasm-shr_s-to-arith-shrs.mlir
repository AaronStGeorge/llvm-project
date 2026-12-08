// Wasm shift counts wrap modulo the width before conversion to arith.
// RUN: mlir-opt --split-input-file %s --raise-wasm-mlir -o - | FileCheck %s


// CHECK-LABEL:   func.func @shr_s_i32(
// CHECK-SAME:      %[[ARG0:.*]]: i32,
// CHECK-SAME:      %[[ARG1:.*]]: i32) -> i32 {
// CHECK:           %[[VAL_0:.*]] = memref.alloca() : memref<i32>
// CHECK:           memref.store %[[ARG1]], %[[VAL_0]][] : memref<i32>
// CHECK:           %[[VAL_1:.*]] = memref.alloca() : memref<i32>
// CHECK:           memref.store %[[ARG0]], %[[VAL_1]][] : memref<i32>
// CHECK:           %[[VAL_2:.*]] = memref.load %[[VAL_1]][] : memref<i32>
// CHECK:           %[[VAL_3:.*]] = memref.load %[[VAL_0]][] : memref<i32>
// CHECK:           %[[MASK:.*]] = arith.constant 31 : i32
// CHECK:           %[[COUNT:.*]] = arith.andi %[[VAL_3]], %[[MASK]] : i32
// CHECK:           %[[VAL_4:.*]] = arith.shrsi %[[VAL_2]], %[[COUNT]] : i32
// CHECK:           return %[[VAL_4]] : i32
wasmssa.func exported @shr_s_i32(%arg0: !wasmssa<local ref to i32>, %arg1: !wasmssa<local ref to i32>) -> i32 {
    %v0 = wasmssa.local_get %arg0 : ref to i32
    %v1 = wasmssa.local_get %arg1 : ref to i32
    %op = wasmssa.shr_s %v0 by %v1 bits : i32
    wasmssa.return %op : i32
}

// CHECK-LABEL:   func.func @shr_s_i64(
// CHECK-SAME:      %[[ARG0:.*]]: i64,
// CHECK-SAME:      %[[ARG1:.*]]: i64) -> i64 {
// CHECK:           %[[VAL_0:.*]] = memref.alloca() : memref<i64>
// CHECK:           memref.store %[[ARG1]], %[[VAL_0]][] : memref<i64>
// CHECK:           %[[VAL_1:.*]] = memref.alloca() : memref<i64>
// CHECK:           memref.store %[[ARG0]], %[[VAL_1]][] : memref<i64>
// CHECK:           %[[VAL_2:.*]] = memref.load %[[VAL_1]][] : memref<i64>
// CHECK:           %[[VAL_3:.*]] = memref.load %[[VAL_0]][] : memref<i64>
// CHECK:           %[[MASK:.*]] = arith.constant 63 : i64
// CHECK:           %[[COUNT:.*]] = arith.andi %[[VAL_3]], %[[MASK]] : i64
// CHECK:           %[[VAL_4:.*]] = arith.shrsi %[[VAL_2]], %[[COUNT]] : i64
// CHECK:           return %[[VAL_4]] : i64
wasmssa.func exported @shr_s_i64(%arg0: !wasmssa<local ref to i64>, %arg1: !wasmssa<local ref to i64>) -> i64 {
    %v0 = wasmssa.local_get %arg0 : ref to i64
    %v1 = wasmssa.local_get %arg1 : ref to i64
    %op = wasmssa.shr_s %v0 by %v1 bits : i64
    wasmssa.return %op : i64
}
