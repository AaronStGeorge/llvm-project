// RUN: yaml2obj %S/inputs/select.yaml.wasm -o %t.wasm
// RUN: mlir-translate --import-wasm %t.wasm | FileCheck %s --check-prefix=IMPORT
// RUN: mlir-translate --import-wasm %t.wasm | mlir-opt --raise-wasm-mlir | FileCheck %s --check-prefix=RAISE

/* Source code used to create this test:
(module
  (import "env" "observe" (func $observe (param i32) (result i32)))
  (func (export "choose") (param i32) (result i32)
    i32.const 7
    i32.const 9
    local.get 0
    select
    call $observe)
  (func (param i32) (result i64)
    i64.const 7
    i64.const 9
    local.get 0
    select
    nop))
*/

// IMPORT:       wasmssa.import_func "observe" from "env" as @func_0 : (i32) -> i32
// IMPORT-LABEL: wasmssa.func exported @choose
// IMPORT-NEXT:    %[[TRUE:.*]] = wasmssa.const 7 : i32
// IMPORT-NEXT:    %[[FALSE:.*]] = wasmssa.const 9 : i32
// IMPORT-NEXT:    %[[COND:.*]] = wasmssa.local_get
// IMPORT-NEXT:    %[[SELECT:.*]] = wasmssa.select %[[COND]], %[[TRUE]], %[[FALSE]] : i32
// IMPORT-NEXT:    %[[CALL:.*]] = wasmssa.call @func_0(%[[SELECT]]) : (i32) -> i32
// IMPORT-NEXT:    wasmssa.return %[[CALL]] : i32

// IMPORT-LABEL: wasmssa.func @func_2
// IMPORT-NEXT:    %[[TRUE:.*]] = wasmssa.const 7 : i64
// IMPORT-NEXT:    %[[FALSE:.*]] = wasmssa.const 9 : i64
// IMPORT-NEXT:    %[[COND:.*]] = wasmssa.local_get
// IMPORT-NEXT:    %[[SELECT:.*]] = wasmssa.select %[[COND]], %[[TRUE]], %[[FALSE]] : i64
// IMPORT-NEXT:    wasmssa.return %[[SELECT]] : i64

// RAISE:       func.func private @"env::observe"(i32) -> i32
// RAISE-LABEL: func.func @choose
// RAISE:         %[[TRUE:.*]] = arith.constant 7 : i32
// RAISE-NEXT:    %[[FALSE:.*]] = arith.constant 9 : i32
// RAISE-NEXT:    %[[IN:.*]] = memref.load
// RAISE-NEXT:    %[[ZERO:.*]] = arith.constant 0 : i32
// RAISE-NEXT:    %[[COND:.*]] = arith.cmpi ne, %[[IN]], %[[ZERO]] : i32
// RAISE-NEXT:    %[[SELECT:.*]] = arith.select %[[COND]], %[[TRUE]], %[[FALSE]] : i32
// RAISE-NEXT:    %[[CALL:.*]] = call @"env::observe"(%[[SELECT]]) : (i32) -> i32
// RAISE-NEXT:    return %[[CALL]] : i32
