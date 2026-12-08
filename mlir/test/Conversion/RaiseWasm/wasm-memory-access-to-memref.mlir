// Check whole-range bounds, bytewise unaligned LE accesses, and scalar extension.
// RUN: mlir-opt %s --raise-wasm-mlir | FileCheck %s

wasmssa.memory @memory !wasmssa<limit[1:1]>

// The check must dominate every byte load. The alignment hint adds no assertion.
// CHECK-LABEL: func.func @load32(
wasmssa.func exported @load32(%arg: !wasmssa<local ref to i32>) -> i32 {
  %address = wasmssa.local_get %arg : ref to i32
  // CHECK: %[[WIDE:.*]] = arith.extui %{{.*}} : i32 to i64
  // CHECK: %[[OFFSET:.*]] = arith.constant 3 : i64
  // CHECK: %[[BASE:.*]] = arith.addi %[[WIDE]], %[[OFFSET]] : i64
  // CHECK: %[[WIDTH:.*]] = arith.constant 4 : i64
  // CHECK: %[[END:.*]] = arith.addi %[[BASE]], %[[WIDTH]] : i64
  // CHECK: %[[SIZE:.*]] = arith.constant 65536 : i64
  // CHECK: %[[OK:.*]] = arith.cmpi ule, %[[END]], %[[SIZE]] : i64
  // CHECK-NEXT: cf.assert %[[OK]], "WebAssembly memory access out of bounds"
  // CHECK: %[[MEM:.*]] = memref.get_global @memory : memref<65536xi8>
  // CHECK: arith.index_castui %{{.*}} : i64 to index
  // CHECK-COUNT-4: memref.load %[[MEM]]
  // CHECK: return %{{.*}} : i32
  %value = wasmssa.load @memory[%address] bytes 4 offset 3 align 0 signed false : i32
  wasmssa.return %value : i32
}

// CHECK-LABEL: func.func @load8s()
wasmssa.func exported @load8s() -> i32 {
  %address = wasmssa.const 1 : i32
  // CHECK: cf.assert
  // CHECK: memref.load %{{.*}} : memref<65536xi8>
  // CHECK: %[[NARROW:.*]] = arith.trunci %{{.*}} : i32 to i8
  // CHECK: %[[SIGNED:.*]] = arith.extsi %[[NARROW]] : i8 to i32
  // CHECK: return %[[SIGNED]] : i32
  %value = wasmssa.load @memory[%address] bytes 1 offset 0 align 0 signed true : i32
  wasmssa.return %value : i32
}

// CHECK-LABEL: func.func @load16u()
wasmssa.func exported @load16u() -> i32 {
  %address = wasmssa.const 1 : i32
  // CHECK: cf.assert
  // CHECK-COUNT-2: memref.load
  // CHECK-NOT: arith.extsi
  // CHECK: return %{{.*}} : i32
  %value = wasmssa.load @memory[%address] bytes 2 offset 0 align 1 signed false : i32
  wasmssa.return %value : i32
}

// CHECK-LABEL: func.func @load32s64()
wasmssa.func exported @load32s64() -> i64 {
  %address = wasmssa.const 1 : i32
  // CHECK: cf.assert
  // CHECK-COUNT-4: memref.load
  // CHECK: %[[NARROW:.*]] = arith.trunci %{{.*}} : i64 to i32
  // CHECK: %[[SIGNED:.*]] = arith.extsi %[[NARROW]] : i32 to i64
  // CHECK: return %[[SIGNED]] : i64
  %value = wasmssa.load @memory[%address] bytes 4 offset 0 align 0 signed true : i64
  wasmssa.return %value : i64
}

// CHECK-LABEL: func.func @load64()
wasmssa.func exported @load64() -> i64 {
  %address = wasmssa.const 1 : i32
  // CHECK: cf.assert
  // CHECK-COUNT-8: memref.load
  // CHECK-NOT: arith.extsi
  // CHECK: return %{{.*}} : i64
  %value = wasmssa.load @memory[%address] bytes 8 offset 0 align 3 signed false : i64
  wasmssa.return %value : i64
}

// CHECK-LABEL: func.func @load_float()
wasmssa.func exported @load_float() -> f32 {
  %address = wasmssa.const 1 : i32
  // CHECK-COUNT-4: memref.load
  // CHECK: %[[FLOAT:.*]] = arith.bitcast %{{.*}} : i32 to f32
  // CHECK: return %[[FLOAT]] : f32
  %value = wasmssa.load @memory[%address] bytes 4 offset 0 align 0 signed false : f32
  wasmssa.return %value : f32
}

// Whole-store guard precedes every write, so a failed access cannot partly write.
// CHECK-LABEL: func.func @store32()
wasmssa.func exported @store32() {
  %address = wasmssa.const 65533 : i32
  %value = wasmssa.const 16909060 : i32
  // CHECK: arith.cmpi ule
  // CHECK-NEXT: cf.assert
  // CHECK: %[[MEM:.*]] = memref.get_global @memory : memref<65536xi8>
  // CHECK: arith.shrui %{{.*}} : i32
  // CHECK: arith.trunci %{{.*}} : i32 to i8
  // CHECK-COUNT-4: memref.store %{{.*}}, %[[MEM]]
  // CHECK: return
  wasmssa.store @memory[%address], %value bytes 4 offset 0 align 0 : i32
  wasmssa.return
}

// CHECK-LABEL: func.func @store_narrow64()
wasmssa.func exported @store_narrow64() {
  %address = wasmssa.const 1 : i32
  %value = wasmssa.const 66051 : i64
  // CHECK: cf.assert
  // CHECK: arith.shrui %{{.*}} : i64
  // CHECK: arith.trunci %{{.*}} : i64 to i8
  // CHECK-COUNT-2: memref.store
  // CHECK: return
  wasmssa.store @memory[%address], %value bytes 2 offset 0 align 0 : i64
  wasmssa.return
}

// CHECK-LABEL: func.func @store_double()
wasmssa.func exported @store_double() {
  %address = wasmssa.const 1 : i32
  %value = wasmssa.const 3.14 : f64
  // CHECK: cf.assert
  // CHECK: arith.bitcast %{{.*}} : f64 to i64
  // CHECK-COUNT-8: memref.store
  // CHECK: return
  wasmssa.store @memory[%address], %value bytes 8 offset 0 align 0 : f64
  wasmssa.return
}

// Unsigned address and offset are separately extended before their addition.
// CHECK-LABEL: func.func @large_offset()
wasmssa.func exported @large_offset() -> i32 {
  %address = wasmssa.const -1 : i32
  // CHECK: arith.extui %{{.*}} : i32 to i64
  // CHECK: arith.constant 4294967295 : i64
  // CHECK: arith.addi %{{.*}} : i64
  // CHECK: cf.assert
  %value = wasmssa.load @memory[%address] bytes 1 offset 4294967295 align 0 signed false : i32
  wasmssa.return %value : i32
}

// CHECK-LABEL: func.func @pages()
wasmssa.func exported @pages() -> i32 {
  // CHECK: %[[PAGES:.*]] = arith.constant 1 : i32
  // CHECK: return %[[PAGES]] : i32
  %value = wasmssa.memory_size @memory : i32
  wasmssa.return %value : i32
}
