// Fixed memories use byte-sized zero initialization, including zero-page memory.
// RUN: mlir-opt %s --raise-wasm-mlir | FileCheck %s

wasmssa.memory @mem_0 !wasmssa<limit[17:]>
wasmssa.memory exported @one_page !wasmssa<limit[1:1]>
wasmssa.memory @empty !wasmssa<limit[0:0]>

// CHECK: memref.global "nested" @mem_0 : memref<1114112xi8> = dense<0>
// CHECK: memref.global "public" @one_page : memref<65536xi8> = dense<0>
// CHECK: memref.global "nested" @empty : memref<0xi8> = dense<>
// CHECK-NOT: memref.alloc
// CHECK-NOT: initializer
