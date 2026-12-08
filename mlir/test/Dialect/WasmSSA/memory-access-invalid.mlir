// Validate memory symbols, widths, offset ranges, hints and memory32 limits.
// RUN: mlir-opt %s -verify-diagnostics --split-input-file

module {
  wasmssa.memory @mem !wasmssa<limit[1:2]>
  wasmssa.func @f() -> i32 {
    %addr = wasmssa.const 0 : i32
    // expected-error@+1 {{memory symbol @missing is undefined}}
    %v = wasmssa.load @missing[%addr] bytes 4 offset 0 align 2 signed false : i32
    wasmssa.return %v : i32
  }
}

// -----

module {
  wasmssa.memory @mem !wasmssa<limit[1:2]>
  wasmssa.func @f() -> i32 {
    %addr = wasmssa.const 0 : i32
    // expected-error@+1 {{symbol @f is not a memory symbol}}
    %v = wasmssa.load @f[%addr] bytes 4 offset 0 align 2 signed false : i32
    wasmssa.return %v : i32
  }
}

// -----

module {
  wasmssa.memory @mem !wasmssa<limit[1:2]>
  wasmssa.func @f() -> i32 {
    %addr = wasmssa.const 0 : i32
    // expected-error@+1 {{invalid byte width}}
    %v = wasmssa.load @mem[%addr] bytes 3 offset 0 align 0 signed false : i32
    wasmssa.return %v : i32
  }
}

// -----

module {
  wasmssa.memory @mem !wasmssa<limit[1:2]>
  wasmssa.func @f() -> i32 {
    %addr = wasmssa.const 0 : i32
    // expected-error@+1 {{invalid byte width}}
    %v = wasmssa.load @mem[%addr] bytes 8 offset 0 align 3 signed false : i32
    wasmssa.return %v : i32
  }
}

// -----

module {
  wasmssa.memory @mem !wasmssa<limit[1:2]>
  wasmssa.func @f() -> f32 {
    %addr = wasmssa.const 0 : i32
    // expected-error@+1 {{invalid byte width}}
    %v = wasmssa.load @mem[%addr] bytes 2 offset 0 align 1 signed false : f32
    wasmssa.return %v : f32
  }
}

// -----

module {
  wasmssa.memory @mem !wasmssa<limit[1:2]>
  wasmssa.func @f() -> i32 {
    %addr = wasmssa.const 0 : i32
    // expected-error@+1 {{signed extension requires a narrow integer load}}
    %v = wasmssa.load @mem[%addr] bytes 4 offset 0 align 2 signed true : i32
    wasmssa.return %v : i32
  }
}

// -----

module {
  wasmssa.memory @mem !wasmssa<limit[1:2]>
  wasmssa.func @f() -> i32 {
    %addr = wasmssa.const 0 : i32
    // expected-error@+1 {{offset must be an unsigned 32-bit value}}
    %v = wasmssa.load @mem[%addr] bytes 4 offset -1 align 2 signed false : i32
    wasmssa.return %v : i32
  }
}

// -----

module {
  wasmssa.memory @mem !wasmssa<limit[1:2]>
  wasmssa.func @f() -> i32 {
    %addr = wasmssa.const 0 : i32
    // expected-error@+1 {{offset must be an unsigned 32-bit value}}
    %v = wasmssa.load @mem[%addr] bytes 4 offset 4294967296 align 2 signed false : i32
    wasmssa.return %v : i32
  }
}

// -----

module {
  wasmssa.memory @mem !wasmssa<limit[1:2]>
  wasmssa.func @f() -> i32 {
    %addr = wasmssa.const 0 : i32
    // expected-error@+1 {{alignment exponent exceeds the access width}}
    %v = wasmssa.load @mem[%addr] bytes 4 offset 0 align -1 signed false : i32
    wasmssa.return %v : i32
  }
}

// -----

module {
  wasmssa.memory @mem !wasmssa<limit[1:2]>
  wasmssa.func @f() -> i32 {
    %addr = wasmssa.const 0 : i32
    // expected-error@+1 {{alignment exponent exceeds the access width}}
    %v = wasmssa.load @mem[%addr] bytes 4 offset 0 align 3 signed false : i32
    wasmssa.return %v : i32
  }
}

// -----

module {
  wasmssa.memory @mem !wasmssa<limit[1:2]>
  wasmssa.func @f() -> i32 {
    %addr = wasmssa.const 0 : i32
    %v = wasmssa.const 1 : i32
    // expected-error@+1 {{memory symbol @missing is undefined}}
    wasmssa.store @missing[%addr], %v bytes 4 offset 0 align 2 : i32
    wasmssa.return %v : i32
  }
}

// -----

module {
  wasmssa.memory @mem !wasmssa<limit[1:2]>
  wasmssa.func @f() -> i32 {
    %addr = wasmssa.const 0 : i32
    %v = wasmssa.const 1 : i32
    // expected-error@+1 {{invalid byte width}}
    wasmssa.store @mem[%addr], %v bytes 8 offset 0 align 3 : i32
    wasmssa.return %v : i32
  }
}

// -----

module {
  wasmssa.memory @mem !wasmssa<limit[1:2]>
  wasmssa.func @f() -> i32 {
    %addr = wasmssa.const 0 : i32
    // expected-error@+1 {{memory symbol @missing is undefined}}
    %v = wasmssa.memory_size @missing : i32
    wasmssa.return %v : i32
  }
}

// -----

module {
  // expected-error@+1 {{memory32 limits must not exceed 65536 pages}}
  wasmssa.memory @mem !wasmssa<limit[65537:]>
}

// -----

module {
  // expected-error@+1 {{memory minimum exceeds its maximum}}
  wasmssa.memory @mem !wasmssa<limit[2:1]>
}

// -----

module {
  // expected-error@+1 {{memory32 limits must not exceed 65536 pages}}
  wasmssa.import_mem "memory" from "env" as @mem !wasmssa<limit[1:65537]>
}
