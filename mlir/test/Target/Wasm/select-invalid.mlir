// RUN: split-file %s %t
// RUN: yaml2obj %t/mismatched.yaml -o %t/mismatched.wasm
// RUN: not mlir-translate --import-wasm %t/mismatched.wasm 2>&1 | FileCheck %s --check-prefix=MISMATCH
// RUN: yaml2obj %t/condition.yaml -o %t/condition.wasm
// RUN: not mlir-translate --import-wasm %t/condition.wasm 2>&1 | FileCheck %s --check-prefix=COND
// RUN: yaml2obj %t/frame.yaml -o %t/frame.wasm
// RUN: not mlir-translate --import-wasm %t/frame.wasm 2>&1 | FileCheck %s --check-prefix=FRAME

// MISMATCH: error: invalid operand type on stack. expecting 'i32', value on stack is of type 'i64'
// COND: error: invalid operand type on stack. expecting 'i32', value on stack is of type 'i64'
// FRAME: error: not enough operands in the current stack frame

//--- mismatched.yaml
--- !WASM
FileHeader:
  Version:         0x1
Sections:
  - Type:            TYPE
    Signatures:
      - Index:           0
        ParamTypes:      []
        ReturnTypes:     [ I32 ]
  - Type:            FUNCTION
    FunctionTypes:   [ 0 ]
  - Type:            CODE
    Functions:
      - Index:           0
        Locals:          []
        # i32.const 7; i64.const 9; i32.const 0; select; end
        Body:            4107420941001B0B
...

//--- condition.yaml
--- !WASM
FileHeader:
  Version:         0x1
Sections:
  - Type:            TYPE
    Signatures:
      - Index:           0
        ParamTypes:      []
        ReturnTypes:     [ I32 ]
  - Type:            FUNCTION
    FunctionTypes:   [ 0 ]
  - Type:            CODE
    Functions:
      - Index:           0
        Locals:          []
        # i32.const 7; i32.const 9; i64.const 0; select; end
        Body:            4107410942001B0B
...

//--- frame.yaml
--- !WASM
FileHeader:
  Version:         0x1
Sections:
  - Type:            TYPE
    Signatures:
      - Index:           0
        ParamTypes:      []
        ReturnTypes:     [ I32 ]
  - Type:            FUNCTION
    FunctionTypes:   [ 0 ]
  - Type:            CODE
    Functions:
      - Index:           0
        Locals:          []
        # i32.const 7; block (result i32); i32.const 9; i32.const 0; select; end; end
        Body:            4107027F410941001B0B0B
...
