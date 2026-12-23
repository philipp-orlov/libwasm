# libwasm

A WebAssembly engine to embed in a C++ program. It decodes and validates a binary module, compiles each function to
machine code at its first call, and runs it. It depends on [libcore](deps/libcore) only. For a program that also has
libscript, the target `wasm::js` gives the `WebAssembly` object of JavaScript (see "The JavaScript API").

```cpp
#include "wasm/wasm.hpp"

std::shared_ptr<wasm::Module> module = wasm::Module::compile(bytes.data(), bytes.size());

// An import: a C++ function. Arguments and results are in the same slots.
auto log = wasm::Function::create({{wasm::ValType::I32}, {}}, [](wasm::Val* slots) {
    std::printf("%d\n", slots[0].i32);
});
auto instance = wasm::Instance::create(module, {wasm::Extern(log)});

wasm::Val slots[2] = {wasm::Val::fromI32(30), wasm::Val::fromI32(12)};
instance->exportedFunction("add")->callInPlace(slots);   // slots[0] is the result
```

A trap, a module that does not validate and an import that does not fit throw `wasm::Error` (`kind()`, `trap()`).
What a host function throws passes through the WebAssembly frames to the caller.

## What it runs

WebAssembly 2.0 without vectors: the first version and the sign extension, saturating conversion, multiple value,
bulk memory and reference type proposals.

Not there: SIMD (`v128`), threads, exceptions, tail calls, garbage-collected types, 64-bit memories, more than one
memory in a module.

## How it runs code

| Machine | Code |
| --- | --- |
| arm64 (Linux, macOS, Windows) | native code |
| x86-64 (Linux, macOS, Windows) with SSE4.1 and POPCNT | native code |
| any other | the interpreter |

1. `Module::compile` decodes and validates the whole module. It compiles no function.
2. Each function has a 12-byte stub. The first call compiles the function and patches the stub into a branch.
3. The compiler makes an SSA graph from the function, cleans it, selects arm64 or x86-64 instructions, and gives registers
   by linear scan.
4. The graph has the body of each called function of 64 bytes or less in place of the call (inlining). This goes
   4 calls deep at most, and 2 levels deep into a function's own recursion. It stops when the inlined bodies come to
   512 bytes or to the size of the function, whichever is more. A `call_indirect` with a constant index is a direct
   call when the table cannot change: the module defines the table, does not export it, and no instruction writes it.
5. A memory reserves 8 GiB of address space. An access past the end faults, and the fault handler makes the trap.
   The code has no bounds check. `Config::Bounds::Explicit` compares each access with the size instead.
6. A call between functions of one instance is a direct branch. A call from JavaScript or C++ enters through one
   thunk for each function type.

`wasm::configure` selects the back end, the bounds mode, eager compilation, inlining, the stack limit and the memory limit.
Call it before the first `Module::compile`.

### Other machines and systems

The parts that depend on the system are in `src/platform.cpp`: the code region (two mappings of one memory object,
one to write and one to run), the cache flush, the lowest stack address, and the fault handler (signals on Linux and
macOS, a vectored exception handler on Windows). The tested builds are Linux arm64, Linux x86-64 and Windows x86-64
(clang-cl). The macOS and Windows arm64 branches are written and not yet run.

On Windows:

- Windows commits a section's memory when the section is made, so a code region commits in steps of 64 KiB as the
  code fills it (`codeRegionCommit`).
- Windows takes about 15 us to reserve and free 8 GiB. Up to 256 released memory reservations and 8 released code
  regions of up to 1 MiB are kept for the next ones. Each memory reservation keeps one page committed with no access,
  so that Windows keeps the page table of its first 2 MiB. A commit and a decommit then take about 1 us, not 5.
- A frame larger than 4 KiB touches its stack pages from the top, as Windows commits a stack one guard page at a time.

The code generators are `src/arm64/` and `src/x64/`; each has the functions that `src/runtime.hpp` declares as `jit*`.
The x86-64 one calls the runtime's C++ functions with the System V convention, also on Windows (`WASM_JIT_ABI`).
Between WebAssembly functions both use a convention of their own (x86-64: arguments in rdi, rsi, r8-r10 and
xmm0-xmm7; r14 the instance, r15 the base of memory). The graph (`src/ir.hpp`, `src/build.cpp`) and the register
allocator (`src/regalloc.hpp`) do not depend on the machine.

## The JavaScript API

`wasm::js` is the `WebAssembly` object of the standard's JavaScript interface for a libscript context:
`Module`, `Instance`, `Memory`, `Table`, `Global`, the three error classes, `validate`, `compile`, `instantiate`
and the two streaming forms. CMake makes the target only when the including project adds libscript (the target
`script::script`) before it adds libwasm. It is `src/js/natives.cpp`, the natives, and `src/js/webassembly.js`, a
script that makes the object from them (`include/wasm/js.hpp`):

```cpp
#include "wasm/js.hpp"

global.defineProperty("WebAssembly", wasm::js::makeWebAssembly(ctx), script::PropertyFlags::Hidden);
```

`makeWebAssembly` compiles the script once in a process; each context after the first loads its image. A host that
compiles its scripts to images at build time can take `source()` (an expression: a function of the natives that gives
the object) and `natives(ctx)` apart. pechka and libwebkit use it; their tests (pechka's `tests/js/webassembly.mjs`)
are its tests.

A call of an export from JavaScript has a short way. It is for a function whose parameters and result are `i32`, `f32` or `f64`,
and which `Function::staysInside()` says cannot reach the host: no import, no indirect call, no growth, no store of a
reference. libscript then calls `Function::callInside` from its compiled code, with no arguments array. Any other export
takes the general way.

## Build and test

```sh
git submodule update --init
cmake -S . -B build -G Ninja && ninja -C build
build/wasm invoke module.wasm name 1 2          # --interpreter, --explicit, --eager, --no-inline go before the command
```

The tests are the scripts of the specification (https://github.com/WebAssembly/testsuite). `tests/spec/wast2json.js`
converts them (it needs node):

```sh
tests/spec/run.sh TESTSUITE_DIR build/spec_runner [--interpreter|--explicit|--eager|--no-inline]
```

Result on Linux arm64, Linux x86-64 and Windows x86-64, December 2026: 33,777 commands pass in each mode and 19 fail.
With inlining, the result on Linux x86-64 and Windows x86-64 is the same in each mode, `--no-inline` too; arm64 was run
again natively under qemu-user (33,777 and 19). The 19 use features from the
"Not there" list (binary forms of multiple memories, 64-bit memories, typed references and `v128`).

`tests/fuzz/wasmfuzz.js` makes random valid modules and runs each export natively, with explicit bounds, in the
interpreter and with no inlining. The four must give the same result or the same trap (it needs node):

```sh
node tests/fuzz/wasmfuzz.js build/wasm 200 SEED [OUTDIR]   # a module that disagrees stays in OUTDIR
```

`tests/regress.js` runs modules that showed a bug once, in each mode (it needs node):

```sh
node tests/regress.js build/wasm
```

`ctest` runs `tests/lifetime_test.cpp`, natively and in the interpreter: instances that keep each other through a table go
with the last handle, a table lets go of an instance when its last function leaves it, the host hears of each
externref a table or a global takes and gives back, and in whose name (`wasm::setExternRefHooks`), and of who refers to whom
(`wasm::setLifeHooks`), and more than 4,096 memories live at one time.

A host with a collector of its own gives it those references: a host function holds a value of the host's, and when
that value reaches a handle of the instance that imports the function, only the host's collector can tell that the two
keep nothing but each other. `lifeKey()` of a handle names what lives and dies as one with it (an instance with all it
defines, a host function, a table or a global of the host's); `LifeHooks::hold` and `drop` say when one of them begins
and ceases to refer to another (an import, a function in a table or a global), `gone` when one ends.

`WASM_DUMP_CODE=PREFIX` writes the machine code of each compiled function to `PREFIX.<index>.<offset>.bin`.

## Known limits

- A host function that holds a handle to an instance that imports it keeps both: the library does not see into the
  host's function. (Instances that keep each other through tables, globals and imports are freed together.)
- A reference that only running code holds is not counted: the instance of a function that a table let go of goes at
  the next call into WebAssembly on that thread, and a bare funcref the host took from a table is good until then.
- One thread runs the code of an instance at a time. A `Module` can go to more than one thread.
- The code of one module is at most 120 MiB.
