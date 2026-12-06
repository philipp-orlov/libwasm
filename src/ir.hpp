// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// The graph a function is compiled through: basic blocks of nodes in SSA form. The builder (build.cpp) makes it from
// the bytes, the passes (opt.cpp) tidy it, the allocator (regalloc.cpp) gives every value a place and a back end writes
// code from it: the interpreter's (interp.cpp) or a machine's (arm64/).
#pragma once

#include <cstdint>
#include <vector>

#include "module.hpp"
#include "opcodes.hpp"

namespace wasm {
namespace detail {

/// A node's operation. Where WebAssembly has an instruction for it, the number is that instruction's opcode: the
/// numeric instructions (opcodes.hpp), the loads and stores, the constants and the ones named here.
enum Op : std::uint16_t
{
    OpUnreachable = 0x00,
    OpNop = 0x01,       ///< a node that was removed
    OpBrTable = 0x0E,   ///< a: index; aux, d: the target blocks in `extra`, the default last
    OpReturn = 0x0F,    ///< variadic: the results
    OpCall = 0x10,      ///< imm: function index; variadic: the arguments
    OpCallIndirect = 0x11,  ///< a: table index value; imm: type index | table << 32; variadic: the arguments
    OpSelect = 0x1B,    ///< a, b: the values; c: the condition (fused: c, d the compared values, aux the comparison)
    OpGlobalGet = 0x23, ///< imm: global index
    OpGlobalSet = 0x24, ///< a: value; imm: global index
    OpTableGet = 0x25,  ///< a: index; imm: table
    OpTableSet = 0x26,  ///< a: index; b: value; imm: table
    OpLoadFirst = 0x28, ///< loads: a: address; imm: offset
    OpLoadLast = 0x35,
    OpStoreFirst = 0x36,  ///< stores: a: address; b: value; imm: offset
    OpStoreLast = 0x3E,
    OpMemorySize = 0x3F,
    OpMemoryGrow = 0x40,  ///< a: pages
    OpConstI32 = 0x41,    ///< imm: the bits
    OpConstI64 = 0x42,
    OpConstF32 = 0x43,
    OpConstF64 = 0x44,
    // 0x45 .. 0xCC: WASM_NUMERIC_OPS
    OpRefNull = 0xD0,
    OpRefIsNull = 0xD1,   ///< a: reference
    OpRefFunc = 0xD2,     ///< imm: function index

    OpParam = 0x100,      ///< imm: which parameter
    OpPhi,                ///< variadic (one input for each predecessor of its block); imm: capacity | block << 32
    OpJump,               ///< imm: the target block
    OpBranch,             ///< a: condition (fused: a, b the compared values; extra[aux+2] the comparison); extra[aux],
                          ///< extra[aux+1]: the blocks for true and false
    OpResult,             ///< a: a call; imm: which of its results (from 1; the call node is result 0)
    OpMemoryInit = 0x110, ///< a, b, c: destination, source, count; imm: segment
    OpDataDrop,           ///< imm: segment
    OpMemoryCopy,         ///< a, b, c: destination, source, count
    OpMemoryFill,         ///< a, b, c: destination, value, count
    OpTableInit,          ///< a, b, c; imm: segment | table << 32
    OpElemDrop,           ///< imm: segment
    OpTableCopy,          ///< a, b, c; imm: destination table | source table << 32
    OpTableGrow,          ///< a: initial value; b: delta; imm: table
    OpTableSize,          ///< imm: table
    OpTableFill,          ///< a, b, c: index, value, count; imm: table
    OpGlobalSetRef,       ///< a: value; imm: global index (a global that holds a reference: the store is counted)
};

#define WASM_OP_ENUM(name, a, b, r) Op##name,
enum NumericOp : std::uint16_t
{
    OpNumericBefore = kFirstNumericOp - 1,
    WASM_NUMERIC_OPS(WASM_OP_ENUM)
};
#undef WASM_OP_ENUM

enum NodeFlags : std::uint8_t
{
    kVariadic = 1,  ///< operands are extra[aux .. aux + d)
    kImm = 2,       ///< the second operand is `imm`, not `b` (set by a back end's lowering)
    kRemat = 4,     ///< a constant that gets no place of its own: each use makes it again
    kFused = 8,     ///< a branch or select that does the comparison itself
    kDead = 16,
    kAbsolute = 32, ///< a load or store with no address operand: `imm` is the whole address
    kShifted = 64,  ///< the second operand is shifted left by `imm` (set by a back end's lowering)
};

struct Node
{
    std::uint16_t op = OpNop;
    std::uint8_t type = 0;  ///< a ValType number, or 0 for no value
    std::uint8_t flags = 0;
    std::uint32_t a = 0, b = 0, c = 0, d = 0;  ///< operands: node numbers, 0 for none
    std::uint32_t aux = 0;
    std::uint64_t imm = 0;
};
static_assert(sizeof(Node) == 32, "a node is 32 bytes");

struct Block
{
    std::uint32_t first = 0, end = 0;  ///< its nodes: [first, end), phi nodes among them not counted (they are others')
    std::vector<std::uint32_t> phis;
    std::vector<std::uint32_t> preds;
    std::int32_t loop = -1;            ///< the innermost loop it is in
    bool isLoopHeader = false;
    bool placed = false;               ///< it is in the layout
};

struct Loop
{
    std::uint32_t header = 0;
    std::int32_t parent = -1;
    std::uint32_t depth = 1;
    std::uint32_t firstLayout = 0, lastLayout = 0;  ///< the blocks of the loop: layout[firstLayout .. lastLayout]
};

struct Graph
{
    const ModuleData* module = nullptr;
    std::uint32_t funcIndex = 0;
    const FuncType* sig = nullptr;
    std::vector<Node> nodes;
    std::vector<std::uint32_t> extra;
    std::vector<Block> blocks;
    std::vector<Loop> loops;
    std::vector<std::uint32_t> layout;  ///< the blocks in the order code is written
    std::vector<std::uint32_t> uses;    ///< how many operands name each node (computeUses)
    bool hasCalls = false;

    Node& operator[](std::uint32_t i) { return nodes[i]; }
    const Node& operator[](std::uint32_t i) const { return nodes[i]; }

    /// Calls `f(operand)` for every value the node reads.
    template <class F>
    void forOperands(const Node& n, F&& f) const
    {
        if (n.a)
            f(n.a);
        if (n.b)
            f(n.b);
        if (n.c)
            f(n.c);
        if (n.flags & kVariadic) {
            for (std::uint32_t i = 0; i < n.d; ++i)
                f(extra[n.aux + i]);
        } else if (n.d && n.op != OpBrTable) {  // a br_table's d is its count of targets
            f(n.d);
        }
    }
    /// The same with a reference to each operand, to rewrite it.
    template <class F>
    void forOperandRefs(Node& n, F&& f)
    {
        if (n.a)
            f(n.a);
        if (n.b)
            f(n.b);
        if (n.c)
            f(n.c);
        if (n.flags & kVariadic) {
            for (std::uint32_t i = 0; i < n.d; ++i)
                f(extra[n.aux + i]);
        } else if (n.d && n.op != OpBrTable) {
            f(n.d);
        }
    }
};

inline bool isConstOp(std::uint16_t op) noexcept { return (op >= OpConstI32 && op <= OpConstF64) || op == OpRefNull; }
inline bool isLoadOp(std::uint16_t op) noexcept { return op >= OpLoadFirst && op <= OpLoadLast; }
inline bool isStoreOp(std::uint16_t op) noexcept { return op >= OpStoreFirst && op <= OpStoreLast; }
inline bool isTerminator(std::uint16_t op) noexcept
{
    return op == OpJump || op == OpBranch || op == OpBrTable || op == OpReturn || op == OpUnreachable;
}
inline bool isIntCompare(std::uint16_t op) noexcept
{
    return (op >= OpI32Eq && op <= OpI32GeU) || (op >= OpI64Eq && op <= OpI64GeU);
}
inline bool isFloatCompare(std::uint16_t op) noexcept { return op >= OpF32Eq && op <= OpF64Ge; }
inline bool isFloatType(std::uint8_t t) noexcept { return t == 0x7D || t == 0x7C; }
/// Whether a node with no use may be dropped: it has no effect and cannot trap.
bool isPure(const Node& n) noexcept;

/// Makes the graph of defined function `index` from its (valid) bytes.
void buildGraph(const ModuleData& m, std::uint32_t index, Graph& g);
/// Drops the nodes nothing needs and counts the uses of the rest.
void cleanGraph(Graph& g);
/// The graph as text, for a person.
std::string dumpGraph(const Graph& g);

/// Past the immediates of the instruction `op` (valid bytes).
const std::uint8_t* skipImmediates(std::uint8_t op, const std::uint8_t* p) noexcept;

}  // namespace detail
}  // namespace wasm
