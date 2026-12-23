// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// Native code for x86-64: the lowering that picks immediates and fuses comparisons, the emitter that writes a
// function's code from its graph and the places the allocator gave, and the stubs at the edges of compiled code (entry
// from C++, calls of host functions, compiling at the first call, traps).
//
// Registers. rdi, rsi, r8-r10 and xmm0-xmm13 hold values and are not kept by a call; rbx, rbp, r12 and r13 are kept
// (a function saves the ones it uses). r14 is the instance and r15 the base of its memory, for all of a function. rax,
// rcx, rdx, r11, xmm14 and xmm15 are the emitter's own within one node (division takes rax and rdx, a shift count is
// cl). Arguments go in rdi, rsi, r8, r9, r10 and xmm0-xmm7, the rest on the stack; results the same way. Between
// WebAssembly functions the convention is this library's own; a call of the runtime's C++ functions is System V's.
//
// An i32 in a general register has its upper 32 bits clear: every instruction that makes one is a 32-bit one, which
// clears them, so that a 64-bit move, a spill and an address need no extension.
#include "runtime.hpp"

#if defined(__x86_64__) && WASM_ENABLE_JIT

#include <algorithm>
#include <atomic>
#include <cpuid.h>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>

#include "ir.hpp"
#include "regalloc.hpp"
#include "x64/asm.hpp"

namespace wasm {
namespace detail {

using namespace x64;

static_assert(offsetof(InstanceHead, memBase) == kInstMemBase && offsetof(InstanceHead, memSize) == kInstMemSize &&
              offsetof(InstanceHead, stackLimit) == kInstStackLimit && offsetof(InstanceHead, table0) == kInstTable0 &&
              offsetof(InstanceHead, tables) == kInstTables && offsetof(InstanceHead, funcs) == kInstFuncs &&
              offsetof(InstanceHead, globalPtrs) == kInstGlobalPtrs, "native code reads these offsets");
static_assert(offsetof(FuncRef, entry) == kRefEntry && offsetof(FuncRef, instance) == kRefInstance &&
              offsetof(FuncRef, typeId) == kRefTypeId, "native code reads these offsets");
static_assert(offsetof(TableData, elems) == kTableElems && offsetof(TableData, size) == kTableSize, "native code reads these offsets");
static_assert(kStubBytes == 16, "an x86-64 stub is 16 bytes");

namespace {

constexpr int kInst = R14, kMem = R15, kS0 = RAX, kS1 = RCX, kS2 = RDX, kTmp = R11, kFS0 = 15, kFS1 = 14;
constexpr int kGpArgs[5] = {RDI, RSI, R8, R9, R10};
constexpr std::uint32_t kNumGpArgs = 5, kNumFpArgs = 8;
constexpr std::uint64_t kGpCallerSaved = (1u << RDI) | (1u << RSI) | (1u << R8) | (1u << R9) | (1u << R10);
constexpr std::uint64_t kGpCalleeSaved = (1u << RBX) | (1u << RBP) | (1u << R12) | (1u << R13);
constexpr std::uint64_t kFpCallerSaved = 0x3FFF;  // xmm0-xmm13
constexpr std::uint64_t kFpCalleeSaved = 0;
constexpr int kSysvArgs[6] = {RDI, RSI, RDX, RCX, R8, R9};
constexpr std::uint8_t kI32 = 0x7F, kI64 = 0x7E, kF32 = 0x7D, kF64 = 0x7C;

inline bool is64(std::uint8_t type) noexcept { return type != kI32 && type != kF32; }

// ------------------------------------------------------------- the processor ---

struct Cpu
{
    bool sse41 = false, popcnt = false, lzcnt = false, bmi1 = false;
};
const Cpu& cpu()
{
    static const Cpu c = [] {
        Cpu r;
        unsigned a, b, cx, d;
        if (__get_cpuid(1, &a, &b, &cx, &d)) {
            r.sse41 = (cx >> 19) & 1;
            r.popcnt = (cx >> 23) & 1;
        }
        if (__get_cpuid(0x80000001u, &a, &b, &cx, &d))
            r.lzcnt = (cx >> 5) & 1;
        if (__get_cpuid_count(7, 0, &a, &b, &cx, &d))
            r.bmi1 = (b >> 3) & 1;
        return r;
    }();
    return c;
}

// --------------------------------------------------------------- the ABI ---

struct ArgLoc
{
    bool fp = false;
    bool stack = false;
    std::uint32_t index = 0;  ///< the argument register's place in its list, or the stack slot
};

/// Where each value of `types` travels; returns how many go on the stack.
std::uint32_t assignLocs(const std::vector<ValType>& types, std::vector<ArgLoc>& out)
{
    std::uint32_t gp = 0, fp = 0, stack = 0;
    out.clear();
    for (ValType t : types) {
        ArgLoc l;
        l.fp = isFloatType(std::uint8_t(t));
        std::uint32_t& next = l.fp ? fp : gp;
        if (next < (l.fp ? kNumFpArgs : kNumGpArgs)) {
            l.index = next++;
        } else {
            l.stack = true;
            l.index = stack++;
        }
        out.push_back(l);
    }
    return stack;
}
/// The register of a register location.
inline int regOf(const ArgLoc& l) noexcept { return l.fp ? int(l.index) : kGpArgs[l.index]; }

// --------------------------------------------------------------- lowering ---

void lower(Graph& g)
{
    // An operand that went into its user: the node it was may have no use left.
    const auto drop = [&g](std::uint32_t id) {
        if (g.uses[id] && --g.uses[id] == 0)
            g.nodes[id].flags |= kDead;
    };
    for (std::uint32_t id : g.layout) {
        const Block& b = g.blocks[id];
        for (std::uint32_t i = b.first; i < b.end; ++i) {
            Node& n = g.nodes[i];
            if (n.op == OpPhi || n.op == OpNop || (n.flags & kDead))
                continue;
            const std::uint16_t op = n.op;
            if (isConstOp(op)) {
                if (op == OpConstI32 || op == OpRefNull)
                    n.flags |= kRemat;
                else if (op == OpConstI64 && (n.imm <= 0xFFFFFFFFu || fitsI32(std::int64_t(n.imm))))
                    n.flags |= kRemat;
                else if ((op == OpConstF32 || op == OpConstF64) && n.imm == 0)
                    n.flags |= kRemat;
                continue;
            }
            if (isLoadOp(op) || isStoreOp(op)) {
                const Node& a = g.nodes[n.a];
                if (a.op == OpConstI32) {
                    n.imm += std::uint32_t(a.imm);
                    drop(n.a);
                    n.a = 0;
                    n.flags |= kAbsolute;
                }
                continue;
            }
            if (op == OpBranch || op == OpSelect) {
                const std::uint32_t condId = op == OpBranch ? n.a : n.c;
                const Node& c = g.nodes[condId];
                const bool comparison = isIntCompare(c.op) || isFloatCompare(c.op) || c.op == OpI32Eqz || c.op == OpI64Eqz;
                if (comparison && g.uses[condId] == 1) {
                    n.flags |= kFused | (c.flags & kImm);
                    if (op == OpBranch) {
                        n.a = c.a;
                        n.b = c.b;
                        g.extra[n.aux + 2] = c.op;
                    } else {
                        n.c = c.a;
                        n.d = c.b;
                        n.aux = c.op;
                    }
                    n.imm = c.imm;
                    g.nodes[condId].flags |= kDead;
                }
                continue;
            }
            if (op < kFirstNumericOp || op >= kNumericOpEnd || !n.b)
                continue;
            // A binary numeric node: a constant second operand may go into the instruction.
            const bool wide = op >= OpI64Clz && op <= OpI64Rotr;
            const bool narrow = op >= OpI32Clz && op <= OpI32Rotr;
            const bool cmp = isIntCompare(op);
            if (!wide && !narrow && !cmp)
                continue;
            const std::uint16_t base = wide ? std::uint16_t(OpI64Add) : std::uint16_t(OpI32Add);
            const std::uint16_t rel = cmp ? 0xFFFF : std::uint16_t(op - base);  // 0 add 1 sub 2 mul 3 div_s 4 div_u 5 rem_s 6 rem_u 7 and 8 or 9 xor 10 shl 11 shr_s 12 shr_u 13 rotl 14 rotr
            const bool commutes = (cmp && (op == OpI32Eq || op == OpI32Ne || op == OpI64Eq || op == OpI64Ne)) ||
                                  (!cmp && (rel == 0 || rel == 2 || rel == 7 || rel == 8 || rel == 9));
            if (commutes && (g.nodes[n.a].op == OpConstI32 || g.nodes[n.a].op == OpConstI64) &&
                g.nodes[n.b].op != OpConstI32 && g.nodes[n.b].op != OpConstI64)
                std::swap(n.a, n.b);
            const Node& kb = g.nodes[n.b];
            if (kb.op != OpConstI32 && kb.op != OpConstI64)
                continue;
            const bool k64 = kb.op == OpConstI64;
            const std::uint64_t bits = k64 ? kb.imm : std::uint64_t(std::uint32_t(kb.imm));
            const std::int64_t sv = k64 ? std::int64_t(kb.imm) : std::int64_t(std::int32_t(std::uint32_t(kb.imm)));
            const bool cmp64 = cmp && op >= OpI64Eq;
            bool fold = false;
            if (cmp) {
                fold = !cmp64 || fitsI32(sv);
            } else {
                switch (rel) {
                    case 0: case 7: case 8: case 9: fold = !wide || fitsI32(sv); break;
                    case 1: fold = !wide || (fitsI32(sv) && sv != INT32_MIN); break;
                    case 2:
                        if (bits && (bits & (bits - 1)) == 0) {
                            n.op = std::uint16_t(base + 10);  // a shift
                            drop(n.b);
                            n.b = 0;
                            n.flags |= kImm;
                            n.imm = std::uint64_t(__builtin_ctzll(bits));
                        } else {
                            fold = !wide || fitsI32(sv);
                        }
                        break;
                    case 10: case 11: case 12: case 13: case 14: fold = true; break;
                    default: break;
                }
            }
            if (fold) {
                drop(n.b);
                n.b = 0;
                n.flags |= kImm;
                n.imm = std::uint64_t(sv);
            }
        }
    }
}

bool isCallNode(const Graph&, const Node& n)
{
    switch (n.op) {
        case OpCall: case OpCallIndirect: case OpMemoryGrow: case OpTableGet: case OpTableSet: case OpMemoryInit: case OpDataDrop:
        case OpGlobalSetRef:
        case OpMemoryCopy: case OpMemoryFill: case OpTableInit: case OpElemDrop: case OpTableCopy: case OpTableGrow:
        case OpTableFill:
            return true;
        default: return false;
    }
}

// ---------------------------------------------------------------- emitter ---

// A place in a move: a general register, a float register, a frame slot, an incoming stack value or an outgoing one.
constexpr std::int64_t kLocFp = 64, kLocSlot = 1000, kLocIn = 10000000, kLocOut = 20000000;

/// A condition, with the two that a float comparison needs on top of the plain ones.
struct CC
{
    Cond c = E;
    std::uint8_t kind = 0;  ///< 0 plain; 1 equal and ordered (ZF and not PF); 2 not equal or unordered (not ZF or PF)
};
inline CC invert(CC c) noexcept
{
    if (c.kind)
        return CC{c.c, std::uint8_t(3 - c.kind)};
    return CC{invert(c.c), 0};
}

struct MemAccess
{
    std::uint8_t size;  ///< 0 byte .. 3 qword
    bool sign;
    bool wide;          ///< the result is 64 bits (a sign extension goes that far)
    bool fp;
};
const MemAccess kLoads[14] = {
    {2, false, false, false}, {3, false, true, false}, {2, false, false, true}, {3, false, true, true},
    {0, true, false, false}, {0, false, false, false}, {1, true, false, false}, {1, false, false, false},
    {0, true, true, false}, {0, false, false, false}, {1, true, true, false}, {1, false, false, false},
    {2, true, true, false}, {2, false, false, false},
};
const MemAccess kStores[9] = {
    {2, false, false, false}, {3, false, true, false}, {2, false, false, true}, {3, false, true, true},
    {0, false, false, false}, {1, false, false, false}, {0, false, false, false}, {1, false, false, false}, {2, false, false, false},
};

const Cond kIntConds[10] = {E, NE, L, B, G, A, LE, BE, GE, AE};

[[noreturn]] WASM_JIT_ABI void rtRaise(int code) { jitRaise(code); }
WASM_JIT_ABI void* rtCompile(InstanceData* inst, std::uint32_t index);
WASM_JIT_ABI void rtCallHost(InstanceData* host, Val* slots);

// Windows commits a thread's stack a page at a time, when the guard page below the committed part is touched. A frame
// larger than a page touches its pages from the top before it uses them. (Linux and macOS map the stack as it is
// reached.)
#if defined(_WIN32)
constexpr bool kProbeStack = true;
#else
constexpr bool kProbeStack = false;
#endif
constexpr std::uint32_t kPage = 4096;

/// Touches each page of the `bytes` below the stack pointer, from the top. (Reads only; changes the flags.)
void probeStack(Asm& as, std::uint32_t bytes)
{
    if (!kProbeStack)
        return;
    for (std::uint32_t at = kPage; at <= bytes; at += kPage)
        as.aluMem(Asm::Cmp, false, kTmp, Mem(RSP, -std::int32_t(at)));
}

struct Emitter
{
    Graph& g;
    const Allocation& al;
    const ModuleData& m;
    CodeData& code;
    Asm as;
    bool guard;
    std::vector<Label> labels;            ///< by block
    std::vector<std::uint8_t> trivial;    ///< by block: only a jump, with no moves
    Label traps[std::size_t(Trap::Count)];
    bool trapUsed[std::size_t(Trap::Count)] = {};
    std::vector<std::function<void()>> deferred;
    Label epilogue;
    bool epilogueUsed = false;
    std::uint32_t outSlots = 0;
    bool calls = false;
    // The frame, from the stack pointer up: outgoing arguments, the instance (when a call may leave it), the saved
    // registers, the slots; the return address above it.
    std::uint32_t frameSize = 0, slotBase = 0, csBase = 0, savedInst = 0;
    bool crossCalls = false;
    std::vector<int> savedGp;

    Emitter(Graph& graph, const Allocation& allocation, const ModuleData& module, CodeData& codeData)
        : g(graph), al(allocation), m(module), code(codeData), guard(guardedMemory()) {}

    // -------------------------------------------------------- branches ---

    void jmp(Label& l) { as.jmp(l); }
    void jmp(CC c, Label& l)
    {
        if (c.kind == 0) {
            as.jcc(c.c, l);
        } else if (c.kind == 1) {
            const std::uint32_t over = as.jccShort(P);
            as.jcc(E, l);
            as.bindShort(over);
        } else {
            as.jcc(P, l);
            as.jcc(NE, l);
        }
    }
    void jmp(Cond c, Label& l) { as.jcc(c, l); }

    // ---------------------------------------------------------- places ---

    std::int64_t locOf(std::uint32_t v) const
    {
        const std::int32_t p = al.place[v];
        if (p >= 0)
            return isFloatType(g.nodes[v].type) ? kLocFp + p : p;
        return kLocSlot + slotOf(p);
    }
    Label& trap(Trap t)
    {
        trapUsed[std::size_t(t)] = true;
        return traps[std::size_t(t)];
    }
    std::uint32_t slotOffset(std::uint32_t slot) const { return slotBase + slot * 8; }
    Mem slotMem(std::uint32_t slot) const { return Mem(RSP, std::int32_t(slotOffset(slot))); }
    /// The frame address of a memory place.
    Mem memAt(std::int64_t loc) const
    {
        if (loc >= kLocOut)
            return Mem(RSP, std::int32_t(loc - kLocOut) * 8);
        if (loc >= kLocIn)
            return Mem(RSP, std::int32_t(frameSize + 8 + std::uint32_t(loc - kLocIn) * 8));
        return slotMem(std::uint32_t(loc - kLocSlot));
    }

    void move(std::int64_t to, std::int64_t from)
    {
        const bool toMem = to >= kLocSlot, fromMem = from >= kLocSlot;
        if (!toMem && !fromMem) {
            const bool toFp = to >= kLocFp, fromFp = from >= kLocFp;
            if (toFp && fromFp)
                as.movaps(int(to - kLocFp), int(from - kLocFp));
            else if (!toFp && !fromFp)
                as.mov(true, int(to), int(from));
            else if (toFp)
                as.movToFp(true, int(to - kLocFp), int(from));
            else
                as.movFromFp(true, int(to), int(from - kLocFp));
        } else if (!toMem) {
            if (to >= kLocFp)
                as.fload(true, int(to - kLocFp), memAt(from));
            else
                as.ldr(int(to), memAt(from));
        } else if (!fromMem) {
            if (from >= kLocFp)
                as.fstore(true, int(from - kLocFp), memAt(to));
            else
                as.str(int(from), memAt(to));
        } else {
            as.ldr(kTmp, memAt(from));
            as.str(kTmp, memAt(to));
        }
    }

    struct Moves
    {
        ParallelMove pm;
        std::vector<std::pair<std::int64_t, std::uint32_t>> consts;  ///< place, constant node
    };
    void addMove(Moves& mv, std::int64_t to, std::uint32_t v)
    {
        if (g.nodes[v].flags & kRemat)
            mv.consts.emplace_back(to, v);
        else
            mv.pm.add(to, locOf(v));
    }
    void runMoves(Moves& mv)
    {
        mv.pm.resolve([](std::int64_t from) { return from >= kLocFp && from < kLocSlot ? kLocFp + kFS1 : std::int64_t(kS0); },
                      [&](std::int64_t to, std::int64_t from) { move(to, from); });
        for (auto& c : mv.consts) {
            const Node& n = g.nodes[c.second];
            const bool fp = isFloatType(n.type);
            if (c.first >= kLocSlot) {
                as.movImm(is64(n.type) && !fp, kTmp, fp ? 0 : n.imm);
                as.str(kTmp, memAt(c.first));
            } else if (c.first >= kLocFp) {
                as.xorps(int(c.first - kLocFp), int(c.first - kLocFp));
            } else {
                as.movImm(is64(n.type), int(c.first), n.imm);
            }
        }
        mv.consts.clear();
    }

    /// The register that holds `v`: its own, or `scratch` after loading it.
    int useGp(std::uint32_t v, int scratch)
    {
        const Node& n = g.nodes[v];
        if (n.flags & kRemat) {
            as.movImm(is64(n.type), scratch, n.imm);
            return scratch;
        }
        const std::int32_t p = al.place[v];
        if (p >= 0)
            return p;
        as.ldr(scratch, slotMem(slotOf(p)));
        return scratch;
    }
    int useFp(std::uint32_t v, int scratch)
    {
        const Node& n = g.nodes[v];
        if (n.flags & kRemat) {
            as.xorps(scratch, scratch);
            return scratch;
        }
        const std::int32_t p = al.place[v];
        if (p >= 0)
            return p;
        as.fload(true, scratch, slotMem(slotOf(p)));
        return scratch;
    }
    /// The register to compute `id` into; `doneGp` then puts it in its slot when it has one.
    int defGp(std::uint32_t id, int scratch = kS0) const { return al.place[id] >= 0 ? al.place[id] : scratch; }
    int defFp(std::uint32_t id, int scratch = kFS0) const { return al.place[id] >= 0 ? al.place[id] : scratch; }
    void doneGp(std::uint32_t id, int reg)
    {
        if (isSlot(al.place[id]))
            as.str(reg, slotMem(slotOf(al.place[id])));
    }
    void doneFp(std::uint32_t id, int reg)
    {
        if (isSlot(al.place[id]))
            as.fstore(true, reg, slotMem(slotOf(al.place[id])));
    }
    bool wanted(std::uint32_t id) const { return al.place[id] != kNoPlace; }

    // ----------------------------------------------------------- blocks ---

    bool movesNeeded(std::uint32_t from, std::uint32_t to) const
    {
        const Block& tb = g.blocks[to];
        if (tb.phis.empty())
            return false;
        std::uint32_t k = 0;
        while (tb.preds[k] != from)
            ++k;
        for (std::uint32_t phi : tb.phis) {
            if (!wanted(phi))
                continue;
            const std::uint32_t in = g.extra[g.nodes[phi].aux + k];
            if ((g.nodes[in].flags & kRemat) || locOf(in) != locOf(phi))
                return true;
        }
        return false;
    }
    void edgeMoves(std::uint32_t from, std::uint32_t to)
    {
        const Block& tb = g.blocks[to];
        if (tb.phis.empty())
            return;
        std::uint32_t k = 0;
        while (tb.preds[k] != from)
            ++k;
        Moves mv;
        for (std::uint32_t phi : tb.phis)
            if (wanted(phi))
                addMove(mv, locOf(phi), g.extra[g.nodes[phi].aux + k]);
        runMoves(mv);
    }
    const Node* firstNode(const Block& b) const
    {
        for (std::uint32_t i = b.first; i < b.end; ++i) {
            const Node& n = g.nodes[i];
            if (n.op != OpPhi && n.op != OpNop && !(n.flags & kDead))
                return &n;
        }
        return nullptr;
    }
    /// Where a branch to `block` really goes: past blocks that only jump on.
    std::uint32_t target(std::uint32_t block) const
    {
        for (int hops = 0; hops < 64 && trivial[block]; ++hops)
            block = std::uint32_t(firstNode(g.blocks[block])->imm);
        return block;
    }

    // ----------------------------------------------------------- memory ---

    /// The address of the access of `n` (its operand loaded with `scratch` when it is not in a register). Checks the
    /// bounds when memory is not guarded.
    Mem address(const Node& n, std::uint32_t bytes, int scratch)
    {
        if (!guard) {
            // The end of the access against the size, then the access back from the end.
            const std::uint64_t add = n.imm + bytes;
            if (n.flags & kAbsolute) {
                as.movImm(true, kTmp, add);
            } else {
                const int ra = useGp(n.a, scratch);
                if (fitsI32(std::int64_t(add))) {
                    as.lea(true, kTmp, Mem(ra, std::int32_t(add)));
                } else {
                    as.movImm(true, kTmp, add);
                    as.alu(Asm::Add, true, kTmp, ra);
                }
            }
            as.aluMem(Asm::Cmp, true, kTmp, Mem(kInst, kInstMemSize));
            jmp(A, trap(Trap::MemoryOutOfBounds));
            return Mem(kMem, kTmp, 0, -std::int32_t(bytes));
        }
        if (n.flags & kAbsolute) {
            if (n.imm <= std::uint64_t(INT32_MAX))
                return Mem(kMem, std::int32_t(n.imm));
            as.movImm(true, kTmp, n.imm);
            return Mem(kMem, kTmp, 0, 0);
        }
        const int ra = useGp(n.a, scratch);
        if (n.imm <= std::uint64_t(INT32_MAX))
            return Mem(kMem, ra, 0, std::int32_t(n.imm));
        as.movImm(true, kTmp, n.imm);
        as.alu(Asm::Add, true, kTmp, ra);
        return Mem(kMem, kTmp, 0, 0);
    }

    // ------------------------------------------------------ comparisons ---

    /// Sets the flags for the comparison `op` of `a` with `b` (or `imm`), and says which condition means true.
    CC compare(std::uint16_t op, std::uint32_t a, std::uint32_t b, bool hasImm, std::uint64_t imm)
    {
        if (op == OpI32Eqz || op == OpI64Eqz) {
            const int r = useGp(a, kS0);
            as.test(op == OpI64Eqz, r, r);
            return CC{E, 0};
        }
        if (isIntCompare(op)) {
            const bool wide = op >= OpI64Eq;
            const int ra = useGp(a, kS0);
            if (hasImm) {
                const std::int64_t v = std::int64_t(imm);
                if (v == 0 && (op == OpI32Eq || op == OpI32Ne || op == OpI64Eq || op == OpI64Ne))
                    as.test(wide, ra, ra);
                else
                    as.aluImm(Asm::Cmp, wide, ra, std::int32_t(v));
            } else {
                as.alu(Asm::Cmp, wide, ra, useGp(b, kS1));
            }
            return CC{kIntConds[op - (wide ? OpI64Eq : OpI32Eq)], 0};
        }
        const bool dbl = op >= OpF64Eq;
        const int va = useFp(a, kFS0);
        const int vb = useFp(b, kFS1);
        switch (op - (dbl ? OpF64Eq : OpF32Eq)) {
            case 0: as.ucomis(dbl, va, vb); return CC{E, 1};
            case 1: as.ucomis(dbl, va, vb); return CC{E, 2};
            case 2: as.ucomis(dbl, vb, va); return CC{A, 0};   // lt
            case 3: as.ucomis(dbl, va, vb); return CC{A, 0};   // gt
            case 4: as.ucomis(dbl, vb, va); return CC{AE, 0};  // le
            default: as.ucomis(dbl, va, vb); return CC{AE, 0}; // ge
        }
    }
    /// 1 or 0 into `rd` (a 32-bit value) for the flags and `c`.
    void setFlag(CC c, int rd)
    {
        if (c.kind == 0) {
            as.setcc(c.c, rd);
        } else if (c.kind == 1) {
            as.setcc(E, rd);
            as.setcc(NP, kTmp);
            as.alu8(Asm::And, rd, kTmp);
        } else {
            as.setcc(NE, rd);
            as.setcc(P, kTmp);
            as.alu8(Asm::Or, rd, kTmp);
        }
        as.movzx8(rd, rd);
    }

    // ------------------------------------------------------------ calls ---

    struct HelperArg
    {
        enum Kind { Inst, Value, Imm } kind;
        std::uint64_t v;
    };
    /// A call of a C++ function of the runtime; `result` (a node, or 0) receives what it returns.
    void helper(const void* fn, std::initializer_list<HelperArg> args, std::uint32_t result)
    {
        Moves mv;
        std::vector<std::pair<int, std::uint64_t>> imms;
        int k = 0;
        for (const HelperArg& a : args) {
            const int reg = kSysvArgs[k++];
            if (a.kind == HelperArg::Inst)
                mv.pm.add(reg, kInst);
            else if (a.kind == HelperArg::Value)
                addMove(mv, reg, std::uint32_t(a.v));
            else
                imms.emplace_back(reg, a.v);
        }
        runMoves(mv);
        for (auto& i : imms)
            as.movImm(true, i.first, i.second);
        as.movImm(true, kS0, std::uint64_t(reinterpret_cast<std::uintptr_t>(fn)));
        as.callReg(kS0);
        if (result && wanted(result)) {
            const int rd = defGp(result, kS1);
            as.mov(is64(g.nodes[result].type), rd, RAX);  // a 32-bit result: the high half is not defined by the C++ side
            doneGp(result, rd);
        }
    }

    /// Calls the function whose FuncRef is in rax, which may run in another instance.
    void crossCall(bool mayBeSame)
    {
        as.ldr(kS1, Mem(kS0, kRefInstance));
        as.ldr(kS0, Mem(kS0, kRefEntry));
        if (mayBeSame) {
            auto slow = std::make_shared<Label>();
            auto back = std::make_shared<Label>();
            as.alu(Asm::Cmp, true, kS1, kInst);
            jmp(NE, *slow);
            as.callReg(kS0);
            as.bind(*back);
            deferred.push_back([this, slow, back] {
                as.bind(*slow);
                switchAndCall();
                jmp(*back);
            });
        } else {
            switchAndCall();
        }
    }
    void switchAndCall()
    {
        as.str(kInst, Mem(RSP, std::int32_t(savedInst)));
        as.ldr(kTmp, Mem(kInst, kInstStackLimit));
        as.str(kTmp, Mem(kS1, kInstStackLimit));
        as.mov(true, kInst, kS1);
        as.ldr(kMem, Mem(kInst, kInstMemBase));
        as.callReg(kS0);
        as.ldr(kInst, Mem(RSP, std::int32_t(savedInst)));
        as.ldr(kMem, Mem(kInst, kInstMemBase));
    }

    std::int64_t argLoc(const ArgLoc& l, std::int64_t stackBase) const
    {
        return l.stack ? stackBase + l.index : l.fp ? kLocFp + l.index : std::int64_t(kGpArgs[l.index]);
    }

    void call(std::uint32_t id, const Node& n)
    {
        const bool indirect = n.op == OpCallIndirect;
        const std::uint32_t typeIndex = indirect ? std::uint32_t(n.imm) : m.funcTypes[std::uint32_t(n.imm)];
        const FuncType& t = m.types[typeIndex];
        std::vector<ArgLoc> locs;
        assignLocs(t.params, locs);
        Moves mv;
        for (std::uint32_t i = 0; i < n.d; ++i)
            addMove(mv, argLoc(locs[i], kLocOut), g.extra[n.aux + i]);
        if (indirect)
            addMove(mv, kS1, n.a);
        runMoves(mv);

        if (indirect) {
            const std::uint32_t table = std::uint32_t(n.imm >> 32);
            if (table == 0) {
                as.ldr(kS0, Mem(kInst, kInstTable0));
            } else {
                as.ldr(kS0, Mem(kInst, kInstTables));
                as.ldr(kS0, Mem(kS0, std::int32_t(table * 8)));
            }
            as.aluMem(Asm::Cmp, false, kS1, Mem(kS0, kTableSize));
            jmp(AE, trap(Trap::TableOutOfBounds));
            as.ldr(kS0, Mem(kS0, kTableElems));
            as.ldr(kS0, Mem(kS0, kS1, 3, 0));
            as.test(true, kS0, kS0);
            jmp(E, trap(Trap::UninitializedElement));
            as.movImm(false, kTmp, m.typeIds[typeIndex]);
            as.aluMem(Asm::Cmp, false, kTmp, Mem(kS0, kRefTypeId));
            jmp(NE, trap(Trap::IndirectCallTypeMismatch));
            crossCall(true);
        } else {
            const std::uint32_t f = std::uint32_t(n.imm);
            if (f < m.numImportedFuncs) {
                as.ldr(kS0, Mem(kInst, kInstFuncs));
                if (std::uint64_t(f) * 8 <= std::uint64_t(INT32_MAX)) {
                    as.ldr(kS0, Mem(kS0, std::int32_t(f * 8)));
                } else {
                    as.movImm(true, kS1, f);
                    as.ldr(kS0, Mem(kS0, kS1, 3, 0));
                }
                crossCall(false);
            } else if (f == g.funcIndex) {
                Label self;
                self.at = 0;
                as.call(self);
            } else {
                const std::uint32_t defined = f - m.numImportedFuncs;
                as.callFar(code.entries[defined] ? code.entries[defined] : code.stub(defined));
            }
        }

        // The results, to the places of the call node and the Result nodes after it.
        if (t.results.empty())
            return;
        assignLocs(t.results, locs);
        Moves back;
        if (wanted(id))
            back.pm.add(locOf(id), argLoc(locs[0], kLocOut));
        for (std::uint32_t k = id + 1; k < g.nodes.size() && g.nodes[k].op == OpResult && g.nodes[k].a == id; ++k)
            if (wanted(k) && !(g.nodes[k].flags & kDead))
                back.pm.add(locOf(k), argLoc(locs[std::uint32_t(g.nodes[k].imm)], kLocOut));
        runMoves(back);
    }

    // ------------------------------------------------------------ nodes ---

    /// rd = ra op rb for a commutative two-operand instruction.
    template <class Op>
    void commutative(int rd, int ra, int rb, bool wide, Op&& op)
    {
        if (rd == ra) {
            op(rd, rb);
        } else if (rd == rb) {
            op(rd, ra);
        } else {
            as.mov(wide, rd, ra);
            op(rd, rb);
        }
    }

    void intBinary(std::uint32_t id, const Node& n, bool wide, unsigned rel)
    {
        const bool imm = n.flags & kImm;
        const std::int64_t v = std::int64_t(n.imm);
        const unsigned bits = wide ? 64 : 32;
        if (rel >= 3 && rel <= 6) {
            divide(id, n, wide, rel);
            return;
        }
        if (!imm && rel >= 10) {
            // A shift by a register: the count goes to cl first.
            const int rb = useGp(n.b, kS1);
            if (rb != kS1)
                as.mov(false, kS1, rb);
            const int ra = useGp(n.a, kS0);
            const int rd = defGp(id);
            as.mov(wide, rd, ra);
            static const Asm::Shift kinds[5] = {Asm::Shl, Asm::Sar, Asm::Shr, Asm::Rol, Asm::Ror};
            as.shiftCl(kinds[rel - 10], wide, rd);
            doneGp(id, rd);
            return;
        }
        const int ra = useGp(n.a, kS0);
        const int rd = defGp(id);
        switch (rel) {
            case 0: case 1: {
                if (imm) {
                    const std::int32_t k = std::int32_t(rel == 1 ? -v : v);
                    if (rd == ra) {
                        if (k != 0)
                            as.aluImm(Asm::Add, wide, rd, k);
                    } else {
                        as.lea(wide, rd, Mem(ra, k));
                    }
                } else {
                    const int rb = useGp(n.b, kS1);
                    if (rel == 0) {
                        if (rd == ra)
                            as.alu(Asm::Add, wide, rd, rb);
                        else if (rd == rb)
                            as.alu(Asm::Add, wide, rd, ra);
                        else
                            as.lea(wide, rd, Mem(ra, rb, 0, 0));
                    } else if (rd == ra) {
                        as.alu(Asm::Sub, wide, rd, rb);
                    } else if (rd == rb) {
                        as.neg(wide, rd);
                        as.alu(Asm::Add, wide, rd, ra);
                    } else {
                        as.mov(wide, rd, ra);
                        as.alu(Asm::Sub, wide, rd, rb);
                    }
                }
                break;
            }
            case 2:
                if (imm)
                    as.imulImm(wide, rd, ra, std::int32_t(v));
                else
                    commutative(rd, ra, useGp(n.b, kS1), wide, [&](int d, int s) { as.imul(wide, d, s); });
                break;
            case 7: case 8: case 9: {
                const Asm::Alu op = rel == 7 ? Asm::And : rel == 8 ? Asm::Or : Asm::Xor;
                if (imm) {
                    as.mov(wide, rd, ra);
                    as.aluImm(op, wide, rd, std::int32_t(v));
                } else {
                    commutative(rd, ra, useGp(n.b, kS1), wide, [&](int d, int s) { as.alu(op, wide, d, s); });
                }
                break;
            }
            default: {
                // A shift or rotation by a constant.
                static const Asm::Shift kinds[5] = {Asm::Shl, Asm::Sar, Asm::Shr, Asm::Rol, Asm::Ror};
                as.mov(wide, rd, ra);
                const unsigned count = unsigned(v) & (bits - 1);
                if (count)
                    as.shiftImm(kinds[rel - 10], wide, rd, count);
            }
        }
        doneGp(id, rd);
    }

    void divide(std::uint32_t id, const Node& n, bool wide, unsigned rel)
    {
        const Node& kb = g.nodes[n.b];
        const bool known = kb.flags & kRemat;
        const std::int64_t kv = kb.op == OpConstI64 ? std::int64_t(kb.imm) : std::int64_t(std::int32_t(std::uint32_t(kb.imm)));
        const int ra = useGp(n.a, kS0);
        if (ra != RAX)
            as.mov(wide, RAX, ra);
        const int rb = useGp(n.b, kS1);
        if (!known || kv == 0) {
            as.test(wide, rb, rb);
            jmp(E, trap(Trap::IntegerDivideByZero));
        }
        const bool isSigned = rel == 3 || rel == 5;
        std::uint32_t skip = ~0u;
        if (isSigned && (!known || kv == -1)) {
            if (rel == 3) {
                // The one quotient that does not fit: the least value by -1.
                auto slow = std::make_shared<Label>();
                auto back = std::make_shared<Label>();
                as.aluImm(Asm::Cmp, wide, rb, -1);
                jmp(E, *slow);
                as.bind(*back);
                deferred.push_back([this, slow, back, wide] {
                    as.bind(*slow);
                    // rax holds the dividend
                    as.movImm(true, kTmp, wide ? 0x8000000000000000ull : 0x80000000ull);
                    as.alu(Asm::Cmp, wide, RAX, kTmp);
                    jmp(E, trap(Trap::IntegerOverflow));
                    jmp(*back);
                });
            } else {
                // The remainder by -1 is 0 (idiv would fault on the least value).
                as.aluImm(Asm::Cmp, wide, rb, -1);
                const std::uint32_t normal = as.jccShort(NE);
                as.zero(RDX);
                skip = as.jmpShort();
                as.bindShort(normal);
            }
        }
        if (isSigned)
            as.signExtendRax(wide);
        else
            as.zero(RDX);
        as.div(wide, isSigned, rb);
        if (skip != ~0u)
            as.bindShort(skip);
        const int rd = defGp(id);
        as.mov(wide, rd, (rel == 3 || rel == 4) ? RAX : RDX);
        doneGp(id, rd);
    }

    /// The bits of a float constant into float register `x`, through rax.
    void floatConst(bool dbl, int x, double v)
    {
        std::uint64_t bits;
        if (dbl) {
            std::memcpy(&bits, &v, 8);
        } else {
            const float f = float(v);
            std::uint32_t b32;
            std::memcpy(&b32, &f, 4);
            bits = b32;
        }
        as.movImm(dbl, kTmp, bits);
        as.movToFp(dbl, x, kTmp);
    }

    /// float to integer: trapping, or saturating.
    void truncate(std::uint32_t id, const Node& n, bool dbl, bool wide, bool isUnsigned, bool saturate)
    {
        const int va = useFp(n.a, kFS0);  // kFS0, or the value's own register (never kFS1)
        const int rd = defGp(id);
        auto slow = std::make_shared<Label>();
        auto back = std::make_shared<Label>();
        if (!isUnsigned) {
            as.cvttf2si(dbl, wide, rd, va);
            // The least value is also what the instruction gives for a NaN or a value out of range.
            as.aluImm(Asm::Cmp, wide, rd, 1);
            jmp(O, *slow);
        } else if (!wide) {
            // A 64-bit conversion holds every value in range; anything else has bits above the low 32.
            as.cvttf2si(dbl, true, rd, va);
            as.mov(true, kTmp, rd);
            as.shiftImm(Asm::Shr, true, kTmp, 32);
            jmp(NE, *slow);
        } else {
            // Below 2^63 as it is; from 2^63 on, less 2^63 and the top bit set after. A NaN takes the first way.
            floatConst(dbl, kFS1, 9223372036854775808.0);
            as.ucomis(dbl, va, kFS1);
            const std::uint32_t big = as.jccShort(AE);
            as.cvttf2si(dbl, true, rd, va);
            as.test(true, rd, rd);
            jmp(S, *slow);  // -1 or less, or a NaN
            const std::uint32_t done = as.jmpShort();
            as.bindShort(big);
            as.movaps(kFS0, va);
            as.fop(Asm::FSub, dbl, kFS0, kFS1);
            as.cvttf2si(dbl, true, rd, kFS0);
            as.test(true, rd, rd);
            jmp(S, *slow);  // 2^64 or more
            as.btcImm(true, rd, 63);
            as.bindShort(done);
        }
        as.bind(*back);
        // The value may have been changed in the unsigned 64-bit path when it was in kFS0: reload it in the slow path.
        const std::uint32_t src = n.a;
        deferred.push_back([this, slow, back, src, dbl, wide, isUnsigned, saturate, rd] {
            as.bind(*slow);
            const int x = useFp(src, kFS0);
            // The first values out of range, below and above.
            double lo, hi;
            bool loOpen;  // the low bound itself is out of range
            if (isUnsigned) {
                lo = -1.0;
                loOpen = true;
                hi = wide ? 18446744073709551616.0 : 4294967296.0;
            } else if (wide) {
                lo = -9223372036854775808.0;
                loOpen = false;
                hi = 9223372036854775808.0;
            } else {
                lo = dbl ? -2147483649.0 : -2147483648.0;
                loOpen = dbl;
                hi = 2147483648.0;
            }
            if (!saturate) {
                as.ucomis(dbl, x, x);
                jmp(P, trap(Trap::InvalidConversionToInteger));
                floatConst(dbl, kFS1, lo);
                as.ucomis(dbl, x, kFS1);
                jmp(loOpen ? BE : B, trap(Trap::IntegerOverflow));
                floatConst(dbl, kFS1, hi);
                as.ucomis(dbl, x, kFS1);
                jmp(AE, trap(Trap::IntegerOverflow));
                // In range: the least value itself, which the conversion gave.
                if (!isUnsigned)
                    as.movImm(wide, rd, wide ? 0x8000000000000000ull : 0x80000000ull);
                jmp(*back);
                return;
            }
            // Saturating: a NaN is 0, a value below the range its least, above it its greatest.
            const std::uint64_t least = isUnsigned ? 0 : wide ? 0x8000000000000000ull : 0x80000000ull;
            const std::uint64_t most = isUnsigned ? (wide ? ~0ull : 0xFFFFFFFFull) : wide ? 0x7FFFFFFFFFFFFFFFull : 0x7FFFFFFFull;
            as.movImm(true, rd, 0);
            as.ucomis(dbl, x, x);
            jmp(P, *back);
            as.movImm(wide, rd, least);
            floatConst(dbl, kFS1, 0.0);
            as.ucomis(dbl, x, kFS1);
            jmp(B, *back);
            as.movImm(wide, rd, most);
            jmp(*back);
        });
        doneGp(id, rd);
    }

    void minMax(bool dbl, bool isMin, int vd, int va, int vb)
    {
        // NaN in, NaN out; -0 below +0; else what minss / maxss give.
        as.movaps(kFS0, va);
        as.ucomis(dbl, kFS0, vb);
        const std::uint32_t nan = as.jccShort(P);
        const std::uint32_t normal = as.jccShort(NE);
        if (isMin)
            as.orps(kFS0, vb);
        else
            as.andps(kFS0, vb);
        const std::uint32_t done1 = as.jmpShort();
        as.bindShort(nan);
        as.fop(Asm::FAdd, dbl, kFS0, vb);
        const std::uint32_t done2 = as.jmpShort();
        as.bindShort(normal);
        as.fop(isMin ? Asm::FMin : Asm::FMax, dbl, kFS0, vb);
        as.bindShort(done1);
        as.bindShort(done2);
        as.movaps(vd, kFS0);
    }

    void node(std::uint32_t block, std::uint32_t id, const Node& n, std::uint32_t next)
    {
        const std::uint16_t op = n.op;
        switch (op) {
            case OpParam: case OpResult: return;
            case OpConstI32: case OpConstI64: case OpRefNull: {
                if (n.flags & kRemat)
                    return;
                const int rd = defGp(id);
                as.movImm(is64(n.type), rd, n.imm);
                doneGp(id, rd);
                return;
            }
            case OpConstF32: case OpConstF64: {
                if (n.flags & kRemat)
                    return;
                const int vd = defFp(id);
                as.movImm(op == OpConstF64, kS0, n.imm);
                as.movToFp(op == OpConstF64, vd, kS0);
                doneFp(id, vd);
                return;
            }
            case OpJump: {
                const std::uint32_t to = std::uint32_t(n.imm);
                if (trivial[block])
                    return;
                edgeMoves(block, to);
                const std::uint32_t t = target(to);
                if (t != next)
                    jmp(labels[t]);
                return;
            }
            case OpBranch: {
                const std::uint32_t t = target(g.extra[n.aux]), e = target(g.extra[n.aux + 1]);
                if (t == e) {
                    if (t != next)
                        jmp(labels[t]);
                    return;
                }
                // The branch that is taken goes away from the next block.
                const bool toElse = t == next;
                Label& away = labels[toElse ? e : t];
                CC c{NE, 0};
                if (n.flags & kFused) {
                    c = compare(std::uint16_t(g.extra[n.aux + 2]), n.a, n.b, n.flags & kImm, n.imm);
                } else {
                    const int r = useGp(n.a, kS0);
                    as.test(false, r, r);
                }
                jmp(toElse ? invert(c) : c, away);
                if (!toElse && e != next)
                    jmp(labels[e]);
                return;
            }
            case OpBrTable: {
                const std::uint32_t count = n.d - 1;
                Label& fallback = labels[target(g.extra[n.aux + count])];
                if (count == 0) {
                    jmp(fallback);
                    return;
                }
                const int r = useGp(n.a, kS0);
                as.aluImm(Asm::Cmp, false, r, std::int32_t(count));
                jmp(AE, fallback);
                // A table of 5-byte jumps.
                Label table;
                as.leaRip(kTmp, table);
                as.lea(true, kS1, Mem(r, r, 2, 0));
                as.alu(Asm::Add, true, kS1, kTmp);
                as.jmpReg(kS1);
                as.bind(table);
                for (std::uint32_t i = 0; i < count; ++i) {
                    as.byte(0xE9);
                    as.ref(labels[target(g.extra[n.aux + i])]);
                }
                return;
            }
            case OpReturn: {
                std::vector<ArgLoc> locs;
                assignLocs(g.sig->results, locs);
                Moves mv;
                for (std::uint32_t i = 0; i < n.d; ++i)
                    addMove(mv, argLoc(locs[i], kLocIn), g.extra[n.aux + i]);
                runMoves(mv);
                if (savedGp.empty()) {
                    leave();
                } else {
                    epilogueUsed = true;
                    jmp(epilogue);
                }
                return;
            }
            case OpUnreachable: jmp(trap(Trap(n.imm))); return;
            case OpCall: case OpCallIndirect: call(id, n); return;
            case OpSelect: {
                const bool fp = isFloatType(n.type);
                CC c{NE, 0};
                if (n.flags & kFused) {
                    c = compare(std::uint16_t(n.aux), n.c, n.d, n.flags & kImm, n.imm);
                } else {
                    const int r = useGp(n.c, kS0);
                    as.test(false, r, r);
                }
                // (The loads below leave the flags alone.)
                if (fp) {
                    const int va = useFp(n.a, kFS0), vb = useFp(n.b, kFS1);
                    const int vd = defFp(id);
                    Label skip;
                    if (vd == vb) {
                        jmp(invert(c), skip);
                        as.movaps(vd, va);
                    } else if (vd == va) {
                        jmp(c, skip);
                        as.movaps(vd, vb);
                    } else {
                        as.movaps(vd, vb);
                        jmp(invert(c), skip);
                        as.movaps(vd, va);
                    }
                    as.bind(skip);
                    doneFp(id, vd);
                } else {
                    const int ra = useGp(n.a, kS0), rb = useGp(n.b, kS1);
                    const int rd = defGp(id);
                    // c ? a : b, made in r11 and moved
                    if (c.kind == 0) {
                        as.mov(true, kTmp, rb);
                        as.cmov(c.c, true, kTmp, ra);
                    } else if (c.kind == 1) {
                        as.mov(true, kTmp, ra);
                        as.cmov(NE, true, kTmp, rb);
                        as.cmov(P, true, kTmp, rb);
                    } else {
                        as.mov(true, kTmp, rb);
                        as.cmov(NE, true, kTmp, ra);
                        as.cmov(P, true, kTmp, ra);
                    }
                    as.mov(true, rd, kTmp);
                    doneGp(id, rd);
                }
                return;
            }
            case OpGlobalGet: case OpGlobalSet: {
                const std::uint32_t x = std::uint32_t(n.imm);
                const std::uint8_t type = std::uint8_t(m.globals[x].type.type);
                const bool fp = isFloatType(type);
                // A global of this module is in the instance; an imported one behind a pointer.
                Mem at(kInst, 0);
                const std::uint64_t offset = std::uint64_t(sizeof(InstanceData)) + std::uint64_t(x - m.numImportedGlobals) * 8;
                if (x < m.numImportedGlobals || offset > std::uint64_t(INT32_MAX)) {
                    as.ldr(kTmp, Mem(kInst, kInstGlobalPtrs));
                    if (std::uint64_t(x) * 8 <= std::uint64_t(INT32_MAX)) {
                        as.ldr(kTmp, Mem(kTmp, std::int32_t(x * 8)));
                    } else {
                        as.movImm(true, kS2, x);
                        as.ldr(kTmp, Mem(kTmp, kS2, 3, 0));
                    }
                    at = Mem(kTmp, 0);
                } else {
                    at = Mem(kInst, std::int32_t(offset));
                }
                const bool wide = is64(type);
                if (op == OpGlobalGet) {
                    if (fp) {
                        const int vd = defFp(id);
                        as.fload(wide, vd, at);
                        doneFp(id, vd);
                    } else {
                        const int rd = defGp(id);
                        as.load(wide ? 3 : 2, false, wide, rd, at);
                        doneGp(id, rd);
                    }
                } else if (fp) {
                    as.fstore(wide, useFp(n.a, kFS0), at);
                } else {
                    as.store(wide ? 3 : 2, useGp(n.a, kS0), at);
                }
                return;
            }
            case OpTableGet:
                helper(reinterpret_cast<const void*>(&rtTableGet), {{HelperArg::Inst, 0}, {HelperArg::Imm, n.imm}, {HelperArg::Value, n.a}}, id);
                return;
            case OpTableSet:
                helper(reinterpret_cast<const void*>(&rtTableSet),
                       {{HelperArg::Inst, 0}, {HelperArg::Imm, n.imm}, {HelperArg::Value, n.a}, {HelperArg::Value, n.b}}, 0);
                return;
            case OpGlobalSetRef:
                helper(reinterpret_cast<const void*>(&rtGlobalSetRef), {{HelperArg::Inst, 0}, {HelperArg::Imm, n.imm}, {HelperArg::Value, n.a}}, 0);
                return;
            case OpMemorySize: {
                const int rd = defGp(id);
                as.ldr(rd, Mem(kInst, kInstMemSize));
                as.shiftImm(Asm::Shr, true, rd, 16);
                doneGp(id, rd);
                return;
            }
            case OpMemoryGrow:
                helper(reinterpret_cast<const void*>(&rtMemoryGrow), {{HelperArg::Inst, 0}, {HelperArg::Value, n.a}}, id);
                return;
            case OpRefIsNull: {
                const int ra = useGp(n.a, kS0);
                const int rd = defGp(id);
                as.test(true, ra, ra);
                setFlag(CC{E, 0}, rd);
                doneGp(id, rd);
                return;
            }
            case OpRefFunc: {
                const int rd = defGp(id);
                as.ldr(rd, Mem(kInst, kInstFuncs));
                if (n.imm * 8 <= std::uint64_t(INT32_MAX)) {
                    as.ldr(rd, Mem(rd, std::int32_t(n.imm * 8)));
                } else {
                    as.movImm(true, kS1, n.imm);
                    as.ldr(rd, Mem(rd, kS1, 3, 0));
                }
                doneGp(id, rd);
                return;
            }
            case OpMemoryInit:
                helper(reinterpret_cast<const void*>(&rtMemoryInit),
                       {{HelperArg::Inst, 0}, {HelperArg::Imm, n.imm}, {HelperArg::Value, n.a}, {HelperArg::Value, n.b}, {HelperArg::Value, n.c}}, 0);
                return;
            case OpDataDrop: helper(reinterpret_cast<const void*>(&rtDataDrop), {{HelperArg::Inst, 0}, {HelperArg::Imm, n.imm}}, 0); return;
            case OpMemoryCopy:
                helper(reinterpret_cast<const void*>(&rtMemoryCopy), {{HelperArg::Inst, 0}, {HelperArg::Value, n.a}, {HelperArg::Value, n.b}, {HelperArg::Value, n.c}}, 0);
                return;
            case OpMemoryFill:
                helper(reinterpret_cast<const void*>(&rtMemoryFill), {{HelperArg::Inst, 0}, {HelperArg::Value, n.a}, {HelperArg::Value, n.b}, {HelperArg::Value, n.c}}, 0);
                return;
            case OpTableInit:
                helper(reinterpret_cast<const void*>(&rtTableInit),
                       {{HelperArg::Inst, 0}, {HelperArg::Imm, n.imm & 0xFFFFFFFFu}, {HelperArg::Imm, n.imm >> 32}, {HelperArg::Value, n.a},
                        {HelperArg::Value, n.b}, {HelperArg::Value, n.c}}, 0);
                return;
            case OpElemDrop: helper(reinterpret_cast<const void*>(&rtElemDrop), {{HelperArg::Inst, 0}, {HelperArg::Imm, n.imm}}, 0); return;
            case OpTableCopy:
                helper(reinterpret_cast<const void*>(&rtTableCopy),
                       {{HelperArg::Inst, 0}, {HelperArg::Imm, n.imm & 0xFFFFFFFFu}, {HelperArg::Imm, n.imm >> 32}, {HelperArg::Value, n.a},
                        {HelperArg::Value, n.b}, {HelperArg::Value, n.c}}, 0);
                return;
            case OpTableGrow:
                helper(reinterpret_cast<const void*>(&rtTableGrow), {{HelperArg::Inst, 0}, {HelperArg::Imm, n.imm}, {HelperArg::Value, n.a}, {HelperArg::Value, n.b}}, id);
                return;
            case OpTableSize: {
                const int rd = defGp(id);
                as.ldr(rd, Mem(kInst, kInstTables));
                if (n.imm * 8 <= std::uint64_t(INT32_MAX)) {
                    as.ldr(rd, Mem(rd, std::int32_t(n.imm * 8)));
                } else {
                    as.movImm(true, kS1, n.imm);
                    as.ldr(rd, Mem(rd, kS1, 3, 0));
                }
                as.load(2, false, false, rd, Mem(rd, kTableSize));
                doneGp(id, rd);
                return;
            }
            case OpTableFill:
                helper(reinterpret_cast<const void*>(&rtTableFill),
                       {{HelperArg::Inst, 0}, {HelperArg::Imm, n.imm}, {HelperArg::Value, n.a}, {HelperArg::Value, n.b}, {HelperArg::Value, n.c}}, 0);
                return;
            default: break;
        }
        if (isLoadOp(op)) {
            const MemAccess& info = kLoads[op - OpLoadFirst];
            const Mem at = address(n, 1u << info.size, kS0);
            if (info.fp) {
                const int vd = defFp(id);
                as.fload(info.size == 3, vd, at);
                doneFp(id, vd);
            } else {
                const int rd = defGp(id);
                as.load(info.size, info.sign, info.wide, rd, at);
                doneGp(id, rd);
            }
            return;
        }
        if (isStoreOp(op)) {
            const MemAccess& info = kStores[op - OpStoreFirst];
            // The value first: the address may take r11.
            if (info.fp) {
                const int vb = useFp(n.b, kFS1);
                as.fstore(info.size == 3, vb, address(n, 1u << info.size, kS0));
            } else {
                const int rb = useGp(n.b, kS1);
                as.store(info.size, rb, address(n, 1u << info.size, kS0));
            }
            return;
        }
        numeric(id, n);
    }

    void numeric(std::uint32_t id, const Node& n)
    {
        const std::uint16_t op = n.op;
        if (op == OpI32Eqz || op == OpI64Eqz || isIntCompare(op) || isFloatCompare(op)) {
            const CC c = compare(op, n.a, n.b, n.flags & kImm, n.imm);
            const int rd = defGp(id);
            setFlag(c, rd);
            doneGp(id, rd);
            return;
        }
        if ((op >= OpI32Add && op <= OpI32Rotr) || (op >= OpI64Add && op <= OpI64Rotr)) {
            const bool wide = op >= OpI64Add;
            intBinary(id, n, wide, unsigned(op - (wide ? OpI64Add : OpI32Add)));
            return;
        }
        const NumericSig& sig = kNumericSigs[op - kFirstNumericOp];
        const bool srcFloat = isFloatType(sig.a), dstFloat = isFloatType(sig.r);
        if (!srcFloat && !dstFloat) {
            const bool wide = sig.a == kI64;
            const int ra = useGp(n.a, kS0);
            const int rd = defGp(id);
            const Cpu& c = cpu();
            switch (op) {
                case OpI32Clz: case OpI64Clz:
                    if (c.lzcnt) {
                        as.lzcnt(wide, rd, ra);
                    } else {
                        as.bsr(wide, kS1, ra);
                        as.movImm(false, kTmp, wide ? 127 : 63);
                        as.cmov(E, false, kS1, kTmp);
                        as.aluImm(Asm::Xor, false, kS1, wide ? 63 : 31);
                        as.mov(false, rd, kS1);
                    }
                    break;
                case OpI32Ctz: case OpI64Ctz:
                    if (c.bmi1) {
                        as.tzcnt(wide, rd, ra);
                    } else {
                        as.bsf(wide, kS1, ra);
                        as.movImm(false, kTmp, wide ? 64 : 32);
                        as.cmov(E, false, kS1, kTmp);
                        as.mov(false, rd, kS1);
                    }
                    break;
                case OpI32Popcnt: case OpI64Popcnt: as.popcnt(wide, rd, ra); break;
                case OpI32WrapI64: as.mov(false, rd, ra); break;
                case OpI64ExtendI32S: as.movsxd(rd, ra); break;
                case OpI64ExtendI32U: as.mov(false, rd, ra); break;
                case OpI32Extend8S: as.movsx8(false, rd, ra); break;
                case OpI32Extend16S: as.movsx16(false, rd, ra); break;
                case OpI64Extend8S: as.movsx8(true, rd, ra); break;
                case OpI64Extend16S: as.movsx16(true, rd, ra); break;
                case OpI64Extend32S: as.movsxd(rd, ra); break;
                default: as.int3();
            }
            doneGp(id, rd);
            return;
        }
        if (srcFloat && dstFloat) {
            const bool dbl = sig.r == kF64;
            const int va = useFp(n.a, kFS0);
            if (op == OpF32Copysign || op == OpF64Copysign) {
                const int vb = useFp(n.b, kFS1);
                const int vd = defFp(id);
                as.movFromFp(dbl, kS0, va);
                as.movFromFp(dbl, kS1, vb);
                if (dbl) {
                    as.btrImm(true, kS0, 63);
                    as.shiftImm(Asm::Shr, true, kS1, 63);
                    as.shiftImm(Asm::Shl, true, kS1, 63);
                } else {
                    as.aluImm(Asm::And, false, kS0, 0x7FFFFFFF);
                    as.aluImm(Asm::And, false, kS1, std::int32_t(0x80000000u));
                }
                as.alu(Asm::Or, dbl, kS0, kS1);
                as.movToFp(dbl, vd, kS0);
                doneFp(id, vd);
                return;
            }
            if (sig.b) {
                const int vb = useFp(n.b, kFS1);
                const int vd = defFp(id);
                switch (op) {
                    case OpF32Min: case OpF64Min: minMax(dbl, true, vd, va, vb); break;
                    case OpF32Max: case OpF64Max: minMax(dbl, false, vd, va, vb); break;
                    default: {
                        Asm::FOp f = Asm::FAdd;
                        bool commutes = true;
                        switch (op) {
                            case OpF32Add: case OpF64Add: f = Asm::FAdd; break;
                            case OpF32Sub: case OpF64Sub: f = Asm::FSub; commutes = false; break;
                            case OpF32Mul: case OpF64Mul: f = Asm::FMul; break;
                            default: f = Asm::FDiv; commutes = false;
                        }
                        if (vd == va) {
                            as.fop(f, dbl, vd, vb);
                        } else if (vd == vb && commutes) {
                            as.fop(f, dbl, vd, va);
                        } else if (vd == vb) {
                            as.movaps(kFS0, va);
                            as.fop(f, dbl, kFS0, vb);
                            as.movaps(vd, kFS0);
                        } else {
                            as.movaps(vd, va);
                            as.fop(f, dbl, vd, vb);
                        }
                    }
                }
                doneFp(id, vd);
                return;
            }
            const int vd = defFp(id);
            switch (op) {
                case OpF32Abs: case OpF64Abs:
                    as.movFromFp(dbl, kS0, va);
                    if (dbl)
                        as.btrImm(true, kS0, 63);
                    else
                        as.aluImm(Asm::And, false, kS0, 0x7FFFFFFF);
                    as.movToFp(dbl, vd, kS0);
                    break;
                case OpF32Neg: case OpF64Neg:
                    as.movFromFp(dbl, kS0, va);
                    if (dbl)
                        as.btcImm(true, kS0, 63);
                    else
                        as.aluImm(Asm::Xor, false, kS0, std::int32_t(0x80000000u));
                    as.movToFp(dbl, vd, kS0);
                    break;
                case OpF32Sqrt: case OpF64Sqrt: as.fop(Asm::FSqrt, dbl, vd, va); break;
                case OpF32Nearest: case OpF64Nearest: as.round(dbl, vd, va, 8); break;
                case OpF32Ceil: case OpF64Ceil: as.round(dbl, vd, va, 10); break;
                case OpF32Floor: case OpF64Floor: as.round(dbl, vd, va, 9); break;
                case OpF32Trunc: case OpF64Trunc: as.round(dbl, vd, va, 11); break;
                case OpF32DemoteF64: as.cvtf2f(true, vd, va); break;
                case OpF64PromoteF32: as.cvtf2f(false, vd, va); break;
                default: as.int3();
            }
            doneFp(id, vd);
            return;
        }
        if (srcFloat) {
            // float to integer
            const bool dbl = sig.a == kF64, wide = sig.r == kI64;
            switch (op) {
                case OpI32ReinterpretF32: case OpI64ReinterpretF64: {
                    const int va = useFp(n.a, kFS0);
                    const int rd = defGp(id);
                    as.movFromFp(wide, rd, va);
                    doneGp(id, rd);
                    return;
                }
                case OpI32TruncF32S: case OpI32TruncF64S: case OpI64TruncF32S: case OpI64TruncF64S: truncate(id, n, dbl, wide, false, false); return;
                case OpI32TruncF32U: case OpI32TruncF64U: case OpI64TruncF32U: case OpI64TruncF64U: truncate(id, n, dbl, wide, true, false); return;
                default: truncate(id, n, dbl, wide, ((op - OpI32TruncSatF32S) & 1) != 0, true); return;
            }
        }
        // integer to float
        const bool dbl = sig.r == kF64, wide = sig.a == kI64;
        const int ra = useGp(n.a, kS0);
        const int vd = defFp(id);
        switch (op) {
            case OpF32ReinterpretI32: case OpF64ReinterpretI64: as.movToFp(wide, vd, ra); break;
            case OpF32ConvertI32S: case OpF32ConvertI64S: case OpF64ConvertI32S: case OpF64ConvertI64S:
                as.xorps(vd, vd);
                as.cvtsi2f(dbl, wide, vd, ra);
                break;
            default:
                as.xorps(vd, vd);
                if (!wide) {
                    // An i32 is zero-extended in its register: the 64-bit conversion is exact for it.
                    as.cvtsi2f(dbl, true, vd, ra);
                } else {
                    // Below 2^63 as it is; else half of it, with the bit shifted out kept for the rounding, doubled.
                    as.test(true, ra, ra);
                    const std::uint32_t big = as.jccShort(S);
                    as.cvtsi2f(dbl, true, vd, ra);
                    const std::uint32_t done = as.jmpShort();
                    as.bindShort(big);
                    as.mov(true, kTmp, ra);
                    as.shiftImm(Asm::Shr, true, kTmp, 1);
                    as.mov(false, kS2, ra);
                    as.aluImm(Asm::And, false, kS2, 1);
                    as.alu(Asm::Or, true, kTmp, kS2);
                    as.cvtsi2f(dbl, true, vd, kTmp);
                    as.fop(Asm::FAdd, dbl, vd, vd);
                    as.bindShort(done);
                }
        }
        doneFp(id, vd);
    }

    // --------------------------------------------------------- function ---

    void layoutFrame()
    {
        std::vector<ArgLoc> locs;
        for (std::uint32_t id : g.layout) {
            const Block& b = g.blocks[id];
            for (std::uint32_t i = b.first; i < b.end; ++i) {
                const Node& n = g.nodes[i];
                if (n.op == OpPhi || n.op == OpNop || (n.flags & kDead) || !isCallNode(g, n))
                    continue;
                calls = true;
                if (n.op != OpCall && n.op != OpCallIndirect)
                    continue;
                if (n.op == OpCallIndirect || std::uint32_t(n.imm) < m.numImportedFuncs)
                    crossCalls = true;
                const FuncType& t = m.types[n.op == OpCallIndirect ? std::uint32_t(n.imm) : m.funcTypes[std::uint32_t(n.imm)]];
                outSlots = std::max(outSlots, std::max(assignLocs(t.params, locs), assignLocs(t.results, locs)));
            }
        }
        for (int r : {RBX, RBP, R12, R13})
            if (al.gpUsed >> r & 1)
                savedGp.push_back(r);
        savedInst = outSlots * 8;
        csBase = savedInst + (crossCalls ? 8 : 0);
        slotBase = csBase + 8 * std::uint32_t(savedGp.size());
        std::uint64_t size = std::uint64_t(slotBase) + 8 * std::uint64_t(al.numSlots);
        // With the return address the frame is a multiple of 16, so that a call finds the stack aligned. A function
        // that calls nothing and keeps nothing needs no frame (a trap aligns the stack itself).
        if (size || calls)
            size = ((size + 8 + 15) & ~std::uint64_t(15)) - 8;
        if (size >= (1u << 28))
            throw BranchOutOfRange();  // no code for a frame this large
        frameSize = std::uint32_t(size);
    }

    void calleeSaved(bool load)
    {
        std::uint32_t at = csBase;
        for (int r : savedGp) {
            if (load)
                as.ldr(r, Mem(RSP, std::int32_t(at)));
            else
                as.str(r, Mem(RSP, std::int32_t(at)));
            at += 8;
        }
    }

    void leave()
    {
        calleeSaved(true);
        if (frameSize)
            as.aluImm(Asm::Add, true, RSP, std::int32_t(frameSize));
        as.ret();
    }

    void function()
    {
        layoutFrame();
        const bool check = calls || frameSize > 1024;
        if (frameSize <= 4096) {
            // A small frame: made first, then compared with the limit of the stack (there is room below the limit).
            if (frameSize)
                as.aluImm(Asm::Sub, true, RSP, std::int32_t(frameSize));
            if (check) {
                as.aluMem(Asm::Cmp, true, RSP, Mem(kInst, kInstStackLimit));
                jmp(B, trap(Trap::StackExhausted));
            }
        } else {
            as.lea(true, kS0, Mem(RSP, -std::int32_t(frameSize)));
            as.aluMem(Asm::Cmp, true, kS0, Mem(kInst, kInstStackLimit));
            jmp(B, trap(Trap::StackExhausted));
            if (frameSize <= 16 * kPage) {
                probeStack(as, frameSize);
            } else if (kProbeStack) {
                // A page at a time, from the stack pointer down to the new one in rax.
                Label next;
                as.mov(true, kTmp, RSP);
                as.bind(next);
                as.aluImm(Asm::Sub, true, kTmp, std::int32_t(kPage));
                as.aluMem(Asm::Cmp, false, kTmp, Mem(kTmp, 0));
                as.alu(Asm::Cmp, true, kTmp, kS0);
                jmp(A, next);
            }
            as.mov(true, RSP, kS0);
        }
        calleeSaved(false);
        {
            std::vector<ArgLoc> locs;
            assignLocs(g.sig->params, locs);
            Moves mv;
            const Block& first = g.blocks[g.layout[0]];
            for (std::uint32_t i = first.first; i < first.end; ++i) {
                const Node& n = g.nodes[i];
                if (n.op != OpParam || (n.flags & kDead) || !wanted(i))
                    continue;
                mv.pm.add(locOf(i), argLoc(locs[std::size_t(n.imm)], kLocIn));
            }
            runMoves(mv);
        }

        labels.resize(g.blocks.size());
        trivial.assign(g.blocks.size(), 0);
        for (std::uint32_t id : g.layout) {
            const Block& b = g.blocks[id];
            const Node* n = firstNode(b);
            if (n && n->op == OpJump && !b.isLoopHeader && !movesNeeded(id, std::uint32_t(n->imm)))
                trivial[id] = 1;
        }
        // The order the code is written in: the layout, but a block that only carries values back to the header of
        // its loop goes right before the header and falls into it. The branch at the bottom of the loop is then the
        // only one an iteration takes.
        std::vector<std::uint32_t> order;
        {
            std::vector<std::uint32_t> layoutOf(g.blocks.size(), 0);
            for (std::size_t li = 0; li < g.layout.size(); ++li)
                layoutOf[g.layout[li]] = std::uint32_t(li);
            std::vector<std::vector<std::uint32_t>> before(g.blocks.size());
            std::vector<std::uint8_t> moved(g.blocks.size(), 0);
            for (std::size_t li = 1; li < g.layout.size(); ++li) {
                const std::uint32_t id = g.layout[li];
                const Node* n = firstNode(g.blocks[id]);
                if (trivial[id] || !n || n->op != OpJump)
                    continue;
                const std::uint32_t header = std::uint32_t(n->imm);
                if (g.blocks[header].isLoopHeader && layoutOf[header] < li && layoutOf[header] > 0) {
                    before[header].push_back(id);
                    moved[id] = 1;
                }
            }
            for (std::uint32_t id : g.layout) {
                if (moved[id])
                    continue;
                for (std::uint32_t carrier : before[id])
                    order.push_back(carrier);
                order.push_back(id);
            }
        }
        for (std::size_t li = 0; li < order.size(); ++li) {
            const std::uint32_t id = order[li];
            if (trivial[id])
                continue;
            std::uint32_t next = ~std::uint32_t(0);
            for (std::size_t k = li + 1; k < order.size(); ++k)
                if (!trivial[order[k]]) {
                    next = order[k];
                    break;
                }
            as.bind(labels[id]);
            const Block& b = g.blocks[id];
            for (std::uint32_t i = b.first; i < b.end; ++i) {
                const Node& n = g.nodes[i];
                if (n.op == OpPhi || n.op == OpNop || (n.flags & kDead))
                    continue;
                node(id, i, n, next);
            }
        }
        if (epilogueUsed) {
            // A return that is the last thing in the code falls into the epilogue.
            if (!epilogue.uses.empty() && epilogue.uses.back() + 4 == as.here() && as.code[as.here() - 5] == 0xE9) {
                epilogue.uses.pop_back();
                as.code.resize(as.here() - 5);
            }
            as.bind(epilogue);
            leave();
        }
        for (std::size_t i = 0; i < deferred.size(); ++i)
            deferred[i]();
        for (std::size_t t = 0; t < std::size_t(Trap::Count); ++t) {
            if (!trapUsed[t])
                continue;
            as.bind(traps[t]);
            as.movImm(false, RDI, std::uint32_t(t));
            as.aluImm(Asm::And, true, RSP, -16);
            as.movImm(true, kS0, std::uint64_t(reinterpret_cast<std::uintptr_t>(&rtRaise)));
            as.callReg(kS0);
        }
    }
};

// ------------------------------------------------------------- placement ---

/// Copies the code to `region` at `used`. Null when there is no room, or a call does not reach.
void* place(CodeRegion& region, std::size_t& used, Asm& as)
{
    const std::size_t bytes = as.code.size();
    if (used + bytes > region.bytes || !codeRegionCommit(region, used + bytes))
        return nullptr;
    std::uint8_t* rx = region.rx + used;
    for (const Asm::Far& f : as.fars) {
        const std::intptr_t delta = static_cast<const std::uint8_t*>(f.target) - (rx + f.at + 4);
        if (!fitsI32(delta))
            return nullptr;
        as.put32(f.at, std::uint32_t(std::int32_t(delta)));
    }
    std::memcpy(region.rw + used, as.code.data(), bytes);
    used += (bytes + 15) & ~std::size_t(15);
    return rx;
}

// ----------------------------------------------------- the edges of code ---

// Code that belongs to no module: the way in for each function type, the way out to a host function of each type, and
// the jump a trap ends with.
struct Thunks
{
    std::mutex lock;
    CodeRegion region;
    std::size_t used = 0;
    std::unordered_map<std::uint32_t, void*> enter, host;
    void (WASM_JIT_ABI* unwind)(int, void*, void*) = nullptr;
};
Thunks& thunks()
{
    static Thunks* t = [] {
        Thunks* made = new Thunks();
        const Cpu& c = cpu();
        if (c.sse41 && c.popcnt && codeRegionCreate(std::size_t(4) << 20, made->region)) {
            // unwind(int result, void* sp, void* resume)
            Asm as;
            as.mov(false, RAX, RDI);
            as.mov(true, RSP, RSI);
            as.jmpReg(RDX);
            made->unwind = reinterpret_cast<void (WASM_JIT_ABI*)(int, void*, void*)>(place(made->region, made->used, as));
        }
        return made;
    }();
    return *t;
}

std::uint32_t align16(std::uint32_t v) noexcept { return (v + 15) & ~15u; }

/// int enter(void* code, InstanceData* instance, Val* slots, Activation* activation): calls `code` with the arguments
/// from `slots` and puts the results there. Returns 0, or 1 + the trap that ended the call.
void* makeEnter(const FuncType& t)
{
    Asm as;
    std::vector<ArgLoc> pl, rl;
    const std::uint32_t out = align16(std::max(assignLocs(t.params, pl), assignLocs(t.results, rl)) * 8);
    for (int r : {RBX, RBP, R12, R13, R14, R15})
        as.push(r);
    as.push(RDX);  // the slots; the stack is now aligned
    probeStack(as, out);
    if (out)
        as.aluImm(Asm::Sub, true, RSP, std::int32_t(out));
    as.str(RSP, Mem(RCX, 0));
    Label resume;
    as.leaRip(RAX, resume);
    as.str(RAX, Mem(RCX, 8));
    as.mov(true, RAX, RDI);
    as.mov(true, kInst, RSI);
    as.ldr(kMem, Mem(kInst, kInstMemBase));
    as.mov(true, kTmp, RDX);
    for (std::size_t i = 0; i < pl.size(); ++i) {
        if (!pl[i].stack)
            continue;
        as.load(is64(std::uint8_t(t.params[i])) ? 3 : 2, false, true, RCX, Mem(kTmp, std::int32_t(i * 8)));
        as.str(RCX, Mem(RSP, std::int32_t(pl[i].index * 8)));
    }
    for (std::size_t i = 0; i < pl.size(); ++i) {
        if (pl[i].stack)
            continue;
        const bool wide = is64(std::uint8_t(t.params[i]));
        if (pl[i].fp)
            as.fload(wide, regOf(pl[i]), Mem(kTmp, std::int32_t(i * 8)));
        else
            as.load(wide ? 3 : 2, false, wide, regOf(pl[i]), Mem(kTmp, std::int32_t(i * 8)));
    }
    as.callReg(RAX);
    as.ldr(kTmp, Mem(RSP, std::int32_t(out)));
    for (std::size_t i = 0; i < rl.size(); ++i) {
        if (rl[i].stack) {
            as.ldr(RCX, Mem(RSP, std::int32_t(rl[i].index * 8)));
            as.str(RCX, Mem(kTmp, std::int32_t(i * 8)));
        } else if (rl[i].fp) {
            as.fstore(true, regOf(rl[i]), Mem(kTmp, std::int32_t(i * 8)));
        } else {
            as.str(regOf(rl[i]), Mem(kTmp, std::int32_t(i * 8)));
        }
    }
    as.movImm(false, RAX, 0);
    as.bind(resume);
    if (out)
        as.aluImm(Asm::Add, true, RSP, std::int32_t(out));
    as.pop(RDX);
    for (int r : {R15, R14, R13, R12, RBP, RBX})
        as.pop(r);
    as.ret();
    Thunks& th = thunks();
    return place(th.region, th.used, as);
}

/// What compiled code calls for a host function of type `t`: r14 is the function's HostData.
void* makeHost(const FuncType& t)
{
    Asm as;
    std::vector<ArgLoc> pl, rl;
    assignLocs(t.params, pl);
    assignLocs(t.results, rl);
    // The slots, and the frame a multiple of 16 with the return address.
    const std::uint32_t frame = align16(std::uint32_t(std::max<std::size_t>(std::max(pl.size(), rl.size()), 1)) * 8) + 8;
    const std::int32_t in = std::int32_t(frame + 8);  // the first incoming stack value
    probeStack(as, frame);
    as.aluImm(Asm::Sub, true, RSP, std::int32_t(frame));
    for (std::size_t i = 0; i < pl.size(); ++i) {
        const Mem slot(RSP, std::int32_t(i * 8));
        if (pl[i].stack) {
            as.ldr(RAX, Mem(RSP, in + std::int32_t(pl[i].index * 8)));
            as.str(RAX, slot);
        } else if (pl[i].fp) {
            as.fstore(true, regOf(pl[i]), slot);
        } else {
            as.str(regOf(pl[i]), slot);
        }
    }
    as.mov(true, RDI, kInst);
    as.mov(true, RSI, RSP);
    as.movImm(true, RAX, std::uint64_t(reinterpret_cast<std::uintptr_t>(&rtCallHost)));
    as.callReg(RAX);
    for (std::size_t i = 0; i < rl.size(); ++i) {
        const bool wide = is64(std::uint8_t(t.results[i]));
        const Mem slot(RSP, std::int32_t(i * 8));
        if (rl[i].stack) {
            as.load(wide ? 3 : 2, false, wide, RAX, slot);
            as.str(RAX, Mem(RSP, in + std::int32_t(rl[i].index * 8)));
        } else if (rl[i].fp) {
            as.fload(wide, regOf(rl[i]), slot);
        } else {
            as.load(wide ? 3 : 2, false, wide, regOf(rl[i]), slot);
        }
    }
    as.aluImm(Asm::Add, true, RSP, std::int32_t(frame));
    as.ret();
    Thunks& th = thunks();
    return place(th.region, th.used, as);
}

void* thunkFor(bool host, std::uint32_t typeId, const FuncType& t)
{
    Thunks& th = thunks();
    std::lock_guard<std::mutex> hold(th.lock);
    void*& slot = (host ? th.host : th.enter)[typeId];
    if (!slot)
        slot = host ? makeHost(t) : makeEnter(t);
    return slot;
}

WASM_JIT_ABI void rtCallHost(InstanceData* host, Val* slots)
{
    FuncRef* f = &host->hostRef;
    ThreadState& ts = threadState();
    ts.inNative = false;
    bool failed = false;
    try {
        callHost(f, slots);
    } catch (...) {
        ts.hostError = std::current_exception();
        failed = true;
    }
    ts.inNative = true;
    if (failed)
        jitRaise(int(Trap::HostError));
}

WASM_JIT_ABI void* rtCompile(InstanceData* inst, std::uint32_t index)
{
    const ModuleData& m = *inst->module;
    jitCompile(m, index);
    void* entry = m.code->entries[index];
    if (!entry)
        jitRaise(int(Trap::OutOfMemory));
    return entry;
}

}  // namespace

bool jitAvailable() noexcept
{
    return thunks().unwind != nullptr;
}

void jitRaise(int trap)
{
    const Activation* a = threadState().activation;
    thunks().unwind(trap + 1, a->sp, a->resume);
    __builtin_unreachable();
}

void* jitHostEntry(const FuncType& type)
{
    return thunkFor(true, internType(type), type);
}

bool jitInitModule(const ModuleData& m, CodeData& code)
{
    const std::size_t n = m.bodies.size();
    const std::size_t stubs = n * kStubBytes;
    constexpr std::size_t kMost = std::size_t(1) << 30;  // a call reaches 2 GiB
    std::size_t want = stubs + 4096 + m.bytes.size() * 32;
    want = std::min((want + 65535) & ~std::size_t(65535), kMost);
    if (stubs + 4096 > want || !codeRegionCreate(want, code.region))
        return false;
    code.entries.assign(n, nullptr);
    code.used = stubs;

    // What a stub of a function that is not compiled yet goes to (eax is the function): keeps the arguments, has the
    // function compiled, and goes on into it.
    Asm as;
    for (int r : kGpArgs)
        as.push(r);  // 5 pushes over the return address: the stack is aligned
    as.aluImm(Asm::Sub, true, RSP, 8 * std::int32_t(kNumFpArgs));
    for (std::uint32_t i = 0; i < kNumFpArgs; ++i)
        as.fstore(true, int(i), Mem(RSP, std::int32_t(i * 8)));
    as.mov(true, RDI, kInst);
    as.mov(false, RSI, RAX);
    as.movImm(true, RAX, std::uint64_t(reinterpret_cast<std::uintptr_t>(&rtCompile)));
    as.callReg(RAX);
    as.mov(true, kTmp, RAX);
    for (std::uint32_t i = 0; i < kNumFpArgs; ++i)
        as.fload(true, int(i), Mem(RSP, std::int32_t(i * 8)));
    as.aluImm(Asm::Add, true, RSP, 8 * std::int32_t(kNumFpArgs));
    for (int i = int(kNumGpArgs) - 1; i >= 0; --i)
        as.pop(kGpArgs[i]);
    as.jmpReg(kTmp);
    code.lazyCommon = place(code.region, code.used, as);
    if (!code.lazyCommon)
        return false;

    // Each stub: mov eax, index; jmp lazyCommon; int3 to 16 bytes.
    for (std::size_t i = 0; i < n; ++i) {
        std::uint8_t* w = code.region.rw + i * kStubBytes;
        const std::uint8_t* x = code.region.rx + i * kStubBytes;
        w[0] = 0xB8;
        const std::uint32_t index = std::uint32_t(i);
        std::memcpy(w + 1, &index, 4);
        w[5] = 0xE9;
        const std::int32_t delta = std::int32_t(static_cast<std::uint8_t*>(code.lazyCommon) - (x + 10));
        std::memcpy(w + 6, &delta, 4);
        std::memset(w + 10, 0xCC, kStubBytes - 10);
    }
    // (A fault in code that is not in the table is not a trap: with no room for the entry the module is not made.)
    return faultRangeAdd(true, code.region.rx, code.region.bytes);
}

void jitCompile(const ModuleData& m, std::uint32_t index)
{
    CodeData& code = *m.code;
    std::lock_guard<std::mutex> hold(code.lock);
    if (code.entries[index])
        return;
    Graph g;
    buildGraph(m, index, g);
    cleanGraph(g);
    lower(g);
    Allocation al;
    al.hint.assign(g.nodes.size(), -1);
    {
        std::vector<ArgLoc> locs;
        assignLocs(g.sig->params, locs);
        const Block& first = g.blocks[g.layout[0]];
        for (std::uint32_t i = first.first; i < first.end; ++i)
            if (g.nodes[i].op == OpParam && !locs[std::size_t(g.nodes[i].imm)].stack)
                al.hint[i] = regOf(locs[std::size_t(g.nodes[i].imm)]);
        // A value that a call or a return takes in a register wishes for that register; so do the inputs of a phi
        // that does.
        const auto wish = [&](std::uint32_t v, const ArgLoc& l) {
            if (l.stack || al.hint[v] >= 0)
                return;
            al.hint[v] = regOf(l);
            const Node& n = g.nodes[v];
            if (n.op == OpPhi)
                for (std::uint32_t k = 0; k < n.d; ++k)
                    if (al.hint[g.extra[n.aux + k]] < 0)
                        al.hint[g.extra[n.aux + k]] = regOf(l);
        };
        for (std::uint32_t id : g.layout) {
            const Block& b = g.blocks[id];
            for (std::uint32_t i = b.first; i < b.end; ++i) {
                const Node& n = g.nodes[i];
                if (n.flags & kDead)
                    continue;
                if (n.op == OpReturn) {
                    assignLocs(g.sig->results, locs);
                } else if (n.op == OpCall || n.op == OpCallIndirect) {
                    const FuncType& t = m.types[n.op == OpCallIndirect ? std::uint32_t(n.imm) : m.funcTypes[std::uint32_t(n.imm)]];
                    assignLocs(t.params, locs);
                    if (!t.results.empty() && al.hint[i] < 0)
                        al.hint[i] = isFloatType(std::uint8_t(t.results[0])) ? 0 : kGpArgs[0];
                } else {
                    continue;
                }
                for (std::uint32_t k = 0; k < n.d && k < locs.size(); ++k)
                    wish(g.extra[n.aux + k], locs[k]);
            }
        }
    }
    AllocConfig config;
    config.gpCallerSaved = kGpCallerSaved;
    config.gpCalleeSaved = kGpCalleeSaved;
    config.fpCallerSaved = kFpCallerSaved;
    config.fpCalleeSaved = kFpCalleeSaved;
    config.isCall = &isCallNode;
    allocate(g, config, al);
    Emitter e(g, al, m, code);
    try {
        e.function();
    } catch (const BranchOutOfRange&) {
        return;
    }
    void* entry = place(code.region, code.used, e.as);
    if (!entry)
        return;
    if (const char* dump = std::getenv("WASM_DUMP_CODE")) {
        // For a person who reads the code: FILE.<function index>.<offset in the region>.bin, to disassemble.
        char at[32];
        std::snprintf(at, sizeof at, ".%zx.bin", std::size_t(static_cast<std::uint8_t*>(entry) - code.region.rx));
        const std::string path = std::string(dump) + "." + std::to_string(g.funcIndex) + at;
        if (std::FILE* f = std::fopen(path.c_str(), "wb")) {
            std::fwrite(e.as.code.data(), 1, e.as.code.size(), f);
            std::fclose(f);
        }
    }
    // The stub is now a jump to the code: its first 8 bytes in one store (the stub is 16-byte aligned).
    std::uint8_t* stub = static_cast<std::uint8_t*>(code.stub(index));
    std::uint8_t bytes[8];
    std::memcpy(bytes, code.region.rw + (stub - code.region.rx), 8);
    bytes[0] = 0xE9;
    const std::int32_t delta = std::int32_t(static_cast<std::uint8_t*>(entry) - (stub + 5));
    std::memcpy(bytes + 1, &delta, 4);
    std::uint64_t word;
    std::memcpy(&word, bytes, 8);
    reinterpret_cast<std::atomic<std::uint64_t>*>(code.region.rw + (stub - code.region.rx))->store(word, std::memory_order_release);
    code.entries[index] = entry;
}

void jitInvoke(FuncRef* f, Val* slots)
{
    ThreadState& ts = threadState();
    if (!f->enter)
        f->enter = thunkFor(false, f->typeId, *f->type);
    if (!f->enter)
        throw Error(Error::Kind::Range, "out of memory for compiled code");
    const bool outer = !ts.activation;
    void* const limitBefore = ts.stackLimit;
    if (outer) {
        if (!ts.pending.empty())
            nodeSettle(ts);
        // What native frames may use of this thread's stack; the rest is for the functions of the host and the runtime.
        char* limit = WASM_STACK_HERE() - gConfig.maxStack;
        if (!ts.stackLowKnown) {
            ts.stackLow = static_cast<char*>(stackLowest());
            ts.stackLowKnown = true;
        }
        if (ts.stackLow)
            limit = std::max(limit, ts.stackLow + 131072);
        ts.stackLimit = limit;
    }
    f->instance->stackLimit = ts.stackLimit;
    Activation act;
    act.prev = ts.activation;
    ts.activation = &act;
    const bool was = ts.inNative;
    ts.inNative = true;
    const int r = reinterpret_cast<int (WASM_JIT_ABI*)(void*, InstanceData*, Val*, Activation*)>(f->enter)(f->entry, f->instance, slots, &act);
    ts.inNative = was;
    ts.activation = act.prev;
    ts.stackLimit = limitBefore;
    if (!r)
        return;
    const Trap code = Trap(r - 1);
    if (code == Trap::HostError) {
        std::exception_ptr error;
        std::swap(error, ts.hostError);
        std::rethrow_exception(error);
    }
    throw Error(Error::Kind::Trap, toString(code), code);
}

bool jitInvokeInside(FuncRef* f, Val* slots, int& failed) noexcept
{
    ThreadState* const ts = tThreadState;
    if (!ts || ts->activation || !ts->stackLowKnown || !ts->pending.empty() || !f->enter) [[unlikely]]
        return false;
    // (No host function runs, so nothing asks this thread's state for the limit or the activation before this one.)
    char* const limit = WASM_STACK_HERE() - gConfig.maxStack;
    f->instance->stackLimit = ts->stackLow ? std::max(limit, ts->stackLow + 131072) : limit;
    Activation act;
    ts->activation = &act;
    ts->inNative = true;
    failed = reinterpret_cast<int (WASM_JIT_ABI*)(void*, InstanceData*, Val*, Activation*)>(f->enter)(f->entry, f->instance, slots, &act);
    ts->inNative = false;
    ts->activation = nullptr;
    return true;
}

}  // namespace detail
}  // namespace wasm

#endif
