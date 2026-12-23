// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// Native code for arm64: the lowering that picks immediates and fuses comparisons, the emitter that writes a
// function's code from its graph and the places the allocator gave, and the stubs at the edges of compiled code (entry
// from C++, calls of host functions, compiling at the first call, traps).
//
// Registers. x0-x15 and v0-v7, v16-v29 hold values and are not kept by a call; x19-x26 and v8-v15 are kept (a function
// saves the ones it uses). x27 is the instance and x28 the base of its memory, for all of a function. x16, x17, x30,
// v30 and v31 are the emitter's own within one node. x18 is the platform's. Arguments go in x0-x7 and v0-v7, the rest
// on the stack; results the same way.
#include "runtime.hpp"

#if defined(__aarch64__) && WASM_ENABLE_JIT

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <functional>
#include <unordered_map>

#include "arm64/asm.hpp"
#include "ir.hpp"
#include "regalloc.hpp"

namespace wasm {
namespace detail {

using namespace a64;

static_assert(offsetof(InstanceHead, memBase) == kInstMemBase && offsetof(InstanceHead, memSize) == kInstMemSize &&
              offsetof(InstanceHead, stackLimit) == kInstStackLimit && offsetof(InstanceHead, table0) == kInstTable0 &&
              offsetof(InstanceHead, tables) == kInstTables && offsetof(InstanceHead, funcs) == kInstFuncs &&
              offsetof(InstanceHead, globalPtrs) == kInstGlobalPtrs, "native code reads these offsets");
static_assert(offsetof(FuncRef, entry) == kRefEntry && offsetof(FuncRef, instance) == kRefInstance &&
              offsetof(FuncRef, typeId) == kRefTypeId, "native code reads these offsets");
static_assert(offsetof(TableData, elems) == kTableElems && offsetof(TableData, size) == kTableSize, "native code reads these offsets");

namespace {

constexpr int kInst = 27, kMem = 28, kS0 = 16, kS1 = 17, kTmp = 30, kFS0 = 30, kFS1 = 31;
constexpr std::uint64_t kGpCallerSaved = 0xFFFF;                    // x0-x15
constexpr std::uint64_t kGpCalleeSaved = 0x7F80000;                 // x19-x26
constexpr std::uint64_t kFpCallerSaved = 0x3FFF00FFull;             // v0-v7, v16-v29
constexpr std::uint64_t kFpCalleeSaved = 0xFF00;                    // v8-v15
constexpr std::uint8_t kI32 = 0x7F, kI64 = 0x7E, kF32 = 0x7D, kF64 = 0x7C;

inline bool is64(std::uint8_t type) noexcept { return type != kI32 && type != kF32; }

// --------------------------------------------------------------- the ABI ---

struct ArgLoc
{
    bool fp = false;
    bool stack = false;
    std::uint32_t index = 0;  ///< the register, or the stack slot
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
        if (next < 8) {
            l.index = next++;
        } else {
            l.stack = true;
            l.index = stack++;
        }
        out.push_back(l);
    }
    return stack;
}

// --------------------------------------------------------------- lowering ---

bool fitsAddImm(std::uint64_t v) noexcept { return v < 4096 || ((v & 0xFFF) == 0 && v < (std::uint64_t(1) << 24)); }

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
                else if (op == OpConstI64 && Asm::movImmCost(true, n.imm) <= 2)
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
            // A second operand that is a value shifted left by a constant, with no other use, is shifted by this
            // instruction (add, sub, and, or, xor).
            if (!cmp && (rel <= 1 || (rel >= 7 && rel <= 9))) {
                const std::uint16_t shl = std::uint16_t(base + 10);
                const auto shifted = [&](std::uint32_t v) {
                    const Node& s = g.nodes[v];
                    return s.op == shl && (s.flags & kImm) && g.uses[v] == 1 && (s.imm & (wide ? 63 : 31)) != 0;
                };
                if (!shifted(n.b) && rel != 1 && shifted(n.a))
                    std::swap(n.a, n.b);
                if (shifted(n.b)) {
                    Node& s = g.nodes[n.b];
                    n.imm = s.imm & (wide ? 63 : 31);
                    n.b = s.a;
                    n.flags |= kShifted;
                    s.flags |= kDead;
                    continue;
                }
            }
            const Node& kb = g.nodes[n.b];
            if (kb.op != OpConstI32 && kb.op != OpConstI64)
                continue;
            const bool k64 = kb.op == OpConstI64;
            const std::uint64_t bits = k64 ? kb.imm : std::uint64_t(std::uint32_t(kb.imm));
            const std::int64_t sv = k64 ? std::int64_t(kb.imm) : std::int64_t(std::int32_t(std::uint32_t(kb.imm)));
            bool fold = false;
            std::uint32_t enc;
            if (cmp) {
                fold = sv > -4096 && sv < 4096;
            } else {
                switch (rel) {
                    case 0: case 1: fold = fitsAddImm(std::uint64_t(sv)) || fitsAddImm(std::uint64_t(-sv)); break;
                    case 2:
                        if (bits && (bits & (bits - 1)) == 0) {
                            n.op = std::uint16_t(base + 10);  // a shift
                            drop(n.b);
                            n.b = 0;
                            n.flags |= kImm;
                            n.imm = std::uint64_t(__builtin_ctzll(bits));
                        }
                        break;
                    case 7: case 8: case 9: fold = logicalImm(bits, wide ? 64 : 32, enc); break;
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

struct MemLoad
{
    std::uint8_t size;
    Asm::Access access;
    bool fp;
};
const MemLoad kLoads[14] = {
    {2, Asm::Load, false}, {3, Asm::Load, false}, {2, Asm::Load, true}, {3, Asm::Load, true},
    {0, Asm::LoadSigned32, false}, {0, Asm::Load, false}, {1, Asm::LoadSigned32, false}, {1, Asm::Load, false},
    {0, Asm::LoadSigned64, false}, {0, Asm::Load, false}, {1, Asm::LoadSigned64, false}, {1, Asm::Load, false},
    {2, Asm::LoadSigned64, false}, {2, Asm::Load, false},
};
const MemLoad kStores[9] = {
    {2, Asm::Store, false}, {3, Asm::Store, false}, {2, Asm::Store, true}, {3, Asm::Store, true},
    {0, Asm::Store, false}, {1, Asm::Store, false}, {0, Asm::Store, false}, {1, Asm::Store, false}, {2, Asm::Store, false},
};

const Cond kIntConds[10] = {EQ, NE, LT, LO, GT, HI, LE, LS, GE, HS};
const Cond kFloatConds[6] = {EQ, NE, MI, GT, LS, GE};

[[noreturn]] void rtRaise(int code) { jitRaise(code); }
void* rtCompile(InstanceData* inst, std::uint32_t index);
void rtCallHost(InstanceData* host, Val* slots);

struct Emitter
{
    Graph& g;
    const Allocation& al;
    const ModuleData& m;
    CodeData& code;
    Asm as;
    bool guard;
    std::vector<Label> labels;         ///< by block
    std::vector<std::uint8_t> trivial; ///< by block: only a jump, with no moves
    std::vector<std::uint32_t> nextReal;  ///< by layout index: the next block that has code
    Label traps[std::size_t(Trap::Count)];
    bool trapUsed[std::size_t(Trap::Count)] = {};
    std::vector<std::function<void()>> deferred;
    Label epilogue;
    bool epilogueUsed = false;
    bool far = false;  ///< conditional branches may be out of their range: each goes around a plain branch
    std::uint32_t outSlots = 0;
    bool calls = false;
    // The frame, from the stack pointer up: outgoing arguments, the saved x29 and x30, the instance (when a call may
    // leave it), the saved registers, the slots.
    std::uint32_t frameSize = 0, slotBase = 0, csBase = 0, savedInst = 0, linkBase = 0;
    bool crossCalls = false;
    std::vector<int> savedGp, savedFp;

    Emitter(Graph& graph, const Allocation& allocation, const ModuleData& module, CodeData& codeData)
        : g(graph), al(allocation), m(module), code(codeData), guard(guardedMemory()) {}

    // -------------------------------------------------------- branches ---

    void jmp(Label& l) { as.b(l); }
    void jmp(Cond c, Label& l)
    {
        if (far) {
            Label over;
            as.b(invert(c), over);
            as.b(l);
            as.bind(over);
        } else {
            as.b(c, l);
        }
    }
    void jz(bool wide, int reg, Label& l)
    {
        if (far) {
            Label over;
            as.cbnz(wide, reg, over);
            as.b(l);
            as.bind(over);
        } else {
            as.cbz(wide, reg, l);
        }
    }
    void jnz(bool wide, int reg, Label& l)
    {
        if (far) {
            Label over;
            as.cbz(wide, reg, over);
            as.b(l);
            as.bind(over);
        } else {
            as.cbnz(wide, reg, l);
        }
    }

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

    /// A frame access: the stack pointer and an offset, through x30 when the offset is too large to encode.
    void frameGp(bool load, int reg, std::uint32_t offset)
    {
        if (Asm::fitsScaled(3, offset)) {
            as.memImm(3, load ? Asm::Load : Asm::Store, reg, SP, offset);
        } else {
            as.movImm(true, kTmp, offset);
            as.addSubExt(false, false, kTmp, SP, kTmp);
            as.memImm(3, load ? Asm::Load : Asm::Store, reg, kTmp, 0);
        }
    }
    void frameFp(bool load, int reg, std::uint32_t offset)
    {
        if (Asm::fitsScaled(3, offset)) {
            as.fmemImm(3, load, reg, SP, offset);
        } else {
            as.movImm(true, kTmp, offset);
            as.addSubExt(false, false, kTmp, SP, kTmp);
            as.fmemImm(3, load, reg, kTmp, 0);
        }
    }
    std::uint32_t slotOffset(std::uint32_t slot) const { return slotBase + slot * 8; }
    /// The frame offset of a memory place.
    std::uint32_t memOffset(std::int64_t loc) const
    {
        if (loc >= kLocOut)
            return std::uint32_t(loc - kLocOut) * 8;
        if (loc >= kLocIn)
            return frameSize + std::uint32_t(loc - kLocIn) * 8;
        return slotOffset(std::uint32_t(loc - kLocSlot));
    }

    void move(std::int64_t to, std::int64_t from)
    {
        const bool toMem = to >= kLocSlot, fromMem = from >= kLocSlot;
        if (!toMem && !fromMem) {
            if (to >= kLocFp)
                as.fmov(true, int(to - kLocFp), int(from - kLocFp));
            else
                as.mov(true, int(to), int(from));
        } else if (!toMem) {
            if (to >= kLocFp)
                frameFp(true, int(to - kLocFp), memOffset(from));
            else
                frameGp(true, int(to), memOffset(from));
        } else if (!fromMem) {
            if (from >= kLocFp)
                frameFp(false, int(from - kLocFp), memOffset(to));
            else
                frameGp(false, int(from), memOffset(to));
        } else {
            frameFp(true, kFS0, memOffset(from));
            frameFp(false, kFS0, memOffset(to));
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
                if (n.imm == 0) {
                    frameGp(false, ZR, memOffset(c.first));
                } else {
                    as.movImm(true, kS0, n.imm);
                    frameGp(false, kS0, memOffset(c.first));
                }
            } else if (fp) {
                as.moviZero(int(c.first - kLocFp));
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
        frameGp(true, scratch, slotOffset(slotOf(p)));
        return scratch;
    }
    /// The same, but a constant zero is the zero register (for instructions where register 31 is that).
    int useGpZr(std::uint32_t v, int scratch)
    {
        const Node& n = g.nodes[v];
        if ((n.flags & kRemat) && n.imm == 0)
            return ZR;
        return useGp(v, scratch);
    }
    int useFp(std::uint32_t v, int scratch)
    {
        const Node& n = g.nodes[v];
        if (n.flags & kRemat) {
            as.moviZero(scratch);
            return scratch;
        }
        const std::int32_t p = al.place[v];
        if (p >= 0)
            return p;
        frameFp(true, scratch, slotOffset(slotOf(p)));
        return scratch;
    }
    /// The register to compute `id` into; `doneGp` then puts it in its slot when it has one.
    int defGp(std::uint32_t id, int scratch = kS0) const { return al.place[id] >= 0 ? al.place[id] : scratch; }
    int defFp(std::uint32_t id, int scratch = kFS0) const { return al.place[id] >= 0 ? al.place[id] : scratch; }
    void doneGp(std::uint32_t id, int reg)
    {
        if (isSlot(al.place[id]))
            frameGp(false, reg, slotOffset(slotOf(al.place[id])));
    }
    void doneFp(std::uint32_t id, int reg)
    {
        if (isSlot(al.place[id]))
            frameFp(false, reg, slotOffset(slotOf(al.place[id])));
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

    /// Writes the access of `n` (a load into `reg`, or a store of it).
    void access(const Node& n, const MemLoad& info, int reg)
    {
        const auto emit = [&](int base, int index, std::uint32_t imm, int mode) {
            // mode 0: [base, #imm]; 1: [base, index]; 2: [base, w index zero-extended]; 3: [base, #-imm] unscaled
            if (info.fp) {
                const bool load = info.access != Asm::Store;
                if (mode == 0)
                    as.fmemImm(info.size, load, reg, base, imm);
                else if (mode == 3)
                    as.fmemUnscaled(info.size, load, reg, base, -std::int32_t(imm));
                else
                    as.fmemReg(info.size, load, reg, base, index, mode == 2);
            } else {
                if (mode == 0)
                    as.memImm(info.size, info.access, reg, base, imm);
                else if (mode == 3)
                    as.memUnscaled(info.size, info.access, reg, base, -std::int32_t(imm));
                else
                    as.memReg(info.size, info.access, reg, base, index, mode == 2);
            }
        };
        const std::uint32_t bytes = 1u << info.size;
        if (!guard) {
            // The end of the access against the size, then the access back from the end.
            if (n.flags & kAbsolute) {
                as.movImm(true, kS0, n.imm + bytes);
            } else {
                const int ra = useGp(n.a, kS0);
                const std::uint64_t add = n.imm + bytes;
                if (add < (1u << 24)) {
                    as.addImm(true, kS0, ra, std::uint32_t(add));
                } else {
                    as.movImm(true, kTmp, add);
                    as.add(true, kS0, ra, kTmp);
                }
            }
            as.ldr(true, kTmp, kInst, kInstMemSize);
            as.cmp(true, kS0, kTmp);
            jmp(HI, trap(Trap::MemoryOutOfBounds));
            as.add(true, kS0, kS0, kMem);
            emit(kS0, 0, bytes, 3);
            return;
        }
        if (n.flags & kAbsolute) {
            if (Asm::fitsScaled(info.size, n.imm)) {
                emit(kMem, 0, std::uint32_t(n.imm), 0);
            } else {
                as.movImm(true, kS0, n.imm);
                emit(kMem, kS0, 0, 1);
            }
            return;
        }
        const int ra = useGp(n.a, kS0);
        if (n.imm == 0) {
            emit(kMem, ra, 0, 2);
        } else if (n.imm < (1u << 24)) {
            as.addImm(true, kS0, ra, std::uint32_t(n.imm));
            emit(kMem, kS0, 0, 1);
        } else {
            as.movImm(true, kTmp, n.imm);
            as.add(true, kS0, ra, kTmp);
            emit(kMem, kS0, 0, 1);
        }
    }

    // ------------------------------------------------------ comparisons ---

    /// Sets the flags for the comparison `op` of `a` with `b` (or `imm`), and says which condition means true.
    Cond compare(std::uint16_t op, std::uint32_t a, std::uint32_t b, bool hasImm, std::uint64_t imm)
    {
        if (op == OpI32Eqz || op == OpI64Eqz) {
            as.cmpImm(op == OpI64Eqz, useGp(a, kS0), 0);
            return EQ;
        }
        if (isIntCompare(op)) {
            const bool wide = op >= OpI64Eq;
            const int ra = useGp(a, kS0);
            if (hasImm) {
                const std::int64_t v = std::int64_t(imm);
                if (v >= 0)
                    as.cmpImm(wide, ra, std::uint32_t(v));
                else
                    as.cmnImm(wide, ra, std::uint32_t(-v));
            } else {
                as.cmp(wide, ra, useGp(b, kS1));
            }
            return kIntConds[op - (wide ? OpI64Eq : OpI32Eq)];
        }
        const bool dbl = op >= OpF64Eq;
        const int ra = useFp(a, kFS0);
        as.fcmp(dbl, ra, useFp(b, kFS1));
        return kFloatConds[op - (dbl ? OpF64Eq : OpF32Eq)];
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
        int reg = 0;
        for (const HelperArg& a : args) {
            if (a.kind == HelperArg::Inst)
                mv.pm.add(reg, kInst);
            else if (a.kind == HelperArg::Value)
                addMove(mv, reg, std::uint32_t(a.v));
            else
                imms.emplace_back(reg, a.v);
            ++reg;
        }
        runMoves(mv);
        for (auto& i : imms)
            as.movImm(true, i.first, i.second);
        as.movImm(true, kS0, std::uint64_t(reinterpret_cast<std::uintptr_t>(fn)));
        as.blr(kS0);
        if (result && wanted(result)) {
            const int rd = defGp(result);
            as.mov(is64(g.nodes[result].type), rd, 0);  // a 32-bit result: the high half is not defined by the C++ side
            doneGp(result, rd);
        }
    }

    /// Calls the function whose FuncRef is in x16, which may run in another instance.
    void crossCall(bool mayBeSame)
    {
        as.ldr(true, kS1, kS0, kRefInstance);
        as.ldr(true, kS0, kS0, kRefEntry);
        if (mayBeSame) {
            auto slow = std::make_shared<Label>();
            auto back = std::make_shared<Label>();
            as.cmp(true, kS1, kInst);
            jmp(NE, *slow);
            as.blr(kS0);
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
        frameGp(false, kInst, savedInst);
        as.ldr(true, kTmp, kInst, kInstStackLimit);
        as.str(true, kTmp, kS1, kInstStackLimit);
        as.mov(true, kInst, kS1);
        as.ldr(true, kMem, kInst, kInstMemBase);
        as.blr(kS0);
        frameGp(true, kInst, savedInst);
        as.ldr(true, kMem, kInst, kInstMemBase);
    }

    void call(std::uint32_t id, const Node& n)
    {
        const bool indirect = n.op == OpCallIndirect;
        const std::uint32_t typeIndex = indirect ? std::uint32_t(n.imm) : m.funcTypes[std::uint32_t(n.imm)];
        const FuncType& t = m.types[typeIndex];
        std::vector<ArgLoc> locs;
        assignLocs(t.params, locs);
        Moves mv;
        for (std::uint32_t i = 0; i < n.d; ++i) {
            const ArgLoc& l = locs[i];
            addMove(mv, l.stack ? kLocOut + l.index : l.fp ? kLocFp + l.index : std::int64_t(l.index), g.extra[n.aux + i]);
        }
        if (indirect)
            addMove(mv, kS1, n.a);
        runMoves(mv);

        if (indirect) {
            const std::uint32_t table = std::uint32_t(n.imm >> 32);
            if (table == 0) {
                as.ldr(true, kS0, kInst, kInstTable0);
            } else {
                as.ldr(true, kS0, kInst, kInstTables);
                as.ldr(true, kS0, kS0, table * 8);
            }
            as.ldr(false, kTmp, kS0, kTableSize);
            as.cmp(false, kS1, kTmp);
            jmp(HS, trap(Trap::TableOutOfBounds));
            as.ldr(true, kS0, kS0, kTableElems);
            as.memReg(3, Asm::Load, kS0, kS0, kS1, true, true);
            jz(true, kS0, trap(Trap::UninitializedElement));
            as.ldr(false, kTmp, kS0, kRefTypeId);
            const std::uint32_t want = m.typeIds[typeIndex];
            if (want < 4096) {
                as.cmpImm(false, kTmp, want);
            } else {
                as.movImm(false, kS1, want);
                as.cmp(false, kTmp, kS1);
            }
            jmp(NE, trap(Trap::IndirectCallTypeMismatch));
            crossCall(true);
        } else {
            const std::uint32_t f = std::uint32_t(n.imm);
            if (f < m.numImportedFuncs) {
                as.ldr(true, kS0, kInst, kInstFuncs);
                if (Asm::fitsScaled(3, std::uint64_t(f) * 8)) {
                    as.ldr(true, kS0, kS0, f * 8);
                } else {
                    as.movImm(true, kS1, std::uint64_t(f) * 8);
                    as.memReg(3, Asm::Load, kS0, kS0, kS1);
                }
                crossCall(false);
            } else if (f == g.funcIndex) {
                // bl to the start of this function
                Label self;
                self.at = 0;
                as.b(self);
                as.code.back() |= 0x80000000u;
            } else {
                const std::uint32_t defined = f - m.numImportedFuncs;
                as.blFar(code.entries[defined] ? code.entries[defined] : code.stub(defined));
            }
        }

        // The results, to the places of the call node and the Result nodes after it.
        if (t.results.empty())
            return;
        assignLocs(t.results, locs);
        Moves back;
        const auto from = [&](std::uint32_t k) {
            const ArgLoc& l = locs[k];
            return l.stack ? kLocOut + l.index : l.fp ? kLocFp + l.index : std::int64_t(l.index);
        };
        if (wanted(id))
            back.pm.add(locOf(id), from(0));
        for (std::uint32_t k = id + 1; k < g.nodes.size() && g.nodes[k].op == OpResult && g.nodes[k].a == id; ++k)
            if (wanted(k) && !(g.nodes[k].flags & kDead))
                back.pm.add(locOf(k), from(std::uint32_t(g.nodes[k].imm)));
        runMoves(back);
    }

    // ------------------------------------------------------------ nodes ---

    void intBinary(std::uint32_t id, const Node& n, bool wide, unsigned rel)
    {
        const int ra = useGp(n.a, kS0);
        const int rd = defGp(id);
        const bool imm = n.flags & kImm;
        const std::int64_t v = std::int64_t(n.imm);
        const unsigned bits = wide ? 64 : 32;
        switch (rel) {
            case 0: case 1: {
                if (imm) {
                    const bool subtract = (rel == 1) != (!fitsAddImm(std::uint64_t(v)));
                    const std::uint32_t mag = std::uint32_t(fitsAddImm(std::uint64_t(v)) ? v : -v);
                    if (subtract)
                        as.subImm(wide, rd, ra, mag);
                    else
                        as.addImm(wide, rd, ra, mag);
                } else {
                    as.addSubReg(wide, rel == 1, false, rd, ra, useGp(n.b, kS1), 0, (n.flags & kShifted) ? unsigned(n.imm) : 0);
                }
                break;
            }
            case 2: as.mul(wide, rd, ra, useGp(n.b, kS1)); break;
            case 3: case 4: case 5: case 6: {
                const Node& kb = g.nodes[n.b];
                const bool known = kb.flags & kRemat;
                const std::int64_t kv = kb.op == OpConstI64 ? std::int64_t(kb.imm) : std::int64_t(std::int32_t(std::uint32_t(kb.imm)));
                const int rb = useGp(n.b, kS1);
                if (!known || kv == 0)
                    jz(wide, rb, trap(Trap::IntegerDivideByZero));
                if (rel == 3 && (!known || kv == -1)) {
                    // The one quotient that does not fit: the least value by -1.
                    as.cmnImm(wide, rb, 1);
                    as.ccmpImm(wide, ra, 1, 0, EQ);
                    jmp(VS, trap(Trap::IntegerOverflow));
                }
                if (rel == 3) {
                    as.sdiv(wide, rd, ra, rb);
                } else if (rel == 4) {
                    as.udiv(wide, rd, ra, rb);
                } else {
                    if (rel == 5)
                        as.sdiv(wide, kTmp, ra, rb);
                    else
                        as.udiv(wide, kTmp, ra, rb);
                    as.msub(wide, rd, kTmp, rb, ra);
                }
                break;
            }
            case 7: case 8: case 9: {
                const unsigned opc = rel == 7 ? 0 : rel == 8 ? 1 : 2;
                std::uint32_t enc;
                if (imm) {
                    logicalImm(wide ? n.imm : std::uint32_t(n.imm), bits, enc);
                    as.logicImm(wide, opc, rd, ra, enc);
                } else {
                    as.logicReg(wide, opc, rd, ra, useGp(n.b, kS1), false, (n.flags & kShifted) ? unsigned(n.imm) : 0);
                }
                break;
            }
            case 10: case 11: case 12: {
                const unsigned kind = rel == 10 ? 0 : rel == 11 ? 2 : 1;  // shl, shr_s, shr_u
                if (imm)
                    as.shiftImm(wide, kind, rd, ra, unsigned(n.imm) & (bits - 1));
                else
                    as.shiftReg(wide, kind, rd, ra, useGp(n.b, kS1));
                break;
            }
            case 13:
                if (imm) {
                    as.shiftImm(wide, 3, rd, ra, (bits - unsigned(n.imm)) & (bits - 1));
                } else {
                    as.neg(wide, kTmp, useGp(n.b, kS1));
                    as.shiftReg(wide, 3, rd, ra, kTmp);
                }
                break;
            default:
                if (imm)
                    as.shiftImm(wide, 3, rd, ra, unsigned(n.imm) & (bits - 1));
                else
                    as.shiftReg(wide, 3, rd, ra, useGp(n.b, kS1));
        }
        doneGp(id, rd);
    }

    /// float to integer, trapping when the value does not fit.
    void truncTrap(std::uint32_t id, const Node& n, bool dbl, bool wide, bool isUnsigned)
    {
        const int va = useFp(n.a, kFS0);
        const int rd = defGp(id);
        as.fcvtz(dbl, wide, isUnsigned, rd, va);
        auto slow = std::make_shared<Label>();
        auto back = std::make_shared<Label>();
        // The conversion saturates: only a result at an end of the range can be wrong.
        if (isUnsigned) {
            as.subImm(wide, kS1, rd, 1);
            as.cmnImm(wide, kS1, 3);
            jmp(HS, *slow);
        } else {
            // A NaN converts to 0, so that is one more test.
            as.fcmp(dbl, va, va);
            as.ccmpImm(wide, rd, 1, 1, VC);
            as.ccmnImm(wide, rd, 1, 1, VC);
            jmp(VS, *slow);
        }
        as.bind(*back);
        deferred.push_back([this, slow, back, va, dbl, wide, isUnsigned] {
            as.bind(*slow);
            as.fcmp(dbl, va, va);
            jmp(VS, trap(Trap::InvalidConversionToInteger));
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
            const auto constant = [&](double v) {
                std::uint64_t bits;
                if (dbl) {
                    std::memcpy(&bits, &v, 8);
                } else {
                    const float f = float(v);
                    std::uint32_t b32;
                    std::memcpy(&b32, &f, 4);
                    bits = b32;
                }
                as.movImm(dbl, kS1, bits);
                as.fmovFromGp(dbl, kFS1, kS1);
            };
            constant(lo);
            as.fcmp(dbl, va, kFS1);
            jmp(loOpen ? LS : MI, trap(Trap::IntegerOverflow));
            constant(hi);
            as.fcmp(dbl, va, kFS1);
            jmp(GE, trap(Trap::IntegerOverflow));
            jmp(*back);
        });
        doneGp(id, rd);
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
                as.fmovFromGp(op == OpConstF64, vd, kS0);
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
                if (n.flags & kFused) {
                    const std::uint16_t cmp = std::uint16_t(g.extra[n.aux + 2]);
                    if (cmp == OpI32Eqz || cmp == OpI64Eqz) {
                        const int r = useGp(n.a, kS0);
                        if (toElse)
                            jnz(cmp == OpI64Eqz, r, away);
                        else
                            jz(cmp == OpI64Eqz, r, away);
                    } else {
                        const Cond c = compare(cmp, n.a, n.b, n.flags & kImm, n.imm);
                        jmp(toElse ? invert(c) : c, away);
                    }
                } else {
                    const int r = useGp(n.a, kS0);
                    if (toElse)
                        jz(false, r, away);
                    else
                        jnz(false, r, away);
                }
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
                if (count < 4096) {
                    as.cmpImm(false, r, count);
                } else {
                    as.movImm(false, kS1, count);
                    as.cmp(false, r, kS1);
                }
                jmp(HS, fallback);
                Label table;
                as.adr(kS1, table);
                as.addUxtw(kS1, kS1, r, 2);
                as.br(kS1);
                as.bind(table);
                for (std::uint32_t i = 0; i < count; ++i)
                    jmp(labels[target(g.extra[n.aux + i])]);
                return;
            }
            case OpReturn: {
                std::vector<ArgLoc> locs;
                assignLocs(g.sig->results, locs);
                Moves mv;
                for (std::uint32_t i = 0; i < n.d; ++i) {
                    const ArgLoc& l = locs[i];
                    addMove(mv, l.stack ? kLocIn + l.index : l.fp ? kLocFp + l.index : std::int64_t(l.index), g.extra[n.aux + i]);
                }
                runMoves(mv);
                if (savedGp.empty() && savedFp.empty()) {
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
                Cond c = NE;
                if (n.flags & kFused) {
                    c = compare(std::uint16_t(n.aux), n.c, n.d, n.flags & kImm, n.imm);
                } else {
                    as.cmpImm(false, useGp(n.c, kS0), 0);
                }
                if (fp) {
                    const int va = useFp(n.a, kFS0), vb = useFp(n.b, kFS1);
                    const int vd = defFp(id);
                    as.fcsel(true, vd, va, vb, c);
                    doneFp(id, vd);
                } else {
                    const int ra = useGp(n.a, kS0), rb = useGp(n.b, kS1);
                    const int rd = defGp(id);
                    as.csel(true, rd, ra, rb, c);
                    doneGp(id, rd);
                }
                return;
            }
            case OpGlobalGet: case OpGlobalSet: {
                const std::uint32_t x = std::uint32_t(n.imm);
                const std::uint8_t type = std::uint8_t(m.globals[x].type.type);
                const bool fp = isFloatType(type);
                // A global of this module is in the instance; an imported one behind a pointer.
                int base = kInst;
                std::uint32_t offset = std::uint32_t(sizeof(InstanceData)) + (x - m.numImportedGlobals) * 8;
                if (x < m.numImportedGlobals || !Asm::fitsScaled(3, offset)) {
                    as.ldr(true, kTmp, kInst, kInstGlobalPtrs);
                    if (Asm::fitsScaled(3, std::uint64_t(x) * 8)) {
                        as.ldr(true, kTmp, kTmp, x * 8);
                    } else {
                        as.movImm(true, kS0, std::uint64_t(x) * 8);
                        as.memReg(3, Asm::Load, kTmp, kTmp, kS0);
                    }
                    base = kTmp;
                    offset = 0;
                }
                const unsigned size = is64(type) ? 3 : 2;
                if (op == OpGlobalGet) {
                    if (fp) {
                        const int vd = defFp(id);
                        as.fmemImm(size, true, vd, base, offset);
                        doneFp(id, vd);
                    } else {
                        const int rd = defGp(id);
                        as.memImm(size, Asm::Load, rd, base, offset);
                        doneGp(id, rd);
                    }
                } else if (fp) {
                    as.fmemImm(size, false, useFp(n.a, kFS0), base, offset);
                } else {
                    as.memImm(size, Asm::Store, useGpZr(n.a, kS0), base, offset);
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
                as.ldr(true, rd, kInst, kInstMemSize);
                as.shiftImm(true, 1, rd, rd, 16);
                doneGp(id, rd);
                return;
            }
            case OpMemoryGrow:
                helper(reinterpret_cast<const void*>(&rtMemoryGrow), {{HelperArg::Inst, 0}, {HelperArg::Value, n.a}}, id);
                return;
            case OpRefIsNull: {
                const int ra = useGp(n.a, kS0);
                const int rd = defGp(id);
                as.cmpImm(true, ra, 0);
                as.cset(rd, EQ);
                doneGp(id, rd);
                return;
            }
            case OpRefFunc: {
                const int rd = defGp(id);
                as.ldr(true, rd, kInst, kInstFuncs);
                if (Asm::fitsScaled(3, n.imm * 8)) {
                    as.ldr(true, rd, rd, std::uint32_t(n.imm) * 8);
                } else {
                    as.movImm(true, kS1, n.imm * 8);
                    as.memReg(3, Asm::Load, rd, rd, kS1);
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
                as.ldr(true, rd, kInst, kInstTables);
                if (Asm::fitsScaled(3, n.imm * 8)) {
                    as.ldr(true, rd, rd, std::uint32_t(n.imm) * 8);
                } else {
                    as.movImm(true, kS1, n.imm * 8);
                    as.memReg(3, Asm::Load, rd, rd, kS1);
                }
                as.ldr(false, rd, rd, kTableSize);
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
            const MemLoad& info = kLoads[op - OpLoadFirst];
            if (info.fp) {
                const int vd = defFp(id);
                access(n, info, vd);
                doneFp(id, vd);
            } else {
                const int rd = defGp(id);
                access(n, info, rd);
                doneGp(id, rd);
            }
            return;
        }
        if (isStoreOp(op)) {
            const MemLoad& info = kStores[op - OpStoreFirst];
            access(n, info, info.fp ? useFp(n.b, kFS1) : useGpZr(n.b, kS1));
            return;
        }
        numeric(id, n);
    }

    void numeric(std::uint32_t id, const Node& n)
    {
        const std::uint16_t op = n.op;
        if (op == OpI32Eqz || op == OpI64Eqz || isIntCompare(op) || isFloatCompare(op)) {
            const Cond c = compare(op, n.a, n.b, n.flags & kImm, n.imm);
            const int rd = defGp(id);
            as.cset(rd, c);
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
            switch (op) {
                case OpI32Clz: case OpI64Clz: as.clz(wide, rd, ra); break;
                case OpI32Ctz: case OpI64Ctz:
                    as.rbit(wide, rd, ra);
                    as.clz(wide, rd, rd);
                    break;
                case OpI32Popcnt: case OpI64Popcnt:
                    as.fmovFromGp(wide, kFS1, ra);
                    as.cnt8(kFS1, kFS1);
                    as.addv8(kFS1, kFS1);
                    as.fmovToGp(false, rd, kFS1);
                    break;
                case OpI32WrapI64: as.mov(false, rd, ra); break;
                case OpI64ExtendI32S: as.sxtw(rd, ra); break;
                case OpI64ExtendI32U: as.mov(false, rd, ra); break;
                case OpI32Extend8S: as.sxtb(false, rd, ra); break;
                case OpI32Extend16S: as.sxth(false, rd, ra); break;
                case OpI64Extend8S: as.sxtb(true, rd, ra); break;
                case OpI64Extend16S: as.sxth(true, rd, ra); break;
                case OpI64Extend32S: as.sxtw(rd, ra); break;
                default: as.brk(1);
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
                std::uint32_t enc;
                as.fmovToGp(dbl, kS0, va);
                as.fmovToGp(dbl, kS1, vb);
                logicalImm(dbl ? 0x7FFFFFFFFFFFFFFFull : 0x7FFFFFFFull, dbl ? 64 : 32, enc);
                as.logicImm(dbl, 0, kS0, kS0, enc);
                logicalImm(dbl ? 0x8000000000000000ull : 0x80000000ull, dbl ? 64 : 32, enc);
                as.logicImm(dbl, 0, kS1, kS1, enc);
                as.logicReg(dbl, 1, kS0, kS0, kS1);
                as.fmovFromGp(dbl, vd, kS0);
                doneFp(id, vd);
                return;
            }
            if (sig.b) {
                const int vb = useFp(n.b, kFS1);
                const int vd = defFp(id);
                unsigned f = 0;
                switch (op) {
                    case OpF32Add: case OpF64Add: f = 2; break;
                    case OpF32Sub: case OpF64Sub: f = 3; break;
                    case OpF32Mul: case OpF64Mul: f = 0; break;
                    case OpF32Div: case OpF64Div: f = 1; break;
                    case OpF32Min: case OpF64Min: f = 5; break;
                    default: f = 4;
                }
                as.f2(dbl, f, vd, va, vb);
                doneFp(id, vd);
                return;
            }
            const int vd = defFp(id);
            switch (op) {
                case OpF32Abs: case OpF64Abs: as.f1(dbl, 1, vd, va); break;
                case OpF32Neg: case OpF64Neg: as.f1(dbl, 2, vd, va); break;
                case OpF32Sqrt: case OpF64Sqrt: as.f1(dbl, 3, vd, va); break;
                case OpF32Nearest: case OpF64Nearest: as.f1(dbl, 8, vd, va); break;
                case OpF32Ceil: case OpF64Ceil: as.f1(dbl, 9, vd, va); break;
                case OpF32Floor: case OpF64Floor: as.f1(dbl, 10, vd, va); break;
                case OpF32Trunc: case OpF64Trunc: as.f1(dbl, 11, vd, va); break;
                case OpF32DemoteF64: as.fcvtToSingle(vd, va); break;
                case OpF64PromoteF32: as.fcvtToDouble(vd, va); break;
                default: as.brk(2);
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
                    as.fmovToGp(wide, rd, va);
                    doneGp(id, rd);
                    return;
                }
                case OpI32TruncF32S: case OpI32TruncF64S: case OpI64TruncF32S: case OpI64TruncF64S: truncTrap(id, n, dbl, wide, false); return;
                case OpI32TruncF32U: case OpI32TruncF64U: case OpI64TruncF32U: case OpI64TruncF64U: truncTrap(id, n, dbl, wide, true); return;
                default: {
                    // the saturating conversions: what the instruction does
                    const bool isUnsigned = ((op - OpI32TruncSatF32S) & 1) != 0;
                    const int va = useFp(n.a, kFS0);
                    const int rd = defGp(id);
                    as.fcvtz(dbl, wide, isUnsigned, rd, va);
                    doneGp(id, rd);
                    return;
                }
            }
        }
        // integer to float
        const bool dbl = sig.r == kF64, wide = sig.a == kI64;
        const int ra = useGp(n.a, kS0);
        const int vd = defFp(id);
        switch (op) {
            case OpF32ReinterpretI32: case OpF64ReinterpretI64: as.fmovFromGp(wide, vd, ra); break;
            case OpF32ConvertI32S: case OpF32ConvertI64S: case OpF64ConvertI32S: case OpF64ConvertI64S: as.scvtf(dbl, wide, false, vd, ra); break;
            default: as.scvtf(dbl, wide, true, vd, ra);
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
        for (int r = 19; r <= 26; ++r)
            if (al.gpUsed >> r & 1)
                savedGp.push_back(r);
        for (int r = 8; r <= 15; ++r)
            if (al.fpUsed >> r & 1)
                savedFp.push_back(r);
        linkBase = outSlots * 8;
        savedInst = linkBase + 16;
        csBase = savedInst + (crossCalls ? 8 : 0);
        slotBase = csBase + 8 * std::uint32_t(savedGp.size() + savedFp.size());
        const std::uint64_t size = (std::uint64_t(slotBase) + 8 * std::uint64_t(al.numSlots) + 15) & ~std::uint64_t(15);
        if (size >= (1u << 24))
            throw BranchOutOfRange();  // no code for a frame this large
        frameSize = std::uint32_t(size);
    }

    void calleeSaved(bool load)
    {
        std::uint32_t at = csBase;
        for (std::size_t i = 0; i < savedGp.size(); at += 8, ++i) {
            if (i + 1 < savedGp.size() && at <= 496) {
                if (load)
                    as.ldp(savedGp[i], savedGp[i + 1], SP, std::int32_t(at));
                else
                    as.stp(savedGp[i], savedGp[i + 1], SP, std::int32_t(at));
                at += 8;
                ++i;
            } else {
                frameGp(load, savedGp[i], at);
            }
        }
        for (std::size_t i = 0; i < savedFp.size(); at += 8, ++i) {
            if (i + 1 < savedFp.size() && at <= 496) {
                if (load)
                    as.fldp(savedFp[i], savedFp[i + 1], SP, std::int32_t(at));
                else
                    as.fstp(savedFp[i], savedFp[i + 1], SP, std::int32_t(at));
                at += 8;
                ++i;
            } else {
                frameFp(load, savedFp[i], at);
            }
        }
    }

    void leave()
    {
        calleeSaved(true);
        if (linkBase == 0 && frameSize <= 504) {
            as.ldpPost(FP, LR, SP, std::int32_t(frameSize));
        } else {
            if (linkBase <= 504) {
                as.ldp(FP, LR, SP, std::int32_t(linkBase));
            } else {
                as.ldr(true, FP, SP, linkBase);
                as.ldr(true, LR, SP, linkBase + 8);
            }
            as.addImm(true, SP, SP, frameSize);
        }
        as.ret();
    }

    void function()
    {
        layoutFrame();
        const bool check = calls || frameSize > 1024;
        const auto link = [&] {
            if (linkBase <= 504) {
                as.stp(FP, LR, SP, std::int32_t(linkBase));
            } else {
                as.str(true, FP, SP, linkBase);
                as.str(true, LR, SP, linkBase + 8);
            }
            as.addImm(true, FP, SP, linkBase);
        };
        if (frameSize <= 4096) {
            // A small frame: made first, then compared with the limit of the stack (there is room below the limit).
            if (linkBase == 0 && frameSize <= 504) {
                as.stpPre(FP, LR, SP, -std::int32_t(frameSize));
                as.movSp(FP, SP);
            } else {
                as.subImm(true, SP, SP, frameSize);
                link();
            }
            if (check) {
                as.ldr(true, kS0, kInst, kInstStackLimit);
                as.addSubExt(true, true, ZR, SP, kS0);
                jmp(LO, trap(Trap::StackExhausted));
            }
        } else {
            as.ldr(true, kS0, kInst, kInstStackLimit);
            as.subImm(true, kS1, SP, frameSize);
            as.cmp(true, kS1, kS0);
            jmp(LO, trap(Trap::StackExhausted));
            as.movSp(SP, kS1);
            link();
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
                const ArgLoc& l = locs[std::size_t(n.imm)];
                mv.pm.add(locOf(i), l.stack ? kLocIn + l.index : l.fp ? kLocFp + l.index : std::int64_t(l.index));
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
            if (!epilogue.uses.empty() && epilogue.uses.back() + 1 == as.here() && as.code.back() == 0x14000000u) {
                epilogue.uses.pop_back();
                as.code.pop_back();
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
            as.movz(false, 0, std::uint32_t(t));
            as.movImm(true, kS0, std::uint64_t(reinterpret_cast<std::uintptr_t>(&rtRaise)));
            as.br(kS0);
        }
    }
};

// ------------------------------------------------------------- placement ---

/// Copies the code to `region` at `used`. Null when there is no room, or a branch does not reach.
void* place(CodeRegion& region, std::size_t& used, Asm& as)
{
    const std::size_t bytes = as.code.size() * 4;
    if (used + bytes > region.bytes || !codeRegionCommit(region, used + bytes))
        return nullptr;
    std::uint8_t* rx = region.rx + used;
    for (const Asm::Far& f : as.fars) {
        const std::intptr_t delta = (static_cast<const std::uint8_t*>(f.target) - (rx + std::size_t(f.at) * 4)) / 4;
        if (delta < -(1 << 25) || delta >= (1 << 25))
            return nullptr;
        as.code[f.at] |= std::uint32_t(delta) & 0x03FFFFFFu;
    }
    {
        const CodeWrite writing;
        std::memcpy(region.rw + used, as.code.data(), bytes);
    }
    flushCode(rx, bytes);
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
    void (*unwind)(int, void*, void*) = nullptr;
};
Thunks& thunks()
{
    static Thunks* t = [] {
        Thunks* made = new Thunks();
        if (codeRegionCreate(std::size_t(4) << 20, made->region)) {
            Asm as;
            as.movSp(SP, 1);
            as.br(2);
            made->unwind = reinterpret_cast<void (*)(int, void*, void*)>(place(made->region, made->used, as));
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
    as.stpPre(FP, LR, SP, -176);
    as.movSp(FP, SP);
    for (int i = 0; i < 5; ++i)
        as.stp(19 + 2 * i, 20 + 2 * i, SP, 16 + 16 * i);
    for (int i = 0; i < 4; ++i)
        as.fstp(8 + 2 * i, 9 + 2 * i, SP, 96 + 16 * i);
    as.str(true, 2, SP, 160);
    if (out)
        as.subImm(true, SP, SP, out);
    as.movSp(kS0, SP);
    as.str(true, kS0, 3, 0);
    Label resume;
    as.adr(kS0, resume);
    as.str(true, kS0, 3, 8);
    as.mov(true, kS0, 0);
    as.mov(true, kInst, 1);
    as.ldr(true, kMem, kInst, kInstMemBase);
    as.mov(true, kS1, 2);
    for (std::size_t i = 0; i < pl.size(); ++i) {
        if (!pl[i].stack)
            continue;
        as.memImm(is64(std::uint8_t(t.params[i])) ? 3 : 2, Asm::Load, 9, kS1, std::uint32_t(i) * 8);
        as.str(true, 9, SP, pl[i].index * 8);
    }
    for (std::size_t i = 0; i < pl.size(); ++i) {
        if (pl[i].stack)
            continue;
        const unsigned size = is64(std::uint8_t(t.params[i])) ? 3 : 2;
        if (pl[i].fp)
            as.fmemImm(size, true, int(pl[i].index), kS1, std::uint32_t(i) * 8);
        else
            as.memImm(size, Asm::Load, int(pl[i].index), kS1, std::uint32_t(i) * 8);
    }
    as.blr(kS0);
    as.ldr(true, kS1, SP, out + 160);
    for (std::size_t i = 0; i < rl.size(); ++i) {
        if (rl[i].stack) {
            as.ldr(true, 9, SP, rl[i].index * 8);
            as.str(true, 9, kS1, std::uint32_t(i) * 8);
        } else if (rl[i].fp) {
            as.fmemImm(3, false, int(rl[i].index), kS1, std::uint32_t(i) * 8);
        } else {
            as.str(true, int(rl[i].index), kS1, std::uint32_t(i) * 8);
        }
    }
    // Compiled functions put back what they use of the callee-saved registers: only x27 and x28 are this stub's own.
    as.movz(false, 0, 0);
    if (out)
        as.addImm(true, SP, SP, out);
    as.ldp(27, 28, SP, 16 + 16 * 4);
    as.ldpPost(FP, LR, SP, 176);
    as.ret();
    // A trap comes here from any depth.
    as.bind(resume);
    if (out)
        as.addImm(true, SP, SP, out);
    for (int i = 0; i < 5; ++i)
        as.ldp(19 + 2 * i, 20 + 2 * i, SP, 16 + 16 * i);
    for (int i = 0; i < 4; ++i)
        as.fldp(8 + 2 * i, 9 + 2 * i, SP, 96 + 16 * i);
    as.ldpPost(FP, LR, SP, 176);
    as.ret();
    Thunks& th = thunks();
    return place(th.region, th.used, as);
}

/// What compiled code calls for a host function of type `t`: x27 is the function's HostData.
void* makeHost(const FuncType& t)
{
    Asm as;
    std::vector<ArgLoc> pl, rl;
    assignLocs(t.params, pl);
    assignLocs(t.results, rl);
    const std::uint32_t frame = align16(std::uint32_t(std::max<std::size_t>(std::max(pl.size(), rl.size()), 1)) * 8);
    as.stpPre(FP, LR, SP, -16);
    as.movSp(FP, SP);
    as.subImm(true, SP, SP, frame);
    for (std::size_t i = 0; i < pl.size(); ++i) {
        if (pl[i].stack) {
            as.ldr(true, kS0, SP, frame + 16 + pl[i].index * 8);
            as.str(true, kS0, SP, std::uint32_t(i) * 8);
        } else if (pl[i].fp) {
            as.fmemImm(3, false, int(pl[i].index), SP, std::uint32_t(i) * 8);
        } else {
            as.str(true, int(pl[i].index), SP, std::uint32_t(i) * 8);
        }
    }
    as.mov(true, 0, kInst);
    as.movSp(1, SP);
    as.movImm(true, kS0, std::uint64_t(reinterpret_cast<std::uintptr_t>(&rtCallHost)));
    as.blr(kS0);
    for (std::size_t i = 0; i < rl.size(); ++i) {
        const unsigned size = is64(std::uint8_t(t.results[i])) ? 3 : 2;
        if (rl[i].stack) {
            as.memImm(size, Asm::Load, kS0, SP, std::uint32_t(i) * 8);
            as.str(true, kS0, SP, frame + 16 + rl[i].index * 8);
        } else if (rl[i].fp) {
            as.fmemImm(size, true, int(rl[i].index), SP, std::uint32_t(i) * 8);
        } else {
            as.memImm(size, Asm::Load, int(rl[i].index), SP, std::uint32_t(i) * 8);
        }
    }
    as.movSp(SP, FP);
    as.ldpPost(FP, LR, SP, 16);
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

void rtCallHost(InstanceData* host, Val* slots)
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

void* rtCompile(InstanceData* inst, std::uint32_t index)
{
    const ModuleData& m = *inst->module;
    jitCompile(m, index);
    void* entry = m.code->entries[index];
    if (!entry)
        jitRaise(int(Trap::OutOfMemory));
    return entry;
}

constexpr std::uint32_t kStubWords = 3;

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
    const std::size_t stubs = (n * kStubWords * 4 + 15) & ~std::size_t(15);
    constexpr std::size_t kMost = std::size_t(120) << 20;  // a branch reaches 128 MiB
    std::size_t want = stubs + 4096 + m.bytes.size() * 24;
    want = std::min((want + 65535) & ~std::size_t(65535), kMost);
    if (stubs + 4096 > want || !codeRegionCreate(want, code.region))
        return false;
    code.entries.assign(n, nullptr);
    code.used = stubs;

    // What a stub of a function that is not compiled yet goes to: keeps the arguments, has the function compiled, and
    // goes on into it.
    Asm as;
    as.stpPre(FP, LR, SP, -160);
    as.movSp(FP, SP);
    for (int i = 0; i < 4; ++i) {
        as.stp(2 * i, 2 * i + 1, SP, 16 + 16 * i);
        as.fstp(2 * i, 2 * i + 1, SP, 80 + 16 * i);
    }
    as.mov(true, 0, kInst);
    as.mov(false, 1, kS0);
    as.movImm(true, kS0, std::uint64_t(reinterpret_cast<std::uintptr_t>(&rtCompile)));
    as.blr(kS0);
    as.mov(true, kS0, 0);
    for (int i = 0; i < 4; ++i) {
        as.ldp(2 * i, 2 * i + 1, SP, 16 + 16 * i);
        as.fldp(2 * i, 2 * i + 1, SP, 80 + 16 * i);
    }
    as.ldpPost(FP, LR, SP, 160);
    as.br(kS0);
    code.lazyCommon = place(code.region, code.used, as);
    if (!code.lazyCommon)
        return false;

    auto* words = reinterpret_cast<std::uint32_t*>(code.region.rw);
    const CodeWrite writing;
    for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t* w = words + i * kStubWords;
        w[0] = 0x52800000u | std::uint32_t(i & 0xFFFF) << 5 | kS0;               // movz w16, #low
        w[1] = 0x72A00000u | std::uint32_t((i >> 16) & 0xFFFF) << 5 | kS0;       // movk w16, #high, lsl 16
        const std::intptr_t delta = (static_cast<std::uint8_t*>(code.lazyCommon) - (code.region.rx + (i * kStubWords + 2) * 4)) / 4;
        w[2] = 0x14000000u | (std::uint32_t(delta) & 0x03FFFFFFu);
    }
    flushCode(code.region.rx, stubs);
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
                al.hint[i] = std::int32_t(locs[std::size_t(g.nodes[i].imm)].index);
        // A value that a call or a return takes in a register wishes for that register; so do the inputs of a phi
        // that does.
        const auto wish = [&](std::uint32_t v, const ArgLoc& l) {
            if (l.stack || al.hint[v] >= 0)
                return;
            al.hint[v] = std::int32_t(l.index);
            const Node& n = g.nodes[v];
            if (n.op == OpPhi)
                for (std::uint32_t k = 0; k < n.d; ++k)
                    if (al.hint[g.extra[n.aux + k]] < 0)
                        al.hint[g.extra[n.aux + k]] = std::int32_t(l.index);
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
                        al.hint[i] = 0;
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
    for (int attempt = 0; attempt < 2; ++attempt) {
        Emitter e(g, al, m, code);
        e.far = attempt == 1;
        try {
            e.function();
        } catch (const BranchOutOfRange&) {
            continue;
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
                std::fwrite(e.as.code.data(), 4, e.as.code.size(), f);
                std::fclose(f);
            }
        }
        // The stub is now a branch to the code.
        std::uint8_t* stub = static_cast<std::uint8_t*>(code.stub(index));
        const std::intptr_t delta = (static_cast<std::uint8_t*>(entry) - stub) / 4;
        const std::uint32_t b = 0x14000000u | (std::uint32_t(delta) & 0x03FFFFFFu);
        {
            const CodeWrite writing;
            std::memcpy(code.region.rw + (stub - code.region.rx), &b, 4);
        }
        flushCode(stub, 4);
        code.entries[index] = entry;
        return;
    }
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
    const int r = reinterpret_cast<int (*)(void*, InstanceData*, Val*, Activation*)>(f->enter)(f->entry, f->instance, slots, &act);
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
    failed = reinterpret_cast<int (*)(void*, InstanceData*, Val*, Activation*)>(f->enter)(f->entry, f->instance, slots, &act);
    ts->inNative = false;
    ts->activation = nullptr;
    return true;
}

}  // namespace detail
}  // namespace wasm

#elif !(defined(__x86_64__) && WASM_ENABLE_JIT)  // no code generator for this machine (x64/codegen.cpp has x86-64's)

#include <cstdlib>

namespace wasm {
namespace detail {

bool jitAvailable() noexcept { return false; }
bool jitInitModule(const ModuleData&, CodeData&) { return false; }
void jitCompile(const ModuleData&, std::uint32_t) {}
void jitInvoke(FuncRef*, Val*) {}
bool jitInvokeInside(FuncRef*, Val*, int&) noexcept { return false; }
void* jitHostEntry(const FuncType&) { return nullptr; }
void jitRaise(int) { std::abort(); }

}  // namespace detail
}  // namespace wasm

#endif
