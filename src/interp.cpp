// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// The interpreter: a function's graph becomes a list of instructions on frame slots (every value has a slot, a join's
// phi is moves on the way in), and a loop runs them. It runs everywhere, and is what a machine without a code
// generator uses.
#include <cmath>

#include "ir.hpp"
#include "numeric.hpp"
#include "platform.hpp"
#include "regalloc.hpp"
#include "runtime.hpp"

namespace wasm {
namespace detail {

namespace {

enum IOp : std::uint16_t
{
    IMove = 0x200,   ///< dst = a
    IConst,          ///< dst = imm
    IJump,           ///< to instruction imm
    IJumpIf,         ///< when a
    IJumpIfNot,
    IRet,
    ITrap,           ///< imm: the trap
};

struct IInstr
{
    std::uint16_t op = 0;
    std::uint32_t dst = 0, a = 0, b = 0;
    std::uint64_t imm = 0;
};

constexpr std::uint32_t kNoSlot = 0xFFFFFFFFu;

}  // namespace

struct IFunc
{
    std::vector<IInstr> code;
    std::vector<std::uint32_t> extra;
    std::uint32_t frameSize = 0;
};

CodeData::~CodeData()
{
    for (IFunc* f : ifuncs)
        delete f;
    if (region.rx)
        faultRangeRemove(true, region.rx);
    codeRegionDestroy(region);
}

namespace {

struct Compiler
{
    const Graph& g;
    const Allocation& al;
    IFunc& f;
    std::vector<std::uint32_t> blockAt;  ///< by block: its first instruction
    struct Fix
    {
        std::uint32_t instr;
        std::uint32_t block;
        bool inExtra;
    };
    std::vector<Fix> fixes;
    std::uint32_t scratch = 0;

    std::uint32_t slot(std::uint32_t v) const { return slotOf(al.place[v]); }
    std::uint32_t slotOrNone(std::uint32_t v) const { return al.place[v] == kNoPlace ? kNoSlot : slotOf(al.place[v]); }

    IInstr& emit(std::uint16_t op, std::uint32_t dst = 0, std::uint32_t a = 0, std::uint32_t b = 0, std::uint64_t imm = 0)
    {
        IInstr i;
        i.op = op;
        i.dst = dst;
        i.a = a;
        i.b = b;
        i.imm = imm;
        f.code.push_back(i);
        return f.code.back();
    }
    void jumpTo(std::uint16_t op, std::uint32_t cond, std::uint32_t block)
    {
        fixes.push_back({std::uint32_t(f.code.size()), block, false});
        emit(op, 0, cond);
    }

    void phiMoves(std::uint32_t from, std::uint32_t to)
    {
        const Block& tb = g.blocks[to];
        if (tb.phis.empty())
            return;
        std::uint32_t k = 0;
        while (tb.preds[k] != from)
            ++k;
        ParallelMove pm;
        for (std::uint32_t phi : tb.phis)
            pm.add(slot(phi), slot(g.extra[g.nodes[phi].aux + k]));
        pm.resolve([&](std::int64_t) { return std::int64_t(scratch); },
                   [&](std::int64_t to_, std::int64_t from_) { emit(IMove, std::uint32_t(to_), std::uint32_t(from_)); });
    }

    void run()
    {
        scratch = al.numSlots;
        const std::uint32_t most = std::uint32_t(std::max(g.sig->params.size(), g.sig->results.size()));
        f.frameSize = std::max(al.numSlots + 1, most);
        blockAt.assign(g.blocks.size(), 0);
        for (std::size_t li = 0; li < g.layout.size(); ++li) {
            const std::uint32_t id = g.layout[li];
            const std::uint32_t next = li + 1 < g.layout.size() ? g.layout[li + 1] : 0xFFFFFFFFu;
            const Block& b = g.blocks[id];
            blockAt[id] = std::uint32_t(f.code.size());
            for (std::uint32_t i = b.first; i < b.end; ++i) {
                const Node& n = g.nodes[i];
                if (n.op == OpPhi || n.op == OpNop || (n.flags & kDead))
                    continue;
                node(id, i, n, next);
            }
        }
        for (const Fix& fx : fixes) {
            if (fx.inExtra)
                f.extra[fx.instr] = blockAt[fx.block];
            else
                f.code[fx.instr].imm = blockAt[fx.block];
        }
    }

    void node(std::uint32_t block, std::uint32_t id, const Node& n, std::uint32_t next)
    {
        switch (n.op) {
            case OpParam:
            case OpResult:
                return;
            case OpConstI32: case OpConstI64: case OpConstF32: case OpConstF64: case OpRefNull:
                emit(IConst, slot(id), 0, 0, n.imm);
                return;
            case OpJump: {
                const std::uint32_t target = std::uint32_t(n.imm);
                phiMoves(block, target);
                if (target != next)
                    jumpTo(IJump, 0, target);
                return;
            }
            case OpBranch: {
                const std::uint32_t t = g.extra[n.aux], e = g.extra[n.aux + 1];
                if (t == next) {
                    jumpTo(IJumpIfNot, slot(n.a), e);
                } else {
                    jumpTo(IJumpIf, slot(n.a), t);
                    if (e != next)
                        jumpTo(IJump, 0, e);
                }
                return;
            }
            case OpBrTable: {
                const std::uint32_t at = std::uint32_t(f.extra.size());
                for (std::uint32_t i = 0; i < n.d; ++i) {
                    fixes.push_back({std::uint32_t(f.extra.size()), g.extra[n.aux + i], true});
                    f.extra.push_back(0);
                }
                emit(OpBrTable, 0, slot(n.a), n.d, at);
                return;
            }
            case OpReturn: {
                ParallelMove pm;
                for (std::uint32_t i = 0; i < n.d; ++i)
                    pm.add(i, slot(g.extra[n.aux + i]));
                pm.resolve([&](std::int64_t) { return std::int64_t(scratch); },
                           [&](std::int64_t to, std::int64_t from) { emit(IMove, std::uint32_t(to), std::uint32_t(from)); });
                emit(IRet);
                return;
            }
            case OpUnreachable:
                emit(ITrap, 0, 0, 0, n.imm);
                return;
            case OpCall:
            case OpCallIndirect: {
                const FuncType& t = n.op == OpCall ? g.module->funcType(std::uint32_t(n.imm)) : g.module->types[std::uint32_t(n.imm)];
                const std::uint32_t at = std::uint32_t(f.extra.size());
                for (std::uint32_t i = 0; i < n.d; ++i)
                    f.extra.push_back(slot(g.extra[n.aux + i]));
                // The results: the call node, then the Result nodes that follow it.
                const std::uint32_t nresults = std::uint32_t(t.results.size());
                const std::uint32_t resultsAt = std::uint32_t(f.extra.size());
                f.extra.resize(f.extra.size() + nresults, kNoSlot);
                if (nresults)
                    f.extra[resultsAt] = slotOrNone(id);
                for (std::uint32_t k = id + 1; k < g.nodes.size() && g.nodes[k].op == OpResult && g.nodes[k].a == id; ++k)
                    f.extra[resultsAt + std::uint32_t(g.nodes[k].imm)] = slotOrNone(k);
                emit(n.op, n.op == OpCallIndirect ? slot(n.a) : 0, at, n.d | (nresults << 16), n.imm);
                return;
            }
            case OpSelect:
                emit(OpSelect, slot(id), slot(n.a), slot(n.b), slot(n.c));
                return;
            case OpMemoryInit: case OpMemoryCopy: case OpMemoryFill: case OpTableInit: case OpTableCopy: case OpTableFill:
                f.extra.push_back(slot(n.c));
                emit(n.op, std::uint32_t(f.extra.size() - 1), slot(n.a), slot(n.b), n.imm);
                return;
            default: break;
        }
        // The rest: a result and up to two operands.
        emit(n.op, n.type ? slot(id) : 0, n.a ? slot(n.a) : 0, n.b ? slot(n.b) : 0, n.imm);
    }
};

IFunc* compile(InstanceData* inst, std::uint32_t index)
{
    Graph g;
    buildGraph(*inst->module, index, g);
    cleanGraph(g);
    AllocConfig cfg;
    cfg.paramSlots = true;
    Allocation al;
    allocate(g, cfg, al);
    auto f = std::make_unique<IFunc>();
    Compiler c{g, al, *f, {}, {}, 0};
    c.run();
    return f.release();
}

template <class T>
inline T load(InstanceData* inst, std::uint32_t at, std::uint64_t offset)
{
    const std::uint64_t ea = std::uint64_t(at) + offset;
    if (ea + sizeof(T) > inst->memSize)
        trap(Trap::MemoryOutOfBounds);
    T v;
    std::memcpy(&v, inst->memBase + ea, sizeof(T));
    return v;
}
template <class T>
inline void store(InstanceData* inst, std::uint32_t at, std::uint64_t offset, T v)
{
    const std::uint64_t ea = std::uint64_t(at) + offset;
    if (ea + sizeof(T) > inst->memSize)
        trap(Trap::MemoryOutOfBounds);
    std::memcpy(inst->memBase + ea, &v, sizeof(T));
}

void callRef(FuncRef* ref, Val* frame);

void run(InstanceData* inst, const IFunc* f, Val* fp)
{
    const IInstr* const code = f->code.data();
    const std::uint32_t* const extra = f->extra.data();
    const IInstr* i = code;
    for (;; ++i) {
        Val& d = fp[i->dst];
        const Val& a = fp[i->a];
        const Val& b = fp[i->b];
        switch (i->op) {
            case IMove: d = a; break;
            case IConst: d.u64 = i->imm; break;
            case IJump: i = code + i->imm - 1; break;
            case IJumpIf:
                if (a.u32)
                    i = code + i->imm - 1;
                break;
            case IJumpIfNot:
                if (!a.u32)
                    i = code + i->imm - 1;
                break;
            case IRet: return;
            case ITrap: trap(Trap(i->imm));
            case OpBrTable: {
                const std::uint32_t n = i->b - 1;
                const std::uint32_t k = a.u32 < n ? a.u32 : n;
                i = code + extra[i->imm + k] - 1;
                break;
            }
            case OpCall:
            case OpCallIndirect: {
                FuncRef* ref;
                if (i->op == OpCall) {
                    ref = inst->funcs[std::uint32_t(i->imm)];
                } else {
                    const TableData* t = inst->tables[i->imm >> 32];
                    const std::uint32_t index = fp[i->dst].u32;
                    if (index >= t->size)
                        trap(Trap::TableOutOfBounds);
                    ref = static_cast<FuncRef*>(t->elems[index]);
                    if (!ref)
                        trap(Trap::UninitializedElement);
                    if (ref->typeId != inst->module->typeIds[std::uint32_t(i->imm)])
                        trap(Trap::IndirectCallTypeMismatch);
                }
                const std::uint32_t nargs = i->b & 0xFFFF, nresults = i->b >> 16;
                Val* callee = fp + f->frameSize;
                const std::uint32_t* slots = extra + i->a;
                for (std::uint32_t k = 0; k < nargs; ++k)
                    callee[k] = fp[slots[k]];
                callRef(ref, callee);
                slots += nargs;
                for (std::uint32_t k = 0; k < nresults; ++k)
                    if (slots[k] != kNoSlot)
                        fp[slots[k]] = callee[k];
                break;
            }
            case OpSelect: d = fp[i->imm].u32 ? a : b; break;
            case OpGlobalGet: d = *inst->globalPtrs[i->imm]; break;
            case OpGlobalSet: *inst->globalPtrs[i->imm] = a; break;
            case OpGlobalSetRef: rtGlobalSetRef(inst, std::uint32_t(i->imm), a.ref); break;
            case OpTableGet: d.u64 = 0; d.ref = rtTableGet(inst, std::uint32_t(i->imm), a.u32); break;
            case OpTableSet: rtTableSet(inst, std::uint32_t(i->imm), a.u32, b.ref); break;
            case 0x28: d.u64 = load<std::uint32_t>(inst, a.u32, i->imm); break;
            case 0x29: d.u64 = load<std::uint64_t>(inst, a.u32, i->imm); break;
            case 0x2A: d.u64 = load<std::uint32_t>(inst, a.u32, i->imm); break;
            case 0x2B: d.u64 = load<std::uint64_t>(inst, a.u32, i->imm); break;
            case 0x2C: d.u64 = std::uint32_t(std::int32_t(load<std::int8_t>(inst, a.u32, i->imm))); break;
            case 0x2D: d.u64 = load<std::uint8_t>(inst, a.u32, i->imm); break;
            case 0x2E: d.u64 = std::uint32_t(std::int32_t(load<std::int16_t>(inst, a.u32, i->imm))); break;
            case 0x2F: d.u64 = load<std::uint16_t>(inst, a.u32, i->imm); break;
            case 0x30: d.i64 = load<std::int8_t>(inst, a.u32, i->imm); break;
            case 0x31: d.u64 = load<std::uint8_t>(inst, a.u32, i->imm); break;
            case 0x32: d.i64 = load<std::int16_t>(inst, a.u32, i->imm); break;
            case 0x33: d.u64 = load<std::uint16_t>(inst, a.u32, i->imm); break;
            case 0x34: d.i64 = load<std::int32_t>(inst, a.u32, i->imm); break;
            case 0x35: d.u64 = load<std::uint32_t>(inst, a.u32, i->imm); break;
            case 0x36: store<std::uint32_t>(inst, a.u32, i->imm, b.u32); break;
            case 0x37: store<std::uint64_t>(inst, a.u32, i->imm, b.u64); break;
            case 0x38: store<std::uint32_t>(inst, a.u32, i->imm, b.u32); break;
            case 0x39: store<std::uint64_t>(inst, a.u32, i->imm, b.u64); break;
            case 0x3A: store<std::uint8_t>(inst, a.u32, i->imm, std::uint8_t(b.u32)); break;
            case 0x3B: store<std::uint16_t>(inst, a.u32, i->imm, std::uint16_t(b.u32)); break;
            case 0x3C: store<std::uint8_t>(inst, a.u32, i->imm, std::uint8_t(b.u64)); break;
            case 0x3D: store<std::uint16_t>(inst, a.u32, i->imm, std::uint16_t(b.u64)); break;
            case 0x3E: store<std::uint32_t>(inst, a.u32, i->imm, std::uint32_t(b.u64)); break;
            case OpMemorySize: d.u64 = std::uint32_t(inst->memSize >> 16); break;
            case OpMemoryGrow: d.u64 = std::uint32_t(rtMemoryGrow(inst, a.u32)); break;
            case OpRefIsNull: d.u64 = a.ref == nullptr; break;
            case OpRefFunc: d.u64 = 0; d.ref = inst->funcs[i->imm]; break;
            case OpMemoryInit: rtMemoryInit(inst, std::uint32_t(i->imm), a.u32, b.u32, fp[extra[i->dst]].u32); break;
            case OpDataDrop: rtDataDrop(inst, std::uint32_t(i->imm)); break;
            case OpMemoryCopy: rtMemoryCopy(inst, a.u32, b.u32, fp[extra[i->dst]].u32); break;
            case OpMemoryFill: rtMemoryFill(inst, a.u32, b.u32, fp[extra[i->dst]].u32); break;
            case OpTableInit:
                rtTableInit(inst, std::uint32_t(i->imm), std::uint32_t(i->imm >> 32), a.u32, b.u32, fp[extra[i->dst]].u32);
                break;
            case OpElemDrop: rtElemDrop(inst, std::uint32_t(i->imm)); break;
            case OpTableCopy:
                rtTableCopy(inst, std::uint32_t(i->imm), std::uint32_t(i->imm >> 32), a.u32, b.u32, fp[extra[i->dst]].u32);
                break;
            case OpTableGrow: d.u64 = std::uint32_t(rtTableGrow(inst, std::uint32_t(i->imm), a.ref, b.u32)); break;
            case OpTableSize: d.u64 = inst->tables[i->imm]->size; break;
            case OpTableFill: rtTableFill(inst, std::uint32_t(i->imm), a.u32, b.ref, fp[extra[i->dst]].u32); break;

#define I32(expr) d.u64 = std::uint32_t(expr); break
#define I64(expr) d.u64 = std::uint64_t(expr); break
#define F32(expr) { const float r_ = (expr); d.u64 = 0; d.f32 = r_; } break
#define F64(expr) d.f64 = (expr); break
            case OpI32Eqz: I32(a.u32 == 0);
            case OpI32Eq: I32(a.u32 == b.u32);
            case OpI32Ne: I32(a.u32 != b.u32);
            case OpI32LtS: I32(a.i32 < b.i32);
            case OpI32LtU: I32(a.u32 < b.u32);
            case OpI32GtS: I32(a.i32 > b.i32);
            case OpI32GtU: I32(a.u32 > b.u32);
            case OpI32LeS: I32(a.i32 <= b.i32);
            case OpI32LeU: I32(a.u32 <= b.u32);
            case OpI32GeS: I32(a.i32 >= b.i32);
            case OpI32GeU: I32(a.u32 >= b.u32);
            case OpI64Eqz: I32(a.u64 == 0);
            case OpI64Eq: I32(a.u64 == b.u64);
            case OpI64Ne: I32(a.u64 != b.u64);
            case OpI64LtS: I32(a.i64 < b.i64);
            case OpI64LtU: I32(a.u64 < b.u64);
            case OpI64GtS: I32(a.i64 > b.i64);
            case OpI64GtU: I32(a.u64 > b.u64);
            case OpI64LeS: I32(a.i64 <= b.i64);
            case OpI64LeU: I32(a.u64 <= b.u64);
            case OpI64GeS: I32(a.i64 >= b.i64);
            case OpI64GeU: I32(a.u64 >= b.u64);
            case OpF32Eq: I32(a.f32 == b.f32);
            case OpF32Ne: I32(a.f32 != b.f32);
            case OpF32Lt: I32(a.f32 < b.f32);
            case OpF32Gt: I32(a.f32 > b.f32);
            case OpF32Le: I32(a.f32 <= b.f32);
            case OpF32Ge: I32(a.f32 >= b.f32);
            case OpF64Eq: I32(a.f64 == b.f64);
            case OpF64Ne: I32(a.f64 != b.f64);
            case OpF64Lt: I32(a.f64 < b.f64);
            case OpF64Gt: I32(a.f64 > b.f64);
            case OpF64Le: I32(a.f64 <= b.f64);
            case OpF64Ge: I32(a.f64 >= b.f64);
            case OpI32Clz: I32(a.u32 ? __builtin_clz(a.u32) : 32);
            case OpI32Ctz: I32(a.u32 ? __builtin_ctz(a.u32) : 32);
            case OpI32Popcnt: I32(__builtin_popcount(a.u32));
            case OpI32Add: I32(a.u32 + b.u32);
            case OpI32Sub: I32(a.u32 - b.u32);
            case OpI32Mul: I32(a.u32 * b.u32);
            case OpI32DivS: I32(divS(a.i32, b.i32));
            case OpI32DivU: I32(divU(a.u32, b.u32));
            case OpI32RemS: I32(remS(a.i32, b.i32));
            case OpI32RemU: I32(remU(a.u32, b.u32));
            case OpI32And: I32(a.u32 & b.u32);
            case OpI32Or: I32(a.u32 | b.u32);
            case OpI32Xor: I32(a.u32 ^ b.u32);
            case OpI32Shl: I32(a.u32 << (b.u32 & 31));
            case OpI32ShrS: I32(a.i32 >> (b.u32 & 31));
            case OpI32ShrU: I32(a.u32 >> (b.u32 & 31));
            case OpI32Rotl: I32(rotl32(a.u32, b.u32));
            case OpI32Rotr: I32(rotr32(a.u32, b.u32));
            case OpI64Clz: I64(a.u64 ? __builtin_clzll(a.u64) : 64);
            case OpI64Ctz: I64(a.u64 ? __builtin_ctzll(a.u64) : 64);
            case OpI64Popcnt: I64(__builtin_popcountll(a.u64));
            case OpI64Add: I64(a.u64 + b.u64);
            case OpI64Sub: I64(a.u64 - b.u64);
            case OpI64Mul: I64(a.u64 * b.u64);
            case OpI64DivS: I64(divS(a.i64, b.i64));
            case OpI64DivU: I64(divU(a.u64, b.u64));
            case OpI64RemS: I64(remS(a.i64, b.i64));
            case OpI64RemU: I64(remU(a.u64, b.u64));
            case OpI64And: I64(a.u64 & b.u64);
            case OpI64Or: I64(a.u64 | b.u64);
            case OpI64Xor: I64(a.u64 ^ b.u64);
            case OpI64Shl: I64(a.u64 << (b.u64 & 63));
            case OpI64ShrS: I64(a.i64 >> (b.u64 & 63));
            case OpI64ShrU: I64(a.u64 >> (b.u64 & 63));
            case OpI64Rotl: I64(rotl64(a.u64, b.u64));
            case OpI64Rotr: I64(rotr64(a.u64, b.u64));
            case OpF32Abs: I32(a.u32 & 0x7FFFFFFFu);
            case OpF32Neg: I32(a.u32 ^ 0x80000000u);
            case OpF32Ceil: F32(fceil(a.f32));
            case OpF32Floor: F32(ffloor(a.f32));
            case OpF32Trunc: F32(ftrunc(a.f32));
            case OpF32Nearest: F32(fnearest(a.f32));
            case OpF32Sqrt: F32(std::sqrt(a.f32));
            case OpF32Add: F32(a.f32 + b.f32);
            case OpF32Sub: F32(a.f32 - b.f32);
            case OpF32Mul: F32(a.f32 * b.f32);
            case OpF32Div: F32(a.f32 / b.f32);
            case OpF32Min: F32(fmin(a.f32, b.f32));
            case OpF32Max: F32(fmax(a.f32, b.f32));
            case OpF32Copysign: I32((a.u32 & 0x7FFFFFFFu) | (b.u32 & 0x80000000u));
            case OpF64Abs: I64(a.u64 & 0x7FFFFFFFFFFFFFFFull);
            case OpF64Neg: I64(a.u64 ^ 0x8000000000000000ull);
            case OpF64Ceil: F64(fceil(a.f64));
            case OpF64Floor: F64(ffloor(a.f64));
            case OpF64Trunc: F64(ftrunc(a.f64));
            case OpF64Nearest: F64(fnearest(a.f64));
            case OpF64Sqrt: F64(std::sqrt(a.f64));
            case OpF64Add: F64(a.f64 + b.f64);
            case OpF64Sub: F64(a.f64 - b.f64);
            case OpF64Mul: F64(a.f64 * b.f64);
            case OpF64Div: F64(a.f64 / b.f64);
            case OpF64Min: F64(fmin(a.f64, b.f64));
            case OpF64Max: F64(fmax(a.f64, b.f64));
            case OpF64Copysign: I64((a.u64 & 0x7FFFFFFFFFFFFFFFull) | (b.u64 & 0x8000000000000000ull));
            case OpI32WrapI64: I32(a.u64);
            case OpI32TruncF32S: I32((truncTrap<std::int32_t, float>(a.f32)));
            case OpI32TruncF32U: I32((truncTrap<std::uint32_t, float>(a.f32)));
            case OpI32TruncF64S: I32((truncTrap<std::int32_t, double>(a.f64)));
            case OpI32TruncF64U: I32((truncTrap<std::uint32_t, double>(a.f64)));
            case OpI64ExtendI32S: I64(std::int64_t(a.i32));
            case OpI64ExtendI32U: I64(a.u32);
            case OpI64TruncF32S: I64((truncTrap<std::int64_t, float>(a.f32)));
            case OpI64TruncF32U: I64((truncTrap<std::uint64_t, float>(a.f32)));
            case OpI64TruncF64S: I64((truncTrap<std::int64_t, double>(a.f64)));
            case OpI64TruncF64U: I64((truncTrap<std::uint64_t, double>(a.f64)));
            case OpF32ConvertI32S: F32(float(a.i32));
            case OpF32ConvertI32U: F32(float(a.u32));
            case OpF32ConvertI64S: F32(float(a.i64));
            case OpF32ConvertI64U: F32(float(a.u64));
            case OpF32DemoteF64: F32(float(a.f64));
            case OpF64ConvertI32S: F64(double(a.i32));
            case OpF64ConvertI32U: F64(double(a.u32));
            case OpF64ConvertI64S: F64(double(a.i64));
            case OpF64ConvertI64U: F64(double(a.u64));
            case OpF64PromoteF32: F64(double(a.f32));
            case OpI32ReinterpretF32: I32(a.u32);
            case OpI64ReinterpretF64: I64(a.u64);
            case OpF32ReinterpretI32: I32(a.u32);
            case OpF64ReinterpretI64: I64(a.u64);
            case OpI32Extend8S: I32(std::int32_t(std::int8_t(a.u32)));
            case OpI32Extend16S: I32(std::int32_t(std::int16_t(a.u32)));
            case OpI64Extend8S: I64(std::int64_t(std::int8_t(a.u64)));
            case OpI64Extend16S: I64(std::int64_t(std::int16_t(a.u64)));
            case OpI64Extend32S: I64(std::int64_t(std::int32_t(a.u64)));
            case OpI32TruncSatF32S: I32((truncSat<std::int32_t, float>(a.f32)));
            case OpI32TruncSatF32U: I32((truncSat<std::uint32_t, float>(a.f32)));
            case OpI32TruncSatF64S: I32((truncSat<std::int32_t, double>(a.f64)));
            case OpI32TruncSatF64U: I32((truncSat<std::uint32_t, double>(a.f64)));
            case OpI64TruncSatF32S: I64((truncSat<std::int64_t, float>(a.f32)));
            case OpI64TruncSatF32U: I64((truncSat<std::uint64_t, float>(a.f32)));
            case OpI64TruncSatF64S: I64((truncSat<std::int64_t, double>(a.f64)));
            case OpI64TruncSatF64U: I64((truncSat<std::uint64_t, double>(a.f64)));
#undef I32
#undef I64
#undef F32
#undef F64
            default: trap(Trap::Unreachable);
        }
    }
}

constexpr std::size_t kInterpStackSlots = std::size_t(1) << 19;  // 4 MiB

void callRef(FuncRef* ref, Val* frame)
{
    if (ref->host) {
        callHost(ref, frame);
        return;
    }
    interpCall(ref->instance, ref->index - ref->instance->module->numImportedFuncs, frame);
}

}  // namespace

void interpCall(InstanceData* inst, std::uint32_t definedIndex, Val* frame)
{
    CodeData* code = inst->module->code;
    IFunc* f = code->ifuncs[definedIndex];
    if (!f) {
        std::lock_guard<std::mutex> hold(code->lock);
        f = code->ifuncs[definedIndex];
        if (!f)
            f = code->ifuncs[definedIndex] = compile(inst, definedIndex);
    }
    ThreadState& ts = threadState();
    // Room for this frame and the arguments of a call it makes; and for the C++ frames of the interpreter itself.
    if (frame + f->frameSize + 1024 > ts.interpStack + ts.interpStackSize || static_cast<void*>(WASM_STACK_HERE()) < ts.stackLimit)
        trap(Trap::StackExhausted);
    run(inst, f, frame);
}

}  // namespace detail
}  // namespace wasm
