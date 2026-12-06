// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// From the bytes of a function to its graph, in one pass: the operand stack and the locals are tracked as node
// numbers, and a join of control flow makes a phi where two paths bring different values.
#include <algorithm>
#include <string>

#include "ir.hpp"

namespace wasm {
namespace detail {

const std::uint8_t* skipImmediates(std::uint8_t op, const std::uint8_t* p) noexcept
{
    switch (op) {
        case 0x02: case 0x03: case 0x04:
            if ((*p & 0xC0) == 0x40)
                return p + 1;
            readU32(p);
            return p;
        case 0x0C: case 0x0D: case 0x10: case 0x20: case 0x21: case 0x22: case 0x23: case 0x24: case 0x25: case 0x26:
        case 0xD2:
            readU32(p);
            return p;
        case 0x0E: {
            const std::uint32_t n = readU32(p);
            for (std::uint32_t i = 0; i <= n; ++i)
                readU32(p);
            return p;
        }
        case 0x11:
            readU32(p);
            readU32(p);
            return p;
        case 0x1C: {
            const std::uint32_t n = readU32(p);
            return p + n;
        }
        case 0x3F: case 0x40: case 0xD0: return p + 1;
        case 0x41: readS32(p); return p;
        case 0x42: readS64(p); return p;
        case 0x43: return p + 4;
        case 0x44: return p + 8;
        case 0xFC: {
            const std::uint32_t sub = readU32(p);
            switch (sub) {
                case 8: readU32(p); return p + 1;
                case 9: case 13: case 15: case 16: case 17: readU32(p); return p;
                case 10: return p + 2;
                case 11: return p + 1;
                case 12: case 14: readU32(p); readU32(p); return p;
                default: return p;
            }
        }
        default:
            if (op >= 0x28 && op <= 0x3E) {
                readU32(p);
                readU32(p);
            }
            return p;
    }
}

bool isPure(const Node& n) noexcept
{
    const std::uint16_t op = n.op;
    if (op == OpPhi || op == OpParam || isConstOp(op) || op == OpSelect || op == OpRefIsNull || op == OpRefFunc ||
        op == OpGlobalGet || op == OpMemorySize || op == OpTableSize)
        return true;
    if (op >= kFirstNumericOp && op < kNumericOpEnd) {
        switch (op) {
            case OpI32DivS: case OpI32DivU: case OpI32RemS: case OpI32RemU:
            case OpI64DivS: case OpI64DivU: case OpI64RemS: case OpI64RemU:
            case OpI32TruncF32S: case OpI32TruncF32U: case OpI32TruncF64S: case OpI32TruncF64U:
            case OpI64TruncF32S: case OpI64TruncF32U: case OpI64TruncF64S: case OpI64TruncF64U:
                return false;
            default: return true;
        }
    }
    return false;
}

namespace {

constexpr std::uint8_t kI32 = 0x7F, kI64 = 0x7E, kF32 = 0x7D, kF64 = 0x7C;

// Inlining: a call of a defined function of at most kInlineSize bytes is built in place, kInlineDepth calls deep at
// most, until the inlined bodies of a function come to its own size or kInlineBudget bytes, whichever is more. A
// function inlines into itself kInlineRecursion levels deep.
constexpr std::size_t kInlineSize = 64, kInlineDepth = 4, kInlineBudget = 512, kInlineRecursion = 2;
constexpr std::uint8_t kInlined = 0xFF;  ///< the frame of an inlined body: a block that ends after the call

struct Ctrl
{
    std::uint8_t op = 0;       ///< 0 function, 0x02 block, 0x03 loop, 0x04 if, 0x05 else, kInlined
    bool dead = false;         ///< opened in code that is not reached
    std::uint32_t height = 0;  ///< of the stack under the parameters
    std::uint32_t nparams = 0, nresults = 0;
    const FuncType* type = nullptr;
    std::uint8_t single = 0;
    std::uint32_t merge = 0;   ///< the block after `end`; a loop's header
    std::uint32_t ifBlock = 0, elseBlock = 0;
    std::int32_t loop = -1;
    std::vector<std::uint32_t> mergeLocals, mergeVals;
    std::vector<std::uint32_t> elseLocals, elseVals;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> loopPhis;  ///< local, phi
    std::vector<std::uint32_t> paramPhis;

    std::uint8_t resultType(std::uint32_t i) const { return type ? std::uint8_t(type->results[i]) : single; }
    std::uint8_t paramType(std::uint32_t i) const { return std::uint8_t(type->params[i]); }
};

struct Builder
{
    const ModuleData& m;
    Graph& g;
    const std::uint8_t* p;
    const std::uint8_t* end;
    std::vector<std::uint8_t> localTypes;
    std::vector<std::uint32_t> locals;
    std::vector<std::uint32_t> stack;
    std::vector<Ctrl> ctrls;
    std::vector<std::vector<std::uint32_t>> loopAssigned;
    std::uint32_t loopCounter = 0;
    std::int32_t currentLoop = -1;
    std::uint32_t cur = 0;
    bool reachable = true;

    /// A call built in place: what the caller had, back at the end of the callee's body.
    struct Inlined
    {
        std::uint32_t func = 0;
        std::size_t frame = 0;  ///< the callee's frame in ctrls
        const std::uint8_t* p = nullptr;
        std::vector<std::uint8_t> localTypes;
        std::vector<std::uint32_t> locals;
        std::uint32_t loopCounter = 0;
    };
    std::vector<Inlined> inlined;
    std::size_t inlineLeft = 0;  ///< bytes of bodies that may still be inlined

    Builder(const ModuleData& module, Graph& graph, const FuncBody& body)
        : m(module), g(graph), p(module.bytes.data() + body.begin), end(module.bytes.data() + body.end) {}

    // ------------------------------------------------------------ nodes ---

    std::uint32_t add(std::uint16_t op, std::uint8_t type, std::uint32_t a = 0, std::uint32_t b = 0, std::uint32_t c = 0,
                      std::uint64_t imm = 0)
    {
        Node n;
        n.op = op;
        n.type = type;
        n.a = a;
        n.b = b;
        n.c = c;
        n.imm = imm;
        g.nodes.push_back(n);
        return std::uint32_t(g.nodes.size() - 1);
    }
    std::uint32_t constant(std::uint8_t type, std::uint64_t bits)
    {
        const std::uint16_t op = type == kI32 ? 0x41 : type == kI64 ? 0x42 : type == kF32 ? 0x43 : type == kF64 ? 0x44 : 0xD0;
        return add(op, type, 0, 0, 0, bits);
    }
    void push(std::uint32_t v) { stack.push_back(v); }
    std::uint32_t pop()
    {
        const std::uint32_t v = stack.back();
        stack.pop_back();
        return v;
    }

    std::uint32_t newBlock()
    {
        g.blocks.emplace_back();
        return std::uint32_t(g.blocks.size() - 1);
    }
    void startBlock(std::uint32_t id)
    {
        Block& b = g.blocks[id];
        b.first = b.end = std::uint32_t(g.nodes.size());
        b.placed = true;
        b.loop = currentLoop;
        g.layout.push_back(id);
        cur = id;
        reachable = true;
    }
    void closeBlock() { g.blocks[cur].end = std::uint32_t(g.nodes.size()); }

    std::uint32_t newPhi(std::uint8_t type, std::uint32_t block)
    {
        Node n;
        n.op = OpPhi;
        n.type = type;
        n.flags = kVariadic;
        n.aux = std::uint32_t(g.extra.size());
        n.d = 0;
        n.imm = 2 | (std::uint64_t(block) << 32);
        g.extra.resize(g.extra.size() + 2);
        g.nodes.push_back(n);
        const std::uint32_t id = std::uint32_t(g.nodes.size() - 1);
        g.blocks[block].phis.push_back(id);
        return id;
    }
    void appendPhi(std::uint32_t phi, std::uint32_t v)
    {
        Node& n = g.nodes[phi];
        const std::uint32_t capacity = std::uint32_t(n.imm);
        if (n.d == capacity) {
            const std::uint32_t at = std::uint32_t(g.extra.size());
            g.extra.resize(g.extra.size() + capacity * 2);
            for (std::uint32_t i = 0; i < n.d; ++i)
                g.extra[at + i] = g.extra[n.aux + i];
            n.aux = at;
            n.imm = (n.imm & ~std::uint64_t(0xFFFFFFFFu)) | (capacity * 2);
        }
        g.extra[n.aux + n.d++] = v;
    }
    bool isPhiOf(std::uint32_t v, std::uint32_t block) const
    {
        const Node& n = g.nodes[v];
        return n.op == OpPhi && std::uint32_t(n.imm >> 32) == block;
    }

    // ------------------------------------------------------------ joins ---

    void mergeValue(std::uint32_t& slot, std::uint32_t v, std::uint32_t block, std::size_t npreds, std::uint8_t type)
    {
        if (isPhiOf(slot, block)) {
            appendPhi(slot, v);
            return;
        }
        if (slot == v)
            return;
        const std::uint32_t phi = newPhi(type, block);
        for (std::size_t i = 0; i < npreds; ++i)
            appendPhi(phi, slot);
        appendPhi(phi, v);
        slot = phi;
    }

    /// An edge from the current block to the end of the frame `c`, with the values the stack has on top.
    void mergeInto(Ctrl& c)
    {
        Block& mb = g.blocks[c.merge];
        const std::size_t base = stack.size() - c.nresults;
        // (After an inlined body the caller's locals come back: the callee's need no join.)
        const bool keepLocals = c.op != kInlined;
        if (mb.preds.empty()) {
            if (keepLocals)
                c.mergeLocals = locals;
            c.mergeVals.assign(stack.begin() + std::ptrdiff_t(base), stack.end());
        } else {
            const std::size_t npreds = mb.preds.size();
            for (std::size_t i = 0; keepLocals && i < locals.size(); ++i)
                mergeValue(c.mergeLocals[i], locals[i], c.merge, npreds, localTypes[i]);
            for (std::uint32_t i = 0; i < c.nresults; ++i)
                mergeValue(c.mergeVals[i], stack[base + i], c.merge, npreds, c.resultType(i));
        }
        g.blocks[c.merge].preds.push_back(cur);
    }

    void jump(std::uint32_t target)
    {
        add(OpJump, 0, 0, 0, 0, target);
        closeBlock();
    }

    void emitReturn()
    {
        const std::uint32_t n = std::uint32_t(g.sig->results.size());
        Node node;
        node.op = OpReturn;
        node.flags = kVariadic;
        node.aux = std::uint32_t(g.extra.size());
        node.d = n;
        for (std::uint32_t i = 0; i < n; ++i)
            g.extra.push_back(stack[stack.size() - n + i]);
        g.nodes.push_back(node);
        closeBlock();
    }

    /// The branch `br depth` from the current block; the block is closed.
    void branchTo(std::uint32_t depth)
    {
        Ctrl& c = ctrls[ctrls.size() - 1 - depth];
        if (c.op == 0) {
            emitReturn();
        } else if (c.op == 0x03) {
            for (auto& lp : c.loopPhis)
                appendPhi(lp.second, locals[lp.first]);
            const std::size_t base = stack.size() - c.nparams;
            for (std::uint32_t i = 0; i < c.nparams; ++i)
                appendPhi(c.paramPhis[i], stack[base + i]);
            g.blocks[c.merge].preds.push_back(cur);
            jump(c.merge);
        } else {
            mergeInto(c);
            jump(c.merge);
        }
    }

    void branchNode(std::uint32_t cond, std::uint32_t ifTrue, std::uint32_t ifFalse)
    {
        Node n;
        n.op = OpBranch;
        n.a = cond;
        n.aux = std::uint32_t(g.extra.size());
        g.extra.push_back(ifTrue);
        g.extra.push_back(ifFalse);
        g.extra.push_back(0);
        g.nodes.push_back(n);
        closeBlock();
    }

    // ---------------------------------------------------------- prescan ---

    /// For each loop, in the order the loops start, the locals assigned inside it.
    void prescan(const std::uint8_t* at)
    {
        struct Open
        {
            std::int32_t loop;  ///< -1 for a block or an if
        };
        std::vector<Open> open;
        std::vector<std::int32_t> stamp(locals.size(), -1);
        std::vector<std::int32_t> loopStack;
        std::size_t depth = 1;
        while (depth) {
            const std::uint8_t op = *at++;
            switch (op) {
                case 0x02: case 0x04:
                    open.push_back({-1});
                    ++depth;
                    break;
                case 0x03:
                    open.push_back({std::int32_t(loopAssigned.size())});
                    loopStack.push_back(std::int32_t(loopAssigned.size()));
                    loopAssigned.emplace_back();
                    ++depth;
                    break;
                case 0x0B:
                    --depth;
                    if (depth) {
                        const std::int32_t loop = open.back().loop;
                        open.pop_back();
                        if (loop >= 0) {
                            loopStack.pop_back();
                            if (!loopStack.empty()) {
                                const std::int32_t outer = loopStack.back();
                                for (std::uint32_t x : loopAssigned[std::size_t(loop)])
                                    if (stamp[x] != outer) {
                                        stamp[x] = outer;
                                        loopAssigned[std::size_t(outer)].push_back(x);
                                    }
                            }
                        }
                    }
                    break;
                case 0x21: case 0x22: {
                    const std::uint8_t* q = at;
                    const std::uint32_t x = readU32(q);
                    if (!loopStack.empty() && stamp[x] != loopStack.back()) {
                        stamp[x] = loopStack.back();
                        loopAssigned[std::size_t(loopStack.back())].push_back(x);
                    }
                    break;
                }
                default: break;
            }
            at = skipImmediates(op, at);
        }
    }

    // ------------------------------------------------------------ fold ---

    bool constOf(std::uint32_t v, std::uint64_t& bits) const
    {
        const Node& n = g.nodes[v];
        if (n.op != OpConstI32 && n.op != OpConstI64)
            return false;
        bits = n.imm;
        return true;
    }

    std::uint32_t binary(std::uint16_t op, std::uint8_t type, std::uint32_t a, std::uint32_t b)
    {
        std::uint64_t x, y;
        const bool cb = constOf(b, y);
        if (cb && constOf(a, x)) {
            const std::uint32_t x32 = std::uint32_t(x), y32 = std::uint32_t(y);
            const std::int32_t sx32 = std::int32_t(x32), sy32 = std::int32_t(y32);
            const std::int64_t sx = std::int64_t(x), sy = std::int64_t(y);
            switch (op) {
                case OpI32Add: return constant(kI32, std::uint32_t(x32 + y32));
                case OpI32Sub: return constant(kI32, std::uint32_t(x32 - y32));
                case OpI32Mul: return constant(kI32, std::uint32_t(x32 * y32));
                case OpI32And: return constant(kI32, x32 & y32);
                case OpI32Or: return constant(kI32, x32 | y32);
                case OpI32Xor: return constant(kI32, x32 ^ y32);
                case OpI32Shl: return constant(kI32, std::uint32_t(x32 << (y32 & 31)));
                case OpI32ShrU: return constant(kI32, x32 >> (y32 & 31));
                case OpI32ShrS: return constant(kI32, std::uint32_t(sx32 >> (y32 & 31)));
                case OpI32Eq: return constant(kI32, x32 == y32);
                case OpI32Ne: return constant(kI32, x32 != y32);
                case OpI32LtS: return constant(kI32, sx32 < sy32);
                case OpI32LtU: return constant(kI32, x32 < y32);
                case OpI32GtS: return constant(kI32, sx32 > sy32);
                case OpI32GtU: return constant(kI32, x32 > y32);
                case OpI32LeS: return constant(kI32, sx32 <= sy32);
                case OpI32LeU: return constant(kI32, x32 <= y32);
                case OpI32GeS: return constant(kI32, sx32 >= sy32);
                case OpI32GeU: return constant(kI32, x32 >= y32);
                case OpI64Add: return constant(kI64, x + y);
                case OpI64Sub: return constant(kI64, x - y);
                case OpI64Mul: return constant(kI64, x * y);
                case OpI64And: return constant(kI64, x & y);
                case OpI64Or: return constant(kI64, x | y);
                case OpI64Xor: return constant(kI64, x ^ y);
                case OpI64Shl: return constant(kI64, x << (y & 63));
                case OpI64ShrU: return constant(kI64, x >> (y & 63));
                case OpI64ShrS: return constant(kI64, std::uint64_t(sx >> (y & 63)));
                case OpI64Eq: return constant(kI32, x == y);
                case OpI64Ne: return constant(kI32, x != y);
                case OpI64LtS: return constant(kI32, sx < sy);
                case OpI64LtU: return constant(kI32, x < y);
                case OpI64GtS: return constant(kI32, sx > sy);
                case OpI64GtU: return constant(kI32, x > y);
                case OpI64LeS: return constant(kI32, sx <= sy);
                case OpI64LeU: return constant(kI32, x <= y);
                case OpI64GeS: return constant(kI32, sx >= sy);
                case OpI64GeU: return constant(kI32, x >= y);
                default: break;
            }
        }
        if (cb && y == 0) {
            switch (op) {
                case OpI32And: case OpI32Mul: return constant(kI32, 0);
                case OpI64And: case OpI64Mul: return constant(kI64, 0);
                case OpI32Add: case OpI32Sub: case OpI32Or: case OpI32Xor: case OpI32Shl: case OpI32ShrS: case OpI32ShrU:
                case OpI64Add: case OpI64Sub: case OpI64Or: case OpI64Xor: case OpI64Shl: case OpI64ShrS: case OpI64ShrU:
                    return a;
                default: break;
            }
        }
        return add(op, type, a, b);
    }

    std::uint32_t unary(std::uint16_t op, std::uint8_t type, std::uint32_t a)
    {
        const Node& n = g.nodes[a];
        if (op == OpI32Eqz) {
            // The inverse of an integer comparison is a comparison.
            if (isIntCompare(n.op)) {
                static const std::uint8_t kInverse[10] = {1, 0, 9, 8, 7, 6, 5, 4, 3, 2};  // eq ne lt_s lt_u gt_s gt_u le_s le_u ge_s ge_u
                const std::uint16_t base = n.op >= OpI64Eq ? std::uint16_t(OpI64Eq) : std::uint16_t(OpI32Eq);
                return add(std::uint16_t(base + kInverse[n.op - base]), kI32, n.a, n.b);
            }
            if (n.op == OpConstI32)
                return constant(kI32, std::uint32_t(n.imm) == 0);
        }
        if (n.op == OpConstI32) {
            const std::uint32_t x = std::uint32_t(n.imm);
            switch (op) {
                case OpI64ExtendI32U: return constant(kI64, x);
                case OpI64ExtendI32S: return constant(kI64, std::uint64_t(std::int64_t(std::int32_t(x))));
                default: break;
            }
        } else if (n.op == OpConstI64 && op == OpI32WrapI64) {
            return constant(kI32, std::uint32_t(n.imm));
        }
        return add(op, type, a);
    }

    // ------------------------------------------------------------- main ---

    void blockType(Ctrl& c)
    {
        const std::uint8_t b = *p;
        if (b == 0x40) {
            ++p;
        } else if ((b & 0xC0) == 0x40) {
            ++p;
            c.single = b;
            c.nresults = 1;
        } else {
            c.type = &m.types[readU32(p)];
            c.nparams = std::uint32_t(c.type->params.size());
            c.nresults = std::uint32_t(c.type->results.size());
        }
    }

    void variadic(Node& n, std::uint32_t count)
    {
        n.flags |= kVariadic;
        n.aux = std::uint32_t(g.extra.size());
        n.d = count;
        for (std::uint32_t i = 0; i < count; ++i)
            g.extra.push_back(stack[stack.size() - count + i]);
        stack.resize(stack.size() - count);
    }

    void pushResults(std::uint32_t call, const FuncType& t)
    {
        if (t.results.empty())
            return;
        push(call);
        for (std::uint32_t i = 1; i < t.results.size(); ++i)
            push(add(OpResult, std::uint8_t(t.results[i]), call, 0, 0, i));
    }

    /// The declarations of a body's locals at `p`: each one starts as zero.
    void declareLocals()
    {
        std::uint32_t zero[256] = {};
        for (std::uint32_t groups = readU32(p); groups; --groups) {
            const std::uint32_t n = readU32(p);
            const std::uint8_t t = *p++;
            if (n && !zero[t])
                zero[t] = constant(t, 0);
            localTypes.insert(localTypes.end(), n, t);
            locals.insert(locals.end(), n, zero[t]);
        }
    }

    void call(std::uint32_t f)
    {
        if (shouldInline(f)) {
            inlineCall(f);
            return;
        }
        const FuncType& t = m.funcType(f);
        Node node;
        node.op = OpCall;
        node.type = t.results.empty() ? 0 : std::uint8_t(t.results[0]);
        node.imm = f;
        variadic(node, std::uint32_t(t.params.size()));
        g.nodes.push_back(node);
        g.hasCalls = true;
        pushResults(std::uint32_t(g.nodes.size() - 1), t);
    }

    static constexpr std::uint32_t kNoFunc = 0xFFFFFFFFu;

    /// The function at `index` of a table that holds the same functions in every instance, from its instantiation on:
    /// the module defines the table, does not export it and has no instruction that writes it, so only its active
    /// segments fill it. kNoFunc when the table is not such a one, or the entry is null or not known.
    std::uint32_t fixedEntry(std::uint32_t table, std::uint32_t index) const
    {
        if (table < m.numImportedTables || m.tablesWritten[table] || index >= m.tables[table].limits.min)
            return kNoFunc;
        for (const ExportDecl& e : m.exports)
            if (e.kind == ExternKind::Table && e.index == table)
                return kNoFunc;
        std::uint32_t f = kNoFunc;
        for (const ElemSegment& seg : m.elems) {
            if (seg.mode != ElemSegment::Active || seg.table != table)
                continue;
            const std::uint8_t* q = m.bytes.data() + seg.offset.begin;
            if (*q++ != 0x41)
                return kNoFunc;  // an offset from a global
            const std::uint32_t at = std::uint32_t(readS32(q));
            if (index < at || index - at >= seg.count())
                continue;
            // A later segment writes over an earlier one.
            f = kNoFunc;
            if (!seg.usesExprs) {
                f = seg.funcs[index - at];
            } else {
                q = m.bytes.data() + seg.exprs[index - at].begin;
                if (*q++ == 0xD2)
                    f = readU32(q);
            }
        }
        return f;
    }

    // --------------------------------------------------------- inlining ---

    bool shouldInline(std::uint32_t f) const
    {
        if (f < m.numImportedFuncs || inlined.size() >= kInlineDepth || !config().inlining)
            return false;
        const FuncBody& body = m.bodies[f - m.numImportedFuncs];
        const std::size_t size = body.end - body.begin;
        if (size > kInlineSize || size > inlineLeft)
            return false;
        std::size_t open = f == g.funcIndex;
        for (const Inlined& i : inlined)
            open += i.func == f;
        return open <= kInlineRecursion;
    }

    /// Builds the body of `f` in place of a call: its frame is a block with the function's results, and the arguments
    /// on the stack are its first locals.
    void inlineCall(std::uint32_t f)
    {
        const FuncType& t = m.funcType(f);
        const FuncBody& body = m.bodies[f - m.numImportedFuncs];
        inlineLeft -= body.end - body.begin;
        Inlined saved;
        saved.func = f;
        saved.frame = ctrls.size();
        saved.p = p;
        saved.localTypes = std::move(localTypes);
        saved.locals = std::move(locals);
        saved.loopCounter = loopCounter;
        const std::size_t nparams = t.params.size();
        for (const ValType pt : t.params)
            localTypes.push_back(std::uint8_t(pt));
        locals.assign(stack.end() - std::ptrdiff_t(nparams), stack.end());
        stack.resize(stack.size() - nparams);
        p = m.bytes.data() + body.begin;
        declareLocals();
        // The callee's loops come after all that prescan found so far.
        loopCounter = std::uint32_t(loopAssigned.size());
        prescan(p);
        Ctrl c;
        c.op = kInlined;
        c.type = &t;
        c.nresults = std::uint32_t(t.results.size());
        c.height = std::uint32_t(stack.size());
        c.merge = newBlock();
        ctrls.push_back(std::move(c));
        inlined.push_back(std::move(saved));
    }

    /// The `end` of an inlined body: the results are on the stack, and the caller goes on.
    void endInline()
    {
        Ctrl& c = ctrls.back();
        const bool joined = !g.blocks[c.merge].preds.empty();
        if (joined) {
            if (reachable) {
                mergeInto(c);
                jump(c.merge);
            }
            startBlock(c.merge);
            stack.resize(c.height);
            stack.insert(stack.end(), c.mergeVals.begin(), c.mergeVals.end());
        } else if (!reachable) {
            stack.resize(c.height);  // no path returns: the code after the call is not reached
        }
        Inlined& saved = inlined.back();
        p = saved.p;
        localTypes = std::move(saved.localTypes);
        locals = std::move(saved.locals);
        loopCounter = saved.loopCounter;
        ctrls.pop_back();
        inlined.pop_back();
    }

    void run()
    {
        g.module = &m;
        g.sig = &m.funcType(g.funcIndex);
        g.nodes.reserve(std::size_t(end - p) + 16);
        g.nodes.emplace_back();  // node 0 is no node
        g.blocks.reserve(16);
        startBlock(newBlock());

        for (std::uint32_t i = 0; i < g.sig->params.size(); ++i) {
            localTypes.push_back(std::uint8_t(g.sig->params[i]));
            locals.push_back(add(OpParam, localTypes.back(), 0, 0, 0, i));
        }
        declareLocals();
        prescan(p);
        inlineLeft = std::max<std::size_t>(kInlineBudget, std::size_t(end - p));

        Ctrl top;
        top.op = 0;
        top.type = g.sig;
        top.nresults = std::uint32_t(g.sig->results.size());
        ctrls.push_back(std::move(top));

        while (!ctrls.empty()) {
            const std::uint8_t op = *p++;
            if (!reachable) {
                // Only the structure counts.
                switch (op) {
                    case 0x02: case 0x03: case 0x04: {
                        Ctrl c;
                        c.op = op;
                        c.dead = true;
                        if (op == 0x03)
                            ++loopCounter;
                        ctrls.push_back(std::move(c));
                        p = skipImmediates(op, p);
                        continue;
                    }
                    case 0x05:
                        if (ctrls.back().dead)
                            continue;
                        break;  // the else of a live if: below
                    case 0x0B:
                        if (ctrls.back().dead) {
                            ctrls.pop_back();
                            continue;
                        }
                        break;
                    default:
                        p = skipImmediates(op, p);
                        continue;
                }
            }
            switch (op) {
                case 0x00:
                    add(OpUnreachable, 0, 0, 0, 0, std::uint64_t(Trap::Unreachable));
                    closeBlock();
                    reachable = false;
                    break;
                case 0x01: break;
                case 0x02: {
                    Ctrl c;
                    c.op = op;
                    blockType(c);
                    c.height = std::uint32_t(stack.size()) - c.nparams;
                    c.merge = newBlock();
                    ctrls.push_back(std::move(c));
                    break;
                }
                case 0x03: {
                    Ctrl c;
                    c.op = op;
                    blockType(c);
                    c.height = std::uint32_t(stack.size()) - c.nparams;
                    c.merge = newBlock();
                    Loop loop;
                    loop.header = c.merge;
                    loop.parent = currentLoop;
                    loop.depth = currentLoop < 0 ? 1 : g.loops[std::size_t(currentLoop)].depth + 1;
                    loop.firstLayout = std::uint32_t(g.layout.size());
                    c.loop = std::int32_t(g.loops.size());
                    g.loops.push_back(loop);
                    g.blocks[c.merge].preds.push_back(cur);
                    g.blocks[c.merge].isLoopHeader = true;
                    jump(c.merge);
                    currentLoop = c.loop;
                    startBlock(c.merge);
                    for (std::uint32_t x : loopAssigned[loopCounter]) {
                        if (isPhiOf(locals[x], c.merge))
                            continue;
                        const std::uint32_t phi = newPhi(localTypes[x], c.merge);
                        appendPhi(phi, locals[x]);
                        locals[x] = phi;
                        c.loopPhis.emplace_back(x, phi);
                    }
                    ++loopCounter;
                    for (std::uint32_t i = 0; i < c.nparams; ++i) {
                        std::uint32_t& v = stack[c.height + i];
                        const std::uint32_t phi = newPhi(c.paramType(i), c.merge);
                        appendPhi(phi, v);
                        v = phi;
                        c.paramPhis.push_back(phi);
                    }
                    ctrls.push_back(std::move(c));
                    break;
                }
                case 0x04: {
                    Ctrl c;
                    c.op = op;
                    blockType(c);
                    const std::uint32_t cond = pop();
                    c.height = std::uint32_t(stack.size()) - c.nparams;
                    c.merge = newBlock();
                    c.ifBlock = cur;
                    const std::uint32_t thenBlock = newBlock();
                    c.elseBlock = newBlock();
                    c.elseLocals = locals;
                    c.elseVals.assign(stack.begin() + c.height, stack.end());
                    branchNode(cond, thenBlock, c.elseBlock);
                    g.blocks[thenBlock].preds.push_back(cur);
                    g.blocks[c.elseBlock].preds.push_back(cur);
                    startBlock(thenBlock);
                    ctrls.push_back(std::move(c));
                    break;
                }
                case 0x05: {
                    Ctrl& c = ctrls.back();
                    if (reachable) {
                        mergeInto(c);
                        jump(c.merge);
                    }
                    startElse(c);
                    break;
                }
                case 0x0B: {
                    Ctrl& c = ctrls.back();
                    if (c.op == kInlined) {
                        endInline();
                        break;
                    }
                    if (c.op == 0) {
                        if (reachable)
                            emitReturn();
                        ctrls.pop_back();
                        break;
                    }
                    if (c.op == 0x03) {
                        g.loops[std::size_t(c.loop)].lastLayout = std::uint32_t(g.layout.size() - 1);
                        currentLoop = g.loops[std::size_t(c.loop)].parent;
                        if (!reachable)
                            stack.resize(c.height);
                        ctrls.pop_back();
                        break;
                    }
                    if (c.op == 0x04) {
                        // No else: the false path brings the parameters straight to the end.
                        if (reachable) {
                            mergeInto(c);
                            jump(c.merge);
                        }
                        startElse(c);
                    }
                    if (reachable) {
                        if (g.blocks[c.merge].preds.empty()) {
                            // Nothing branches here: the code goes on in the same block.
                            ctrls.pop_back();
                            break;
                        }
                        mergeInto(c);
                        jump(c.merge);
                    }
                    if (!g.blocks[c.merge].preds.empty()) {
                        startBlock(c.merge);
                        locals = std::move(c.mergeLocals);
                        stack.resize(c.height);
                        stack.insert(stack.end(), c.mergeVals.begin(), c.mergeVals.end());
                    } else {
                        stack.resize(c.height);
                    }
                    ctrls.pop_back();
                    break;
                }
                case 0x0C: {
                    branchTo(readU32(p));
                    reachable = false;
                    break;
                }
                case 0x0D: {
                    const std::uint32_t depth = readU32(p);
                    const std::uint32_t cond = pop();
                    const Node& cn = g.nodes[cond];
                    if (cn.op == OpConstI32) {
                        if (std::uint32_t(cn.imm)) {
                            branchTo(depth);
                            reachable = false;
                        }
                        break;
                    }
                    const std::uint32_t from = cur;
                    const std::uint32_t edge = newBlock();
                    const std::uint32_t next = newBlock();
                    branchNode(cond, edge, next);
                    g.blocks[edge].preds.push_back(from);
                    g.blocks[next].preds.push_back(from);
                    startBlock(edge);
                    branchTo(depth);
                    startBlock(next);
                    break;
                }
                case 0x0E: {
                    const std::uint32_t n = readU32(p);
                    const std::uint32_t index = pop();
                    const std::uint32_t from = cur;
                    Node node;
                    node.op = OpBrTable;
                    node.a = index;
                    node.aux = std::uint32_t(g.extra.size());
                    node.d = n + 1;
                    g.extra.resize(g.extra.size() + n + 1);
                    // One edge block for each distinct label.
                    std::vector<std::pair<std::uint32_t, std::uint32_t>> edges;  // depth, block
                    for (std::uint32_t i = 0; i <= n; ++i) {
                        const std::uint32_t depth = readU32(p);
                        std::uint32_t block = 0;
                        for (auto& e : edges)
                            if (e.first == depth)
                                block = e.second;
                        if (!block) {
                            block = newBlock();
                            edges.emplace_back(depth, block);
                            g.blocks[block].preds.push_back(from);
                        }
                        g.extra[node.aux + i] = block;
                    }
                    g.nodes.push_back(node);
                    closeBlock();
                    for (auto& e : edges) {
                        startBlock(e.second);
                        branchTo(e.first);
                    }
                    reachable = false;
                    break;
                }
                case 0x0F:
                    if (inlined.empty())
                        emitReturn();
                    else
                        branchTo(std::uint32_t(ctrls.size() - 1 - inlined.back().frame));
                    reachable = false;
                    break;
                case 0x10:
                    call(readU32(p));
                    break;
                case 0x11: {
                    const std::uint32_t type = readU32(p);
                    const std::uint32_t table = readU32(p);
                    std::uint64_t index;
                    if (config().inlining && constOf(stack.back(), index)) {
                        const std::uint32_t f = fixedEntry(table, std::uint32_t(index));
                        if (f != kNoFunc && m.typeIds[m.funcTypes[f]] == m.typeIds[type]) {
                            pop();
                            call(f);
                            break;
                        }
                    }
                    const FuncType& t = m.types[type];
                    Node node;
                    node.op = OpCallIndirect;
                    node.type = t.results.empty() ? 0 : std::uint8_t(t.results[0]);
                    node.imm = type | (std::uint64_t(table) << 32);
                    node.a = pop();
                    variadic(node, std::uint32_t(t.params.size()));
                    g.nodes.push_back(node);
                    g.hasCalls = true;
                    pushResults(std::uint32_t(g.nodes.size() - 1), t);
                    break;
                }
                case 0x1A: pop(); break;
                case 0x1C:
                    p += readU32(p);
                    [[fallthrough]];
                case 0x1B: {
                    const std::uint32_t cond = pop();
                    const std::uint32_t b = pop();
                    const std::uint32_t a = pop();
                    const Node& cn = g.nodes[cond];
                    if (cn.op == OpConstI32)
                        push(std::uint32_t(cn.imm) ? a : b);
                    else if (a == b)
                        push(a);
                    else
                        push(add(OpSelect, g.nodes[a].type, a, b, cond));
                    break;
                }
                case 0x20: push(locals[readU32(p)]); break;
                case 0x21: locals[readU32(p)] = pop(); break;
                case 0x22: locals[readU32(p)] = stack.back(); break;
                case 0x23: {
                    const std::uint32_t x = readU32(p);
                    push(add(OpGlobalGet, std::uint8_t(m.globals[x].type.type), 0, 0, 0, x));
                    break;
                }
                case 0x24: {
                    const std::uint32_t x = readU32(p);
                    add(isRef(m.globals[x].type.type) ? OpGlobalSetRef : OpGlobalSet, 0, pop(), 0, 0, x);
                    break;
                }
                case 0x25: {
                    const std::uint32_t t = readU32(p);
                    push(add(OpTableGet, std::uint8_t(m.tables[t].element), pop(), 0, 0, t));
                    break;
                }
                case 0x26: {
                    const std::uint32_t t = readU32(p);
                    const std::uint32_t v = pop();
                    const std::uint32_t i = pop();
                    add(OpTableSet, 0, i, v, 0, t);
                    break;
                }
                case 0x3F:
                    ++p;
                    push(add(OpMemorySize, kI32));
                    break;
                case 0x40:
                    ++p;
                    push(add(OpMemoryGrow, kI32, pop()));
                    g.hasCalls = true;
                    break;
                case 0x41: push(constant(kI32, std::uint32_t(readS32(p)))); break;
                case 0x42: push(constant(kI64, std::uint64_t(readS64(p)))); break;
                case 0x43: {
                    std::uint32_t bits;
                    std::memcpy(&bits, p, 4);
                    p += 4;
                    push(constant(kF32, bits));
                    break;
                }
                case 0x44: {
                    std::uint64_t bits;
                    std::memcpy(&bits, p, 8);
                    p += 8;
                    push(constant(kF64, bits));
                    break;
                }
                case 0xD0: push(constant(*p++, 0)); break;
                case 0xD1: push(add(OpRefIsNull, kI32, pop())); break;
                case 0xD2: push(add(OpRefFunc, 0x70, 0, 0, 0, readU32(p))); break;
                case 0xFC: prefixed(); break;
                default:
                    if (op >= 0x28 && op <= 0x3E) {
                        const MemOpInfo& info = kMemOps[op - 0x28];
                        readU32(p);  // alignment
                        const std::uint32_t offset = readU32(p);
                        if (info.isStore) {
                            const std::uint32_t v = pop();
                            const std::uint32_t at = pop();
                            add(op, 0, at, v, 0, offset);
                        } else {
                            push(add(op, std::uint8_t(info.type), pop(), 0, 0, offset));
                        }
                    } else {
                        const NumericSig& s = kNumericSigs[op - kFirstNumericOp];
                        if (s.b) {
                            const std::uint32_t b = pop();
                            const std::uint32_t a = pop();
                            push(binary(op, s.r, a, b));
                        } else {
                            push(unary(op, s.r, pop()));
                        }
                    }
            }
        }
    }

    /// The false path of an `if`: starts its block with the state the `if` had.
    void startElse(Ctrl& c)
    {
        c.op = 0x05;
        startBlock(c.elseBlock);
        locals = std::move(c.elseLocals);
        stack.resize(c.height);
        stack.insert(stack.end(), c.elseVals.begin(), c.elseVals.end());
    }

    void prefixed()
    {
        const std::uint32_t sub = readU32(p);
        switch (sub) {
            case 0: case 1: case 2: case 3: case 4: case 5: case 6: case 7: {
                const NumericSig& s = kNumericSigs[kFirstSatOp - kFirstNumericOp + sub];
                push(add(std::uint16_t(kFirstSatOp + sub), s.r, pop()));
                break;
            }
            case 8: case 10: case 11: case 12: case 14: case 17: {
                std::uint64_t imm = 0;
                if (sub == 8) {
                    imm = readU32(p);
                    ++p;
                } else if (sub == 10) {
                    p += 2;
                } else if (sub == 11) {
                    ++p;
                } else if (sub == 12 || sub == 14) {
                    imm = readU32(p);
                    imm |= std::uint64_t(readU32(p)) << 32;
                } else {
                    imm = readU32(p);
                }
                const std::uint32_t c = pop();
                const std::uint32_t b = pop();
                const std::uint32_t a = pop();
                add(std::uint16_t(OpMemoryInit + (sub - 8)), 0, a, b, c, imm);
                g.hasCalls = true;
                break;
            }
            case 9: case 13:
                add(std::uint16_t(OpMemoryInit + (sub - 8)), 0, 0, 0, 0, readU32(p));
                g.hasCalls = true;
                break;
            case 15: {
                const std::uint32_t t = readU32(p);
                const std::uint32_t delta = pop();
                const std::uint32_t init = pop();
                push(add(OpTableGrow, kI32, init, delta, 0, t));
                g.hasCalls = true;
                break;
            }
            case 16: push(add(OpTableSize, kI32, 0, 0, 0, readU32(p))); break;
        }
    }
};

}  // namespace

void buildGraph(const ModuleData& m, std::uint32_t index, Graph& g)
{
    g.funcIndex = m.numImportedFuncs + index;
    Builder b(m, g, m.bodies[index]);
    b.run();
}

void cleanGraph(Graph& g)
{
    // What is needed: every node with an effect, and what those read.
    std::vector<std::uint8_t> live(g.nodes.size(), 0);
    std::vector<std::uint32_t> work;
    for (std::uint32_t id : g.layout) {
        const Block& b = g.blocks[id];
        for (std::uint32_t i = b.first; i < b.end; ++i) {
            const Node& n = g.nodes[i];
            if (n.op == OpPhi || n.op == OpNop || isPure(n) || n.op == OpResult)
                continue;
            live[i] = 1;
            work.push_back(i);
        }
    }
    while (!work.empty()) {
        const std::uint32_t i = work.back();
        work.pop_back();
        g.forOperands(g.nodes[i], [&](std::uint32_t v) {
            if (!live[v]) {
                live[v] = 1;
                work.push_back(v);
            }
        });
    }
    g.uses.assign(g.nodes.size(), 0);
    for (std::uint32_t i = 1; i < g.nodes.size(); ++i) {
        Node& n = g.nodes[i];
        if (!live[i]) {
            if (n.op != OpNop)
                n.flags |= kDead;
            continue;
        }
        g.forOperands(n, [&](std::uint32_t v) { ++g.uses[v]; });
    }
    for (std::uint32_t id : g.layout) {
        Block& b = g.blocks[id];
        std::size_t kept = 0;
        for (std::uint32_t phi : b.phis)
            if (live[phi])
                b.phis[kept++] = phi;
        b.phis.resize(kept);
    }
}

}  // namespace detail
}  // namespace wasm
