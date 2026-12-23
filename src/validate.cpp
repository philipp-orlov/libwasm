// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// Validation of a function body: the algorithm of the specification's appendix, over the bytes.
#include "module.hpp"
#include "opcodes.hpp"

namespace wasm {
namespace detail {

namespace {

constexpr std::uint8_t kBot = 0;  ///< the type of a value in unreachable code
constexpr std::uint32_t kMaxLocals = 50000;

struct Ctrl
{
    std::uint8_t op;           ///< 0x02 block, 0x03 loop, 0x04 if, 0x05 else; 0 for the function
    bool unreachable = false;
    std::uint32_t height = 0;  ///< of the value stack where the frame starts
    // The frame's types: a single result with no parameters is kept in place, anything else is a function type.
    const FuncType* type = nullptr;
    std::uint8_t single = 0;   ///< the one result type, or 0 for none (when `type` is null)
};

struct Validator
{
    const ModuleData& m;
    Reader r;
    const FuncType& sig;
    std::vector<std::uint8_t> locals;
    std::vector<std::uint8_t> stack;
    std::vector<Ctrl> ctrls;
    std::vector<bool>& written;
    Calls* calls;

    Validator(const ModuleData& module, const FuncBody& body, const FuncType& type, std::vector<bool>& tablesWritten,
              Calls* found)
        : m(module), r(module.bytes.data(), module.bytes.data() + body.begin, module.bytes.data() + body.end), sig(type),
          written(tablesWritten), calls(found) {}

    void push(std::uint8_t t) { stack.push_back(t); }
    void push(ValType t) { stack.push_back(std::uint8_t(t)); }
    std::uint8_t pop()
    {
        Ctrl& c = ctrls.back();
        if (stack.size() == c.height) {
            if (c.unreachable)
                return kBot;
            r.fail("type mismatch");
        }
        const std::uint8_t t = stack.back();
        stack.pop_back();
        return t;
    }
    std::uint8_t pop(std::uint8_t want)
    {
        const std::uint8_t t = pop();
        if (t != want && t != kBot && want != kBot)
            r.fail("type mismatch");
        return t;
    }
    void pop(ValType want) { pop(std::uint8_t(want)); }
    void popAll(const std::vector<ValType>& types)
    {
        for (std::size_t i = types.size(); i-- > 0;)
            pop(types[i]);
    }
    void pushAll(const std::vector<ValType>& types)
    {
        for (ValType t : types)
            push(t);
    }
    void setUnreachable()
    {
        stack.resize(ctrls.back().height);
        ctrls.back().unreachable = true;
    }

    // A frame's parameter and result types.
    std::size_t paramCount(const Ctrl& c) const { return c.type ? c.type->params.size() : 0; }
    std::size_t resultCount(const Ctrl& c) const { return c.type ? c.type->results.size() : (c.single ? 1 : 0); }
    std::uint8_t resultAt(const Ctrl& c, std::size_t i) const { return c.type ? std::uint8_t(c.type->results[i]) : c.single; }
    /// What a branch to the frame carries: a loop's parameters, anything else's results.
    std::size_t labelCount(const Ctrl& c) const { return c.op == 0x03 ? paramCount(c) : resultCount(c); }
    std::uint8_t labelAt(const Ctrl& c, std::size_t i) const
    {
        return c.op == 0x03 ? std::uint8_t(c.type->params[i]) : resultAt(c, i);
    }
    void popLabel(const Ctrl& c)
    {
        for (std::size_t i = labelCount(c); i-- > 0;)
            pop(labelAt(c, i));
    }
    void pushLabel(const Ctrl& c)
    {
        for (std::size_t i = 0, n = labelCount(c); i < n; ++i)
            push(labelAt(c, i));
    }
    void popResults(const Ctrl& c)
    {
        for (std::size_t i = resultCount(c); i-- > 0;)
            pop(resultAt(c, i));
    }

    void pushCtrl(std::uint8_t op, const FuncType* type, std::uint8_t single)
    {
        Ctrl c;
        c.op = op;
        c.type = type;
        c.single = single;
        c.height = std::uint32_t(stack.size());
        ctrls.push_back(c);
        if (type)
            pushAll(type->params);
    }
    Ctrl popCtrl()
    {
        Ctrl c = ctrls.back();
        popResults(c);
        if (stack.size() != c.height)
            r.fail("type mismatch");
        ctrls.pop_back();
        return c;
    }

    void blockType(const FuncType*& type, std::uint8_t& single)
    {
        type = nullptr;
        single = 0;
        const std::uint8_t b = r.peek();
        if (b == 0x40) {
            ++r.p;
            return;
        }
        if (b == 0x7F || b == 0x7E || b == 0x7D || b == 0x7C || b == 0x70 || b == 0x6F) {
            ++r.p;
            single = b;
            return;
        }
        const std::int64_t index = r.s33();
        if (index < 0 || std::uint64_t(index) >= m.types.size())
            r.fail("unknown type");
        type = &m.types[std::size_t(index)];
    }

    Ctrl& label(std::uint32_t depth)
    {
        if (depth >= ctrls.size())
            r.fail("unknown label");
        return ctrls[ctrls.size() - 1 - depth];
    }

    void memArg(unsigned log2Size)
    {
        if (m.memories.empty())
            r.fail("unknown memory");
        const std::uint32_t align = r.u32();
        if (align >= 32)
            r.fail("malformed memop flags");
        if (align > log2Size)
            r.fail("alignment must not be larger than natural");
        r.u32();  // offset
    }
    void needMemory()
    {
        if (m.memories.empty())
            r.fail("unknown memory");
    }
    std::uint32_t tableIndex()
    {
        const std::uint32_t t = r.u32();
        if (t >= m.tables.size())
            r.fail("unknown table");
        return t;
    }
    void zeroByte()
    {
        if (r.u8() != 0)
            r.fail("zero byte expected");
    }

    void run()
    {
        for (ValType t : sig.params)
            locals.push_back(std::uint8_t(t));
        const std::uint32_t groups = r.u32();
        for (std::uint32_t i = 0; i < groups; ++i) {
            const std::uint32_t n = r.u32();
            if (n > kMaxLocals || locals.size() + n > kMaxLocals)
                r.fail("too many locals");
            const std::uint8_t t = r.u8();
            if (t == 0x7B)
                r.fail("v128 is not supported");
            if (t != 0x7F && t != 0x7E && t != 0x7D && t != 0x7C && t != 0x70 && t != 0x6F)
                r.fail("malformed value type");
            locals.insert(locals.end(), n, t);
        }
        Ctrl top;
        top.op = 0;
        top.type = &sig;
        ctrls.push_back(top);

        while (!ctrls.empty()) {
            const std::uint8_t op = r.u8();
            if (calls && (op == 0x11 || op == 0x26 || op == 0x40))
                calls->out = true;
            switch (op) {
                case 0x00: setUnreachable(); break;
                case 0x01: break;
                case 0x02: case 0x03: case 0x04: {
                    const FuncType* type;
                    std::uint8_t single;
                    blockType(type, single);
                    if (op == 0x04)
                        pop(ValType::I32);
                    if (type)
                        popAll(type->params);
                    pushCtrl(op, type, single);
                    break;
                }
                case 0x05: {
                    if (ctrls.back().op != 0x04)
                        r.fail("else without if");
                    const Ctrl c = popCtrl();
                    pushCtrl(0x05, c.type, c.single);
                    break;
                }
                case 0x0B: {
                    const Ctrl c = popCtrl();
                    // An `if` with no `else` passes its parameters on as its results.
                    if (c.op == 0x04) {
                        const bool same = c.type ? c.type->params == c.type->results : c.single == 0;
                        if (!same)
                            r.fail("type mismatch");
                    }
                    for (std::size_t i = 0, n = resultCount(c); i < n; ++i)
                        push(resultAt(c, i));
                    break;
                }
                case 0x0C: {
                    popLabel(label(r.u32()));
                    setUnreachable();
                    break;
                }
                case 0x0D: {
                    const Ctrl& c = label(r.u32());
                    pop(ValType::I32);
                    popLabel(c);
                    pushLabel(c);
                    break;
                }
                case 0x0E: {
                    const std::uint32_t n = r.u32();
                    if (n > std::size_t(r.end - r.p))
                        r.fail("unexpected end");
                    std::vector<std::uint32_t> targets(n);
                    for (std::uint32_t i = 0; i < n; ++i)
                        targets[i] = r.u32();
                    const std::uint32_t fallback = r.u32();
                    pop(ValType::I32);
                    const Ctrl& d = label(fallback);
                    const std::size_t arity = labelCount(d);
                    std::vector<std::uint8_t> seen;
                    for (std::uint32_t t : targets) {
                        const Ctrl& c = label(t);
                        if (labelCount(c) != arity)
                            r.fail("type mismatch");
                        // Each label is checked against the same operands.
                        seen.clear();
                        for (std::size_t i = arity; i-- > 0;)
                            seen.push_back(pop(labelAt(c, i)));
                        for (std::size_t i = seen.size(); i-- > 0;)
                            push(seen[i]);
                    }
                    popLabel(d);
                    setUnreachable();
                    break;
                }
                case 0x0F:
                    popAll(sig.results);
                    setUnreachable();
                    break;
                case 0x10: {
                    const std::uint32_t f = r.u32();
                    if (f >= m.funcTypes.size())
                        r.fail("unknown function");
                    if (calls)
                        calls->direct.push_back(f);
                    const FuncType& t = m.funcType(f);
                    popAll(t.params);
                    pushAll(t.results);
                    break;
                }
                case 0x11: {
                    const std::uint32_t type = r.u32();
                    const std::uint32_t table = r.u32();
                    if (table >= m.tables.size())
                        r.fail("unknown table");
                    if (type >= m.types.size())
                        r.fail("unknown type");
                    if (m.tables[table].element != ValType::FuncRef)
                        r.fail("type mismatch");
                    pop(ValType::I32);
                    popAll(m.types[type].params);
                    pushAll(m.types[type].results);
                    break;
                }
                case 0x1A: pop(); break;
                case 0x1B: {
                    pop(ValType::I32);
                    const std::uint8_t a = pop();
                    const std::uint8_t b = pop(a);
                    const std::uint8_t t = a == kBot ? b : a;
                    if (t == 0x70 || t == 0x6F)
                        r.fail("type mismatch");
                    push(t);
                    break;
                }
                case 0x1C: {
                    if (r.u32() != 1)
                        r.fail("invalid result arity");
                    const std::uint8_t t = r.u8();
                    if (t != 0x7F && t != 0x7E && t != 0x7D && t != 0x7C && t != 0x70 && t != 0x6F)
                        r.fail("malformed value type");
                    pop(ValType::I32);
                    pop(t);
                    pop(t);
                    push(t);
                    break;
                }
                case 0x20: case 0x21: case 0x22: {
                    const std::uint32_t x = r.u32();
                    if (x >= locals.size())
                        r.fail("unknown local");
                    if (op == 0x20) {
                        push(locals[x]);
                    } else {
                        pop(locals[x]);
                        if (op == 0x22)
                            push(locals[x]);
                    }
                    break;
                }
                case 0x23: case 0x24: {
                    const std::uint32_t x = r.u32();
                    if (x >= m.globals.size())
                        r.fail("unknown global");
                    if (op == 0x23) {
                        push(m.globals[x].type.type);
                    } else {
                        if (!m.globals[x].type.isMutable)
                            r.fail("global is immutable");
                        pop(m.globals[x].type.type);
                        if (calls && (m.globals[x].type.type == ValType::FuncRef || m.globals[x].type.type == ValType::ExternRef))
                            calls->out = true;
                    }
                    break;
                }
                case 0x25: {
                    const std::uint32_t t = tableIndex();
                    pop(ValType::I32);
                    push(m.tables[t].element);
                    break;
                }
                case 0x26: {
                    const std::uint32_t t = tableIndex();
                    written[t] = true;
                    pop(m.tables[t].element);
                    pop(ValType::I32);
                    break;
                }
                case 0x3F:
                    needMemory();
                    zeroByte();
                    push(ValType::I32);
                    break;
                case 0x40:
                    needMemory();
                    zeroByte();
                    pop(ValType::I32);
                    push(ValType::I32);
                    break;
                case 0x41: r.s32(); push(ValType::I32); break;
                case 0x42: r.s64(); push(ValType::I64); break;
                case 0x43: r.skip(4); push(ValType::F32); break;
                case 0x44: r.skip(8); push(ValType::F64); break;
                case 0xD0: {
                    const std::uint8_t t = r.u8();
                    if (t != 0x70 && t != 0x6F)
                        r.fail("malformed reference type");
                    push(t);
                    break;
                }
                case 0xD1: {
                    const std::uint8_t t = pop();
                    if (t != kBot && t != 0x70 && t != 0x6F)
                        r.fail("type mismatch");
                    push(ValType::I32);
                    break;
                }
                case 0xD2: {
                    const std::uint32_t f = r.u32();
                    if (f >= m.funcTypes.size())
                        r.fail("unknown function");
                    if (!m.declared[f])
                        r.fail("undeclared function reference");
                    push(ValType::FuncRef);
                    break;
                }
                case 0xFC: prefixed(); break;
                case 0xFD: r.fail("SIMD is not supported");
                default:
                    if (op >= 0x28 && op <= 0x3E) {
                        const MemOpInfo& info = kMemOps[op - 0x28];
                        memArg(info.log2Size);
                        if (info.isStore) {
                            pop(info.type);
                            pop(ValType::I32);
                        } else {
                            pop(ValType::I32);
                            push(info.type);
                        }
                    } else if (op >= kFirstNumericOp && op <= kLastPlainNumericOp) {
                        const NumericSig& s = kNumericSigs[op - kFirstNumericOp];
                        if (s.b)
                            pop(s.b);
                        pop(s.a);
                        push(s.r);
                    } else {
                        r.fail("illegal opcode");
                    }
            }
        }
        if (r.p != r.end)
            r.fail("END opcode expected");
    }

    void prefixed()
    {
        const std::uint32_t sub = r.u32();
        if (calls && sub >= 12)  // (the instructions on tables)
            calls->out = true;
        switch (sub) {
            case 0: case 1: case 2: case 3: case 4: case 5: case 6: case 7: {
                const NumericSig& s = kNumericSigs[kFirstSatOp - kFirstNumericOp + sub];
                pop(s.a);
                push(s.r);
                break;
            }
            case 8: {  // memory.init
                const std::uint32_t seg = r.u32();
                zeroByte();
                needMemory();
                if (!m.hasDataCount)
                    r.fail("data count section required");
                if (seg >= m.dataCount)
                    r.fail("unknown data segment");
                pop(ValType::I32); pop(ValType::I32); pop(ValType::I32);
                break;
            }
            case 9: {  // data.drop
                const std::uint32_t seg = r.u32();
                if (!m.hasDataCount)
                    r.fail("data count section required");
                if (seg >= m.dataCount)
                    r.fail("unknown data segment");
                break;
            }
            case 10:  // memory.copy
                zeroByte();
                zeroByte();
                needMemory();
                pop(ValType::I32); pop(ValType::I32); pop(ValType::I32);
                break;
            case 11:  // memory.fill
                zeroByte();
                needMemory();
                pop(ValType::I32); pop(ValType::I32); pop(ValType::I32);
                break;
            case 12: {  // table.init
                const std::uint32_t seg = r.u32();
                const std::uint32_t t = tableIndex();
                written[t] = true;
                if (seg >= m.elems.size())
                    r.fail("unknown elem segment");
                if (m.elems[seg].type != m.tables[t].element)
                    r.fail("type mismatch");
                pop(ValType::I32); pop(ValType::I32); pop(ValType::I32);
                break;
            }
            case 13:  // elem.drop
                if (r.u32() >= m.elems.size())
                    r.fail("unknown elem segment");
                break;
            case 14: {  // table.copy
                const std::uint32_t dst = tableIndex();
                const std::uint32_t src = tableIndex();
                written[dst] = true;
                if (m.tables[dst].element != m.tables[src].element)
                    r.fail("type mismatch");
                pop(ValType::I32); pop(ValType::I32); pop(ValType::I32);
                break;
            }
            case 15: {  // table.grow
                const std::uint32_t t = tableIndex();
                pop(ValType::I32);
                pop(m.tables[t].element);
                push(ValType::I32);
                break;
            }
            case 16:  // table.size
                tableIndex();
                push(ValType::I32);
                break;
            case 17: {  // table.fill
                const std::uint32_t t = tableIndex();
                written[t] = true;
                pop(ValType::I32);
                pop(m.tables[t].element);
                pop(ValType::I32);
                break;
            }
            default: r.fail("illegal opcode");
        }
    }
};

}  // namespace

void validateFunction(const ModuleData& m, std::uint32_t index, std::vector<bool>& tablesWritten, Calls* calls)
{
    Validator v(m, m.bodies[index], m.funcType(m.numImportedFuncs + index), tablesWritten, calls);
    v.run();
}

bool staysInside(const ModuleData& m, std::uint32_t index)
{
    // (Reads the functions again: asked once for a function that is called often. A large part of a program is not read.)
    std::size_t budget = std::size_t(256) << 10;
    std::vector<bool> written(m.tables.size()), seen(m.bodies.size());
    std::vector<std::uint32_t> todo{index};
    seen[index] = true;
    while (!todo.empty()) {
        const std::uint32_t at = todo.back();
        todo.pop_back();
        const std::size_t bytes = m.bodies[at].end - m.bodies[at].begin;
        if (bytes > budget)
            return false;
        budget -= bytes;
        Calls calls;
        validateFunction(m, at, written, &calls);
        if (calls.out)
            return false;
        for (std::uint32_t f : calls.direct) {
            if (f < m.numImportedFuncs)
                return false;
            if (!seen[f - m.numImportedFuncs]) {
                seen[f - m.numImportedFuncs] = true;
                todo.push_back(f - m.numImportedFuncs);
            }
        }
    }
    return true;
}

}  // namespace detail
}  // namespace wasm
