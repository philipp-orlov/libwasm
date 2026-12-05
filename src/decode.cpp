// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// The binary format: sections to a ModuleData, with the module-level validation. Function bodies are validated in
// validate.cpp.
#include <algorithm>
#include <unordered_map>
#include <unordered_set>

#include "module.hpp"
#include "opcodes.hpp"

namespace wasm {

const char* toString(ValType t) noexcept
{
    switch (t) {
        case ValType::I32: return "i32";
        case ValType::I64: return "i64";
        case ValType::F32: return "f32";
        case ValType::F64: return "f64";
        case ValType::V128: return "v128";
        case ValType::FuncRef: return "funcref";
        case ValType::ExternRef: return "externref";
    }
    return "?";
}

const char* toString(ExternKind k) noexcept
{
    switch (k) {
        case ExternKind::Function: return "function";
        case ExternKind::Table: return "table";
        case ExternKind::Memory: return "memory";
        case ExternKind::Global: return "global";
    }
    return "?";
}

const char* toString(Trap t) noexcept
{
    switch (t) {
        case Trap::None: return "no trap";
        case Trap::Unreachable: return "unreachable";
        case Trap::MemoryOutOfBounds: return "out of bounds memory access";
        case Trap::TableOutOfBounds: return "out of bounds table access";
        case Trap::UninitializedElement: return "uninitialized element";
        case Trap::IndirectCallTypeMismatch: return "indirect call type mismatch";
        case Trap::IntegerDivideByZero: return "integer divide by zero";
        case Trap::IntegerOverflow: return "integer overflow";
        case Trap::InvalidConversionToInteger: return "invalid conversion to integer";
        case Trap::StackExhausted: return "call stack exhausted";
        case Trap::NullReference: return "null reference";
        case Trap::HostError: return "host function failed";
        case Trap::OutOfMemory: return "out of memory for compiled code";
        case Trap::Count: break;
    }
    return "?";
}

namespace detail {

void compileError(const char* message, std::size_t offset)
{
    throw Error(Error::Kind::Compile, std::string(message) + " (at offset " + std::to_string(offset) + ")");
}

#define WASM_SIG(name, a, b, r) {std::uint8_t(kSig##a), std::uint8_t(kSig##b), std::uint8_t(kSig##r)},
namespace {
enum : std::uint8_t { kSigNone = 0, kSigI32 = 0x7F, kSigI64 = 0x7E, kSigF32 = 0x7D, kSigF64 = 0x7C };
}
const NumericSig kNumericSigs[] = {WASM_NUMERIC_OPS(WASM_SIG)};
#undef WASM_SIG

const MemOpInfo kMemOps[23] = {
    {2, ValType::I32, false}, {3, ValType::I64, false}, {2, ValType::F32, false}, {3, ValType::F64, false},
    {0, ValType::I32, false}, {0, ValType::I32, false}, {1, ValType::I32, false}, {1, ValType::I32, false},
    {0, ValType::I64, false}, {0, ValType::I64, false}, {1, ValType::I64, false}, {1, ValType::I64, false},
    {2, ValType::I64, false}, {2, ValType::I64, false},
    {2, ValType::I32, true},  {3, ValType::I64, true},  {2, ValType::F32, true},  {3, ValType::F64, true},
    {0, ValType::I32, true},  {1, ValType::I32, true},
    {0, ValType::I64, true},  {1, ValType::I64, true},  {2, ValType::I64, true},
};

std::uint32_t internType(const FuncType& type)
{
    static std::mutex lock;
    static std::unordered_map<std::string, std::uint32_t> table;
    std::string key;
    key.reserve(type.params.size() + type.results.size() + 1);
    for (ValType t : type.params)
        key.push_back(char(t));
    key.push_back(0);
    for (ValType t : type.results)
        key.push_back(char(t));
    std::lock_guard<std::mutex> hold(lock);
    // From 1: 0 is no type.
    return table.emplace(std::move(key), std::uint32_t(table.size() + 1)).first->second;
}

namespace {

constexpr std::uint32_t kMaxTypes = 1000000;
constexpr std::uint32_t kMaxFunctions = 1000000;
constexpr std::uint32_t kMaxImports = 100000;
constexpr std::uint32_t kMaxExports = 100000;
constexpr std::uint32_t kMaxGlobals = 1000000;
constexpr std::uint32_t kMaxTables = 100000;
constexpr std::uint32_t kMaxSegments = 100000;
constexpr std::uint32_t kMaxParams = 1000;
constexpr std::uint32_t kMaxResults = 1000;
constexpr std::uint64_t kMaxTableSize = 10000000;

bool validUtf8(const std::uint8_t* p, std::size_t n) noexcept
{
    const std::uint8_t* end = p + n;
    while (p < end) {
        const std::uint8_t c = *p++;
        if (c < 0x80)
            continue;
        unsigned more;
        std::uint32_t cp;
        if ((c & 0xE0) == 0xC0) {
            more = 1;
            cp = c & 0x1F;
        } else if ((c & 0xF0) == 0xE0) {
            more = 2;
            cp = c & 0x0F;
        } else if ((c & 0xF8) == 0xF0) {
            more = 3;
            cp = c & 0x07;
        } else {
            return false;
        }
        if (std::size_t(end - p) < more)
            return false;
        for (unsigned i = 0; i < more; ++i) {
            if ((*p & 0xC0) != 0x80)
                return false;
            cp = (cp << 6) | (*p++ & 0x3F);
        }
        if ((more == 1 && cp < 0x80) || (more == 2 && cp < 0x800) || (more == 3 && cp < 0x10000) || cp > 0x10FFFF ||
            (cp >= 0xD800 && cp <= 0xDFFF))
            return false;
    }
    return true;
}

struct Decoder
{
    ModuleData& m;
    Reader r;

    explicit Decoder(ModuleData& data)
        : m(data), r(data.bytes.data(), data.bytes.data(), data.bytes.data() + data.bytes.size()) {}

    std::string name()
    {
        const std::uint32_t n = r.u32();
        if (std::size_t(r.end - r.p) < n)
            r.fail("unexpected end");
        if (!validUtf8(r.p, n))
            r.fail("malformed UTF-8 encoding");
        std::string s(reinterpret_cast<const char*>(r.p), n);
        r.p += n;
        return s;
    }

    ValType valType()
    {
        const std::uint8_t b = r.u8();
        switch (b) {
            case 0x7F: case 0x7E: case 0x7D: case 0x7C: case 0x70: case 0x6F: return ValType(b);
            case 0x7B: r.fail("v128 is not supported");
            default: r.fail("malformed value type");
        }
    }
    ValType refType()
    {
        const std::uint8_t b = r.u8();
        if (b != 0x70 && b != 0x6F)
            r.fail("malformed reference type");
        return ValType(b);
    }
    Limits limits(bool memory)
    {
        const std::uint8_t flags = r.u8();
        if (flags > 1) {
            if (memory && flags <= 3)
                r.fail("shared memories are not supported");
            if (flags <= 7)
                r.fail("64-bit memories and tables are not supported");
            r.fail("malformed limits flags");
        }
        Limits l;
        l.min = r.u32();
        if (flags & 1) {
            l.hasMax = true;
            l.max = r.u32();
        }
        return l;
    }
    TableType tableType()
    {
        TableType t;
        t.element = refType();
        t.limits = limits(false);
        if (t.limits.hasMax && t.limits.min > t.limits.max)
            r.fail("size minimum must not be greater than maximum");
        return t;
    }
    MemoryType memoryType()
    {
        MemoryType t;
        t.limits = limits(true);
        if (t.limits.min > 65536 || (t.limits.hasMax && t.limits.max > 65536))
            r.fail("memory size must be at most 65536 pages (4GiB)");
        if (t.limits.hasMax && t.limits.min > t.limits.max)
            r.fail("size minimum must not be greater than maximum");
        return t;
    }
    GlobalType globalType()
    {
        GlobalType g;
        g.type = valType();
        const std::uint8_t mut = r.u8();
        if (mut > 1)
            r.fail("malformed mutability");
        g.isMutable = mut == 1;
        return g;
    }

    /// A constant expression that leaves one `want`. Globals up to `globalLimit` may be read.
    ConstExpr constExpr(ValType want, std::uint32_t globalLimit)
    {
        ConstExpr e;
        e.begin = r.offset();
        std::vector<ValType> stack;
        for (;;) {
            const std::uint8_t op = r.u8();
            if (op == 0x0B)
                break;
            switch (op) {
                case 0x41: r.s32(); stack.push_back(ValType::I32); break;
                case 0x42: r.s64(); stack.push_back(ValType::I64); break;
                case 0x43: r.skip(4); stack.push_back(ValType::F32); break;
                case 0x44: r.skip(8); stack.push_back(ValType::F64); break;
                case 0x23: {
                    const std::uint32_t g = r.u32();
                    if (g >= globalLimit || g >= m.globals.size())
                        r.fail("unknown global");
                    if (m.globals[g].type.isMutable)
                        r.fail("constant expression required");
                    stack.push_back(m.globals[g].type.type);
                    break;
                }
                case 0xD0: stack.push_back(refType()); break;
                case 0xD2: {
                    const std::uint32_t f = r.u32();
                    if (f >= m.funcTypes.size())
                        r.fail("unknown function");
                    m.declared[f] = true;
                    stack.push_back(ValType::FuncRef);
                    break;
                }
                case 0x6A: case 0x6B: case 0x6C:
                case 0x7C: case 0x7D: case 0x7E: {
                    const ValType t = op < 0x70 ? ValType::I32 : ValType::I64;
                    if (stack.size() < 2 || stack[stack.size() - 1] != t || stack[stack.size() - 2] != t)
                        r.fail("type mismatch");
                    stack.pop_back();
                    break;
                }
                default: r.fail("constant expression required");
            }
        }
        if (stack.size() != 1 || stack[0] != want)
            r.fail("type mismatch");
        e.end = r.offset();
        return e;
    }

    void typeSection()
    {
        const std::uint32_t n = r.u32();
        if (n > kMaxTypes)
            r.fail("too many types");
        m.types.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            if (r.u8() != 0x60)
                r.fail("malformed function type");
            FuncType t;
            const std::uint32_t np = r.u32();
            if (np > kMaxParams)
                r.fail("too many parameters");
            for (std::uint32_t k = 0; k < np; ++k)
                t.params.push_back(valType());
            const std::uint32_t nr = r.u32();
            if (nr > kMaxResults)
                r.fail("too many results");
            for (std::uint32_t k = 0; k < nr; ++k)
                t.results.push_back(valType());
            m.typeIds.push_back(internType(t));
            m.types.push_back(std::move(t));
        }
    }

    void importSection()
    {
        const std::uint32_t n = r.u32();
        if (n > kMaxImports)
            r.fail("too many imports");
        for (std::uint32_t i = 0; i < n; ++i) {
            ImportDecl d;
            d.module = name();
            d.name = name();
            const std::uint8_t kind = r.u8();
            switch (kind) {
                case 0: {
                    const std::uint32_t t = r.u32();
                    if (t >= m.types.size())
                        r.fail("unknown type");
                    d.kind = ExternKind::Function;
                    d.index = std::uint32_t(m.funcTypes.size());
                    m.funcTypes.push_back(t);
                    ++m.numImportedFuncs;
                    break;
                }
                case 1:
                    d.kind = ExternKind::Table;
                    d.index = std::uint32_t(m.tables.size());
                    m.tables.push_back(tableType());
                    ++m.numImportedTables;
                    break;
                case 2:
                    d.kind = ExternKind::Memory;
                    d.index = std::uint32_t(m.memories.size());
                    m.memories.push_back(memoryType());
                    ++m.numImportedMemories;
                    break;
                case 3: {
                    d.kind = ExternKind::Global;
                    d.index = std::uint32_t(m.globals.size());
                    GlobalDecl g;
                    g.type = globalType();
                    m.globals.push_back(g);
                    ++m.numImportedGlobals;
                    break;
                }
                default: r.fail("malformed import kind");
            }
            m.imports.push_back(std::move(d));
        }
    }

    void functionSection()
    {
        const std::uint32_t n = r.u32();
        if (n > kMaxFunctions)
            r.fail("too many functions");
        for (std::uint32_t i = 0; i < n; ++i) {
            const std::uint32_t t = r.u32();
            if (t >= m.types.size())
                r.fail("unknown type");
            m.funcTypes.push_back(t);
        }
    }

    void tableSection()
    {
        const std::uint32_t n = r.u32();
        if (n > kMaxTables)
            r.fail("too many tables");
        for (std::uint32_t i = 0; i < n; ++i)
            m.tables.push_back(tableType());
    }

    void memorySection()
    {
        const std::uint32_t n = r.u32();
        for (std::uint32_t i = 0; i < n; ++i)
            m.memories.push_back(memoryType());
    }

    void globalSection()
    {
        const std::uint32_t n = r.u32();
        if (n > kMaxGlobals)
            r.fail("too many globals");
        for (std::uint32_t i = 0; i < n; ++i) {
            GlobalDecl g;
            g.type = globalType();
            g.init = constExpr(g.type.type, std::uint32_t(m.globals.size()));
            m.globals.push_back(g);
        }
    }

    void exportSection()
    {
        const std::uint32_t n = r.u32();
        if (n > kMaxExports)
            r.fail("too many exports");
        std::unordered_set<std::string> seen;
        for (std::uint32_t i = 0; i < n; ++i) {
            ExportDecl e;
            e.name = name();
            const std::uint8_t kind = r.u8();
            e.index = r.u32();
            switch (kind) {
                case 0:
                    if (e.index >= m.funcTypes.size())
                        r.fail("unknown function");
                    m.declared[e.index] = true;
                    break;
                case 1:
                    if (e.index >= m.tables.size())
                        r.fail("unknown table");
                    break;
                case 2:
                    if (e.index >= m.memories.size())
                        r.fail("unknown memory");
                    break;
                case 3:
                    if (e.index >= m.globals.size())
                        r.fail("unknown global");
                    break;
                default: r.fail("malformed export kind");
            }
            e.kind = ExternKind(kind);
            if (!seen.insert(e.name).second)
                r.fail("duplicate export name");
            m.exports.push_back(std::move(e));
        }
    }

    void startSection()
    {
        m.start = r.u32();
        if (m.start >= m.funcTypes.size())
            r.fail("unknown function");
        const FuncType& t = m.funcType(m.start);
        if (!t.params.empty() || !t.results.empty())
            r.fail("start function");
    }

    void elementSection()
    {
        const std::uint32_t n = r.u32();
        if (n > kMaxSegments)
            r.fail("too many element segments");
        const std::uint32_t allGlobals = std::uint32_t(m.globals.size());
        for (std::uint32_t i = 0; i < n; ++i) {
            const std::uint32_t flags = r.u32();
            if (flags > 7)
                r.fail("malformed element segment flags");
            ElemSegment s;
            const bool passiveOrDeclarative = flags & 1;
            const bool explicitIndex = flags & 2;
            s.usesExprs = flags & 4;
            s.mode = !passiveOrDeclarative ? ElemSegment::Active : explicitIndex ? ElemSegment::Declarative : ElemSegment::Passive;
            if (s.mode == ElemSegment::Active) {
                s.table = explicitIndex ? r.u32() : 0;
                if (s.table >= m.tables.size())
                    r.fail("unknown table");
                s.offset = constExpr(ValType::I32, allGlobals);
            }
            if (passiveOrDeclarative || explicitIndex) {
                if (s.usesExprs) {
                    s.type = refType();
                } else if (r.u8() != 0) {
                    r.fail("malformed element kind");
                }
            }
            if (s.mode == ElemSegment::Active && m.tables[s.table].element != s.type)
                r.fail("type mismatch");
            const std::uint32_t count = r.u32();
            if (count > kMaxTableSize)
                r.fail("too many elements");
            for (std::uint32_t k = 0; k < count; ++k) {
                if (s.usesExprs) {
                    s.exprs.push_back(constExpr(s.type, allGlobals));
                } else {
                    const std::uint32_t f = r.u32();
                    if (f >= m.funcTypes.size())
                        r.fail("unknown function");
                    m.declared[f] = true;
                    s.funcs.push_back(f);
                }
            }
            m.elems.push_back(std::move(s));
        }
    }

    void codeSection()
    {
        const std::uint32_t n = r.u32();
        if (n != m.funcTypes.size() - m.numImportedFuncs)
            r.fail("function and code section have inconsistent lengths");
        m.bodies.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            const std::uint32_t size = r.u32();
            if (std::size_t(r.end - r.p) < size)
                r.fail("unexpected end");
            FuncBody b;
            b.begin = r.offset();
            b.end = b.begin + size;
            r.p += size;
            m.bodies.push_back(b);
        }
    }

    void dataSection()
    {
        const std::uint32_t n = r.u32();
        if (n > kMaxSegments)
            r.fail("too many data segments");
        if (m.hasDataCount && n != m.dataCount)
            r.fail("data count and data section have inconsistent lengths");
        for (std::uint32_t i = 0; i < n; ++i) {
            const std::uint32_t flags = r.u32();
            if (flags > 2)
                r.fail("malformed data segment flags");
            DataSegment s;
            if (flags != 1) {
                s.active = true;
                s.memory = flags == 2 ? r.u32() : 0;
                if (s.memory >= m.memories.size())
                    r.fail("unknown memory");
                s.offset = constExpr(ValType::I32, std::uint32_t(m.globals.size()));
            }
            s.size = r.u32();
            if (std::size_t(r.end - r.p) < s.size)
                r.fail("unexpected end");
            s.begin = r.offset();
            r.p += s.size;
            m.datas.push_back(s);
        }
    }

    void run()
    {
        if (m.bytes.size() < 4 || std::memcmp(m.bytes.data(), "\0asm", 4) != 0)
            compileError("magic header not detected", 0);
        if (m.bytes.size() < 8)
            compileError("unexpected end", m.bytes.size());
        if (std::memcmp(m.bytes.data() + 4, "\1\0\0\0", 4) != 0)
            compileError("unknown binary version", 4);
        r.p += 8;
        const std::uint8_t* const fileEnd = r.end;
        // The order of the sections: the data count comes between the elements and the code.
        static const std::uint8_t kOrder[13] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 10};
        unsigned last = 0;
        bool sawCode = false, sawFunction = false, sawData = false;
        while (r.p < fileEnd) {
            const std::uint8_t id = r.u8();
            const std::uint32_t size = r.u32();
            if (std::size_t(fileEnd - r.p) < size)
                r.fail("unexpected end");
            if (id > 12)
                r.fail("malformed section id");
            const std::uint8_t* const sectionEnd = r.p + size;
            r.end = sectionEnd;
            if (id == 0) {
                CustomSection c;
                c.name = name();
                c.begin = r.offset();
                c.end = std::uint32_t(sectionEnd - r.base);
                m.customs.push_back(std::move(c));
                r.p = sectionEnd;
            } else {
                if (kOrder[id] <= last)
                    r.fail("unexpected content after last section");
                last = kOrder[id];
                // What the earlier sections declared: `ref.func` and the exports mark functions from here on.
                if (id > 3 && m.declared.size() != m.funcTypes.size())
                    m.declared.assign(m.funcTypes.size(), false);
                switch (id) {
                    case 1: typeSection(); break;
                    case 2: importSection(); break;
                    case 3: functionSection(); sawFunction = true; break;
                    case 4: tableSection(); break;
                    case 5: memorySection(); break;
                    case 6: globalSection(); break;
                    case 7: exportSection(); break;
                    case 8: startSection(); break;
                    case 9: elementSection(); break;
                    case 10: codeSection(); sawCode = true; break;
                    case 11: dataSection(); sawData = true; break;
                    case 12:
                        m.hasDataCount = true;
                        m.dataCount = r.u32();
                        break;
                }
                if (r.p != sectionEnd)
                    r.fail("section size mismatch");
            }
            r.end = fileEnd;
        }
        (void)sawFunction;
        if (!sawCode && m.funcTypes.size() != m.numImportedFuncs)
            r.fail("function and code section have inconsistent lengths");
        if (!sawData && m.hasDataCount && m.dataCount != 0)
            r.fail("data count and data section have inconsistent lengths");
        if (m.declared.size() != m.funcTypes.size())
            m.declared.assign(m.funcTypes.size(), false);
        if (m.memories.size() > 1)
            r.fail("multiple memories are not supported");

        m.tablesWritten.assign(m.tables.size(), false);
        for (std::uint32_t i = 0; i < m.bodies.size(); ++i)
            validateFunction(m, i, m.tablesWritten);

        // The types a host reads.
        for (const ImportDecl& d : m.imports) {
            ImportType t;
            t.module = d.module;
            t.name = d.name;
            t.type = externType(d.kind, d.index);
            m.importTypes.push_back(std::move(t));
        }
        for (const ExportDecl& e : m.exports) {
            ExportType t;
            t.name = e.name;
            t.type = externType(e.kind, e.index);
            m.exportTypes.push_back(std::move(t));
        }
    }

    ExternType externType(ExternKind kind, std::uint32_t index) const
    {
        ExternType t;
        t.kind = kind;
        switch (kind) {
            case ExternKind::Function: t.function = m.funcType(index); break;
            case ExternKind::Table: t.table = m.tables[index]; break;
            case ExternKind::Memory: t.memory = m.memories[index]; break;
            case ExternKind::Global: t.global = m.globals[index].type; break;
        }
        return t;
    }
};

}  // namespace

void decodeModule(ModuleData& data)
{
    Decoder(data).run();
}

}  // namespace detail
}  // namespace wasm
