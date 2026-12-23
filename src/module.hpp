// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// A decoded module: what the binary says, checked, with the function bodies left as bytes.
#pragma once

#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "wasm/wasm.hpp"

namespace wasm {
namespace detail {

/// A constant expression: bytes of the module, from `begin` up to and with its `end` opcode.
struct ConstExpr
{
    std::uint32_t begin = 0;
    std::uint32_t end = 0;
};

struct ImportDecl
{
    std::string module;
    std::string name;
    ExternKind kind = ExternKind::Function;
    std::uint32_t index = 0;  ///< the index in its own space (function 0, 1, ...; table 0, ...)
};

struct ExportDecl
{
    std::string name;
    ExternKind kind = ExternKind::Function;
    std::uint32_t index = 0;
};

struct GlobalDecl
{
    GlobalType type;
    ConstExpr init;  ///< of a defined global
};

struct FuncBody
{
    std::uint32_t begin = 0;  ///< the locals' declarations
    std::uint32_t end = 0;    ///< past the final `end`
};

struct ElemSegment
{
    enum Mode : std::uint8_t { Active, Passive, Declarative };
    Mode mode = Active;
    ValType type = ValType::FuncRef;
    std::uint32_t table = 0;
    ConstExpr offset;
    bool usesExprs = false;
    std::vector<std::uint32_t> funcs;  ///< function indices (!usesExprs)
    std::vector<ConstExpr> exprs;
    std::uint32_t count() const noexcept { return std::uint32_t(usesExprs ? exprs.size() : funcs.size()); }
};

struct DataSegment
{
    bool active = false;
    std::uint32_t memory = 0;
    ConstExpr offset;
    std::uint32_t begin = 0;
    std::uint32_t size = 0;
};

struct CustomSection
{
    std::string name;
    std::uint32_t begin = 0;
    std::uint32_t end = 0;
};

struct CodeData;  // the compiled code of a module (code.hpp)

struct ModuleData
{
    std::vector<std::uint8_t> bytes;
    std::vector<FuncType> types;
    std::vector<std::uint32_t> typeIds;  ///< the process-wide number of each type: equal types have one number
    std::vector<ImportDecl> imports;
    std::vector<std::uint32_t> funcTypes;  ///< the type index of every function, imported ones first
    std::vector<FuncBody> bodies;          ///< of the defined functions
    std::vector<TableType> tables;
    std::vector<MemoryType> memories;
    std::vector<GlobalDecl> globals;
    std::vector<ExportDecl> exports;
    std::vector<ElemSegment> elems;
    std::vector<DataSegment> datas;
    std::vector<CustomSection> customs;
    std::vector<bool> declared;  ///< functions that `ref.func` may name
    std::vector<bool> tablesWritten;  ///< tables that an instruction sets, fills, or copies or initializes into
    std::uint32_t numImportedFuncs = 0;
    std::uint32_t numImportedTables = 0;
    std::uint32_t numImportedMemories = 0;
    std::uint32_t numImportedGlobals = 0;
    std::uint32_t start = 0xFFFFFFFFu;
    bool hasDataCount = false;
    std::uint32_t dataCount = 0;

    std::vector<ImportType> importTypes;
    std::vector<ExportType> exportTypes;

    CodeData* code = nullptr;  ///< made when the module is compiled; freed with the module

    const FuncType& funcType(std::uint32_t funcIndex) const { return types[funcTypes[funcIndex]]; }
    std::uint32_t numFuncs() const noexcept { return std::uint32_t(funcTypes.size()); }
    ~ModuleData();
};

/// Decodes and validates `data` (already holding its bytes). Throws Error(Compile).
void decodeModule(ModuleData& data);
/// Validates the body of defined function `index` (0 is the first one the module defines), and marks the tables that
/// it writes.
/// `calls`, when given, receives what the function calls.
struct Calls
{
    std::vector<std::uint32_t> direct;  ///< function indexes
    bool out = false;  ///< it may reach the host: an indirect call, a growth, a store of a reference
};
void validateFunction(const ModuleData& m, std::uint32_t index, std::vector<bool>& tablesWritten, Calls* calls = nullptr);
/// Whether nothing of the host's can run while defined function `index` does (by what it and all it calls contain).
bool staysInside(const ModuleData& m, std::uint32_t index);
/// The number for a function type, the same for equal types across all modules of the process.
std::uint32_t internType(const FuncType& type);

// ------------------------------------------------------------ the bytes ---

[[noreturn]] void compileError(const char* message, std::size_t offset);

/// Reads the binary format with every check the specification asks for.
struct Reader
{
    const std::uint8_t* base;
    const std::uint8_t* p;
    const std::uint8_t* end;

    Reader(const std::uint8_t* b, const std::uint8_t* from, const std::uint8_t* to) : base(b), p(from), end(to) {}
    [[noreturn]] void fail(const char* message) const { compileError(message, std::size_t(p - base)); }
    bool done() const noexcept { return p >= end; }
    std::uint32_t offset() const noexcept { return std::uint32_t(p - base); }
    std::uint8_t u8()
    {
        if (p >= end)
            fail("unexpected end");
        return *p++;
    }
    std::uint8_t peek() const
    {
        if (p >= end)
            fail("unexpected end");
        return *p;
    }
    std::uint32_t u32()
    {
        std::uint32_t result = 0;
        for (unsigned shift = 0;; shift += 7) {
            const std::uint8_t b = u8();
            if (shift == 28 && (b & 0x80))
                fail("integer representation too long");
            if (shift == 28 && (b & 0x70))
                fail("integer too large");
            result |= std::uint32_t(b & 0x7F) << shift;
            if (!(b & 0x80))
                return result;
        }
    }
    std::int32_t s32()
    {
        std::uint32_t result = 0;
        for (unsigned shift = 0;; shift += 7) {
            const std::uint8_t b = u8();
            if (shift == 28) {
                if (b & 0x80)
                    fail("integer representation too long");
                const std::uint8_t top = b & 0x78;  // bit 3 is the sign; bits 4-6 must repeat it
                if (top != 0 && top != 0x78)
                    fail("integer too large");
                return std::int32_t(result | (std::uint32_t(b & 0x0F) << 28));
            }
            result |= std::uint32_t(b & 0x7F) << shift;
            if (!(b & 0x80)) {
                if (b & 0x40)
                    result |= ~std::uint32_t(0) << (shift + 7);
                return std::int32_t(result);
            }
        }
    }
    std::int64_t s64()
    {
        std::uint64_t result = 0;
        for (unsigned shift = 0;; shift += 7) {
            const std::uint8_t b = u8();
            if (shift == 63) {
                if (b & 0x80)
                    fail("integer representation too long");
                if (b != 0 && b != 0x7F)
                    fail("integer too large");
                return std::int64_t(result | (std::uint64_t(b & 1) << 63));
            }
            result |= std::uint64_t(b & 0x7F) << shift;
            if (!(b & 0x80)) {
                if (b & 0x40)
                    result |= ~std::uint64_t(0) << (shift + 7);
                return std::int64_t(result);
            }
        }
    }
    /// A block type's 33-bit signed number.
    std::int64_t s33()
    {
        std::uint64_t result = 0;
        for (unsigned shift = 0;; shift += 7) {
            const std::uint8_t b = u8();
            if (shift == 28) {
                if (b & 0x80)
                    fail("integer representation too long");
                const std::uint8_t top = b & 0x70;  // bit 4 is the sign (bit 32); bits 5-6 must repeat it
                if (top != 0 && top != 0x70)
                    fail("integer too large");
                result |= std::uint64_t(b & 0x1F) << 28;
                if (b & 0x10)
                    result |= ~std::uint64_t(0) << 33;
                return std::int64_t(result);
            }
            result |= std::uint64_t(b & 0x7F) << shift;
            if (!(b & 0x80)) {
                if (b & 0x40)
                    result |= ~std::uint64_t(0) << (shift + 7);
                return std::int64_t(result);
            }
        }
    }
    void skip(std::size_t n)
    {
        if (std::size_t(end - p) < n)
            fail("unexpected end");
        p += n;
    }
};

// Readers for bytes that passed validation: no checks.
inline std::uint32_t readU32(const std::uint8_t*& p) noexcept
{
    std::uint32_t b = *p++;
    if (!(b & 0x80))
        return b;
    std::uint32_t result = b & 0x7F;
    for (unsigned shift = 7;; shift += 7) {
        b = *p++;
        result |= (b & 0x7F) << shift;
        if (!(b & 0x80))
            return result;
    }
}
inline std::int32_t readS32(const std::uint8_t*& p) noexcept
{
    std::uint32_t result = 0;
    unsigned shift = 0;
    std::uint32_t b;
    do {
        b = *p++;
        result |= (b & 0x7F) << shift;
        shift += 7;
    } while (b & 0x80);
    if (shift < 32 && (b & 0x40))
        result |= ~std::uint32_t(0) << shift;
    return std::int32_t(result);
}
inline std::int64_t readS64(const std::uint8_t*& p) noexcept
{
    std::uint64_t result = 0;
    unsigned shift = 0;
    std::uint64_t b;
    do {
        b = *p++;
        result |= (b & 0x7F) << shift;
        shift += 7;
    } while (b & 0x80);
    if (shift < 64 && (b & 0x40))
        result |= ~std::uint64_t(0) << shift;
    return std::int64_t(result);
}

/// A numeric instruction's operand and result types (opcodes.hpp), by opcode from kFirstNumericOp.
struct NumericSig
{
    std::uint8_t a, b, r;  ///< ValType numbers; b is 0 for a unary
};
extern const NumericSig kNumericSigs[];
/// The opcode of a load or a store: bytes read or written as a power of two, and the value's type.
struct MemOpInfo
{
    std::uint8_t log2Size;
    ValType type;
    bool isStore;
};
extern const MemOpInfo kMemOps[23];  ///< by opcode from 0x28

}  // namespace detail
}  // namespace wasm
