// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// An x86-64 assembler: one method for each instruction form the code generator uses, into a vector of bytes.
#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace wasm {
namespace detail {
namespace x64 {

enum Reg : int
{
    RAX = 0, RCX = 1, RDX = 2, RBX = 3, RSP = 4, RBP = 5, RSI = 6, RDI = 7,
    R8 = 8, R9 = 9, R10 = 10, R11 = 11, R12 = 12, R13 = 13, R14 = 14, R15 = 15
};

enum Cond : std::uint8_t
{
    O = 0, NO = 1, B = 2, AE = 3, E = 4, NE = 5, BE = 6, A = 7, S = 8, NS = 9, P = 10, NP = 11, L = 12, GE = 13, LE = 14, G = 15
};
inline Cond invert(Cond c) noexcept { return Cond(c ^ 1); }

/// A place in the code that jumps name before or after it is known.
struct Label
{
    std::int32_t at = -1;             ///< byte offset, once bound
    std::vector<std::uint32_t> uses;  ///< byte offsets of the 32-bit displacements that wait
};

struct BranchOutOfRange : std::runtime_error
{
    BranchOutOfRange() : std::runtime_error("branch out of range") {}
};

/// A memory operand: [base + index * (1 << scale) + disp]. No index: index < 0.
struct Mem
{
    int base;
    int index = -1;
    int scale = 0;
    std::int32_t disp = 0;
    Mem(int b, std::int32_t d = 0) : base(b), disp(d) {}
    Mem(int b, int i, int s, std::int32_t d) : base(b), index(i), scale(s), disp(d) {}
};

inline bool fitsI8(std::int64_t v) noexcept { return v >= -128 && v <= 127; }
inline bool fitsI32(std::int64_t v) noexcept { return v >= INT32_MIN && v <= INT32_MAX; }

class Asm
{
public:
    std::vector<std::uint8_t> code;
    /// Calls and jumps to places outside this code: the offset of the displacement and the address it goes to (fixed
    /// when the code is placed).
    struct Far
    {
        std::uint32_t at;
        const void* target;
    };
    std::vector<Far> fars;

    std::uint32_t here() const noexcept { return std::uint32_t(code.size()); }
    void byte(std::uint8_t b) { code.push_back(b); }
    void u32(std::uint32_t v)
    {
        const std::size_t at = code.size();
        code.resize(at + 4);
        std::memcpy(&code[at], &v, 4);
    }
    void u64(std::uint64_t v)
    {
        const std::size_t at = code.size();
        code.resize(at + 8);
        std::memcpy(&code[at], &v, 8);
    }
    void put32(std::uint32_t at, std::uint32_t v) { std::memcpy(&code[at], &v, 4); }

    // ---------------------------------------------------------- labels ---
    void bind(Label& l)
    {
        l.at = std::int32_t(here());
        for (std::uint32_t use : l.uses)
            put32(use, std::uint32_t(l.at - std::int32_t(use + 4)));
        l.uses.clear();
    }
    /// A 32-bit displacement to `l`, from the end of the displacement.
    void ref(Label& l)
    {
        if (l.at >= 0) {
            u32(std::uint32_t(l.at - std::int32_t(here() + 4)));
        } else {
            l.uses.push_back(here());
            u32(0);
        }
    }
    void jmp(Label& l)
    {
        if (l.at >= 0 && fitsI8(std::int64_t(l.at) - (here() + 2))) {
            byte(0xEB);
            byte(std::uint8_t(l.at - std::int32_t(here() + 1)));
            return;
        }
        byte(0xE9);
        ref(l);
    }
    void jcc(Cond c, Label& l)
    {
        if (l.at >= 0 && fitsI8(std::int64_t(l.at) - (here() + 2))) {
            byte(std::uint8_t(0x70 | c));
            byte(std::uint8_t(l.at - std::int32_t(here() + 1)));
            return;
        }
        byte(0x0F);
        byte(std::uint8_t(0x80 | c));
        ref(l);
    }
    /// A forward jump over a few bytes: the 8-bit form, bound by `bindShort`.
    std::uint32_t jccShort(Cond c)
    {
        byte(std::uint8_t(0x70 | c));
        byte(0);
        return here() - 1;
    }
    std::uint32_t jmpShort()
    {
        byte(0xEB);
        byte(0);
        return here() - 1;
    }
    void bindShort(std::uint32_t at)
    {
        const std::int64_t d = std::int64_t(here()) - (at + 1);
        if (!fitsI8(d))
            throw BranchOutOfRange();
        code[at] = std::uint8_t(d);
    }
    void call(Label& l)
    {
        byte(0xE8);
        ref(l);
    }
    void callFar(const void* target)
    {
        byte(0xE8);
        fars.push_back({here(), target});
        u32(0);
    }
    void jmpFar(const void* target)
    {
        byte(0xE9);
        fars.push_back({here(), target});
        u32(0);
    }
    void leaRip(int r, Label& l)
    {
        rex(true, r, 0, 0);
        byte(0x8D);
        byte(std::uint8_t(((r & 7) << 3) | 5));
        ref(l);
    }
    void callReg(int r)
    {
        rex(false, 0, 0, r);
        byte(0xFF);
        byte(std::uint8_t(0xD0 | (r & 7)));
    }
    void jmpReg(int r)
    {
        rex(false, 0, 0, r);
        byte(0xFF);
        byte(std::uint8_t(0xE0 | (r & 7)));
    }
    void ret() { byte(0xC3); }
    void int3() { byte(0xCC); }
    void push(int r)
    {
        rex(false, 0, 0, r);
        byte(std::uint8_t(0x50 | (r & 7)));
    }
    void pop(int r)
    {
        rex(false, 0, 0, r);
        byte(std::uint8_t(0x58 | (r & 7)));
    }
    /// Pads with no-operations until `here()` is a multiple of `align`.
    void alignTo(std::uint32_t align)
    {
        static const std::uint8_t kNops[9][9] = {
            {0}, {0x90}, {0x66, 0x90}, {0x0F, 0x1F, 0x00}, {0x0F, 0x1F, 0x40, 0x00}, {0x0F, 0x1F, 0x44, 0x00, 0x00},
            {0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00}, {0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00},
            {0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00}};
        std::uint32_t pad = (align - (here() & (align - 1))) & (align - 1);
        while (pad) {
            const std::uint32_t n = pad > 8 ? 8 : pad;
            code.insert(code.end(), kNops[n], kNops[n] + n);
            pad -= n;
        }
    }

    // ---------------------------------------------------------- encoding ---
    /// A REX prefix when one is needed (or `force`d: the byte registers spl, bpl, sil, dil).
    void rex(bool w, int reg, int index, int base, bool force = false)
    {
        const std::uint8_t r = std::uint8_t(0x40 | (w ? 8 : 0) | ((reg >> 3) & 1) << 2 | ((index >> 3) & 1) << 1 | ((base >> 3) & 1));
        if (r != 0x40 || force)
            byte(r);
    }
    void modrmReg(int reg, int rm) { byte(std::uint8_t(0xC0 | (reg & 7) << 3 | (rm & 7))); }
    void modrmMem(int reg, const Mem& m)
    {
        const int b = m.base & 7;
        const bool needSib = m.index >= 0 || b == 4;
        const int mod = (m.disp == 0 && b != 5) ? 0 : fitsI8(m.disp) ? 1 : 2;
        if (needSib) {
            byte(std::uint8_t(mod << 6 | (reg & 7) << 3 | 4));
            const int idx = m.index >= 0 ? (m.index & 7) : 4;
            byte(std::uint8_t(m.scale << 6 | idx << 3 | b));
        } else {
            byte(std::uint8_t(mod << 6 | (reg & 7) << 3 | b));
        }
        if (mod == 1)
            byte(std::uint8_t(m.disp));
        else if (mod == 2)
            u32(std::uint32_t(m.disp));
    }
    /// prefix (0 for none), REX, the opcode bytes, ModRM for two registers.
    void opRR(std::uint8_t prefix, bool w, std::initializer_list<std::uint8_t> op, int reg, int rm, bool byteRegs = false)
    {
        if (prefix)
            byte(prefix);
        rex(w, reg, 0, rm, byteRegs && ((reg >= 4 && reg < 8) || (rm >= 4 && rm < 8)));
        for (std::uint8_t o : op)
            byte(o);
        modrmReg(reg, rm);
    }
    void opRM(std::uint8_t prefix, bool w, std::initializer_list<std::uint8_t> op, int reg, const Mem& m, bool byteReg = false)
    {
        if (prefix)
            byte(prefix);
        rex(w, reg, m.index >= 0 ? m.index : 0, m.base, byteReg && reg >= 4 && reg < 8);
        for (std::uint8_t o : op)
            byte(o);
        modrmMem(reg, m);
    }

    // ------------------------------------------------------- integers ---
    void mov(bool w, int d, int s)
    {
        if (d != s || !w)
            opRR(0, w, {0x8B}, d, s);
    }
    /// A constant into a register. Leaves the flags alone (no xor).
    void movImm(bool w, int d, std::uint64_t v)
    {
        if (!w || v <= 0xFFFFFFFFu) {
            rex(false, 0, 0, d);
            byte(std::uint8_t(0xB8 | (d & 7)));
            u32(std::uint32_t(v));
        } else if (fitsI32(std::int64_t(v))) {
            rex(true, 0, 0, d);
            byte(0xC7);
            modrmReg(0, d);
            u32(std::uint32_t(v));
        } else {
            rex(true, 0, 0, d);
            byte(std::uint8_t(0xB8 | (d & 7)));
            u64(v);
        }
    }
    void zero(int d) { opRR(0, false, {0x33}, d, d); }  // xor: changes the flags
    /// size: 0 byte, 1 word, 2 dword, 3 qword. `sign`: sign-extend to 32 (w false) or 64 (w true) bits.
    void load(unsigned size, bool sign, bool w, int d, const Mem& m)
    {
        switch (size) {
            case 0: opRM(0, w && sign, {0x0F, std::uint8_t(sign ? 0xBE : 0xB6)}, d, m); break;
            case 1: opRM(0, w && sign, {0x0F, std::uint8_t(sign ? 0xBF : 0xB7)}, d, m); break;
            case 2:
                if (sign && w)
                    opRM(0, true, {0x63}, d, m);
                else
                    opRM(0, false, {0x8B}, d, m);
                break;
            default: opRM(0, true, {0x8B}, d, m);
        }
    }
    void store(unsigned size, int s, const Mem& m)
    {
        switch (size) {
            case 0: opRM(0, false, {0x88}, s, m, true); break;
            case 1: opRM(0x66, false, {0x89}, s, m); break;
            case 2: opRM(0, false, {0x89}, s, m); break;
            default: opRM(0, true, {0x89}, s, m);
        }
    }
    void ldr(int d, const Mem& m) { load(3, false, true, d, m); }
    void str(int s, const Mem& m) { store(3, s, m); }
    void lea(bool w, int d, const Mem& m) { opRM(0, w, {0x8D}, d, m); }

    enum Alu : std::uint8_t { Add = 0, Or = 1, And = 4, Sub = 5, Xor = 6, Cmp = 7 };
    void alu(Alu op, bool w, int d, int s) { opRR(0, w, {std::uint8_t(op * 8 + 3)}, d, s); }
    void aluMem(Alu op, bool w, int d, const Mem& m) { opRM(0, w, {std::uint8_t(op * 8 + 3)}, d, m); }
    void aluImm(Alu op, bool w, int d, std::int32_t imm)
    {
        if (fitsI8(imm)) {
            opRR(0, w, {0x83}, op, d);
            byte(std::uint8_t(imm));
        } else {
            opRR(0, w, {0x81}, op, d);
            u32(std::uint32_t(imm));
        }
    }
    void test(bool w, int a, int b) { opRR(0, w, {0x85}, b, a); }
    void imul(bool w, int d, int s) { opRR(0, w, {0x0F, 0xAF}, d, s); }
    void imulImm(bool w, int d, int s, std::int32_t imm)
    {
        if (fitsI8(imm)) {
            opRR(0, w, {0x6B}, d, s);
            byte(std::uint8_t(imm));
        } else {
            opRR(0, w, {0x69}, d, s);
            u32(std::uint32_t(imm));
        }
    }
    enum Shift : std::uint8_t { Rol = 0, Ror = 1, Shl = 4, Shr = 5, Sar = 7 };
    void shiftImm(Shift k, bool w, int d, unsigned n)
    {
        if (n == 1) {
            opRR(0, w, {0xD1}, k, d);
        } else {
            opRR(0, w, {0xC1}, k, d);
            byte(std::uint8_t(n));
        }
    }
    void shiftCl(Shift k, bool w, int d) { opRR(0, w, {0xD3}, k, d); }
    void neg(bool w, int d) { opRR(0, w, {0xF7}, 3, d); }
    void div(bool w, bool isSigned, int s) { opRR(0, w, {0xF7}, isSigned ? 7 : 6, s); }
    void signExtendRax(bool w)  // cdq / cqo
    {
        if (w)
            byte(0x48);
        byte(0x99);
    }
    void setcc(Cond c, int d) { opRR(0, false, {0x0F, std::uint8_t(0x90 | c)}, 0, d, true); }
    void movzx8(int d, int s) { opRR(0, false, {0x0F, 0xB6}, d, s, true); }
    void movsx8(bool w, int d, int s) { opRR(0, w, {0x0F, 0xBE}, d, s, true); }
    void movsx16(bool w, int d, int s) { opRR(0, w, {0x0F, 0xBF}, d, s); }
    void movsxd(int d, int s) { opRR(0, true, {0x63}, d, s); }
    void alu8(Alu op, int d, int s) { opRR(0, false, {std::uint8_t(op * 8 + 2)}, d, s, true); }
    void cmov(Cond c, bool w, int d, int s) { opRR(0, w, {0x0F, std::uint8_t(0x40 | c)}, d, s); }
    void bsr(bool w, int d, int s) { opRR(0, w, {0x0F, 0xBD}, d, s); }
    void bsf(bool w, int d, int s) { opRR(0, w, {0x0F, 0xBC}, d, s); }
    void lzcnt(bool w, int d, int s) { opRR(0xF3, w, {0x0F, 0xBD}, d, s); }
    void tzcnt(bool w, int d, int s) { opRR(0xF3, w, {0x0F, 0xBC}, d, s); }
    void popcnt(bool w, int d, int s) { opRR(0xF3, w, {0x0F, 0xB8}, d, s); }
    void btcImm(bool w, int d, unsigned bit)
    {
        opRR(0, w, {0x0F, 0xBA}, 7, d);
        byte(std::uint8_t(bit));
    }
    void btrImm(bool w, int d, unsigned bit)
    {
        opRR(0, w, {0x0F, 0xBA}, 6, d);
        byte(std::uint8_t(bit));
    }

    // ---------------------------------------------------------- floats ---
    // `dbl`: the double form (F2 prefix), else the single one (F3).
    void movaps(int d, int s)
    {
        if (d != s)
            opRR(0, false, {0x0F, 0x28}, d, s);
    }
    void fload(bool dbl, int d, const Mem& m) { opRM(dbl ? 0xF2 : 0xF3, false, {0x0F, 0x10}, d, m); }
    void fstore(bool dbl, int s, const Mem& m) { opRM(dbl ? 0xF2 : 0xF3, false, {0x0F, 0x11}, s, m); }
    enum FOp : std::uint8_t { FSqrt = 0x51, FAdd = 0x58, FMul = 0x59, FSub = 0x5C, FMin = 0x5D, FDiv = 0x5E, FMax = 0x5F };
    void fop(FOp op, bool dbl, int d, int s) { opRR(dbl ? 0xF2 : 0xF3, false, {0x0F, op}, d, s); }
    void ucomis(bool dbl, int a, int b) { opRR(dbl ? 0x66 : 0, false, {0x0F, 0x2E}, a, b); }
    void xorps(int d, int s) { opRR(0, false, {0x0F, 0x57}, d, s); }
    void andps(int d, int s) { opRR(0, false, {0x0F, 0x54}, d, s); }
    void orps(int d, int s) { opRR(0, false, {0x0F, 0x56}, d, s); }
    /// integer (32 or 64 bits) to float
    void cvtsi2f(bool dbl, bool w, int d, int s) { opRR(dbl ? 0xF2 : 0xF3, w, {0x0F, 0x2A}, d, s); }
    /// float to integer, truncating
    void cvttf2si(bool dbl, bool w, int d, int s) { opRR(dbl ? 0xF2 : 0xF3, w, {0x0F, 0x2C}, d, s); }
    void cvtf2f(bool fromDbl, int d, int s) { opRR(fromDbl ? 0xF2 : 0xF3, false, {0x0F, 0x5A}, d, s); }
    void movToFp(bool w, int x, int r) { opRR(0x66, w, {0x0F, 0x6E}, x, r); }
    void movFromFp(bool w, int r, int x) { opRR(0x66, w, {0x0F, 0x7E}, x, r); }
    /// roundss / roundsd: mode 8 nearest, 9 down, 10 up, 11 toward zero (8: no inexact exception)
    void round(bool dbl, int d, int s, unsigned mode)
    {
        opRR(0x66, false, {0x0F, 0x3A, std::uint8_t(dbl ? 0x0B : 0x0A)}, d, s);
        byte(std::uint8_t(mode));
    }
};

}  // namespace x64
}  // namespace detail
}  // namespace wasm
