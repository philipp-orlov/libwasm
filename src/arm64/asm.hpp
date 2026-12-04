// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// An arm64 assembler: one method for each instruction form the code generator uses, into a vector of words.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace wasm {
namespace detail {
namespace a64 {

constexpr int ZR = 31, SP = 31, FP = 29, LR = 30;

enum Cond : std::uint8_t
{
    EQ = 0, NE = 1, HS = 2, LO = 3, MI = 4, PL = 5, VS = 6, VC = 7, HI = 8, LS = 9, GE = 10, LT = 11, GT = 12, LE = 13, AL = 14
};
inline Cond invert(Cond c) noexcept { return Cond(c ^ 1); }

/// A place in the code that branches name before or after it is known.
struct Label
{
    std::int32_t at = -1;             ///< word index, once bound
    std::vector<std::uint32_t> uses;  ///< word indices of the branches that wait
};

struct BranchOutOfRange : std::runtime_error
{
    BranchOutOfRange() : std::runtime_error("branch out of range") {}
};

/// The N:immr:imms of a bitmask immediate, or false when `imm` is not one.
inline bool logicalImm(std::uint64_t imm, unsigned regSize, std::uint32_t& encoding) noexcept
{
    if (regSize == 32)
        imm &= 0xFFFFFFFFu;
    if (imm == 0 || imm == ~std::uint64_t(0) || (regSize == 32 && imm == 0xFFFFFFFFu))
        return false;
    unsigned size = regSize;
    do {
        size /= 2;
        const std::uint64_t mask = (std::uint64_t(1) << size) - 1;
        if ((imm & mask) != ((imm >> size) & mask)) {
            size *= 2;
            break;
        }
    } while (size > 2);
    const std::uint64_t mask = ~std::uint64_t(0) >> (64 - size);
    imm &= mask;
    const auto isMask = [](std::uint64_t v) { return v != 0 && ((v + 1) & v) == 0; };
    const auto isShiftedMask = [&](std::uint64_t v) { return v != 0 && isMask((v - 1) | v); };
    unsigned i, cto;
    if (isShiftedMask(imm)) {
        i = unsigned(__builtin_ctzll(imm));
        cto = unsigned(__builtin_ctzll(~(imm >> i)));
    } else {
        imm |= ~mask;
        if (!isShiftedMask(~imm))
            return false;
        const unsigned clo = unsigned(__builtin_clzll(~imm));
        i = 64 - clo;
        cto = clo + unsigned(__builtin_ctzll(~imm)) - (64 - size);
    }
    const unsigned immr = (size - i) & (size - 1);
    std::uint64_t nimms = ~std::uint64_t(size - 1) << 1;
    nimms |= cto - 1;
    const unsigned n = unsigned((nimms >> 6) & 1) ^ 1;
    encoding = (n << 12) | (immr << 6) | unsigned(nimms & 0x3F);
    return true;
}

class Asm
{
public:
    std::vector<std::uint32_t> code;
    /// Branches to places outside this code: the word, and the address it goes to (fixed when the code is placed).
    struct Far
    {
        std::uint32_t at;
        const void* target;
    };
    std::vector<Far> fars;

    std::uint32_t here() const noexcept { return std::uint32_t(code.size()); }
    void word(std::uint32_t w) { code.push_back(w); }

    // ---------------------------------------------------------- labels ---
    void bind(Label& l)
    {
        l.at = std::int32_t(here());
        for (std::uint32_t use : l.uses)
            patch(use, l.at);
        l.uses.clear();
    }
    void b(Label& l) { branch(0x14000000u, l); }
    void b(Cond c, Label& l) { branch(0x54000000u | c, l); }
    void cbz(bool is64, int rt, Label& l) { branch((is64 ? 0xB4000000u : 0x34000000u) | unsigned(rt), l); }
    void cbnz(bool is64, int rt, Label& l) { branch((is64 ? 0xB5000000u : 0x35000000u) | unsigned(rt), l); }
    void adr(int rd, Label& l) { branch(0x10000000u | unsigned(rd), l); }
    void bFar(const void* target)
    {
        fars.push_back({here(), target});
        word(0x14000000u);
    }
    void blFar(const void* target)
    {
        fars.push_back({here(), target});
        word(0x94000000u);
    }
    void br(int rn) { word(0xD61F0000u | unsigned(rn) << 5); }
    void blr(int rn) { word(0xD63F0000u | unsigned(rn) << 5); }
    void ret() { word(0xD65F03C0u); }
    void brk(unsigned imm = 0) { word(0xD4200000u | imm << 5); }

    // ------------------------------------------------------- constants ---
    void movz(bool is64, int rd, std::uint32_t imm16, unsigned shift = 0)
    {
        word((is64 ? 0xD2800000u : 0x52800000u) | (shift / 16) << 21 | imm16 << 5 | unsigned(rd));
    }
    void movn(bool is64, int rd, std::uint32_t imm16, unsigned shift = 0)
    {
        word((is64 ? 0x92800000u : 0x12800000u) | (shift / 16) << 21 | imm16 << 5 | unsigned(rd));
    }
    void movk(bool is64, int rd, std::uint32_t imm16, unsigned shift)
    {
        word((is64 ? 0xF2800000u : 0x72800000u) | (shift / 16) << 21 | imm16 << 5 | unsigned(rd));
    }
    /// How many instructions `movImm` takes.
    static unsigned movImmCost(bool is64, std::uint64_t v) noexcept
    {
        if (!is64)
            v &= 0xFFFFFFFFu;
        std::uint32_t enc;
        if (logicalImm(v, is64 ? 64 : 32, enc))
            return 1;
        const unsigned parts = is64 ? 4 : 2;
        unsigned zeros = 0, ones = 0;
        for (unsigned i = 0; i < parts; ++i) {
            const std::uint32_t h = std::uint32_t(v >> (16 * i)) & 0xFFFF;
            zeros += h == 0;
            ones += h == 0xFFFF;
        }
        const unsigned most = zeros > ones ? zeros : ones;
        return most == parts ? 1 : parts - most;
    }
    void movImm(bool is64, int rd, std::uint64_t v)
    {
        if (!is64)
            v &= 0xFFFFFFFFu;
        const unsigned parts = is64 ? 4 : 2;
        unsigned zeros = 0, ones = 0;
        for (unsigned i = 0; i < parts; ++i) {
            const std::uint32_t h = std::uint32_t(v >> (16 * i)) & 0xFFFF;
            zeros += h == 0;
            ones += h == 0xFFFF;
        }
        std::uint32_t enc;
        if (zeros < parts - 1 && ones < parts - 1 && logicalImm(v, is64 ? 64 : 32, enc)) {
            word((is64 ? 0xB2000000u : 0x32000000u) | enc << 10 | 31u << 5 | unsigned(rd));  // orr rd, zr, #v
            return;
        }
        const bool negative = ones > zeros;
        const std::uint32_t skip = negative ? 0xFFFF : 0;
        bool first = true;
        for (unsigned i = 0; i < parts; ++i) {
            const std::uint32_t h = std::uint32_t(v >> (16 * i)) & 0xFFFF;
            if (h == skip)
                continue;
            if (first) {
                if (negative)
                    movn(is64, rd, ~h & 0xFFFF, 16 * i);
                else
                    movz(is64, rd, h, 16 * i);
                first = false;
            } else {
                movk(is64, rd, h, 16 * i);
            }
        }
        if (first) {
            if (negative)
                movn(is64, rd, 0);
            else
                movz(is64, rd, 0);
        }
    }

    // ------------------------------------------------------ arithmetic ---
    // op: 0 add, 1 sub; s: set flags.
    void addSubImm(bool is64, bool sub, bool s, int rd, int rn, std::uint32_t imm12, bool shifted = false)
    {
        word(0x11000000u | sf(is64) | unsigned(sub) << 30 | unsigned(s) << 29 | unsigned(shifted) << 22 | imm12 << 10 |
             unsigned(rn) << 5 | unsigned(rd));
    }
    void addSubReg(bool is64, bool sub, bool s, int rd, int rn, int rm, unsigned shiftType = 0, unsigned amount = 0)
    {
        word(0x0B000000u | sf(is64) | unsigned(sub) << 30 | unsigned(s) << 29 | shiftType << 22 | unsigned(rm) << 16 |
             amount << 10 | unsigned(rn) << 5 | unsigned(rd));
    }
    /// With rn or rd the stack pointer: the extended form (uxtx).
    void addSubExt(bool sub, bool s, int rd, int rn, int rm)
    {
        word(0x8B206000u | unsigned(sub) << 30 | unsigned(s) << 29 | unsigned(rm) << 16 | unsigned(rn) << 5 | unsigned(rd));
    }
    /// rd = rn + (zero-extended wm << shift), 64-bit.
    void addUxtw(int rd, int rn, int rm, unsigned shift = 0)
    {
        word(0x8B204000u | unsigned(rm) << 16 | shift << 10 | unsigned(rn) << 5 | unsigned(rd));
    }
    void add(bool is64, int rd, int rn, int rm) { addSubReg(is64, false, false, rd, rn, rm); }
    void sub(bool is64, int rd, int rn, int rm) { addSubReg(is64, true, false, rd, rn, rm); }
    void cmp(bool is64, int rn, int rm) { addSubReg(is64, true, true, ZR, rn, rm); }
    void neg(bool is64, int rd, int rm) { addSubReg(is64, true, false, rd, ZR, rm); }
    /// rd = rn + imm for any imm that fits 24 bits (two instructions when it needs both halves). rd and rn may be sp.
    void addImm(bool is64, int rd, int rn, std::uint32_t imm)
    {
        if (imm & 0xFFF000) {
            addSubImm(is64, false, false, rd, rn, (imm >> 12) & 0xFFF, true);
            rn = rd;
        }
        if ((imm & 0xFFF) || !(imm & 0xFFF000))
            addSubImm(is64, false, false, rd, rn, imm & 0xFFF);
    }
    void subImm(bool is64, int rd, int rn, std::uint32_t imm)
    {
        if (imm & 0xFFF000) {
            addSubImm(is64, true, false, rd, rn, (imm >> 12) & 0xFFF, true);
            rn = rd;
        }
        if ((imm & 0xFFF) || !(imm & 0xFFF000))
            addSubImm(is64, true, false, rd, rn, imm & 0xFFF);
    }
    void cmpImm(bool is64, int rn, std::uint32_t imm12) { addSubImm(is64, true, true, ZR, rn, imm12); }
    void cmnImm(bool is64, int rn, std::uint32_t imm12) { addSubImm(is64, false, true, ZR, rn, imm12); }

    // opc: 0 and, 1 orr, 2 eor, 3 ands
    void logicReg(bool is64, unsigned opc, int rd, int rn, int rm, bool invert = false, unsigned lsl = 0)
    {
        word(0x0A000000u | sf(is64) | opc << 29 | unsigned(invert) << 21 | unsigned(rm) << 16 | lsl << 10 | unsigned(rn) << 5 |
             unsigned(rd));
    }
    void logicImm(bool is64, unsigned opc, int rd, int rn, std::uint32_t encoding)
    {
        word(0x12000000u | sf(is64) | opc << 29 | encoding << 10 | unsigned(rn) << 5 | unsigned(rd));
    }
    void mov(bool is64, int rd, int rm) { logicReg(is64, 1, rd, ZR, rm); }
    void movSp(int rd, int rn) { addSubImm(true, false, false, rd, rn, 0); }  // to or from sp
    void tst(bool is64, int rn, int rm) { logicReg(is64, 3, ZR, rn, rm); }

    // op: 0 lsl, 1 lsr, 2 asr, 3 ror
    void shiftReg(bool is64, unsigned op, int rd, int rn, int rm)
    {
        word(0x1AC02000u | sf(is64) | op << 10 | unsigned(rm) << 16 | unsigned(rn) << 5 | unsigned(rd));
    }
    void bitfield(bool is64, bool isSigned, int rd, int rn, unsigned immr, unsigned imms)
    {
        word((isSigned ? 0x13000000u : 0x53000000u) | sf(is64) | (is64 ? 1u << 22 : 0) | immr << 16 | imms << 10 |
             unsigned(rn) << 5 | unsigned(rd));
    }
    void shiftImm(bool is64, unsigned op, int rd, int rn, unsigned amount)
    {
        const unsigned bits = is64 ? 64 : 32;
        amount &= bits - 1;
        switch (op) {
            case 0: bitfield(is64, false, rd, rn, (bits - amount) & (bits - 1), bits - 1 - amount); break;
            case 1: bitfield(is64, false, rd, rn, amount, bits - 1); break;
            case 2: bitfield(is64, true, rd, rn, amount, bits - 1); break;
            default:
                word((is64 ? 0x93C00000u : 0x13800000u) | unsigned(rn) << 16 | amount << 10 | unsigned(rn) << 5 | unsigned(rd));
        }
    }
    void sxtb(bool is64, int rd, int rn) { bitfield(is64, true, rd, rn, 0, 7); }
    void sxth(bool is64, int rd, int rn) { bitfield(is64, true, rd, rn, 0, 15); }
    void sxtw(int rd, int rn) { bitfield(true, true, rd, rn, 0, 31); }

    void madd(bool is64, int rd, int rn, int rm, int ra)
    {
        word(0x1B000000u | sf(is64) | unsigned(rm) << 16 | unsigned(ra) << 10 | unsigned(rn) << 5 | unsigned(rd));
    }
    void msub(bool is64, int rd, int rn, int rm, int ra)
    {
        word(0x1B008000u | sf(is64) | unsigned(rm) << 16 | unsigned(ra) << 10 | unsigned(rn) << 5 | unsigned(rd));
    }
    void mul(bool is64, int rd, int rn, int rm) { madd(is64, rd, rn, rm, ZR); }
    void sdiv(bool is64, int rd, int rn, int rm) { word(0x1AC00C00u | sf(is64) | unsigned(rm) << 16 | unsigned(rn) << 5 | unsigned(rd)); }
    void udiv(bool is64, int rd, int rn, int rm) { word(0x1AC00800u | sf(is64) | unsigned(rm) << 16 | unsigned(rn) << 5 | unsigned(rd)); }
    void clz(bool is64, int rd, int rn) { word(0x5AC01000u | sf(is64) | unsigned(rn) << 5 | unsigned(rd)); }
    void rbit(bool is64, int rd, int rn) { word(0x5AC00000u | sf(is64) | unsigned(rn) << 5 | unsigned(rd)); }

    void csel(bool is64, int rd, int rn, int rm, Cond c)
    {
        word(0x1A800000u | sf(is64) | unsigned(rm) << 16 | unsigned(c) << 12 | unsigned(rn) << 5 | unsigned(rd));
    }
    void cset(int rd, Cond c) { word(0x1A9F07E0u | unsigned(invert(c)) << 12 | unsigned(rd)); }
    /// Compares rn with imm5 when `c` holds, else sets the flags to `nzcv`.
    void ccmpImm(bool is64, int rn, unsigned imm5, unsigned nzcv, Cond c)
    {
        word(0x7A400800u | sf(is64) | imm5 << 16 | unsigned(c) << 12 | unsigned(rn) << 5 | nzcv);
    }
    void ccmnImm(bool is64, int rn, unsigned imm5, unsigned nzcv, Cond c)
    {
        word(0x3A400800u | sf(is64) | imm5 << 16 | unsigned(c) << 12 | unsigned(rn) << 5 | nzcv);
    }

    // ---------------------------------------------------------- memory ---
    // Integer loads and stores. `size`: log2 of the bytes. For a load: `signExtend` and whether the register is 64-bit.
    enum Access : std::uint8_t { Store, Load, LoadSigned64, LoadSigned32 };
    void memImm(unsigned size, Access a, int rt, int rn, std::uint32_t offset)
    {
        // offset is a multiple of the size and below 4096 times it
        word(0x39000000u | size << 30 | accessBits(a) << 22 | (offset >> size) << 10 | unsigned(rn) << 5 | unsigned(rt));
    }
    void memUnscaled(unsigned size, Access a, int rt, int rn, std::int32_t offset)
    {
        word(0x38000000u | size << 30 | accessBits(a) << 22 | (std::uint32_t(offset) & 0x1FF) << 12 | unsigned(rn) << 5 | unsigned(rt));
    }
    /// [rn + rm], or [rn + zero-extended wm] with `uxtw`; `scaled`: the index counts elements of the access size.
    void memReg(unsigned size, Access a, int rt, int rn, int rm, bool uxtw = false, bool scaled = false)
    {
        word(0x38200800u | size << 30 | accessBits(a) << 22 | unsigned(rm) << 16 | (uxtw ? 2u : 3u) << 13 |
             unsigned(scaled) << 12 | unsigned(rn) << 5 | unsigned(rt));
    }
    static bool fitsScaled(unsigned size, std::uint64_t offset) noexcept
    {
        return (offset & ((1u << size) - 1)) == 0 && (offset >> size) < 4096;
    }
    void ldr(bool is64, int rt, int rn, std::uint32_t offset) { memImm(is64 ? 3 : 2, Load, rt, rn, offset); }
    void str(bool is64, int rt, int rn, std::uint32_t offset) { memImm(is64 ? 3 : 2, Store, rt, rn, offset); }
    // Floating-point registers: size 2 (s) or 3 (d).
    void fmemImm(unsigned size, bool load, int vt, int rn, std::uint32_t offset)
    {
        word(0x3D000000u | size << 30 | unsigned(load) << 22 | (offset >> size) << 10 | unsigned(rn) << 5 | unsigned(vt));
    }
    void fmemUnscaled(unsigned size, bool load, int vt, int rn, std::int32_t offset)
    {
        word(0x3C000000u | size << 30 | unsigned(load) << 22 | (std::uint32_t(offset) & 0x1FF) << 12 | unsigned(rn) << 5 | unsigned(vt));
    }
    void fmemReg(unsigned size, bool load, int vt, int rn, int rm, bool uxtw = false)
    {
        word(0x3C200800u | size << 30 | unsigned(load) << 22 | unsigned(rm) << 16 | (uxtw ? 2u : 3u) << 13 | unsigned(rn) << 5 | unsigned(vt));
    }
    void stpPre(int r1, int r2, int rn, std::int32_t offset)
    {
        word(0xA9800000u | (std::uint32_t(offset / 8) & 0x7F) << 15 | unsigned(r2) << 10 | unsigned(rn) << 5 | unsigned(r1));
    }
    void ldpPost(int r1, int r2, int rn, std::int32_t offset)
    {
        word(0xA8C00000u | (std::uint32_t(offset / 8) & 0x7F) << 15 | unsigned(r2) << 10 | unsigned(rn) << 5 | unsigned(r1));
    }
    void stp(int r1, int r2, int rn, std::int32_t offset)
    {
        word(0xA9000000u | (std::uint32_t(offset / 8) & 0x7F) << 15 | unsigned(r2) << 10 | unsigned(rn) << 5 | unsigned(r1));
    }
    void ldp(int r1, int r2, int rn, std::int32_t offset)
    {
        word(0xA9400000u | (std::uint32_t(offset / 8) & 0x7F) << 15 | unsigned(r2) << 10 | unsigned(rn) << 5 | unsigned(r1));
    }
    void fstp(int v1, int v2, int rn, std::int32_t offset)
    {
        word(0x6D000000u | (std::uint32_t(offset / 8) & 0x7F) << 15 | unsigned(v2) << 10 | unsigned(rn) << 5 | unsigned(v1));
    }
    void fldp(int v1, int v2, int rn, std::int32_t offset)
    {
        word(0x6D400000u | (std::uint32_t(offset / 8) & 0x7F) << 15 | unsigned(v2) << 10 | unsigned(rn) << 5 | unsigned(v1));
    }

    // ----------------------------------------------------------- float ---
    // dbl: double precision. op1: 0 fmov, 1 fabs, 2 fneg, 3 fsqrt, 8 frintn, 9 frintp, 10 frintm, 11 frintz
    void f1(bool dbl, unsigned op, int vd, int vn) { word(0x1E204000u | ty(dbl) | op << 15 | unsigned(vn) << 5 | unsigned(vd)); }
    void fmov(bool dbl, int vd, int vn) { f1(dbl, 0, vd, vn); }
    void fcvtToDouble(int vd, int vn) { word(0x1E22C000u | unsigned(vn) << 5 | unsigned(vd)); }
    void fcvtToSingle(int vd, int vn) { word(0x1E624000u | unsigned(vn) << 5 | unsigned(vd)); }
    // op2: 0 fmul, 1 fdiv, 2 fadd, 3 fsub, 4 fmax, 5 fmin
    void f2(bool dbl, unsigned op, int vd, int vn, int vm)
    {
        word(0x1E200800u | ty(dbl) | unsigned(vm) << 16 | op << 12 | unsigned(vn) << 5 | unsigned(vd));
    }
    void fcmp(bool dbl, int vn, int vm) { word(0x1E202000u | ty(dbl) | unsigned(vm) << 16 | unsigned(vn) << 5); }
    void fcmpZero(bool dbl, int vn) { word(0x1E202008u | ty(dbl) | unsigned(vn) << 5); }
    void fcsel(bool dbl, int vd, int vn, int vm, Cond c)
    {
        word(0x1E200C00u | ty(dbl) | unsigned(vm) << 16 | unsigned(c) << 12 | unsigned(vn) << 5 | unsigned(vd));
    }
    void scvtf(bool dbl, bool from64, bool isUnsigned, int vd, int rn)
    {
        word((isUnsigned ? 0x1E230000u : 0x1E220000u) | sf(from64) | ty(dbl) | unsigned(rn) << 5 | unsigned(vd));
    }
    void fcvtz(bool dbl, bool to64, bool isUnsigned, int rd, int vn)
    {
        word((isUnsigned ? 0x1E390000u : 0x1E380000u) | sf(to64) | ty(dbl) | unsigned(vn) << 5 | unsigned(rd));
    }
    void fmovToGp(bool is64, int rd, int vn) { word((is64 ? 0x9E660000u : 0x1E260000u) | unsigned(vn) << 5 | unsigned(rd)); }
    void fmovFromGp(bool is64, int vd, int rn) { word((is64 ? 0x9E670000u : 0x1E270000u) | unsigned(rn) << 5 | unsigned(vd)); }
    void moviZero(int vd) { word(0x6F00E400u | unsigned(vd)); }
    void cnt8(int vd, int vn) { word(0x0E205800u | unsigned(vn) << 5 | unsigned(vd)); }
    void addv8(int vd, int vn) { word(0x0E31B800u | unsigned(vn) << 5 | unsigned(vd)); }

private:
    static std::uint32_t sf(bool is64) noexcept { return is64 ? 0x80000000u : 0; }
    static std::uint32_t ty(bool dbl) noexcept { return dbl ? 0x00400000u : 0; }
    static std::uint32_t accessBits(Access a) noexcept { return a == Store ? 0 : a == Load ? 1 : a == LoadSigned64 ? 2 : 3; }

    void branch(std::uint32_t w, Label& l)
    {
        const std::uint32_t at = here();
        word(w);
        if (l.at >= 0)
            patch(at, l.at);
        else
            l.uses.push_back(at);
    }
    void patch(std::uint32_t at, std::int32_t target)
    {
        const std::int32_t delta = target - std::int32_t(at);
        std::uint32_t& w = code[at];
        if ((w & 0x7C000000u) == 0x14000000u) {  // b, bl
            w |= std::uint32_t(delta) & 0x03FFFFFFu;
        } else if ((w & 0x9F000000u) == 0x10000000u) {  // adr
            const std::int32_t bytes = delta * 4;
            if (bytes < -(1 << 20) || bytes >= (1 << 20))
                throw BranchOutOfRange();
            w |= (std::uint32_t(bytes) & 3) << 29 | ((std::uint32_t(bytes) >> 2) & 0x7FFFF) << 5;
        } else {  // b.cond, cbz, cbnz
            if (delta < -(1 << 18) || delta >= (1 << 18))
                throw BranchOutOfRange();
            w |= (std::uint32_t(delta) & 0x7FFFF) << 5;
        }
    }
};

}  // namespace a64
}  // namespace detail
}  // namespace wasm
