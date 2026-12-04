// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// The arithmetic of WebAssembly where C++'s differs: division traps, conversions that trap or saturate, and the
// minimum, maximum and rounding of floats.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "runtime.hpp"

namespace wasm {
namespace detail {

template <class T>
inline T divS(T a, T b)
{
    if (b == 0)
        trap(Trap::IntegerDivideByZero);
    if (a == std::numeric_limits<T>::min() && b == -1)
        trap(Trap::IntegerOverflow);
    return a / b;
}
template <class T>
inline T divU(T a, T b)
{
    if (b == 0)
        trap(Trap::IntegerDivideByZero);
    return a / b;
}
template <class T>
inline T remS(T a, T b)
{
    if (b == 0)
        trap(Trap::IntegerDivideByZero);
    if (b == -1)
        return 0;
    return a % b;
}
template <class T>
inline T remU(T a, T b)
{
    if (b == 0)
        trap(Trap::IntegerDivideByZero);
    return a % b;
}
inline std::uint32_t rotl32(std::uint32_t x, std::uint32_t n) { n &= 31; return (x << n) | (x >> ((32 - n) & 31)); }
inline std::uint32_t rotr32(std::uint32_t x, std::uint32_t n) { n &= 31; return (x >> n) | (x << ((32 - n) & 31)); }
inline std::uint64_t rotl64(std::uint64_t x, std::uint64_t n) { n &= 63; return (x << n) | (x >> ((64 - n) & 63)); }
inline std::uint64_t rotr64(std::uint64_t x, std::uint64_t n) { n &= 63; return (x >> n) | (x << ((64 - n) & 63)); }

template <class F>
inline F fmin(F a, F b)
{
    if (a != a || b != b)
        return a + b;  // a NaN, quiet
    if (a == b)
        return std::signbit(a) ? a : b;  // -0 before +0
    return a < b ? a : b;
}
template <class F>
inline F fmax(F a, F b)
{
    if (a != a || b != b)
        return a + b;
    if (a == b)
        return std::signbit(a) ? b : a;
    return a > b ? a : b;
}

// Rounding to an integer value. A NaN comes out quiet: glibc's floor, ceil and trunc on x86-64 give a signalling NaN back
// as it came, where the instructions of arm64 and SSE4.1 quiet it.
template <class F>
inline F fceil(F a) { return a != a ? a + a : std::ceil(a); }
template <class F>
inline F ffloor(F a) { return a != a ? a + a : std::floor(a); }
template <class F>
inline F ftrunc(F a) { return a != a ? a + a : std::trunc(a); }
template <class F>
inline F fnearest(F a) { return a != a ? a + a : std::nearbyint(a); }

// Truncation toward zero. The bounds are the first values out of range, exact in both float types.
template <class I, class F>
inline bool truncInRange(F x)
{
    if (std::numeric_limits<I>::is_signed) {
        const F lo = F(std::numeric_limits<I>::min());  // -2^31 or -2^63: exact
        const F hi = -lo;
        // A double holds -2^31 - 1 exactly, so for i32 from f64 the low bound is open there.
        if (sizeof(I) == 4 && sizeof(F) == 8)
            return x > F(-2147483649.0) && x < hi;
        return x >= lo && x < hi;
    }
    const F hi = F(std::numeric_limits<I>::max() / 2 + 1) * F(2);  // 2^32 or 2^64
    return x > F(-1) && x < hi;
}
template <class I, class F>
inline I truncTrap(F x)
{
    if (x != x)
        trap(Trap::InvalidConversionToInteger);
    if (!truncInRange<I, F>(x))
        trap(Trap::IntegerOverflow);
    return I(x);
}
template <class I, class F>
inline I truncSat(F x)
{
    if (x != x)
        return 0;
    if (truncInRange<I, F>(x))
        return I(x);
    return x < 0 ? std::numeric_limits<I>::min() : std::numeric_limits<I>::max();
}

}  // namespace detail
}  // namespace wasm
