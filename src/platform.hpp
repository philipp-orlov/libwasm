// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// What differs between operating systems: the bounds of a thread's stack, executable memory, and the handler for a
// fault in compiled code. Linux, macOS and Windows each have their part of platform.cpp.
#pragma once

#include <cstddef>
#include <cstdint>

namespace wasm {
namespace detail {

/// The lowest address of the calling thread's stack, or null when the system does not tell.
void* stackLowest() noexcept;

/// Memory for compiled code: two views of the same pages, one to write through and one to run from, so that no page
/// is writable and executable through one mapping. Where the system refuses two views, one view that is both.
struct CodeRegion
{
    std::uint8_t* rw = nullptr;
    std::uint8_t* rx = nullptr;
    std::size_t bytes = 0;
};
bool codeRegionCreate(std::size_t bytes, CodeRegion& out) noexcept;
void codeRegionDestroy(CodeRegion& region) noexcept;
/// Tells the processor that the instructions at `rx` changed.
void flushCode(void* rx, std::size_t bytes) noexcept;

/// Guarded memory: an access of compiled code past the end of a memory faults, and the handler turns the fault into
/// a trap. `installFaultHandler` returns false where this is not available; `onFault` is where a faulting thread
/// continues (a function of one argument, the trap, that does not return).
bool installFaultHandler(void (*onFault)(int trap)) noexcept;
/// The ranges the handler answers for: a fault counts when its instruction is in a code range and its address in a
/// memory range. `add` returns false when the table is full.
bool faultRangeAdd(bool code, const void* base, std::size_t bytes) noexcept;
void faultRangeRemove(bool code, const void* base) noexcept;

}  // namespace detail
}  // namespace wasm
