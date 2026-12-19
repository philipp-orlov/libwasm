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
    std::size_t committed = 0;  ///< the first bytes that have memory behind them
};
bool codeRegionCreate(std::size_t bytes, CodeRegion& out) noexcept;
void codeRegionDestroy(CodeRegion& region) noexcept;
/// Puts memory behind the first `end` bytes of the region, before they are written. (Windows charges a section's
/// memory when it is committed, so a region commits as it fills; elsewhere the pages come at the first touch.)
bool codeRegionCommit(CodeRegion& region, std::size_t end) noexcept;
/// While one lives, this thread can write to code regions (macOS on Apple silicon: a MAP_JIT region is either
/// written or run, for each thread). Every write through `rw` is in one.
struct CodeWrite
{
    CodeWrite() noexcept;
    ~CodeWrite();
    CodeWrite(const CodeWrite&) = delete;
    CodeWrite& operator=(const CodeWrite&) = delete;
};
/// Tells the processor that the instructions at `rx` changed.
void flushCode(void* rx, std::size_t bytes) noexcept;

/// The address space of guarded memories, kept for the next one: Windows takes about 15 us to reserve and free 8 GiB,
/// and about 1 us to commit in a kept reservation. `guardRegionTake` gives a reservation of `bytes` that no access
/// reaches (a kept one, else a new one), or null. `guardRegionKeep` decommits the first `committed` bytes and keeps the
/// reservation; false when it is not kept (the caller frees it). Elsewhere `guardRegionTake` gives null: the caller
/// reserves.
void* guardRegionTake(std::size_t bytes) noexcept;
bool guardRegionKeep(void* base, std::size_t bytes, std::size_t committed) noexcept;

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
