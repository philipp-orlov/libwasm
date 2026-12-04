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

}  // namespace detail
}  // namespace wasm
