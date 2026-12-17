// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// The JavaScript API of WebAssembly (the WebAssembly object of the standard's JavaScript interface) for a libscript
// context: the target wasm::js, which CMake makes when the including project has the target script::script.
//
//     global.defineProperty("WebAssembly", wasm::js::makeWebAssembly(ctx), script::PropertyFlags::Hidden);
#pragma once

#include <string_view>

#include <script/script.hpp>

namespace wasm::js {

/// A new WebAssembly object for `ctx`: its natives, and the script that makes the object from them. The script is
/// compiled once in a process; later contexts load its image.
script::Value makeWebAssembly(script::Context& ctx);

/// The natives of the script, as an object (src/js/natives.cpp lists them).
script::Value natives(script::Context& ctx);

/// The script: a function of the natives that gives the WebAssembly object.
std::string_view source();

}  // namespace wasm::js
