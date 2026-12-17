# Copyright (c) 2026 Philipp Orlov
# SPDX-License-Identifier: Apache-2.0

# Write INPUT as a C++ string constant SYMBOL (namespace wasm::js) into OUTPUT.
file(READ "${INPUT}" content HEX)
string(LENGTH "${content}" length)
math(EXPR bytes "${length} / 2")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "'\\\\x\\1'," content "${content}")
file(WRITE "${OUTPUT}" "// Made by cmake/embed.cmake from ${INPUT}.\n#include <cstddef>\nnamespace wasm::js {\nextern const char ${SYMBOL}[];\nextern const std::size_t ${SYMBOL}Size;\nconst char ${SYMBOL}[] = {${content} 0};\nconst std::size_t ${SYMBOL}Size = ${bytes};\n}\n")
