// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// The numeric instructions of WebAssembly that take one or two operands and give one result, in the order of their
// opcodes from 0x45. The validator, the graph builder and the back ends read this one table.
//   X(Name, first operand, second operand (None for a unary), result)
#pragma once

#define WASM_NUMERIC_OPS(X) \
    X(I32Eqz, I32, None, I32) \
    X(I32Eq, I32, I32, I32) X(I32Ne, I32, I32, I32) X(I32LtS, I32, I32, I32) X(I32LtU, I32, I32, I32) \
    X(I32GtS, I32, I32, I32) X(I32GtU, I32, I32, I32) X(I32LeS, I32, I32, I32) X(I32LeU, I32, I32, I32) \
    X(I32GeS, I32, I32, I32) X(I32GeU, I32, I32, I32) \
    X(I64Eqz, I64, None, I32) \
    X(I64Eq, I64, I64, I32) X(I64Ne, I64, I64, I32) X(I64LtS, I64, I64, I32) X(I64LtU, I64, I64, I32) \
    X(I64GtS, I64, I64, I32) X(I64GtU, I64, I64, I32) X(I64LeS, I64, I64, I32) X(I64LeU, I64, I64, I32) \
    X(I64GeS, I64, I64, I32) X(I64GeU, I64, I64, I32) \
    X(F32Eq, F32, F32, I32) X(F32Ne, F32, F32, I32) X(F32Lt, F32, F32, I32) X(F32Gt, F32, F32, I32) \
    X(F32Le, F32, F32, I32) X(F32Ge, F32, F32, I32) \
    X(F64Eq, F64, F64, I32) X(F64Ne, F64, F64, I32) X(F64Lt, F64, F64, I32) X(F64Gt, F64, F64, I32) \
    X(F64Le, F64, F64, I32) X(F64Ge, F64, F64, I32) \
    X(I32Clz, I32, None, I32) X(I32Ctz, I32, None, I32) X(I32Popcnt, I32, None, I32) \
    X(I32Add, I32, I32, I32) X(I32Sub, I32, I32, I32) X(I32Mul, I32, I32, I32) X(I32DivS, I32, I32, I32) \
    X(I32DivU, I32, I32, I32) X(I32RemS, I32, I32, I32) X(I32RemU, I32, I32, I32) X(I32And, I32, I32, I32) \
    X(I32Or, I32, I32, I32) X(I32Xor, I32, I32, I32) X(I32Shl, I32, I32, I32) X(I32ShrS, I32, I32, I32) \
    X(I32ShrU, I32, I32, I32) X(I32Rotl, I32, I32, I32) X(I32Rotr, I32, I32, I32) \
    X(I64Clz, I64, None, I64) X(I64Ctz, I64, None, I64) X(I64Popcnt, I64, None, I64) \
    X(I64Add, I64, I64, I64) X(I64Sub, I64, I64, I64) X(I64Mul, I64, I64, I64) X(I64DivS, I64, I64, I64) \
    X(I64DivU, I64, I64, I64) X(I64RemS, I64, I64, I64) X(I64RemU, I64, I64, I64) X(I64And, I64, I64, I64) \
    X(I64Or, I64, I64, I64) X(I64Xor, I64, I64, I64) X(I64Shl, I64, I64, I64) X(I64ShrS, I64, I64, I64) \
    X(I64ShrU, I64, I64, I64) X(I64Rotl, I64, I64, I64) X(I64Rotr, I64, I64, I64) \
    X(F32Abs, F32, None, F32) X(F32Neg, F32, None, F32) X(F32Ceil, F32, None, F32) X(F32Floor, F32, None, F32) \
    X(F32Trunc, F32, None, F32) X(F32Nearest, F32, None, F32) X(F32Sqrt, F32, None, F32) \
    X(F32Add, F32, F32, F32) X(F32Sub, F32, F32, F32) X(F32Mul, F32, F32, F32) X(F32Div, F32, F32, F32) \
    X(F32Min, F32, F32, F32) X(F32Max, F32, F32, F32) X(F32Copysign, F32, F32, F32) \
    X(F64Abs, F64, None, F64) X(F64Neg, F64, None, F64) X(F64Ceil, F64, None, F64) X(F64Floor, F64, None, F64) \
    X(F64Trunc, F64, None, F64) X(F64Nearest, F64, None, F64) X(F64Sqrt, F64, None, F64) \
    X(F64Add, F64, F64, F64) X(F64Sub, F64, F64, F64) X(F64Mul, F64, F64, F64) X(F64Div, F64, F64, F64) \
    X(F64Min, F64, F64, F64) X(F64Max, F64, F64, F64) X(F64Copysign, F64, F64, F64) \
    X(I32WrapI64, I64, None, I32) \
    X(I32TruncF32S, F32, None, I32) X(I32TruncF32U, F32, None, I32) X(I32TruncF64S, F64, None, I32) \
    X(I32TruncF64U, F64, None, I32) \
    X(I64ExtendI32S, I32, None, I64) X(I64ExtendI32U, I32, None, I64) \
    X(I64TruncF32S, F32, None, I64) X(I64TruncF32U, F32, None, I64) X(I64TruncF64S, F64, None, I64) \
    X(I64TruncF64U, F64, None, I64) \
    X(F32ConvertI32S, I32, None, F32) X(F32ConvertI32U, I32, None, F32) X(F32ConvertI64S, I64, None, F32) \
    X(F32ConvertI64U, I64, None, F32) X(F32DemoteF64, F64, None, F32) \
    X(F64ConvertI32S, I32, None, F64) X(F64ConvertI32U, I32, None, F64) X(F64ConvertI64S, I64, None, F64) \
    X(F64ConvertI64U, I64, None, F64) X(F64PromoteF32, F32, None, F64) \
    X(I32ReinterpretF32, F32, None, I32) X(I64ReinterpretF64, F64, None, I64) X(F32ReinterpretI32, I32, None, F32) \
    X(F64ReinterpretI64, I64, None, F64) \
    X(I32Extend8S, I32, None, I32) X(I32Extend16S, I32, None, I32) X(I64Extend8S, I64, None, I64) \
    X(I64Extend16S, I64, None, I64) X(I64Extend32S, I64, None, I64) \
    /* 0xFC 0..7, which follow here as 0xC5..0xCC */ \
    X(I32TruncSatF32S, F32, None, I32) X(I32TruncSatF32U, F32, None, I32) X(I32TruncSatF64S, F64, None, I32) \
    X(I32TruncSatF64U, F64, None, I32) X(I64TruncSatF32S, F32, None, I64) X(I64TruncSatF32U, F32, None, I64) \
    X(I64TruncSatF64S, F64, None, I64) X(I64TruncSatF64U, F64, None, I64)

namespace wasm {
namespace detail {

constexpr unsigned kFirstNumericOp = 0x45;
constexpr unsigned kLastPlainNumericOp = 0xC4;  ///< i64.extend32_s; the saturating truncations follow it in the table
constexpr unsigned kFirstSatOp = 0xC5;
constexpr unsigned kNumericOpEnd = 0xCD;

}  // namespace detail
}  // namespace wasm
