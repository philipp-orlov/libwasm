// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// A place for every value: a register of its class or a frame slot. Linear scan over the blocks in layout order,
// one range for each value from where it is made to its last use (through the end of a loop it is used in but made
// before). A value that is live across a call takes a register the call keeps, or a slot.
#pragma once

#include <cstdint>
#include <vector>

#include "ir.hpp"

namespace wasm {
namespace detail {

struct AllocConfig
{
    std::uint64_t gpCallerSaved = 0;  ///< bit r: general register r may hold a value, and a call clobbers it
    std::uint64_t gpCalleeSaved = 0;  ///< bit r: may hold a value across a call
    std::uint64_t fpCallerSaved = 0;
    std::uint64_t fpCalleeSaved = 0;
    /// The node clobbers the caller-saved registers.
    bool (*isCall)(const Graph& g, const Node& n) = nullptr;
    /// Give the parameters the first slots, in order, and let nothing else have them (the interpreter).
    bool paramSlots = false;
};

/// A value's place: a register number (>= 0), a slot (-1 - slot), or none.
constexpr std::int32_t kNoPlace = INT32_MIN;
inline bool isSlot(std::int32_t place) noexcept { return place < 0 && place != kNoPlace; }
inline std::uint32_t slotOf(std::int32_t place) noexcept { return std::uint32_t(-1 - place); }
inline std::int32_t slotPlace(std::uint32_t slot) noexcept { return -1 - std::int32_t(slot); }

struct Allocation
{
    std::vector<std::int32_t> place;  ///< by node
    std::vector<std::int32_t> hint;   ///< by node: a register to prefer, or -1; a back end fills it before `allocate`
    std::uint32_t numSlots = 0;
    std::uint64_t gpUsed = 0, fpUsed = 0;  ///< registers that hold a value somewhere
    std::vector<std::uint32_t> pos;        ///< by node: its position in the order of the code
};

/// Whether a node's value needs a place.
inline bool hasPlace(const Node& n) noexcept { return n.type != 0 && !(n.flags & (kDead | kRemat)) && n.op != OpNop; }

void allocate(const Graph& g, const AllocConfig& config, Allocation& out);

/// A set of moves that happen at once, written as a sequence of `move(to, from)`; a cycle is broken through a spare
/// place.
struct ParallelMove
{
    struct Item
    {
        std::int64_t to, from;
    };
    std::vector<Item> items;
    void add(std::int64_t to, std::int64_t from)
    {
        if (to != from)
            items.push_back({to, from});
    }
    /// Emits the moves in an order that reads every source before it is overwritten. `scratchFor(from)` names the
    /// spare place for a value that sits in `from`.
    template <class S, class F>
    void resolve(S&& scratchFor, F&& move)
    {
        std::size_t left = items.size();
        std::vector<bool> done(items.size(), false);
        while (left) {
            bool progress = false;
            for (std::size_t i = 0; i < items.size(); ++i) {
                if (done[i])
                    continue;
                // Safe when nothing still pending reads the destination.
                bool blocked = false;
                for (std::size_t k = 0; k < items.size(); ++k)
                    if (!done[k] && k != i && items[k].from == items[i].to) {
                        blocked = true;
                        break;
                    }
                if (blocked)
                    continue;
                move(items[i].to, items[i].from);
                done[i] = true;
                --left;
                progress = true;
            }
            if (!progress) {
                // A cycle: put one source aside.
                for (std::size_t i = 0; i < items.size(); ++i) {
                    if (done[i])
                        continue;
                    const std::int64_t was = items[i].from;
                    const std::int64_t scratch = scratchFor(was);
                    move(scratch, was);
                    for (std::size_t k = 0; k < items.size(); ++k)
                        if (!done[k] && items[k].from == was)
                            items[k].from = scratch;
                    break;
                }
            }
        }
        items.clear();
    }
};

}  // namespace detail
}  // namespace wasm
