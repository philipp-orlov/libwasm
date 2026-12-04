// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>

#include "regalloc.hpp"

namespace wasm {
namespace detail {

namespace {

struct Scan
{
    const Graph& g;
    const AllocConfig& cfg;
    Allocation& out;
    std::vector<std::uint32_t> start, end;
    std::vector<float> weight;
    std::vector<std::uint32_t> blockStart, blockTerm;  ///< by layout index
    std::vector<std::uint32_t> layoutOf;               ///< by block
    std::vector<std::uint32_t> calls;                  ///< positions, ascending
    std::vector<std::uint32_t> order;                  ///< values by start

    Scan(const Graph& graph, const AllocConfig& config, Allocation& allocation) : g(graph), cfg(config), out(allocation) {}

    static float depthWeight(std::uint32_t depth)
    {
        static const float kWeights[6] = {1, 8, 64, 512, 4096, 32768};
        return kWeights[depth > 5 ? 5 : depth];
    }
    std::uint32_t depthOf(std::int32_t loop) const { return loop < 0 ? 0 : g.loops[std::size_t(loop)].depth; }

    void use(std::uint32_t v, std::uint32_t at, std::int32_t loop)
    {
        if (!hasPlace(g.nodes[v]))
            return;
        if (at > end[v])
            end[v] = at;
        weight[v] += depthWeight(depthOf(loop));
        // Made before a loop and used in it: live through all of the loop.
        for (std::int32_t l = loop; l >= 0; l = g.loops[std::size_t(l)].parent) {
            const Loop& lp = g.loops[std::size_t(l)];
            if (start[v] >= blockStart[lp.firstLayout])
                break;
            const std::uint32_t loopEnd = blockTerm[lp.lastLayout];
            if (loopEnd > end[v])
                end[v] = loopEnd;
        }
    }

    void number()
    {
        const std::size_t n = g.nodes.size();
        start.assign(n, 0);
        end.assign(n, 0);
        weight.assign(n, 0);
        out.pos.assign(n, 0);
        blockStart.resize(g.layout.size());
        blockTerm.resize(g.layout.size());
        layoutOf.assign(g.blocks.size(), 0);
        std::uint32_t at = 1;
        for (std::size_t li = 0; li < g.layout.size(); ++li) {
            const Block& b = g.blocks[g.layout[li]];
            layoutOf[g.layout[li]] = std::uint32_t(li);
            blockStart[li] = at++;
            for (std::uint32_t phi : b.phis) {
                start[phi] = end[phi] = blockStart[li];
                out.pos[phi] = blockStart[li];
                weight[phi] += depthWeight(depthOf(b.loop));
                order.push_back(phi);
            }
            std::uint32_t last = blockStart[li];
            for (std::uint32_t i = b.first; i < b.end; ++i) {
                const Node& node = g.nodes[i];
                if (node.op == OpPhi || node.op == OpNop || (node.flags & kDead))
                    continue;
                last = at++;
                out.pos[i] = last;
                if (hasPlace(node)) {
                    start[i] = end[i] = last;
                    weight[i] += depthWeight(depthOf(b.loop));
                    order.push_back(i);
                }
                if (cfg.isCall && cfg.isCall(g, node))
                    calls.push_back(last);
            }
            blockTerm[li] = last;
        }
    }

    void ranges()
    {
        for (std::size_t li = 0; li < g.layout.size(); ++li) {
            const Block& b = g.blocks[g.layout[li]];
            for (std::uint32_t i = b.first; i < b.end; ++i) {
                const Node& node = g.nodes[i];
                if (node.op == OpPhi || node.op == OpNop || (node.flags & kDead))
                    continue;
                g.forOperands(node, [&](std::uint32_t v) { use(v, out.pos[i], b.loop); });
            }
            // A phi reads its inputs where each predecessor ends.
            for (std::uint32_t phi : b.phis) {
                const Node& node = g.nodes[phi];
                for (std::uint32_t k = 0; k < node.d; ++k) {
                    const std::uint32_t pred = b.preds[k];
                    use(g.extra[node.aux + k], blockTerm[layoutOf[pred]], g.blocks[pred].loop);
                }
            }
        }
    }

    bool crossesCall(std::uint32_t v) const
    {
        const auto it = std::upper_bound(calls.begin(), calls.end(), start[v]);
        return it != calls.end() && *it < end[v];
    }

    void scan()
    {
        const std::size_t n = g.nodes.size();
        out.place.assign(n, kNoPlace);
        if (out.hint.size() != n)
            out.hint.assign(n, -1);
        // For a value that feeds a phi: that phi, to share its register.
        std::vector<std::uint32_t> feeds(n, 0);
        for (std::uint32_t id : g.layout)
            for (std::uint32_t phi : g.blocks[id].phis) {
                const Node& node = g.nodes[phi];
                for (std::uint32_t k = 0; k < node.d; ++k)
                    feeds[g.extra[node.aux + k]] = phi;
            }

        struct Class
        {
            std::uint64_t callerSaved, calleeSaved;
            std::uint32_t holder[64];
            std::uint64_t busy = 0;
        };
        Class classes[2] = {{cfg.gpCallerSaved, cfg.gpCalleeSaved, {}, 0}, {cfg.fpCallerSaved, cfg.fpCalleeSaved, {}, 0}};
        std::vector<std::uint32_t> spilled;

        std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) { return start[a] < start[b]; });
        for (std::uint32_t v : order) {
            const Node& node = g.nodes[v];
            Class& c = classes[isFloatType(node.type) ? 1 : 0];
            // Registers whose value has ended are free again. A value that ends where this one starts is done too:
            // an instruction reads its operands before it writes its result.
            for (Class& k : classes)
                for (std::uint64_t bits = k.busy; bits; bits &= bits - 1) {
                    const unsigned r = unsigned(__builtin_ctzll(bits));
                    if (end[k.holder[r]] <= start[v])
                        k.busy &= ~(std::uint64_t(1) << r);
                }
            if (cfg.paramSlots && node.op == OpParam) {
                out.place[v] = slotPlace(std::uint32_t(node.imm));
                continue;
            }
            const bool crosses = crossesCall(v);
            const std::uint64_t allowed = crosses ? c.calleeSaved : (c.callerSaved | c.calleeSaved);
            const std::uint64_t free = allowed & ~c.busy;
            std::int32_t reg = -1;
            if (free) {
                // The register a phi partner has, the back end's wish, then any: caller-saved first.
                std::int32_t wish = out.hint[v];
                if (node.op == OpPhi) {
                    for (std::uint32_t k = 0; k < node.d && wish < 0; ++k) {
                        const std::int32_t p = out.place[g.extra[node.aux + k]];
                        if (p >= 0 && (free >> p & 1))
                            wish = p;
                    }
                } else if (feeds[v]) {
                    const std::int32_t p = out.place[feeds[v]];
                    if (p >= 0 && (free >> p & 1))
                        wish = p;
                }
                if (wish >= 0 && (free >> wish & 1))
                    reg = wish;
                else if (free & c.callerSaved)
                    reg = __builtin_ctzll(free & c.callerSaved);
                else
                    reg = __builtin_ctzll(free);
            } else if (allowed) {
                // Full: the value with the least use for a register goes to a slot.
                std::uint32_t victim = v;
                float least = weight[v] / float(end[v] - start[v] + 1);
                for (std::uint64_t bits = allowed & c.busy; bits; bits &= bits - 1) {
                    const unsigned r = unsigned(__builtin_ctzll(bits));
                    const std::uint32_t h = c.holder[r];
                    const float w = weight[h] / float(end[h] - start[h] + 1);
                    if (w < least) {
                        least = w;
                        victim = h;
                    }
                }
                if (victim != v) {
                    reg = out.place[victim];
                    out.place[victim] = kNoPlace;
                    spilled.push_back(victim);
                }
            }
            if (reg >= 0) {
                out.place[v] = reg;
                c.busy |= std::uint64_t(1) << reg;
                c.holder[reg] = v;
                (isFloatType(node.type) ? out.fpUsed : out.gpUsed) |= std::uint64_t(1) << reg;
            } else {
                spilled.push_back(v);
            }
        }

        // Slots: values whose ranges do not meet share one.
        std::sort(spilled.begin(), spilled.end(), [&](std::uint32_t a, std::uint32_t b) { return start[a] < start[b]; });
        const std::uint32_t firstSlot = cfg.paramSlots ? std::uint32_t(g.sig->params.size()) : 0;
        std::vector<std::uint32_t> slotEnd;  // by slot - firstSlot
        std::vector<std::uint32_t> freeSlots;
        struct Active
        {
            std::uint32_t end, slot;
        };
        std::vector<Active> active;
        for (std::uint32_t v : spilled) {
            for (std::size_t i = 0; i < active.size();) {
                if (active[i].end < start[v]) {
                    freeSlots.push_back(active[i].slot);
                    active[i] = active.back();
                    active.pop_back();
                } else {
                    ++i;
                }
            }
            std::uint32_t slot;
            if (!freeSlots.empty()) {
                slot = freeSlots.back();
                freeSlots.pop_back();
            } else {
                slot = firstSlot + std::uint32_t(slotEnd.size());
                slotEnd.push_back(0);
            }
            active.push_back({end[v], slot});
            out.place[v] = slotPlace(slot);
        }
        out.numSlots = firstSlot + std::uint32_t(slotEnd.size());
    }
};

}  // namespace

void allocate(const Graph& g, const AllocConfig& config, Allocation& out)
{
    Scan s(g, config, out);
    s.number();
    s.ranges();
    s.scan();
}

}  // namespace detail
}  // namespace wasm
