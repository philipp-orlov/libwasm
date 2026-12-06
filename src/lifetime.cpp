// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// Lifetimes. A node (runtime.hpp) lives while the host holds a token of it, or while a node that lives refers to it.
// The edges are counted here and not by shared pointers, because they make cycles: an instance imports a table and
// puts its own functions in it, and the table then keeps the instance that keeps the table. When a node loses its
// last token or a reference, a search from it finds what nothing outside still holds (trial deletion: take away the
// edges that come from the nodes the search reaches; what has no token and no edge left, and is not reached from a node
// that has, is garbage), and that goes together.
//
// Nothing is taken away under running code: while WebAssembly runs on a thread the node waits in that thread's list,
// and the next outermost call into WebAssembly there (or the next token that ends there) looks at it. A function that
// took its own instance out of the one table that held it runs to its end that way.

#include <algorithm>
#include <mutex>

#include "runtime.hpp"
#include "wasm/wasm.hpp"

namespace wasm {
namespace detail {

namespace {

std::mutex gLock;
std::uint32_t gEpoch = 0;
std::vector<LifeNode*> gSeen, gWork;  // of one search, kept for their capacity

struct Dead
{
    LifeNode::Kind kind;
    void* object;
    const LifeNode* node;  ///< its key for the host (`LifeHooks`)
};

template <class F>
void forEachEdge(LifeNode* n, F&& f)
{
    for (LifeNode* t : n->deps)
        f(t);
    for (const auto& r : n->refs)
        f(r.first);
}

bool running(const ThreadState& ts) noexcept
{
    return ts.activation || ts.stackLimit;
}

/// With the lock: adds to `dead` what goes when `c` has no token.
void gather(LifeNode* c, std::vector<Dead>& dead)
{
    if (c->dead || c->tokens)
        return;
    if (++gEpoch == 0)
        ++gEpoch;
    const std::uint32_t epoch = gEpoch;
    gSeen.clear();
    c->epoch = epoch;
    c->trial = c->inEdges;
    gSeen.push_back(c);
    for (std::size_t i = 0; i < gSeen.size(); ++i) {
        forEachEdge(gSeen[i], [&](LifeNode* t) {
            if (t->epoch != epoch) {
                t->epoch = epoch;
                t->trial = t->inEdges;
                gSeen.push_back(t);
            }
            --t->trial;
        });
    }
    gWork.clear();
    for (LifeNode* n : gSeen) {
        n->live = n->trial > 0 || n->tokens > 0;
        if (n->live)
            gWork.push_back(n);
    }
    while (!gWork.empty()) {
        LifeNode* n = gWork.back();
        gWork.pop_back();
        forEachEdge(n, [&](LifeNode* t) {
            if (!t->live) {
                t->live = true;
                gWork.push_back(t);
            }
        });
    }
    dead.reserve(dead.size() + gSeen.size());  // (nothing below fails)
    for (LifeNode* n : gSeen) {
        if (n->live)
            continue;
        n->dead = true;
        if (n->pendingIn) {
            auto& list = n->pendingIn->pending;
            list.erase(std::remove(list.begin(), list.end(), n), list.end());
            n->pendingIn = nullptr;
        }
        dead.push_back(Dead{n->kind, n->object, n});
    }
    // The edges from what goes to what stays.
    for (LifeNode* n : gSeen) {
        if (!n->dead)
            continue;
        forEachEdge(n, [](LifeNode* t) {
            if (!t->dead)
                --t->inEdges;
        });
    }
}

void destroy(std::vector<Dead>& dead) noexcept
{
    // First nothing of one may be reached from another: an instance is in the list of the memory it uses.
    for (const Dead& d : dead) {
        if (d.kind != LifeNode::Kind::Instance)
            continue;
        InstanceData* inst = static_cast<Instance*>(d.object)->data();
        if (inst && inst->memory) {
            auto& users = inst->memory->users;
            users.erase(std::remove(users.begin(), users.end(), inst), users.end());
            inst->memory = nullptr;
        }
    }
    if (gLifeHooks.gone)
        for (const Dead& d : dead)
            if (d.kind != LifeNode::Kind::Memory)
                gLifeHooks.gone(d.node);
    for (const Dead& d : dead) {
        switch (d.kind) {
            case LifeNode::Kind::Instance: delete static_cast<Instance*>(d.object); break;
            case LifeNode::Kind::Host: InstanceData::destroy(static_cast<InstanceData*>(d.object)); break;
            case LifeNode::Kind::Memory: delete static_cast<MemoryData*>(d.object); break;
            case LifeNode::Kind::Table: delete static_cast<TableData*>(d.object); break;
            case LifeNode::Kind::Global: {
                GlobalData* g = static_cast<GlobalData*>(d.object);
                globalRelease(*g);
                delete g;
                break;
            }
        }
    }
    dead.clear();
}

/// With the lock: looks at the nodes that waited for this thread.
void drain(ThreadState& ts, std::vector<Dead>& dead)
{
    while (!ts.pending.empty()) {
        LifeNode* n = ts.pending.back();
        ts.pending.pop_back();
        n->pendingIn = nullptr;
        gather(n, dead);
    }
}

/// With the lock: `n` lost a token or a reference.
void suspect(LifeNode* n, std::vector<Dead>& dead)
{
    ThreadState& ts = threadState();
    if (!running(ts)) {
        gather(n, dead);
        drain(ts, dead);
        return;
    }
    if (!n->dead && !n->tokens && !n->pendingIn) {
        ts.pending.push_back(n);
        n->pendingIn = &ts;
    }
}

void tokenDead(LifeNode* n) noexcept
{
    std::vector<Dead> dead;
    try {
        std::lock_guard<std::mutex> lock(gLock);
        if (--n->tokens == 0)
            suspect(n, dead);
    } catch (...) {
        // No memory for a list: the node stays until something else looks at it.
    }
    destroy(dead);
}

struct TokenEnd
{
    LifeNode* node;
    void operator()(void*) const noexcept { tokenDead(node); }
};

}  // namespace

std::shared_ptr<void> nodeToken(LifeNode& n)
{
    std::unique_lock<std::mutex> lock(gLock);
    if (std::shared_ptr<void> held = n.token.lock())
        return held;
    ++n.tokens;
    lock.unlock();
    // (Outside the lock: a shared pointer that cannot be made ends its token itself.)
    std::shared_ptr<void> token;
    if (n.kind == LifeNode::Kind::Instance)
        token = std::shared_ptr<Instance>(static_cast<Instance*>(n.object), TokenEnd{&n});
    else
        token = std::shared_ptr<void>(n.object, TokenEnd{&n});
    lock.lock();
    n.token = token;
    return token;
}

void nodeDep(LifeNode& from, LifeNode& to)
{
    if (&from == &to)
        return;
    {
        std::lock_guard<std::mutex> lock(gLock);
        from.deps.push_back(&to);
        ++to.inEdges;
    }
    if (gLifeHooks.hold && to.kind != LifeNode::Kind::Memory)
        gLifeHooks.hold(&from, &to);
}

void nodeHold(LifeNode& from, LifeNode& to, std::uint64_t count)
{
    if (&from == &to || !count)
        return;
    {
        std::lock_guard<std::mutex> lock(gLock);
        for (auto& r : from.refs) {
            if (r.first == &to) {
                r.second += count;
                return;
            }
        }
        from.refs.emplace_back(&to, count);
        ++to.inEdges;
    }
    if (gLifeHooks.hold)
        gLifeHooks.hold(&from, &to);
}

void nodeDrop(LifeNode& from, LifeNode& to, std::uint64_t count) noexcept
{
    if (&from == &to || !count)
        return;
    std::vector<Dead> dead;
    bool last = false;
    try {
        std::lock_guard<std::mutex> lock(gLock);
        for (std::size_t i = 0; i < from.refs.size(); ++i) {
            if (from.refs[i].first != &to)
                continue;
            if (from.refs[i].second > count) {
                from.refs[i].second -= count;
                break;
            }
            from.refs[i] = from.refs.back();
            from.refs.pop_back();
            --to.inEdges;
            last = true;
            suspect(&to, dead);
            break;
        }
    } catch (...) {
    }
    if (last && gLifeHooks.drop)
        gLifeHooks.drop(&from, &to);  // (before `to` may go)
    destroy(dead);
}

void nodeSettle(ThreadState& ts) noexcept
{
    std::vector<Dead> dead;
    try {
        std::lock_guard<std::mutex> lock(gLock);
        drain(ts, dead);
    } catch (...) {
    }
    destroy(dead);
}

}  // namespace detail
}  // namespace wasm
