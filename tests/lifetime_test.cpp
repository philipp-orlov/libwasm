// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// What keeps what alive: instances that keep each other through a table go when the last handle does, a table lets go
// of an instance when its last function leaves the table, the host hears of every externref a table or a global takes
// and gives back and of who refers to whom, and the table of fault ranges grows.

#include <cstdio>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "wasm/wasm.hpp"

namespace {

int gFailed = 0;
#define CHECK(x)                                                         \
    do {                                                                 \
        if (!(x)) {                                                      \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);     \
            ++gFailed;                                                   \
        }                                                                \
    } while (0)

using Bytes = std::vector<std::uint8_t>;

void section(Bytes& out, std::uint8_t id, const Bytes& body)
{
    out.push_back(id);
    out.push_back(std::uint8_t(body.size()));  // (every section here is under 128 bytes)
    out.insert(out.end(), body.begin(), body.end());
}

Bytes header()
{
    return {0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00};
}

// Types of every module here: 0: () -> i32; 1: () -> ().
const Bytes kTypes = {0x02, 0x60, 0x00, 0x01, 0x7F, 0x60, 0x00, 0x00};
// import "env" "h" (func (type 1))
#define IMPORT_H 0x03, 0x65, 0x6E, 0x76, 0x01, 0x68, 0x00, 0x01
// import "env" "t" (table 1 funcref)
#define IMPORT_T 0x03, 0x65, 0x6E, 0x76, 0x01, 0x74, 0x01, 0x70, 0x00, 0x01

/// Defines a table of one funcref and exports it as "t"; "call0" calls element 0. Imports "h".
Bytes ownerModule()
{
    Bytes m = header();
    section(m, 1, kTypes);
    section(m, 2, {0x01, IMPORT_H});
    section(m, 3, {0x01, 0x00});
    section(m, 4, {0x01, 0x70, 0x00, 0x01});
    section(m, 7, {0x02, 0x01, 0x74, 0x01, 0x00, 0x05, 0x63, 0x61, 0x6C, 0x6C, 0x30, 0x00, 0x01});
    section(m, 10, {0x01, 0x07, 0x00, 0x41, 0x00, 0x11, 0x00, 0x00, 0x0B});
    return m;
}

/// Imports "h" and the table "t", and puts its function 1 in element 0. That function returns 42, or (`clears`) takes
/// itself out of the table and returns 7. "call0" calls element 0.
Bytes userModule(bool clears)
{
    Bytes m = header();
    section(m, 1, kTypes);
    section(m, 2, {0x02, IMPORT_H, IMPORT_T});
    section(m, 3, {0x02, 0x00, 0x00});
    section(m, 7, {0x02, 0x01, 0x66, 0x00, 0x01, 0x05, 0x63, 0x61, 0x6C, 0x6C, 0x30, 0x00, 0x02});
    section(m, 9, {0x01, 0x00, 0x41, 0x00, 0x0B, 0x01, 0x01});
    Bytes code = {0x02};
    const Bytes plain = {0x04, 0x00, 0x41, 0x2A, 0x0B};
    const Bytes self = {0x0A, 0x00, 0x41, 0x00, 0xD0, 0x70, 0x26, 0x00, 0x41, 0x07, 0x0B};
    const Bytes& f = clears ? self : plain;
    code.insert(code.end(), f.begin(), f.end());
    const Bytes call0 = {0x07, 0x00, 0x41, 0x00, 0x11, 0x00, 0x00, 0x0B};
    code.insert(code.end(), call0.begin(), call0.end());
    section(m, 10, code);
    return m;
}

/// A table of two externrefs "t", a global "g" that holds one, "set" (i32, externref), "setg" (externref), "fill"
/// (externref): both elements, "copy": element 0 to element 1.
Bytes externModule()
{
    Bytes m = header();
    section(m, 1, {0x03, 0x60, 0x02, 0x7F, 0x6F, 0x00, 0x60, 0x01, 0x6F, 0x00, 0x60, 0x00, 0x00});
    section(m, 3, {0x04, 0x00, 0x01, 0x01, 0x02});
    section(m, 4, {0x01, 0x6F, 0x00, 0x02});
    section(m, 6, {0x01, 0x6F, 0x01, 0xD0, 0x6F, 0x0B});
    section(m, 7, {0x06, 0x01, 0x74, 0x01, 0x00, 0x01, 0x67, 0x03, 0x00, 0x03, 0x73, 0x65, 0x74, 0x00, 0x00,
                   0x04, 0x73, 0x65, 0x74, 0x67, 0x00, 0x01, 0x04, 0x66, 0x69, 0x6C, 0x6C, 0x00, 0x02,
                   0x04, 0x63, 0x6F, 0x70, 0x79, 0x00, 0x03});
    section(m, 10, {0x04,
                    0x08, 0x00, 0x20, 0x00, 0x20, 0x01, 0x26, 0x00, 0x0B,
                    0x06, 0x00, 0x20, 0x00, 0x24, 0x00, 0x0B,
                    0x0B, 0x00, 0x41, 0x00, 0x20, 0x00, 0x41, 0x02, 0xFC, 0x11, 0x00, 0x0B,
                    0x0C, 0x00, 0x41, 0x01, 0x41, 0x00, 0x41, 0x01, 0xFC, 0x0E, 0x00, 0x00, 0x0B});
    return m;
}

/// A host function that does nothing; `alive` counts the ones that exist.
std::shared_ptr<wasm::Function> hostFunction(const std::shared_ptr<int>& alive)
{
    struct Counted
    {
        std::shared_ptr<int> n;
        explicit Counted(std::shared_ptr<int> p) : n(std::move(p)) { ++*n; }
        Counted(const Counted& o) : n(o.n) { ++*n; }
        ~Counted() { --*n; }
    };
    Counted counted(alive);
    return wasm::Function::create(wasm::FuncType{}, [counted](wasm::Val*) {});
}

std::shared_ptr<wasm::Module> compile(const Bytes& b)
{
    return wasm::Module::compile(b.data(), b.size());
}

std::int32_t call(const std::shared_ptr<wasm::Instance>& i, const char* name)
{
    wasm::Val r;
    r.u64 = 0;
    i->exportedFunction(name)->call(nullptr, &r);
    return r.i32;
}

void cycles()
{
    const auto owner = compile(ownerModule());
    const auto user = compile(userModule(false));
    const auto clearing = compile(userModule(true));

    // An instance's table holds a function of the instance that imports the table.
    {
        auto alive = std::make_shared<int>(0);
        auto a = wasm::Instance::create(owner, {wasm::Extern(hostFunction(alive))});
        auto b = wasm::Instance::create(user, {wasm::Extern(hostFunction(alive)), a->exported("t")});
        CHECK(*alive == 2);
        CHECK(call(a, "call0") == 42);
        b.reset();
        CHECK(*alive == 2);  // the table keeps it
        CHECK(call(a, "call0") == 42);
        a.reset();
        CHECK(*alive == 0);
    }
    // The other way round: the handle to the importer is the last.
    {
        auto alive = std::make_shared<int>(0);
        auto a = wasm::Instance::create(owner, {wasm::Extern(hostFunction(alive))});
        auto b = wasm::Instance::create(user, {wasm::Extern(hostFunction(alive)), a->exported("t")});
        a.reset();
        CHECK(*alive == 2);
        CHECK(call(b, "call0") == 42);
        b.reset();
        CHECK(*alive == 0);
    }
    // A table of the host's and the instance that put its function there.
    {
        auto alive = std::make_shared<int>(0);
        wasm::TableType tt;
        tt.element = wasm::ValType::FuncRef;
        tt.limits.min = 1;
        auto t = wasm::Table::create(tt);
        auto b = wasm::Instance::create(user, {wasm::Extern(hostFunction(alive)), wasm::Extern(t)});
        b.reset();
        CHECK(*alive == 1);
        auto f = wasm::Function::fromRef(t->get(0).ref);
        wasm::Val r;
        f->call(nullptr, &r);
        CHECK(r.i32 == 42);
        t.reset();
        CHECK(*alive == 1);  // the function's handle keeps the instance, and the instance the table
        f.reset();
        CHECK(*alive == 0);
    }
    // The table lets go of an instance when its last function leaves it: many instances, one after another, in one slot.
    {
        auto alive = std::make_shared<int>(0);
        wasm::TableType tt;
        tt.element = wasm::ValType::FuncRef;
        tt.limits.min = 1;
        auto t = wasm::Table::create(tt);
        int most = 0;
        for (int i = 0; i < 2000; ++i) {
            wasm::Instance::create(user, {wasm::Extern(hostFunction(alive)), wasm::Extern(t)});
            most = std::max(most, *alive);
        }
        CHECK(most <= 2);
        CHECK(*alive == 1);
        t->set(0, wasm::Val::fromRef(nullptr));
        CHECK(*alive == 0);
    }
    // A function that takes its own instance out of the one table that held it runs to its end; the instance goes at
    // the next call into WebAssembly.
    {
        auto alive = std::make_shared<int>(0);
        auto a = wasm::Instance::create(owner, {wasm::Extern(hostFunction(alive))});
        wasm::Instance::create(clearing, {wasm::Extern(hostFunction(alive)), a->exported("t")});
        CHECK(*alive == 2);
        CHECK(call(a, "call0") == 7);
        bool trapped = false;
        try {
            call(a, "call0");
        } catch (const wasm::Error& e) {
            trapped = e.kind() == wasm::Error::Kind::Trap;
        }
        CHECK(trapped);
        CHECK(*alive == 1);
        a.reset();
        CHECK(*alive == 0);
    }
    // An instance that could not be linked leaves nothing.
    {
        auto alive = std::make_shared<int>(0);
        bool failed = false;
        try {
            wasm::Instance::create(user, {wasm::Extern(hostFunction(alive))});
        } catch (const wasm::Error&) {
            failed = true;
        }
        CHECK(failed);
        CHECK(*alive == 0);
    }
    // A global of the host's that holds a function keeps its instance.
    {
        auto alive = std::make_shared<int>(0);
        auto a = wasm::Instance::create(owner, {wasm::Extern(hostFunction(alive))});
        wasm::GlobalType gt;
        gt.type = wasm::ValType::FuncRef;
        gt.isMutable = true;
        auto g = wasm::Global::create(gt, wasm::Val::fromRef(a->exportedFunction("call0")->ref()));
        a.reset();
        CHECK(*alive == 1);
        g->set(wasm::Val::fromRef(nullptr));
        CHECK(*alive == 0);
    }
}

std::map<void*, long> gHeld;
std::map<std::pair<void*, const void*>, long> gHeldBy;
std::set<const void*> gEnded;
const void* gLastHolder = nullptr;
long gAfterGone = 0;
bool gHolderWrong = false;
void externRefs()
{
    wasm::ExternRefHooks hooks;
    // (Each count is the holder's too: a release names the key the retain named, and one that comes because the
    // holder ended comes after the holder's `gone`.)
    hooks.retain = [](void* ref, std::size_t n, const void* holder) {
        gHeld[ref] += long(n);
        gHeldBy[{ref, holder}] += long(n);
        gLastHolder = holder;
    };
    hooks.release = [](void* ref, std::size_t n, const void* holder) {
        gHeld[ref] -= long(n);
        gHeldBy[{ref, holder}] -= long(n);
        if (gHeldBy[{ref, holder}] < 0)
            gHolderWrong = true;
        if (gEnded.count(holder))
            ++gAfterGone;
    };
    wasm::setExternRefHooks(hooks);
    wasm::LifeHooks life;
    life.gone = [](const void* key) { gEnded.insert(key); };
    wasm::setLifeHooks(life);
    int x = 0, y = 0;
    void* const px = &x;
    void* const py = &y;
    {
        auto inst = wasm::Instance::create(compile(externModule()), {});
        wasm::Val args[2];
        args[0] = wasm::Val::fromI32(0);
        args[1] = wasm::Val::fromRef(px);
        inst->exportedFunction("set")->call(args, nullptr);
        CHECK(gHeld[px] == 1);
        args[0] = wasm::Val::fromRef(py);
        inst->exportedFunction("setg")->call(args, nullptr);
        CHECK(gHeld[py] == 1);
        inst->exportedFunction("copy")->call(nullptr, nullptr);
        CHECK(gHeld[px] == 2);
        args[0] = wasm::Val::fromRef(py);
        inst->exportedFunction("fill")->call(args, nullptr);
        CHECK(gHeld[px] == 0);
        CHECK(gHeld[py] == 3);
        auto t = inst->exported("t").table;
        CHECK(gLastHolder == inst->lifeKey());  // (what an instance defines is held in the instance's name)
        CHECK(t->lifeKey() == inst->lifeKey());
        t->set(1, wasm::Val::fromRef(px));
        CHECK(gLastHolder == t->lifeKey());
        CHECK(gHeld[px] == 1);
        CHECK(gHeld[py] == 2);
        CHECK(t->grow(3, wasm::Val::fromRef(px)) == 2);
        CHECK(gHeld[px] == 4);
        auto g = inst->exported("g").global;
        g->set(wasm::Val::fromRef(nullptr));
        CHECK(gHeld[py] == 1);
        g->set(wasm::Val::fromRef(px));
        CHECK(gHeld[px] == 5);
        CHECK(gAfterGone == 0);
    }
    CHECK(gHeld[px] == 0);
    CHECK(gHeld[py] == 0);
    CHECK(gAfterGone == 6);  // (the five of the table and the global's one)
    gEnded.clear();
    {
        wasm::TableType tt;
        tt.element = wasm::ValType::ExternRef;
        tt.limits.min = 4;
        auto t = wasm::Table::create(tt, wasm::Val::fromRef(px));
        CHECK(gHeld[px] == 4);
        wasm::GlobalType gt;
        gt.type = wasm::ValType::ExternRef;
        auto g = wasm::Global::create(gt, wasm::Val::fromRef(py));
        CHECK(gHeld[py] == 1);
        CHECK(gHeldBy[std::make_pair(px, t->lifeKey())] == 4);
        CHECK(gHeldBy[std::make_pair(py, g->lifeKey())] == 1);
    }
    CHECK(gHeld[px] == 0);
    CHECK(gHeld[py] == 0);
    CHECK(gAfterGone == 11);
    CHECK(!gHolderWrong);
    for (const auto& held : gHeldBy)
        CHECK(held.second == 0);
    wasm::setExternRefHooks(wasm::ExternRefHooks{});
    wasm::setLifeHooks(wasm::LifeHooks{});
}

/// More memories at one time than one block of the table of ranges holds, each of them still a memory whose end traps.
void ranges()
{
    wasm::MemoryType mt;
    mt.limits.min = 0;
    std::vector<std::shared_ptr<wasm::Memory>> memories;
    bool ok = true;
    try {
        for (int i = 0; i < 5000; ++i)
            memories.push_back(wasm::Memory::create(mt));
    } catch (const wasm::Error&) {
        ok = false;  // (no address space for so many on this machine: nothing to see)
    }
    if (!ok)
        std::printf("note: %zu memories at one time\n", memories.size());
    CHECK(memories.size() > 4096 || !ok);
    memories.clear();
    for (int round = 0; round < 3; ++round) {
        for (int i = 0; i < 1500; ++i)
            memories.push_back(wasm::Memory::create(mt));
        memories.clear();
    }
}

// What the host hears of who refers to whom (`LifeHooks`).
std::map<std::pair<const void*, const void*>, int> gEdges;
std::vector<const void*> gGone;
int gDrops = 0;

/// Which functions stay inside (`Function::staysInside`), and `callInside` of each: its result or its trap, once.
void staysInside()
{
    Bytes m = header();
    section(m, 1, kTypes);
    section(m, 2, {0x01, IMPORT_H});
    section(m, 3, {0x08, 0, 0, 0, 0, 0, 0, 0, 0});
    section(m, 4, {0x01, 0x70, 0x00, 0x01});
    section(m, 5, {0x01, 0x00, 0x01});
    section(m, 7, {0x08, 1, 'a', 0, 1, 1, 'b', 0, 2, 1, 'c', 0, 3, 1, 'd', 0, 4, 1, 'e', 0, 5, 1, 'f', 0, 6, 1, 'g', 0, 7, 1, 'h', 0, 8});
    section(m, 10, {0x08, 0x04, 0x00, 0x41, 0x2A, 0x0B,               // a: 42
                    0x06, 0x00, 0x10, 0x00, 0x41, 0x01, 0x0B,         // b: the host function, then 1
                    0x04, 0x00, 0x10, 0x02, 0x0B,                     // c: b
                    0x07, 0x00, 0x10, 0x01, 0x10, 0x01, 0x6A, 0x0B,   // d: a + a
                    0x07, 0x00, 0x41, 0x00, 0x11, 0x00, 0x00, 0x0B,   // e: element 0 of the table
                    0x06, 0x00, 0x41, 0x01, 0x40, 0x00, 0x0B,         // f: grows the memory
                    0x04, 0x00, 0x10, 0x07, 0x0B,                     // g: itself, without an end
                    0x07, 0x00, 0x41, 0x01, 0x41, 0x00, 0x6D, 0x0B}); // h: 1 / 0
    auto alive = std::make_shared<int>(0);
    auto h = hostFunction(alive);
    auto i = wasm::Instance::create(compile(m), {wasm::Extern(h)});
    CHECK(!h->staysInside());
    const auto stays = [&](const char* name) { return i->exportedFunction(name)->staysInside(); };
    const bool native = std::strcmp(wasm::backendName(), "interpreter") != 0;  // (the interpreter has no such call)
    for (const char* name : {"a", "d", "g", "h"})
        CHECK(stays(name) == native);
    CHECK(!stays("b") && !stays("c") && !stays("e") && !stays("f"));
    const auto call = [&](const char* name) -> std::string {
        wasm::Val slot{};
        std::exception_ptr error;
        if (wasm::Function::callInside(i->exportedFunction(name)->ref(), &slot, error))
            return std::to_string(slot.i32);
        try {
            std::rethrow_exception(error);
        } catch (const wasm::Error& e) {
            return e.what();
        }
    };
    for (int round = 0; round < 3; ++round) {
        CHECK(call("a") == "42");
        CHECK(call("d") == "84");
        CHECK(call("h") == wasm::toString(wasm::Trap::IntegerDivideByZero));
        CHECK(call("g") == wasm::toString(wasm::Trap::StackExhausted));
    }
}

void lifeHooks()
{
    wasm::LifeHooks hooks;
    hooks.hold = [](const void* from, const void* to) { ++gEdges[{from, to}]; };
    hooks.drop = [](const void* from, const void* to) {
        ++gDrops;
        if (--gEdges[{from, to}] == 0)
            gEdges.erase({from, to});
    };
    hooks.gone = [](const void* key) { gGone.push_back(key); };
    wasm::setLifeHooks(hooks);
    const auto wentAway = [](const void* key) {
        int n = 0;
        for (const void* k : gGone)
            n += k == key;
        return n;
    };
    {
        auto alive = std::make_shared<int>(0);
        wasm::TableType tt;
        tt.element = wasm::ValType::FuncRef;
        tt.limits.min = 2;
        auto t = wasm::Table::create(tt);
        auto h = hostFunction(alive);
        const void* const tk = t->lifeKey();
        const void* const hk = h->lifeKey();
        CHECK(tk != hk);
        auto b = wasm::Instance::create(compile(userModule(false)), {wasm::Extern(h), wasm::Extern(t)});
        const void* const bk = b->lifeKey();
        // The instance refers to what it imports, and the table to the instance whose function it holds.
        CHECK(gEdges.size() == 3);
        CHECK((gEdges[{bk, hk}] == 1));
        CHECK((gEdges[{bk, tk}] == 1));
        CHECK((gEdges[{tk, bk}] == 1));
        CHECK(b->exportedFunction("f")->lifeKey() == bk);
        CHECK(wasm::Function::fromRef(t->get(0).ref)->lifeKey() == bk);
        // A second place for the same function is no second reference, and the first place left is no end of it.
        t->set(1, t->get(0));
        CHECK((gEdges[{tk, bk}] == 1));
        t->set(0, wasm::Val::fromRef(nullptr));
        CHECK(gDrops == 0);
        t->set(1, wasm::Val::fromRef(nullptr));
        CHECK(gDrops == 1);
        CHECK(gEdges.size() == 2);
        // The host function in the table: the table refers to it.
        t->set(0, wasm::Val::fromRef(h->ref()));
        CHECK((gEdges[{tk, hk}] == 1));
        h.reset();
        b.reset();
        CHECK(wentAway(bk) == 1);
        CHECK(wentAway(hk) == 0);  // the table has it
        CHECK(*alive == 1);
        t.reset();
        CHECK(wentAway(tk) == 1);
        CHECK(wentAway(hk) == 1);
        CHECK(*alive == 0);
        CHECK(gGone.size() == 3);
    }
    // An instance that could not be made is gone too, and a memory is never spoken of.
    {
        gEdges.clear();
        gGone.clear();
        auto alive = std::make_shared<int>(0);
        auto a = wasm::Instance::create(compile(ownerModule()), {wasm::Extern(hostFunction(alive))});
        const void* const ak = a->lifeKey();
        CHECK(a->exported("t").table->lifeKey() == ak);
        CHECK(gEdges.size() == 1);
        bool failed = false;
        try {
            wasm::Instance::create(compile(userModule(false)), {wasm::Extern(hostFunction(alive))});
        } catch (const wasm::Error&) {
            failed = true;
        }
        CHECK(failed);
        a.reset();
        CHECK(*alive == 0);
        CHECK(wentAway(ak) == 1);
    }
    wasm::setLifeHooks(wasm::LifeHooks());
}

}  // namespace

int main(int argc, char** argv)
{
    wasm::Config config;
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--interpreter"))
            config.backend = wasm::Config::Backend::Interpreter;
    wasm::configure(config);
    cycles();
    externRefs();
    ranges();
    staysInside();
    lifeHooks();
    if (gFailed) {
        std::printf("%d failed\n", gFailed);
        return 1;
    }
    std::printf("lifetimes: ok (%s)\n", wasm::backendName());
    return 0;
}
