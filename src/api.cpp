// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// The public classes on the runtime's structures.
#include <algorithm>
#include <stdexcept>

#include "runtime.hpp"

namespace wasm {

namespace detail {

ModuleData::~ModuleData()
{
    delete code;
}

Config gConfig;
namespace {
bool gFrozen = false;
}  // namespace

int gNativeCode = 0;
bool nativeCodeSlow() noexcept
{
    static const bool on = [] {
        gFrozen = true;
        return gConfig.backend != Config::Backend::Interpreter && jitAvailable();
    }();
    gNativeCode = on ? 1 : -1;
    return on;
}

bool guardedMemory() noexcept
{
    static const bool on = nativeCode() && gConfig.bounds != Config::Bounds::Explicit && sizeof(void*) == 8 &&
                           installFaultHandler([](int trap) { jitRaise(trap); });
    return on;
}

struct Access
{
    static std::shared_ptr<Module> newModule() { return std::shared_ptr<Module>(new Module()); }
    static std::unique_ptr<ModuleData>& data(Module& m) { return m.data_; }

    static std::shared_ptr<Memory> memory(MemoryData* data, std::shared_ptr<void> owner)
    {
        std::shared_ptr<Memory> m(new Memory());
        m->data_ = data;
        m->owner_ = std::move(owner);
        return m;
    }
    static std::shared_ptr<Table> table(TableData* data, std::shared_ptr<void> owner)
    {
        std::shared_ptr<Table> t(new Table());
        t->data_ = data;
        t->owner_ = std::move(owner);
        return t;
    }
    static std::shared_ptr<Global> global(GlobalData* data, std::shared_ptr<void> owner)
    {
        std::shared_ptr<Global> g(new Global());
        g->data_ = data;
        g->owner_ = std::move(owner);
        return g;
    }
    static std::shared_ptr<Function> function(FuncRef* ref)
    {
        if (!ref)
            return nullptr;
        std::shared_ptr<Function> f(new Function());
        f->ref_ = ref;
        f->owner_ = nodeToken(ref->instance->node);
        return f;
    }
    static std::shared_ptr<Instance> instance(std::shared_ptr<Module> module)
    {
        std::unique_ptr<Instance> made(new Instance());
        made->module_ = std::move(module);
        const ModuleData& m = *made->module_->data();
        made->data_ = InstanceData::create(m.globals.size() - m.numImportedGlobals);
        LifeNode& node = made->data_->node;
        node.kind = LifeNode::Kind::Instance;
        node.object = made.release();  // (the token's from here: it ends the instance if it cannot be made)
        return std::static_pointer_cast<Instance>(nodeToken(node));
    }
};

static LifeNode& nodeOf(MemoryData* m) { return m->owner ? m->owner->node : m->node; }
static LifeNode& nodeOf(TableData* t) { return t->owner ? t->owner->node : t->node; }
static LifeNode& nodeOf(GlobalData* g) { return g->owner ? g->owner->node : g->node; }

}  // namespace detail

using detail::Access;

const char* version() noexcept { return WASM_VERSION; }
const Config& config() noexcept { return detail::gConfig; }
void configure(const Config& c)
{
    if (detail::gFrozen)
        throw std::logic_error("wasm::configure after a module was compiled");
    detail::gConfig = c;
}
void setExternRefHooks(const ExternRefHooks& hooks) noexcept { detail::gExternHooks = hooks; }
void setLifeHooks(const LifeHooks& hooks) noexcept { detail::gLifeHooks = hooks; }
const void* Table::lifeKey() const noexcept { return &detail::nodeOf(data_); }
const void* Global::lifeKey() const noexcept { return &detail::nodeOf(data_); }
const void* Function::lifeKey() const noexcept { return &ref_->instance->node; }
const void* Instance::lifeKey() const noexcept { return &data_->node; }
const char* backendName() noexcept
{
#if defined(__x86_64__) || defined(_M_X64)
    return detail::nativeCode() ? "x86-64" : "interpreter";
#else
    return detail::nativeCode() ? "arm64" : "interpreter";
#endif
}

// ----------------------------------------------------------------- module ---

Module::Module() = default;
Module::~Module() = default;

std::shared_ptr<Module> Module::compile(const void* bytes, std::size_t size)
{
    detail::gFrozen = true;
    auto module = Access::newModule();
    auto data = std::make_unique<detail::ModuleData>();
    const auto* p = static_cast<const std::uint8_t*>(bytes);
    data->bytes.assign(p, p + size);
    detail::decodeModule(*data);
    data->code = new detail::CodeData();
    data->code->ifuncs.assign(data->bodies.size(), nullptr);
    if (detail::nativeCode()) {
        if (!detail::jitInitModule(*data, *data->code))
            throw Error(Error::Kind::Range, "out of memory for compiled code");
        if (config().eager)
            for (std::uint32_t i = 0; i < data->bodies.size(); ++i)
                detail::jitCompile(*data, i);
    }
    Access::data(*module) = std::move(data);
    return module;
}

bool Module::validate(const void* bytes, std::size_t size, std::string* message) noexcept
{
    try {
        detail::ModuleData data;
        const auto* p = static_cast<const std::uint8_t*>(bytes);
        data.bytes.assign(p, p + size);
        detail::decodeModule(data);
        return true;
    } catch (const std::exception& e) {
        if (message)
            *message = e.what();
        return false;
    }
}

const std::vector<ImportType>& Module::imports() const noexcept { return data_->importTypes; }
const std::vector<ExportType>& Module::exports() const noexcept { return data_->exportTypes; }

std::vector<std::string_view> Module::customSections(std::string_view name) const
{
    std::vector<std::string_view> out;
    for (const detail::CustomSection& c : data_->customs)
        if (c.name == name)
            out.emplace_back(reinterpret_cast<const char*>(data_->bytes.data()) + c.begin, c.end - c.begin);
    return out;
}

// ----------------------------------------------------------------- memory ---

Memory::Memory() = default;
Memory::~Memory() = default;

std::shared_ptr<Memory> Memory::create(const MemoryType& type)
{
    if (type.limits.min > 65536 || (type.limits.hasMax && (type.limits.max > 65536 || type.limits.max < type.limits.min)))
        throw Error(Error::Kind::Range, "bad memory limits");
    auto* data = new detail::MemoryData(type);
    data->node.kind = detail::LifeNode::Kind::Memory;
    data->node.object = data;
    return Access::memory(data, detail::nodeToken(data->node));
}
MemoryType Memory::type() const noexcept
{
    MemoryType t;
    t.limits.min = data_->pages;
    t.limits.hasMax = data_->hasMax;
    t.limits.max = data_->maxPages;
    return t;
}
std::uint8_t* Memory::data() const noexcept { return data_->base; }
std::size_t Memory::size() const noexcept { return data_->size; }
std::uint32_t Memory::pages() const noexcept { return data_->pages; }
std::int64_t Memory::grow(std::uint32_t delta) { return data_->grow(delta); }
void Memory::setGrowHandler(std::function<void()> handler) { data_->onGrow = std::move(handler); }

// ------------------------------------------------------------------ table ---

Table::Table() = default;
Table::~Table() = default;

std::shared_ptr<Table> Table::create(const TableType& type, Val init)
{
    if (type.limits.hasMax && type.limits.max < type.limits.min)
        throw Error(Error::Kind::Range, "bad table limits");
    auto* data = new detail::TableData(type);
    data->node.kind = detail::LifeNode::Kind::Table;
    data->node.object = data;
    std::shared_ptr<void> token = detail::nodeToken(data->node);
    if (init.ref) {
        data->hold(init.ref, data->size);
        std::fill(data->storage.begin(), data->storage.end(), init.ref);
    }
    return Access::table(data, std::move(token));
}
TableType Table::type() const noexcept
{
    TableType t;
    t.element = data_->type;
    t.limits.min = data_->size;
    t.limits.hasMax = data_->hasMax;
    t.limits.max = data_->max;
    return t;
}
std::uint32_t Table::size() const noexcept { return data_->size; }
Val Table::get(std::uint32_t index) const
{
    if (index >= data_->size)
        throw Error(Error::Kind::Range, "table index out of range");
    return Val::fromRef(data_->elems[index]);
}
void Table::set(std::uint32_t index, Val value)
{
    if (index >= data_->size)
        throw Error(Error::Kind::Range, "table index out of range");
    data_->set(index, value.ref);
}
std::int64_t Table::grow(std::uint32_t delta, Val init) { return data_->grow(delta, init.ref); }

// ----------------------------------------------------------------- global ---

Global::Global() = default;
Global::~Global() = default;

std::shared_ptr<Global> Global::create(const GlobalType& type, Val value)
{
    auto* data = new detail::GlobalData();
    data->type = type;
    data->cell = &data->own;
    data->node.kind = detail::LifeNode::Kind::Global;
    data->node.object = data;
    std::shared_ptr<void> token = detail::nodeToken(data->node);
    detail::globalAssign(*data, value);
    return Access::global(data, std::move(token));
}
GlobalType Global::type() const noexcept { return data_->type; }
Val Global::get() const noexcept { return *data_->cell; }
void Global::set(Val value)
{
    if (!data_->type.isMutable)
        throw std::logic_error("wasm::Global::set of an immutable global");
    detail::globalAssign(*data_, value);
}

// --------------------------------------------------------------- function ---

Function::Function() = default;
Function::~Function() = default;

std::shared_ptr<Function> Function::create(const FuncType& type, HostFunction fn)
{
    detail::InstanceData* host = detail::InstanceData::create(0);
    host->node.kind = detail::LifeNode::Kind::Host;
    host->node.object = host;
    const std::shared_ptr<void> token = detail::nodeToken(host->node);  // (it ends the function if what follows fails)
    host->hostFn = std::move(fn);
    host->hostType = type;
    host->hostRef.instance = host;
    host->hostRef.typeId = detail::internType(type);
    host->hostRef.type = &host->hostType;
    host->hostRef.host = &host->hostFn;
    if (detail::nativeCode()) {
        host->hostRef.entry = detail::jitHostEntry(type);
        if (!host->hostRef.entry)
            throw Error(Error::Kind::Range, "out of memory for compiled code");
    }
    return Access::function(&host->hostRef);
}
const FuncType& Function::type() const noexcept { return *ref_->type; }
std::uint32_t Function::index() const noexcept { return ref_->index; }
bool Function::staysInside() const
{
    if (ref_->host || !detail::nativeCode())
        return false;
    const detail::ModuleData& m = *ref_->instance->module;
    return detail::staysInside(m, ref_->index - m.numImportedFuncs);
}
bool Function::callInside(void* ref, Val* slots, std::exception_ptr& error) noexcept
{
    auto* f = static_cast<detail::FuncRef*>(ref);
    int failed = 0;
    if (!f->host && detail::nativeCode() && detail::jitInvokeInside(f, slots, failed) && !failed) [[likely]]
        return true;
    try {
        if (failed)
            throw Error(Error::Kind::Trap, toString(Trap(failed - 1)), Trap(failed - 1));
        fromRef(ref)->callInPlace(slots);
        return true;
    } catch (...) {
        error = std::current_exception();
        return false;
    }
}
void Function::callInPlace(Val* slots) const
{
    // Compiled code with no stop in invoke on the way.
    if (!ref_->host && detail::nativeCode())
        detail::jitInvoke(ref_, slots);
    else
        detail::invoke(ref_, slots);
}
void Function::call(const Val* args, Val* results) const
{
    const std::size_t np = ref_->type->params.size(), nr = ref_->type->results.size();
    Val small[16];
    std::vector<Val> large;
    Val* slots = small;
    if (std::max(np, nr) > 16) {
        large.resize(std::max(np, nr));
        slots = large.data();
    }
    std::copy(args, args + np, slots);
    detail::invoke(ref_, slots);
    std::copy(slots, slots + nr, results);
}
std::shared_ptr<Function> Function::fromRef(void* ref) { return Access::function(static_cast<detail::FuncRef*>(ref)); }

// --------------------------------------------------------------- instance ---

Instance::Instance() = default;
Instance::~Instance()
{
    detail::InstanceData::destroy(data_);
}

namespace {

std::string importName(const ImportType& t)
{
    return "import " + t.module + "." + t.name;
}

void checkLimits(const Limits& want, std::uint64_t size, bool hasMax, std::uint64_t max, const ImportType& t)
{
    if (size < want.min)
        detail::linkError(importName(t) + ": incompatible import type (too small)");
    if (want.hasMax && (!hasMax || max > want.max))
        detail::linkError(importName(t) + ": incompatible import type (maximum)");
}

}  // namespace

std::shared_ptr<Instance> Instance::create(std::shared_ptr<Module> module, const std::vector<Extern>& imports)
{
    const detail::ModuleData& m = *module->data();
    if (imports.size() != m.imports.size())
        detail::linkError("the module has " + std::to_string(m.imports.size()) + " imports, " + std::to_string(imports.size()) +
                          " were given");
    std::shared_ptr<Instance> instance = Access::instance(module);
    detail::InstanceData& d = *instance->data_;
    d.module = &m;
    d.importedGlobals.resize(m.numImportedGlobals);
    std::vector<detail::LifeNode*> deps;
    deps.reserve(imports.size());

    d.funcPtrs.resize(m.numFuncs());
    d.tablePtrs.resize(m.tables.size());
    d.globalCells.resize(m.globals.size());
    for (std::size_t i = 0; i < imports.size(); ++i) {
        const detail::ImportDecl& decl = m.imports[i];
        const ImportType& want = m.importTypes[i];
        const Extern& e = imports[i];
        if (e.kind != decl.kind)
            detail::linkError(importName(want) + ": a " + toString(decl.kind) + " is needed");
        switch (decl.kind) {
            case ExternKind::Function:
                if (!e.function)
                    detail::linkError(importName(want) + ": no function");
                if (e.function->type() != want.type.function)
                    detail::linkError(importName(want) + ": incompatible import type (signature)");
                d.funcPtrs[decl.index] = static_cast<detail::FuncRef*>(e.function->ref());
                deps.push_back(&d.funcPtrs[decl.index]->instance->node);
                break;
            case ExternKind::Table: {
                if (!e.table)
                    detail::linkError(importName(want) + ": no table");
                detail::TableData* t = e.table->data_ptr();
                if (t->type != want.type.table.element)
                    detail::linkError(importName(want) + ": incompatible import type (element)");
                checkLimits(want.type.table.limits, t->size, t->hasMax, t->max, want);
                d.tablePtrs[decl.index] = t;
                deps.push_back(&nodeOf(t));
                break;
            }
            case ExternKind::Memory: {
                if (!e.memory)
                    detail::linkError(importName(want) + ": no memory");
                detail::MemoryData* mem = e.memory->data_ptr();
                checkLimits(want.type.memory.limits, mem->pages, mem->hasMax, mem->maxPages, want);
                d.memory = mem;
                deps.push_back(&nodeOf(mem));
                break;
            }
            case ExternKind::Global: {
                if (!e.global)
                    detail::linkError(importName(want) + ": no global");
                detail::GlobalData* g = e.global->data_ptr();
                if (g->type.type != want.type.global.type || g->type.isMutable != want.type.global.isMutable)
                    detail::linkError(importName(want) + ": incompatible import type (global)");
                d.globalCells[decl.index] = g->cell;
                d.importedGlobals[decl.index] = g;
                deps.push_back(&nodeOf(g));
                break;
            }
        }
    }
    // The instance keeps what it imports (each node once).
    std::sort(deps.begin(), deps.end());
    deps.erase(std::unique(deps.begin(), deps.end()), deps.end());
    for (detail::LifeNode* to : deps)
        detail::nodeDep(d.node, *to);

    // The instance's own objects.
    d.ownFuncs.resize(m.bodies.size());
    for (std::uint32_t i = 0; i < m.bodies.size(); ++i) {
        detail::FuncRef& f = d.ownFuncs[i];
        f.instance = &d;
        f.index = m.numImportedFuncs + i;
        f.typeId = m.typeIds[m.funcTypes[f.index]];
        f.type = &m.funcType(f.index);
        if (detail::nativeCode())
            f.entry = m.code->stub(f.index - m.numImportedFuncs);
        d.funcPtrs[f.index] = &f;
    }
    d.funcs = d.funcPtrs.data();
    for (std::uint32_t i = m.numImportedTables; i < m.tables.size(); ++i) {
        d.ownTables.push_back(std::make_unique<detail::TableData>(m.tables[i]));
        d.ownTables.back()->owner = &d;
        d.tablePtrs[i] = d.ownTables.back().get();
    }
    d.tables = d.tablePtrs.data();
    d.table0 = d.tablePtrs.empty() ? nullptr : d.tablePtrs[0];
    if (!d.memory && !m.memories.empty()) {
        d.ownMemory = std::make_unique<detail::MemoryData>(m.memories[0]);
        d.ownMemory->owner = &d;
        d.memory = d.ownMemory.get();
    }
    if (d.memory) {
        d.memory->users.push_back(&d);
        d.memBase = d.memory->base;
        d.memSize = d.memory->size;
    }
    d.ownGlobals.resize(m.globals.size() - m.numImportedGlobals);
    d.globalPtrs = d.globalCells.data();
    for (std::uint32_t i = m.numImportedGlobals; i < m.globals.size(); ++i) {
        detail::GlobalData& g = d.ownGlobals[i - m.numImportedGlobals];
        g.type = m.globals[i].type;
        g.owner = &d;
        g.cell = d.ownCells() + (i - m.numImportedGlobals);
        d.globalCells[i] = g.cell;
        detail::globalAssign(g, detail::evalConst(d, m.globals[i].init));
    }
    d.droppedElems.assign(m.elems.size(), false);
    d.droppedDatas.assign(m.datas.size(), false);

    // The active segments, in order; each is an init and a drop.
    for (std::uint32_t i = 0; i < m.elems.size(); ++i) {
        const detail::ElemSegment& s = m.elems[i];
        if (s.mode == detail::ElemSegment::Active) {
            const std::uint32_t at = detail::evalConst(d, s.offset).u32;
            detail::rtTableInit(&d, i, s.table, at, 0, s.count());
        }
        if (s.mode != detail::ElemSegment::Passive)
            d.droppedElems[i] = true;
    }
    for (std::uint32_t i = 0; i < m.datas.size(); ++i) {
        const detail::DataSegment& s = m.datas[i];
        if (!s.active)
            continue;
        const std::uint32_t at = detail::evalConst(d, s.offset).u32;
        detail::rtMemoryInit(&d, i, at, 0, s.size);
        d.droppedDatas[i] = true;
    }
    if (m.start != 0xFFFFFFFFu) {
        Val none[1];
        detail::invoke(d.funcs[m.start], none);
    }
    return instance;
}

Extern Instance::exported(std::string_view name)
{
    const detail::ModuleData& m = *module_->data();
    for (const detail::ExportDecl& e : m.exports) {
        if (e.name != name)
            continue;
        switch (e.kind) {
            case ExternKind::Function: return Extern(Access::function(data_->funcs[e.index]));
            case ExternKind::Table: {
                detail::TableData* t = data_->tables[e.index];
                return Extern(Access::table(t, detail::nodeToken(nodeOf(t))));
            }
            case ExternKind::Memory: return Extern(Access::memory(data_->memory, detail::nodeToken(nodeOf(data_->memory))));
            case ExternKind::Global: {
                detail::GlobalData* g = e.index < m.numImportedGlobals ? data_->importedGlobals[e.index]
                                                                      : &data_->ownGlobals[e.index - m.numImportedGlobals];
                return Extern(Access::global(g, detail::nodeToken(nodeOf(g))));
            }
        }
    }
    return Extern();
}

std::shared_ptr<Function> Instance::exportedFunction(std::string_view name)
{
    Extern e = exported(name);
    return e.kind == ExternKind::Function ? e.function : nullptr;
}

std::shared_ptr<Memory> Instance::exportedMemory(std::string_view name)
{
    Extern e = exported(name);
    return e.kind == ExternKind::Memory ? e.memory : nullptr;
}

}  // namespace wasm
