// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// The natives of the JavaScript API of WebAssembly, on libscript. src/js/webassembly.js makes the WebAssembly object
// from these (makeWebAssembly, below). A module, a memory, a table, a
// global and a function are native objects (handles); `key(handle)` is a number that is the same for the same thing.
// The JavaScript object that stands for a function, memory, table or global is found again from any of its handles
// while that object lives (`find`), and nothing here keeps it alive: its entry goes in the object's finalizer.
//   init(CompileError, LinkError, RuntimeError, memoryGrew): the error classes, and a function that is called with
//     the WebAssembly.Memory object of a memory that grew
//   adopt(handle, object): `object` stands for the handle's function, memory, table or global from now on (not for a
//     host function: `callable` adopts what it makes); find(handle) -> that object, or undefined; handle(object) -> the
//     handle of an object that stands for one, or undefined
//   validate(bytes) -> bool, compile(bytes) -> module
//   moduleImports(module) -> [module, name, kind, ...], moduleExports(module) -> [name, kind, ...]
//   customSections(module, name) -> [ArrayBuffer]
//   instantiate(module, imports) -> [name, kind, handle, ...]: `imports` has a value for each import, in order: a
//     handle, a JavaScript function, or the value of a global
//   callable(function) -> a JavaScript function; funcrefs(function) -> whether its type has a funcref (those cross as
//     handles); isFunction(value) -> whether it is a function handle
//   tableFuncs(table) -> whether it holds funcrefs
//   memoryNew(initial, maximum or -1), memoryBuffer(memory) -> ArrayBuffer, memoryPages(memory), memoryGrow(memory, pages)
//   tableNew(element, initial, maximum or -1, value), tableSize, tableGet, tableSet, tableGrow
//   globalNew(type, mutable, value), globalGet, globalSet, globalType(global) -> [type, mutable]
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <mutex>
#include <script/script.hpp>

#include "wasm/js.hpp"
#include "wasm/wasm.hpp"

namespace wasm::js {

// src/js/webassembly.js (cmake/embed.cmake).
extern const char kWebAssemblyScript[];
extern const std::size_t kWebAssemblyScriptSize;

namespace {

using script::CallInfo;
using script::ErrorCode;
using script::Value;
using wasm::Val;
using wasm::ValType;

/// The JavaScript object of each function, memory, table and global that has one (engine object -> its JavaScript object),
/// holding none of them: an entry goes when its object does, in a finalizer of that object (an Anchor's destructor). The
/// entry holds the object's handle, which holds the engine object, and nothing that holds the JavaScript object.
struct Identities
{
    struct Entry
    {
        const void* cell;
        script::Type type;
        const void* anchor;
        Value handle;
    };
    std::unordered_map<const void*, Entry> map;           // engine object -> entry
    std::unordered_map<const void*, const void*> byCell;  // JavaScript object -> engine object
};

/// What takes an object's entry out of the table when the object goes. It holds the table, which may outlive the State.
struct Anchor
{
    std::shared_ptr<Identities> table;
    const void* key;
    static const char typeKey;
    Anchor(std::shared_ptr<Identities> t, const void* k) : table(std::move(t)), key(k) {}
    Anchor(const Anchor&) = delete;
    Anchor& operator=(const Anchor&) = delete;
    ~Anchor()
    {
        Value handle;  // let go of last, when the tables are as they should be (what it frees may come back here)
        const auto it = table->map.find(key);
        if (it != table->map.end() && it->second.anchor == this) {
            handle = std::move(it->second.handle);
            table->byCell.erase(it->second.cell);
            table->map.erase(it);
        }
    }
};
const char Anchor::typeKey = 0;

struct State
{
    script::Context& ctx;
    std::shared_ptr<Identities> ids = std::make_shared<Identities>();
    Value compileError, linkError, runtimeError, memoryGrew;
    Value bigInt, asUintN, toText;
    /// The JavaScript values that WebAssembly holds as externref: each has a cell here for as long as the runtime lives
    /// (nothing says when WebAssembly lets go of one), one cell for each object however often it goes in.
    std::deque<Value> externs;
    std::unordered_map<const void*, Value*> externCells;  // object -> its cell in `externs`
    explicit State(script::Context& c) : ctx(c) {}

    /// The cell that stands for `v` as an externref.
    Value* externCell(const Value& v)
    {
        const void* id = v.isUndefined() ? static_cast<const void*>(this) : v.identity();  // (one cell for undefined too)
        if (id) {
            const auto it = externCells.find(id);
            if (it != externCells.end())
                return it->second;
        }
        externs.push_back(v);
        Value* cell = &externs.back();
        if (id)
            externCells.emplace(id, cell);
        return cell;
    }
};

template <class T>
struct Box
{
    std::shared_ptr<T> p;
    static const char key;
};
template <class T>
const char Box<T>::key = 0;

template <class T>
Value wrap(State& st, std::shared_ptr<T> p)
{
    auto* box = new Box<T>{std::move(p)};
    return st.ctx.native(&Box<T>::key, box, [](void* o) { delete static_cast<Box<T>*>(o); });
}
template <class T>
std::shared_ptr<T> unwrap(const Value& v)
{
    if (!v.isObject())
        return nullptr;
    auto* box = static_cast<Box<T>*>(v.nativeHandle(&Box<T>::key));
    return box ? box->p : nullptr;
}
template <class T>
std::shared_ptr<T> need(CallInfo& ci, std::size_t i)
{
    std::shared_ptr<T> p = unwrap<T>(ci.arg(i));
    if (!p)
        ci.fail(ErrorCode::TypeError, "not a WebAssembly object of the kind this takes");
    return p;
}

/// The engine object a handle stands for: the same address for every handle of one function, memory, table or global.
const void* keyOf(const Value& v)
{
    if (auto f = unwrap<wasm::Function>(v))
        return f->ref();
    if (auto m = unwrap<wasm::Memory>(v))
        return m->data_ptr();
    if (auto t = unwrap<wasm::Table>(v))
        return t->data_ptr();
    if (auto g = unwrap<wasm::Global>(v))
        return g->data_ptr();
    return nullptr;
}

/// The JavaScript object of the engine object `key`, or undefined.
Value find(const State& st, const void* key)
{
    const auto it = st.ids->map.find(key);
    return it == st.ids->map.end() ? Value::undefined() : Value::fromIdentity(it->second.type, it->second.cell);
}

/// `object` stands for `key` (whose handle is `handle`) from now on, until `anchor` goes (which the object's own finalizer
/// must make happen).
void remember(State& st, const void* key, const Value& object, const Value& handle, const Anchor* anchor)
{
    Identities& ids = *st.ids;
    Value had;  // let go of last, as in ~Anchor
    const auto it = ids.map.find(key);
    if (it != ids.map.end()) {
        had = std::move(it->second.handle);
        ids.byCell.erase(it->second.cell);  // (its object is not found from the key any more: its anchor leaves it be)
    }
    ids.map.insert_or_assign(key, Identities::Entry{object.identity(), object.type(), anchor, handle});
    ids.byCell.insert_or_assign(object.identity(), key);
}

/// The handle of an object that stands for a function, memory, table or global, or undefined.
Value handleOf(const State& st, const Value& object)
{
    const Identities& ids = *st.ids;
    const auto at = ids.byCell.find(object.identity());
    if (at == ids.byCell.end())
        return Value::undefined();
    const auto it = ids.map.find(at->second);
    return it == ids.map.end() ? Value::undefined() : it->second.handle;
}

[[noreturn]] void raise(State& st, const Value& ctor, const std::string& message)
{
    const Value e = ctor.construct({st.ctx.str(message)});
    throw script::Exception(ErrorCode::Exception, message, e, std::string());
}

[[noreturn]] void rethrow(State& st, const wasm::Error& e)
{
    switch (e.kind()) {
        case wasm::Error::Kind::Compile: raise(st, st.compileError, e.what());
        case wasm::Error::Kind::Link: raise(st, st.linkError, e.what());
        case wasm::Error::Kind::Trap:
            if (e.trap() == wasm::Trap::StackExhausted)
                st.ctx.fail(ErrorCode::RangeError, "Maximum call stack size exceeded.");
            raise(st, st.runtimeError, e.what());
        default: st.ctx.fail(ErrorCode::RangeError, e.what());
    }
}

/// What libwasm makes holds memory the collector does not count (a memory's 8 GiB reservation, compiled code): when that
/// runs out, what the program let go of may only be waiting for a collection. One, and a second try.
template <class Make>
auto withRoom(State& st, Make&& make) -> decltype(make())
{
    try {
        return make();
    } catch (const wasm::Error& e) {
        if (e.kind() != wasm::Error::Kind::Range)
            rethrow(st, e);
    }
    st.ctx.collectGarbage();
    try {
        return make();
    } catch (const wasm::Error& e) {
        rethrow(st, e);
    }
}

std::int32_t toInt32(double d)
{
    if (d >= -2147483648.0 && d <= 2147483647.0)
        return std::int32_t(d);
    if (!std::isfinite(d))
        return 0;
    d = std::fmod(std::trunc(d), 4294967296.0);
    if (d < 0)
        d += 4294967296.0;
    return std::int32_t(std::uint32_t(d));
}

std::int32_t toInt32(const Value& v)
{
    return v.isInt() ? v.toInt() : toInt32(v.toDouble());
}

std::int64_t toInt64(State& st, const Value& v)
{
    Value big = v;
    if (!v.isBigInt()) {
        if (v.isNumber() || v.isNullish())
            st.ctx.fail(ErrorCode::TypeError, "Cannot convert " + v.toString() + " to a BigInt");
        big = st.bigInt.call(&v, 1);
    }
    const Value args[] = {Value(64.0), big};
    const Value low = st.asUintN.call(args, 2);
    return std::int64_t(std::strtoull(st.toText.call(&low, 1).toString().c_str(), nullptr, 10));
}

Val toWasm(State& st, ValType type, const Value& v)
{
    switch (type) {
        case ValType::I32: return Val::fromI32(toInt32(v));
        case ValType::I64: return Val::fromI64(toInt64(st, v));
        case ValType::F32: return Val::fromF32(float(v.toDouble()));
        case ValType::F64: return Val::fromF64(v.toDouble());
        case ValType::FuncRef: {
            if (v.isNull())
                return Val::fromRef(nullptr);
            const std::shared_ptr<wasm::Function> f = unwrap<wasm::Function>(v);
            if (!f)
                st.ctx.fail(ErrorCode::TypeError, "a funcref must be null or a function that WebAssembly exported");
            return Val::fromRef(f->ref());
        }
        default:
            if (v.isNull())
                return Val::fromRef(nullptr);
            return Val::fromRef(st.externCell(v));
    }
}

Value fromWasm(State& st, ValType type, Val v)
{
    switch (type) {
        case ValType::I32: return Value(v.i32);
        case ValType::I64: return st.ctx.bigInt64(v.i64);
        case ValType::F32: return Value(double(v.f32));
        case ValType::F64: return Value(v.f64);
        case ValType::FuncRef:
            if (!v.ref)
                return Value::null();
            return wrap(st, wasm::Function::fromRef(v.ref));
        default: return v.ref ? *static_cast<const Value*>(v.ref) : Value::null();
    }
}

ValType parseType(CallInfo& ci, const std::string& name)
{
    if (name == "i32")
        return ValType::I32;
    if (name == "i64")
        return ValType::I64;
    if (name == "f32")
        return ValType::F32;
    if (name == "f64")
        return ValType::F64;
    if (name == "anyfunc" || name == "funcref")
        return ValType::FuncRef;
    if (name == "externref")
        return ValType::ExternRef;
    ci.fail(ErrorCode::TypeError, "'" + name + "' is not a WebAssembly value type");
}

/// The value of a global or a table element that a constructor got no value for.
Val defaultValue(State& st, ValType type, const Value& v)
{
    if (v.isUndefined()) {
        Val zero;
        zero.u64 = 0;
        if (type == ValType::ExternRef) {
            zero.ref = st.externCell(v);
        }
        return zero;
    }
    return toWasm(st, type, v);
}

const char* kindName(wasm::ExternKind kind)
{
    switch (kind) {
        case wasm::ExternKind::Function: return "function";
        case wasm::ExternKind::Table: return "table";
        case wasm::ExternKind::Memory: return "memory";
        default: return "global";
    }
}

bool hasFuncRef(const wasm::FuncType& t)
{
    for (ValType v : t.params)
        if (v == ValType::FuncRef)
            return true;
    for (ValType v : t.results)
        if (v == ValType::FuncRef)
            return true;
    return false;
}

/// A call of a function whose parameters and result are numbers (i32, f32, f64): the engine hands the numbers over.
struct NumberCall
{
    std::shared_ptr<State> st;
    std::shared_ptr<wasm::Function> f;
    wasm::FuncType type;
    std::unique_ptr<Anchor> anchor;  // when the JavaScript function is the function's object (see `find`)
};

double numberCall(void* data, const double* args, std::size_t)
{
    const NumberCall& c = *static_cast<const NumberCall*>(data);
    Val slots[16];
    const std::size_t np = c.type.params.size();
    for (std::size_t i = 0; i < np; ++i) {
        switch (c.type.params[i]) {
            case ValType::I32: slots[i] = Val::fromI32(toInt32(args[i])); break;
            case ValType::F32: slots[i] = Val::fromF32(float(args[i])); break;
            default: slots[i] = Val::fromF64(args[i]);
        }
    }
    try {
        c.f->callInPlace(slots);
    } catch (const wasm::Error& e) {
        rethrow(*c.st, e);
    }
    if (c.type.results.empty())
        return 0;
    switch (c.type.results[0]) {
        case ValType::I32: return double(slots[0].i32);
        case ValType::F32: return double(slots[0].f32);
        default: return slots[0].f64;
    }
}

/// A JavaScript function that calls `f` (whose handle is `handle`). With `adopt`, it is the function's object (`find` gives
/// it) while it lives.
Value callable(const std::shared_ptr<State>& st, const std::shared_ptr<wasm::Function>& f, const Value& handle, const std::string& name,
               bool adopt)
{
    const wasm::FuncType type = f->type();
    const std::size_t np = type.params.size(), nr = type.results.size();
    const void* const key = f->ref();
    const auto isNumber = [](ValType t) { return t == ValType::I32 || t == ValType::F32 || t == ValType::F64; };
    if (np <= 16 && nr <= 1 && std::all_of(type.params.begin(), type.params.end(), isNumber) &&
        std::all_of(type.results.begin(), type.results.end(), isNumber)) {
        auto* call = new NumberCall{st, f, type, adopt ? std::make_unique<Anchor>(st->ids, key) : nullptr};
        Value fn;
        try {
            fn = st->ctx.numberFunction(name, &numberCall, call, int(np), nr == 1,
                                        [](void* data) { delete static_cast<NumberCall*>(data); });
        } catch (...) {
            delete call;
            throw;
        }
        if (adopt)
            remember(*st, key, fn, handle, call->anchor.get());
        return fn;
    }
    // The anchor goes with the function's state, the last copy of this closure.
    const std::shared_ptr<Anchor> anchor = adopt ? std::make_shared<Anchor>(st->ids, key) : nullptr;
    Value fn = st->ctx.function(name, [st, f, type, np, nr, anchor](CallInfo& ci) -> Value {
        Val small[16];
        std::vector<Val> large;
        Val* slots = small;
        if (std::max(np, nr) > 16) {
            large.resize(std::max(np, nr));
            slots = large.data();
        }
        const std::vector<Value>& args = ci.args();
        const std::size_t given = args.size();
        for (std::size_t i = 0; i < np; ++i)
            slots[i] = toWasm(*st, type.params[i], i < given ? args[i] : Value::undefined());
        try {
            f->callInPlace(slots);
        } catch (const wasm::Error& e) {
            rethrow(*st, e);
        }
        if (nr == 0)
            return Value::undefined();
        if (nr == 1)
            return fromWasm(*st, type.results[0], slots[0]);
        Value out = st->ctx.array(nr);
        for (std::size_t i = 0; i < nr; ++i)
            out.push(fromWasm(*st, type.results[i], slots[i]));
        return out;
    }, int(np));
    if (adopt)
        remember(*st, key, fn, handle, anchor.get());
    return fn;
}

/// A function of WebAssembly that calls the JavaScript function `fn`.
std::shared_ptr<wasm::Function> hostFunction(const std::shared_ptr<State>& st, const wasm::FuncType& type, const Value& fn)
{
    const std::size_t np = type.params.size(), nr = type.results.size();
    return wasm::Function::create(type, [st, fn, type, np, nr](Val* slots) {
        Value small[8];
        std::vector<Value> large;
        Value* args = small;
        if (np > 8) {
            large.resize(np);
            args = large.data();
        }
        for (std::size_t i = 0; i < np; ++i)
            args[i] = fromWasm(*st, type.params[i], slots[i]);
        const Value result = fn.call(args, np);
        if (nr == 1) {
            slots[0] = toWasm(*st, type.results[0], result);
        } else if (nr > 1) {
            for (std::size_t i = 0; i < nr; ++i)
                slots[i] = toWasm(*st, type.results[i], result.get(std::uint32_t(i)));
        }
    });
}

wasm::Limits limits(CallInfo& ci, std::size_t at, double most)
{
    wasm::Limits l;
    const double initial = ci.arg(at).toDouble(), maximum = ci.arg(at + 1).toDouble();
    if (!(initial >= 0 && initial <= most))
        ci.fail(ErrorCode::RangeError, "the initial size is out of range");
    l.min = std::uint64_t(initial);
    if (maximum >= 0) {
        if (maximum < initial || maximum > most)
            ci.fail(ErrorCode::RangeError, "the maximum size is out of range");
        l.max = std::uint64_t(maximum);
        l.hasMax = true;
    }
    return l;
}

}  // namespace

Value natives(script::Context& ctx)
{
    auto st = std::make_shared<State>(ctx);
    const Value bigInt = ctx.global().get("BigInt");
    st->bigInt = bigInt;
    st->asUintN = bigInt.get("asUintN");
    st->toText = ctx.global().get("String");
    Value w = ctx.object();
    const auto def = [&](const char* name, int arity, script::NativeFunction fn) { w.set(name, ctx.function(name, std::move(fn), arity)); };

    def("init", 3, [st](CallInfo& ci) -> Value {
        st->compileError = ci.arg(0);
        st->linkError = ci.arg(1);
        st->runtimeError = ci.arg(2);
        st->memoryGrew = ci.arg(3);
        return Value::undefined();
    });
    def("validate", 1, [](CallInfo& ci) -> Value {
        const Value::Bytes b = ci.arg(0).bytes();
        return Value(wasm::Module::validate(b.data, b.size));
    });
    def("compile", 1, [st](CallInfo& ci) -> Value {
        const Value::Bytes b = ci.arg(0).bytes();
        return wrap(*st, withRoom(*st, [&] { return wasm::Module::compile(b.data, b.size); }));
    });
    def("moduleImports", 1, [st](CallInfo& ci) -> Value {
        const auto m = need<wasm::Module>(ci, 0);
        Value out = st->ctx.array(m->imports().size() * 3);
        for (const wasm::ImportType& i : m->imports()) {
            out.push(st->ctx.str(i.module));
            out.push(st->ctx.str(i.name));
            out.push(st->ctx.str(kindName(i.type.kind)));
        }
        return out;
    });
    def("moduleExports", 1, [st](CallInfo& ci) -> Value {
        const auto m = need<wasm::Module>(ci, 0);
        Value out = st->ctx.array(m->exports().size() * 2);
        for (const wasm::ExportType& e : m->exports()) {
            out.push(st->ctx.str(e.name));
            out.push(st->ctx.str(kindName(e.type.kind)));
        }
        return out;
    });
    def("customSections", 2, [st](CallInfo& ci) -> Value {
        const auto m = need<wasm::Module>(ci, 0);
        Value out = st->ctx.array();
        for (std::string_view section : m->customSections(ci.arg(1).toString())) {
            Value buffer = st->ctx.newArrayBuffer(section.size());
            if (!section.empty())
                std::memcpy(buffer.bytes().data, section.data(), section.size());
            out.push(buffer);
        }
        return out;
    });
    def("instantiate", 2, [st](CallInfo& ci) -> Value {
        const auto m = need<wasm::Module>(ci, 0);
        const Value given = ci.arg(1);
        const std::vector<wasm::ImportType>& wants = m->imports();
        std::vector<wasm::Extern> imports;
        std::vector<Value> handles;  // what came in, to give the same handle back for an import that is exported again
        imports.reserve(wants.size());
        for (std::size_t i = 0; i < wants.size(); ++i) {
            const wasm::ImportType& want = wants[i];
            const Value v = given.get(std::uint32_t(i));
            const auto bad = [&](const char* what) {
                raise(*st, st->linkError, "import " + want.module + ":" + want.name + " must be " + what);
            };
            handles.push_back(v);
            switch (want.type.kind) {
                case wasm::ExternKind::Function:
                    if (auto f = unwrap<wasm::Function>(v)) {
                        imports.emplace_back(std::move(f));
                    } else if (v.isFunction()) {
                        imports.emplace_back(hostFunction(st, want.type.function, v));
                        handles.back() = Value::undefined();
                    } else {
                        bad("a function");
                    }
                    break;
                case wasm::ExternKind::Table:
                    if (auto t = unwrap<wasm::Table>(v))
                        imports.emplace_back(std::move(t));
                    else
                        bad("a WebAssembly.Table");
                    break;
                case wasm::ExternKind::Memory:
                    if (auto mem = unwrap<wasm::Memory>(v))
                        imports.emplace_back(std::move(mem));
                    else
                        bad("a WebAssembly.Memory");
                    break;
                default:
                    if (auto g = unwrap<wasm::Global>(v)) {
                        imports.emplace_back(std::move(g));
                    } else {
                        // A plain value for a global that cannot change.
                        const ValType type = want.type.global.type;
                        const bool fits = type == ValType::I64 ? v.isBigInt() : wasm::isRef(type) ? true : v.isNumber();
                        if (want.type.global.isMutable || !fits)
                            bad(type == ValType::I64 ? "a WebAssembly.Global or a BigInt" : "a WebAssembly.Global or a number");
                        imports.emplace_back(wasm::Global::create(want.type.global, toWasm(*st, type, v)));
                        handles.back() = Value::undefined();
                    }
            }
        }
        const std::shared_ptr<wasm::Instance> instance = withRoom(*st, [&] { return wasm::Instance::create(m, imports); });
        const auto same = [&](wasm::ExternKind kind, const void* key) -> Value {
            for (std::size_t i = 0; i < imports.size(); ++i) {
                const wasm::Extern& e = imports[i];
                if (e.kind != kind || handles[i].isUndefined())
                    continue;
                const void* have = kind == wasm::ExternKind::Function ? e.function->ref()
                                 : kind == wasm::ExternKind::Table ? static_cast<const void*>(e.table->data_ptr())
                                 : kind == wasm::ExternKind::Memory ? static_cast<const void*>(e.memory->data_ptr())
                                 : static_cast<const void*>(e.global->data_ptr());
                if (have == key)
                    return handles[i];
            }
            return Value::undefined();
        };
        Value out = st->ctx.array(m->exports().size() * 3);
        for (const wasm::ExportType& e : m->exports()) {
            wasm::Extern x = instance->exported(e.name);
            out.push(st->ctx.str(e.name));
            out.push(Value(std::int32_t(x.kind)));
            Value handle;
            switch (x.kind) {
                case wasm::ExternKind::Function:
                    handle = same(x.kind, x.function->ref());
                    out.push(handle.isUndefined() ? wrap(*st, x.function) : handle);
                    break;
                case wasm::ExternKind::Table:
                    handle = same(x.kind, x.table->data_ptr());
                    out.push(handle.isUndefined() ? wrap(*st, x.table) : handle);
                    break;
                case wasm::ExternKind::Memory:
                    handle = same(x.kind, x.memory->data_ptr());
                    out.push(handle.isUndefined() ? wrap(*st, x.memory) : handle);
                    break;
                default:
                    handle = same(x.kind, x.global->data_ptr());
                    out.push(handle.isUndefined() ? wrap(*st, x.global) : handle);
            }
        }
        return out;
    });
    def("key", 1, [](CallInfo& ci) -> Value {
        const void* key = keyOf(ci.arg(0));
        if (!key)
            ci.fail(ErrorCode::TypeError, "not a WebAssembly object");
        return Value(double(reinterpret_cast<std::uintptr_t>(key)));
    });
    def("adopt", 2, [st](CallInfo& ci) -> Value {
        const void* key = keyOf(ci.arg(0));
        const Value object = ci.arg(1);
        if (!key || !object.isObject())
            ci.fail(ErrorCode::TypeError, "adopt(handle, object)");
        auto* anchor = new Anchor(st->ids, key);
        try {
            st->ctx.attachNative(object, &Anchor::typeKey, anchor, [](void* a) { delete static_cast<Anchor*>(a); });
        } catch (...) {
            delete anchor;
            throw;
        }
        remember(*st, key, object, ci.arg(0), anchor);
        return Value::undefined();
    });
    def("handle", 1, [st](CallInfo& ci) -> Value {
        const Value v = ci.arg(0);
        return v.isObject() ? handleOf(*st, v) : Value::undefined();
    });
    def("find", 1, [st](CallInfo& ci) -> Value {
        const void* key = keyOf(ci.arg(0));
        return key ? find(*st, key) : Value::undefined();
    });
    def("callable", 2, [st](CallInfo& ci) -> Value {
        const auto f = need<wasm::Function>(ci, 0);
        return callable(st, f, ci.arg(0), std::to_string(f->index()), ci.arg(1).toBool());
    });
    def("isFunction", 1, [](CallInfo& ci) -> Value { return Value(unwrap<wasm::Function>(ci.arg(0)) != nullptr); });
    def("funcrefs", 1, [](CallInfo& ci) -> Value { return Value(hasFuncRef(need<wasm::Function>(ci, 0)->type())); });

    def("memoryNew", 2, [st](CallInfo& ci) -> Value {
        wasm::MemoryType type;
        type.limits = limits(ci, 0, 65536);
        return wrap(*st, withRoom(*st, [&] { return wasm::Memory::create(type); }));
    });
    def("memoryBuffer", 1, [st](CallInfo& ci) -> Value {
        const auto m = need<wasm::Memory>(ci, 0);
        // When the memory grows, JavaScript detaches the buffer its WebAssembly.Memory gave out. (The handler holds no
        // buffer and no memory. A buffer that outlives its memory's object keeps the length it had, over memory that
        // stays where it is.)
        const void* key = m->data_ptr();
        const std::weak_ptr<State> weak = st;
        m->setGrowHandler([weak, key] {
            const std::shared_ptr<State> state = weak.lock();
            if (!state)
                return;
            try {
                const Value memory = find(*state, key);
                if (memory.isObject())
                    state->memoryGrew.call(&memory, 1);
            } catch (...) {
            }
        });
        auto* keep = new std::shared_ptr<wasm::Memory>(m);
        try {
            return st->ctx.newArrayBuffer(m->data(), m->size(), [](void*, void* owner) { delete static_cast<std::shared_ptr<wasm::Memory>*>(owner); },
                                          keep);
        } catch (...) {
            delete keep;
            throw;
        }
    });
    def("memoryPages", 1, [](CallInfo& ci) -> Value { return Value(double(need<wasm::Memory>(ci, 0)->pages())); });
    def("memoryGrow", 2, [](CallInfo& ci) -> Value {
        const auto m = need<wasm::Memory>(ci, 0);
        const double delta = ci.arg(1).toDouble();
        const std::int64_t before = delta >= 0 && delta <= 65536 ? m->grow(std::uint32_t(delta)) : -1;
        if (before < 0)
            ci.fail(ErrorCode::RangeError, "WebAssembly.Memory.grow(): the memory cannot grow that far");
        return Value(double(before));
    });

    def("tableNew", 4, [st](CallInfo& ci) -> Value {
        wasm::TableType type;
        type.element = parseType(ci, ci.arg(0).toString());
        if (!wasm::isRef(type.element))
            ci.fail(ErrorCode::TypeError, "a table holds 'anyfunc' or 'externref'");
        type.limits = limits(ci, 1, 10000000);
        try {
            return wrap(*st, wasm::Table::create(type, defaultValue(*st, type.element, ci.arg(3))));
        } catch (const wasm::Error& e) {
            rethrow(*st, e);
        }
    });
    def("tableFuncs", 1, [](CallInfo& ci) -> Value { return Value(need<wasm::Table>(ci, 0)->type().element == ValType::FuncRef); });
    def("tableSize", 1, [](CallInfo& ci) -> Value { return Value(double(need<wasm::Table>(ci, 0)->size())); });
    def("tableGet", 2, [st](CallInfo& ci) -> Value {
        const auto t = need<wasm::Table>(ci, 0);
        const double index = ci.arg(1).toDouble();
        if (!(index >= 0 && index < t->size()))
            ci.fail(ErrorCode::RangeError, "WebAssembly.Table.get(): the index is out of range");
        return fromWasm(*st, t->type().element, t->get(std::uint32_t(index)));
    });
    def("tableSet", 3, [st](CallInfo& ci) -> Value {
        const auto t = need<wasm::Table>(ci, 0);
        const double index = ci.arg(1).toDouble();
        if (!(index >= 0 && index < t->size()))
            ci.fail(ErrorCode::RangeError, "WebAssembly.Table.set(): the index is out of range");
        t->set(std::uint32_t(index), defaultValue(*st, t->type().element, ci.arg(2)));
        return Value::undefined();
    });
    def("tableGrow", 3, [st](CallInfo& ci) -> Value {
        const auto t = need<wasm::Table>(ci, 0);
        const double delta = ci.arg(1).toDouble();
        const std::int64_t before =
            delta >= 0 && delta <= 4294967295.0 ? t->grow(std::uint32_t(delta), defaultValue(*st, t->type().element, ci.arg(2))) : -1;
        if (before < 0)
            ci.fail(ErrorCode::RangeError, "WebAssembly.Table.grow(): the table cannot grow that far");
        return Value(double(before));
    });

    def("globalNew", 3, [st](CallInfo& ci) -> Value {
        wasm::GlobalType type;
        type.type = parseType(ci, ci.arg(0).toString());
        type.isMutable = ci.arg(1).toBool();
        return wrap(*st, wasm::Global::create(type, defaultValue(*st, type.type, ci.arg(2))));
    });
    def("globalGet", 1, [st](CallInfo& ci) -> Value {
        const auto g = need<wasm::Global>(ci, 0);
        return fromWasm(*st, g->type().type, g->get());
    });
    def("globalSet", 2, [st](CallInfo& ci) -> Value {
        const auto g = need<wasm::Global>(ci, 0);
        if (!g->type().isMutable)
            ci.fail(ErrorCode::TypeError, "WebAssembly.Global.value: the global cannot change");
        g->set(toWasm(*st, g->type().type, ci.arg(1)));
        return Value::undefined();
    });
    def("globalType", 1, [st](CallInfo& ci) -> Value {
        const auto g = need<wasm::Global>(ci, 0);
        Value out = st->ctx.array(2);
        out.push(st->ctx.str(g->type().type == ValType::FuncRef ? "anyfunc" : wasm::toString(g->type().type)));
        out.push(Value(g->type().isMutable));
        return out;
    });
    return w;
}

std::string_view source() { return std::string_view(kWebAssemblyScript, kWebAssemblyScriptSize); }

Value makeWebAssembly(script::Context& ctx)
{
    // The script is compiled once in a process: the contexts after the first load its image, and read a function of
    // it at its first call.
    static std::mutex lock;
    static std::vector<std::uint8_t> image;
    static bool made = false;
    script::Assembly code;
    {
        std::lock_guard<std::mutex> hold(lock);
        if (made && !image.empty())
            code = ctx.loadImage(image.data(), image.size(), source(), "wasm:webassembly.js", true);
        if (!code) {
            code = ctx.compile(source(), "wasm:webassembly.js", script::Language::JavaScript);
            if (!made) {
                made = true;
                try {
                    image = code.serialize();
                } catch (const std::exception&) {
                    image.clear();
                }
            }
        }
    }
    return ctx.run(code).call({natives(ctx)});
}

}  // namespace wasm::js
