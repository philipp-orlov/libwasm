// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// libwasm -- a WebAssembly engine to embed: decode, validate, compile to native code (arm64; an interpreter runs on
// every other machine) and run.
//
//     auto module = wasm::Module::compile(bytes, size);
//     auto instance = wasm::Instance::create(module, imports);
//     wasm::Val args[2] = {wasm::Val::fromI32(2), wasm::Val::fromI32(3)}, result;
//     instance->exportedFunction("add")->call(args, &result);
//
// Objects are held by std::shared_ptr. An object that an instance defines (a memory, a table, a global, a function) keeps
// that instance alive while a handle to it exists. An instance keeps what it imports, and a table or a global keeps the
// instance of each function it holds, for as long as it holds it; instances that only keep each other go together when
// the last handle to any of them does.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace wasm {

namespace detail {
struct ModuleData;
struct InstanceData;
struct MemoryData;
struct TableData;
struct GlobalData;
struct FuncRef;
struct Access;
}  // namespace detail

// ---------------------------------------------------------------- types ---

/// A value type, with the number the binary format gives it.
enum class ValType : std::uint8_t
{
    I32 = 0x7F,
    I64 = 0x7E,
    F32 = 0x7D,
    F64 = 0x7C,
    V128 = 0x7B,
    FuncRef = 0x70,
    ExternRef = 0x6F,
};
const char* toString(ValType) noexcept;
inline bool isRef(ValType t) noexcept { return t == ValType::FuncRef || t == ValType::ExternRef; }

struct FuncType
{
    std::vector<ValType> params;
    std::vector<ValType> results;
    bool operator==(const FuncType& o) const noexcept { return params == o.params && results == o.results; }
    bool operator!=(const FuncType& o) const noexcept { return !(*this == o); }
};

/// The size of a table (elements) or a memory (pages of 64 KiB).
struct Limits
{
    std::uint64_t min = 0;
    std::uint64_t max = 0;  ///< read only when hasMax
    bool hasMax = false;
};
struct TableType
{
    ValType element = ValType::FuncRef;
    Limits limits;
};
struct MemoryType
{
    Limits limits;
};
struct GlobalType
{
    ValType type = ValType::I32;
    bool isMutable = false;
};

enum class ExternKind : std::uint8_t
{
    Function = 0,
    Table = 1,
    Memory = 2,
    Global = 3,
};
const char* toString(ExternKind) noexcept;

/// The type of an import or an export: the member that `kind` names is the one to read.
struct ExternType
{
    ExternKind kind = ExternKind::Function;
    FuncType function;
    TableType table;
    MemoryType memory;
    GlobalType global;
};
struct ImportType
{
    std::string module;
    std::string name;
    ExternType type;
};
struct ExportType
{
    std::string name;
    ExternType type;
};

constexpr std::size_t kPageSize = 65536;

// --------------------------------------------------------------- values ---

/// One value of any type but v128, as 8 bytes. An i32 and an f32 occupy the low half. A reference is null or a
/// pointer: for an externref whatever the host put in, for a funcref a function of this library (`Function::ref`).
union Val
{
    std::int32_t i32;
    std::uint32_t u32;
    std::int64_t i64;
    std::uint64_t u64;
    float f32;
    double f64;
    void* ref;

    static Val fromI32(std::int32_t v) noexcept { Val x; x.u64 = 0; x.i32 = v; return x; }
    static Val fromI64(std::int64_t v) noexcept { Val x; x.i64 = v; return x; }
    static Val fromF32(float v) noexcept { Val x; x.u64 = 0; x.f32 = v; return x; }
    static Val fromF64(double v) noexcept { Val x; x.f64 = v; return x; }
    static Val fromRef(void* v) noexcept { Val x; x.u64 = 0; x.ref = v; return x; }
};
static_assert(sizeof(Val) == 8, "a value is 8 bytes");

// --------------------------------------------------------------- errors ---

/// Why a running program stopped.
enum class Trap : std::uint8_t
{
    None = 0,
    Unreachable,
    MemoryOutOfBounds,
    TableOutOfBounds,
    UninitializedElement,   ///< call_indirect through a null element
    IndirectCallTypeMismatch,
    IntegerDivideByZero,
    IntegerOverflow,
    InvalidConversionToInteger,
    StackExhausted,
    NullReference,
    HostError,              ///< a host function threw; the exception it threw is thrown again
    OutOfMemory,            ///< no room for the compiled code of a function
    Count
};
const char* toString(Trap) noexcept;

class Error : public std::runtime_error
{
public:
    enum class Kind : std::uint8_t
    {
        Compile,  ///< the bytes are not a valid module (WebAssembly.CompileError)
        Link,     ///< the imports do not fit the module (WebAssembly.LinkError)
        Trap,     ///< the program trapped (WebAssembly.RuntimeError)
        Range,    ///< a size is over a limit, or memory ran out (RangeError)
    };
    Error(Kind kind, const std::string& message, Trap trap = Trap::None)
        : std::runtime_error(message), kind_(kind), trap_(trap) {}
    Kind kind() const noexcept { return kind_; }
    Trap trap() const noexcept { return trap_; }

private:
    Kind kind_;
    Trap trap_;
};

// --------------------------------------------------------------- engine ---

/// How the engine runs code. Process-wide; set it before the first module is compiled.
struct Config
{
    enum class Backend : std::uint8_t
    {
        Auto,         ///< native code where this build has a code generator for the machine, else the interpreter
        Interpreter,
        Native,
    };
    Backend backend = Backend::Auto;
    /// Native code only. Guard: a memory reserves 8 GiB of address space and an access past its end faults (no check
    /// in the code). Explicit: every access is compared with the size. Auto is Guard where the host has the fault
    /// handler and the address space.
    enum class Bounds : std::uint8_t
    {
        Auto,
        Guard,
        Explicit,
    };
    Bounds bounds = Bounds::Auto;
    /// Compile every function when the module is compiled, not at its first call.
    bool eager = false;
    /// Build the body of a small function into its callers in place of the calls, and make a call through a table that
    /// cannot change a direct call.
    bool inlining = true;
    /// Bytes of the native stack a call into WebAssembly may use before it traps with StackExhausted.
    std::size_t maxStack = 1u << 20;
    /// The most a memory may grow to, in pages, whatever its type says.
    std::uint32_t maxMemoryPages = 65536;
};
/// The configuration in use. `configure` throws std::logic_error once a module has been compiled.
const Config& config() noexcept;
void configure(const Config& config);
/// "arm64", "x86-64" or "interpreter": what runs code in this process.
const char* backendName() noexcept;

/// The host's count of the tables and globals that hold a reference of its own (an externref). `retain` is called when
/// `count` more places of `holder` hold `ref`, `release` when `count` fewer do, on the thread that changed them; a null
/// reference is not counted. `holder` is the `lifeKey()` of the table or the global (see LifeHooks): the instance's
/// when an instance defines it. A `release` that comes because the holder ended comes after the `gone` of its key. A
/// reference that only running code holds (a parameter, a local, a result) is not counted: the host keeps it good
/// until the outermost call into WebAssembly on its thread has returned. Neither may throw. Process-wide; set them
/// before a table or a global holds an externref.
struct ExternRefHooks
{
    void (*retain)(void* ref, std::size_t count, const void* holder) = nullptr;
    void (*release)(void* ref, std::size_t count, const void* holder) = nullptr;
};
void setExternRefHooks(const ExternRefHooks& hooks) noexcept;

/// What keeps what alive, for a host whose own collector has to see it: a host function holds a value of the host's,
/// and that value may reach a handle of the very instance that calls the function. Everything that lives and dies as
/// one -- an instance with all it defines, a host function, a table or a global the host made -- has a key: the
/// `lifeKey()` of any handle of it. `hold` is called when `from` begins to refer to `to`: an instance to what it
/// imports a function, a table or a global from (once for each), and a table or a global (or the instance that defines
/// it) to the instance or the host function of a function put in it (once, however many places hold one). `drop` is
/// called when the last such place lets go. `gone` is called when what has the key ends: its references end with it,
/// with no `drop`, and the key may be given to something new. A memory refers to nothing, and nothing is said of one.
/// All three are called on the thread that made the change, with no lock of the library's held, `gone` also from a
/// handle's destructor; they must not throw. Process-wide; set them before the first instance is made.
struct LifeHooks
{
    void (*hold)(const void* from, const void* to) = nullptr;
    void (*drop)(const void* from, const void* to) = nullptr;
    void (*gone)(const void* key) = nullptr;
};
void setLifeHooks(const LifeHooks& hooks) noexcept;

// --------------------------------------------------------------- module ---

/// A compiled module: immutable, and safe to share between threads.
class Module
{
public:
    /// Decodes and validates. Throws Error(Compile). The bytes are copied.
    static std::shared_ptr<Module> compile(const void* bytes, std::size_t size);
    /// True when `compile` would succeed; `message`, when given, receives why not.
    static bool validate(const void* bytes, std::size_t size, std::string* message = nullptr) noexcept;

    ~Module();
    const std::vector<ImportType>& imports() const noexcept;
    const std::vector<ExportType>& exports() const noexcept;
    /// The contents of every custom section with this name, in order.
    std::vector<std::string_view> customSections(std::string_view name) const;

    detail::ModuleData* data() const noexcept { return data_.get(); }

private:
    Module();
    std::unique_ptr<detail::ModuleData> data_;
    friend struct detail::Access;
};

// -------------------------------------------------------------- objects ---

class Instance;

/// A linear memory. Its address never changes; its size grows.
class Memory
{
public:
    /// Throws Error(Range) when the address space or the memory cannot be had.
    static std::shared_ptr<Memory> create(const MemoryType& type);
    ~Memory();
    MemoryType type() const noexcept;  ///< with the current size as the minimum
    std::uint8_t* data() const noexcept;
    std::size_t size() const noexcept;  ///< bytes
    std::uint32_t pages() const noexcept;
    /// Grows by `delta` pages. Returns the size before in pages, or -1 when it cannot grow.
    std::int64_t grow(std::uint32_t delta);
    /// Called after every successful grow, from whichever instance or host grew it (a host that mirrors the
    /// memory in a buffer object).
    void setGrowHandler(std::function<void()> handler);

    detail::MemoryData* data_ptr() const noexcept { return data_; }

private:
    Memory();
    detail::MemoryData* data_ = nullptr;
    std::shared_ptr<void> owner_;
    friend struct detail::Access;
};

class Function;

/// A table of references.
class Table
{
public:
    static std::shared_ptr<Table> create(const TableType& type, Val init = Val::fromRef(nullptr));
    ~Table();
    TableType type() const noexcept;
    std::uint32_t size() const noexcept;
    /// Throws Error(Range) for an index out of range.
    Val get(std::uint32_t index) const;
    void set(std::uint32_t index, Val value);
    /// Returns the size before, or -1.
    std::int64_t grow(std::uint32_t delta, Val init = Val::fromRef(nullptr));

    detail::TableData* data_ptr() const noexcept { return data_; }
    /// What it lives and dies with (`LifeHooks`): itself, or the instance that defines it.
    const void* lifeKey() const noexcept;

private:
    Table();
    detail::TableData* data_ = nullptr;
    std::shared_ptr<void> owner_;
    friend struct detail::Access;
};

/// A global variable.
class Global
{
public:
    static std::shared_ptr<Global> create(const GlobalType& type, Val value);
    ~Global();
    GlobalType type() const noexcept;
    Val get() const noexcept;
    /// Throws std::logic_error for an immutable global.
    void set(Val value);

    detail::GlobalData* data_ptr() const noexcept { return data_; }
    /// What it lives and dies with (`LifeHooks`): itself, or the instance that defines it.
    const void* lifeKey() const noexcept;

private:
    Global();
    detail::GlobalData* data_ = nullptr;
    std::shared_ptr<void> owner_;
    friend struct detail::Access;
};

/// What a host function is called with: `args` holds the parameters, and the function writes its results over them
/// from index 0 (the array has room for whichever is more). To stop the program, throw: the exception goes through
/// the WebAssembly frames to whoever called into them.
using HostFunction = std::function<void(Val* args)>;

/// A function: one a module defines, or one of the host's.
class Function
{
public:
    static std::shared_ptr<Function> create(const FuncType& type, HostFunction fn);
    ~Function();
    const FuncType& type() const noexcept;
    /// Calls with `args` (as many as the type has parameters) and writes the results to `results`. Throws Error(Trap),
    /// or what a host function threw.
    void call(const Val* args, Val* results) const;
    /// The same in place: `slots` holds the arguments and receives the results, and has room for the larger count.
    void callInPlace(Val* slots) const;
    /// Whether it is compiled code and nothing of the host's can run while it does: neither it nor what it calls has a
    /// call of an import, an indirect call, a growth or a store of a reference. Reads their code: ask once.
    bool staysInside() const;
    /// `callInPlace` of a function that stays inside, given by its funcref value, for a caller that calls it very often.
    /// Throws nothing: false when it failed, with what `callInPlace` would throw in `error`.
    static bool callInside(void* ref, Val* slots, std::exception_ptr& error) noexcept;
    /// The funcref value of this function, and the function of a funcref value (null for a null reference). The
    /// handle keeps the function's instance alive; the bare value does not.
    void* ref() const noexcept { return ref_; }
    static std::shared_ptr<Function> fromRef(void* ref);
    /// Its index in the function index space of its instance; 0 for a host function.
    std::uint32_t index() const noexcept;
    /// What it lives and dies with (`LifeHooks`): its instance, or itself for a host function.
    const void* lifeKey() const noexcept;

private:
    Function();
    detail::FuncRef* ref_ = nullptr;
    std::shared_ptr<void> owner_;
    friend struct detail::Access;
};

/// One import or export, by kind.
struct Extern
{
    ExternKind kind = ExternKind::Function;
    std::shared_ptr<Function> function;
    std::shared_ptr<Table> table;
    std::shared_ptr<Memory> memory;
    std::shared_ptr<Global> global;

    Extern() = default;
    Extern(std::shared_ptr<Function> f) : kind(ExternKind::Function), function(std::move(f)) {}
    Extern(std::shared_ptr<Table> t) : kind(ExternKind::Table), table(std::move(t)) {}
    Extern(std::shared_ptr<Memory> m) : kind(ExternKind::Memory), memory(std::move(m)) {}
    Extern(std::shared_ptr<Global> g) : kind(ExternKind::Global), global(std::move(g)) {}
};

// ------------------------------------------------------------- instance ---

class Instance : public std::enable_shared_from_this<Instance>
{
public:
    /// Links `imports` (one for each of `module->imports()`, in that order), makes the instance's own objects, runs the
    /// segments and the start function. Throws Error(Link), Error(Range) or Error(Trap).
    static std::shared_ptr<Instance> create(std::shared_ptr<Module> module, const std::vector<Extern>& imports);
    ~Instance();

    const std::shared_ptr<Module>& module() const noexcept { return module_; }
    /// The export with this name. An Extern with every pointer null when there is none.
    Extern exported(std::string_view name);
    std::shared_ptr<Function> exportedFunction(std::string_view name);
    std::shared_ptr<Memory> exportedMemory(std::string_view name);

    detail::InstanceData* data() const noexcept { return data_; }
    /// The key of the instance and all it defines (`LifeHooks`).
    const void* lifeKey() const noexcept;

private:
    Instance();
    std::shared_ptr<Module> module_;
    detail::InstanceData* data_ = nullptr;
    friend struct detail::Access;
};

/// Library version, e.g. "0.1.0".
const char* version() noexcept;

}  // namespace wasm
