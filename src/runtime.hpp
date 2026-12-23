// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// What a running module is made of: the instance and the memories, tables, globals and functions it reaches. Both back
// ends work on these; native code reads the first members of InstanceData and FuncRef at fixed offsets.
#pragma once

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "module.hpp"
#include "platform.hpp"

namespace wasm {
namespace detail {

struct InstanceData;
struct IFunc;
struct ThreadState;

/// What lives and dies as one: an instance with all it defines, a host function, or a memory, a table or a global that
/// the host made. A node lives while a handle of the host's holds its token, or while a node that lives refers to it:
/// an instance to what it imports, a table or a global to the instance of a function it holds. Nodes that only refer
/// to each other go together (lifetime.cpp). Everything here but `kind` and `object` is read and written under one lock.
struct LifeNode
{
    enum class Kind : std::uint8_t
    {
        Instance,  ///< object: the Instance
        Host,      ///< object: the InstanceData of a host function
        Memory,
        Table,
        Global,
    };
    Kind kind = Kind::Instance;
    bool dead = false;
    bool live = false;               ///< of one search
    void* object = nullptr;
    std::weak_ptr<void> token;       ///< what the host's handles share
    std::uint32_t tokens = 0;
    std::uint32_t inEdges = 0;       ///< the nodes that refer to this one (an import and a reference from one node: two)
    std::uint32_t trial = 0;         ///< of one search: `inEdges` less the edges from the nodes the search found
    std::uint32_t epoch = 0;         ///< the search that last came here
    ThreadState* pendingIn = nullptr;  ///< the thread that looks at this node when no WebAssembly runs on it
    std::vector<LifeNode*> deps;         ///< an instance's imports, each node once
    std::vector<std::pair<LifeNode*, std::uint64_t>> refs;  ///< the nodes of the functions in its tables and globals: how many places
};

/// The token of `n` for a handle: `n` lives while one is held. `n` must be alive.
std::shared_ptr<void> nodeToken(LifeNode& n);
/// `from` imports from `to`: once for each pair, when `from` is made.
void nodeDep(LifeNode& from, LifeNode& to);
/// `count` more places of `from` hold a function of `to`, or `count` fewer.
void nodeHold(LifeNode& from, LifeNode& to, std::uint64_t count);
void nodeDrop(LifeNode& from, LifeNode& to, std::uint64_t count) noexcept;
/// Looks at the nodes that lost a reference while WebAssembly ran on this thread.
void nodeSettle(ThreadState& ts) noexcept;

struct MemoryData
{
    std::uint8_t* base = nullptr;
    std::size_t size = 0;      ///< bytes a program may touch
    std::uint32_t pages = 0;
    std::uint32_t maxPages = 65536;
    bool hasMax = false;
    std::size_t reserved = 0;  ///< bytes of address space
    std::vector<InstanceData*> users;  ///< instances that keep a copy of `size`
    std::function<void()> onGrow;
    InstanceData* owner = nullptr;  ///< the instance that defines it, or null
    LifeNode node;                      ///< of a memory with no owner

    explicit MemoryData(const MemoryType& type);
    ~MemoryData();
    MemoryData(const MemoryData&) = delete;
    MemoryData& operator=(const MemoryData&) = delete;
    std::int64_t grow(std::uint32_t delta);
};

/// What a funcref points at. Native code reads `entry`, `instance` and `typeId`.
struct FuncRef
{
    void* entry = nullptr;             ///< native code; the interpreter leaves it null
    InstanceData* instance = nullptr;  ///< the instance the function runs in; a host function's HostData
    std::uint32_t typeId = 0;
    std::uint32_t index = 0;           ///< in the function index space of its instance
    const FuncType* type = nullptr;
    const HostFunction* host = nullptr;  ///< set for a host function
    void* enter = nullptr;               ///< the way in from C++ for its type, once it was called from there
};

struct TableData
{
    void** elems = nullptr;  ///< funcref: FuncRef*; externref: the host's pointers
    std::uint32_t size = 0;
    std::uint32_t max = 0xFFFFFFFFu;
    ValType type = ValType::FuncRef;
    bool hasMax = false;
    InstanceData* owner = nullptr;  ///< the instance that defines it, or null
    std::vector<void*> storage;
    LifeNode node;                      ///< of a table with no owner

    explicit TableData(const TableType& type);
    ~TableData();
    TableData(const TableData&) = delete;
    TableData& operator=(const TableData&) = delete;
    std::int64_t grow(std::uint32_t delta, void* init);
    /// Stores, and counts what the table holds: a function of another instance keeps that instance, and the host
    /// hears of each externref that comes and goes.
    void set(std::uint32_t index, void* value);
    /// `count` more elements hold `value`, or `count` fewer (the callers store the elements themselves).
    void hold(void* value, std::uint64_t count);
    void drop(void* value, std::uint64_t count) noexcept;
    /// Whether anything is counted for this table's elements.
    bool counted() const noexcept;
    /// What the host knows the table's life by: its instance's node, or its own.
    const void* lifeKey() const noexcept;
};

struct GlobalData
{
    Val* cell = nullptr;  ///< where the value is: `own`, or the instance's storage for a global a module defines
    Val own;
    GlobalType type;
    InstanceData* owner = nullptr;
    LifeNode node;                      ///< of a global with no owner
    GlobalData() { own.u64 = 0; }
};
/// Writes a global, counting a reference as a table does. `globalRelease` lets go of what a global holds at its end.
void globalAssign(GlobalData& g, Val value);
void globalRelease(GlobalData& g) noexcept;

/// A host function as native code and the interpreter see it: the head of an InstanceData (so that a call can
/// switch to it as to an instance), then the function.
struct HostData;

/// One entry into native code: where a trap continues (the entry thunk writes the first two).
struct Activation
{
    void* sp = nullptr;
    void* resume = nullptr;
    Activation* prev = nullptr;
};

/// One per thread: what is running.
struct ThreadState
{
    Activation* activation = nullptr;
    std::exception_ptr hostError;
    Val* interpStack = nullptr;
    std::size_t interpStackSize = 0;
    std::size_t interpTop = 0;
    void* stackLimit = nullptr;  ///< the lowest address native frames may reach
    bool inNative = false;       ///< compiled code is running: a trap unwinds to the activation, with no C++ exception
    char* stackLow = nullptr;    ///< the lowest address of this thread's stack, asked for once
    bool stackLowKnown = false;
    std::vector<LifeNode*> pending;  ///< nodes to look at when no WebAssembly runs here (nodeSettle)
    ~ThreadState();
};
/// An address in the calling function's frame on the machine stack. (Not the address of a local: under AddressSanitizer
/// a local may live in a frame the sanitizer keeps on the heap.)
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define WASM_STACK_HERE() (static_cast<char*>(_AddressOfReturnAddress()))
#else
#define WASM_STACK_HERE() (static_cast<char*>(__builtin_frame_address(0)))
#endif
/// This thread's state. (A pointer with no constructor, so that the way to it has no guard. The declaration says so: else
/// each access outside runtime.cpp calls a wrapper that asks for a dynamic initializer.)
#if defined(__clang__)
#define WASM_CONSTANT_INIT [[clang::require_constant_initialization]]
#elif defined(__GNUC__) && __GNUC__ >= 10
#define WASM_CONSTANT_INIT __constinit
#else
#define WASM_CONSTANT_INIT
#endif
WASM_CONSTANT_INIT extern thread_local ThreadState* tThreadState;
ThreadState& threadStateSlow() noexcept;
inline ThreadState& threadState() noexcept
{
    ThreadState* const state = tThreadState;
    return state ? *state : threadStateSlow();
}

/// The part of an instance that native code reads, at these offsets (arm64/codegen.cpp).
struct InstanceHead
{
    std::uint8_t* memBase = nullptr;   // 0
    std::uint64_t memSize = 0;         // 8
    void* stackLimit = nullptr;        // 16
    TableData* table0 = nullptr;       // 24
    void* reserved0 = nullptr;         // 32
    TableData** tables = nullptr;      // 40
    FuncRef** funcs = nullptr;         // 48: every function of the index space
    Val** globalPtrs = nullptr;        // 56: every global's cell
};

struct InstanceData : InstanceHead
{
    const ModuleData* module = nullptr;
    MemoryData* memory = nullptr;
    LifeNode node;
    std::vector<GlobalData*> importedGlobals;
    std::unique_ptr<MemoryData> ownMemory;
    std::vector<std::unique_ptr<TableData>> ownTables;
    std::vector<TableData*> tablePtrs;
    std::vector<FuncRef> ownFuncs;                     ///< the defined functions
    std::vector<FuncRef*> funcPtrs;
    std::vector<GlobalData> ownGlobals;                ///< the defined globals
    std::vector<Val*> globalCells;
    std::vector<bool> droppedElems, droppedDatas;
    HostFunction hostFn;                               ///< of a HostData
    FuncRef hostRef;
    FuncType hostType;

    ~InstanceData();
    /// An instance with room behind it for `globals` values: native code reads a module's own global at a fixed
    /// offset from the instance.
    static InstanceData* create(std::size_t globals);
    static void destroy(InstanceData* inst) noexcept;
    Val* ownCells() noexcept { return reinterpret_cast<Val*>(this + 1); }
};

inline constexpr std::size_t kInstMemBase = 0, kInstMemSize = 8, kInstStackLimit = 16, kInstTable0 = 24, kInstTables = 40,
                             kInstFuncs = 48, kInstGlobalPtrs = 56;
inline constexpr std::size_t kRefEntry = 0, kRefInstance = 8, kRefTypeId = 16;
inline constexpr std::size_t kTableElems = 0, kTableSize = 8;

[[noreturn]] void trap(Trap code);
[[noreturn]] void linkError(const std::string& message);

/// Calls a function with `slots` holding the arguments; the results replace them. Throws Error(Trap).
void invoke(FuncRef* f, Val* slots);
/// Calls a host function from compiled or interpreted code: the same contract.
void callHost(FuncRef* f, Val* slots);

/// The value of a constant expression of `inst`'s module.
Val evalConst(InstanceData& inst, const ConstExpr& e);

/// The convention of the C++ functions that compiled x86-64 code calls: System V's, on Windows too (its registers are
/// the ones the code generator gives up at a call).
#if defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
#define WASM_JIT_ABI __attribute__((sysv_abi))
#else
#define WASM_JIT_ABI
#endif

// ---- what the instructions do beyond a few machine instructions; both back ends call these ----
WASM_JIT_ABI std::int32_t rtMemoryGrow(InstanceData* inst, std::uint32_t delta);
WASM_JIT_ABI void rtMemoryInit(InstanceData* inst, std::uint32_t segment, std::uint32_t dst, std::uint32_t src, std::uint32_t n);
WASM_JIT_ABI void rtMemoryCopy(InstanceData* inst, std::uint32_t dst, std::uint32_t src, std::uint32_t n);
WASM_JIT_ABI void rtMemoryFill(InstanceData* inst, std::uint32_t dst, std::uint32_t value, std::uint32_t n);
WASM_JIT_ABI void rtDataDrop(InstanceData* inst, std::uint32_t segment);
WASM_JIT_ABI void rtTableInit(InstanceData* inst, std::uint32_t segment, std::uint32_t table, std::uint32_t dst,
                              std::uint32_t src, std::uint32_t n);
WASM_JIT_ABI void rtElemDrop(InstanceData* inst, std::uint32_t segment);
WASM_JIT_ABI void rtTableCopy(InstanceData* inst, std::uint32_t dstTable, std::uint32_t srcTable, std::uint32_t dst,
                              std::uint32_t src, std::uint32_t n);
WASM_JIT_ABI std::int32_t rtTableGrow(InstanceData* inst, std::uint32_t table, void* init, std::uint32_t delta);
WASM_JIT_ABI void rtTableFill(InstanceData* inst, std::uint32_t table, std::uint32_t index, void* value, std::uint32_t n);
WASM_JIT_ABI void* rtTableGet(InstanceData* inst, std::uint32_t table, std::uint32_t index);
WASM_JIT_ABI void rtTableSet(InstanceData* inst, std::uint32_t table, std::uint32_t index, void* value);
/// global.set of a global that holds a reference.
WASM_JIT_ABI void rtGlobalSetRef(InstanceData* inst, std::uint32_t global, void* value);

// ---- the compiled code of a module ----
/// The bytes of a function's stub: arm64 three instructions; x86-64 a mov and a jmp, 16 so that the jmp that replaces
/// them is one aligned store.
#if defined(__x86_64__) || defined(_M_X64)
inline constexpr std::size_t kStubBytes = 16;
#else
inline constexpr std::size_t kStubBytes = 12;
#endif
struct CodeData
{
    std::mutex lock;
    std::vector<IFunc*> ifuncs;  ///< the interpreter's code of each defined function, made at its first call
    // Native code: one region for the module, so that a call is a direct branch. It starts with a stub for each
    // function, which compiles the function at its first call and is then a branch to its code.
    CodeRegion region;
    std::size_t used = 0;
    std::vector<void*> entries;  ///< the code of each defined function, once compiled
    void* lazyCommon = nullptr;
    ~CodeData();
    void* stub(std::uint32_t definedIndex) const noexcept { return region.rx + std::size_t(definedIndex) * kStubBytes; }
};

/// Whether this process runs native code, and whether memories are guarded (engine.cpp).
/// 0 until the first question, then 1 (native code) or -1.
extern int gNativeCode;
/// What configure set (api.cpp). (wasm::config() is a call into api.cpp; an entry from the host reads it every time.)
extern Config gConfig;
extern ExternRefHooks gExternHooks;
extern LifeHooks gLifeHooks;
bool nativeCodeSlow() noexcept;
inline bool nativeCode() noexcept { return gNativeCode ? gNativeCode > 0 : nativeCodeSlow(); }
bool guardedMemory() noexcept;

// ---- the native back end (arm64/codegen.cpp, x64/codegen.cpp; stubs that say "not here" on other machines) ----
bool jitAvailable() noexcept;
/// Makes the module's code region and stubs. False when there is no memory for it.
bool jitInitModule(const ModuleData& m, CodeData& code);
/// Compiles defined function `index` now, if it is not compiled yet.
void jitCompile(const ModuleData& m, std::uint32_t index);
void jitInvoke(FuncRef* f, Val* slots);
/// The same for a function that stays inside (`Function::staysInside`), from a caller that calls it very often: false when
/// it has to be called the other way (nothing ran), or `failed` set to 1 + the trap that ended it.
bool jitInvokeInside(FuncRef* f, Val* slots, int& failed) noexcept;
/// The native entry of a host function of this type.
void* jitHostEntry(const FuncType& type);
[[noreturn]] void jitRaise(int trap);

/// The interpreter (interp.cpp): runs defined function `index` of `inst` on `frame`, whose first slots hold the
/// arguments and receive the results.
void interpCall(InstanceData* inst, std::uint32_t definedIndex, Val* frame);

}  // namespace detail
}  // namespace wasm
