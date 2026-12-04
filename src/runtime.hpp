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
#include <unordered_set>
#include <vector>

#include "module.hpp"

namespace wasm {
namespace detail {

struct InstanceData;
struct IFunc;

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
    std::unordered_set<void*> kept;
    std::vector<std::shared_ptr<void>> keep;  ///< the owners of functions of other instances stored here

    explicit TableData(const TableType& type);
    std::int64_t grow(std::uint32_t delta, void* init);
    /// Stores with the bookkeeping that keeps a function of another instance alive.
    void set(std::uint32_t index, void* value);
    void noteRef(void* value);
};

struct GlobalData
{
    Val value;
    GlobalType type;
    InstanceData* owner = nullptr;
    std::shared_ptr<void> keep;
    GlobalData() { value.u64 = 0; }
};

/// A host function as native code and the interpreter see it: the head of an InstanceData (so that a call can
/// switch to it as to an instance), then the function.
struct HostData;

struct Activation;

/// One per thread: what is running.
struct ThreadState
{
    Activation* activation = nullptr;
    std::exception_ptr hostError;
    Val* interpStack = nullptr;
    std::size_t interpStackSize = 0;
    std::size_t interpTop = 0;
    void* stackLimit = nullptr;  ///< the lowest address native frames may reach
    ~ThreadState();
};
ThreadState& threadState() noexcept;

struct InstanceData
{
    // ---- read by native code at these offsets (arm64/emit.cpp) ----
    std::uint8_t* memBase = nullptr;   // 0
    std::uint64_t memSize = 0;         // 8
    void* stackLimit = nullptr;        // 16
    TableData* table0 = nullptr;       // 24
    void* reserved0 = nullptr;         // 32
    TableData** tables = nullptr;      // 40
    FuncRef** funcs = nullptr;         // 48: every function of the index space
    Val** globalPtrs = nullptr;        // 56: every global's cell
    // ---- the rest is C++'s ----
    const ModuleData* module = nullptr;
    MemoryData* memory = nullptr;
    std::weak_ptr<Instance> self;
    std::vector<Extern> imports;                       ///< kept alive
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
    std::weak_ptr<void> hostSelf;

    ~InstanceData();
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

// ---- what the instructions do beyond a few machine instructions; both back ends call these ----
std::int32_t rtMemoryGrow(InstanceData* inst, std::uint32_t delta);
void rtMemoryInit(InstanceData* inst, std::uint32_t segment, std::uint32_t dst, std::uint32_t src, std::uint32_t n);
void rtMemoryCopy(InstanceData* inst, std::uint32_t dst, std::uint32_t src, std::uint32_t n);
void rtMemoryFill(InstanceData* inst, std::uint32_t dst, std::uint32_t value, std::uint32_t n);
void rtDataDrop(InstanceData* inst, std::uint32_t segment);
void rtTableInit(InstanceData* inst, std::uint32_t segment, std::uint32_t table, std::uint32_t dst, std::uint32_t src,
                 std::uint32_t n);
void rtElemDrop(InstanceData* inst, std::uint32_t segment);
void rtTableCopy(InstanceData* inst, std::uint32_t dstTable, std::uint32_t srcTable, std::uint32_t dst, std::uint32_t src,
                 std::uint32_t n);
std::int32_t rtTableGrow(InstanceData* inst, std::uint32_t table, void* init, std::uint32_t delta);
void rtTableFill(InstanceData* inst, std::uint32_t table, std::uint32_t index, void* value, std::uint32_t n);
void* rtTableGet(InstanceData* inst, std::uint32_t table, std::uint32_t index);
void rtTableSet(InstanceData* inst, std::uint32_t table, std::uint32_t index, void* value);

// ---- the compiled code of a module ----
struct CodeData
{
    std::mutex lock;
    std::vector<IFunc*> ifuncs;  ///< the interpreter's code of each defined function, made at its first call
    ~CodeData();
};

/// The interpreter (interp.cpp): runs defined function `index` of `inst` on `frame`, whose first slots hold the
/// arguments and receive the results.
void interpCall(InstanceData* inst, std::uint32_t definedIndex, Val* frame);

}  // namespace detail
}  // namespace wasm
