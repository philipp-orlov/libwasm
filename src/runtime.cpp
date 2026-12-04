// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// Memories, tables, instances and the calls into them.
#include <algorithm>
#include <cstring>

#include "platform.hpp"
#include "runtime.hpp"
#include "sys/vm.hpp"

namespace wasm {
namespace detail {

void trap(Trap code)
{
    if (threadState().inNative)
        jitRaise(int(code));
    throw Error(Error::Kind::Trap, toString(code), code);
}

void linkError(const std::string& message)
{
    throw Error(Error::Kind::Link, message);
}

ThreadState::~ThreadState()
{
    delete[] interpStack;
}

WASM_CONSTANT_INIT thread_local ThreadState* tThreadState = nullptr;
ThreadState& threadStateSlow() noexcept
{
    static thread_local ThreadState state;
    tThreadState = &state;
    return state;
}

// ----------------------------------------------------------------- memory ---

namespace {
constexpr std::size_t kGuardReservation = (std::size_t(8) << 30) + kPageSize;  // any 32-bit address plus any 32-bit offset
}

MemoryData::MemoryData(const MemoryType& type)
{
    const std::uint32_t limit = config().maxMemoryPages;
    hasMax = type.limits.hasMax;
    maxPages = std::uint32_t(std::min<std::uint64_t>(hasMax ? type.limits.max : 65536, limit));
    if (type.limits.min > limit)
        throw Error(Error::Kind::Range, "memory size is over the limit");
    pages = std::uint32_t(type.limits.min);
    // The address never changes, so the address space of the largest size is taken now. With guarded memory that is
    // every address an access can form.
    std::size_t want = guardedMemory() ? kGuardReservation : std::max<std::size_t>(std::size_t(maxPages) * kPageSize, kPageSize);
    if (guardedMemory()) {
        base = static_cast<std::uint8_t*>(guardRegionTake(want));
        reserved = base ? want : 0;
    }
    while (!base) {
        try {
            const sys::VmRegion region = sys::vmReserve(want);
            base = static_cast<std::uint8_t*>(region.base);
            reserved = region.bytes;
            break;
        } catch (const std::exception&) {
            // Less address space: the memory can then grow less far.
            if (guardedMemory() || want / 2 < std::size_t(pages) * kPageSize || want <= kPageSize)
                throw Error(Error::Kind::Range, "no address space for a memory");
            want /= 2;
            maxPages = std::uint32_t(want / kPageSize);
        }
    }
    size = std::size_t(pages) * kPageSize;
    bool ok = !guardedMemory() || faultRangeAdd(false, base, reserved);
    if (ok && size) {
        try {
            sys::vmCommit(base, size);
        } catch (const std::exception&) {
            ok = false;
        }
    }
    if (!ok) {
        faultRangeRemove(false, base);
        sys::vmUnmap(base, reserved);
        base = nullptr;
        throw Error(Error::Kind::Range, "out of memory");
    }
}

MemoryData::~MemoryData()
{
    if (base) {
        faultRangeRemove(false, base);
        if (!guardedMemory() || !guardRegionKeep(base, reserved, size))
            sys::vmUnmap(base, reserved);
    }
}

std::int64_t MemoryData::grow(std::uint32_t delta)
{
    const std::uint64_t now = pages;
    if (now + delta > maxPages)
        return -1;
    if (delta) {
        try {
            sys::vmCommit(base + size, std::size_t(delta) * kPageSize);
        } catch (const std::exception&) {
            return -1;
        }
        pages += delta;
        size = std::size_t(pages) * kPageSize;
        for (InstanceData* user : users)
            user->memSize = size;
    }
    if (onGrow)
        onGrow();
    return std::int64_t(now);
}

// ------------------------------------------------------------------ table ---

namespace {
constexpr std::uint32_t kMaxTableElements = 10000000;

std::shared_ptr<void> ownerOf(FuncRef* ref)
{
    if (ref->host)
        return ref->instance->hostSelf.lock();
    return ref->instance->self.lock();
}
}  // namespace

TableData::TableData(const TableType& t)
{
    type = t.element;
    hasMax = t.limits.hasMax;
    max = hasMax ? std::uint32_t(std::min<std::uint64_t>(t.limits.max, 0xFFFFFFFFu)) : 0xFFFFFFFFu;
    if (t.limits.min > kMaxTableElements)
        throw Error(Error::Kind::Range, "table size is over the limit");
    storage.assign(std::size_t(t.limits.min), nullptr);
    elems = storage.data();
    size = std::uint32_t(storage.size());
}

void TableData::noteRef(void* value)
{
    if (!value || type != ValType::FuncRef)
        return;
    FuncRef* ref = static_cast<FuncRef*>(value);
    if (ref->instance == owner || !kept.insert(ref->instance).second)
        return;
    keep.push_back(ownerOf(ref));
}

void TableData::set(std::uint32_t index, void* value)
{
    noteRef(value);
    elems[index] = value;
}

std::int64_t TableData::grow(std::uint32_t delta, void* init)
{
    const std::uint64_t now = size;
    if (now + delta > max || now + delta > kMaxTableElements)
        return -1;
    noteRef(init);
    storage.resize(std::size_t(now + delta), init);
    elems = storage.data();
    size = std::uint32_t(storage.size());
    return std::int64_t(now);
}

// --------------------------------------------------------------- instance ---

InstanceData* InstanceData::create(std::size_t globals)
{
    void* raw = ::operator new(sizeof(InstanceData) + globals * sizeof(Val));
    InstanceData* inst = new (raw) InstanceData();
    std::memset(static_cast<void*>(inst->ownCells()), 0, globals * sizeof(Val));
    return inst;
}

void InstanceData::destroy(InstanceData* inst) noexcept
{
    if (!inst)
        return;
    inst->~InstanceData();
    ::operator delete(static_cast<void*>(inst));
}

InstanceData::~InstanceData()
{
    if (memory) {
        auto& users = memory->users;
        users.erase(std::remove(users.begin(), users.end(), this), users.end());
    }
}

Val evalConst(InstanceData& inst, const ConstExpr& e)
{
    const std::uint8_t* p = inst.module->bytes.data() + e.begin;
    Val stack[16];
    int top = 0;
    for (;;) {
        const std::uint8_t op = *p++;
        Val v;
        v.u64 = 0;
        switch (op) {
            case 0x0B: return stack[top - 1];
            case 0x41: v.i32 = readS32(p); break;
            case 0x42: v.i64 = readS64(p); break;
            case 0x43: std::memcpy(&v.u32, p, 4); p += 4; break;
            case 0x44: std::memcpy(&v.u64, p, 8); p += 8; break;
            case 0x23: v = *inst.globalPtrs[readU32(p)]; break;
            case 0xD0: ++p; break;
            case 0xD2: v.ref = inst.funcs[readU32(p)]; break;
            case 0x6A: --top; stack[top - 1].u64 = std::uint32_t(stack[top - 1].u32 + stack[top].u32); continue;
            case 0x6B: --top; stack[top - 1].u64 = std::uint32_t(stack[top - 1].u32 - stack[top].u32); continue;
            case 0x6C: --top; stack[top - 1].u64 = std::uint32_t(stack[top - 1].u32 * stack[top].u32); continue;
            case 0x7C: --top; stack[top - 1].u64 += stack[top].u64; continue;
            case 0x7D: --top; stack[top - 1].u64 -= stack[top].u64; continue;
            case 0x7E: --top; stack[top - 1].u64 *= stack[top].u64; continue;
        }
        if (top == 16)
            throw Error(Error::Kind::Compile, "constant expression is too deep");
        stack[top++] = v;
    }
}

// ------------------------------------------------- what instructions call ---

std::int32_t rtMemoryGrow(InstanceData* inst, std::uint32_t delta)
{
    return std::int32_t(inst->memory->grow(delta));
}

void rtMemoryInit(InstanceData* inst, std::uint32_t segment, std::uint32_t dst, std::uint32_t src, std::uint32_t n)
{
    const DataSegment& s = inst->module->datas[segment];
    const std::uint64_t have = inst->droppedDatas[segment] ? 0 : s.size;
    if (std::uint64_t(src) + n > have || std::uint64_t(dst) + n > inst->memSize)
        trap(Trap::MemoryOutOfBounds);
    if (n)
        std::memcpy(inst->memBase + dst, inst->module->bytes.data() + s.begin + src, n);
}

void rtDataDrop(InstanceData* inst, std::uint32_t segment)
{
    inst->droppedDatas[segment] = true;
}

void rtMemoryCopy(InstanceData* inst, std::uint32_t dst, std::uint32_t src, std::uint32_t n)
{
    if (std::uint64_t(src) + n > inst->memSize || std::uint64_t(dst) + n > inst->memSize)
        trap(Trap::MemoryOutOfBounds);
    if (n)
        std::memmove(inst->memBase + dst, inst->memBase + src, n);
}

void rtMemoryFill(InstanceData* inst, std::uint32_t dst, std::uint32_t value, std::uint32_t n)
{
    if (std::uint64_t(dst) + n > inst->memSize)
        trap(Trap::MemoryOutOfBounds);
    if (n)
        std::memset(inst->memBase + dst, int(value & 0xFF), n);
}

void rtTableInit(InstanceData* inst, std::uint32_t segment, std::uint32_t table, std::uint32_t dst, std::uint32_t src,
                 std::uint32_t n)
{
    const ElemSegment& s = inst->module->elems[segment];
    TableData* t = inst->tables[table];
    const std::uint64_t have = inst->droppedElems[segment] ? 0 : s.count();
    if (std::uint64_t(src) + n > have || std::uint64_t(dst) + n > t->size)
        trap(Trap::TableOutOfBounds);
    for (std::uint32_t i = 0; i < n; ++i) {
        void* v = s.usesExprs ? evalConst(*inst, s.exprs[src + i]).ref : static_cast<void*>(inst->funcs[s.funcs[src + i]]);
        t->set(dst + i, v);
    }
}

void rtElemDrop(InstanceData* inst, std::uint32_t segment)
{
    inst->droppedElems[segment] = true;
}

void rtTableCopy(InstanceData* inst, std::uint32_t dstTable, std::uint32_t srcTable, std::uint32_t dst, std::uint32_t src,
                 std::uint32_t n)
{
    TableData* d = inst->tables[dstTable];
    TableData* s = inst->tables[srcTable];
    if (std::uint64_t(src) + n > s->size || std::uint64_t(dst) + n > d->size)
        trap(Trap::TableOutOfBounds);
    if (d != s)
        for (std::uint32_t i = 0; i < n; ++i)
            d->noteRef(s->elems[src + i]);
    if (n)
        std::memmove(d->elems + dst, s->elems + src, std::size_t(n) * sizeof(void*));
}

std::int32_t rtTableGrow(InstanceData* inst, std::uint32_t table, void* init, std::uint32_t delta)
{
    return std::int32_t(inst->tables[table]->grow(delta, init));
}

void rtTableFill(InstanceData* inst, std::uint32_t table, std::uint32_t index, void* value, std::uint32_t n)
{
    TableData* t = inst->tables[table];
    if (std::uint64_t(index) + n > t->size)
        trap(Trap::TableOutOfBounds);
    t->noteRef(value);
    std::fill(t->elems + index, t->elems + index + n, value);
}

void* rtTableGet(InstanceData* inst, std::uint32_t table, std::uint32_t index)
{
    TableData* t = inst->tables[table];
    if (index >= t->size)
        trap(Trap::TableOutOfBounds);
    return t->elems[index];
}

void rtTableSet(InstanceData* inst, std::uint32_t table, std::uint32_t index, void* value)
{
    TableData* t = inst->tables[table];
    if (index >= t->size)
        trap(Trap::TableOutOfBounds);
    t->set(index, value);
}

// ------------------------------------------------------------------ calls ---

void callHost(FuncRef* f, Val* slots)
{
    // A call back into WebAssembly from the host function gets its frames above these slots.
    ThreadState& ts = threadState();
    const std::size_t top = ts.interpTop;
    if (ts.interpStack && slots >= ts.interpStack && slots < ts.interpStack + ts.interpStackSize)
        ts.interpTop = std::size_t(slots - ts.interpStack) + std::max(f->type->params.size(), f->type->results.size());
    struct Restore
    {
        ThreadState& ts;
        std::size_t top;
        ~Restore() { ts.interpTop = top; }
    } restore{ts, top};
    (*f->host)(slots);
}

void invoke(FuncRef* f, Val* slots)
{
    if (f->host) {
        callHost(f, slots);
        return;
    }
    if (nativeCode()) {
        jitInvoke(f, slots);
        return;
    }
    ThreadState& ts = threadState();
    constexpr std::size_t kSlots = std::size_t(1) << 19;  // 4 MiB of frames
    if (!ts.interpStack) {
        ts.interpStack = new Val[kSlots];
        ts.interpStackSize = kSlots;
    }
    // The native stack the interpreter's own frames may use, set at the outermost entry (a call from a host function
    // keeps it). The lowest address of the stack is asked for once a thread: glibc's question is a system call.
    void* limit = ts.stackLimit;
    if (!limit) {
        char* l = WASM_STACK_HERE() - config().maxStack;
        if (!ts.stackLowKnown) {
            ts.stackLow = static_cast<char*>(stackLowest());
            ts.stackLowKnown = true;
        }
        if (ts.stackLow)
            l = std::max(l, ts.stackLow + 65536);
        limit = l;
    }
    struct Restore
    {
        void* limit;
        ThreadState& ts;
        std::size_t top;
        ~Restore()
        {
            ts.stackLimit = limit;
            ts.interpTop = top;
        }
    } restore{ts.stackLimit, ts, ts.interpTop};
    ts.stackLimit = limit;

    const std::size_t nparams = f->type->params.size(), nresults = f->type->results.size();
    if (ts.interpTop + nparams + nresults + 2048 > ts.interpStackSize)
        trap(Trap::StackExhausted);
    Val* frame = ts.interpStack + ts.interpTop;
    std::copy(slots, slots + nparams, frame);
    interpCall(f->instance, f->index - f->instance->module->numImportedFuncs, frame);
    std::copy(frame, frame + nresults, slots);
}

}  // namespace detail
}  // namespace wasm
