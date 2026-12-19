// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

#include "platform.hpp"

#include <atomic>
#include <cstring>
#include <mutex>
#include <new>

#include "wasm/wasm.hpp"

#if defined(_WIN32)
#include <windows.h>
#else
#include <pthread.h>
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <libkern/OSCacheControl.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <sys/ucontext.h>
#else
#include <ucontext.h>
#endif
#endif

namespace wasm {
namespace detail {

// ------------------------------------------------------------------ stack ---

void* stackLowest() noexcept
{
#if defined(_WIN32)
    ULONG_PTR low = 0, high = 0;
    GetCurrentThreadStackLimits(&low, &high);
    return reinterpret_cast<void*>(low);
#elif defined(__APPLE__)
    const pthread_t self = pthread_self();
    return static_cast<char*>(pthread_get_stackaddr_np(self)) - pthread_get_stacksize_np(self);
#elif defined(__linux__)
    pthread_attr_t attr;
    if (pthread_getattr_np(pthread_self(), &attr) != 0)
        return nullptr;
    void* low = nullptr;
    std::size_t size = 0;
    pthread_attr_getstack(&attr, &low, &size);
    pthread_attr_destroy(&attr);
    return low;
#else
    return nullptr;
#endif
}

// ------------------------------------------------------------------- code ---

#if defined(_WIN32)
namespace {
// Regions that were given back, kept for the next region of their size: a section with two views takes about 7 us to
// make. Their old code stays; nothing branches to it, as a module writes its stubs and places its code anew.
constexpr std::size_t kKeptCodeBytes = std::size_t(1) << 20;
struct KeptCode
{
    std::mutex lock;
    std::size_t count = 0;
    CodeRegion regions[8];
};
KeptCode& keptCode()
{
    static KeptCode* kept = new KeptCode();  // never destroyed: modules may be freed at exit
    return *kept;
}
}  // namespace
#endif

bool codeRegionCreate(std::size_t bytes, CodeRegion& out) noexcept
{
#if defined(_WIN32)
    if (bytes <= kKeptCodeBytes) {
        KeptCode& k = keptCode();
        std::lock_guard<std::mutex> hold(k.lock);
        for (std::size_t i = k.count; i-- > 0;) {
            if (k.regions[i].bytes == bytes) {
                out = k.regions[i];
                k.regions[i] = k.regions[--k.count];
                return true;
            }
        }
    }
    // One section with two views. The section only reserves: codeRegionCommit commits as the code fills it.
    const HANDLE section = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_EXECUTE_READWRITE | SEC_RESERVE,
                                              DWORD(std::uint64_t(bytes) >> 32), DWORD(bytes), nullptr);
    if (!section)
        return false;
    void* w = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes);
    void* x = w ? MapViewOfFile(section, FILE_MAP_READ | FILE_MAP_EXECUTE, 0, 0, bytes) : nullptr;
    CloseHandle(section);
    if (!w || !x) {
        if (w)
            UnmapViewOfFile(w);
        return false;
    }
    out.rw = static_cast<std::uint8_t*>(w);
    out.rx = static_cast<std::uint8_t*>(x);
    out.bytes = bytes;
    out.committed = 0;
    return true;
#elif defined(__APPLE__)
    // One view with MAP_JIT: on Apple silicon each thread sees it either written or run (CodeWrite around each write).
    // The hardened runtime allows this with the entitlement com.apple.security.cs.allow-jit, and kills a process that
    // runs code of the two views below.
    void* const both = mmap(nullptr, bytes, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
    if (both != MAP_FAILED) {
        out.rw = out.rx = static_cast<std::uint8_t*>(both);
        out.bytes = bytes;
        out.committed = bytes;
        return true;
    }
    // The second view is a remap of the first.
    void* w = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (w == MAP_FAILED)
        return false;
    mach_vm_address_t x = 0;
    vm_prot_t cur, max;
    if (mach_vm_remap(mach_task_self(), &x, bytes, 0, VM_FLAGS_ANYWHERE, mach_task_self(),
                      reinterpret_cast<mach_vm_address_t>(w), FALSE, &cur, &max, VM_INHERIT_NONE) != KERN_SUCCESS ||
        mprotect(reinterpret_cast<void*>(x), bytes, PROT_READ | PROT_EXEC) != 0) {
        if (x)
            munmap(reinterpret_cast<void*>(x), bytes);
        munmap(w, bytes);
        return false;
    }
    out.rw = static_cast<std::uint8_t*>(w);
    out.rx = reinterpret_cast<std::uint8_t*>(x);
    out.bytes = bytes;
    out.committed = bytes;
    return true;
#else
    // An anonymous file mapped twice.
    const int fd = memfd_create("wasm-code", MFD_CLOEXEC);
    if (fd >= 0 && ftruncate(fd, off_t(bytes)) == 0) {
        void* w = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        void* x = w != MAP_FAILED ? mmap(nullptr, bytes, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0) : MAP_FAILED;
        close(fd);
        if (w != MAP_FAILED && x != MAP_FAILED) {
            out.rw = static_cast<std::uint8_t*>(w);
            out.rx = static_cast<std::uint8_t*>(x);
            out.bytes = bytes;
            out.committed = bytes;
            return true;
        }
        if (w != MAP_FAILED)
            munmap(w, bytes);
    } else if (fd >= 0) {
        close(fd);
    }
    // No second view to be had: one that is written and run.
    void* both = mmap(nullptr, bytes, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (both == MAP_FAILED)
        return false;
    out.rw = out.rx = static_cast<std::uint8_t*>(both);
    out.bytes = bytes;
    out.committed = bytes;
    return true;
#endif
}

void codeRegionDestroy(CodeRegion& region) noexcept
{
    if (!region.rw)
        return;
#if defined(_WIN32)
    if (region.bytes <= kKeptCodeBytes) {
        KeptCode& k = keptCode();
        std::lock_guard<std::mutex> hold(k.lock);
        if (k.count < 8) {
            k.regions[k.count++] = region;
            region = CodeRegion();
            return;
        }
    }
    UnmapViewOfFile(region.rw);
    UnmapViewOfFile(region.rx);
#else
    munmap(region.rw, region.bytes);
    if (region.rx != region.rw)
        munmap(region.rx, region.bytes);
#endif
    region = CodeRegion();
}

bool codeRegionCommit(CodeRegion& region, std::size_t end) noexcept
{
    if (end <= region.committed)
        return true;
    if (end > region.bytes)
        return false;
#if defined(_WIN32)
    // In steps of 64 KiB, through the view that writes; the view that runs sees the same pages.
    std::size_t to = (end + 65535) & ~std::size_t(65535);
    if (to > region.bytes)
        to = region.bytes;
    if (!VirtualAlloc(region.rw + region.committed, to - region.committed, MEM_COMMIT, PAGE_READWRITE))
        return false;
    region.committed = to;
    return true;
#else
    return false;  // committed when made
#endif
}

#if defined(__APPLE__) && defined(__aarch64__)
namespace {
thread_local int codeWrites = 0;  // (nested writes: only the outermost one turns the protection back on)
}
CodeWrite::CodeWrite() noexcept
{
    if (codeWrites++ == 0)
        pthread_jit_write_protect_np(0);
}
CodeWrite::~CodeWrite()
{
    if (--codeWrites == 0)
        pthread_jit_write_protect_np(1);
}
#else
CodeWrite::CodeWrite() noexcept {}
CodeWrite::~CodeWrite() {}
#endif

void flushCode(void* rx, std::size_t bytes) noexcept
{
#if defined(_WIN32)
    FlushInstructionCache(GetCurrentProcess(), rx, bytes);
#elif defined(__APPLE__)
    sys_icache_invalidate(rx, bytes);
#elif defined(__GNUC__)
    __builtin___clear_cache(static_cast<char*>(rx), static_cast<char*>(rx) + bytes);
#else
    (void)rx;
    (void)bytes;
#endif
}

// --------------------------------------------------- guarded reservations ---

#if defined(_WIN32)
namespace {
// Each reservation keeps one page committed with no access, at the end of the 2 MiB that its first page is in. Windows
// frees the page table of a 2 MiB range when its last committed page goes, and makes it again at the next commit; with
// the page there, a commit and a decommit of a small memory take about 1 us in place of 5. An access of the page
// faults as one of a reserved page does. A memory that grows over it commits it for reading and writing.
constexpr std::size_t kKeptGuardRegions = 256;
constexpr std::size_t kTableSpan = std::size_t(2) << 20;
constexpr std::size_t kSentinelBytes = 4096;
struct KeptRegions
{
    std::mutex lock;
    std::size_t count = 0;
    void* base[kKeptGuardRegions];
    std::size_t bytes[kKeptGuardRegions];
};
KeptRegions& keptRegions()
{
    static KeptRegions* kept = new KeptRegions();  // never destroyed: memories may be freed at exit
    return *kept;
}
std::uint8_t* sentinelOf(void* base) noexcept
{
    return reinterpret_cast<std::uint8_t*>(((std::uintptr_t(base) | (kTableSpan - 1)) + 1) - kSentinelBytes);
}
}  // namespace

void* guardRegionTake(std::size_t bytes) noexcept
{
    KeptRegions& k = keptRegions();
    {
        std::lock_guard<std::mutex> hold(k.lock);
        for (std::size_t i = k.count; i-- > 0;) {
            if (k.bytes[i] != bytes)
                continue;
            void* const base = k.base[i];
            --k.count;
            k.base[i] = k.base[k.count];
            k.bytes[i] = k.bytes[k.count];
            return base;
        }
    }
    void* const base = VirtualAlloc(nullptr, bytes, MEM_RESERVE, PAGE_NOACCESS);
    if (base && bytes > kTableSpan)
        VirtualAlloc(sentinelOf(base), kSentinelBytes, MEM_COMMIT, PAGE_NOACCESS);  // without it, only slower
    return base;
}

bool guardRegionKeep(void* base, std::size_t bytes, std::size_t committed) noexcept
{
    KeptRegions& k = keptRegions();
    {
        std::lock_guard<std::mutex> hold(k.lock);
        if (k.count == kKeptGuardRegions)
            return false;
    }
    // The pages go back, and read as zero when they are committed again.
    if (committed && !VirtualFree(base, committed, MEM_DECOMMIT))
        return false;
    std::uint8_t* const sentinel = sentinelOf(base);
    if (bytes > kTableSpan && sentinel < static_cast<std::uint8_t*>(base) + committed)
        VirtualAlloc(sentinel, kSentinelBytes, MEM_COMMIT, PAGE_NOACCESS);
    std::lock_guard<std::mutex> hold(k.lock);
    if (k.count == kKeptGuardRegions)
        return false;
    k.base[k.count] = base;
    k.bytes[k.count] = bytes;
    ++k.count;
    return true;
}
#else
void* guardRegionTake(std::size_t) noexcept
{
    return nullptr;
}
bool guardRegionKeep(void*, std::size_t, std::size_t) noexcept
{
    return false;
}
#endif

// ----------------------------------------------------------------- faults ---

namespace {

// Read by the fault handler, so with no lock: a slot is free while its size is 0. The slots are in blocks; a block is
// added when all are taken and is never given back (the handler may be reading it), so the table is as large as the
// most ranges there were at one time.
struct Range
{
    std::atomic<std::uintptr_t> base{0};
    std::atomic<std::size_t> bytes{0};
};
constexpr std::size_t kBlockRanges = 1024;
struct RangeBlock
{
    Range slots[kBlockRanges];
    std::atomic<RangeBlock*> next{nullptr};
    std::size_t used = 0;  ///< with the lock
};
RangeBlock gCodeRanges, gMemoryRanges;
std::atomic_flag gRangeLock = ATOMIC_FLAG_INIT;
void (*gOnFault)(int) = nullptr;

bool inRanges(const RangeBlock* block, std::uintptr_t at) noexcept
{
    for (; block; block = block->next.load(std::memory_order_acquire)) {
        for (std::size_t i = 0; i < kBlockRanges; ++i) {
            const std::size_t bytes = block->slots[i].bytes.load(std::memory_order_acquire);
            if (bytes && at - block->slots[i].base.load(std::memory_order_relaxed) < bytes)
                return true;
        }
    }
    return false;
}

bool isWasmFault(std::uintptr_t pc, std::uintptr_t address) noexcept
{
    return inRanges(&gCodeRanges, pc) && inRanges(&gMemoryRanges, address);
}

#if !defined(_WIN32)
struct sigaction gOldSegv, gOldBus;

void onSignal(int sig, siginfo_t* info, void* raw)
{
    ucontext_t* uc = static_cast<ucontext_t*>(raw);
#if defined(__aarch64__) && defined(__APPLE__)
    std::uintptr_t pc = std::uintptr_t(arm_thread_state64_get_pc(uc->uc_mcontext->__ss));
#elif defined(__aarch64__)
    std::uintptr_t pc = std::uintptr_t(uc->uc_mcontext.pc);
#elif defined(__x86_64__) && defined(__APPLE__)
    std::uintptr_t pc = std::uintptr_t(uc->uc_mcontext->__ss.__rip);
#elif defined(__x86_64__)
    std::uintptr_t pc = std::uintptr_t(uc->uc_mcontext.gregs[REG_RIP]);
#else
    std::uintptr_t pc = 0;
#endif
    if (isWasmFault(pc, std::uintptr_t(info->si_addr))) {
        // Continue in the trap routine, with the trap as its argument. It unwinds to where WebAssembly was entered.
        const std::uintptr_t to = std::uintptr_t(reinterpret_cast<void*>(gOnFault));
        const std::uintptr_t trap = std::uintptr_t(Trap::MemoryOutOfBounds);
#if defined(__aarch64__) && defined(__APPLE__)
        arm_thread_state64_set_pc_fptr(uc->uc_mcontext->__ss, reinterpret_cast<void*>(to));
        uc->uc_mcontext->__ss.__x[0] = trap;
#elif defined(__aarch64__)
        uc->uc_mcontext.pc = to;
        uc->uc_mcontext.regs[0] = trap;
#elif defined(__x86_64__) && defined(__APPLE__)
        uc->uc_mcontext->__ss.__rip = to;
        uc->uc_mcontext->__ss.__rdi = trap;
        uc->uc_mcontext->__ss.__rsp = (uc->uc_mcontext->__ss.__rsp & ~std::uintptr_t(15)) - 8;
#elif defined(__x86_64__)
        uc->uc_mcontext.gregs[REG_RIP] = greg_t(to);
        uc->uc_mcontext.gregs[REG_RDI] = greg_t(trap);
        uc->uc_mcontext.gregs[REG_RSP] = greg_t((std::uintptr_t(uc->uc_mcontext.gregs[REG_RSP]) & ~std::uintptr_t(15)) - 8);
#endif
        return;
    }
    // Not ours: the handler that was there before, or the default action.
    const struct sigaction& old = sig == SIGSEGV ? gOldSegv : gOldBus;
    if (old.sa_flags & SA_SIGINFO) {
        old.sa_sigaction(sig, info, raw);
    } else if (old.sa_handler == SIG_DFL || old.sa_handler == SIG_IGN) {
        sigaction(sig, &old, nullptr);  // the instruction faults again, into the default action
    } else {
        old.sa_handler(sig);
    }
}
#else
LONG CALLBACK onException(EXCEPTION_POINTERS* info)
{
    const EXCEPTION_RECORD* record = info->ExceptionRecord;
    if (record->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || record->NumberParameters < 2)
        return EXCEPTION_CONTINUE_SEARCH;
    CONTEXT* ctx = info->ContextRecord;
#if defined(_M_ARM64) || defined(__aarch64__)
    if (!isWasmFault(std::uintptr_t(ctx->Pc), std::uintptr_t(record->ExceptionInformation[1])))
        return EXCEPTION_CONTINUE_SEARCH;
    ctx->Pc = std::uintptr_t(reinterpret_cast<void*>(gOnFault));
    ctx->X0 = std::uintptr_t(Trap::MemoryOutOfBounds);
#else
    if (!isWasmFault(std::uintptr_t(ctx->Rip), std::uintptr_t(record->ExceptionInformation[1])))
        return EXCEPTION_CONTINUE_SEARCH;
    ctx->Rip = std::uintptr_t(reinterpret_cast<void*>(gOnFault));
    ctx->Rcx = std::uintptr_t(Trap::MemoryOutOfBounds);
    ctx->Rsp = (ctx->Rsp & ~std::uintptr_t(15)) - 8;
#endif
    return EXCEPTION_CONTINUE_EXECUTION;
}
#endif

}  // namespace

bool installFaultHandler(void (*onFault)(int)) noexcept
{
    static std::atomic<int> state{0};  // 1 installed, 2 unavailable
    int s = state.load();
    if (s)
        return s == 1;
    gOnFault = onFault;
#if defined(_WIN32)
    const bool ok = AddVectoredExceptionHandler(1, onException) != nullptr;
#elif defined(__aarch64__) || defined(__x86_64__)
    struct sigaction sa;
    std::memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = onSignal;
    sa.sa_flags = SA_SIGINFO | SA_NODEFER | SA_ONSTACK;
    sigemptyset(&sa.sa_mask);
    const bool ok = sigaction(SIGSEGV, &sa, &gOldSegv) == 0 && sigaction(SIGBUS, &sa, &gOldBus) == 0;
#else
    const bool ok = false;
#endif
    state.store(ok ? 1 : 2);
    return ok;
}

bool faultRangeAdd(bool code, const void* base, std::size_t bytes) noexcept
{
    RangeBlock* const first = code ? &gCodeRanges : &gMemoryRanges;
    RangeBlock* spare = nullptr;
    for (;;) {
        while (gRangeLock.test_and_set(std::memory_order_acquire)) {
        }
        RangeBlock* last = first;
        for (RangeBlock* block = first; block; block = block->next.load(std::memory_order_relaxed)) {
            last = block;
            if (block->used == kBlockRanges)
                continue;
            for (std::size_t i = 0; i < kBlockRanges; ++i) {
                if (block->slots[i].bytes.load(std::memory_order_relaxed) == 0) {
                    block->slots[i].base.store(std::uintptr_t(base), std::memory_order_relaxed);
                    block->slots[i].bytes.store(bytes, std::memory_order_release);
                    ++block->used;
                    gRangeLock.clear(std::memory_order_release);
                    delete spare;
                    return true;
                }
            }
        }
        if (spare) {
            last->next.store(spare, std::memory_order_release);
            spare = nullptr;
            gRangeLock.clear(std::memory_order_release);
            continue;
        }
        // Every slot is taken: one more block, made with the lock not held.
        gRangeLock.clear(std::memory_order_release);
        spare = new (std::nothrow) RangeBlock();
        if (!spare)
            return false;
    }
}

void faultRangeRemove(bool code, const void* base) noexcept
{
    while (gRangeLock.test_and_set(std::memory_order_acquire)) {
    }
    for (RangeBlock* block = code ? &gCodeRanges : &gMemoryRanges; block; block = block->next.load(std::memory_order_relaxed)) {
        if (!block->used)
            continue;
        for (std::size_t i = 0; i < kBlockRanges; ++i) {
            if (block->slots[i].bytes.load(std::memory_order_relaxed) && block->slots[i].base.load(std::memory_order_relaxed) == std::uintptr_t(base)) {
                block->slots[i].bytes.store(0, std::memory_order_release);
                --block->used;
                gRangeLock.clear(std::memory_order_release);
                return;
            }
        }
    }
    gRangeLock.clear(std::memory_order_release);
}

}  // namespace detail
}  // namespace wasm
