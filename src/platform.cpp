// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

#include "platform.hpp"

#include <atomic>
#include <cstring>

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

bool codeRegionCreate(std::size_t bytes, CodeRegion& out) noexcept
{
#if defined(_WIN32)
    // One section with two views.
    const HANDLE section = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_EXECUTE_READWRITE,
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
    return true;
#elif defined(__APPLE__)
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
    return true;
#endif
}

void codeRegionDestroy(CodeRegion& region) noexcept
{
    if (!region.rw)
        return;
#if defined(_WIN32)
    UnmapViewOfFile(region.rw);
    UnmapViewOfFile(region.rx);
#else
    munmap(region.rw, region.bytes);
    if (region.rx != region.rw)
        munmap(region.rx, region.bytes);
#endif
    region = CodeRegion();
}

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

// ----------------------------------------------------------------- faults ---

namespace {

// Read by the fault handler, so with no lock: a slot is free while its size is 0.
struct Range
{
    std::atomic<std::uintptr_t> base{0};
    std::atomic<std::size_t> bytes{0};
};
constexpr std::size_t kRanges = 4096;
Range gCodeRanges[kRanges];
Range gMemoryRanges[kRanges];
std::atomic_flag gRangeLock = ATOMIC_FLAG_INIT;
void (*gOnFault)(int) = nullptr;

bool inRanges(const Range* ranges, std::uintptr_t at) noexcept
{
    for (std::size_t i = 0; i < kRanges; ++i) {
        const std::size_t bytes = ranges[i].bytes.load(std::memory_order_acquire);
        if (bytes && at - ranges[i].base.load(std::memory_order_relaxed) < bytes)
            return true;
    }
    return false;
}

bool isWasmFault(std::uintptr_t pc, std::uintptr_t address) noexcept
{
    return inRanges(gCodeRanges, pc) && inRanges(gMemoryRanges, address);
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
    Range* ranges = code ? gCodeRanges : gMemoryRanges;
    while (gRangeLock.test_and_set(std::memory_order_acquire)) {
    }
    bool added = false;
    for (std::size_t i = 0; i < kRanges && !added; ++i) {
        if (ranges[i].bytes.load(std::memory_order_relaxed) == 0) {
            ranges[i].base.store(std::uintptr_t(base), std::memory_order_relaxed);
            ranges[i].bytes.store(bytes, std::memory_order_release);
            added = true;
        }
    }
    gRangeLock.clear(std::memory_order_release);
    return added;
}

void faultRangeRemove(bool code, const void* base) noexcept
{
    Range* ranges = code ? gCodeRanges : gMemoryRanges;
    while (gRangeLock.test_and_set(std::memory_order_acquire)) {
    }
    for (std::size_t i = 0; i < kRanges; ++i) {
        if (ranges[i].bytes.load(std::memory_order_relaxed) && ranges[i].base.load(std::memory_order_relaxed) == std::uintptr_t(base)) {
            ranges[i].bytes.store(0, std::memory_order_release);
            break;
        }
    }
    gRangeLock.clear(std::memory_order_release);
}

}  // namespace detail
}  // namespace wasm
