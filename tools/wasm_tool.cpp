// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// wasm: the command line tool.
//   wasm validate FILE...            prints "ok" or the error for each file; exit 1 when any is invalid
//   wasm invoke FILE NAME [ARG...]   instantiates FILE (it must import nothing) and calls the export NAME; an integer
//                                    argument is decimal, a float decimal or 0x and its bits; prints each result as
//                                    its type and its bits in hex
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "wasm/wasm.hpp"

static bool readFile(const char* path, std::vector<char>& out)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
        return false;
    out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return true;
}

static int invoke(int argc, char** argv)
{
    std::vector<char> bytes;
    if (!readFile(argv[2], bytes)) {
        std::fprintf(stderr, "%s: cannot read\n", argv[2]);
        return 2;
    }
    try {
        auto module = wasm::Module::compile(bytes.data(), bytes.size());
        auto instance = wasm::Instance::create(module, {});
        auto fn = instance->exportedFunction(argv[3]);
        if (!fn) {
            std::fprintf(stderr, "no exported function %s\n", argv[3]);
            return 2;
        }
        const wasm::FuncType& type = fn->type();
        if (std::size_t(argc - 4) != type.params.size()) {
            std::fprintf(stderr, "%s takes %zu arguments\n", argv[3], type.params.size());
            return 2;
        }
        std::vector<wasm::Val> slots(std::max(type.params.size(), type.results.size()) + 1);
        for (std::size_t i = 0; i < type.params.size(); ++i) {
            const char* s = argv[4 + i];
            const bool bits = s[0] == '0' && s[1] == 'x';
            switch (type.params[i]) {
                case wasm::ValType::I32: slots[i] = wasm::Val::fromI32(std::int32_t(std::strtoll(s, nullptr, 0))); break;
                case wasm::ValType::I64: slots[i].u64 = s[0] == '-' ? std::uint64_t(std::strtoll(s, nullptr, 0)) : std::strtoull(s, nullptr, 0); break;
                case wasm::ValType::F32:
                    if (bits)
                        slots[i].u64 = std::uint32_t(std::strtoul(s, nullptr, 16));
                    else
                        slots[i] = wasm::Val::fromF32(std::strtof(s, nullptr));
                    break;
                case wasm::ValType::F64:
                    if (bits)
                        slots[i].u64 = std::strtoull(s, nullptr, 16);
                    else
                        slots[i] = wasm::Val::fromF64(std::strtod(s, nullptr));
                    break;
                default: slots[i].u64 = 0; break;
            }
        }
        fn->callInPlace(slots.data());
        for (std::size_t i = 0; i < type.results.size(); ++i) {
            const bool narrow = type.results[i] == wasm::ValType::I32 || type.results[i] == wasm::ValType::F32;
            std::printf("%s:%llx\n", wasm::toString(type.results[i]),
                        static_cast<unsigned long long>(narrow ? slots[i].u32 : slots[i].u64));
        }
        return 0;
    } catch (const wasm::Error& e) {
        std::printf("error:%s\n", e.what());
        return 1;
    }
}

int main(int argc, char** argv)
{
    // Options before the command: --interpreter, --explicit (bounds checks in the code), --eager, --no-inline.
    wasm::Config config;
    while (argc >= 2 && argv[1][0] == '-') {
        if (std::strcmp(argv[1], "--interpreter") == 0)
            config.backend = wasm::Config::Backend::Interpreter;
        else if (std::strcmp(argv[1], "--explicit") == 0)
            config.bounds = wasm::Config::Bounds::Explicit;
        else if (std::strcmp(argv[1], "--eager") == 0)
            config.eager = true;
        else if (std::strcmp(argv[1], "--no-inline") == 0)
            config.inlining = false;
        else
            break;
        ++argv;
        --argc;
    }
    wasm::configure(config);

    if (argc >= 3 && std::strcmp(argv[1], "validate") == 0) {
        int status = 0;
        for (int i = 2; i < argc; ++i) {
            std::vector<char> bytes;
            if (!readFile(argv[i], bytes)) {
                std::printf("%s: cannot read\n", argv[i]);
                status = 2;
                continue;
            }
            std::string message;
            if (wasm::Module::validate(bytes.data(), bytes.size(), &message)) {
                std::printf("%s: ok\n", argv[i]);
            } else {
                std::printf("%s: %s\n", argv[i], message.c_str());
                status = status ? status : 1;
            }
        }
        return status;
    }
    if (argc >= 4 && std::strcmp(argv[1], "invoke") == 0)
        return invoke(argc, argv);
    std::fprintf(stderr, "usage: wasm validate FILE...\n       wasm invoke FILE NAME [ARG...]\n");
    return 2;
}
