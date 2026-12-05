// Copyright (c) 2026 Philipp Orlov
// SPDX-License-Identifier: Apache-2.0

// Runs the commands of the specification's test scripts, as tests/spec/wast2json.js writes them (the JSON of wabt's
// wast2json): spec_runner [--interpreter] [--explicit] [--eager] [--no-inline] FILE.json... One line for each file: passed, failed, skipped.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "wasm/wasm.hpp"

namespace {

// ------------------------------------------------------------------- JSON ---

struct Json
{
    enum Kind { Null, String, Number, Array, Object } kind = Null;
    std::string text;  // a string, or the digits of a number
    std::vector<Json> items;
    std::vector<std::pair<std::string, Json>> members;

    const Json* find(const char* key) const
    {
        for (const auto& m : members)
            if (m.first == key)
                return &m.second;
        return nullptr;
    }
    const std::string& str(const char* key) const
    {
        static const std::string none;
        const Json* j = find(key);
        return j ? j->text : none;
    }
};

struct Parser
{
    const char* p;
    void space()
    {
        while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')
            ++p;
    }
    std::string string()
    {
        std::string out;
        ++p;
        while (*p != '"') {
            if (*p == '\\') {
                ++p;
                switch (*p) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'r': out += '\r'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'u': {
                        const unsigned code = unsigned(std::strtoul(std::string(p + 1, 4).c_str(), nullptr, 16));
                        p += 4;
                        if (code < 0x80) {
                            out += char(code);
                        } else if (code < 0x800) {
                            out += char(0xC0 | code >> 6);
                            out += char(0x80 | (code & 0x3F));
                        } else {
                            out += char(0xE0 | code >> 12);
                            out += char(0x80 | ((code >> 6) & 0x3F));
                            out += char(0x80 | (code & 0x3F));
                        }
                        break;
                    }
                    default: out += *p;
                }
                ++p;
            } else {
                out += *p++;
            }
        }
        ++p;
        return out;
    }
    Json value()
    {
        space();
        Json j;
        if (*p == '"') {
            j.kind = Json::String;
            j.text = string();
        } else if (*p == '[') {
            j.kind = Json::Array;
            ++p;
            for (space(); *p != ']'; space()) {
                j.items.push_back(value());
                space();
                if (*p == ',')
                    ++p;
            }
            ++p;
        } else if (*p == '{') {
            j.kind = Json::Object;
            ++p;
            for (space(); *p != '}'; space()) {
                std::string key = string();
                space();
                ++p;  // the colon
                j.members.emplace_back(std::move(key), value());
                space();
                if (*p == ',')
                    ++p;
            }
            ++p;
        } else {
            j.kind = Json::Number;
            while (*p && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n')
                j.text += *p++;
        }
        return j;
    }
};

bool readFile(const std::string& path, std::string& out)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
        return false;
    out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return true;
}

// ------------------------------------------------------------------ state ---

using wasm::Val;
using wasm::ValType;

std::shared_ptr<wasm::Instance> makeSpectest(std::map<std::string, wasm::Extern>& out)
{
    const auto fn = [&](const char* name, std::vector<ValType> params) {
        wasm::FuncType t;
        t.params = std::move(params);
        out[name] = wasm::Function::create(t, [](Val*) {});
    };
    fn("print", {});
    fn("print_i32", {ValType::I32});
    fn("print_i64", {ValType::I64});
    fn("print_f32", {ValType::F32});
    fn("print_f64", {ValType::F64});
    fn("print_i32_f32", {ValType::I32, ValType::F32});
    fn("print_f64_f64", {ValType::F64, ValType::F64});
    out["global_i32"] = wasm::Global::create({ValType::I32, false}, Val::fromI32(666));
    out["global_i64"] = wasm::Global::create({ValType::I64, false}, Val::fromI64(666));
    out["global_f32"] = wasm::Global::create({ValType::F32, false}, Val::fromF32(666.6f));
    out["global_f64"] = wasm::Global::create({ValType::F64, false}, Val::fromF64(666.6));
    wasm::TableType table;
    table.limits.min = 10;
    table.limits.max = 20;
    table.limits.hasMax = true;
    out["table"] = wasm::Table::create(table);
    wasm::MemoryType memory;
    memory.limits.min = 1;
    memory.limits.max = 2;
    memory.limits.hasMax = true;
    out["memory"] = wasm::Memory::create(memory);
    return nullptr;
}

struct Runner
{
    std::string dir;
    std::map<std::string, wasm::Extern> spectest;
    std::map<std::string, std::shared_ptr<wasm::Instance>> registered, named;
    std::map<std::string, std::shared_ptr<wasm::Module>> definitions;
    std::shared_ptr<wasm::Instance> current;
    std::shared_ptr<wasm::Module> currentDefinition;
    int passed = 0, failed = 0, skipped = 0;
    bool verbose = false;

    std::shared_ptr<wasm::Module> compile(const std::string& filename)
    {
        std::string bytes;
        if (!readFile(dir + filename, bytes))
            throw std::runtime_error("cannot read " + filename);
        return wasm::Module::compile(bytes.data(), bytes.size());
    }

    std::shared_ptr<wasm::Instance> instantiate(const std::shared_ptr<wasm::Module>& module)
    {
        std::vector<wasm::Extern> imports;
        for (const wasm::ImportType& want : module->imports()) {
            wasm::Extern e;
            bool found = false;
            if (want.module == "spectest") {
                const auto it = spectest.find(want.name);
                if (it != spectest.end()) {
                    e = it->second;
                    found = true;
                }
            } else {
                const auto it = registered.find(want.module);
                if (it != registered.end()) {
                    e = it->second->exported(want.name);
                    found = e.function || e.table || e.memory || e.global;
                }
            }
            if (!found)
                throw wasm::Error(wasm::Error::Kind::Link, "unknown import " + want.module + "." + want.name);
            imports.push_back(std::move(e));
        }
        return wasm::Instance::create(module, imports);
    }

    static Val parseValue(const Json& v)
    {
        const std::string& type = v.str("type");
        const std::string& text = v.str("value");
        if (type == "externref" || type == "funcref" || type == "refnull") {
            if (text == "null" || text.empty())
                return Val::fromRef(nullptr);
            return Val::fromRef(reinterpret_cast<void*>(std::uintptr_t(std::strtoull(text.c_str(), nullptr, 10) + 1)));
        }
        Val out;
        out.u64 = std::strtoull(text.c_str(), nullptr, 10);
        return out;
    }

    static bool matches(const Json& want, Val got)
    {
        const std::string& type = want.str("type");
        const std::string& text = want.str("value");
        if (type == "i32")
            return got.u32 == std::uint32_t(std::strtoull(text.c_str(), nullptr, 10));
        if (type == "i64")
            return got.u64 == std::strtoull(text.c_str(), nullptr, 10);
        if (type == "f32") {
            if (text == "nan:canonical")
                return (got.u32 & 0x7FFFFFFFu) == 0x7FC00000u;
            if (text == "nan:arithmetic")
                return (got.u32 & 0x7FC00000u) == 0x7FC00000u;
            return got.u32 == std::uint32_t(std::strtoull(text.c_str(), nullptr, 10));
        }
        if (type == "f64") {
            if (text == "nan:canonical")
                return (got.u64 & 0x7FFFFFFFFFFFFFFFull) == 0x7FF8000000000000ull;
            if (text == "nan:arithmetic")
                return (got.u64 & 0x7FF8000000000000ull) == 0x7FF8000000000000ull;
            return got.u64 == std::strtoull(text.c_str(), nullptr, 10);
        }
        if (text == "null")
            return got.ref == nullptr;
        if (text.empty())
            return got.ref != nullptr;
        return got.ref == parseValue(want).ref;
    }

    std::vector<Val> act(const Json& action)
    {
        std::shared_ptr<wasm::Instance> instance = current;
        if (const Json* module = action.find("module")) {
            const auto it = named.find(module->text);
            instance = it == named.end() ? nullptr : it->second;
        }
        if (!instance)
            throw std::runtime_error("no instance for the action");
        const std::string& field = action.str("field");
        if (action.str("type") == "get") {
            const wasm::Extern e = instance->exported(field);
            if (!e.global)
                throw std::runtime_error("no global " + field);
            return {e.global->get()};
        }
        const auto fn = instance->exportedFunction(field);
        if (!fn)
            throw std::runtime_error("no function " + field);
        const wasm::FuncType& type = fn->type();
        std::vector<Val> slots(std::max<std::size_t>(std::max(type.params.size(), type.results.size()), 1));
        const Json* args = action.find("args");
        if ((args ? args->items.size() : 0) != type.params.size())
            throw std::runtime_error("wrong number of arguments for " + field);
        for (std::size_t i = 0; i < type.params.size(); ++i)
            slots[i] = parseValue(args->items[i]);
        fn->callInPlace(slots.data());
        slots.resize(type.results.size());
        return slots;
    }

    void fail(const Json& command, const std::string& why)
    {
        ++failed;
        std::printf("  line %s: %s: %s\n", command.str("line").c_str(), command.str("type").c_str(), why.c_str());
    }

    void run(const Json& command)
    {
        const std::string& type = command.str("type");
        const std::string& filename = command.str("filename");
        const bool text = filename.size() > 4 && filename.compare(filename.size() - 4, 4, ".wat") == 0;
        if (type == "skip" || text) {
            ++skipped;
            return;
        }
        if (type == "module" || type == "module_definition" || type == "module_instance") {
            try {
                if (type == "module_instance") {
                    current = instantiate(definitions.at(command.str("module")));
                } else {
                    currentDefinition = compile(filename);
                    if (type == "module_definition") {
                        if (command.find("name"))
                            definitions[command.str("name")] = currentDefinition;
                        ++passed;
                        return;
                    }
                    current = instantiate(currentDefinition);
                }
                if (command.find("name"))
                    named[command.str("name")] = current;
                ++passed;
            } catch (const std::exception& e) {
                current = nullptr;
                fail(command, e.what());
            }
            return;
        }
        if (type == "register") {
            const Json* name = command.find("name");
            registered[command.str("as")] = name ? named[name->text] : current;
            ++passed;
            return;
        }
        if (type == "action" || type == "assert_return") {
            try {
                const std::vector<Val> got = act(*command.find("action"));
                if (type == "assert_return") {
                    const Json* expected = command.find("expected");
                    const std::size_t count = expected ? expected->items.size() : 0;
                    if (count != got.size())
                        return fail(command, "wrong number of results");
                    for (std::size_t i = 0; i < count; ++i)
                        if (!matches(expected->items[i], got[i])) {
                            char buffer[96];
                            std::snprintf(buffer, sizeof buffer, "result %zu is %llx, expected %s", i, static_cast<unsigned long long>(got[i].u64),
                                          expected->items[i].str("value").c_str());
                            return fail(command, buffer);
                        }
                }
                ++passed;
            } catch (const std::exception& e) {
                fail(command, e.what());
            }
            return;
        }
        if (type == "assert_trap" || type == "assert_exhaustion") {
            try {
                if (const Json* action = command.find("action"))
                    act(*action);
                else
                    instantiate(compile(filename));
                fail(command, "no trap");
            } catch (const wasm::Error& e) {
                if (e.kind() == wasm::Error::Kind::Trap)
                    ++passed;
                else
                    fail(command, e.what());
            } catch (const std::exception& e) {
                fail(command, e.what());
            }
            return;
        }
        if (type == "assert_invalid" || type == "assert_malformed") {
            std::string bytes;
            if (!readFile(dir + filename, bytes))
                return fail(command, "cannot read " + filename);
            if (wasm::Module::validate(bytes.data(), bytes.size()))
                fail(command, "the module was accepted (" + command.str("text") + ")");
            else
                ++passed;
            return;
        }
        if (type == "assert_unlinkable" || type == "assert_uninstantiable") {
            const wasm::Error::Kind want = type == "assert_unlinkable" ? wasm::Error::Kind::Link : wasm::Error::Kind::Trap;
            try {
                instantiate(compile(filename));
                fail(command, "the module was instantiated");
            } catch (const wasm::Error& e) {
                if (e.kind() == want)
                    ++passed;
                else
                    fail(command, e.what());
            } catch (const std::exception& e) {
                fail(command, e.what());
            }
            return;
        }
        fail(command, "unknown command");
    }
};

}  // namespace

int main(int argc, char** argv)
{
    wasm::Config config;
    int first = 1;
    for (; first < argc && argv[first][0] == '-'; ++first) {
        if (std::strcmp(argv[first], "--interpreter") == 0)
            config.backend = wasm::Config::Backend::Interpreter;
        else if (std::strcmp(argv[first], "--explicit") == 0)
            config.bounds = wasm::Config::Bounds::Explicit;
        else if (std::strcmp(argv[first], "--eager") == 0)
            config.eager = true;
        else if (std::strcmp(argv[first], "--no-inline") == 0)
            config.inlining = false;
    }
    wasm::configure(config);
    int failures = 0;
    for (int i = first; i < argc; ++i) {
        const std::string path = argv[i];
        std::string text;
        if (!readFile(path, text)) {
            std::printf("%s: cannot read\n", path.c_str());
            ++failures;
            continue;
        }
        Parser parser{text.c_str()};
        const Json root = parser.value();
        Runner runner;
        const std::size_t slash = path.find_last_of('/');
        runner.dir = slash == std::string::npos ? "" : path.substr(0, slash + 1);
        makeSpectest(runner.spectest);
        std::printf("%s\n", path.c_str() + (slash == std::string::npos ? 0 : slash + 1));
        std::fflush(stdout);
        if (const Json* commands = root.find("commands"))
            for (const Json& command : commands->items)
                runner.run(command);
        std::printf("%s: %d passed, %d failed, %d skipped\n", path.c_str() + (slash == std::string::npos ? 0 : slash + 1), runner.passed,
                    runner.failed, runner.skipped);
        failures += runner.failed;
    }
    return failures ? 1 : 0;
}
