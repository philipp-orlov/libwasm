# libwasm: a WebAssembly engine to embed. See README.md.
cmake_minimum_required(VERSION 3.16)
project(libwasm VERSION 0.1.0 LANGUAGES CXX)

option(WASM_BUILD_TESTS "Build the test suites" ON)
option(WASM_BUILD_TOOLS "Build the wasm command line tool" ON)
option(WASM_ENABLE_JIT "Compile the native code generators (arm64, x86-64); OFF builds the interpreter only" ON)
option(WASM_ENABLE_ASAN "Build with address+undefined sanitizers" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ---- libcore ------------------------------------------------------------------
# The virtual memory calls and the build flags are libcore's: the git submodule in deps/ by default, ignored when the
# including project already provides the targets.
if(WASM_ENABLE_ASAN AND NOT MSVC)
    set(CORE_SANITIZE "address,undefined" CACHE STRING "" FORCE)
endif()
set(WASM_LIBCORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/deps/libcore" CACHE PATH "Source directory of libcore")
if(NOT EXISTS "${WASM_LIBCORE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "${WASM_LIBCORE_DIR} is empty. Run: git submodule update --init")
endif()
list(APPEND CMAKE_MODULE_PATH "${WASM_LIBCORE_DIR}/buildkit/cmake")
include(CoreSanitize)   # before libcore, so that it builds with the same sanitizers
if(NOT TARGET core::sys)
    set(CORE_BUILD_TESTS OFF CACHE BOOL "")
    add_subdirectory("${WASM_LIBCORE_DIR}" libcore)
endif()
include(CoreCompiler)

if(NOT MSVC)
    add_compile_options(-ffunction-sections -fdata-sections)
endif()

set(WASM_SOURCES
    src/decode.cpp
    src/validate.cpp
    src/build.cpp
    src/regalloc.cpp
    src/interp.cpp
    src/lifetime.cpp
    src/runtime.cpp
    src/platform.cpp
    src/arm64/codegen.cpp
    src/x64/codegen.cpp
    src/api.cpp
)

add_library(wasm STATIC ${WASM_SOURCES})
add_library(wasm::wasm ALIAS wasm)
target_include_directories(wasm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(wasm PUBLIC core::sys core::base)
target_compile_definitions(wasm PRIVATE WASM_VERSION="${PROJECT_VERSION}" WASM_ENABLE_JIT=$<BOOL:${WASM_ENABLE_JIT}>)
core_target_defaults(wasm)
find_package(Threads REQUIRED)
target_link_libraries(wasm PUBLIC Threads::Threads)

# ---- the JavaScript API (optional) ------------------------------------------------------------------------------
# wasm::js: the WebAssembly object of JavaScript for a libscript context (include/wasm/js.hpp). Made when the including
# project has libscript (the target script::script) before it adds libwasm.
if(TARGET script::script)
    set(WASM_JS_EMBED ${CMAKE_CURRENT_BINARY_DIR}/generated/webassembly_js.cpp)
    add_custom_command(OUTPUT ${WASM_JS_EMBED}
        COMMAND ${CMAKE_COMMAND} -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/src/js/webassembly.js -DOUTPUT=${WASM_JS_EMBED}
                -DSYMBOL=kWebAssemblyScript -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed.cmake
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/js/webassembly.js ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed.cmake)
    add_library(wasm_js STATIC src/js/natives.cpp ${WASM_JS_EMBED})
    add_library(wasm::js ALIAS wasm_js)
    target_link_libraries(wasm_js PUBLIC wasm::wasm script::script)
    target_compile_features(wasm_js PUBLIC cxx_std_20)
    core_target_defaults(wasm_js)
endif()

if(WASM_BUILD_TOOLS)
    add_executable(wasm_tool tools/wasm_tool.cpp)
    set_target_properties(wasm_tool PROPERTIES OUTPUT_NAME wasm)
    target_link_libraries(wasm_tool PRIVATE wasm::wasm)
    core_target_defaults(wasm_tool)
endif()

if(WASM_BUILD_TESTS AND CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    enable_testing()
    add_executable(spec_runner tests/spec_runner.cpp)
    target_link_libraries(spec_runner PRIVATE wasm::wasm)
    core_target_defaults(spec_runner)
    add_executable(lifetime_test tests/lifetime_test.cpp)
    target_link_libraries(lifetime_test PRIVATE wasm::wasm)
    core_target_defaults(lifetime_test)
    add_test(NAME wasm.lifetime COMMAND lifetime_test)
    add_test(NAME wasm.lifetime.interpreter COMMAND lifetime_test --interpreter)
endif()
