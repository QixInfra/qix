# Parser fuzz targets. Reached only with -DTND_BUILD_FUZZERS=ON (root CMakeLists.txt).
#
# Each target is one fuzz_<name>.cpp that defines LLVMFuzzerTestOneInput, with its seed inputs in
# corpus/fuzz_<name>/. A crashing input that was fixed stays there as crash-<what>, so every later
# run replays it. `ctest -L fuzz` is the smoke run: each target replays its corpus and then fuzzes
# for TND_FUZZ_SMOKE_SECONDS, or TND_FUZZ_SMOKE_RUNS inputs, whichever ends first.
set(TND_FUZZ_SMOKE_SECONDS 20 CACHE STRING "Seconds each fuzz target runs under `ctest -L fuzz`")
set(TND_FUZZ_SMOKE_RUNS 200000 CACHE STRING "Most inputs each fuzz target runs under `ctest -L fuzz`")

set(_tnd_fuzz_driver "")
if(TND_FUZZ_ENGINE_RESOLVED STREQUAL "standalone")
    set(_tnd_fuzz_driver standalone_driver.cpp)
endif()

add_custom_target(fuzzers)

# tnd_add_fuzzer(<name> <library>...): the executable, and its smoke test.
function(tnd_add_fuzzer name)
    add_executable(${name} ${name}.cpp ${_tnd_fuzz_driver})
    target_include_directories(${name} PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)
    target_link_libraries(${name} PRIVATE ${ARGN} ${CMAKE_DL_LIBS})
    if(TND_FUZZ_ENGINE_RESOLVED STREQUAL "libfuzzer")
        target_link_options(${name} PRIVATE -fsanitize=fuzzer)
    endif()
    tnd_pin_cxx11_abi(${name})
    add_dependencies(fuzzers ${name})
    # libFuzzer writes the inputs it finds to the first directory and a crash to the artifact
    # prefix. Both are in the build tree, so a run never changes the checked-in corpus.
    set(_found ${CMAKE_CURRENT_BINARY_DIR}/found/${name})
    set(_crashes ${CMAKE_CURRENT_BINARY_DIR}/crashes/${name})
    file(MAKE_DIRECTORY ${_found} ${_crashes})
    add_test(NAME fuzz_smoke.${name}
        COMMAND ${name}
            -runs=${TND_FUZZ_SMOKE_RUNS} -max_total_time=${TND_FUZZ_SMOKE_SECONDS}
            -timeout=25 -max_len=8192 -artifact_prefix=${_crashes}/
            ${_found} ${CMAKE_CURRENT_SOURCE_DIR}/corpus/${name})
    math(EXPR _limit "${TND_FUZZ_SMOKE_SECONDS} * 4 + 120")
    set_tests_properties(fuzz_smoke.${name} PROPERTIES LABELS fuzz TIMEOUT ${_limit})
endfunction()

# The list below is published in SECURITY.md ("Fuzzed parsers"). Keep the two in step.
tnd_add_fuzzer(fuzz_request_body tnd_server_engine)
tnd_add_fuzzer(fuzz_structured_output tnd_server_engine)
tnd_add_fuzzer(fuzz_chat_template tnd_server_core)
tnd_add_fuzzer(fuzz_tool_calls tnd_server_core)
tnd_add_fuzzer(fuzz_tokenizer_files tnd_paged_core)
tnd_add_fuzzer(fuzz_plugin_file tnd_paged_core nlohmann_json::nlohmann_json)
tnd_add_fuzzer(fuzz_tp_frame tnd_paged_core)
tnd_add_fuzzer(fuzz_rank_mesh tnd_paged_core)
tnd_add_fuzzer(fuzz_node_router tnd_node_router)
# The router calls the plugin host; tnd-node-router compiles it in the same way.
target_sources(fuzz_node_router PRIVATE $<TARGET_OBJECTS:tnd_plugin_host>)
tnd_add_fuzzer(fuzz_launcher tnd_serve_auto)
