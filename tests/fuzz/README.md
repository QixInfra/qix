# Parser fuzz tests

The fuzz tests of the parsers that read bytes from outside the process: a request, a model file,
a config file, the frames of a tensor-parallel group.
[SECURITY.md](../../SECURITY.md#fuzzed-parsers) holds the list of targets, what each one reads,
and which readers have no fuzz test yet.

## What is here

| File | What it is |
|---|---|
| `fuzz_<name>.cpp` | One target: a function `LLVMFuzzerTestOneInput` that hands the input to a parser, the way the server or the launcher does. |
| `corpus/fuzz_<name>/` | Seed inputs for that target. A `crash-*` file is an input that once crashed and was fixed; it stays, so every run replays it. |
| `known-findings/` | Inputs `fuzz_chat_template` skips. The smoke run does not replay them. See its README. |
| `standalone_driver.cpp` | A `main()` for compilers with no libFuzzer (GCC, Apple clang). It replays the corpus, then mutates it with no coverage feedback. |
| `test_fuzz_python_parsers.py` | The same idea for the Python parsers, with the standard library's `random`. |
| `fuzz_util.h` | Helpers the targets share. |

A target passes an input when the parser returns or throws a `std::exception`. A crash, a
sanitizer report, a run past the timeout or any other exception is a finding.

## Build and run

```bash
# Linux, clang: libFuzzer with AddressSanitizer and UBSan (what CI runs)
cmake -G Ninja -S . -B build-fuzz -DTND_BUILD_FUZZERS=ON -DTND_DISABLE_CUDA=ON -DTND_BUILD_TESTS=OFF \
      -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
      -DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld -DCMAKE_SHARED_LINKER_FLAGS=-fuse-ld=lld \
      -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build-fuzz --target fuzzers

# The smoke run: every target replays its corpus, then fuzzes for 20 s
ctest --test-dir build-fuzz -L fuzz --output-on-failure

# One target, for longer (new inputs go to /tmp/found)
mkdir -p /tmp/found
build-fuzz/tests/fuzz/fuzz_request_body -max_total_time=600 /tmp/found tests/fuzz/corpus/fuzz_request_body

# The Python parsers
python3 -m pytest tests/fuzz/test_fuzz_python_parsers.py -q
```

`-DTND_FUZZ_SMOKE_SECONDS=<n>` sets the seconds per target. `-DTND_FUZZ_ENGINE=standalone` uses
`standalone_driver.cpp` with any compiler; `auto`, the default, picks libFuzzer when the compiler
links it. `-DTND_FUZZ_SANITIZERS=` (empty) builds with no sanitizer. On macOS the Apple toolchain
has no libFuzzer, so `auto` gives the standalone driver; AddressSanitizer works there.

With the option off (the default) nothing here is built, and no compile flag changes.

## When a target fails

1. The run prints where the input was written (`crash-<hash>`). Replay it: `fuzz_<name> crash-<hash>`.
2. Fix the parser. A crash found here is fixed in the open tree.
3. Copy the input to `corpus/fuzz_<name>/crash-<what-it-was>`. It is a regression test from then on.
4. If the fix cannot be made now, put the input under `known-findings/` and write it down there.
   A finding that a request can reach is not published before its fix: report it as
   `SECURITY.md` says.

## Add a target

Write `fuzz_<name>.cpp`, add seeds under `corpus/fuzz_<name>/`, add one `tnd_add_fuzzer(...)` line
to `CMakeLists.txt` here, and add a row to the table in `SECURITY.md`.

## In the public repository's CI

The `fuzz` job of the public CI workflow builds every target here with clang, libFuzzer,
AddressSanitizer and UBSan, runs `ctest -L fuzz` and then the Python test, on every pull request
and every push to `main`.
