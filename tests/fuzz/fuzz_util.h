// fuzz_util.h -- helpers shared by the fuzz targets in this directory.
//
// The rule every target follows: a parser may refuse an input by throwing a std::exception (the
// server answers 400, the launcher prints the reason and stops). Anything else is a finding: a
// crash, a sanitizer report, a hang past the driver's timeout, or an exception that is not a
// std::exception.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

namespace tnd_fuzz {

inline std::string as_string(const uint8_t *data, size_t size) {
  return std::string(reinterpret_cast<const char *>(data), size);
}

// Splits the input at each line that is exactly "---FUZZ---", into at most `parts` pieces.
// A target that takes several documents (a template and its messages) uses it, so one corpus
// file stays readable.
inline std::vector<std::string> split_parts(const std::string &in, size_t parts) {
  static const std::string kSep = "\n---FUZZ---\n";
  std::vector<std::string> out;
  size_t at = 0;
  while (out.size() + 1 < parts) {
    const size_t next = in.find(kSep, at);
    if (next == std::string::npos) break;
    out.push_back(in.substr(at, next - at));
    at = next + kSep.size();
  }
  out.push_back(in.substr(at));
  out.resize(parts);
  return out;
}

// A directory for this process only, made on first use and removed when the process exits (a
// crash leaves it, with the files of the crashing input). The parsers under test that take a
// path read their input from a file in it.
inline const std::string &scratch_dir() {
  // Never destroyed: the exit handler below reads it after static destructors have begun.
  static const std::string &dir = *[] {
    const char *base = std::getenv("TMPDIR");
    auto *tmpl = new std::string(std::string(base && *base ? base : "/tmp") + "/tnd-fuzz-XXXXXX");
    if (::mkdtemp(&(*tmpl)[0]) == nullptr) {
      std::perror("fuzz: mkdtemp");
      std::abort();
    }
    std::atexit([] {
      std::error_code ignored;
      std::filesystem::remove_all(scratch_dir(), ignored);
    });
    return tmpl;
  }();
  return dir;
}

inline std::string write_scratch(const std::string &name, const std::string &body) {
  const std::string path = scratch_dir() + "/" + name;
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f.write(body.data(), static_cast<std::streamsize>(body.size()));
  f.close();
  if (!f) {
    std::fprintf(stderr, "fuzz: cannot write %s\n", path.c_str());
    std::abort();
  }
  return path;
}

// A complete WordLevel tokenizer with a template post-processor: small, so a load takes
// microseconds, and it has the fields the loader reads (added_tokens, post_processor).
inline const char *tiny_tokenizer_json() {
  return R"JSON({
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 2, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": {
    "type": "TemplateProcessing",
    "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
    "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
    "special_tokens": {"<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]}}
  },
  "decoder": null,
  "model": {"type": "WordLevel", "vocab": {"<s>": 0, "</s>": 1, "<unk>": 2, "hello": 3, "world": 4, "a": 5, "b": 6}, "unk_token": "<unk>"}
})JSON";
}

}  // namespace tnd_fuzz
