// Fuzz target: the tokenizer loader.
//
// Outside bytes: the files of a checkpoint directory the tokenizer reads at start-up. The input
// holds up to four parts split by "---FUZZ---" lines:
//   1. tokenizer_config.json   2. generation_config.json   3. chat_template.jinja
//   4. tokenizer.json (only walked by this repository's own code, see below)
//
// Parts 1 to 3 are written beside a small valid tokenizer.json and loaded with
// Tokenizer::from_pretrained, then the loaded tokenizer encodes and decodes the bytes of part 1
// (any bytes: text that is not UTF-8 is refused).
// Part 4 goes through sanitize_tokenizer_blob and template_prefix_ids, the two functions here
// that read tokenizer.json. It is not handed to the Hugging Face tokenizers library: that parser
// is a Rust dependency with its own fuzzing, and SECURITY.md keeps untrusted model files out of
// scope.
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "csrc/tokenize/tokenizer.h"
#include "tests/fuzz/fuzz_util.h"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  const std::vector<std::string> parts = tnd_fuzz::split_parts(tnd_fuzz::as_string(data, size), 4);

  // tokenizer.json, as this repository's code reads it.
  try {
    const std::string cleaned = tnd::tokenize::sanitize_tokenizer_blob(parts[3]);
    (void)tnd::tokenize::template_prefix_ids(parts[3]);
    (void)tnd::tokenize::template_prefix_ids(cleaned);
  } catch (const std::exception &) {
  }

  static const bool wrote_tokenizer = [] {
    tnd_fuzz::write_scratch("tokenizer.json", tnd_fuzz::tiny_tokenizer_json());
    return true;
  }();
  (void)wrote_tokenizer;
  tnd_fuzz::write_scratch("tokenizer_config.json", parts[0]);
  tnd_fuzz::write_scratch("generation_config.json", parts[1]);
  tnd_fuzz::write_scratch("chat_template.jinja", parts[2]);
  try {
    const std::unique_ptr<tnd::tokenize::Tokenizer> tok =
        tnd::tokenize::Tokenizer::from_pretrained(tnd_fuzz::scratch_dir(), /*pool_size=*/1);
    const std::vector<int32_t> ids = tok->encode_prompt(parts[0].substr(0, 256));
    (void)tok->decode(ids, /*skip_special_tokens=*/true);
    (void)tok->decode(ids, /*skip_special_tokens=*/false);
    // Token ids from outside (a /v1/completions prompt may be a list of ids): any int32.
    std::vector<int32_t> raw;
    for (size_t i = 0; i + 4 <= parts[1].size() && raw.size() < 64; i += 4) {
      int32_t v;
      std::memcpy(&v, parts[1].data() + i, 4);
      raw.push_back(v);
    }
    (void)tok->decode(raw, /*skip_special_tokens=*/false);
    (void)tok->decode_incremental(ids, raw);
    (void)tok->stop_token_ids();
    (void)tok->chat_template();
  } catch (const std::exception &) {
    // The server prints the reason and does not start.
  }
  return 0;
}
