// Fuzz target: the grammar compiler behind response_format and structured_outputs.
//
// Outside bytes: a JSON schema, a regular expression, an EBNF grammar or a list of choices from a
// request body. The first byte picks the kind, the rest is the text. The compile runs as the
// server runs it (the nesting, width and unenforced-keyword checks, then XGrammar), and a grammar
// that compiles is then stepped with tokens taken from the same input.
//
// Input sizes: a regex, an EBNF grammar or a schema with a `pattern` is at most kMaxPatternBytes
// long, any other input at most kMaxSchemaBytes.
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "csrc/sampling/grammar_state.h"
#include "csrc/server/grammar_compiler.h"
#include "csrc/server/openai_schema.h"
#include "tests/fuzz/fuzz_util.h"

using namespace tnd::server;

namespace {

// A small vocabulary: JSON punctuation, digits, a few letters and words, one stop token (last).
const std::vector<std::string> &vocab() {
  static const std::vector<std::string> v = {
      "{", "}", "[", "]", "\"", ":", ",", " ", "\n", "-", ".", "0", "1", "2", "7", "9", "a", "b", "e",
      "x", "A", "Z", "_", "\\", "true", "false", "null", "name", "{\"", "\":", "\",\"", "é", "<stop>"};
  return v;
}

GrammarCompilerService &service() {
  static const std::unique_ptr<GrammarCompilerService> svc = GrammarCompilerService::from_vocab(
      vocab(), {static_cast<int32_t>(vocab().size()) - 1});
  return *svc;
}

constexpr size_t kMaxPatternBytes = 256;
constexpr size_t kMaxSchemaBytes = 4096;

bool within_budget(const GrammarSpec &spec) {
  const bool has_pattern = spec.kind == GrammarSpec::Kind::kRegex || spec.kind == GrammarSpec::Kind::kEbnf ||
                           spec.text.find("pattern") != std::string::npos;
  return spec.text.size() <= (has_pattern ? kMaxPatternBytes : kMaxSchemaBytes);
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  if (size < 1) return 0;
  static const GrammarSpec::Kind kKinds[] = {GrammarSpec::Kind::kJsonSchema, GrammarSpec::Kind::kJsonObject,
                                             GrammarSpec::Kind::kRegex, GrammarSpec::Kind::kEbnf,
                                             GrammarSpec::Kind::kChoice};
  GrammarSpec spec;
  spec.kind = kKinds[data[0] % 5];
  spec.text = tnd_fuzz::as_string(data + 1, size - 1);

  try {
    // choice_as_grammar is the request parser's helper for structured_outputs.choice.
    if (spec.kind == GrammarSpec::Kind::kChoice) {
      const nlohmann::json j = nlohmann::json::parse(spec.text, nullptr, /*allow_exceptions=*/false);
      if (j.is_array()) {
        std::vector<std::string> choices;
        for (const auto &c : j)
          if (c.is_string()) choices.push_back(c.get<std::string>());
        if (!choices.empty()) (void)choice_as_grammar(choices);
      }
    }
    if (!within_budget(spec) && std::getenv("TND_FUZZ_NO_BUDGET") == nullptr) return 0;
    const std::shared_ptr<tnd::GrammarState> st = service().compile(spec, 0);
    if (st == nullptr) return 0;
    const int n = static_cast<int>(vocab().size());
    std::vector<uint32_t> mask(static_cast<size_t>((n + 31) / 32), 0);
    // Step it: each later byte of the input is a token id. A refused token is normal.
    for (size_t i = 1; i < size && i < 65; ++i) {
      st->fill_next_token_bitmask(mask.data(), n);
      (void)st->advance(static_cast<int32_t>(data[i] % n));
      if (st->is_completed()) break;
    }
  } catch (const std::exception &) {
    // GrammarCompileError and XGrammar's own refusals: the handler answers 400.
  }
  return 0;
}
