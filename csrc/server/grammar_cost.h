#ifndef TND_SERVER_GRAMMAR_COST_H
#define TND_SERVER_GRAMMAR_COST_H

// What a structured-output constraint will cost XGrammar to compile, estimated
// from its text before a compile slot is taken (2026-12-25).
//
// XGrammar v0.2.9 has no cancel and no time budget. Its compile time is driven
// by one shape: a run of items in a row that may each be empty (`x?`, `x*`,
// `(x|)`, a rule that can match nothing). The time grows about with the square
// of the run's length, and with how many tokens each item can start. A regex
// of a hundred bytes can compile for seconds or more, while 512 literal
// characters compile in 3 ms. So the length of the text bounds nothing, and
// this file reads the structure instead.
// What stands next to an item counts too: a blank before a word lets only the
// tokens through that go on with that word's letter, so `\s?(name: [a-z]+)?` ten
// times is cheap and `\s?[a-z]?` is not.
//
// The estimate is a model fitted to measured compiles (grammar_cost.cpp names
// each measured shape).
// It is not a proof: a shape the model does not know can still compile slowly.
// The compile lanes (grammar_compile_lanes.h) are what keep such a compile from
// blocking the short ones.
//
// No function here calls XGrammar, and none recurses: a pattern nested 100,000
// groups deep is read with a heap stack. Each reader is linear in its text.

#include <bitset>
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

#include "csrc/server/openai_schema.h"

namespace tnd {
namespace server {

struct GrammarCost {
  // Estimated compile cost. One unit is about one millisecond of a one-thread
  // compile against a 152,064-token vocabulary (Qwen2.5) on the machine of the
  // calibration run. Saturates at 1e18. It is the sum of two parts:
  //   * run_units: the runs of possibly-empty items, the repeats whose copies
  //     can end in more than one place (repeat_units, below), and the repeats
  //     that items of a run end in (open_tail_units, below). This part
  //     grows faster than the text, and no real pattern needs much of it.
  //   * the rest: character classes and counted repeats (`.{1,280}`), which
  //     grow in a straight line and which real patterns do use.
  // The two parts have limits of their own (grammar_compiler.h).
  double units = 0;
  double run_units = 0;
  // The costliest run of possibly-empty items: how many items it has, and the
  // average weight of one item (item_weight(): 1 for one literal character, up
  // to kWeightAnyChar for `.`). 0 when the text has no such run.
  double run_items = 0;
  double run_weight = 0;
  // The part of run_units that comes from a counted repeat whose copies can
  // end in more than one place, straight after an optional item and before
  // required text (`\s?(\S+\s?){0,16}x`), and the most copies one such repeat
  // was charged for.
  double repeat_units = 0;
  double repeat_copies = 0;
  // The part of run_units that comes from items that end in a repeat, in a
  // schema's `pattern` or an EBNF Regex macro (`(a: .+)?(b: .+)?`).
  double open_tail_units = 0;
  // False when the text could not be read as XGrammar would read it (a syntax
  // error, or a construct this reader does not model). `units` is then a floor,
  // not an estimate; XGrammar reports the real syntax error.
  bool readable = true;
  // Not 0: a regex, a grammar or one `pattern` was longer than the size limit
  // the caller gave and was not read. Its length in bytes.
  size_t longest_text = 0;
};

// Which characters above ASCII the tokens of a vocabulary start with. The
// weight of a class such as `[\u4e00-\u9fff]` follows the share of tokens it
// can start, not the share of code points it holds (item_weight). Built once
// at start-up from the loaded tokenizer; the default is a table counted on
// Qwen2.5, and a vocabulary with fewer than 256 tokens above ASCII uses that
// table too. The weights of ASCII characters are fitted constants and do not
// come from here: they did not follow token counts (UNMEASURED on any
// vocabulary but Qwen2.5).
class VocabProfile {
public:
  VocabProfile();
  // `decoded_vocab[i]`: the bytes of token i (xgrammar::TokenizerInfo::GetDecodedVocab).
  explicit VocabProfile(const std::vector<std::string> &decoded_vocab);
  // Of the tokens that start above ASCII, the share whose first character is
  // in [lo, hi]. 0 to 1.
  double other_share(uint32_t lo, uint32_t hi) const;
  std::string describe() const;

private:
  std::vector<uint32_t> firsts_; // sorted; empty: the built-in table
  size_t vocab_size_ = 0;
};

// Each function below takes the vocabulary profile to weigh classes with;
// null is the built-in table.

// A regular expression, as `structured_outputs.regex` carries it (XGrammar's
// dialect: regex_converter.cc).
GrammarCost regex_cost(const std::string &regex, const VocabProfile *vocab = nullptr);

// One `pattern` of a JSON schema. The same reader; XGrammar compiles a pattern
// through another path, where a long counted repeat is cheap.
GrammarCost schema_pattern_cost(const std::string &pattern, const VocabProfile *vocab = nullptr);

// An EBNF grammar in XGrammar's dialect: rules `name ::= body`, strings,
// character classes, groups, `* + ? {n,m}`, `Regex("...")`. A rule that refers
// to other rules is costed with what they expand to. Linear in the text.
GrammarCost ebnf_cost(const std::string &ebnf, const VocabProfile *vocab = nullptr);

// Every `pattern` and every `patternProperties` key of a JSON schema, summed.
// The same pattern text is charged once however often it appears (XGrammar
// compiles it once). `enum`, `const`, `default` and `examples` hold data and
// are skipped where they are keywords; a property, a `$defs` entry or a
// `patternProperties` entry with one of those NAMES is a schema and is read.
// When a `$ref` points into such data, the data is read as schema too.
// A pattern longer than max_pattern_bytes (0: no limit) is not read and is
// reported in `longest_text`. The reading stops after the first pattern that
// takes the sum above stop_run_units (run_units) or stop_units (units); 0 never
// stops. A caller that refuses such a sum needs no more of it.
// Throws nlohmann::json::parse_error on malformed text; the caller has bounded
// the schema's depth. Iterative.
GrammarCost schema_patterns_cost(const std::string &json_schema_text, const VocabProfile *vocab = nullptr,
                                 size_t max_pattern_bytes = 0, double stop_run_units = 0, double stop_units = 0);

// The cost of one request's constraint. JSON schema: its patterns, read up to
// the stop limits as above. A choice list and json_object cost 0 here. A regex
// or grammar longer than max_text_bytes (0: no limit) is not read:
// `longest_text` says so.
GrammarCost grammar_spec_cost(const GrammarSpec &spec, const VocabProfile *vocab = nullptr,
                              size_t max_text_bytes = 0, double stop_run_units = 0, double stop_units = 0);

// The sentence a refusal carries: what is costly, the estimate, the limit and
// what to change. `what` names the text ("the regular expression", "the
// grammar", "a `pattern` in the JSON schema").
std::string describe_cost_refusal(const char *what, const GrammarCost &cost, double run_limit,
                                  double total_limit);
std::string describe_size_refusal(const char *what, size_t bytes, size_t limit);

// The weight of an item that can start with the ASCII characters in `ascii`
// and with `other_share` of the vocabulary's tokens above ASCII: 1 for one
// literal character, up to kWeightAnyChar for `.`. Fitted; see the doc.
double item_weight(const std::bitset<128> &ascii, double other_share);
inline constexpr double kWeightAnyChar = 61.0;

} // namespace server
} // namespace tnd

#endif // TND_SERVER_GRAMMAR_COST_H
