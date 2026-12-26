#ifndef TND_SERVER_GRAMMAR_COMPILER_H
#define TND_SERVER_GRAMMAR_COMPILER_H

// Structured output on the C++ server: one process-wide XGrammar
// compiler, built once at start-up from the model's tokenizer.json, that turns
// a request's GrammarSpec into the tnd::GrammarState the scheduler holds.
//
// Every compile runs on a thread of its own, which ends with the compile; the
// HTTP worker waits for it. The ServeLoop driver thread never calls into this
// file.
//
// Before a compile starts, its cost is estimated from the text (grammar_cost.h)
// and a constraint above the limit is refused. The estimate also picks one of
// two lanes, short or long (grammar_compile_lanes.h), so that slow compiles do
// not make the short ones wait.

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "csrc/server/grammar_compile_lanes.h"
#include "csrc/server/grammar_cost.h"
#include "csrc/server/openai_schema.h"

namespace tnd {
class GrammarState;
struct HarmonyAnswerStart;
namespace server {

// XGrammar rejected the grammar: the request is wrong. The HTTP handler
// answers 400 invalid_request_error with what().
class GrammarCompileError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// The compile did not finish before the request's stated deadline. The grammar
// may be valid (other requests may have held every compile slot), so this is
// not the client's error: the HTTP handler answers 503 with Retry-After, as
// for every other missed deadline on this server.
class GrammarCompileTimeout : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
  // The `code` of the 503's error body, and the least Retry-After (0: the
  // handler's own, from the stated deadline).
  virtual const char *code() const { return "grammar_compile_timeout"; }
  virtual uint64_t retry_after_ms() const { return 0; }
  // The HTTP status of the answer.
  virtual int http_status() const { return 503; }
};

// The compile was not started: its lane's queue is full (CompileLaneOptions::
// max_short_waiting, max_long_waiting), or the system gave no thread for it.
// Thrown before any thread is made, so the HTTP worker is free again at once.
// A 503 with Retry-After like the timeout, with its own code.
class GrammarCompileBusy : public GrammarCompileTimeout {
public:
  GrammarCompileBusy(const std::string &what, uint64_t retry_after_ms)
      : GrammarCompileTimeout(what), retry_after_ms_(retry_after_ms) {}
  const char *code() const override { return "grammar_compile_queue_full"; }
  uint64_t retry_after_ms() const override { return retry_after_ms_; }

private:
  uint64_t retry_after_ms_;
};

// The compile gate refused the compile before it queued (CompileGate::admit,
// grammar_compile_lanes.h). The answer carries the gate's status (429 when an
// owner used up its own allowance), code, reason and Retry-After. The retry
// time is held at 1 s or more: Retry-After counts whole seconds, and 0 would
// send the client straight back into the same refusal.
class GrammarCompileRefused : public GrammarCompileBusy {
public:
  explicit GrammarCompileRefused(const CompileVerdict &v)
      : GrammarCompileBusy(v.reason.empty() ? std::string("the structured-output constraint was not "
                                                          "compiled: the compile was refused")
                                            : v.reason,
                           std::max<uint64_t>(v.retry_after_ms, 1000)),
        status_(v.status >= 400 && v.status <= 599 ? v.status : 429), code_(v.code) {}
  const char *code() const override { return code_.c_str(); }
  int http_status() const override { return status_; }

private:
  int status_;
  std::string code_;
};

// ---- Width bounds on a JSON schema (2026-11-28) ------------------------------
//
// XGrammar's compile time grows with the square of an object's OPTIONAL
// properties and adds up across objects; required properties cost about linearly.
//
// kMaxSchemaOptionalWeight: the sum, over every object of the schema, of the
// square of its optional property count. 40,000 is one object with 200 optional
// properties, or 16 objects with 50 each.
inline constexpr int64_t kMaxSchemaOptionalWeight = 200 * 200;
// kMaxSchemaProperties: properties summed over every object. 5,000 is OpenAI's
// documented Structured Outputs limit, so no schema OpenAI accepts is refused for
// its property count; at the bound, compile slots (below) keep it from blocking
// other requests.
inline constexpr int64_t kMaxSchemaProperties = 5000;

// What the width bounds count in one JSON-schema text. Every JSON object with a
// "properties" object counts as an object schema; a property is optional when
// its name is not in that object's "required" array. A property literally named
// "properties" can make the count high, never low.
struct SchemaWidth {
  int64_t properties = 0;
  int64_t optional_weight = 0;  // sum of optional^2 over objects
};
// Throws nlohmann::json::parse_error on malformed text. Iterative.
SchemaWidth schema_width(const std::string &json_schema_text);

// ---- Keywords the pinned XGrammar drops (2026-11-29) --------------------------
//
// XGrammar v0.2.9 compiles some JSON-schema keywords without an error and then
// does not enforce them: the grammar accepts a value the schema forbids. Each case
// below was compiled with the pinned XGrammar and a violating value was accepted
// (session log 2026-11-29-grammar-unsupported-keywords):
//   * `allOf` with two or more schemas (the grammar accepts any JSON value);
//   * `not`, `if`, `then`, `else`, `dependentRequired`, `dependentSchemas`;
//   * `multipleOf`, except on `"type":"integer"` with an integer value in
//     (0, 1024] and either no bound or both bounds at most 10,000 values apart;
//   * `uniqueItems: true`, `contains`, `minContains`, `maxContains`;
//   * a `$ref` that is not "#" and does not start with "#/" (any JSON value);
//   * on a string: a `format` outside XGrammar's 14 built-in formats, and
//     `minLength` / `maxLength` together with `pattern` or a `format`;
//   * `dependencies` (draft 7's name for `dependentRequired` and
//     `dependentSchemas`), `$dynamicRef`, `$recursiveRef`;
//   * a constraint beside `$ref` or beside the one `anyOf` / `oneOf` / `allOf`
//     (XGrammar follows that keyword and ignores the rest; a `type` the inner
//     schema already implies is redundant and allowed), and two composition
//     keywords in one schema;
//   * a constraint beside `enum` / `const` other than `type`, and an `enum` /
//     `const` value that is not of the declared `type`;
//   * a `required` name that `properties` does not list (XGrammar drops it, so
//     the reply need not carry the key);
//   * a number, string, array or object constraint on a schema with no `type`
//     and no `properties` / `additionalProperties` / `items` / `prefixItems`
//     (XGrammar then allows any JSON value);
//   * `oneOf` unless every pair of branches is provably disjoint: different
//     types, disjoint `const` / `enum` values (also on a required property, the
//     discriminator), or a required key the other closed branch cannot emit.
//     XGrammar enforces `oneOf` as `anyOf`;
//   * a local `$ref` that points at nothing in the schema (a missing key, an
//     array index past the end or too large to be one).
// A schema whose check runs past the check's work budget
// (kSchemaCheckWorkBudget, grammar_compiler.cpp) is refused as too costly to
// check.
// JSON Schema's annotations (title, description, default, examples, $comment,
// $defs, ...) and unknown keywords never constrain, so they are never refused.
// vLLM's XGrammar backend refuses the allOf, multipleOf, array, format and
// length cases (has_xgrammar_unsupported_json_features,
// vllm/v1/structured_output/backend_xgrammar.py, main 6cddaa4d, 2026-11-28). TND
// also refuses the rest, because TND has no second grammar backend to fall back to.
//
// Returns "" when the schema uses none of them, else one sentence that names the
// keyword and where it sits (a JSON pointer). Only schema positions are read: a
// property NAMED "not" is not the keyword. Every local `$ref` target is read
// too, wherever it sits (`#/components/schemas/X`), once. Iterative; throws
// nlohmann::json::parse_error on malformed text. It runs on the request thread
// before a compile slot, so its cost stays near linear in the schema: each
// node's generated types, `const` / `enum` set (and the hash of each value) and
// each `$ref` hop are worked out once, the common large `oneOf`s are proved in
// one pass, and a refusal's JSON pointer is built only when it is returned.
// Every hash, copy, canonicalisation, key comparison and `$ref` lookup is
// charged, by its bytes, to one work budget per call; past it the schema is
// refused. Measured: under 100 ms for each attack schema of the PR #1107
// verification (about 500 KB), with peak memory near the parsed schema's.
std::string unenforced_schema_keyword(const std::string &json_schema_text);

// ---- The compile-cost limit and the lane thresholds (2026-12-25) --------------
//
// The first three are in grammar_cost.h's units: about one millisecond of a
// one-thread compile against a 152,064-token vocabulary on the laptop of the
// calibration run, give or take a factor of 3.
//
// kDefaultMaxRunCost: the limit on GrammarCost::run_units, the part that runs
// of possibly-empty items cost. A regex, EBNF grammar or schema `pattern`
// above it is refused with 400. The costliest run in the corpus of real
// patterns (tests/fixtures/server_grammar_cost/realistic_patterns.tsv) is
// estimated at 63.5 units, so the limit leaves real patterns a factor of 31.
// Its nine rows of optional items (`opt-row-*`: ten clauses, twenty labelled
// lines) reach 325 units, a factor of 6.2; they compile in 2 to 213 ms.
inline constexpr double kDefaultMaxRunCost = 2000.0;
// kDefaultMaxCompileCost: the limit on GrammarCost::units, runs and counted
// repeats together. Real patterns do reach seconds here, and must not be
// refused: `^.{1,280}$` is estimated at 6,262 units, and the corpus's highest
// estimate is 9,531 (two bounded sentences). The limit is 2.6 times that: four
// `.{1,280}` in one pattern are refused.
inline constexpr double kDefaultMaxCompileCost = 25000.0;
// kLongLaneCost: an estimate at or above it sends the compile to the long
// lane. Of the corpus's 147 patterns 131 are estimated below it; the slowest
// of those measured 0.29 to 0.46 s.
inline constexpr double kLongLaneCost = 250.0;
// kShortRunLimitMs: a short-lane compile still running after this long is
// counted as long. UNMEASURED on a server: it is twice the slowest short-lane
// corpus compile on one laptop thread (0.46 s).
inline constexpr int kShortRunLimitMs = 1000;
// kDefaultMaxTextBytes: a regex, an EBNF grammar or one schema `pattern` longer
// than this is refused with 400 before anything reads it. The estimator is
// linear. Its speed depends on the shape: 0.7 to 3.0 microseconds a byte, so
// 0.18 to 0.78 s of CPU for a text at this limit. Measured with
// tnd_grammar_compile_cost_bench --estimate-only 1 on the calibration laptop
// (2026-12-26, 256 KiB each, CPU less the tokenizer load). A regex of `.?` is
// the fastest; a `pattern` with one character above ASCII is estimated twice
// (1.6); EBNF rules that name each other run all 12 settling passes and are the
// slowest found. So the bound is on what one request may make an HTTP worker
// read, not a fix for a slow reader. The longest regex or grammar of the corpus
// has 2,060 bytes; grammars written out from large schemas reach tens of KiB
// (UNMEASURED: no such grammar is in the corpus).
inline constexpr size_t kDefaultMaxTextBytes = size_t{256} << 10;
// kDefaultMaxSchemaBytes: a JSON schema longer than this is refused with 400
// before it is parsed. Every other schema check parses the whole text first, so
// without this bound a schema's size alone sets the CPU time and the memory an
// HTTP worker spends on it. UNMEASURED on a server. On the calibration laptop
// compile_lane() of a 2 MiB schema took 18 to 85 ms of CPU over four shapes (a
// long `description` 18, `examples` of numbers 61, `examples` of empty objects
// 85, a `default` object 43; 2026-12-26). That is less than the 780 ms that
// kDefaultMaxTextBytes lets one grammar cost. 2 MiB is 2.4 times the largest
// schema measured for the keyword checks (891,274 bytes).
inline constexpr size_t kDefaultMaxSchemaBytes = size_t{2} << 20;
// The environment variables that replace the limits. 0 turns that refusal or
// bound off; the lanes stay. A value that is not a number >= 0 is ignored and
// named in a warning on stderr.
inline constexpr const char *kMaxRunCostEnv = "TND_GRAMMAR_MAX_RUN_COST";
inline constexpr const char *kMaxCompileCostEnv = "TND_GRAMMAR_MAX_COMPILE_COST";
inline constexpr const char *kMaxTextBytesEnv = "TND_GRAMMAR_MAX_TEXT_BYTES";
inline constexpr const char *kMaxSchemaBytesEnv = "TND_GRAMMAR_MAX_SCHEMA_BYTES";
inline constexpr const char *kMaxShortWaitingEnv = "TND_GRAMMAR_MAX_WAITING_SHORT";
inline constexpr const char *kMaxLongWaitingEnv = "TND_GRAMMAR_MAX_WAITING_LONG";

// How the process-wide XGrammar compiler is built. derive() sets every field at
// start-up from the host (CLAUDE.md, "Nothing is pinned"); with_environment()
// then lets an operator move the six limits that have a variable (the
// TND_GRAMMAR_* names above), and only those.
// The default-constructed value is the pre-2026-11-28 sizing: one compile at a
// time, one thread, no cache cap.
struct GrammarCompilerOptions {
  // Compiles that may run at once. Each holds one slot for its whole compile.
  int compile_slots = 1;
  // XGrammar's max_threads: threads ONE compile may use for its token masks.
  int compile_threads = 1;
  // XGrammar's max_memory_bytes: the compiled-grammar cache's cap; -1 = none.
  int64_t cache_limit_bytes = -1;
  // Refuse a constraint whose estimated run cost, or whose whole estimated
  // cost, is above these. 0: that refusal is off.
  double max_run_cost = kDefaultMaxRunCost;
  double max_compile_cost = kDefaultMaxCompileCost;
  // Refuse a regex, a grammar or one `pattern` longer than this. 0: off.
  size_t max_text_bytes = kDefaultMaxTextBytes;
  // Refuse a JSON schema longer than this, before it is parsed. 0: off.
  size_t max_schema_bytes = kDefaultMaxSchemaBytes;
  // An estimate at or above this compiles in the long lane.
  double long_lane_cost = kLongLaneCost;
  // The lanes. A field left at -1 is derived from compile_slots
  // (CompileLaneOptions::derive). long_slots is held to at most compile_slots - 1
  // when there are two slots or more, so one slot is never long. The two
  // waiting bounds: 0 is no bound.
  int long_slots = -1;
  int overrun_slots = -1;
  int long_pass_limit = -1;
  int short_run_limit_ms = kShortRunLimitMs;
  int max_short_waiting = -1;
  int max_long_waiting = -1;
  // The HTTP workers the lanes' rule 8 counts with. 0: not known, the rule is off.
  int http_workers = 0;

  // vLLM's choices are the anchors (vllm/v1/structured_output): compiles may use
  // half the host's threads, at most 8 threads per compile, and a 512 MiB cache.
  // TND keeps at least 2 slots, so one slow compile never blocks every other.
  static GrammarCompilerOptions derive(unsigned hardware_threads);
  // The same options with the limits taken from the six TND_GRAMMAR_*
  // variables above, each when it is set to a number that is not negative.
  // A value that is not one is ignored and gets one sentence in `warnings`
  // (null: the sentence goes to stderr).
  GrammarCompilerOptions with_environment(std::vector<std::string> *warnings = nullptr) const;
  // The same options with the waiting held to what the HTTP worker pool can
  // give (rule 8, grammar_compile_lanes.h). `http_threads` is the pool
  // (http_worker_threads()) and `control_workers` the workers kept for /health
  // and /metrics (kHttpControlWorkers). The rest is http_workers. Both queues'
  // bounds become the whole pool, http_threads. A quick request holds its
  // worker for milliseconds, as a request with no grammar does. For slow
  // requests rule 8 decides: kCompileHttpShare of http_workers may wait with no
  // time limit, and past that a long compile waits at most short_run_limit for
  // a slot. A bound a caller set to 0 (off) stays off.
  GrammarCompilerOptions within_http_workers(int64_t http_threads, int64_t control_workers) const;
  CompileLaneOptions lanes() const;
  std::string describe() const;
};

// UNMEASURED first value: of the HTTP workers without the control workers, half
// may be held by long compiles and by the requests that wait for them, with no
// time limit. Past it a long compile waits at most short_run_limit for a slot
// (rule 8), so the share no longer refuses compiles that drain within that time.
inline constexpr double kCompileHttpShare = 0.5;

class GrammarCompilerService;
// Tests only: holds `n` compile slots until destroyed, as running compiles do.
class CompileSlotsHold {
public:
  CompileSlotsHold(CompileSlotsHold &&other) noexcept;
  ~CompileSlotsHold();
  CompileSlotsHold(const CompileSlotsHold &) = delete;
  CompileSlotsHold &operator=(const CompileSlotsHold &) = delete;
  CompileSlotsHold &operator=(CompileSlotsHold &&) = delete;
  // Give the slots back before destruction.
  void release();

private:
  friend class GrammarCompilerService;
  CompileSlotsHold(std::shared_ptr<CompileLanes> lanes, int n);
  std::shared_ptr<CompileLanes> lanes_;
  int n_ = 0;
};

class GrammarCompilerService {
public:
  // Build from <tokenizer_json_path> the way xgrammar's
  // TokenizerInfo.from_huggingface and vLLM's _filter_special_tokens do
  // (vLLM main 46042d71, v1/structured_output/backend_xgrammar.py):
  //   * the vocabulary is model.vocab plus added_tokens, placed by id;
  //   * an added token marked special is blanked, so no grammar can emit it;
  //   * vocab_type and add_prefix_space come from
  //     xgrammar::TokenizerInfo::DetectMetadataFromHF(tokenizer.json).
  // vocab_size is the engine's vocab_size: the width, in bits, of one row of
  // the token mask (BatchAssembler). stop_ids are the ids that end a sequence
  // (tnd::tokenize::Tokenizer::stop_token_ids()); a grammar allows them only
  // where it is complete.
  // Throws std::runtime_error when the file cannot be read as a vocabulary,
  // when it names a token id >= vocab_size, or when stop_ids is empty.
  static std::unique_ptr<GrammarCompilerService>
  from_tokenizer_json(const std::string &tokenizer_json_path, int vocab_size,
                      const std::unordered_set<int32_t> &stop_ids,
                      const GrammarCompilerOptions &options = GrammarCompilerOptions::derive(
                          std::thread::hardware_concurrency()).with_environment());

  // From an explicit vocabulary (tests). Token i is encoded_vocab[i], RAW.
  static std::unique_ptr<GrammarCompilerService>
  from_vocab(const std::vector<std::string> &encoded_vocab,
             const std::vector<int32_t> &stop_ids,
             const GrammarCompilerOptions &options = GrammarCompilerOptions{});

  ~GrammarCompilerService();
  GrammarCompilerService(const GrammarCompilerService &) = delete;
  GrammarCompilerService &operator=(const GrammarCompilerService &) = delete;

  // Compile spec (spec.active() must hold) into a fresh matcher.
  //
  // A constraint this service compiled before is answered from its own table
  // of compiled grammars, on the calling thread, with no lane and no slot
  // (cache_lookups below). Everything that follows is for the others.
  //
  // Up to options().compile_slots compiles run at once, each holding one slot.
  // XGrammar v0.2.9's compiler takes concurrent Compile* calls: its grammar
  // cache is a ThreadSafeLRUCache and its rule-level cache is sharded with a
  // mutex per shard (grammar_compiler.cc, grammar_functor.cc); vLLM compiles on
  // a thread pool against one compiler. A ThreadSanitizer run of concurrent
  // compiles reported no race (session log 2026-11-28-grammar-width-and-cache).
  //
  // Before a slot is taken, in this order, each a GrammarCompileError:
  //   * a kJsonSchema spec longer than options().max_schema_bytes, unparsed;
  //   * a kJsonSchema spec nested deeper than kMaxSchemaJsonDepth
  //     (openai_schema.h), or wider than kMaxSchemaProperties /
  //     kMaxSchemaOptionalWeight: those bounds keep a schema's own compile
  //     short;
  //   * a schema that uses a keyword XGrammar would drop
  //     (unenforced_schema_keyword);
  //   * a regex, an EBNF grammar or one schema `pattern` longer than
  //     options().max_text_bytes;
  //   * a regex, an EBNF grammar or a schema's `pattern`s whose estimated cost
  //     (grammar_spec_cost, plus a schema's width) is above
  //     options().max_run_cost or options().max_compile_cost, or is not a
  //     finite number from 0 up while that limit is on;
  //   * a regex, an EBNF grammar or a `pattern` the estimate could not read
  //     (GrammarCost::readable is false), while a cost limit is on. Such a
  //     text has no estimate, so nothing shows it is under the limit, and it
  //     is never compiled. It takes a short-lane slot for XGrammar's own
  //     parse, which is not the compile (256 KiB of pattern: under 1 s): when
  //     XGrammar rejects the text, the error is XGrammar's; when XGrammar
  //     accepts it, the error says that this server cannot bound its cost.
  //
  // One constraint is compiled once at a time. A request whose text and kind
  // are being compiled already (the key of the table above) joins that compile:
  // no estimate, no gate, no lane, no slot, no thread. It waits to its OWN
  // deadline; past it, it throws GrammarCompileTimeout and the compile goes on.
  // It gets a matcher of its own from the grammar, or the GrammarCompileError
  // the compile ended with. The place in the queue belongs to all of them: it
  // is kept until the last of their deadlines, so a joiner does not go back to
  // the end of the queue when the request that started the compile runs out of
  // time. When that request gave up for another reason of its own (a full queue,
  // the gate's refusal of its owner, no thread, no memory), the joiners start
  // over: the first one leads the next compile, with its own deadline and owner.
  // A joiner holds an HTTP worker. It takes its seat once the compile has its
  // place in the queue. One that waits for a long compile counts in the share
  // of the HTTP workers that slow requests get (rule 8); past it, once the
  // compile has had its place for short_run_limit: GrammarCompileBusy. One that
  // waits for a short compile waits like a request with no grammar, with no
  // bound but the pool. Before 2026-12-25 each request
  // compiled for itself, and of 64 equal requests for a new long-lane
  // constraint a 16-thread host refused 59 with 503.
  //
  // Then the compile takes a place in its lane's queue (compile_lane). A full
  // queue throws GrammarCompileBusy at once: no thread is made. A long compile
  // past the share of rule 8 gets a place that waits at most short_run_limit
  // for a slot; then it, and every request that joined it, gets
  // GrammarCompileBusy. Otherwise it
  // waits for a slot and runs on a thread of its own. `owner` is the request's
  // tenant id (tnd_request_ctx.tenant_id, 0: none); the admission policy sees
  // it and nothing else here reads it. deadline_at_ns is the request's stated admission
  // deadline on the now_ns() clock (AdmissionDeadline::at_ns()), or 0 when it
  // stated none. `http_held` is the number of requests that hold an HTTP worker
  // now, this one included (HttpServer::in_flight()). Rule 8 of the lanes only
  // asks whether it is above 0, that is whether the caller holds a worker;
  // 0: it does not, and rule 8 does not hold.
  //   * 0: the caller waits until the compile ends, however long. There is no
  //     time budget: XGrammar v0.2.9's GrammarCompiler has no cancel and no
  //     timeout, so a budget could only stop the WAIT, not the compile.
  //   * a deadline already past: the call throws GrammarCompileTimeout at
  //     once and starts no thread.
  //   * otherwise: the caller waits until the deadline. Past it the call
  //     throws GrammarCompileTimeout. A compile already running finishes on
  //     its thread (and lands in XGrammar's cache, so a retry finds it); one
  //     still waiting for a slot gives up when no other request waits for it.
  // Throws GrammarCompileError for a grammar XGrammar rejects.
  std::shared_ptr<tnd::GrammarState> compile(const GrammarSpec &spec,
                                             uint64_t deadline_at_ns = 0, uint64_t owner = 0,
                                             int http_held = 0);

  // One line for the start-up log: what was derived, and from what.
  const std::string &describe() const { return describe_; }
  int vocab_size() const { return vocab_size_; }
  // The tokens that open a Harmony reply's answer, read from tokenizer.json by name
  // (`<|channel|>`, `final`, `<|message|>`). Null when the vocabulary lacks one of them.
  const tnd::HarmonyAnswerStart *harmony_answer_start() const { return harmony_.get(); }
  const GrammarCompilerOptions &options() const { return options_; }
  // Bytes XGrammar's compiled-grammar cache holds now, and its cap (-1: none).
  int64_t cache_size_bytes() const;
  int64_t cache_limit_bytes() const;

  // The lane compile() would use for `spec`, without compiling: long when the
  // estimate is at or above options().long_lane_cost or when a JSON schema is
  // wide enough to compile for about that long. A text that could not be read
  // is short while a cost limit is on (it is only parsed, then refused) and
  // long when both limits are off (it is compiled, for nobody knows how long).
  // Throws what compile() throws before it takes a slot.
  CompileLane compile_lane(const GrammarSpec &spec) const;
  CompileLanes &lanes() { return *lanes_; }
  // The estimate compile() uses: grammar_spec_cost with this service's
  // vocabulary profile.
  GrammarCost estimate(const GrammarSpec &spec) const;
  const VocabProfile &vocab_profile() const;
  // Which waiting compile starts next (CompileLanes::set_policy); null puts
  // the default back. It orders the queue and cannot refuse.
  void set_admission_policy(AdmissionPolicy policy) { lanes_->set_policy(std::move(policy)); }
  // Asked before each compile queues, told after each ends (CompileGate,
  // grammar_compile_lanes.h). An empty gate puts "admit everything" back.
  // These two calls are the whole seam for a per-tenant budget, and they are
  // C++ only: nothing binds them to the plugin host yet.
  void set_compile_gate(CompileGate gate);

  // Counters since start-up, and the lanes' state now.
  struct Stats {
    CompileLanes::Stats lanes;
    // Each request once: answered from the table, compiled, or answered (also
    // with an error or a timeout) from another request's compile.
    uint64_t cache_hits = 0, cache_misses = 0, joined = 0;
    uint64_t refused_run_cost = 0, refused_compile_cost = 0, refused_text_size = 0;
    uint64_t refused_unreadable = 0; // no estimate, and XGrammar would have compiled it
    uint64_t refused_by_gate = 0;    // CompileGate::admit said kRefuse
    uint64_t gate_errors = 0;        // a gate function threw
    // Now: requests that wait for another request's compile before that compile
    // has its place in the queue (its estimate and the gate run first). Each
    // holds an HTTP worker and no seat yet (rule 7 of the lanes).
    int waiting_for_place = 0;
  };
  Stats stats() const;
  // The same as Prometheus text: tnd_grammar_compile_waiting{lane},
  // tnd_grammar_compile_running{lane}, tnd_grammar_compile_admitted_total{lane},
  // tnd_grammar_compile_refusals_total{reason}, tnd_grammar_compile_recounts_total,
  // tnd_grammar_compile_gate_errors_total,
  // tnd_grammar_compile_cache_lookups_total{result}. `labels` is added to every
  // sample (`model_name="..."`, already escaped; may be empty).
  std::string prometheus(const std::string &labels) const;

  // Tests only: hold `n` compile slots (default: all of them), as compiles in
  // progress do, until the returned object is destroyed. No production caller.
  CompileSlotsHold hold_compile_slots_for_test(int n = -1);

private:
  struct Impl;
  struct InFlight; // one compile, and the requests that wait for it
  class Lead;      // held by the request, then the thread, that compiles
  struct Admission {
    CompileLane lane = CompileLane::kShort;
    double units = 0;
    // The estimate could not read the text and a cost limit is on: XGrammar
    // parses it and it is refused either way, never compiled.
    bool parse_only = false;
    const char *what = "";
  };
  std::shared_ptr<const CompileGate> gate() const;
  Admission classify(const GrammarSpec &spec) const; // throws the refusals
  // Waits for another request's compile. Null: its leader gave up; start over.
  std::shared_ptr<tnd::GrammarState> join(InFlight &flight, uint64_t deadline_at_ns, int http_held);
  std::shared_ptr<tnd::GrammarState> compile_as_leader(const GrammarSpec &spec, uint64_t deadline_at_ns,
                                                       uint64_t owner, int http_held, Lead lead);
  GrammarCompileBusy busy(CompileLane lane) const; // the 503 of a request that may not wait
  explicit GrammarCompilerService(std::shared_ptr<Impl> impl, int vocab_size,
                                  std::string describe, GrammarCompilerOptions options);
  // shared: a helper thread that outlives its waiter keeps the compiler alive.
  std::shared_ptr<Impl> impl_;
  std::shared_ptr<CompileLanes> lanes_;
  std::shared_ptr<const tnd::HarmonyAnswerStart> harmony_;
  mutable std::mutex gate_mu_;
  std::shared_ptr<const CompileGate> gate_;
  int vocab_size_ = 0;
  std::string describe_;
  GrammarCompilerOptions options_;
};

// The EBNF grammar that accepts exactly one of `choices` (vLLM's
// choice_as_grammar, v1/structured_output/utils.py).
std::string choice_as_grammar(const std::vector<std::string> &choices);

} // namespace server
} // namespace tnd

#endif // TND_SERVER_GRAMMAR_COMPILER_H
