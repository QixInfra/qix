// Structured output through the real HTTP server.
//
// GPU-free: a real ServeLoop with a stub forward, a real HttpServer on an
// ephemeral port, the in-repo tokenizer fixture (a 30,522-token WordPiece
// vocabulary) and a GrammarCompilerService built from that fixture's
// tokenizer.json, as py_module.cpp builds it at start-up.
//
// The stub samples the lowest token id the row's mask allows, as a masked
// greedy sampler would, and records what every step carried.
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "csrc/server/tnd_httplib.h"
#include <nlohmann/json.hpp>

#include "csrc/server/chat_template.h"
#include "csrc/server/engine_metrics_page.h"
#include "csrc/sampling/grammar_state.h"
#include "csrc/server/grammar_compiler.h"
#include "csrc/server/http_server.h"
#include "csrc/server/serve_loop.h"
#include "csrc/tokenize/tokenizer.h"
#include "tnd/plugin/admission.h"

using namespace tnd::server;

namespace {

constexpr int kFixtureVocab = 30522;  // tests/fixtures/tokenizer/tokenizer.json
constexpr int kMaskWords = (kFixtureVocab + 31) / 32;

struct StepRow {
  uint64_t req_id = 0;
  bool mask_all_ones = false;
  int32_t token = 0;
};
struct Step {
  int32_t grammar_rows = 0;
  std::vector<StepRow> rows;
};

struct RecordingForward {
  int finish_after = 3;
  std::vector<int32_t> lead;  // a request's first tokens; after them, the lowest allowed one
  std::mutex mu;
  std::vector<Step> steps;
  std::map<uint64_t, int> produced;

  int32_t operator()(const tnd::BatchAssembler::AssembledBatch& b,
                     const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*,
                     const RowSampling*, uint64_t* rid, int32_t* tok, bool* fin,
                     int32_t*, int32_t*, int32_t*) {
    std::lock_guard<std::mutex> lk(mu);
    Step s;
    s.grammar_rows = b.num_grammar_rows;
    for (int i = 0; i < b.num_reqs; ++i) {
      const uint32_t* m = b.logit_bitmasks + static_cast<size_t>(i) * kMaskWords;
      StepRow r;
      r.req_id = b.req_ids[i];
      r.mask_all_ones = true;
      int32_t lowest = -1;
      for (int w = 0; w < kMaskWords; ++w) {
        if (m[w] != 0xFFFFFFFFu) r.mask_all_ones = false;
        if (lowest < 0 && m[w] != 0) lowest = w * 32 + __builtin_ctz(m[w]);
      }
      r.token = lowest < 0 ? 0 : lowest;
      if (const size_t done = produced[r.req_id]; done < lead.size()) r.token = lead[done];
      rid[i] = r.req_id;
      tok[i] = r.token;
      fin[i] = (++produced[r.req_id] >= finish_after);
      s.rows.push_back(r);
    }
    steps.push_back(std::move(s));
    return b.num_reqs;
  }
};

class StructuredOutputHttpTest : public ::testing::Test {
protected:
  void start_server(ServeConfig cfg, bool with_compiler = true,
                    const std::string& tokenizer_dir = TND_TEST_TOKENIZER_DIR,
                    const GrammarCompilerOptions* compiler_options = nullptr,
                    const tnd_admission_v1* identity = nullptr) {
    tok_ = tnd::tokenize::Tokenizer::from_pretrained(tokenizer_dir);
    ASSERT_NE(tok_, nullptr);
    tmpl_.reset(new ChatTemplate(tok_->chat_template(), "", ""));
    if (record_metrics_) {
      // No tnd-metrics group: the page lives in this process's memory, no file
      // is made, and GET /metrics renders it.
      ::unsetenv("TND_ENGINE_METRICS_ENABLED");
      PageInit init;
      init.resolve_gid = [] { return static_cast<gid_t>(-1); };
      page_.reset(new EngineMetricsPage("test-model", init));
      ASSERT_TRUE(page_->recording());
    }
    loop_.reset(new ServeLoop(cfg, std::ref(fwd_), [](const std::vector<int32_t>& ids) {
      return std::string(ids.size(), 'x');
    }, page_.get()));
    loop_->start();
    server_.reset(new HttpServer(*loop_, *tmpl_, *tok_, "test-model", "127.0.0.1", 0, page_.get()));
    if (with_compiler) {
      compiler_ = compiler_options != nullptr
                      ? GrammarCompilerService::from_tokenizer_json(tokenizer_dir + "/tokenizer.json",
                                                                    cfg.vocab_size, tok_->stop_token_ids(),
                                                                    *compiler_options)
                      : GrammarCompilerService::from_tokenizer_json(tokenizer_dir + "/tokenizer.json",
                                                                    cfg.vocab_size, tok_->stop_token_ids());
      server_->set_grammar_compiler(compiler_.get());
    }
    if (identity != nullptr) server_->set_identity_provider(identity, nullptr);
    port_ = server_->prepare_and_bind();
    ASSERT_GT(port_, 0);
    serve_thread_ = std::thread([this] { server_->listen_after_bind(); });
  }

  void TearDown() override {
    if (server_) {
      server_->stop();
      if (serve_thread_.joinable()) serve_thread_.join();
    }
    if (loop_) loop_->stop();
    server_.reset();
    loop_.reset();
  }

  static ServeConfig base_config() {
    ServeConfig cfg;
    cfg.num_blocks = 256;
    cfg.block_size = 16;
    cfg.max_num_seqs = 8;
    cfg.max_num_tokens = 4096;
    cfg.vocab_size = kFixtureVocab;
    cfg.logits_width = kFixtureVocab;
    return cfg;
  }

  httplib::Client client() const {
    httplib::Client c("127.0.0.1", port_);
    c.set_read_timeout(20, 0);
    c.set_write_timeout(20, 0);
    return c;
  }

  static std::string chat(const std::string& extra = "") {
    return std::string("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                       "\"max_tokens\":8") + (extra.empty() ? "" : "," + extra) + "}";
  }
  static std::string completion(const std::string& extra = "") {
    return std::string("{\"model\":\"m\",\"prompt\":\"hi\",\"max_tokens\":8") +
           (extra.empty() ? "" : "," + extra) + "}";
  }
  static std::string error_message(const httplib::Result& r) {
    return nlohmann::json::parse(r->body)["error"]["message"].get<std::string>();
  }
  static std::string error_type(const httplib::Result& r) {
    return nlohmann::json::parse(r->body)["error"]["type"].get<std::string>();
  }
  size_t steps() {
    std::lock_guard<std::mutex> lk(fwd_.mu);
    return fwd_.steps.size();
  }

  // The request counters per terminal slot. Read after the requests ended.
  uint64_t terminals(TerminalSlot slot) const {
    return page_ ? page_->snapshot().terminal_counters[static_cast<size_t>(slot)] : 0;
  }

  RecordingForward fwd_;
  std::unique_ptr<tnd::tokenize::Tokenizer> tok_;
  std::unique_ptr<ChatTemplate> tmpl_;
  std::unique_ptr<GrammarCompilerService> compiler_;
  // Set before start_server: a metrics page for the loop and the server, so
  // the terminal counters and the handler's entry time exist.
  bool record_metrics_ = false;
  std::unique_ptr<EngineMetricsPage> page_; // outlives loop_ and server_
  std::unique_ptr<ServeLoop> loop_;
  std::unique_ptr<HttpServer> server_;
  std::thread serve_thread_;
  int port_ = 0;
};

const char* kJsonObject = "\"response_format\":{\"type\":\"json_object\"}";

// A JSON schema `depth` levels deep: arrays of arrays around one string.
std::string nested_array_schema(size_t depth) {
  std::string s;
  for (size_t i = 1; i < depth; ++i) s += "{\"type\":\"array\",\"items\":";
  return s + "{\"type\":\"string\"}" + std::string(depth - 1, '}');
}

} // namespace

// The contract of this piece: a json_object request reaches the engine with a
// grammar. Its steps report grammar_rows == 1 and its row's mask forbids
// tokens; a plain request before and after it (same row, same buffer set) is
// all ones with grammar_rows == 0.
TEST_F(StructuredOutputHttpTest, AJsonObjectRequestReachesTheEngineWithItsMask) {
  start_server(base_config());
  auto c = client();

  auto plain1 = c.Post("/v1/chat/completions", chat(), "application/json");
  ASSERT_TRUE(plain1 != nullptr);
  EXPECT_EQ(plain1->status, 200);
  const size_t after_plain1 = steps();

  auto constrained = c.Post("/v1/chat/completions", chat(kJsonObject), "application/json");
  ASSERT_TRUE(constrained != nullptr);
  EXPECT_EQ(constrained->status, 200) << constrained->body;
  const size_t after_constrained = steps();

  auto plain2 = c.Post("/v1/completions", completion(), "application/json");
  ASSERT_TRUE(plain2 != nullptr);
  EXPECT_EQ(plain2->status, 200);

  std::lock_guard<std::mutex> lk(fwd_.mu);
  ASSERT_GT(after_plain1, 0u);
  ASSERT_GT(after_constrained, after_plain1);
  ASSERT_GT(fwd_.steps.size(), after_constrained);
  for (size_t i = 0; i < fwd_.steps.size(); ++i) {
    const Step& s = fwd_.steps[i];
    ASSERT_EQ(s.rows.size(), 1u) << "step " << i;
    const bool is_grammar_step = i >= after_plain1 && i < after_constrained;
    EXPECT_EQ(s.grammar_rows, is_grammar_step ? 1 : 0) << "step " << i;
    EXPECT_EQ(s.rows[0].mask_all_ones, !is_grammar_step) << "step " << i;
  }
  // A JSON object starts with "{" (or whitespace): the first token the mask
  // allowed is not token 0, which an all-ones mask would have given.
  EXPECT_NE(fwd_.steps[after_plain1].rows[0].token, 0);
}

// gpt-oss: the request is served, the reasoning is free, and the mask starts with the first
// token of the final channel. The tokenizer is the byte-level fixture plus Harmony's tokens.
TEST_F(StructuredOutputHttpTest, AHarmonyReplyIsConstrainedFromItsFinalChannel) {
  std::ifstream in(std::string(TND_TEST_TOKENIZER_DIR) + "_bytelevel/tokenizer.json");
  ASSERT_TRUE(in.is_open());
  nlohmann::json tj = nlohmann::json::parse(in);
  const int kFinal = 262, kChannel = 263, kMessage = 264, kStart = 265, kReturn = 266;
  tj["model"]["vocab"]["final"] = kFinal;
  nlohmann::json proto = tj["added_tokens"][0];
  const std::pair<int, const char*> added[] = {{kChannel, "<|channel|>"}, {kMessage, "<|message|>"},
                                               {kStart, "<|start|>"}, {kReturn, "<|return|>"}};
  for (const auto& [id, text] : added) {
    proto["id"] = id;
    proto["content"] = text;
    tj["added_tokens"].push_back(proto);
  }
  const std::string dir = ::testing::TempDir() + "tnd_harmony_tokenizer";
  std::filesystem::create_directories(dir);
  std::ofstream(dir + "/tokenizer.json") << tj.dump();
  std::ofstream(dir + "/generation_config.json") << "{\"eos_token_id\": 266}";

  // analysis: one text token (id 5); then the final header.
  fwd_.lead = {kChannel, 5, kMessage, 5, 261, kStart, kChannel, kFinal, kMessage};
  fwd_.finish_after = static_cast<int>(fwd_.lead.size()) + 2;
  start_server(base_config(), true, dir);
  ASSERT_TRUE(tok_->is_harmony());
  ASSERT_NE(compiler_->harmony_answer_start(), nullptr);
  auto c = client();
  auto r = c.Post("/v1/chat/completions",
                  std::string("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                              "\"max_tokens\":32,") + kJsonObject + "}", "application/json");
  ASSERT_TRUE(r != nullptr);
  ASSERT_EQ(r->status, 200) << r->body;
  std::filesystem::remove_all(dir);

  std::lock_guard<std::mutex> lk(fwd_.mu);
  ASSERT_EQ(fwd_.steps.size(), fwd_.lead.size() + 2);
  for (size_t i = 0; i < fwd_.steps.size(); ++i) {
    ASSERT_EQ(fwd_.steps[i].rows.size(), 1u);
    EXPECT_EQ(fwd_.steps[i].rows[0].mask_all_ones, i < fwd_.lead.size()) << "step " << i;
  }
}

// Every accepted wire shape compiles against the fixture vocabulary and is
// served, on both endpoints.
TEST_F(StructuredOutputHttpTest, EachAcceptedShapeIsServed) {
  start_server(base_config());
  auto c = client();
  const char* shapes[] = {
      "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"n\","
      "\"schema\":{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},"
      "\"required\":[\"a\"]}}}",
      "\"structured_outputs\":{\"regex\":\"(yes|no)\"}",
      "\"structured_outputs\":{\"choice\":[\"yes\",\"no\"]}",
      "\"structured_outputs\":{\"grammar\":\"root ::= \\\"yes\\\" | \\\"no\\\"\"}",
      "\"structured_outputs\":{\"json_object\":true}",
  };
  for (const char* shape : shapes) {
    const size_t before = steps();
    auto r = c.Post("/v1/chat/completions", chat(shape), "application/json");
    ASSERT_TRUE(r != nullptr);
    EXPECT_EQ(r->status, 200) << shape << " -> " << r->body;
    auto r2 = c.Post("/v1/completions", completion(shape), "application/json");
    ASSERT_TRUE(r2 != nullptr);
    EXPECT_EQ(r2->status, 200) << shape << " -> " << r2->body;
    std::lock_guard<std::mutex> lk(fwd_.mu);
    ASSERT_GT(fwd_.steps.size(), before);
    EXPECT_EQ(fwd_.steps[before].grammar_rows, 1) << shape;
    EXPECT_FALSE(fwd_.steps[before].rows[0].mask_all_ones) << shape;
  }
}

// A stated admission deadline is the compile's budget. While another compile
// holds the compiler, a request whose deadline passes is answered 503 with
// Retry-After (its grammar is valid: a 400 would tell the client not to
// retry), nothing reaches the engine, and the same request with the same
// deadline is served once the compiler is free.
TEST_F(StructuredOutputHttpTest, AStatedDeadlineBoundsTheCompile) {
  start_server(base_config());
  auto c = client();
  for (const char* path : {"/v1/chat/completions", "/v1/completions"}) {
    const bool chat_route = std::string(path) == "/v1/chat/completions";
    const std::string body = chat_route ? chat(kJsonObject) : completion(kJsonObject);
    auto busy = compiler_->hold_compile_slots_for_test();
    httplib::Headers h = {{"X-Request-Deadline-Ms", "50"}};
    auto late = c.Post(path, h, body, "application/json");
    ASSERT_TRUE(late != nullptr);
    EXPECT_EQ(late->status, 503) << late->body;
    EXPECT_TRUE(late->has_header("Retry-After"));
    const auto err = nlohmann::json::parse(late->body)["error"];
    EXPECT_EQ(err["type"], "service_unavailable");
    EXPECT_EQ(err["code"], "grammar_compile_timeout");
    EXPECT_EQ(err["deadline_ms"], 50);
    EXPECT_GE(err["retry_after_ms"].get<uint64_t>(), 50u);
    EXPECT_EQ(steps(), 0u) << "a request refused at compile must not reach the engine";
    busy.release();
  }
  httplib::Headers h = {{"X-Request-Deadline-Ms", "60000"}};
  auto r = c.Post("/v1/chat/completions", h, chat(kJsonObject), "application/json");
  ASSERT_TRUE(r != nullptr);
  EXPECT_EQ(r->status, 200) << r->body;
  std::lock_guard<std::mutex> lk(fwd_.mu);
  ASSERT_FALSE(fwd_.steps.empty());
  EXPECT_EQ(fwd_.steps[0].grammar_rows, 1);
}

// min_tokens with a grammar is 400: below the floor a stop token would end the
// grammar and the tokens after it would be sampled with no constraint.
TEST_F(StructuredOutputHttpTest, AGrammarWithMinTokensIsFourHundred) {
  start_server(base_config());
  auto c = client();
  for (const char* path : {"/v1/chat/completions", "/v1/completions"}) {
    const bool chat_route = std::string(path) == "/v1/chat/completions";
    const std::string extra = std::string(kJsonObject) + ",\"min_tokens\":4";
    auto r = c.Post(path, chat_route ? chat(extra) : completion(extra), "application/json");
    ASSERT_TRUE(r != nullptr);
    EXPECT_EQ(r->status, 400) << r->body;
    EXPECT_EQ(error_type(r), "invalid_request_error");
    EXPECT_NE(error_message(r).find("min_tokens"), std::string::npos) << error_message(r);
  }
  EXPECT_EQ(steps(), 0u);
  auto plain = c.Post("/v1/chat/completions", chat("\"min_tokens\":2"), "application/json");
  ASSERT_TRUE(plain != nullptr);
  EXPECT_EQ(plain->status, 200) << "min_tokens without a grammar is unchanged";
}

// A malformed value and a grammar XGrammar rejects are both 400
// invalid_request_error, nothing reaches the engine, and the server goes on.
TEST_F(StructuredOutputHttpTest, AMalformedOrUncompilableGrammarIsFourHundred) {
  start_server(base_config());
  auto c = client();
  const char* bad[] = {
      "\"response_format\":{\"type\":\"json_schema\"}",                    // parse
      "\"response_format\":{\"type\":\"yaml\"}",                           // parse
      "\"structured_outputs\":{\"regex\":\"a\",\"choice\":[\"a\"]}",       // parse
      "\"structured_outputs\":{\"grammar\":\"this is not ebnf ::= ::=\"}", // compile
      "\"structured_outputs\":{\"regex\":\"(unclosed\"}",                  // compile
  };
  for (const char* b : bad) {
    for (const char* path : {"/v1/chat/completions", "/v1/completions"}) {
      const bool chat_route = std::string(path) == "/v1/chat/completions";
      auto r = c.Post(path, chat_route ? chat(b) : completion(b), "application/json");
      ASSERT_TRUE(r != nullptr);
      EXPECT_EQ(r->status, 400) << b;
      EXPECT_EQ(error_type(r), "invalid_request_error") << b;
    }
  }
  EXPECT_EQ(steps(), 0u) << "a refused request must not reach the engine";
  auto ok = c.Post("/v1/chat/completions", chat(), "application/json");
  ASSERT_TRUE(ok != nullptr);
  EXPECT_EQ(ok->status, 200);
}

// A regex, a schema `pattern` or a grammar whose compile would take seconds to
// minutes (a long run of items that may be empty; grammar_cost.h) is 400 on both
// endpoints, with the reason, while every compile slot is busy: the refusal
// takes no slot. The first body carries 512 times `.?` as a regex. The grammar
// is 64 times `[a-z]?` and then "y": in XGrammar's EBNF a `.` is part of a rule
// name, not any character, so `root ::= .?.?` names a rule that does not exist.
TEST_F(StructuredOutputHttpTest, AConstraintTooCostlyToCompileIsFourHundredAndTakesNoSlot) {
  start_server(base_config());
  auto c = client();
  std::string dots, letters;
  for (int i = 0; i < 512; ++i) dots += ".?";
  for (int i = 0; i < 64; ++i) letters += "[a-z]?";
  const std::string bad[] = {
      "\"structured_outputs\":{\"regex\":\"" + dots + "\"}",
      "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"s\",\"schema\":"
      "{\"type\":\"string\",\"pattern\":\"^" + dots + "$\"}}}",
      "\"structured_outputs\":{\"grammar\":\"root ::= " + letters + " \\\"y\\\"\"}",
  };
  auto busy = compiler_->hold_compile_slots_for_test();
  for (const std::string& b : bad) {
    for (const char* path : {"/v1/chat/completions", "/v1/completions"}) {
      const bool chat_route = std::string(path) == "/v1/chat/completions";
      auto r = c.Post(path, chat_route ? chat(b.c_str()) : completion(b.c_str()), "application/json");
      ASSERT_TRUE(r != nullptr);
      EXPECT_EQ(r->status, 400) << r->body;
      EXPECT_EQ(error_type(r), "invalid_request_error");
      EXPECT_NE(r->body.find("too costly to compile"), std::string::npos) << r->body;
      EXPECT_NE(r->body.find("items in a row that may each be empty"), std::string::npos) << r->body;
    }
  }
  busy.release();
  EXPECT_EQ(steps(), 0u) << "a refused request must not reach the engine";
  auto ok = c.Post("/v1/chat/completions", chat("\"structured_outputs\":{\"regex\":\"(yes|no)\"}"),
                   "application/json");
  ASSERT_TRUE(ok != nullptr);
  EXPECT_EQ(ok->status, 200) << ok->body;
}

// The bound on waiting compiles. With every slot busy and
// the queue full, the next request is 503 with Retry-After and its own code at
// once, with or without a stated deadline; nothing reaches the engine; the
// counters are on /metrics; and the same request is served once a slot is free.
TEST_F(StructuredOutputHttpTest, AFullCompileQueueIsFiveOhThreeWithRetryAfter) {
  GrammarCompilerOptions o = GrammarCompilerOptions::derive(4);
  o.max_short_waiting = 1;
  o.max_long_waiting = 1;
  start_server(base_config(), true, TND_TEST_TOKENIZER_DIR, &o);
  auto busy = compiler_->hold_compile_slots_for_test();
  // One request waits in each lane, on clients of their own.
  const std::string quick = chat("\"structured_outputs\":{\"regex\":\"(yes|no)\"}");
  const std::string slow = chat("\"structured_outputs\":{\"regex\":\"^[a-z]{1,160}$\"}");
  int waiting_status[2] = {0, 0};
  // These two wait for the whole test, and the long compile then runs at low
  // priority: a read timeout far above the fixture's 20 s, so that a loaded
  // machine does not fail them.
  auto patient_post = [this](const std::string& body) {
    httplib::Client pc("127.0.0.1", port_);
    pc.set_read_timeout(600, 0);
    pc.set_write_timeout(20, 0);
    auto r = pc.Post("/v1/chat/completions", body, "application/json");
    return r ? r->status : -1;
  };
  std::thread w1([&] { waiting_status[0] = patient_post(quick); });
  std::thread w2([&] { waiting_status[1] = patient_post(slow); });
  const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (true) {
    const auto st = compiler_->lanes().stats();
    if (st.short_waiting == 1 && st.long_waiting == 1) break;
    ASSERT_LT(std::chrono::steady_clock::now(), give_up);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  auto c = client();
  struct Case { const char* constraint; bool with_deadline; bool is_long; };
  for (const Case k : {Case{"\"structured_outputs\":{\"regex\":\"(a|b)\"}", false, false},
                       Case{"\"structured_outputs\":{\"regex\":\"(a|b)\"}", true, false},
                       Case{"\"structured_outputs\":{\"regex\":\"^[a-z]{1,161}$\"}", false, true}}) {
    for (const char* path : {"/v1/chat/completions", "/v1/completions"}) {
      const bool chat_route = std::string(path) == "/v1/chat/completions";
      httplib::Headers h;
      if (k.with_deadline) h = {{"X-Request-Deadline-Ms", "60000"}};
      const auto t0 = std::chrono::steady_clock::now();
      auto r = c.Post(path, h, chat_route ? chat(k.constraint) : completion(k.constraint), "application/json");
      ASSERT_TRUE(r != nullptr);
      // Far below the 60 s deadline one of the cases states: it did not wait for a slot.
      EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds(20)) << "it must not wait";
      EXPECT_EQ(r->status, 503) << r->body;
      ASSERT_TRUE(r->has_header("Retry-After"));
      // No long compile has ended here, so the long lane answers one
      // short_run_limit (1 s), as the short lane does.
      EXPECT_EQ(std::stoi(r->get_header_value("Retry-After")), 1) << (k.is_long ? "long" : "short");
      const auto err = nlohmann::json::parse(r->body)["error"];
      EXPECT_EQ(err["type"], "service_unavailable");
      EXPECT_EQ(err["code"], "grammar_compile_queue_full");
      EXPECT_GE(err["retry_after_ms"].get<uint64_t>(), 1000u);
      EXPECT_NE(err["message"].get<std::string>().find("already waiting"), std::string::npos) << r->body;
      // The wait counts from the stated deadline's start. With no deadline and
      // no metrics page (this fixture) no start is known, so it is 0. Until
      // 2026-12-26 it counted from 0 and gave the machine's uptime.
      if (k.with_deadline)
        EXPECT_LT(err["waited_ms"].get<uint64_t>(), 20000u) << r->body;
      else
        EXPECT_EQ(err["waited_ms"].get<uint64_t>(), 0u) << r->body;
    }
  }
  EXPECT_EQ(steps(), 0u) << "a refused request must not reach the engine";
  // A text past the size limit is the client's error, also now: 400, unread.
  {
    const std::string big(kDefaultMaxTextBytes + 1, 'a');
    auto r = c.Post("/v1/chat/completions", chat("\"structured_outputs\":{\"regex\":\"" + big + "\"}"),
                    "application/json");
    ASSERT_TRUE(r != nullptr);
    EXPECT_EQ(r->status, 400) << r->body.substr(0, 300);
    EXPECT_EQ(error_type(r), "invalid_request_error");
    EXPECT_NE(error_message(r).find("reads at most 262144 bytes"), std::string::npos);
  }
  // The lane counters, on the server's /metrics.
  auto m = c.Get("/metrics");
  ASSERT_TRUE(m != nullptr);
  EXPECT_EQ(m->status, 200);
  for (const char* line : {"tnd_grammar_compile_waiting{lane=\"short\",model_name=\"test-model\"} 1\n",
                           "tnd_grammar_compile_waiting{lane=\"long\",model_name=\"test-model\"} 1\n",
                           "tnd_grammar_compile_running{lane=\"short\",model_name=\"test-model\"} 2\n",
                           "tnd_grammar_compile_running{lane=\"recounted\",model_name=\"test-model\"} 0\n",
                           "tnd_grammar_compile_refusals_total{reason=\"queue_full_short\",model_name=\"test-model\"} 4\n",
                           "tnd_grammar_compile_refusals_total{reason=\"queue_full_long\",model_name=\"test-model\"} 2\n",
                           "tnd_grammar_compile_refusals_total{reason=\"text_size\",model_name=\"test-model\"} 1\n",
                           "tnd_grammar_compile_recounts_total{model_name=\"test-model\"} 0\n"})
    EXPECT_NE(m->body.find(line), std::string::npos) << line << m->body;
  busy.release();
  w1.join();
  w2.join();
  EXPECT_EQ(waiting_status[0], 200) << "the request that waited was served";
  EXPECT_EQ(waiting_status[1], 200);
  auto ok = c.Post("/v1/chat/completions", chat("\"structured_outputs\":{\"regex\":\"(a|b)\"}"), "application/json");
  ASSERT_TRUE(ok != nullptr);
  EXPECT_EQ(ok->status, 200) << ok->body;
}

// The place a per-tenant plugin attaches can be reached
// from a request. The tenant the identity stage wrote is the `owner` the
// admission policy sees; with no identity provider it is 0.
TEST_F(StructuredOutputHttpTest, TheTenantOfTheRequestReachesTheAdmissionPolicy) {
  tnd_admission_v1 identity{};
  identity.struct_size = sizeof(identity);
  identity.stage = TND_ADMIT_STAGE_IDENTITY;
  identity.admit = [](void*, const tnd_http_req*, tnd_request_ctx* rctx, tnd_admit_verdict* out) -> tnd_status {
    rctx->tenant_id = 42;
    out->verdict = TND_ADMIT_ADMIT;
    return TND_OK;
  };
  identity.release = [](void*, uint64_t, const tnd_usage*) {};
  start_server(base_config(), true, TND_TEST_TOKENIZER_DIR, nullptr, &identity);
  std::mutex mu;
  std::vector<uint64_t> owners;
  compiler_->set_admission_policy([&](const LaneCounts& counts, const std::vector<WaitingCompile>& w) {
    const int pick = default_admission(counts, w);
    if (pick >= 0) {
      std::lock_guard<std::mutex> lk(mu);
      owners.push_back(w[static_cast<size_t>(pick)].owner);
    }
    return pick;
  });
  auto c = client();
  auto chat_reply = c.Post("/v1/chat/completions", chat("\"structured_outputs\":{\"regex\":\"(yes|no)\"}"),
                           "application/json");
  auto text_reply = c.Post("/v1/completions", completion("\"structured_outputs\":{\"regex\":\"(no|yes)\"}"),
                           "application/json");
  ASSERT_TRUE(chat_reply != nullptr);
  ASSERT_TRUE(text_reply != nullptr);
  EXPECT_EQ(chat_reply->status, 200) << chat_reply->body;
  EXPECT_EQ(text_reply->status, 200) << text_reply->body;
  compiler_->set_admission_policy(nullptr); // before `owners` goes away
  std::lock_guard<std::mutex> lk(mu);
  EXPECT_EQ(owners, (std::vector<uint64_t>{42, 42}));
}

// What the compile gate refuses reaches
// the client with the gate's own status. 429 says the tenant used up its own
// allowance, 503 that the server is busy; both carry Retry-After.
TEST_F(StructuredOutputHttpTest, ACompileTheGateRefusesIsFourTwoNineWithRetryAfter) {
  tnd_admission_v1 identity{};
  identity.struct_size = sizeof(identity);
  identity.stage = TND_ADMIT_STAGE_IDENTITY;
  identity.admit = [](void*, const tnd_http_req*, tnd_request_ctx* rctx, tnd_admit_verdict* out) -> tnd_status {
    rctx->tenant_id = 42;
    out->verdict = TND_ADMIT_ADMIT;
    return TND_OK;
  };
  identity.release = [](void*, uint64_t, const tnd_usage*) {};
  record_metrics_ = true;
  start_server(base_config(), true, TND_TEST_TOKENIZER_DIR, nullptr, &identity);
  std::atomic<bool> over_budget{true};
  std::atomic<int> refuse_status{429};
  std::atomic<uint64_t> refuse_retry_ms{3500};
  CompileGate gate;
  gate.admit = [&](const CompileRequest& r) {
    CompileVerdict v;
    if (r.owner == 42 && over_budget.load()) {
      v.action = CompileVerdict::Action::kRefuse;
      v.status = refuse_status.load();
      v.retry_after_ms = refuse_retry_ms.load();
      v.code = "tenant_compile_budget";
      v.reason = "this tenant has used its grammar compile budget";
    }
    return v;
  };
  compiler_->set_compile_gate(gate);
  auto c = client();
  const char* constraint = "\"structured_outputs\":{\"regex\":\"(yes|no)\"}";
  for (const char* path : {"/v1/chat/completions", "/v1/completions"}) {
    const bool chat_route = std::string(path) == "/v1/chat/completions";
    auto r = c.Post(path, chat_route ? chat(constraint) : completion(constraint), "application/json");
    ASSERT_TRUE(r != nullptr);
    EXPECT_EQ(r->status, 429) << r->body;
    ASSERT_TRUE(r->has_header("Retry-After"));
    EXPECT_EQ(r->get_header_value("Retry-After"), "4") << "3,500 ms, rounded up to seconds";
    const auto err = nlohmann::json::parse(r->body)["error"];
    EXPECT_EQ(err["type"], "rate_limit_error");
    EXPECT_EQ(err["code"], "tenant_compile_budget");
    EXPECT_EQ(err["retry_after_ms"], 3500);
    EXPECT_EQ(err["message"], "this tenant has used its grammar compile budget");
    // No deadline stated: the wait counts from the handler's entry. Until
    // 2026-12-26 it counted from 0 and gave the machine's uptime.
    EXPECT_LT(err["waited_ms"].get<uint64_t>(), 20000u) << r->body;
  }
  // A 429 has no failure slot of its own: it is counted as "unknown", not as a
  // queue-full 503 (until 2026-12-26 it was).
  EXPECT_EQ(terminals(TerminalSlot::kFailedUnknown), 2u);
  EXPECT_EQ(terminals(TerminalSlot::kFailedQueueFull), 0u);
  // A gate that names 503 is a queue-full refusal; one that names 500 is a 500.
  // A retry time under 1 s is answered as 1 s: 0 would send the client back at once.
  refuse_status = 503;
  refuse_retry_ms = 0;
  {
    auto r = c.Post("/v1/chat/completions", chat(constraint), "application/json");
    ASSERT_TRUE(r != nullptr);
    EXPECT_EQ(r->status, 503) << r->body;
    EXPECT_EQ(r->get_header_value("Retry-After"), "1");
    EXPECT_EQ(nlohmann::json::parse(r->body)["error"]["retry_after_ms"], 1000);
  }
  refuse_status = 500;
  refuse_retry_ms = 200;
  {
    auto r = c.Post("/v1/completions", completion(constraint), "application/json");
    ASSERT_TRUE(r != nullptr);
    EXPECT_EQ(r->status, 500) << r->body;
    EXPECT_EQ(r->get_header_value("Retry-After"), "1");
  }
  EXPECT_EQ(terminals(TerminalSlot::kFailedQueueFull), 1u);
  EXPECT_EQ(terminals(TerminalSlot::kFailed500), 1u);
  EXPECT_EQ(terminals(TerminalSlot::kFailedUnknown), 2u);
  auto m = c.Get("/metrics");
  ASSERT_TRUE(m != nullptr);
  for (const char* line : {"tnd_request_failures_total{error_code=\"unknown\",model_name=\"test-model\"} 2\n",
                           "tnd_request_failures_total{error_code=\"503\",model_name=\"test-model\"} 1\n",
                           "tnd_request_failures_total{error_code=\"500\",model_name=\"test-model\"} 1\n"})
    EXPECT_NE(m->body.find(line), std::string::npos) << line << m->body;
  EXPECT_EQ(steps(), 0u) << "a refused request must not reach the engine";
  const auto st = compiler_->stats();
  EXPECT_EQ(st.refused_by_gate, 4u);
  EXPECT_EQ(st.lanes.short_admitted + st.lanes.long_admitted, 0u);
  // The same request once the tenant is within budget.
  over_budget.store(false);
  auto ok = c.Post("/v1/chat/completions", chat("\"structured_outputs\":{\"regex\":\"(yes|no)\"}"), "application/json");
  ASSERT_TRUE(ok != nullptr);
  EXPECT_EQ(ok->status, 200) << ok->body;
  compiler_->set_compile_gate(CompileGate{}); // before `over_budget` goes away
}

// Over HTTP: a costly pattern written in
// a form only the schema parser accepts is a 400 on both endpoints, and so is
// a constraint the estimate cannot read. Neither reaches the engine or the
// long lane.
TEST_F(StructuredOutputHttpTest, ACostlyPatternBehindALookaheadOrAFlagIsFourHundred) {
  start_server(base_config(), true);
  auto c = client();
  std::string run;
  for (int i = 0; i < 32; ++i) run += ".?";
  struct Case { std::string constraint; const char* says; };
  const std::vector<Case> cases = {
      {"\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"s\",\"schema\":"
       "{\"type\":\"string\",\"pattern\":\"^(?=a)" + run + "a$\"}}}", "items in a row that may each be empty"},
      {"\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"s\",\"schema\":"
       "{\"type\":\"string\",\"pattern\":\"(?i)^" + run + "a$\"}}}", "items in a row that may each be empty"},
      {"\"structured_outputs\":{\"grammar\":\"root ::= Regex(\\\"(?i)" + run + "a\\\")\"}",
       "items in a row that may each be empty"},
      {"\"structured_outputs\":{\"grammar\":\"root ::= Regex(\\\"\\\\\\\\p{L}" + run + "a\\\")\"}",
       "could not read it to estimate"}};
  for (const Case& k : cases) {
    for (const char* path : {"/v1/chat/completions", "/v1/completions"}) {
      const bool chat_route = std::string(path) == "/v1/chat/completions";
      auto r = c.Post(path, chat_route ? chat(k.constraint) : completion(k.constraint), "application/json");
      ASSERT_TRUE(r != nullptr);
      EXPECT_EQ(r->status, 400) << r->body;
      EXPECT_EQ(error_type(r), "invalid_request_error");
      EXPECT_NE(error_message(r).find(k.says), std::string::npos) << r->body;
    }
  }
  EXPECT_EQ(steps(), 0u);
  const auto st = compiler_->stats();
  EXPECT_EQ(st.refused_run_cost, 6u);
  EXPECT_EQ(st.refused_unreadable, 2u);
  EXPECT_EQ(st.lanes.long_admitted, 0u);
}

// Review of PR #1052 (2026-11-28): a schema nested past kMaxSchemaJsonDepth,
// and a body nested past kMaxRequestJsonDepth, are 400 on both endpoints; no
// step runs, and the server serves the next request.
TEST_F(StructuredOutputHttpTest, ADeeplyNestedSchemaOrBodyIsFourHundredAndTheServerGoesOn) {
  start_server(base_config());
  auto c = client();
  const std::string schema = nested_array_schema(kMaxSchemaJsonDepth + 1);
  const std::string rf = "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":"
                         "{\"name\":\"n\",\"schema\":" + schema + "}}";
  const std::string body_deep = "\"x\":" + std::string(kMaxRequestJsonDepth, '[') +
                                std::string(kMaxRequestJsonDepth, ']');
  for (const char* path : {"/v1/chat/completions", "/v1/completions"}) {
    const bool chat_route = std::string(path) == "/v1/chat/completions";
    auto r = c.Post(path, chat_route ? chat(rf) : completion(rf), "application/json");
    ASSERT_TRUE(r != nullptr);
    EXPECT_EQ(r->status, 400) << path;
    EXPECT_EQ(error_type(r), "invalid_request_error") << path;
    EXPECT_NE(error_message(r).find("nested too deeply"), std::string::npos) << error_message(r);

    auto b = c.Post(path, chat_route ? chat(body_deep) : completion(body_deep),
                    "application/json");
    ASSERT_TRUE(b != nullptr);
    EXPECT_EQ(b->status, 400) << path;
    EXPECT_NE(error_message(b).find("the request body"), std::string::npos) << error_message(b);
  }
  EXPECT_EQ(steps(), 0u) << "a refused request must not reach the engine";
  auto ok = c.Post("/v1/chat/completions", chat(), "application/json");
  ASSERT_TRUE(ok != nullptr);
  EXPECT_EQ(ok->status, 200);
}

// On a server that runs speculative decoding a request with a grammar
// is answered 400 at admission with a message that says why, on both endpoints
// and for a stream; the server keeps serving the next request.
TEST_F(StructuredOutputHttpTest, AGrammarUnderSpeculativeDecodingIsFourHundredAndTheServerGoesOn) {
  ServeConfig cfg = base_config();
  cfg.num_spec_tokens = 2;
  // The stub forward does not speak the speculative protocol, so nothing but
  // the refused requests is sent while speculation is on in this server.
  start_server(cfg);
  auto c = client();
  for (const char* path : {"/v1/chat/completions", "/v1/completions"}) {
    const bool chat_route = std::string(path) == "/v1/chat/completions";
    for (const char* stream : {"", ",\"stream\":true"}) {
      const std::string extra = std::string(kJsonObject) + stream;
      auto r = c.Post(path, chat_route ? chat(extra) : completion(extra), "application/json");
      ASSERT_TRUE(r != nullptr);
      EXPECT_EQ(r->status, 400);
      EXPECT_EQ(error_type(r), "invalid_request_error");
      EXPECT_NE(error_message(r).find("speculative decoding"), std::string::npos)
          << error_message(r);
    }
  }
  EXPECT_EQ(steps(), 0u);
  // Still serving: the control plane answers, and so does a second refusal.
  auto models = c.Get("/v1/models");
  ASSERT_TRUE(models != nullptr);
  EXPECT_EQ(models->status, 200);
  auto again = c.Post("/v1/chat/completions", chat(kJsonObject), "application/json");
  ASSERT_TRUE(again != nullptr);
  EXPECT_EQ(again->status, 400);
}

// A model whose logits are wider than its tokenizer (LM-head padding, as on the
// Qwen checkpoints) serves a grammar: the host mask keeps the
// tokenizer's width and the kernels never allow a column past it.
TEST_F(StructuredOutputHttpTest, AModelWithPaddedLogitsServesAGrammar) {
  ServeConfig cfg = base_config();
  cfg.logits_width = kFixtureVocab + 271;  // 8 more mask words per row, as Qwen2.5
  start_server(cfg);
  auto c = client();
  auto r = c.Post("/v1/chat/completions", chat(kJsonObject), "application/json");
  ASSERT_TRUE(r != nullptr);
  EXPECT_EQ(r->status, 200) << r->body;
  std::lock_guard<std::mutex> lk(fwd_.mu);
  ASSERT_FALSE(fwd_.steps.empty());
  EXPECT_EQ(fwd_.steps[0].grammar_rows, 1);
  EXPECT_FALSE(fwd_.steps[0].rows[0].mask_all_ones);
}

// The same server with speculation off serves a plain request after a refusal:
// the refusal comes from a model whose logits are narrower than its token mask.
TEST_F(StructuredOutputHttpTest, AfterARefusalTheNextPlainRequestIsServed) {
  ServeConfig cfg = base_config();
  cfg.logits_width = kFixtureVocab - 64;  // two fewer mask words per row than the host mask
  start_server(cfg);
  auto c = client();
  auto refused = c.Post("/v1/chat/completions", chat(kJsonObject), "application/json");
  ASSERT_TRUE(refused != nullptr);
  EXPECT_EQ(refused->status, 400);
  EXPECT_NE(error_message(refused).find("logits"), std::string::npos) << error_message(refused);
  EXPECT_EQ(steps(), 0u);

  auto ok = c.Post("/v1/chat/completions", chat(), "application/json");
  ASSERT_TRUE(ok != nullptr);
  EXPECT_EQ(ok->status, 200);
  std::lock_guard<std::mutex> lk(fwd_.mu);
  ASSERT_FALSE(fwd_.steps.empty());
  EXPECT_EQ(fwd_.steps[0].grammar_rows, 0);
  EXPECT_TRUE(fwd_.steps[0].rows[0].mask_all_ones);
}

// No compiler (start-up could not build one): 400, and plain requests are served.
TEST_F(StructuredOutputHttpTest, WithNoCompilerAGrammarRequestIsFourHundred) {
  start_server(base_config(), /*with_compiler=*/false);
  auto c = client();
  auto r = c.Post("/v1/completions", completion(kJsonObject), "application/json");
  ASSERT_TRUE(r != nullptr);
  EXPECT_EQ(r->status, 400);
  auto ok = c.Post("/v1/completions", completion(), "application/json");
  ASSERT_TRUE(ok != nullptr);
  EXPECT_EQ(ok->status, 200);
}

// The compiler refuses a tokenizer.json that does not fit the engine's mask.
TEST(GrammarCompilerService, RefusesAVocabularyWiderThanTheMask) {
  auto tok = tnd::tokenize::Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR);
  const std::string path = std::string(TND_TEST_TOKENIZER_DIR) + "/tokenizer.json";
  EXPECT_THROW(GrammarCompilerService::from_tokenizer_json(path, 30000, tok->stop_token_ids()),
               std::runtime_error);
  EXPECT_THROW(GrammarCompilerService::from_tokenizer_json(path, kFixtureVocab, {}),
               std::runtime_error);
  auto svc = GrammarCompilerService::from_tokenizer_json(path, kFixtureVocab, tok->stop_token_ids());
  EXPECT_EQ(svc->vocab_size(), kFixtureVocab);
  EXPECT_NE(svc->describe().find("30522"), std::string::npos);
}

TEST(GrammarCompilerService, ChoiceBecomesAnEbnfAlternation) {
  EXPECT_EQ(choice_as_grammar({"yes", "n\"o", "a\nb"}),
            "root ::= \"yes\" | \"n\\\"o\" | \"a\\nb\"");
}

// The compile budget itself, on the service: a deadline already past and a
// deadline that passes while other compiles hold every slot both throw
// GrammarCompileTimeout (never GrammarCompileError: the grammar is valid),
// the waiter returns at the deadline, and the service compiles afterwards.
TEST(GrammarCompilerService, AMissedDeadlineIsATimeoutAndTheServiceGoesOn) {
  auto tok = tnd::tokenize::Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR);
  auto svc = GrammarCompilerService::from_tokenizer_json(
      std::string(TND_TEST_TOKENIZER_DIR) + "/tokenizer.json", kFixtureVocab,
      tok->stop_token_ids());
  GrammarSpec spec;
  spec.kind = GrammarSpec::Kind::kJsonObject;
  const uint64_t ms = 1000000ull;

  EXPECT_THROW(svc->compile(spec, now_ns() - 1), GrammarCompileTimeout);

  {
    auto busy = svc->hold_compile_slots_for_test();
    const uint64_t t0 = now_ns();
    EXPECT_THROW(svc->compile(spec, t0 + 50 * ms), GrammarCompileTimeout);
    const uint64_t waited = now_ns() - t0;
    EXPECT_GE(waited, 50 * ms);
    EXPECT_LT(waited, 10000 * ms) << "the waiter must return at the deadline";
  }
  // The helper gave its wait up: both forms compile now.
  EXPECT_NE(svc->compile(spec, 0), nullptr);
  EXPECT_NE(svc->compile(spec, now_ns() + 60000 * ms), nullptr);

  // A grammar XGrammar rejects stays a GrammarCompileError under a deadline.
  GrammarSpec bad;
  bad.kind = GrammarSpec::Kind::kRegex;
  bad.text = "(unclosed";
  EXPECT_THROW(svc->compile(bad, now_ns() + 60000 * ms), GrammarCompileError);
}

// Review of PR #1052 (2026-11-28): the depth check runs before a compile slot
// is taken. While other compiles hold every slot, a schema past the bound is
// refused at once, so it never makes another request wait; a schema at the
// bound compiles.
TEST(GrammarCompilerService, ASchemaNestedPastTheBoundIsRefusedWithoutTakingTheCompileLock) {
  auto tok = tnd::tokenize::Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR);
  auto svc = GrammarCompilerService::from_tokenizer_json(
      std::string(TND_TEST_TOKENIZER_DIR) + "/tokenizer.json", kFixtureVocab,
      tok->stop_token_ids());
  GrammarSpec at;
  at.kind = GrammarSpec::Kind::kJsonSchema;
  at.text = nested_array_schema(kMaxSchemaJsonDepth);
  ASSERT_EQ(json_nesting_depth(at.text), kMaxSchemaJsonDepth);
  GrammarSpec past = at;
  past.text = nested_array_schema(kMaxSchemaJsonDepth + 1);
  const uint64_t ms = 1000000ull;
  {
    auto busy = svc->hold_compile_slots_for_test();
    // A check behind the slots would wait here; the stated deadline turns that
    // wait into GrammarCompileTimeout, so the test fails instead of hanging.
    const uint64_t t0 = now_ns();
    try {
      svc->compile(past, t0 + 5000 * ms);
      FAIL() << "a schema past the bound compiled";
    } catch (const GrammarCompileError& e) {
      EXPECT_NE(std::string(e.what()).find("nested too deeply"), std::string::npos) << e.what();
    }
    EXPECT_LT(now_ns() - t0, 1000 * ms) << "the refusal must not wait for a compile slot";
  }
  EXPECT_THROW(svc->compile(past, 0), GrammarCompileError);
  EXPECT_NE(svc->compile(at, 0), nullptr);
}

// XGrammar v0.2.9 (pinned 2026-11-28) compiles a bounded string through a
// counted-repetition path; v0.2.0 expanded `maxLength` and took 10.5 s for
// `maxLength: 256` on Qwen2.5's vocabulary, inside the one compile lock. Two
// things are pinned: the length is still enforced, and the compile stays cheap.
// The server refuses a `\x` escape with more than seven hex digits before XGrammar reads it, in a
// regex, a grammar and a schema's `pattern`; a shorter escape and a choice with the same characters
// still compile.
TEST(GrammarCompilerService, AHexEscapeLongerThanSevenDigitsIsRefused) {
  auto svc = GrammarCompilerService::from_vocab({"a", "A", "\\", "x", "4", "1", "<stop>"}, {6});
  const auto spec = [](GrammarSpec::Kind kind, std::string text) {
    GrammarSpec s;
    s.kind = kind;
    s.text = std::move(text);
    return s;
  };
  const GrammarSpec refused[] = {
      spec(GrammarSpec::Kind::kRegex, R"(a\x00000041)"),
      spec(GrammarSpec::Kind::kRegex, R"([\xFFFFFFFFFFFFFFFFFFFF-z])"),
      spec(GrammarSpec::Kind::kEbnf, R"(root ::= "a\x1234567890")"),
      spec(GrammarSpec::Kind::kJsonSchema, R"({"type":"string","pattern":"^\\x00000041$"})"),
      spec(GrammarSpec::Kind::kJsonSchema, R"({"type":"string","pattern":"^\u005cx00000041$"})"),
      spec(GrammarSpec::Kind::kJsonSchema,
           R"({"type":"object","properties":{"k":{"type":"array","items":{"type":"string","pattern":"\\xAAAAAAAAA"}}},"required":["k"]})"),
      // JSON can write the `x`, or a letter of the keyword, as a \u escape: the check reads the
      // decoded strings, not the request text.
      spec(GrammarSpec::Kind::kJsonSchema, R"({"type":"string","pattern":"\\\u0078123456789"})"),
      spec(GrammarSpec::Kind::kJsonSchema, R"({"type":"string","p\u0061ttern":"\u005C\u0078123456789"})"),
      spec(GrammarSpec::Kind::kJsonSchema,
           R"({"type":"object","p\u0061tternProperties":{"\\\u0078123456789":{"type":"string"}}})"),
  };
  for (const GrammarSpec &s : refused) {
    try {
      (void)svc->compile(s, 0);
      ADD_FAILURE() << "compiled: " << s.text;
    } catch (const GrammarCompileError &e) {
      EXPECT_NE(std::string(e.what()).find("more than 7 hex digits"), std::string::npos) << e.what();
    }
  }
  // Seven digits or fewer, an escaped backslash before `x`, and a schema string that is not a
  // pattern: none is refused for its escape.
  const GrammarSpec accepted[] = {
      spec(GrammarSpec::Kind::kRegex, R"(\x41\x0000041)"),
      spec(GrammarSpec::Kind::kRegex, R"(\\x41414141)"),
      spec(GrammarSpec::Kind::kEbnf, R"(root ::= "\x41" [\x61-\x7a])"),
      spec(GrammarSpec::Kind::kJsonSchema, R"({"type":"string","pattern":"^\\x41$"})"),
      spec(GrammarSpec::Kind::kJsonSchema, R"({"type":"string","pattern":"^\\\u007841$"})"),
      spec(GrammarSpec::Kind::kJsonSchema, R"({"type":"string","enum":["\\x0000000041"]})"),
      spec(GrammarSpec::Kind::kChoice, R"(["\\x0000000041","a"])"),
  };
  for (const GrammarSpec &s : accepted) EXPECT_NE(svc->compile(s, 0), nullptr) << s.text;
}

// No code point is above 10FFFF, so a `\U` escape above it is refused.
TEST(GrammarCompilerService, ACapitalUEscapeAboveTheLastCodePointIsRefused) {
  auto svc = GrammarCompilerService::from_vocab({"a", "A", "\\", "x", "U", "4", "1", "<stop>"}, {7});
  const auto spec = [](GrammarSpec::Kind kind, std::string text) {
    GrammarSpec s;
    s.kind = kind;
    s.text = std::move(text);
    return s;
  };
  const GrammarSpec refused[] = {
      spec(GrammarSpec::Kind::kRegex, R"(\U80000000)"),
      spec(GrammarSpec::Kind::kRegex, R"(a[\UFFFFFFFF-z])"),
      spec(GrammarSpec::Kind::kRegex, R"(\U00110000)"),
      spec(GrammarSpec::Kind::kEbnf, R"(root ::= "a\U80000000")"),
      spec(GrammarSpec::Kind::kEbnf, R"(root ::= [a-\Uf0000000])"),
      spec(GrammarSpec::Kind::kJsonSchema, R"({"type":"string","pattern":"^\\U80000000$"})"),
      spec(GrammarSpec::Kind::kJsonSchema, R"({"type":"string","pattern":"\u005c\u005580000000"})"),
      spec(GrammarSpec::Kind::kJsonSchema,
           R"({"type":"object","patternProperties":{"\\U90000000":{"type":"string"}}})"),
      spec(GrammarSpec::Kind::kJsonSchema,
           R"({"type":"object","propertyNames":{"pattern":"\\UABCDEF01"}})"),
  };
  for (const GrammarSpec &s : refused) {
    try {
      (void)svc->compile(s, 0);
      ADD_FAILURE() << "compiled: " << s.text;
    } catch (const GrammarCompileError &e) {
      EXPECT_NE(std::string(e.what()).find("above 10FFFF"), std::string::npos) << e.what();
    }
  }
  // A real code point, an escaped backslash before `U`, and a schema string that is not a pattern.
  const GrammarSpec accepted[] = {
      spec(GrammarSpec::Kind::kRegex, R"(\U00000041\U0010FFFF)"),
      spec(GrammarSpec::Kind::kRegex, R"(\\U80000000)"),
      spec(GrammarSpec::Kind::kEbnf, R"(root ::= "\U00000041" [\U00000061-\U0001F600])"),
      spec(GrammarSpec::Kind::kJsonSchema, R"({"type":"string","pattern":"^\\U00000041$"})"),
      spec(GrammarSpec::Kind::kJsonSchema, R"({"type":"string","enum":["\\U80000000"]})"),
      spec(GrammarSpec::Kind::kChoice, R"(["\\U80000000","a"])"),
  };
  for (const GrammarSpec &s : accepted) EXPECT_NE(svc->compile(s, 0), nullptr) << s.text;
}

TEST(GrammarCompilerService, ABoundedStringIsEnforcedAndCompilesFast) {
  // 0 = '"', 1 = 'a', 2 = the stop token.
  auto tiny = GrammarCompilerService::from_vocab({"\"", "a", "<stop>"}, {2});
  GrammarSpec three;
  three.kind = GrammarSpec::Kind::kJsonSchema;
  three.text = R"({"type":"string","maxLength":3})";
  auto st = tiny->compile(three, 0);
  ASSERT_NE(st, nullptr);
  EXPECT_TRUE(st->advance(0)) << "the opening quote";
  for (int i = 0; i < 3; ++i) EXPECT_TRUE(st->advance(1)) << "character " << i + 1;
  EXPECT_FALSE(st->advance(1)) << "a fourth character past maxLength 3 must be rejected";
  EXPECT_TRUE(st->advance(0)) << "the closing quote";
  EXPECT_TRUE(st->is_completed());

  // On the fixture's 30,522-token vocabulary, 100 properties with maxLength 256
  // compiled in 2,656.9 ms on v0.2.0 and 18.6 ms on v0.2.9 (session log
  // 2026-11-28-grammar-nesting-bound). The 500 ms budget fails the old cost by
  // 5x and leaves the new one a 27x margin for a slow runner.
  auto tok = tnd::tokenize::Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR);
  auto svc = GrammarCompilerService::from_tokenizer_json(
      std::string(TND_TEST_TOKENIZER_DIR) + "/tokenizer.json", kFixtureVocab,
      tok->stop_token_ids());
  std::string props, req;
  for (int i = 0; i < 100; ++i) {
    if (i) { props += ","; req += ","; }
    props += "\"p" + std::to_string(i) + "\":{\"type\":\"string\",\"maxLength\":256}";
    req += "\"p" + std::to_string(i) + "\"";
  }
  GrammarSpec wide;
  wide.kind = GrammarSpec::Kind::kJsonSchema;
  wide.text = "{\"type\":\"object\",\"properties\":{" + props + "},\"required\":[" + req +
              "],\"additionalProperties\":false}";
  const uint64_t t0 = now_ns();
  EXPECT_NE(svc->compile(wide, 0), nullptr);
  const double ms = static_cast<double>(now_ns() - t0) / 1e6;
  EXPECT_LT(ms, 500.0) << "100 x maxLength 256 took " << ms << " ms to compile";
}

namespace {
// One object with `n` string properties, the first `required` of them listed in
// "required".
std::string flat_object_schema(int n, int required) {
  std::string props, req;
  for (int i = 0; i < n; ++i) {
    if (i) props += ",";
    props += "\"p" + std::to_string(i) + "\":{\"type\":\"string\"}";
    if (i < required) {
      if (!req.empty()) req += ",";
      req += "\"p" + std::to_string(i) + "\"";
    }
  }
  return "{\"type\":\"object\",\"properties\":{" + props + "},\"required\":[" + req +
         "],\"additionalProperties\":false}";
}
}  // namespace

// What the width bounds count: properties over every object with a
// "properties" object, and the square of each object's optional count, summed.
TEST(GrammarCompilerService, SchemaWidthCountsPropertiesAndOptionalWeight) {
  EXPECT_EQ(schema_width(R"({"type":"string"})").properties, 0);
  const auto flat = schema_width(flat_object_schema(10, 4));
  EXPECT_EQ(flat.properties, 10);
  EXPECT_EQ(flat.optional_weight, 36);  // 6 optional
  // A nested object counts on its own; a required name that is not a property,
  // or one listed twice, makes nothing required.
  const auto nested = schema_width(
      R"({"type":"object","properties":{"a":{"type":"object","properties":)"
      R"({"x":{"type":"integer"},"y":{"type":"integer"}},"required":["x","x","nope"]}},)"
      R"("$defs":{"d":{"properties":{"k":{}}}},"anyOf":[{"properties":{"m":{},"n":{}}}]})");
  EXPECT_EQ(nested.properties, 1 + 2 + 1 + 2);
  EXPECT_EQ(nested.optional_weight, 1 + 1 + 1 + 4);
  EXPECT_THROW(schema_width("{not json"), std::exception);
}

// 2026-11-28: a schema at a width bound compiles; one past it is refused with a
// message that names the bound, before a compile slot is taken.
TEST(GrammarCompilerService, ASchemaWiderThanTheBoundIsRefusedWithoutTakingASlot) {
  auto tok = tnd::tokenize::Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR);
  auto svc = GrammarCompilerService::from_tokenizer_json(
      std::string(TND_TEST_TOKENIZER_DIR) + "/tokenizer.json", kFixtureVocab,
      tok->stop_token_ids());
  GrammarSpec spec;
  spec.kind = GrammarSpec::Kind::kJsonSchema;
  const uint64_t ms = 1000000ull;

  // Optional weight: 200 optional = 40,000 = the bound; 201 is past it.
  spec.text = flat_object_schema(200, 0);
  ASSERT_EQ(schema_width(spec.text).optional_weight, kMaxSchemaOptionalWeight);
  EXPECT_NE(svc->compile(spec, 0), nullptr);
  GrammarSpec optional_past = spec;
  optional_past.text = flat_object_schema(201, 0);
  // Property count: 5,001 required properties, optional weight 0.
  GrammarSpec count_past = spec;
  count_past.text = flat_object_schema(static_cast<int>(kMaxSchemaProperties) + 1,
                                       static_cast<int>(kMaxSchemaProperties) + 1);
  GrammarSpec not_json = spec;
  not_json.text = "{\"type\":\"object\",";
  {
    auto busy = svc->hold_compile_slots_for_test();
    const uint64_t t0 = now_ns();
    for (const auto *s : {&optional_past, &count_past, &not_json}) {
      try {
        svc->compile(*s, t0 + 5000 * ms);
        FAIL() << "a schema past a width bound compiled";
      } catch (const GrammarCompileError &e) {
        const std::string what = e.what();
        if (s == &optional_past)
          EXPECT_NE(what.find("too many optional properties"), std::string::npos) << what;
        else if (s == &count_past)
          EXPECT_NE(what.find("5001 object properties"), std::string::npos) << what;
        else
          EXPECT_NE(what.find("not valid JSON"), std::string::npos) << what;
      }
    }
    EXPECT_LT(now_ns() - t0, 1000 * ms) << "a width refusal must not wait for a compile slot";
  }
}

// Review of PR #1090 (2026-11-29): a keyword XGrammar v0.2.9 drops without an
// error would let the reply break the schema, so it is a 400 naming the keyword,
// before a compile slot is taken. Each refused case below was compiled with the
// pinned XGrammar and a violating value was accepted (session log
// 2026-11-29-grammar-unsupported-keywords). The look-alikes it does enforce, and a
// property merely NAMED like a keyword, still compile.
TEST(GrammarCompilerService, AKeywordTheGrammarWouldDropIsRefusedByName) {
  auto tok = tnd::tokenize::Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR);
  auto svc = GrammarCompilerService::from_tokenizer_json(
      std::string(TND_TEST_TOKENIZER_DIR) + "/tokenizer.json", kFixtureVocab,
      tok->stop_token_ids());
  const std::pair<const char *, const char *> refused[] = {
      {R"({"allOf":[{"type":"string"},{"enum":["yes","no"]}]})", "`allOf`"},
      {R"({"type":"object","properties":{"n":{"type":"number","multipleOf":0.5}}})",
       "`multipleOf`"},
      {R"({"type":"integer","multipleOf":5,"minimum":0})", "`multipleOf`"},
      {R"({"type":"array","items":{"type":"integer"},"uniqueItems":true})", "`uniqueItems`"},
      {R"({"type":"integer","not":{"const":3}})", "`not`"},
      {R"({"anyOf":[{"$ref":"https://example.com/s.json"},{"type":"null"}]})", "`$ref`"},
      {R"({"type":"string","pattern":"^a+$","maxLength":2})", "`maxLength`"},
  };
  GrammarSpec spec;
  spec.kind = GrammarSpec::Kind::kJsonSchema;
  const uint64_t ms = 1000000ull;
  {
    auto busy = svc->hold_compile_slots_for_test();
    const uint64_t t0 = now_ns();
    for (const auto &[schema, keyword] : refused) {
      spec.text = schema;
      try {
        svc->compile(spec, t0 + 5000 * ms);
        ADD_FAILURE() << "compiled a schema whose " << keyword << " would be dropped: " << schema;
      } catch (const GrammarCompileError &e) {
        EXPECT_NE(std::string(e.what()).find(keyword), std::string::npos) << e.what();
      } catch (const GrammarCompileTimeout &) {
        ADD_FAILURE() << "the check waited for a compile slot: " << schema;
      }
    }
  }
  for (const char *ok : {
           R"({"allOf":[{"type":"string"}]})",
           R"({"type":"integer","multipleOf":5})",
           R"({"type":"integer","multipleOf":5,"minimum":0,"maximum":100})",
           R"({"$defs":{"s":{"type":"string"}},"$ref":"#/$defs/s"})",
           R"({"type":"string","maxLength":2})",
           R"({"type":"object","properties":{"not":{"type":"string"},"allOf":{"type":"integer"}},)"
           R"("required":["not","allOf"]})",
       }) {
    spec.text = ok;
    EXPECT_NO_THROW(svc->compile(spec, 0)) << ok;
  }
}

// Shapes the pinned XGrammar wheel (0.2.9) compiles and then does not enforce,
// found after the first keyword list (PR #1107 review): each was compiled with
// Grammar.from_json_schema and a value the schema forbids was accepted
// (session log 2026-11-29-grammar-unsupported-keywords §3.1). The check needs
// no tokenizer, so this test calls it directly.
TEST(GrammarCompilerService, ASchemaShapeTheGrammarIgnoresIsRefusedByName) {
  const std::pair<const char *, const char *> refused[] = {
      {R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},)"
       R"("dependencies":{"a":["b"]}})", "`dependencies`"},
      {R"({"$defs":{"s":{"type":"integer"}},"$dynamicRef":"#/$defs/s"})", "`$dynamicRef`"},
      {R"({"$defs":{"s":{"type":"string"}},"$ref":"#/$defs/s","maxLength":2})",
       "`maxLength` beside `$ref`"},
      {R"({"type":"object","properties":{"a":{"type":"integer"}},"allOf":[{"required":["a"]}]})",
       "beside `allOf`"},
      {R"({"type":"integer","anyOf":[{"minimum":1},{"maximum":-5}]})", "`type` beside `anyOf`"},
      {R"({"anyOf":[{"type":"integer"}],"oneOf":[{"type":"string"}]})", "together with `oneOf`"},
      {R"({"type":"string","enum":["abc","a"],"maxLength":2})", "`maxLength` beside `enum`"},
      {R"({"type":"string","enum":["a",1]})", "not of the declared `type`"},
      {R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["z"]})",
       "`required` name \"z\""},
      {R"({"pattern":"^a+$"})", "`pattern` on a schema with no `type`"},
      {R"({"minimum":5})", "`minimum` on a schema with no `type`"},
      {R"({"oneOf":[{"type":"integer"},{"type":"number"}]})", "`oneOf` whose branches 0 and 1"},
      {R"({"oneOf":[{"type":"string","maxLength":5},{"type":"string","pattern":"^a"}]})",
       "`oneOf`"},
      // A branch with `properties` and no `type` accepts every non-object, so
      // the string from branch 1 also matches branch 0.
      {R"({"oneOf":[{"properties":{"a":{"type":"string"}},"required":["a"]},{"type":"string"}]})",
       "`oneOf` whose branches 0 and 1"},
      // A `const` discriminator tells objects apart only: a string from either
      // branch matches both.
      {R"({"oneOf":[{"type":["object","string"],"properties":{"k":{"const":"a"}},"required":["k"]},)"
       R"({"type":["object","string"],"properties":{"k":{"const":"b"}},"required":["k"]}]})",
       "`oneOf` whose branches 0 and 1"},
      // A `$ref` into a container the walk does not know: XGrammar follows it and
      // drops the keyword there (checked on the pinned wheel, PR #1107 review).
      {R"({"$ref":"#/components/schemas/X","components":{"schemas":{"X":{"type":"integer",)"
       R"("not":{"const":3}}}}})", "`not` at \"/components/schemas/X\""},
      {R"({"type":"object","properties":{"a":{"$ref":"#/x"}},"required":["a"],)"
       R"("x":{"type":"array","items":{"type":"integer"},"uniqueItems":true}})",
       "`uniqueItems` at \"/x\""},
      // An array index past the end, or too large for an index: std::stoul
      // threw before ("stoul"; PR #1107 verification 4, row 5).
      {R"({"prefixItems":[{"type":"string"}],"$ref":"#/prefixItems/99999999999999999999999"})",
       "points at nothing in this schema"},
      {R"({"type":"object","properties":{"a":{"$ref":"#/prefixItems/18446744073709551616"}},)"
       R"("prefixItems":[{}]})", "points at nothing in this schema"},
      {R"({"type":"object","properties":{"a":{"$ref":"#/x/3"}},"x":[{}]})", "`$ref` to \"#/x/3\""},
  };
  for (const auto &[schema, phrase] : refused) {
    const std::string why = unenforced_schema_keyword(schema);
    EXPECT_NE(why.find(phrase), std::string::npos) << schema << " -> \"" << why << "\"";
  }
  // Served: the probe shows each enforced, and a refusal here would break a
  // common client. The first is the shape forced_tool_schema builds.
  for (const char *ok : {
           R"({"type":"array","minItems":1,"items":{"type":"object","anyOf":[{"properties":)"
           R"({"name":{"type":"string","enum":["f"]},"parameters":{"type":"object"}},)"
           R"("required":["name","parameters"]}]}})",
           R"({"$defs":{"s":{"type":"integer"}},"description":"d","default":1,"$ref":"#/$defs/s"})",
           R"({"title":"t","default":null,"anyOf":[{"type":"integer"},{"type":"null"}]})",
           R"({"type":["string","null"],"enum":["a",null]})",
           R"({"oneOf":[{"type":"string"},{"type":"integer"}]})",
           R"({"$defs":{"A":{"type":"object","properties":{"k":{"const":"a"}},"required":["k"]},)"
           R"("B":{"type":"object","properties":{"k":{"const":"b"}},"required":["k"]}},)"
           R"("oneOf":[{"$ref":"#/$defs/A"},{"$ref":"#/$defs/B"}],"discriminator":{"propertyName":"k"}})",
           R"({"oneOf":[{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]},)"
           R"({"type":"object","properties":{"b":{"type":"integer"}},"required":["b"]}]})",
           R"({"oneOf":[{"type":"object","properties":{"k":{"const":"a"},"v":{"type":"string"}},)"
           R"("required":["k"],"additionalProperties":true},{"type":"object","properties":)"
           R"({"k":{"const":"b"}},"required":["k"],"additionalProperties":true}]})",
           R"({"items":{"type":"integer"},"minItems":2})",
           R"({"type":"object","propertyNames":{"pattern":"^a"}})",
           R"({"type":"object","properties":{"required":{"type":"string"},"enum":{"type":"integer"}}})",
       }) {
    EXPECT_EQ(unenforced_schema_keyword(ok), "") << ok;
  }
}

// The `oneOf` pair test compares `const` / `enum` values as JSON Schema does:
// two numbers are one value when they are equal as numbers, however they are
// spelled (PR #1107 verification 5). Before, an integral double was printed in
// full ("%.0f", 301 digits for 1e300) into a 64-byte buffer, so 1e300 and 1e301
// shared their first 63 digits and read as one value.
TEST(GrammarCompilerService, OneOfValuesAreComparedAsNumbers) {
  const char *same[] = {
      R"({"oneOf":[{"const":1},{"const":1.0}]})",
      R"({"oneOf":[{"const":0},{"const":-0.0}]})",
      R"({"oneOf":[{"const":1e300},{"const":1e300}]})",
      R"({"oneOf":[{"const":1e300},{"const":1.0000000000000001e300}]})",
      R"({"oneOf":[{"const":1e20},{"const":100000000000000000000}]})",
      R"({"oneOf":[{"const":9223372036854775808},{"const":9.223372036854775808e18}]})",
      R"({"oneOf":[{"const":-9223372036854775808},{"const":-9.223372036854775808e18}]})",
      R"({"oneOf":[{"enum":[2.5,3]},{"enum":[3.0]}]})",
      R"({"oneOf":[{"const":[1,2.0,{"a":1e2}]},{"const":[1.0,2,{"a":100}]}]})",
  };
  for (const char *schema : same)
    EXPECT_NE(unenforced_schema_keyword(schema).find("branches 0 and 1"), std::string::npos)
        << schema;
  const char *apart[] = {
      R"({"oneOf":[{"const":1},{"const":1.5}]})",
      R"({"oneOf":[{"const":1e300},{"const":2e300}]})",
      R"({"oneOf":[{"const":1e300},{"const":1e301}]})",
      R"({"oneOf":[{"const":9223372036854775807},{"const":9223372036854775808}]})",
      R"({"oneOf":[{"const":18446744073709551615},{"const":1.8446744073709552e19}]})",
      R"({"oneOf":[{"const":0.1},{"const":0.30000000000000004}]})",
      R"({"oneOf":[{"const":[1,2]},{"const":[2,1]}]})",
  };
  for (const char *schema : apart) EXPECT_EQ(unenforced_schema_keyword(schema), "") << schema;
}

// The check runs on the HTTP handler thread before a compile slot, so its cost
// must stay near linear in the schema (PR #1107 second review). Before the fix a
// 22-level `$defs` DAG of two-way `anyOf`s took 11.8 s (generated_type_bits
// followed every `$ref` path) and a 3,000-branch `oneOf` of `const`s took 4.7 s
// (every pair tested). Each schema below now takes a few ms on the dev host
// (session log 2026-11-29-grammar-unsupported-keywords §3.3); the 200 ms limit
// leaves room for a slow CI runner and still fails the old code by 10x or more.
TEST(GrammarCompilerService, ALargeOrDeepSchemaIsCheckedFast) {
  using nlohmann::json;
  auto timed = [](const json &schema, std::string *why) {
    const std::string text = schema.dump();
    const auto t0 = std::chrono::steady_clock::now();
    *why = unenforced_schema_keyword(text);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
        .count();
  };
  std::string why;
  // 24 levels: about 2^24 `$ref` walks without the per-node memo.
  json defs = json::object();
  for (int i = 0; i < 24; ++i) {
    const std::string next = "#/$defs/A" + std::to_string(i + 1);
    defs["A" + std::to_string(i)] = {{"anyOf", json::array({{{"$ref", next}}, {{"$ref", next}}})}};
  }
  defs["A24"] = {{"type", "string"}};
  const json dag = {{"$defs", defs}, {"$ref", "#/$defs/A0"}};
  EXPECT_LT(timed(dag, &why), 200.0);
  EXPECT_EQ(why, "");
  // 3,000 `const` branches: proved disjoint in one pass, served.
  json consts = json::array();
  for (int i = 0; i < 3000; ++i) consts.push_back({{"const", i}});
  EXPECT_LT(timed(json{{"oneOf", consts}}, &why), 200.0);
  EXPECT_EQ(why, "");
  // The same with a last branch equal to the one before it (2999 == 2999.0).
  consts.push_back({{"const", 2999.0}});
  EXPECT_LT(timed(json{{"oneOf", consts}}, &why), 200.0);
  EXPECT_NE(why.find("branches 2999 and 3000"), std::string::npos) << why;
  // 2,000 branches with a `const` discriminator: one pass, served.
  json tagged = json::array();
  for (int i = 0; i < 2000; ++i)
    tagged.push_back({{"type", "object"},
                      {"properties", {{"kind", {{"const", "k" + std::to_string(i)}}},
                                      {"v", {{"type", "integer"}}}}},
                      {"required", {"kind", "v"}}});
  EXPECT_LT(timed(json{{"oneOf", tagged}}, &why), 200.0);
  EXPECT_EQ(why, "");
  // 2,000 closed objects told apart only by their required keys: every pair
  // needs a test, so the work budget stops it and the schema is refused.
  json closed = json::array();
  for (int i = 0; i < 2000; ++i) {
    const std::string k = "p" + std::to_string(i);
    closed.push_back({{"type", "object"},
                      {"properties", {{k, {{"type", "integer"}}}}},
                      {"required", {k}}});
  }
  EXPECT_LT(timed(json{{"oneOf", closed}}, &why), 200.0);
  EXPECT_NE(why.find("check budget"), std::string::npos) << why;
  // 5,000 branches that `$ref` one definition whose property holds a
  // 20,000-value `enum` (214 KB), then the same with a 20,000-element `const`.
  // Before the per-node value-set cache each branch re-read the set: 18.6 s and
  // 6.9 s. Both are refused (every branch is the same schema).
  json big = json::array();
  for (int i = 0; i < 20000; ++i) big.push_back(i);
  for (const char *kw : {"enum", "const"}) {
    const json def = {{"type", "object"}, {"properties", {{"p", {{kw, big}}}}}};
    const json shared = {{"$defs", {{"A", def}}},
                         {"oneOf", json::array_t(5000, {{"$ref", "#/$defs/A"}})}};
    EXPECT_LT(timed(shared, &why), 200.0) << kw;
    EXPECT_NE(why.find("branches 0 and 1"), std::string::npos) << kw << ": " << why;
  }
  // PR #1107 verification 4 (the attack rows, scaled down; session log
  // 2026-11-29-grammar-unsupported-keywords §3.4). Rows 1 and 1b: 60 levels of
  // 2,000-byte keys over 20,000 children. Each child copied the whole 120 KB
  // path before (about 2.4 GB); now a node keeps its parent's index.
  const std::string long_key(2000, 'k');
  for (const char *kw : {"prefixItems", "anyOf"}) {
    json node = {{kw, json::array_t(20000, json(0))}};
    if (std::string(kw) == "prefixItems") node["type"] = "array";
    for (int i = 0; i < 60; ++i)
      node = {{"type", "object"}, {"properties", {{long_key + std::to_string(i), node}}}};
    EXPECT_LT(timed(node, &why), 200.0) << kw;
    EXPECT_EQ(why, "") << kw;
  }
  // Row 2: 2,000 `$ref`s into a 32-hop chain of 2,000-byte keys. Each walked
  // the whole chain before; now every hop is resolved once.
  {
    const std::string k(2000, 'q');
    json chain = json::object();
    for (int i = 0; i < 31; ++i)
      chain[k + std::to_string(i)] = {{"$ref", "#/$defs/" + k + std::to_string(i + 1)}};
    chain[k + "31"] = {{"type", "string"}};
    chain["a"] = {{"$ref", "#/$defs/" + k + "0"}};
    json refs = json::array();
    for (int i = 0; i < 2000; ++i) refs.push_back({{"$ref", "#/$defs/a"}, {"title", std::to_string(i)}});
    EXPECT_LT(timed(json{{"$defs", chain}, {"anyOf", refs}}, &why), 200.0);
    EXPECT_EQ(why, "");
  }
  // Row 3b: 1,000 required names that all `$ref` one 100 KB `const`. The
  // discriminator pass rehashed the `const` once per name before; now each set
  // is hashed once.
  {
    json props = json::object(), req = json::array();
    for (int i = 0; i < 1000; ++i) {
      props["p" + std::to_string(i)] = {{"$ref", "#/$defs/E"}};
      req.push_back("p" + std::to_string(i));
    }
    const json disc = {
        {"$defs",
         {{"E", {{"const", std::string(100000, 'x')}}},
          {"B", {{"type", "object"}, {"properties", props}, {"required", req}}},
          {"C", {{"type", "object"}, {"properties", {{"z", {{"type", "integer"}}}}},
                 {"required", {"z"}}}}}},
        {"oneOf", json::array({{{"$ref", "#/$defs/B"}}, {{"$ref", "#/$defs/C"}}})}};
    EXPECT_LT(timed(disc, &why), 200.0);
    EXPECT_EQ(why, "");
  }
  // Row 4: an `integer` branch, then 600 distinct `const`s sharing a 300-byte
  // prefix. The value pass proves the `const`s apart, so no pair of them is
  // compared byte by byte; served.
  {
    json br = json::array({{{"type", "integer"}}});
    for (int i = 0; i < 600; ++i) br.push_back({{"const", std::string(300, 'y') + std::to_string(i)}});
    EXPECT_LT(timed(json{{"oneOf", br}}, &why), 200.0);
    EXPECT_EQ(why, "");
  }
  // Names x branches: 1,500 branches `$ref` one definition with 1,500 required
  // properties, each an empty `enum`, so every discriminator pass reads every
  // branch. The work budget stops it.
  {
    json props = json::object(), req = json::array();
    for (int i = 0; i < 1500; ++i) {
      props["n" + std::to_string(i)] = {{"enum", json::array()}};
      req.push_back("n" + std::to_string(i));
    }
    json br = json::array_t(1500, {{"$ref", "#/$defs/D"}});
    br.push_back({{"type", "integer"}});
    const json names = {{"$defs", {{"D", {{"type", "object"}, {"properties", props},
                                          {"required", req}}}}},
                        {"oneOf", br}};
    EXPECT_LT(timed(names, &why), 200.0);
    EXPECT_NE(why.find("too costly to check"), std::string::npos) << why;
  }
  // PR #1107 verification 5 (session log 2026-11-29-grammar-unsupported-keywords
  // §3.5). float_const_arr: a `const` of 40,000 numbers from 1e300 to 9e300 (240
  // KB). Each was printed in full, 301 digits: about 300 ms on the dev host
  // before. A number's text is now at most 25 bytes.
  {
    json big = json::array();
    for (int i = 0; i < 40000; ++i) big.push_back((i % 9 + 1) * 1e300);
    const json arr = {{"oneOf", json::array({{{"type", "string"}}, {{"const", big}}})}};
    EXPECT_LT(timed(arr, &why), 200.0);
    EXPECT_EQ(why, "");
  }
  // pairskip: one `string` branch, then 20,000 distinct `const`s (first, then
  // last). Every pair was tested before, so the budget ran out and the schema
  // was refused (157 ms); now only the pairs with the `string` branch are tested.
  for (const bool last : {false, true}) {
    json br = json::array();
    if (!last) br.push_back({{"type", "string"}});
    for (int i = 0; i < 20000; ++i) br.push_back({{"const", i}});
    if (last) br.push_back({{"type", "string"}});
    EXPECT_LT(timed(json{{"oneOf", br}}, &why), 200.0) << last;
    EXPECT_EQ(why, "") << last;
    // A repeated value is still found, after the `string` branch too.
    br.push_back({{"const", 7.0}});
    timed(json{{"oneOf", br}}, &why);
    EXPECT_NE(why.find(last ? "branches 7 and 20001" : "branches 8 and 20001"),
              std::string::npos)
        << why;
  }
  // pairskip_dupmid (PR #1107 verification 6): one `string` branch, 8,000
  // distinct `const`s, a repeat of the last one, then 8,000 more. The value pass
  // stops at the repeat and never reads the 8,000 after it; the pair loop took
  // those for set-less branches and tested each against every earlier `const`
  // (178 ms on the dev host, then the budget refused the schema). Now set-ness
  // comes from the branch reads: about 12 ms, and the repeat is named.
  {
    json br = json::array({{{"type", "string"}}});
    for (int i = 0; i < 8000; ++i) br.push_back({{"const", i}});
    br.push_back({{"const", 7999}});
    for (int i = 0; i < 8000; ++i) br.push_back({{"const", 8000 + i}});
    EXPECT_LT(timed(json{{"oneOf", br}}, &why), 200.0);
    EXPECT_NE(why.find("branches 8000 and 8001"), std::string::npos) << why;
  }
}

// Compile slots: with one slot held, a second compile still runs; with every
// slot held, a compile under a deadline times out.
TEST(GrammarCompilerService, ACompileRunsWhileAnotherHoldsASlot) {
  GrammarCompilerOptions two;
  two.compile_slots = 2;
  auto svc = GrammarCompilerService::from_vocab({"\"", "a", "<stop>"}, {2}, two);
  GrammarSpec spec;
  spec.kind = GrammarSpec::Kind::kJsonObject;
  const uint64_t ms = 1000000ull;
  {
    auto one = svc->hold_compile_slots_for_test(1);
    EXPECT_NE(svc->compile(spec, now_ns() + 5000 * ms), nullptr);
  }
  {
    auto all = svc->hold_compile_slots_for_test();
    // A constraint not compiled yet waits for a slot. (`spec` was compiled
    // above: it is answered from the service's table and takes no slot.)
    GrammarSpec fresh;
    fresh.kind = GrammarSpec::Kind::kRegex;
    fresh.text = "a";
    EXPECT_THROW(svc->compile(fresh, now_ns() + 30 * ms), GrammarCompileTimeout);
    EXPECT_NE(svc->compile(spec, now_ns() + 30 * ms), nullptr);
  }
  EXPECT_NE(svc->compile(spec, 0), nullptr);

  // Concurrent compiles of distinct grammars on one compiler (the path a
  // ThreadSanitizer build checks for races).
  auto tok = tnd::tokenize::Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR);
  GrammarCompilerOptions four;
  four.compile_slots = 4;
  auto real = GrammarCompilerService::from_tokenizer_json(
      std::string(TND_TEST_TOKENIZER_DIR) + "/tokenizer.json", kFixtureVocab,
      tok->stop_token_ids(), four);
  std::vector<std::thread> threads;
  std::atomic<int> ok{0};
  for (int t = 0; t < 4; ++t)
    threads.emplace_back([&, t] {
      for (int i = 0; i < 3; ++i) {
        GrammarSpec s;
        s.kind = GrammarSpec::Kind::kJsonSchema;
        s.text = flat_object_schema(5 + t * 3 + i, t);
        if (real->compile(s, 0) != nullptr) ok.fetch_add(1);
      }
    });
  for (auto &th : threads) th.join();
  EXPECT_EQ(ok.load(), 12);
}

// The cache cap reaches XGrammar, and the cache stays under it.
TEST(GrammarCompilerService, TheCompiledGrammarCacheStaysUnderItsCap) {
  auto tok = tnd::tokenize::Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR);
  GrammarCompilerOptions small;
  small.cache_limit_bytes = int64_t{2} << 20;
  auto svc = GrammarCompilerService::from_tokenizer_json(
      std::string(TND_TEST_TOKENIZER_DIR) + "/tokenizer.json", kFixtureVocab,
      tok->stop_token_ids(), small);
  EXPECT_EQ(svc->cache_limit_bytes(), small.cache_limit_bytes);
  GrammarSpec spec;
  spec.kind = GrammarSpec::Kind::kJsonSchema;
  for (int n = 10; n < 40; ++n) {
    spec.text = flat_object_schema(n, n / 2);
    ASSERT_NE(svc->compile(spec, 0), nullptr);
    EXPECT_LE(svc->cache_size_bytes(), small.cache_limit_bytes) << "after " << n;
  }
  EXPECT_GT(svc->cache_size_bytes(), 0);
}

// derive(): half the host's threads (at least 2) for compiles, 2 slots below 16
// threads of budget, at most 8 threads per compile, a 512 MiB cache.
TEST(GrammarCompilerService, DeriveSizesSlotsThreadsAndCacheFromTheHost) {
  struct Row { unsigned hw; int slots; int threads; };
  for (const Row r : {Row{0, 2, 1}, Row{1, 2, 1}, Row{4, 2, 1}, Row{16, 2, 4},
                      Row{32, 2, 8}, Row{64, 4, 8}, Row{192, 12, 8}}) {
    const auto o = GrammarCompilerOptions::derive(r.hw);
    EXPECT_EQ(o.compile_slots, r.slots) << "hw " << r.hw;
    EXPECT_EQ(o.compile_threads, r.threads) << "hw " << r.hw;
    EXPECT_EQ(o.cache_limit_bytes, int64_t{512} << 20);
    EXPECT_LE(o.compile_slots * o.compile_threads, std::max(2u, r.hw / 2)) << "hw " << r.hw;
  }
  const GrammarCompilerOptions legacy;
  EXPECT_EQ(legacy.compile_slots, 1);
  EXPECT_EQ(legacy.cache_limit_bytes, -1);
}

// A mask row is whole 32-bit words. The bits of the last word past the
// vocabulary are logit columns with no token when the logits are wider than
// the tokenizer: a grammar row never allows them. 30,522 % 32 = 26.
TEST(GrammarCompilerService, AGrammarRowNeverAllowsABitPastTheVocabulary) {
  auto tok = tnd::tokenize::Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR);
  auto svc = GrammarCompilerService::from_tokenizer_json(
      std::string(TND_TEST_TOKENIZER_DIR) + "/tokenizer.json", kFixtureVocab,
      tok->stop_token_ids());
  GrammarSpec any; // allows almost every token: XGrammar's "set all, clear few" path
  any.kind = GrammarSpec::Kind::kRegex;
  any.text = "(.|\\n)*";
  auto state = svc->compile(any, 0);
  std::vector<uint32_t> row(kMaskWords, 0xFFFFFFFFu);
  state->fill_next_token_bitmask(row.data(), kFixtureVocab);
  int allowed = 0;
  for (int w = 0; w < kMaskWords; ++w) allowed += __builtin_popcount(row[w]);
  EXPECT_GT(allowed, kFixtureVocab / 2) << "the grammar must be on the mostly-allowed path";
  const uint32_t past = ~((uint32_t{1} << (kFixtureVocab % 32)) - 1u);
  EXPECT_EQ(row[kMaskWords - 1] & past, 0u);
}

// ---------------------------------------------------------------------------
// THE LATE TOKEN MASK ON THE ASYNC LOOP (AsyncForwardFns::apply_mask).
//
// The async loop schedules step k+1 before it folds step k, and the fold is
// what advances a grammar. With apply_mask, a greedy grammar row runs in step
// k+1 anyway: it is launched with an all-ones mask, listed in
// mask_deferred_rows, and its real mask arrives through apply_mask after step k
// is folded. Without apply_mask the row waits one step, as before.
//
// The stub forward samples the lowest token the row's mask allows, as a masked
// greedy sampler does. A deferred row's token is picked only in apply_mask,
// under the mask it delivers. The vocabulary is a=0, b=1, c=2, <stop>=3 and the
// grammar is the regex "abcab": a mask one token old would offer "a" twice.
// ---------------------------------------------------------------------------
namespace {

struct LateMaskRun {
  std::string grammar_text, plain_text, grammar_reason, plain_reason;
  int launches = 0;
  std::vector<int> grammar_launches;   // launch index of each step with the grammar row
  int grammar_rows_in_flight = 0;      // grammar rows launched ahead of their token
  int deferred_rows = 0;               // rows launched with a deferred mask
  int deferred_not_all_ones = 0;       // ... whose launched mask forbids a token
  int bad_grammar_row_counts = 0;      // num_grammar_rows counted a deferred row
  int apply_calls = 0;
  int order_errors = 0;                // apply_mask out of its place in the call order
  int rows_not_named = 0;              // a deferred row apply_mask did not name
  int named_after_finish = 0;          // rows of a request that finished in the fold
  int finished_masks_not_all_ones = 0; // ... whose delivered mask forbids a token
};

LateMaskRun run_late_mask_workload(bool with_apply_mask) {
  const std::vector<std::string> vocab = {"a", "b", "c", "<stop>"};
  auto compiler = GrammarCompilerService::from_vocab(vocab, {3});
  GrammarSpec spec;
  spec.kind = GrammarSpec::Kind::kRegex;
  spec.text = "abcab";

  LateMaskRun out;
  uint64_t grammar_id = 0;
  std::shared_ptr<CollectingSink> constrained = std::make_shared<CollectingSink>();
  auto lowest = [](uint32_t mask) {
    int32_t t = 0;
    while (t < 3 && !(mask & (1u << t))) ++t;
    return t;
  };
  struct Launched {
    std::vector<uint64_t> rid;
    std::vector<int32_t> tok;
    std::vector<uint8_t> fin;
    std::vector<int32_t> deferred;  // rows whose token waits for apply_mask
  };
  std::map<int32_t, Launched> pending;
  int32_t mask_due_slot = -1;  // a launched step whose deferred masks are due

  ForwardSampleFn unused = [](const tnd::BatchAssembler::AssembledBatch&,
      const ServerSamplingParams&, const std::vector<std::vector<int32_t>>*,
      const RowSampling*, uint64_t*, int32_t*, bool*, int32_t*, int32_t*, int32_t*) -> int32_t {
    ADD_FAILURE() << "the async loop never calls the synchronous forward";
    return 0;
  };
  DecodeFn decode = [&vocab](const std::vector<int32_t>& ids) {
    std::string s;
    for (int32_t id : ids) if (id >= 0 && id < 3) s += vocab[id];
    return s;
  };
  ServeConfig cfg;
  cfg.num_blocks = 64; cfg.max_num_seqs = 4; cfg.max_num_tokens = 64;
  cfg.vocab_size = 4; cfg.logits_width = 4;
  ServeLoop loop(cfg, unused, decode);
  loop.open_for_test();

  AsyncForwardFns fns;
  fns.launch = [&](const tnd::BatchAssembler::AssembledBatch& b,
                   const ServerSamplingParams&, const RowSampling*, int32_t slot) {
    if (mask_due_slot >= 0) ++out.order_errors;  // launched before the masks went out
    Launched p;
    std::vector<uint8_t> is_deferred(b.num_reqs, 0);
    for (int k = 0; k < b.num_mask_deferred_rows; ++k) {
      is_deferred[b.mask_deferred_rows[k]] = 1;
      p.deferred.push_back(b.mask_deferred_rows[k]);
    }
    int grammar_rows = 0;
    for (int i = 0; i < b.num_reqs; ++i) {
      const uint32_t mask = b.logit_bitmasks[i];  // 4 tokens: one word per row
      p.rid.push_back(b.req_ids[i]);
      p.tok.push_back(lowest(mask));
      p.fin.push_back(p.tok.back() == 3);
      if (b.req_ids[i] == grammar_id) {
        if (out.grammar_launches.empty() || out.grammar_launches.back() != out.launches)
          out.grammar_launches.push_back(out.launches);
        if (b.row_token_in_flight[i]) ++out.grammar_rows_in_flight;
      }
      if (is_deferred[i]) {
        ++out.deferred_rows;
        if (mask != 0xFFFFFFFFu) ++out.deferred_not_all_ones;
      } else if (b.req_ids[i] == grammar_id) {
        ++grammar_rows;
      }
    }
    if (b.num_grammar_rows != grammar_rows) ++out.bad_grammar_row_counts;
    if (!p.deferred.empty()) mask_due_slot = slot;
    ++out.launches;
    pending[slot] = std::move(p);
  };
  fns.collect = [&](int32_t slot, uint64_t* rid, int32_t* tok, bool* fin) -> int32_t {
    if (mask_due_slot == slot) ++out.order_errors;  // collected before its masks came
    Launched p = std::move(pending.at(slot));
    pending.erase(slot);
    for (size_t i = 0; i < p.rid.size(); ++i) {
      rid[i] = p.rid[i]; tok[i] = p.tok[i]; fin[i] = p.fin[i] != 0;
    }
    return static_cast<int32_t>(p.rid.size());
  };
  if (with_apply_mask) {
    fns.apply_mask = [&](int32_t slot, const int32_t* rows, const uint32_t* masks,
                         int32_t n, int32_t words) {
      ++out.apply_calls;
      // Once per launched step with deferred rows, after the step before it was collected.
      if (slot != mask_due_slot || pending.count(slot ^ 1) != 0) ++out.order_errors;
      mask_due_slot = -1;
      EXPECT_EQ(words, 1);
      Launched& p = pending.at(slot);
      std::vector<int32_t> named(rows, rows + n);
      for (int32_t r : p.deferred)
        if (std::find(named.begin(), named.end(), r) == named.end()) ++out.rows_not_named;
      for (int32_t k = 0; k < n; ++k) {
        const int32_t r = rows[k];
        p.tok[r] = lowest(masks[k]);
        p.fin[r] = p.tok[r] == 3;
        if (p.rid[r] == grammar_id && constrained->done) {
          ++out.named_after_finish;
          if (masks[k] != 0xFFFFFFFFu) ++out.finished_masks_not_all_ones;
        }
      }
    };
  }
  EXPECT_TRUE(loop.set_async_forward(std::move(fns)));

  auto plain = std::make_shared<CollectingSink>();
  ServerSamplingParams sp;
  sp.temperature = 0.0f;  // greedy: the forward can pick the row's token again
  sp.max_new_tokens = 12;
  loop.submit({1, 2, 0}, sp, {}, plain);
  grammar_id = loop.submit({0, 1, 2}, sp, {}, constrained, 0, {}, compiler->compile(spec)).id;
  loop.run_until_drained_for_test(/*max_steps=*/200);

  for (auto& d : plain->deltas) out.plain_text += d;
  for (auto& d : constrained->deltas) out.grammar_text += d;
  out.plain_reason = plain->finish_reason;
  out.grammar_reason = constrained->finish_reason;
  EXPECT_EQ(mask_due_slot, -1) << "a launched step never received its deferred masks";
  return out;
}

void expect_late_mask_text(const LateMaskRun& r) {
  // Every token was chosen under the mask of its own position.
  EXPECT_EQ(r.grammar_text, "abcab");
  EXPECT_EQ(r.grammar_reason, "stop");
  EXPECT_EQ(r.plain_text, std::string(12, 'a'));
  EXPECT_EQ(r.plain_reason, "length");
  EXPECT_EQ(r.order_errors, 0);
  EXPECT_EQ(r.bad_grammar_row_counts, 0) << "num_grammar_rows must not count a deferred row";
}

} // namespace

// (a) With apply_mask the grammar row is in every step from its first decode to
// its last, launched ahead of its token, and its mask arrives after the fold.
// On the old hold the row skips every second step: grammar_rows_in_flight is 0
// and the launches with the row have gaps.
TEST(ServeLoopGrammar, WithALateMaskAGrammarRowRunsInEveryDecodeStep) {
  const LateMaskRun r = run_late_mask_workload(/*with_apply_mask=*/true);
  expect_late_mask_text(r);
  ASSERT_GE(r.grammar_launches.size(), 6u);  // 5 letters and the stop token
  const int span = r.grammar_launches.back() - r.grammar_launches.front() + 1;
  EXPECT_EQ(span, static_cast<int>(r.grammar_launches.size())) << "the grammar row skipped a step";
  EXPECT_GE(r.grammar_rows_in_flight, 5);
  EXPECT_EQ(r.deferred_rows, r.grammar_rows_in_flight);
  EXPECT_EQ(r.deferred_not_all_ones, 0) << "a deferred row is launched with all ones";
  EXPECT_EQ(r.apply_calls, r.deferred_rows);  // one grammar row: one call per step that defers
  EXPECT_EQ(r.rows_not_named, 0);
}

// (b) Without apply_mask nothing is deferred: the grammar row waits for its
// token, as before.
TEST(ServeLoopGrammar, WithoutALateMaskAGrammarRowWaitsForItsToken) {
  const LateMaskRun r = run_late_mask_workload(/*with_apply_mask=*/false);
  expect_late_mask_text(r);
  EXPECT_EQ(r.grammar_rows_in_flight, 0);
  EXPECT_EQ(r.deferred_rows, 0);
  EXPECT_EQ(r.apply_calls, 0);
}

// (c) The stop token is folded between the launch of the step that carries the
// request's next row and that step's apply_mask. The finished request's row is
// still named, with an all-ones mask (its grammar is gone), and its token is
// dropped: the text ends at the stop token.
TEST(ServeLoopGrammar, ARowWhoseRequestFinishedInTheFoldIsNamedWithAllOnes) {
  const LateMaskRun r = run_late_mask_workload(/*with_apply_mask=*/true);
  expect_late_mask_text(r);
  EXPECT_GE(r.named_after_finish, 1);
  EXPECT_EQ(r.finished_masks_not_all_ones, 0);
}
