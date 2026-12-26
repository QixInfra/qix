// The request id: every response carries X-Request-Id, and the log
// lines of a request carry the same string.
//
// GPU-free: a real ServeLoop with a stub forward callback, a real HttpServer on
// an ephemeral port, and the in-repo tokenizer fixture. The pure rules (which
// ids are kept, what a new one looks like) are checked without a server.
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "csrc/server/tnd_httplib.h"

#include "csrc/server/chat_template.h"
#include "csrc/server/forward_bridge.h"
#include "csrc/server/http_server.h"
#include "csrc/server/request_id.h"
#include "csrc/server/request_id_http.h"
#include "csrc/server/serve_loop.h"
#include "csrc/server/sink.h"
#include "csrc/tokenize/tokenizer.h"
#include "raw_http.h"

using namespace tnd::server;

namespace {

const char *const kHeader = "X-Request-Id";

// One token per row; a request finishes after two.
struct TwoTokenForward {
  std::map<uint64_t, int> produced;
  std::mutex mu;
  int32_t operator()(const tnd::BatchAssembler::AssembledBatch &b, const ServerSamplingParams &,
                     const std::vector<std::vector<int32_t>> *, const RowSampling *, uint64_t *rid,
                     int32_t *tok, bool *fin, int32_t *, int32_t *, int32_t *) {
    std::lock_guard<std::mutex> lk(mu);
    for (int i = 0; i < b.num_reqs; ++i) {
      rid[i] = b.req_ids[i];
      tok[i] = 100 + i;
      fin[i] = ++produced[b.req_ids[i]] >= 2;
    }
    return b.num_reqs;
  }
};

bool is_generated(const std::string &id) {
  if (id.size() != 32)
    return false;
  for (const char c : id)
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
      return false;
  return true;
}

// The X-Request-Id values of a raw response head, in order.
std::vector<std::string> raw_ids(const std::string &head) {
  std::vector<std::string> out;
  const std::string key = "\r\nX-Request-Id: ";
  for (size_t at = head.find(key); at != std::string::npos; at = head.find(key, at + 1)) {
    const size_t from = at + key.size();
    out.push_back(head.substr(from, head.find("\r\n", from) - from));
  }
  return out;
}

// The lines of `log` that hold `needle`.
std::vector<std::string> lines_with(const std::string &log, const std::string &needle) {
  std::vector<std::string> out;
  size_t from = 0;
  while (from < log.size()) {
    size_t end = log.find('\n', from);
    if (end == std::string::npos)
      end = log.size();
    const std::string line = log.substr(from, end - from);
    if (line.find(needle) != std::string::npos)
      out.push_back(line);
    from = end + 1;
  }
  return out;
}

class RequestIdTest : public ::testing::Test {
protected:
  void SetUp() override {
    ::unsetenv("TND_SERVER_REQUEST_LOG");
    tok_ = tnd::tokenize::Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR);
    ASSERT_NE(tok_, nullptr);
    tmpl_.reset(new ChatTemplate(tok_->chat_template(), "", ""));
    ServeConfig cfg;
    cfg.num_blocks = 256;
    cfg.block_size = 16;
    cfg.max_num_seqs = 8;
    cfg.max_num_tokens = 4096;
    loop_.reset(new ServeLoop(cfg, std::ref(fwd_), [](const std::vector<int32_t> &ids) {
      return std::string(ids.size(), 'x');
    }));
  }

  void TearDown() override {
    stop_server();
    if (loop_)
      loop_->stop();
    loop_.reset();
    ::unsetenv("TND_SERVER_REQUEST_LOG");
  }

  void start_server() {
    loop_->start();
    server_.reset(new HttpServer(*loop_, *tmpl_, *tok_, "test-model", "127.0.0.1", 0));
    port_ = server_->prepare_and_bind();
    ASSERT_GT(port_, 0);
    serve_thread_ = std::thread([this] { server_->listen_after_bind(); });
  }

  // Stops the server and joins its workers, so every log line is written.
  void stop_server() {
    if (server_) {
      server_->stop();
      if (serve_thread_.joinable())
        serve_thread_.join();
      server_.reset();
    }
  }

  httplib::Client client() const {
    httplib::Client c("127.0.0.1", port_);
    c.set_read_timeout(10, 0);
    c.set_write_timeout(10, 0);
    return c;
  }

  static std::string chat_body(bool stream, const std::string &content = "hi") {
    return std::string("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"") +
           content + "\"}],\"max_tokens\":4,\"stream\":" + (stream ? "true" : "false") + "}";
  }

  TwoTokenForward fwd_;
  std::unique_ptr<tnd::tokenize::Tokenizer> tok_;
  std::unique_ptr<ChatTemplate> tmpl_;
  std::unique_ptr<ServeLoop> loop_;
  std::unique_ptr<HttpServer> server_;
  std::thread serve_thread_;
  int port_ = 0;
};

} // namespace

TEST(RequestIdRules, AnIdIsOneToOneHundredTwentyEightVisibleAsciiCharacters) {
  EXPECT_TRUE(valid_request_id("abc"));
  EXPECT_TRUE(valid_request_id("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"));
  EXPECT_TRUE(valid_request_id(std::string(128, 'a')));
  EXPECT_FALSE(valid_request_id(std::string(129, 'a')));
  EXPECT_FALSE(valid_request_id(""));
  EXPECT_FALSE(valid_request_id("two words"));
  EXPECT_FALSE(valid_request_id("tab\there"));
  EXPECT_FALSE(valid_request_id("line\nbreak"));
  EXPECT_FALSE(valid_request_id(std::string("nul\0byte", 8)));
  EXPECT_FALSE(valid_request_id("caf\xC3\xA9"));
  EXPECT_FALSE(valid_request_id("del\x7F"));
  EXPECT_EQ(request_id_field("abc"), " request_id=abc");
  EXPECT_EQ(request_id_field(""), "");
  const std::string id = new_request_id();
  EXPECT_TRUE(is_generated(id)) << id;
  EXPECT_TRUE(valid_request_id(id));
  EXPECT_NE(id, new_request_id());
}

TEST(RequestIdRules, TheDoneLineHoldsTheIdTheNumbersAndTheRouteAndNoOtherRequestText) {
  httplib::Request req;
  req.method = "POST";
  req.path = "/v1/x\ninjected line";
  req.body = "BODY-MARKER";
  req.set_header("Authorization", "Bearer HEADER-MARKER");
  req.params.emplace("q", "QUERY-MARKER");
  httplib::Response res;
  res.status = 200;
  res.set_header(kHeader, "abc");
  RequestNote note;
  note.engine_req = 17;
  const std::string line = request_done_line(req, res, note);
  EXPECT_EQ(line, "[TND-SERVE-REQUEST] [tnd] done request_id=abc req=17 POST /v1/x?injected?line "
                  "status=200 total_ms=-1");
  note.engine_req = 0;
  EXPECT_NE(request_done_line(req, res, note).find(" req=- "), std::string::npos);
}

// A worker thread serves many requests. The note it keeps for the log line is
// cleared at the start of each one, with the request log on or off, so a later
// reader never gets the engine number of an earlier request.
TEST(RequestIdRules, TheWorkersNoteStartsEmptyForEveryRequestWithTheLogOff) {
  httplib::Server srv;
  srv.new_task_queue = [] { return new httplib::ThreadPool(1); }; // one worker serves both
  install_request_id(srv);                                        // no log sink
  srv.Get("/submit", [](const httplib::Request &, httplib::Response &res) {
    note_engine_request(17);
    res.set_content(std::to_string(request_note().engine_req), "text/plain");
  });
  srv.Get("/peek", [](const httplib::Request &, httplib::Response &res) {
    res.set_content(std::to_string(request_note().engine_req), "text/plain");
  });
  const int port = srv.bind_to_any_port("127.0.0.1");
  ASSERT_GT(port, 0);
  std::thread serve([&srv] { srv.listen_after_bind(); });
  srv.wait_until_ready();
  {
    httplib::Client c("127.0.0.1", port);
    c.set_keep_alive(true);
    auto first = c.Get("/submit");
    auto second = c.Get("/peek");
    EXPECT_TRUE(first && first->body == "17") << (first ? first->body : "no answer");
    EXPECT_TRUE(second && second->body == "0")
        << "the second request read the first one's engine number: "
        << (second ? second->body : "no answer");
  }
  srv.stop();
  serve.join();
}

// A request sent with an id gets the same id
// back on success, on error and on a stream.
TEST_F(RequestIdTest, AClientsIdComesBackOnSuccessOnErrorAndOnAStream) {
  start_server();
  auto c = client();
  const httplib::Headers abc{{kHeader, "abc"}};

  auto ok = c.Post("/v1/chat/completions", abc, chat_body(false), "application/json");
  ASSERT_TRUE(ok);
  EXPECT_EQ(ok->status, 200) << ok->body;
  EXPECT_EQ(ok->get_header_value(kHeader), "abc");
  EXPECT_EQ(ok->get_header_value_count(kHeader), 1u);

  auto completion = c.Post("/v1/completions", abc,
                           R"({"model":"m","prompt":"hi","max_tokens":4})", "application/json");
  ASSERT_TRUE(completion);
  EXPECT_EQ(completion->status, 200) << completion->body;
  EXPECT_EQ(completion->get_header_value(kHeader), "abc");

  auto bad = c.Post("/v1/chat/completions", abc, "{not json", "application/json");
  ASSERT_TRUE(bad);
  EXPECT_EQ(bad->status, 400) << bad->body;
  EXPECT_EQ(bad->get_header_value(kHeader), "abc");

  auto stream = c.Post("/v1/chat/completions", abc, chat_body(true), "application/json");
  ASSERT_TRUE(stream);
  EXPECT_EQ(stream->status, 200);
  EXPECT_EQ(stream->get_header_value("Content-Type"), "text/event-stream");
  EXPECT_NE(stream->body.find("data: [DONE]"), std::string::npos) << stream->body;
  EXPECT_EQ(stream->get_header_value(kHeader), "abc");
  EXPECT_EQ(stream->get_header_value_count(kHeader), 1u);

  // Routes with no inference, a route that does not exist, and a lower-case name.
  auto health = c.Get("/health", abc);
  ASSERT_TRUE(health);
  EXPECT_EQ(health->get_header_value(kHeader), "abc");
  auto missing = c.Get("/no/such/route", httplib::Headers{{"x-request-id", "abc"}});
  ASSERT_TRUE(missing);
  EXPECT_EQ(missing->status, 404);
  EXPECT_EQ(missing->get_header_value(kHeader), "abc");
}

TEST_F(RequestIdTest, ARequestWithNoIdGetsANewOneUniqueAcrossAThousandRequests) {
  start_server();
  auto post = client().Post("/v1/chat/completions", chat_body(false), "application/json");
  ASSERT_TRUE(post);
  EXPECT_EQ(post->status, 200);
  EXPECT_TRUE(is_generated(post->get_header_value(kHeader))) << post->get_header_value(kHeader);

  // Four clients at once, so several HTTP workers each use their own generator.
  std::mutex mu;
  std::set<std::string> ids;
  std::atomic<int> answered{0}, malformed{0};
  std::vector<std::thread> clients;
  for (int t = 0; t < 4; ++t)
    clients.emplace_back([&] {
      auto c = client();
      for (int i = 0; i < 250; ++i) {
        auto r = c.Get("/health");
        if (!r)
          continue;
        ++answered;
        const std::string id = r->get_header_value(kHeader);
        if (!is_generated(id))
          ++malformed;
        std::lock_guard<std::mutex> lk(mu);
        ids.insert(id);
      }
    });
  for (auto &t : clients)
    t.join();
  EXPECT_EQ(answered.load(), 1000);
  EXPECT_EQ(malformed.load(), 0);
  EXPECT_EQ(ids.size(), 1000u);
}

TEST_F(RequestIdTest, AnIdThatIsTooLongOrNotPrintableIsReplacedNotEchoed) {
  start_server();
  auto c = client();
  const std::string longest(128, 'k'), too_long(129, 'k');
  auto kept = c.Get("/health", httplib::Headers{{kHeader, longest}});
  ASSERT_TRUE(kept);
  EXPECT_EQ(kept->get_header_value(kHeader), longest);
  for (const std::string &sent : {too_long, std::string("two words"), std::string("caf\xC3\xA9")}) {
    auto r = c.Post("/v1/chat/completions", httplib::Headers{{kHeader, sent}}, chat_body(false),
                    "application/json");
    ASSERT_TRUE(r) << sent;
    EXPECT_EQ(r->status, 200) << "an unusable id never fails the request";
    EXPECT_TRUE(is_generated(r->get_header_value(kHeader))) << r->get_header_value(kHeader);
    EXPECT_EQ(r->get_header_value_count(kHeader), 1u);
  }

  // Bytes an HTTP client library will not send are written to the socket as is.
  const auto raw_get = [this](const std::string &id_lines) {
    return tnd_test::raw_http(
        port_, "GET /health HTTP/1.1\r\nHost: x\r\n" + id_lines + "Connection: close\r\n\r\n", 5000);
  };
  for (const std::string &sent : {std::string("a\x01" "b"), std::string("a\tb"), std::string("a\x7F"),
                                  std::string("a%0Ab"), std::string("")}) {
    const auto r = raw_get("X-Request-Id: " + sent + "\r\n");
    ASSERT_TRUE(r.complete) << sent;
    const auto ids = raw_ids(r.head);
    ASSERT_EQ(ids.size(), 1u) << r.head;
    EXPECT_TRUE(is_generated(ids[0])) << r.head;
  }
  // Two values: the first one is the id, and the response carries it once.
  const auto two = raw_get("X-Request-Id: first-1\r\nX-Request-Id: second-2\r\n");
  ASSERT_TRUE(two.complete);
  EXPECT_EQ(raw_ids(two.head), std::vector<std::string>{"first-1"}) << two.head;
  // A request httplib cannot parse never reaches a route. Its 400 has an id too.
  const auto garbage = tnd_test::raw_http(port_, "NOT-HTTP\r\n\r\n", 5000);
  EXPECT_EQ(garbage.status, 400) << garbage.head;
  const auto ids = raw_ids(garbage.head);
  ASSERT_EQ(ids.size(), 1u) << garbage.head;
  EXPECT_TRUE(is_generated(ids[0])) << garbage.head;
}

// One search for the id finds the request's
// log lines. The line names the engine's request number and never the prompt.
TEST_F(RequestIdTest, WithTheRequestLogOnOneSearchForTheIdFindsTheRequestAndNoPrompt) {
  ::setenv("TND_SERVER_REQUEST_LOG", "1", 1);
  testing::internal::CaptureStderr();
  start_server();
  {
    auto c = client();
    auto ok = c.Post("/v1/chat/completions?note=QUERY-MARKER-zebra",
                     httplib::Headers{{kHeader, "find-me-42"}},
                     chat_body(false, "PROMPT-MARKER-zebra"), "application/json");
    EXPECT_TRUE(ok && ok->status == 200);
    auto stream = c.Post("/v1/chat/completions", httplib::Headers{{kHeader, "find-me-43"}},
                         chat_body(true, "PROMPT-MARKER-zebra"), "application/json");
    EXPECT_TRUE(stream && stream->status == 200);
    auto bad = c.Post("/v1/chat/completions", httplib::Headers{{kHeader, "find-me-44"}},
                      "{\"PROMPT-MARKER-zebra", "application/json");
    EXPECT_TRUE(bad && bad->status == 400);
  }
  stop_server();
  const std::string log = testing::internal::GetCapturedStderr();

  const auto ok_lines = lines_with(log, "request_id=find-me-42 ");
  ASSERT_EQ(ok_lines.size(), 1u) << log;
  EXPECT_EQ(ok_lines[0].rfind("[TND-SERVE-REQUEST] [tnd] done request_id=find-me-42 req=", 0), 0u)
      << ok_lines[0];
  EXPECT_NE(ok_lines[0].find(" POST /v1/chat/completions status=200 total_ms="), std::string::npos)
      << ok_lines[0];
  EXPECT_EQ(ok_lines[0].find("req=-"), std::string::npos) << "the engine's number is on the line";

  const auto stream_lines = lines_with(log, "request_id=find-me-43 ");
  ASSERT_EQ(stream_lines.size(), 1u) << log;
  EXPECT_NE(stream_lines[0].find(" status=200 "), std::string::npos) << stream_lines[0];
  EXPECT_EQ(stream_lines[0].find("req=-"), std::string::npos) << stream_lines[0];
  // Two accepted requests: two different engine numbers.
  const auto req_of = [](const std::string &line) {
    const size_t at = line.find(" req=") + 5;
    return line.substr(at, line.find(' ', at) - at);
  };
  EXPECT_NE(req_of(ok_lines[0]), req_of(stream_lines[0]));

  const auto bad_lines = lines_with(log, "request_id=find-me-44 ");
  ASSERT_EQ(bad_lines.size(), 1u) << log;
  EXPECT_NE(bad_lines[0].find(" req=- POST /v1/chat/completions status=400 "), std::string::npos)
      << bad_lines[0];

  EXPECT_EQ(log.find("MARKER-zebra"), std::string::npos) << "no request text in the log";
}

TEST_F(RequestIdTest, TheRequestLogIsOffUnlessAsked) {
  testing::internal::CaptureStderr();
  start_server();
  auto ok = client().Post("/v1/chat/completions", httplib::Headers{{kHeader, "quiet-1"}},
                          chat_body(false), "application/json");
  EXPECT_TRUE(ok && ok->status == 200);
  stop_server();
  const std::string log = testing::internal::GetCapturedStderr();
  EXPECT_EQ(log.find("quiet-1"), std::string::npos) << log;
  EXPECT_EQ(log.find("] done "), std::string::npos) << log;
}

// The driver's own line about one request carries the id beside the engine's
// number. A 5,000-token prompt is past this loop's 4,096-token KV pool, so the
// driver rejects it; the HTTP layer refuses such a request before submit, so
// the test submits to the loop directly, as a caller with no HTTP layer does.
TEST_F(RequestIdTest, TheDriversRejectLineCarriesTheIdBesideTheEngineNumber) {
  testing::internal::CaptureStderr();
  loop_->start();
  auto named = std::make_shared<CollectingSink>();
  named->request_id = "direct-9";
  ServerSamplingParams sp;
  sp.max_new_tokens = 4;
  const auto a = loop_->submit(std::vector<int32_t>(5000, 7), sp, named);
  auto unnamed = std::make_shared<CollectingSink>();
  const auto b = loop_->submit(std::vector<int32_t>(5000, 7), sp, unnamed);
  const bool finished = a.accepted && b.accepted &&
                        named->wait_done_for(std::chrono::seconds(10)) &&
                        unnamed->wait_done_for(std::chrono::seconds(10));
  loop_->stop();
  const std::string log = testing::internal::GetCapturedStderr();
  ASSERT_TRUE(finished) << log;
  const std::string with_id = "[tnd] REJECT req " + std::to_string(a.id) + " request_id=direct-9: ";
  EXPECT_NE(log.find(with_id), std::string::npos) << log;
  // A request with no id keeps the line it had before.
  const std::string without = "[tnd] REJECT req " + std::to_string(b.id) + ": ";
  EXPECT_NE(log.find(without), std::string::npos) << log;
}

// The driver's other line about one request: a request that stated a deadline
// and was still waiting when it passed. A filler holds most of the 4,096-token
// pool and never finishes, so the second request cannot be placed and its
// 200 ms deadline passes in the queue.
TEST(RequestIdDriver, TheQueueTimeoutLineCarriesTheIdBesideTheEngineNumber) {
  struct HoldingForward {
    std::shared_ptr<std::atomic<bool>> hold = std::make_shared<std::atomic<bool>>(true);
    int32_t operator()(const tnd::BatchAssembler::AssembledBatch &b, const ServerSamplingParams &,
                       const std::vector<std::vector<int32_t>> *, const RowSampling *,
                       uint64_t *rid, int32_t *tok, bool *fin, int32_t *, int32_t *, int32_t *) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      for (int i = 0; i < b.num_reqs; ++i) {
        rid[i] = b.req_ids[i];
        tok[i] = 100;
        fin[i] = !hold->load();
      }
      return b.num_reqs;
    }
  };
  HoldingForward fwd;
  ServeConfig cfg;
  cfg.num_blocks = 256;
  cfg.block_size = 16;
  cfg.max_num_seqs = 8;
  cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, fwd, [](const std::vector<int32_t> &ids) {
    return std::string(ids.size(), 'x');
  });

  testing::internal::CaptureStderr();
  loop.start();
  ServerSamplingParams fill_sp;
  fill_sp.max_new_tokens = 1000;
  auto filler = std::make_shared<CollectingSink>();
  const auto f = loop.submit(std::vector<int32_t>(3000, 7), fill_sp, filler);
  bool running = false;
  for (int k = 0; k < 1000 && !running; ++k) {
    running = loop.num_running() == 1;
    if (!running)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  ServerSamplingParams sp;
  sp.max_new_tokens = 1000;
  AdmissionDeadline deadline;
  deadline.start_ns = now_ns();
  deadline.budget_ms = 200;
  auto late = std::make_shared<CollectingSink>();
  late->request_id = "late-7";
  const auto l = loop.submit(std::vector<int32_t>(3000, 7), sp, late, deadline.start_ns, deadline);
  const bool answered = l.accepted && late->wait_done_for(std::chrono::seconds(20));
  fwd.hold->store(false);
  loop.stop();
  const std::string log = testing::internal::GetCapturedStderr();

  ASSERT_TRUE(f.accepted) << log;
  ASSERT_TRUE(running) << "the filler never ran, so nothing held the pool\n" << log;
  ASSERT_TRUE(answered) << log;
  EXPECT_TRUE(late->refused) << "the request was not timed out in the queue\n" << log;
  const std::string with_id =
      "[tnd] QUEUE TIMEOUT req " + std::to_string(l.id) + " request_id=late-7: waited ";
  EXPECT_NE(log.find(with_id), std::string::npos) << log;
}
