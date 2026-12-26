// The request id on an httplib server: read it from the request, write it on
// every response. csrc/server/request_id.h says what the id is.
//
// `install_request_id` is the one call a TND server makes. It sets three
// cpp-httplib handlers, so no route handler has to remember the header:
//
//   - before routing: the request's `X-Request-Id` becomes exactly one valid
//     value. A valid id from the client stays as sent. A missing, empty,
//     too-long or non-printable one is replaced by a new id. From here on
//     `request_id_of(req)` is the request's id for every handler, for the
//     router's forward and for the log.
//   - before the response headers are written: the response gets that id, on
//     every status and on a stream. httplib runs this handler for every
//     response it writes, including a 404 and the 400 of a request it could not
//     parse (that request never reached routing, so it gets a new id here).
//   - after the response is written, only when a log sink is given: one line
//     for the request (see `request_done_line`).
//
// cpp-httplib has one pre-routing handler per server. The server already used
// it to give a POST without Content-Length an empty body
// (csrc/server/http_empty_body.h), so the handler installed here does that
// first, then the id.
//
// cpp-httplib v0.18.3 percent-decodes every request header value before a
// handler sees it (`detail::parse_header`). So an id sent as `a%2Fb` arrives as
// `a/b`, and the response carries `a/b`. An id with no `%` comes back byte for
// byte.
#ifndef TND_SERVER_REQUEST_ID_HTTP_H
#define TND_SERVER_REQUEST_ID_HTTP_H

#include <chrono>
#include <cstdint>
#include <functional>
#include <string>

#include "csrc/server/http_empty_body.h"
#include "csrc/server/log_tags.h"
#include "csrc/server/request_id.h"
#include "csrc/server/tnd_httplib.h"

namespace tnd {
namespace server {

// The request's id. Valid once the pre-routing handler ran, so in every route
// handler.
inline std::string request_id_of(const httplib::Request &req) {
  return req.get_header_value(kRequestIdHeader);
}

// Makes the request carry exactly one valid `X-Request-Id`: the client's first
// value when it is valid, else a new id.
inline void adopt_request_id(httplib::Request &req) {
  const size_t n = req.get_header_value_count(kRequestIdHeader);
  std::string id = n > 0 ? req.get_header_value(kRequestIdHeader) : std::string();
  const bool keep = valid_request_id(id);
  if (keep && n == 1)
    return; // the common case writes nothing
  if (!keep)
    id = new_request_id();
  req.headers.erase(kRequestIdHeader);
  req.headers.emplace(kRequestIdHeader, std::move(id));
}

// Writes the request's id on the response, once. A value a handler or an
// upstream copied onto the response is replaced, so a client never sees two.
inline void stamp_request_id(const httplib::Request &req, httplib::Response &res) {
  std::string id = request_id_of(req);
  if (!valid_request_id(id))
    id = new_request_id(); // httplib could not parse the request: routing never ran
  res.headers.erase(kRequestIdHeader);
  res.headers.emplace(kRequestIdHeader, std::move(id));
}

// What the worker thread knows about the request it is serving, for the log
// line. httplib runs the pre-routing handler, the route handler, a stream's
// content provider and the logger of one request on one worker thread, in that
// order, so a thread-local reaches all four without a lock.
struct RequestNote {
  uint64_t engine_req = 0; // the engine's request number; 0: never submitted
  std::chrono::steady_clock::time_point start{};
  bool started = false;
};
inline RequestNote &request_note() {
  thread_local RequestNote note;
  return note;
}

// A route handler calls this when the serve loop accepted the request, so the
// log line carries the engine's number beside the id. The pre-routing handler
// clears the note at the start of every request that reaches routing.
inline void note_engine_request(uint64_t engine_req) { request_note().engine_req = engine_req; }

// `text` with every character that is not visible ASCII replaced by '?', cut to
// `max` characters. For the path in the log line: httplib percent-decodes the
// path, so it can hold a newline.
inline std::string log_safe(const std::string &text, size_t max) {
  std::string out = text.substr(0, max);
  for (char &c : out)
    if (static_cast<unsigned char>(c) < 0x21 || static_cast<unsigned char>(c) > 0x7E)
      c = '?';
  return out;
}

// The log line of one finished request:
//   [TND-SERVE-REQUEST] [tnd] done request_id=<id> req=<n> POST /v1/completions status=200 total_ms=12
// `req` is the engine's request number, or `-` for a request the serve loop
// never accepted (a 400, a 404, /health). `total_ms` runs from the pre-routing
// handler to the last byte written, so it covers a whole stream. The line holds
// the id, numbers, the method and the path. It never holds the query string, a
// header or any part of the body.
inline std::string request_done_line(const httplib::Request &req, const httplib::Response &res,
                                     const RequestNote &note) {
  const auto ms = note.started
                      ? std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - note.start)
                            .count()
                      : -1;
  return std::string(TND_TAG_SERVE_REQUEST "[tnd] done") +
         request_id_field(res.get_header_value(kRequestIdHeader)) +
         " req=" + (note.engine_req != 0 ? std::to_string(note.engine_req) : std::string("-")) +
         " " + log_safe(req.method, 16) + " " + log_safe(req.path, kRequestIdMaxLen) +
         " status=" + std::to_string(res.status) + " total_ms=" + std::to_string(ms);
}

// Where the log line goes. Called on the worker thread, after the response.
using RequestLineSink = std::function<void(const std::string &)>;

// Installs the handlers described at the top of this file. `done_line` null (the
// default): no line is written and no logger is set.
//
// The pre-routing handler receives `const Request &`, but `Server::routing`
// holds the request as a non-const `Request &` (a local of
// `Server::process_request`), so writing through `const_cast` is defined
// behaviour, as in http_empty_body.h. The handler never answers a request
// itself: it always returns `Unhandled`.
inline void install_request_id(httplib::Server &srv, RequestLineSink done_line = nullptr) {
  const bool log = static_cast<bool>(done_line);
  srv.set_pre_routing_handler([log](const httplib::Request &creq, httplib::Response &) {
    auto &req = const_cast<httplib::Request &>(creq);
    if (request_lacks_body_length(req))
      req.set_header("Content-Length", "0");
    adopt_request_id(req);
    // The note starts empty for every request, log or no log, so a reader of
    // `request_note()` never sees the engine number of an earlier request this
    // worker served. Only the clock read is kept for when a line is written.
    RequestNote &note = request_note();
    note = RequestNote{};
    if (log) {
      note.start = std::chrono::steady_clock::now();
      note.started = true;
    }
    return httplib::Server::HandlerResponse::Unhandled;
  });
  srv.set_post_routing_handler(
      [](const httplib::Request &req, httplib::Response &res) { stamp_request_id(req, res); });
  if (log)
    srv.set_logger([done_line = std::move(done_line)](const httplib::Request &req,
                                                      const httplib::Response &res) {
      RequestNote &note = request_note();
      done_line(request_done_line(req, res, note));
      note = RequestNote{}; // a request httplib cannot parse must not inherit this one's number
    });
}

} // namespace server
} // namespace tnd

#endif // TND_SERVER_REQUEST_ID_HTTP_H
