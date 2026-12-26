// The request id: one string that names a request to the client, in the logs,
// and later in its trace span and its per-request record.
//
// The client sends it in `X-Request-Id`, or the server makes one. Every response
// carries it back in the same header: success, error and stream. vLLM echoes
// the header the same way.
//
// The id is not the engine's request number. The engine numbers requests itself
// (`ServeLoop::reserve_req_id`, a uint64 that restarts at 1 with the process).
// The id is the client's name for the request and stays the same across the node
// router and the copy behind it. A log line prints both, so one search for the
// id finds the engine's number, and the number finds the engine's other lines.
//
// This header has no HTTP in it, so the serve loop can include it. The part that
// reads and writes HTTP headers is csrc/server/request_id_http.h.
#ifndef TND_SERVER_REQUEST_ID_H
#define TND_SERVER_REQUEST_ID_H

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>

namespace tnd {
namespace server {

inline constexpr const char *kRequestIdHeader = "X-Request-Id";

// The longest id the server keeps. A UUID is 36 characters and a W3C
// `traceparent` value is 55, so 128 holds every common id format with room. The
// cap bounds what one request can add to a log line and to a response header.
// A protocol limit, not a tuned value.
inline constexpr size_t kRequestIdMaxLen = 128;

// True when the server keeps `v` as the request id: 1 to 128 visible ASCII
// characters (0x21 to 0x7E). No space, tab, control character or byte above
// 0x7E, so an id is one token in a log line and can never start a new line or
// a new header.
inline bool valid_request_id(const std::string &v) {
  if (v.empty() || v.size() > kRequestIdMaxLen)
    return false;
  for (const unsigned char c : v)
    if (c < 0x21 || c > 0x7E)
      return false;
  return true;
}

// A new id: 32 lowercase hex characters from 128 random bits. Random, not a
// counter, so an id tells a client nothing about how many requests the server
// has answered. Each thread keeps its own generator, seeded once from the
// operating system, so no lock is taken.
inline std::string new_request_id() {
  thread_local std::mt19937_64 rng = [] {
    std::random_device rd;
    std::seed_seq seed{rd(), rd(), rd(), rd(), rd(), rd(), rd(), rd()};
    return std::mt19937_64(seed);
  }();
  static const char kHex[] = "0123456789abcdef";
  std::string id(32, '0');
  for (int word = 0; word < 2; ++word) {
    uint64_t v = rng();
    for (int i = 0; i < 16; ++i, v >>= 4)
      id[static_cast<size_t>(word * 16 + i)] = kHex[v & 0xF];
  }
  return id;
}

// " request_id=<id>" for a log line, or "" when the request has no id (a caller
// that submits to the serve loop with no HTTP layer in front).
inline std::string request_id_field(const std::string &id) {
  return id.empty() ? std::string() : " request_id=" + id;
}

} // namespace server
} // namespace tnd

#endif // TND_SERVER_REQUEST_ID_H
