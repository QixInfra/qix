// Fuzz target: what tnd-node-router reads from a request before it picks a copy.
//
// Outside bytes: the JSON body of a client request (the router reads it for the session key,
// the shared-prefix signature and the prompt size), the session header, the X-Request-Deadline-Ms
// header, and an --upstream address from the command line. The input holds two parts split by a "---FUZZ---" line: the body, then
// the header value. The router forwards a body it cannot read, so none of the body readers may
// throw.
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "csrc/distributed/node_router.h"
#include "csrc/server/deadline_header.h"
#include "tests/fuzz/fuzz_util.h"

using namespace tnd::distributed;

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  const std::vector<std::string> parts = tnd_fuzz::split_parts(tnd_fuzz::as_string(data, size), 2);
  const std::string &body = parts[0];
  try {
    (void)node_prefix_signature(body);
    (void)node_session_key(body);
    (void)node_session_key(body, parts[1]);
    (void)node_prompt_chars(body);
    (void)node_sha1_hex(body);
    (void)node_sha1_u64_be(body);
  } catch (...) {
    std::abort();  // these run on the request path with no handler above them
  }
  try {
    // The one request header this repository parses itself (csrc/server/deadline_header.h).
    httplib::Request req;
    req.set_header(kDeadlineHeader, parts[1]);
    (void)parse_deadline_ms(req);
  } catch (const std::exception &) {
    // The handler answers 400.
  }
  try {
    (void)parse_upstream(parts[1]);
    (void)parse_upstream(body);
  } catch (const std::exception &) {
    // A bad --upstream: the router prints it and exits.
  }
  return 0;
}
