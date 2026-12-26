// Fuzz target: the frame parser between the GPU processes of a tensor-parallel group.
//
// Outside bytes: the payload a rank reads from the rank-0 socket (csrc/distributed/
// tp_batch_channel.cpp). SECURITY.md says these sockets have no authentication, so the bytes are
// whatever the peer on that port sends. The reader is file-local, so this target compiles the
// source file into itself to reach deserialize(); the serving binary is unchanged.
//
// A frame that parses must also survive a round trip: serialize(deserialize(x)) parses to an
// equal frame.
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "csrc/distributed/tp_batch_channel.cpp"  // NOLINT: on purpose, see above

#include "tests/fuzz/fuzz_util.h"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  const std::vector<uint8_t> payload(data, data + size);
  tnd::TpBatchFrame f;
  try {
    f = tnd::deserialize(payload);
  } catch (const std::exception &) {
    return 0;  // a truncated or malformed frame: the rank stops and names the reason
  }
  const std::vector<uint8_t> again = tnd::serialize(f);
  tnd::TpBatchFrame g;
  try {
    g = tnd::deserialize(again);
  } catch (const std::exception &) {
    std::abort();  // what serialize() wrote must parse
  }
  if (!tnd::tp_frame_mismatch(f, g).empty()) std::abort();
  if (tnd::serialize(g) != again) std::abort();
  return 0;
}
