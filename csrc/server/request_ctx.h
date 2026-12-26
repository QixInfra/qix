// request_ctx.h -- the engine's side of the plugin request context
// (include/tnd/plugin/request.h). Header-only; it needs the ABI header and the
// core hasher's header, so the scheduler tests can use it without the serve loop.
#pragma once

#include <cstdint>
#include <string>

#include "csrc/core/prefix_hash_map.h"
#include "include/tnd/plugin/request.h"

namespace tnd {

// The request context's 16-byte cache key as BlockHasher's two words: bytes 0-7
// are extra_key_lo and bytes 8-15 extra_key_hi, each little-endian on every host
// (include/tnd/plugin/request.h). A zero key gives 0, 0: today's hashes.
inline uint64_t cache_key_word(const tnd_request_ctx &c, int word) {
  uint64_t v = 0;
  for (int b = 7; b >= 0; --b) v = (v << 8) | c.cache_key[word * 8 + b];
  return v;
}
inline uint64_t cache_key_lo(const tnd_request_ctx &c) { return cache_key_word(c, 0); }
inline uint64_t cache_key_hi(const tnd_request_ctx &c) { return cache_key_word(c, 1); }

// The request body's `cache_salt` (vLLM's field) becomes the context's cache key,
// so two requests with different salts never share a cached block, and a salted
// request never shares one with an unsalted request. A key that is already set
// stays: an identity stage's key comes from a checked identity, the salt from the
// client's own body. An empty salt changes nothing. Returns true when it wrote
// the key.
inline bool seed_cache_key_from_salt(tnd_request_ctx &c, const std::string &salt) {
  if (salt.empty()) return false;
  for (uint8_t b : c.cache_key)
    if (b != 0) return false;
  cache_key_from_salt(salt.data(), salt.size(), c.cache_key);
  return true;
}

} // namespace tnd
