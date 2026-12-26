// Fuzz target: the plugin config file (--plugin-config).
//
// Outside bytes: the one JSON file that names the plugins to load. read_config takes a path, so
// the input is written to a file first. A file it accepts is then checked against the rules the
// reader promises (csrc/plugin_host/config.cpp): every plugin has a name and at least one known
// kind, and no two plugins share a name.
#include <cstdint>
#include <cstdlib>
#include <set>
#include <string>

#include "csrc/plugin_host/host_internal.h"
#include "tests/fuzz/fuzz_util.h"

using namespace tnd::plugin_host;

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  const std::string path = tnd_fuzz::write_scratch("plugins.json", tnd_fuzz::as_string(data, size));
  PluginConfig cfg;
  std::string why;
  const bool ok = read_config(path, &cfg, &why);
  if (!ok) {
    if (why.empty()) std::abort();  // a refusal must say why
    return 0;
  }
  std::set<std::string> names;
  for (const PluginEntry &e : cfg.plugins) {
    if (e.name.empty() || e.kinds.empty()) std::abort();
    if (!names.insert(e.name).second) std::abort();
    for (uint32_t k : e.kinds) {
      if (k < kFirstKind || k > kLastKind) std::abort();
      (void)kind_info(k);
    }
  }
  for (const auto &p : cfg.prefer)
    if (p.first < kFirstKind || p.first > kLastKind) std::abort();
  return 0;
}
