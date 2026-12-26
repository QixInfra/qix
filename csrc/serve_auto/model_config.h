#pragma once

// Find and read a checkpoint's config.json for `tnd-serve`, without Python.
//
// Order: a local directory's config.json; the Hugging Face hub cache
// ($HF_HUB_CACHE, else $HF_HOME/hub, else ~/.cache/huggingface/hub) at the
// requested revision; else one HTTPS GET of <endpoint>/<repo>/resolve/<rev>/
// config.json through `curl`. The token, when one is set, goes to curl on stdin,
// never on its command line. With the offline switch on (`offline_requested`)
// the GET is never made: `source` then names the config.json the cache lacks.

#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace tnd::serve_auto {

struct ConfigRead {
  std::optional<nlohmann::json> config;
  std::string source;  // where it came from, or why it could not be read
};

// `model`: a local directory or an HF repo id. `revision`: "" means main.
ConfigRead read_model_config(const std::string &model, const std::string &revision);

// The hub cache path of `repo`'s config.json at `revision`, or "" when it is
// not cached. Exposed for tests.
std::string cached_config_path(const std::string &hub_dir, const std::string &repo,
                               const std::string &revision);

// The offline switch: HF_HUB_OFFLINE or TRANSFORMERS_OFFLINE set to a true value
// (1, on, yes, true, in any letter case: the reading of python/tnd/offline.py and
// of huggingface_hub). Either one true is the switch, whatever the other says.
// With it on, nothing `tnd-serve` starts makes an outbound call.
bool offline_requested();

// Turns the switch on everywhere when it is on anywhere: with `--offline` in the
// flags handed to `tnd.serve`, or with either variable already true, it sets
// HF_HUB_OFFLINE, TRANSFORMERS_OFFLINE and HF_HUB_DISABLE_TELEMETRY to "1" in this
// process, so the config read here and every rank started inherit one spelling
// that every reader agrees on. Returns whether the switch is on. With it off,
// nothing is written. The flag stays in `argv` for the ranks.
bool apply_offline_flag(const std::vector<std::string> &argv);

// The hub cache directory the environment names.
std::string hub_cache_dir();

}  // namespace tnd::serve_auto
