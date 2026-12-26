// Fuzz target: the files and strings tnd-serve reads before it starts a server.
//
// Outside bytes, split by "---FUZZ---" lines into three parts:
//   1. a checkpoint's config.json (from a local directory, the hub cache or the network)
//   2. a serving profile JSON file (share/tnd/serving-profiles)
//   3. a string: QIX_ARGS (split like a shell does), the assumed-node spec and
//      CUDA_VISIBLE_DEVICES
// A profile and a config that both parse are then resolved into a plan on a fixed two-GPU node.
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "csrc/serve_auto/model_config.h"
#include "csrc/serve_auto/node_probe.h"
#include "csrc/serve_auto/qix_settings.h"
#include "csrc/serve_auto/serve_plan.h"
#include "csrc/serve_auto/serving_profile.h"
#include "tests/fuzz/fuzz_util.h"

using namespace tnd::serve_auto;
using json = nlohmann::json;

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  const std::vector<std::string> parts = tnd_fuzz::split_parts(tnd_fuzz::as_string(data, size), 3);

  // config.json, through the reader tnd-serve uses for a local checkpoint directory.
  tnd_fuzz::write_scratch("config.json", parts[0]);
  ModelFacts facts;
  try {
    const ConfigRead read = read_model_config(tnd_fuzz::scratch_dir(), "");
    facts = facts_from_config("fuzz/model", read.config ? &*read.config : nullptr);
    (void)checkpoint_refusal(facts, {});
    (void)resident_weight_bytes(facts);
    (void)experts_fp8_resident(facts);
  } catch (const std::exception &) {
    // tnd-serve prints the reason and exits.
  }

  std::string error;
  std::optional<NodeProbe> node = assumed_node("h100x2", &error);
  if (!node) std::abort();  // the fixed spec is valid

  try {
    const json j = json::parse(parts[1]);
    const ServingProfile profile = ServingProfile::from_json(j, "fuzz-profile.json");
    (void)resolve_plan({profile}, *node, facts);
  } catch (const std::exception &) {
  }

  const std::string &text = parts[2];
  try {
    std::string why;
    (void)shell_split(text, &why);
    (void)assumed_node(text, &why);
    (void)visible_gpu_ids(text.c_str(), 8);
    const auto getenv_fn = [&](const char *name) -> const char * {
      return std::string(name) == "QIX_ARGS" ? text.c_str() : nullptr;
    };
    (void)resolve_qix_settings({"--model", "fuzz/model"}, getenv_fn);
    (void)load_options_from({"--quantization", text}, getenv_fn);
  } catch (const std::exception &) {
  }
  return 0;
}
