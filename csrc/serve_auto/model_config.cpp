#include "csrc/serve_auto/model_config.h"

#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "csrc/serve_auto/proc.h"

namespace tnd::serve_auto {

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

std::string env_or(const char *name, const std::string &fallback = "") {
  const char *v = std::getenv(name);
  return (v && *v) ? std::string(v) : fallback;
}

// The values python/tnd/offline.py (`_TRUE`) and huggingface_hub (`constants._is_true`) read as
// true: 1, ON, YES, TRUE in any letter case, spaces around them ignored. One reading on both
// sides, so `HF_HUB_OFFLINE=True` cannot be on for the ranks and off for this launcher.
bool env_true(const char *name) {
  std::string v = env_or(name);
  const auto space = [](unsigned char c) { return std::isspace(c) != 0; };
  while (!v.empty() && space(v.back())) v.pop_back();
  size_t lead = 0;
  while (lead < v.size() && space(v[lead])) ++lead;
  v.erase(0, lead);
  for (char &c : v) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return v == "1" || v == "ON" || v == "YES" || v == "TRUE";
}

std::optional<json> parse_file(const fs::path &p) {
  std::ifstream in(p);
  if (!in) return std::nullopt;
  try {
    json j;
    in >> j;
    return j;
  } catch (const json::exception &) {
    return std::nullopt;
  }
}

std::string read_first_line(const fs::path &p) {
  std::ifstream in(p);
  std::string line;
  if (in) std::getline(in, line);
  while (!line.empty() && (line.back() == '\n' || line.back() == '\r' || line.back() == ' '))
    line.pop_back();
  return line;
}

std::string hf_token() {
  for (const char *name : {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}) {
    const std::string t = env_or(name);
    if (!t.empty()) return t;
  }
  const std::string token_path = env_or("HF_TOKEN_PATH");
  if (!token_path.empty()) return read_first_line(token_path);
  const std::string home = env_or("HF_HOME");
  if (!home.empty()) return read_first_line(fs::path(home) / "token");
  return read_first_line(fs::path(env_or("HOME", "/root")) / ".cache" / "huggingface" / "token");
}

}  // namespace

std::string hub_cache_dir() {
  std::string d = env_or("HF_HUB_CACHE");
  if (d.empty()) d = env_or("HUGGINGFACE_HUB_CACHE");
  if (!d.empty()) return d;
  const std::string home = env_or("HF_HOME");
  if (!home.empty()) return (fs::path(home) / "hub").string();
  const std::string xdg = env_or("XDG_CACHE_HOME");
  if (!xdg.empty()) return (fs::path(xdg) / "huggingface" / "hub").string();
  return (fs::path(env_or("HOME", "/root")) / ".cache" / "huggingface" / "hub").string();
}

std::string cached_config_path(const std::string &hub_dir, const std::string &repo,
                               const std::string &revision) {
  std::string folder = "models--";
  for (char c : repo) folder += (c == '/') ? std::string("--") : std::string(1, c);
  const fs::path base = fs::path(hub_dir) / folder;
  const std::string rev = revision.empty() ? "main" : revision;
  std::error_code ec;
  std::string commit;
  if (fs::is_regular_file(base / "refs" / rev, ec)) commit = read_first_line(base / "refs" / rev);
  else if (fs::is_directory(base / "snapshots" / rev, ec)) commit = rev;
  if (commit.empty()) return "";
  const fs::path cfg = base / "snapshots" / commit / "config.json";
  return fs::is_regular_file(cfg, ec) ? cfg.string() : "";
}

bool offline_requested() { return env_true("HF_HUB_OFFLINE") || env_true("TRANSFORMERS_OFFLINE"); }

bool apply_offline_flag(const std::vector<std::string> &argv) {
  bool on = offline_requested();
  for (const std::string &a : argv) {
    if (on || a == "--") break;
    on = a == "--offline";
  }
  // On in any spelling: write every variable as "1". huggingface_hub lets a set HF_HUB_OFFLINE
  // hide TRANSFORMERS_OFFLINE (HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=1 leaves it online), so the
  // ranks must not be left to read the operator's spelling their own way.
  if (on)
    for (const char *name : {"HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"})
      ::setenv(name, "1", 1);
  return on;
}

ConfigRead read_model_config(const std::string &model, const std::string &revision) {
  ConfigRead r;
  std::error_code ec;
  if (fs::is_directory(model, ec)) {
    const fs::path p = fs::path(model) / "config.json";
    r.config = parse_file(p);
    r.source = r.config ? p.string() : p.string() + " is missing or not valid JSON";
    return r;
  }
  const std::string hub = hub_cache_dir();
  const std::string cached = cached_config_path(hub, model, revision);
  if (!cached.empty()) {
    r.config = parse_file(cached);
    if (r.config) {
      r.source = cached;
      return r;
    }
  }
  if (offline_requested()) {
    // No fetch and no retry: name the file the cache lacks.
    std::string folder = "models--";
    for (char c : model) folder += (c == '/') ? std::string("--") : std::string(1, c);
    const fs::path want = fs::path(hub) / folder / "snapshots" /
                          (revision.empty() ? "<commit of main>" : revision) / "config.json";
    r.source = want.string() + " is not in the hub cache, and the offline switch is on (--offline, or "
               "HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1), so it was not fetched";
    return r;
  }
  std::string endpoint = env_or("HF_ENDPOINT", "https://huggingface.co");
  while (!endpoint.empty() && endpoint.back() == '/') endpoint.pop_back();
  const std::string url =
      endpoint + "/" + model + "/resolve/" + (revision.empty() ? "main" : revision) + "/config.json";
  const std::string token = hf_token();
  const std::string header = token.empty() ? "" : "Authorization: Bearer " + token + "\n";
  std::vector<std::string> argv = {"curl", "-sfL", "--max-time", "20"};
  if (!header.empty()) argv.insert(argv.end(), {"-H", "@-"});
  argv.push_back(url);
  const auto body = run_capture(argv, header, 25);
  if (!body) {
    r.source = "not in the hub cache " + hub + ", and curl could not fetch " + url;
    return r;
  }
  try {
    r.config = json::parse(*body);
    r.source = url;
  } catch (const json::exception &) {
    r.source = url + " did not return JSON";
  }
  return r;
}

}  // namespace tnd::serve_auto
