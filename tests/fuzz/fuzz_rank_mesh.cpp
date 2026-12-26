// Fuzz target: the rank mesh file of a multi-node group.
//
// Outside bytes: the JSON file that lists nodes, workers and execution groups
// (csrc/distributed/rank_mesh.cpp). parse_rank_mesh takes a path, so the input is written to a
// file first. A mesh it accepts is then walked through every lookup.
#include <cstdint>
#include <exception>
#include <string>

#include "csrc/distributed/rank_mesh.h"
#include "tests/fuzz/fuzz_util.h"

using namespace tnd::distributed;

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  const std::string path = tnd_fuzz::write_scratch("rank_mesh.json", tnd_fuzz::as_string(data, size));
  try {
    const RankMesh mesh = parse_rank_mesh(path);
    const int32_t world = mesh.world_size();
    for (int32_t r = 0; r < world && r < 4096; ++r) {
      (void)mesh.group_rank_for(r);
      (void)mesh.group_for_rank(r);
      (void)mesh.node_for_rank(r);
    }
    for (const NodeEntry &n : mesh.nodes) {
      for (size_t i = 0; i < n.local_workers.size(); ++i) {
        (void)mesh.global_rank_for(n.node_id, static_cast<int32_t>(i));
        (void)mesh.local_rank_for(n.node_id, static_cast<int32_t>(i));
      }
    }
  } catch (const std::exception &) {
    // A file the parser refuses: start-up stops and names the field.
  }
  return 0;
}
