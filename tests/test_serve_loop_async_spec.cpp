// The async loop under speculation on the C++ side (phase A3 of
// the async MTP reserve-for-accept work;
// the default under MTP since 2026-11-26, decided in python/tnd/serve.py):
// ServeLoop::set_async_forward refuses the async loop under speculation unless
// ServeConfig::async_spec is set, K = 1 and a trash block id is given. When it
// admits it, it turns SchedulerCore::set_spec_overlap_ok on through EngineCore
// and hands the trash id to the batch assembler. python/tnd/serve.py decides
// async_spec; its own conditions are tested in tests/test_serve_async_spec.py.
//
// GPU-free: the loop runs with stub launch/collect callbacks, the pattern of
// tests/test_server_loop_stub.cpp. The EP-convoy refusal is not tested here:
// building a ConvoyCoordinator needs the convoy environment and its peers.
#include <gtest/gtest.h>

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "csrc/server/serve_loop.h"
#include "csrc/server/sink.h"

using namespace tnd::server;

namespace {

constexpr int kTrash = 256; // ServeConfig::num_blocks below: one past the pool

DecodeFn letters() {
  return [](const std::vector<int32_t> &ids) { return std::string(ids.size(), 'a'); };
}

ForwardSampleFn unused_forward() {
  return [](const tnd::BatchAssembler::AssembledBatch &, const ServerSamplingParams &,
            const std::vector<std::vector<int32_t>> *, const RowSampling *, uint64_t *,
            int32_t *, bool *, int32_t *, int32_t *, int32_t *) -> int32_t {
    ADD_FAILURE() << "the synchronous forward ran in async mode";
    return 0;
  };
}

ServeConfig spec_cfg(int k, bool async_spec, int trash) {
  ServeConfig cfg;
  cfg.num_blocks = 256;
  cfg.block_size = 16;
  cfg.max_num_seqs = 4;
  cfg.max_num_tokens = 256;
  cfg.max_blocks_per_seq = 16;
  cfg.num_spec_tokens = k;
  cfg.async_spec = async_spec;
  cfg.spec_trash_block = trash;
  return cfg;
}

// What a launch saw of its batch's first row.
struct Launched {
  int32_t num_reqs = 0;
  int32_t spec_k = 0;
  int32_t spec_slot = -1;  // row 0's slot in the model's draft state
  bool has_shift = false;
  int32_t shift = 0;
  std::vector<int32_t> bt_row; // block-table row 0
  int32_t seq_len = 0;
  int32_t max_seq_len = 0;
};

// Stub launch/collect: every launched row samples token 5, never finishes.
struct StubAsync {
  int32_t mbps = 16;
  std::vector<Launched> launches;
  std::map<int32_t, std::vector<uint64_t>> pending;

  AsyncForwardFns fns() {
    AsyncForwardFns f;
    f.launch = [this](const tnd::BatchAssembler::AssembledBatch &b,
                      const ServerSamplingParams &, const RowSampling *, int32_t slot) {
      Launched l;
      l.num_reqs = b.num_reqs;
      l.spec_k = b.spec_k[0];
      l.spec_slot = b.spec_slots != nullptr ? b.spec_slots[0] : -1;
      l.has_shift = b.row_shift_from_carry != nullptr;
      l.shift = l.has_shift ? b.row_shift_from_carry[0] : -1;
      l.bt_row.assign(b.block_table, b.block_table + mbps);
      l.seq_len = b.seq_lens[0];
      l.max_seq_len = b.max_seq_len;
      launches.push_back(l);
      pending[slot].assign(b.req_ids, b.req_ids + b.num_reqs);
    };
    f.collect = [this](int32_t slot, uint64_t *rid, int32_t *tok, bool *fin) -> int32_t {
      const std::vector<uint64_t> ids = pending.at(slot);
      for (size_t i = 0; i < ids.size(); ++i) {
        rid[i] = ids[i];
        tok[i] = 5;
        fin[i] = false;
      }
      return static_cast<int32_t>(ids.size());
    };
    return f;
  }
};

bool try_async(ServeConfig cfg) {
  ServeLoop loop(cfg, unused_forward(), letters());
  StubAsync stub;
  const bool on = loop.set_async_forward(stub.fns());
  EXPECT_EQ(on, loop.async_active());
  return on;
}

} // namespace

// Without async_spec the refusal stays, also at K = 1.
TEST(ServeLoopAsyncSpec, IsRefusedWithoutTheSwitch) {
  EXPECT_FALSE(try_async(spec_cfg(1, /*async_spec=*/false, kTrash)));
}

// The switch runs K = 1 only.
TEST(ServeLoopAsyncSpec, IsRefusedAtKTwoEvenWithTheSwitch) {
  EXPECT_FALSE(try_async(spec_cfg(2, /*async_spec=*/true, kTrash)));
}

// Without a trash block id the async verify rows would have no guard column.
TEST(ServeLoopAsyncSpec, IsRefusedWithoutATrashBlock) {
  EXPECT_FALSE(try_async(spec_cfg(1, /*async_spec=*/true, -1)));
}

// The plain async loop (no speculation) ignores the switch's fields.
TEST(ServeLoopAsyncSpec, PlainAsyncIsUnchangedByTheSwitchFields) {
  EXPECT_TRUE(try_async(spec_cfg(0, /*async_spec=*/false, -1)));
}

// Admitted: the first two steps run on the async loop with a drafting request.
// Step 1 is its prompt row (no trash column, flag 0); step 2 its first verify
// row, behind the prompt's plain frame (start 3, exact, flag 0), with the trash
// id in block-table column 1, the column past its one-block list. In a Debug
// build the scheduler would assert on overlap mode with a drafting request had
// set_async_forward not turned set_spec_overlap_ok on, and without it the batch
// would carry no row_shift_from_carry array.
TEST(ServeLoopAsyncSpec, TheSwitchAdmitsKOneAndTheAssemblerGetsTheTrashId) {
  ServeLoop loop(spec_cfg(1, /*async_spec=*/true, kTrash), unused_forward(), letters());
  loop.open_for_test();
  StubAsync stub;
  ASSERT_TRUE(loop.set_async_forward(stub.fns()));
  auto sink = std::make_shared<CollectingSink>();
  ServerSamplingParams sp;
  sp.temperature = 0.0f;  // greedy: a request that drafts (D2)
  sp.max_new_tokens = 20;
  ASSERT_TRUE(loop.submit({1, 2, 3}, sp, sink).accepted);
  loop.run_until_drained_for_test(/*max_steps=*/2);

  ASSERT_EQ(stub.launches.size(), 2u);
  const Launched &prompt = stub.launches[0];
  EXPECT_EQ(prompt.spec_k, 0);
  EXPECT_TRUE(prompt.has_shift);
  EXPECT_EQ(prompt.shift, 0);
  EXPECT_NE(prompt.bt_row[1], kTrash);

  const Launched &verify = stub.launches[1];
  EXPECT_EQ(verify.num_reqs, 1);
  EXPECT_EQ(verify.spec_k, 1);
  EXPECT_TRUE(verify.has_shift);
  EXPECT_EQ(verify.shift, 0);
  EXPECT_EQ(verify.seq_len, 5);
  EXPECT_EQ(verify.bt_row[1], kTrash);
  EXPECT_EQ(verify.max_seq_len, 5);
}

// MTP default-on without EP, D2. A verify row accepts a draft against
// the main model's raw argmax, so only a greedy request with no penalty and no
// logprobs may draft. Any other is admitted with K = 0: it never gets a verify row,
// keeps its own sampling, and still holds its own slot in the model's draft state.
TEST(ServeLoopAsyncSpec, ARequestAVerifyRowCannotAnswerExactlyTakesNoDraft) {
  ServerSamplingParams greedy;
  greedy.temperature = 0.0f;
  EXPECT_EQ(greedy.no_draft_reason(), nullptr);
  ServerSamplingParams sampled;  // the default temperature is 1.0
  ServerSamplingParams penalised = greedy, with_logprobs = greedy;
  penalised.repetition_penalty = 1.1f;
  with_logprobs.logprobs = 5;
  for (const ServerSamplingParams *sp : {&sampled, &penalised, &with_logprobs})
    EXPECT_NE(sp->no_draft_reason(), nullptr);

  ServeLoop loop(spec_cfg(1, /*async_spec=*/true, kTrash), unused_forward(), letters());
  loop.open_for_test();
  StubAsync stub;
  ASSERT_TRUE(loop.set_async_forward(stub.fns()));
  sampled.max_new_tokens = 20;
  ASSERT_TRUE(loop.submit({1, 2, 3}, sampled, std::make_shared<CollectingSink>()).accepted);
  loop.run_until_drained_for_test(/*max_steps=*/4);

  EXPECT_EQ(loop.spec_admitted(), 1u);
  EXPECT_EQ(loop.spec_no_draft(), 1u);
  ASSERT_EQ(stub.launches.size(), 4u);
  for (const Launched &l : stub.launches) {
    EXPECT_EQ(l.spec_k, 0);       // a prompt row, then plain decode rows: never a verify row
    EXPECT_GE(l.spec_slot, 0);    // its own slot, not -1
  }
  EXPECT_EQ(stub.launches[3].seq_len, 6);  // one token per decode step: 3 + 3
}

// Lossless one-hot rejection verification (csrc/sampling/spec_verify.cu) lifts
// the temperature != 0 refusal while keeping penalties and logprobs at K = 0.
TEST(ServeLoopAsyncSpec, LosslessNonGreedyVerifyAdmitsSampledRequestsForDrafting) {
  ServerSamplingParams sampled;  // default temperature = 1.0
  EXPECT_NE(sampled.no_draft_reason(), nullptr);
  EXPECT_NE(sampled.no_draft_reason(/*allow_non_greedy_verify=*/false), nullptr);
  EXPECT_EQ(sampled.no_draft_reason(/*allow_non_greedy_verify=*/true), nullptr);

  ServerSamplingParams neg = sampled;
  neg.temperature = -0.1f;
  EXPECT_NE(neg.no_draft_reason(/*allow_non_greedy_verify=*/true), nullptr);

  ServerSamplingParams penalised = sampled;
  penalised.repetition_penalty = 1.1f;
  EXPECT_NE(penalised.no_draft_reason(/*allow_non_greedy_verify=*/true), nullptr);
  // A forward that applies no penalty lets it draft. The served loop applies
  // penalties (ServeLoop::kForwardAppliesPenalties), so there a
  // penalised request takes K = 0 and one at repetition 1.0 drafts.
  EXPECT_EQ(penalised.no_draft_reason(/*allow_non_greedy_verify=*/true,
                                      /*penalties_applied=*/false), nullptr);
  EXPECT_TRUE(ServeLoop::kForwardAppliesPenalties);

  ServerSamplingParams with_logprobs = sampled;
  with_logprobs.logprobs = 5;
  EXPECT_NE(with_logprobs.no_draft_reason(/*allow_non_greedy_verify=*/true), nullptr);

  // Explicit ServeConfig::spec_non_greedy_verify lifts the T != 0 refusal.
  {
    ServeConfig cfg = spec_cfg(1, /*async_spec=*/true, kTrash);
    cfg.spec_non_greedy_verify = true;
    ServeLoop loop(cfg, unused_forward(), letters());
    EXPECT_TRUE(loop.spec_non_greedy_verify_enabled());
    loop.open_for_test();
    StubAsync stub;
    ASSERT_TRUE(loop.set_async_forward(stub.fns()));
    sampled.max_new_tokens = 20;
    ASSERT_TRUE(loop.submit({1, 2, 3}, sampled, std::make_shared<CollectingSink>()).accepted);
    loop.run_until_drained_for_test(/*max_steps=*/2);

    EXPECT_EQ(loop.spec_admitted(), 1u);
    EXPECT_EQ(loop.spec_no_draft(), 0u);
    ASSERT_EQ(stub.launches.size(), 2u);
    EXPECT_EQ(stub.launches[0].spec_k, 0);  // prompt step
    EXPECT_EQ(stub.launches[1].spec_k, 1);  // verify step admitted at T = 1.0
  }

  // Enabling the C++ n-gram proposer automatically enables non-greedy verify
  // admission. A penalty takes the draft away on the served loop: its forward
  // applies the penalty (ServeLoop::kForwardAppliesPenalties) and no
  // verify row penalises each position. Logprobs do too. A request at
  // repetition 1.0 (`neutral`) drafts. The admission flag is driven both ways:
  // with it false, only with_logprobs takes K = 0.
  EXPECT_TRUE(ServeLoop::kForwardAppliesPenalties);
  for (const bool applies : {true, false}) {
    SCOPED_TRACE(applies ? "forward applies penalties" : "admission as if it did not");
    ServeConfig cfg = spec_cfg(2, /*async_spec=*/false, -1);
    int steps = 0;
    auto fwd = [&](const tnd::BatchAssembler::AssembledBatch &b,
                   const ServerSamplingParams &,
                   const std::vector<std::vector<int32_t>> *,
                   const RowSampling *, uint64_t *out_rids, int32_t *out_toks,
                   bool *out_fin, int32_t *acc, int32_t *ids,
                   int32_t *off) -> int32_t {
      ++steps;
      int32_t pos = 0;
      for (int32_t i = 0; i < b.num_reqs; ++i) {
        out_rids[i] = b.req_ids[i];
        out_toks[i] = 7;
        out_fin[i] = false;
        acc[i] = 1;
        off[i] = pos;
        ids[pos++] = 7;
      }
      off[b.num_reqs] = pos;
      return b.num_reqs;
    };
    ServeLoop loop(cfg, fwd, letters());
    if (!applies)
      loop.set_forward_applies_penalties_for_test(false);
    EXPECT_FALSE(loop.spec_non_greedy_verify_enabled());
    loop.enable_ngram_proposer(/*min_ngram=*/1, /*max_ngram=*/2, /*max_spec_tokens=*/2);
    EXPECT_TRUE(loop.spec_non_greedy_verify_enabled());
    loop.open_for_test();
    sampled.max_new_tokens = 3;
    penalised.max_new_tokens = 3;
    ASSERT_TRUE(loop.submit({1, 2, 3, 1, 2}, sampled, std::make_shared<CollectingSink>()).accepted);
    ASSERT_TRUE(loop.submit({1, 2, 3, 1, 2}, penalised, std::make_shared<CollectingSink>()).accepted);
    with_logprobs.max_new_tokens = 3;
    ASSERT_TRUE(loop.submit({1, 2, 3, 1, 2}, with_logprobs, std::make_shared<CollectingSink>()).accepted);
    ServerSamplingParams neutral = penalised;
    neutral.repetition_penalty = 1.0f;
    ASSERT_TRUE(loop.submit({1, 2, 3, 1, 2}, neutral, std::make_shared<CollectingSink>()).accepted);
    loop.run_until_drained_for_test(/*max_steps=*/1);
    EXPECT_EQ(loop.spec_admitted(), 4u);
    // penalised and with_logprobs take K = 0; with the flag false only with_logprobs.
    EXPECT_EQ(loop.spec_no_draft(), applies ? 2u : 1u);
    EXPECT_GE(steps, 1);
  }
}

// Until phase A5 the async collect folds a verify row in the legacy form, with
// no accept count. A2's guard stops the process at that fold
// (SchedulerCore::update_from_output, "verify row folded without
// accepted_counts"); the switch's log line says so. Step 3 schedules the row
// behind the verify frame and then collects step 2, the first verify row.
TEST(ServeLoopAsyncSpecDeathTest, TheFirstVerifyFoldStopsUntilA5) {
  EXPECT_DEATH(
      {
        ServeLoop loop(spec_cfg(1, true, kTrash), unused_forward(), letters());
        loop.open_for_test();
        StubAsync stub;
        loop.set_async_forward(stub.fns());
        ServerSamplingParams sp;
        sp.temperature = 0.0f;  // greedy: a request that drafts (D2)
        sp.max_new_tokens = 20;
        loop.submit({1, 2, 3}, sp, std::make_shared<CollectingSink>());
        loop.run_until_drained_for_test(3);
      },
      "verify row folded without accepted_counts");
}

// ---------------------------------------------------------------------------
// Served penalties: the serve loop hands each penalised request a
// slot of the runner's PenaltyState, seeds it once from the request's prompt
// and streamed outputs, and keeps penalties out of the step's shared settings.
// A stub forward records RowSampling's penalty columns.
#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "csrc/core/batch_assembler.h"
#include "csrc/server/serve_loop.h"

namespace served_penalty_test {

namespace {

struct Seed {
  int32_t slot;
  int32_t prompt_len;
  std::vector<int32_t> tokens;
};

struct StepRec {
  std::map<uint64_t, int32_t> slot_of;   // req_id -> penalty slot (-1 = none)
  std::map<uint64_t, float> rep_of;
  int32_t penalty_rows = 0;
  bool uniform = true;
  float step_rep = 0, step_freq = -1, step_pres = -1;
  std::vector<Seed> seeds;
};

// Token ids the stub emits map to one character each, so a sink's text gives
// back the tokens streamed so far.
std::string decode_chars(const std::vector<int32_t> &ids) {
  std::string s;
  for (int32_t id : ids) s += static_cast<char>(id);
  return s;
}

std::vector<int32_t> streamed(const CollectingSink &s) {
  std::vector<int32_t> out;
  for (const auto &d : s.deltas)
    for (char c : d) out.push_back(static_cast<unsigned char>(c));
  return out;
}

ForwardSampleFn recording_stub(std::vector<StepRec> &steps,
                               std::function<void(const StepRec &)> on_step = nullptr) {
  return [&steps, on_step](const tnd::BatchAssembler::AssembledBatch &b,
                           const ServerSamplingParams &step,
                           const std::vector<std::vector<int32_t>> *, const RowSampling *rs,
                           uint64_t *rid, int32_t *tok, bool *fin, int32_t *, int32_t *,
                           int32_t *) -> int32_t {
    StepRec r;
    r.step_rep = step.repetition_penalty;
    r.step_freq = step.frequency_penalty;
    r.step_pres = step.presence_penalty;
    if (rs != nullptr) {
      r.uniform = rs->uniform;
      r.penalty_rows = rs->penalty_rows;
      for (int i = 0; i < b.num_reqs; ++i) {
        r.slot_of[b.req_ids[i]] = rs->penalty_slot ? rs->penalty_slot[i] : -1;
        r.rep_of[b.req_ids[i]] = rs->repetition_penalty ? rs->repetition_penalty[i] : 1.0f;
      }
      for (int j = 0; j < rs->n_seeds; ++j) {
        Seed sd{rs->seed_slot[j], rs->seed_prompt_len[j], {}};
        sd.tokens.assign(rs->seed_tokens + rs->seed_offsets[j],
                         rs->seed_tokens + rs->seed_offsets[j + 1]);
        r.seeds.push_back(sd);
      }
    }
    if (on_step) on_step(r);
    steps.push_back(r);
    for (int i = 0; i < b.num_reqs; ++i) {
      rid[i] = b.req_ids[i];
      tok[i] = 'A' + static_cast<int32_t>(steps.size() % 26);
      fin[i] = false;
    }
    return b.num_reqs;
  };
}

}  // namespace

TEST(ServeLoopPenalty, PenalisedRowGetsOneSeedNeutralRowNoneAndTheStepStaysUniform) {
  std::vector<StepRec> steps;
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 8; cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, recording_stub(steps), decode_chars);
  loop.open_for_test();
  ServerSamplingParams pen; pen.temperature = 0.0f; pen.repetition_penalty = 1.1f;
  pen.max_new_tokens = 4;
  ServerSamplingParams plain = pen; plain.repetition_penalty = 1.0f;
  const uint64_t a = loop.submit({10, 11, 12}, pen, std::make_shared<CollectingSink>()).id;
  const uint64_t b = loop.submit({20, 21}, plain, std::make_shared<CollectingSink>()).id;
  loop.run_until_drained_for_test(/*max_steps=*/20);

  int seeds = 0, steps_with_both = 0;
  int32_t slot = -2;
  for (const auto &r : steps) {
    if (!r.slot_of.count(a)) continue;
    EXPECT_GE(r.slot_of.at(a), 0);
    if (slot == -2) slot = r.slot_of.at(a);
    EXPECT_EQ(r.slot_of.at(a), slot) << "a request keeps its slot";
    EXPECT_FLOAT_EQ(r.rep_of.at(a), 1.1f);
    EXPECT_EQ(r.penalty_rows, 1);
    // the step's shared settings never carry a penalty
    EXPECT_FLOAT_EQ(r.step_rep, 1.0f);
    EXPECT_FLOAT_EQ(r.step_freq, 0.0f);
    EXPECT_FLOAT_EQ(r.step_pres, 0.0f);
    for (const auto &sd : r.seeds) {
      ++seeds;
      EXPECT_EQ(sd.slot, slot);
      EXPECT_EQ(sd.prompt_len, 3);
      EXPECT_EQ(sd.tokens, (std::vector<int32_t>{10, 11, 12}));
    }
    if (r.slot_of.count(b)) {
      ++steps_with_both;
      EXPECT_EQ(r.slot_of.at(b), -1);
      EXPECT_TRUE(r.uniform) << "repetition 1.0 and 1.1 share one uniform step";
    }
  }
  EXPECT_EQ(seeds, 1) << "one seed, on the first step";
  EXPECT_GT(steps_with_both, 0);
}

TEST(ServeLoopPenalty, AStepWithoutPenalisedRowsCarriesNoPenaltyColumns) {
  std::vector<StepRec> steps;
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 8; cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, recording_stub(steps), decode_chars);
  loop.open_for_test();
  ServerSamplingParams plain; plain.max_new_tokens = 3;
  loop.submit({1, 2, 3}, plain, std::make_shared<CollectingSink>());
  loop.run_until_drained_for_test(/*max_steps=*/10);
  ASSERT_FALSE(steps.empty());
  for (const auto &r : steps) {
    EXPECT_EQ(r.penalty_rows, 0);
    EXPECT_TRUE(r.seeds.empty());
    for (const auto &kv : r.slot_of) EXPECT_EQ(kv.second, -1);
  }
}

TEST(ServeLoopPenalty, AFinishedRequestsSlotIsReusedWithAFreshSeed) {
  std::vector<StepRec> steps;
  ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 1; cfg.max_num_tokens = 4096;
  ServeLoop loop(cfg, recording_stub(steps), decode_chars);
  loop.open_for_test();
  ServerSamplingParams pen; pen.temperature = 0.0f; pen.presence_penalty = 0.5f;
  pen.max_new_tokens = 2;
  loop.submit({30, 31}, pen, std::make_shared<CollectingSink>());
  loop.submit({40, 41, 42}, pen, std::make_shared<CollectingSink>());
  loop.run_until_drained_for_test(/*max_steps=*/20);
  std::vector<Seed> seeds;
  for (const auto &r : steps)
    for (const auto &sd : r.seeds) seeds.push_back(sd);
  ASSERT_EQ(seeds.size(), 2u);
  EXPECT_EQ(seeds[0].slot, 0);
  EXPECT_EQ(seeds[1].slot, 0) << "the freed slot is handed out again";
  EXPECT_EQ(seeds[1].tokens, (std::vector<int32_t>{40, 41, 42}));
  EXPECT_EQ(seeds[1].prompt_len, 3);
}

// Too few KV blocks for three long requests: the scheduler preempts, and a
// preempted request prefills its whole context again. Every seed the loop
// sends (a first seed, or a re-seed after its slot was evicted) must be the
// request's prompt followed by exactly the tokens it streamed, and no two rows
// of a step may share a slot. Every request here has the same priority, so the
// scheduler resumes a preempted request before a newer one, slot holders never
// outnumber the slots and no slot is evicted: the test asserts that
// (penalty_evictions_for_test() == 0). Requests of a more urgent `priority`
// can make an eviction happen; this test does not send them. The seed check
// covers a re-seed whenever one happens.
TEST(ServeLoopPenalty, EverySeedIsThePromptAndTheStreamedTokensUnderPreemption) {
  std::vector<StepRec> steps;
  std::map<uint64_t, std::vector<int32_t>> prompts;
  std::map<uint64_t, std::shared_ptr<CollectingSink>> sinks;
  int bad_seeds = 0, reseeds = 0;
  std::map<int32_t, uint64_t> owner;        // slot -> req_id, from the rows
  std::map<uint64_t, int> seeds_of;
  auto check = [&](const StepRec &r) {
    for (const auto &sd : r.seeds) {
      uint64_t rid = 0;
      for (const auto &kv : r.slot_of)
        if (kv.second == sd.slot) rid = kv.first;
      ASSERT_NE(rid, 0u) << "a seed for a slot no row of the step uses";
      std::vector<int32_t> want = prompts.at(rid);
      const std::vector<int32_t> out = streamed(*sinks.at(rid));
      want.insert(want.end(), out.begin(), out.end());
      if (sd.tokens != want || sd.prompt_len != static_cast<int32_t>(prompts.at(rid).size()))
        ++bad_seeds;
      if (++seeds_of[rid] > 1) ++reseeds;
    }
  };
  ServeConfig cfg; cfg.num_blocks = 12; cfg.max_num_seqs = 2;
  cfg.max_num_tokens = 4096; cfg.enable_caching = false;
  ServeLoop loop(cfg, recording_stub(steps, check), decode_chars);
  loop.open_for_test();
  ServerSamplingParams pen; pen.temperature = 0.0f; pen.repetition_penalty = 1.2f;
  pen.max_new_tokens = 60;
  for (int r = 0; r < 3; ++r) {
    std::vector<int32_t> prompt(40);
    for (int i = 0; i < 40; ++i) prompt[i] = 100 + 50 * r + i;
    auto s = std::make_shared<CollectingSink>();
    const uint64_t id = loop.submit(prompt, pen, s).id;
    prompts[id] = prompt;
    sinks[id] = s;
  }
  loop.run_until_drained_for_test(/*max_steps=*/4000);
  for (const auto &kv : sinks) EXPECT_TRUE(kv.second->done);
  EXPECT_GT(loop.preemptions(), 0u) << "the pool was meant to preempt";
  EXPECT_EQ(bad_seeds, 0) << "a seed differed from prompt + streamed tokens";
  EXPECT_EQ(loop.penalty_evictions_for_test(), 0u)
      << "a penalty slot was evicted: the eviction path is now reachable and needs its own test";
  (void)reseeds;
  // no two running requests ever share a slot in one step
  for (const auto &r : steps) {
    std::map<int32_t, int> used;
    for (const auto &kv : r.slot_of)
      if (kv.second >= 0) EXPECT_EQ(++used[kv.second], 1);
  }
}

// A model runner whose restore of a row missed still samples that row: the
// device counts the token in the row's penalty slot, the loop rewinds the row,
// and the client never gets the token. So the rewind gives the slot back, and
// the row's next step seeds a slot with the prompt and the streamed tokens.
// `table` stands for the runner's PenaltyState (what each slot has counted).
// Request a is rewound on its prompt step and again after it has streamed; b
// and c are not, and c starts on whatever slot is free. Every token a client
// got must have been sampled on exactly the prompt and the tokens before it.
TEST(ServeLoopPenalty, ARewoundRowSeedsItsSlotAgainWithTheStreamedTokens) {
  struct Row {
    uint64_t rid;
    int32_t tok;
    std::vector<int32_t> history;  // what the row's slot held when it was sampled
  };
  for (const bool async : {false, true}) {
    SCOPED_TRACE(async ? "async loop" : "sync loop");
    ServeLoop *lp = nullptr;
    uint64_t a = 0;
    int sampled = 0, rows_of_a = 0;
    std::map<int32_t, std::vector<int32_t>> table;
    std::map<uint64_t, std::vector<std::vector<int32_t>>> history_of;
    std::map<uint64_t, int> seeds_of;
    std::map<int32_t, std::vector<Row>> pending;
    auto run = [&](const tnd::BatchAssembler::AssembledBatch &b, const RowSampling *rs) {
      std::vector<Row> out;
      for (int j = 0; j < rs->n_seeds; ++j)
        table[rs->seed_slot[j]].assign(rs->seed_tokens + rs->seed_offsets[j],
                                       rs->seed_tokens + rs->seed_offsets[j + 1]);
      for (int i = 0; i < b.num_reqs; ++i) {
        const uint64_t rid = b.req_ids[i];
        const int32_t slot = rs->penalty_slot[i];
        for (int j = 0; j < rs->n_seeds; ++j) seeds_of[rid] += rs->seed_slot[j] == slot;
        Row r{rid, '!' + sampled++, table[slot]};
        table[slot].push_back(r.tok);
        if (rid == a && (++rows_of_a == 1 || rows_of_a == 4)) {
          const int32_t n = b.query_start_loc[i + 1] - b.query_start_loc[i];
          const uint8_t restore_missed = tnd::SchedulerCore::kUndoRestoreMiss;
          lp->undo_failed_rows(&rid, &n, &restore_missed, 1);
          continue;  // the runner drops the row from its output
        }
        out.push_back(r);
      }
      return out;
    };
    auto deliver = [&](const std::vector<Row> &rows, uint64_t *rid, int32_t *tok, bool *fin) {
      for (size_t i = 0; i < rows.size(); ++i) {
        rid[i] = rows[i].rid;
        tok[i] = rows[i].tok;
        fin[i] = false;
        history_of[rows[i].rid].push_back(rows[i].history);
      }
      return static_cast<int32_t>(rows.size());
    };
    ForwardSampleFn fwd = [&](const tnd::BatchAssembler::AssembledBatch &b,
                              const ServerSamplingParams &,
                              const std::vector<std::vector<int32_t>> *, const RowSampling *rs,
                              uint64_t *rid, int32_t *tok, bool *fin, int32_t *, int32_t *,
                              int32_t *) -> int32_t { return deliver(run(b, rs), rid, tok, fin); };
    ServeConfig cfg; cfg.num_blocks = 256; cfg.max_num_seqs = 2; cfg.max_num_tokens = 4096;
    ServeLoop loop(cfg, fwd, decode_chars);
    lp = &loop;
    loop.open_for_test();
    if (async) {
      AsyncForwardFns fns;
      fns.launch = [&](const tnd::BatchAssembler::AssembledBatch &b, const ServerSamplingParams &,
                       const RowSampling *rs, int32_t slot) { pending[slot] = run(b, rs); };
      fns.collect = [&](int32_t slot, uint64_t *rid, int32_t *tok, bool *fin) -> int32_t {
        return deliver(pending.at(slot), rid, tok, fin);
      };
      ASSERT_TRUE(loop.set_async_forward(fns));
    }
    ServerSamplingParams pen; pen.temperature = 0.0f; pen.repetition_penalty = 1.2f;
    pen.max_new_tokens = 6;
    const std::vector<std::vector<int32_t>> prompts = {{10, 11, 12}, {20, 21}, {30, 31, 32, 33}};
    std::vector<uint64_t> ids;
    std::vector<std::shared_ptr<CollectingSink>> sinks;
    for (const auto &p : prompts) {
      sinks.push_back(std::make_shared<CollectingSink>());
      ids.push_back(loop.submit(p, pen, sinks.back()).id);
    }
    a = ids[0];
    loop.run_until_drained_for_test(/*max_steps=*/60);

    EXPECT_GE(rows_of_a, 8) << "six streamed tokens and two rewound ones";
    for (size_t r = 0; r < ids.size(); ++r) {
      SCOPED_TRACE("request " + std::to_string(r));
      EXPECT_TRUE(sinks[r]->done);
      std::vector<int32_t> want = prompts[r];
      const std::vector<int32_t> got = streamed(*sinks[r]);
      ASSERT_EQ(got.size(), 6u);
      ASSERT_GE(history_of[ids[r]].size(), got.size());
      for (size_t t = 0; t < got.size(); ++t) {
        EXPECT_EQ(history_of[ids[r]][t], want) << "streamed token " << t;
        want.push_back(got[t]);
      }
      EXPECT_EQ(seeds_of[ids[r]], r == 0 ? 3 : 1) << "one seed, and one more per rewind";
    }
  }
}

}  // namespace served_penalty_test
