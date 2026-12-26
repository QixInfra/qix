#include <gtest/gtest.h>
#include "csrc/sampling/grammar_state.h"
#include <xgrammar/xgrammar.h>
#include <vector>
#include <string>

namespace tnd {
namespace {

TEST(GrammarStateTest, BasicRegex) {
    // 1. Create a dummy vocabulary
    // 0: "a", 1: "b", 2: "c", 3: "<stop>"
    std::vector<std::string> vocab = {"a", "b", "c", "<stop>"};
    xgrammar::TokenizerInfo tokenizer_info(vocab, xgrammar::VocabType::RAW, vocab.size(), std::vector<int32_t>{3});
    
    // 2. Create GrammarCompiler
    xgrammar::GrammarCompiler compiler(tokenizer_info);
    
    // 3. Compile a regex: "a*b"
    auto compiled_grammar = compiler.CompileRegex("a*b");
    
    // 4. Instantiate GrammarState
    GrammarState state(compiled_grammar);
    
    // 5. Check initial bitmask
    std::vector<uint32_t> mask(xgrammar::GetBitmaskSize(vocab.size()), 0);
    bool active = state.fill_next_token_bitmask(mask.data(), vocab.size());
    EXPECT_TRUE(active);
    
    // bit 0 ('a'): 1, bit 1 ('b'): 1, bit 2 ('c'): 0, bit 3 ('<stop>'): 0
    // Binary: 0011 -> 0x3
    EXPECT_EQ(mask[0] & 0xF, 0x3);
    
    // 6. Advance with 'a' (0)
    EXPECT_TRUE(state.advance(0));
    
    // 7. Advance with 'b' (1)
    EXPECT_TRUE(state.advance(1));
    
    // 8. Now it should be completed, only stop token (3) allowed.
    state.fill_next_token_bitmask(mask.data(), vocab.size());
    // bit 3 is the 4th bit: 1000 -> 0x8
    EXPECT_EQ(mask[0] & 0xF, 0x8);
    EXPECT_TRUE(state.is_completed());
}

TEST(GrammarStateTest, Fork) {
    std::vector<std::string> vocab = {"a", "b", "c", "<stop>"};
    xgrammar::TokenizerInfo tokenizer_info(vocab, xgrammar::VocabType::RAW, vocab.size(), std::vector<int32_t>{3});
    xgrammar::GrammarCompiler compiler(tokenizer_info);
    auto compiled_grammar = compiler.CompileRegex("a+");
    
    GrammarState state(compiled_grammar);
    state.advance(0); // "a"
    
    auto forked = state.fork();
    
    std::vector<uint32_t> mask(xgrammar::GetBitmaskSize(vocab.size()), 0);
    forked->fill_next_token_bitmask(mask.data(), vocab.size());
    
    // Both "a" (0) and "<stop>" (3) should be allowed for "a+" after one "a".
    // bit 0 and bit 3: 1001 -> 0x9
    EXPECT_EQ(mask[0] & 0xF, 0x9);
}

// Once the stop token is accepted the grammar has ended. A request can
// still run (ignore_eos, min_tokens), and XGrammar's FillNextTokenBitmask raises
// in that state. The driver thread calls both functions, so neither may throw:
// the mask is all ones and further tokens are ignored (vLLM does the same).
TEST(GrammarStateTest, AfterTheStopTokenTheMaskIsAllOnes) {
    std::vector<std::string> vocab = {"a", "b", "c", "<stop>"};
    xgrammar::TokenizerInfo tokenizer_info(vocab, xgrammar::VocabType::RAW, vocab.size(), std::vector<int32_t>{3});
    xgrammar::GrammarCompiler compiler(tokenizer_info);
    GrammarState state(compiler.CompileRegex("ab"));
    EXPECT_TRUE(state.advance(0));
    EXPECT_TRUE(state.advance(1));
    EXPECT_TRUE(state.advance(3));  // the stop token
    ASSERT_TRUE(state.is_terminated());

    std::vector<uint32_t> mask(xgrammar::GetBitmaskSize(vocab.size()), 0);
    bool active = true;
    EXPECT_NO_THROW(active = state.fill_next_token_bitmask(mask.data(), vocab.size()));
    EXPECT_FALSE(active);
    EXPECT_EQ(mask[0], 0xFFFFFFFFu);
    bool ok = false;
    EXPECT_NO_THROW(ok = state.advance(2));
    EXPECT_TRUE(ok);
}

// A gpt-oss reply reasons on the analysis channel first. The grammar reads nothing and masks
// nothing until `<|channel|>final ... <|message|>` has passed; then it constrains from its start.
TEST(GrammarStateTest, AHarmonyReplyIsConstrainedOnlyInItsFinalChannel) {
    // 0 a, 1 b, 2 c, 3 <stop>, 4 <|channel|>, 5 final, 6 analysis, 7 <|message|>, 8 <|constrain|>
    std::vector<std::string> vocab = {"a", "b", "c", "<stop>", "", "final", "analysis", "", ""};
    const int n = static_cast<int>(vocab.size());
    xgrammar::TokenizerInfo info(vocab, xgrammar::VocabType::RAW, n, std::vector<int32_t>{3});
    xgrammar::GrammarCompiler compiler(info);
    GrammarState state(compiler.CompileRegex("ab"));
    state.constrain_answer_only({/*channel=*/4, /*final_channel=*/5, /*message=*/7});

    std::vector<uint32_t> mask(xgrammar::GetBitmaskSize(n), 0);
    // The analysis message, which even says "final" in its text, then the final header.
    for (int32_t tok : {4, 6, 7, 5, 7, 2, 4, 5, 8, 2, 7}) {
        EXPECT_FALSE(state.fill_next_token_bitmask(mask.data(), n));
        EXPECT_EQ(mask[0], 0xFFFFFFFFu);
        EXPECT_TRUE(state.is_waiting_for_answer());
        EXPECT_TRUE(state.advance(tok));
    }
    ASSERT_FALSE(state.is_waiting_for_answer());
    auto copy = state.fork();
    EXPECT_FALSE(copy->is_waiting_for_answer());
    EXPECT_TRUE(state.fill_next_token_bitmask(mask.data(), n));
    EXPECT_EQ(mask[0], 0x1u);  // only "a" starts "ab"
    EXPECT_FALSE(state.advance(2));
    EXPECT_TRUE(state.advance(0));
    EXPECT_TRUE(state.advance(1));
    state.fill_next_token_bitmask(mask.data(), n);
    EXPECT_EQ(mask[0], 0x8u);  // then only the stop token
}

// The async serve loop schedules a row before its last token is folded. A row may do so with no
// deferred mask only when that one unknown token cannot change its mask: before a Harmony
// reply's answer can open, and after the grammar has ended.
TEST(GrammarStateTest, OneUnknownTokenCannotConstrainTheFreePartOfAReply) {
    // 0 a, 1 b, 2 c, 3 <stop>, 4 <|channel|>, 5 final, 6 analysis, 7 <|message|>
    std::vector<std::string> vocab = {"a", "b", "c", "<stop>", "", "final", "analysis", ""};
    const int n = static_cast<int>(vocab.size());
    xgrammar::TokenizerInfo info(vocab, xgrammar::VocabType::RAW, n, std::vector<int32_t>{3});
    xgrammar::GrammarCompiler compiler(info);

    GrammarState plain(compiler.CompileRegex("ab"));
    EXPECT_FALSE(plain.stays_free_for_one_token());  // constrained from its first token

    GrammarState reply(compiler.CompileRegex("ab"));
    reply.constrain_answer_only({/*channel=*/4, /*final_channel=*/5, /*message=*/7});
    EXPECT_TRUE(reply.stays_free_for_one_token());   // no header open
    reply.advance(4);
    EXPECT_TRUE(reply.stays_free_for_one_token());   // `<|channel|>`: one token reaches the header
    reply.advance(5);
    EXPECT_FALSE(reply.stays_free_for_one_token());  // `<|message|>` would open the answer
    reply.advance(7);
    EXPECT_FALSE(reply.stays_free_for_one_token());  // the answer
    reply.advance(0);
    reply.advance(1);
    EXPECT_FALSE(reply.stays_free_for_one_token());  // only the stop token is allowed now
    reply.advance(3);
    ASSERT_TRUE(reply.is_terminated());
    EXPECT_TRUE(reply.stays_free_for_one_token());   // ended: every later mask is all ones
}

} // namespace
} // namespace tnd
