#ifndef TND_INFERENCE_SAMPLING_GRAMMAR_STATE_H_
#define TND_INFERENCE_SAMPLING_GRAMMAR_STATE_H_

#include <xgrammar/xgrammar.h>
#include <memory>
#include <string>
#include <vector>
#include <optional>

namespace tnd {

/**
 * @brief The token ids that open the answer of a Harmony (gpt-oss) reply.
 *
 * A Harmony reply is a list of messages: `<|channel|>analysis<|message|>...<|end|>`, then
 * `<|channel|>final<|message|>` and the answer. A header may also name a type
 * (`<|channel|>final <|constrain|>json<|message|>`). Only the text after the final header is the
 * reply's `content`.
 */
struct HarmonyAnswerStart {
    int32_t channel = -1;       // `<|channel|>`
    int32_t final_channel = -1; // `final`, the first token after `<|channel|>`
    int32_t message = -1;       // `<|message|>`, the end of the header
};

/**
 * @brief Manages the per-request state for grammar-constrained decoding using XGrammar.
 * 
 * This class wraps xgrammar::GrammarMatcher and provides a clean interface for
 * advancing the FSM and extracting token bitmasks.
 */
class GrammarState {
public:
    /**
     * @brief Construct a new GrammarState from a compiled grammar.
     * 
     * @param compiled_grammar The pre-compiled grammar and tokenizer info from XGrammar.
     */
    explicit GrammarState(const xgrammar::CompiledGrammar& compiled_grammar);

    /**
     * @brief Leave the reply free until its answer starts, then constrain it.
     *
     * Until the tokens of `start` have passed, every token is allowed and none reaches the
     * grammar: a gpt-oss reply writes its reasoning there. Call it before the first advance().
     */
    void constrain_answer_only(const HarmonyAnswerStart& start);

    /**
     * @brief Check if the grammar still waits for the answer to start.
     */
    bool is_waiting_for_answer() const { return phase_ != Phase::kActive; }

    /**
     * @brief Whether the mask after one more token allows every token, whatever that token is.
     *
     * The async serve loop schedules a row before the token in flight is folded, so the row's
     * mask must not depend on that token. True before the answer of a Harmony reply while one
     * token cannot open it: no header is open (kOutside), or the last token was `<|channel|>`
     * (kChannelOpened; one more token reaches at most the final header, still free). False in
     * the final header (`<|message|>` would start the answer) and in the answer itself. True
     * once the grammar has ended: later tokens are ignored and the mask stays all ones.
     */
    bool stays_free_for_one_token() const {
        if (phase_ == Phase::kOutside || phase_ == Phase::kChannelOpened) return true;
        return phase_ == Phase::kActive && matcher_.IsTerminated();
    }

    /**
     * @brief Advance the FSM state by accepting a generated token.
     * 
     * @param token_id The ID of the token to accept.
     * @return true if the token was valid and accepted, false otherwise.
     */
    bool advance(int32_t token_id);

    /**
     * @brief Fill a contiguous bitmask with allowed/disallowed tokens for the next step.
     * 
     * @param mask_ptr Pointer to the output bitmask (allocated by BatchAssembler).
     * @param vocab_size The total vocabulary size (must match XGrammar's expectations).
     * @return true if a constraint is active (not all tokens allowed), false otherwise.
     */
    bool fill_next_token_bitmask(uint32_t* mask_ptr, int vocab_size);

    /**
     * @brief Check if the grammar's root rule has been fully matched.
     */
    bool is_completed() const;

    /**
     * @brief Check if the matcher has accepted a stop token and terminated.
     */
    bool is_terminated() const;

    /**
     * @brief Create a GrammarState from serialized JSON components.
     * 
     * @param compiled_grammar_json Serialized CompiledGrammar.
     * @param tokenizer_info_json Serialized TokenizerInfo.
     * @return std::shared_ptr<GrammarState> New instance.
     */
    static std::shared_ptr<GrammarState> from_serialized(
        const std::string& compiled_grammar_json,
        const std::string& tokenizer_info_json);

    /**
     * @brief Create a deep copy of this GrammarState (for speculative decoding or forking).
     */
    std::unique_ptr<GrammarState> fork() const;

private:
    /**
     * @brief Private constructor for forking.
     */
    explicit GrammarState(const xgrammar::GrammarMatcher& matcher);

    // Where the reply is, for constrain_answer_only. Without that call: kActive from the start.
    enum class Phase : uint8_t {
        kActive,        // the grammar reads every token
        kOutside,       // no channel header is open
        kChannelOpened, // the last token was `<|channel|>`
        kFinalHeader,   // inside the final channel's header, before its `<|message|>`
    };

    xgrammar::GrammarMatcher matcher_;
    HarmonyAnswerStart answer_start_;
    Phase phase_ = Phase::kActive;
};

} // namespace tnd

#endif // TND_INFERENCE_SAMPLING_GRAMMAR_STATE_H_
