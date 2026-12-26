// Fuzz target: the HTTP request body of /v1/chat/completions and /v1/completions.
//
// Outside bytes: the JSON body any client sends. It follows the handler's own steps before a
// request is queued (csrc/server/http_server.cpp, phases 1 to 2): decode the body, check the tool
// and structured-output rules for every reply format, build the grammar of a forced tool choice,
// measure a JSON schema, render the prompt with each kind of chat template, and tokenize it.
#include <cstdint>
#include <exception>
#include <memory>
#include <string>

#include "csrc/server/chat_template.h"
#include "csrc/server/dsv4_chat.h"
#include "csrc/server/grammar_compiler.h"
#include "csrc/server/openai_schema.h"
#include "csrc/server/tool_calls.h"
#include "csrc/tokenize/tokenizer.h"
#include "tests/fuzz/fuzz_util.h"

using namespace tnd::server;

namespace {

// A ChatML template with a tools block, the shape most checkpoints ship.
const char *const kChatMl =
    "{%- if tools %}<|im_start|>system\n# Tools\n{%- for tool in tools %}\n{{ tool | tojson }}"
    "{%- endfor %}<|im_end|>\n{%- endif %}"
    "{%- for message in messages %}<|im_start|>{{ message.role }}\n"
    "{%- if message.content is string %}{{ message.content }}{%- endif %}"
    "{%- if message.tool_calls %}{%- for tc in message.tool_calls %}\n<tool_call>\n"
    "{{ tc.function.name }} {{ tc.function.arguments | tojson }}\n</tool_call>{%- endfor %}{%- endif %}"
    "<|im_end|>\n{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n"
    "{%- if enable_thinking is defined and enable_thinking %}<think>\n{%- endif %}{%- endif %}";

const ChatTemplate &jinja_template() {
  static const ChatTemplate t(kChatMl, "<s>", "</s>");
  return t;
}
// A template that cuts strings by byte, as minja does for a slice or an index.
const ChatTemplate &slicing_template() {
  static const ChatTemplate t(
      "{%- for message in messages %}{%- if message.content is string %}"
      "{{ message.content[:1] }}{{ message.content[1:4] }}{{ message.content[::-1] }}{{ message.content[0] }}"
      "{%- endif %}{%- endfor %}");
  return t;
}
// The fixed tokenizer the rendered prompt is encoded with, as the handler does next.
tnd::tokenize::Tokenizer &tokenizer() {
  static const std::unique_ptr<tnd::tokenize::Tokenizer> tok = [] {
    tnd_fuzz::write_scratch("tokenizer.json", tnd_fuzz::tiny_tokenizer_json());
    return tnd::tokenize::Tokenizer::from_pretrained(tnd_fuzz::scratch_dir(), /*pool_size=*/1);
  }();
  return *tok;
}
const ChatTemplate &plain_template() {
  static const ChatTemplate t("");
  return t;
}
const ChatTemplate &dsv4_template() {
  static const ChatTemplate t = ChatTemplate::deepseek_v4();
  return t;
}

template <typename F>
void refusal_is_fine(F &&f) {
  try {
    f();
  } catch (const std::exception &) {
    // The handler answers 400 (or 500) with e.what(): a refusal, not a finding.
  }
}

void after_decode(ChatCompletionRequest cr) {
  for (ToolFormat fmt : {ToolFormat::kNone, ToolFormat::kHermes, ToolFormat::kHarmony, ToolFormat::kDeepseekV4}) {
    refusal_is_fine([&] { check_tool_request(cr, fmt); });
    refusal_is_fine([&] { check_structured_output_request(cr, fmt); });
  }
  refusal_is_fine([&] {
    if (tool_choice_forced(cr)) cr.grammar = forced_tool_grammar(cr);
  });
  if (cr.grammar.kind == GrammarSpec::Kind::kJsonSchema &&
      json_nesting_depth(cr.grammar.text, kMaxSchemaJsonDepth) <= kMaxSchemaJsonDepth) {
    // The compiler's own order: the depth bound first, then the two walks (grammar_compiler.cpp).
    refusal_is_fine([&] { (void)schema_width(cr.grammar.text); });
    refusal_is_fine([&] { (void)unenforced_schema_keyword(cr.grammar.text); });
  }
  refusal_is_fine([&] { (void)dsv4_options_from_request(cr); });
  for (const ChatTemplate *t : {&jinja_template(), &plain_template(), &dsv4_template(), &slicing_template()})
    refusal_is_fine([&] { (void)tokenizer().encode_prompt(t->render(cr).prompt); });
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  const std::string body = tnd_fuzz::as_string(data, size);
  (void)json_nesting_depth(body);
  (void)json_nesting_depth(body, kMaxRequestJsonDepth);
  refusal_is_fine([&] { after_decode(ChatCompletionRequest::from_json(body)); });
  refusal_is_fine([&] {
    ServerSamplingParams defaults;
    defaults.temperature = 0.7f;
    defaults.top_k = 20;
    (void)ChatCompletionRequest::from_json(body, defaults);
  });
  refusal_is_fine([&] {
    const CompletionRequest r = CompletionRequest::from_json(body);
    (void)r.to_sampling_params();
    (void)tokenizer().encode_prompt(r.prompt);
  });
  return 0;
}
