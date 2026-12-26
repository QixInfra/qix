// Fuzz target: the chat template renderer.
//
// Outside bytes: the Jinja chat template a checkpoint ships (tokenizer_config.json or
// chat_template.jinja), and the messages, tools and chat_template_kwargs of a request body.
// The input holds two parts split by a "---FUZZ---" line: the template source, then a
// chat-completions body. An empty first part renders with the built-in formats only.
// SECURITY.md puts "a chat template that corrupts memory or runs code in the renderer" in scope.
//
// What this target leaves out, and why. A Jinja template is a program, and the renderer (minja, a
// fetched dependency) puts no bound on its run time: a template can loop or build a huge string
// for as long as it likes, and minja takes seconds to read a template with a few hundred tags.
// A template comes from the checkpoint, which SECURITY.md does not trust for resource use, so
// inputs that can only be slow are skipped here (within_budget below) and the smoke run stays
// about memory safety. Two slow inputs are kept in known-findings/fuzz_chat_template/;
// TND_FUZZ_NO_BUDGET=1 turns the skip off, to replay them. Nesting is not skipped: a macro that
// calls itself is refused by the nesting bound (csrc/server/patch_minja.py), and the target
// runs such templates.
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "csrc/server/chat_template.h"
#include "csrc/server/dsv4_chat.h"
#include "csrc/server/openai_schema.h"
#include "csrc/server/tool_calls.h"
#include "tests/fuzz/fuzz_util.h"

using namespace tnd::server;

namespace {

size_t count_of(const std::string &s, const char *needle) {
  size_t n = 0;
  for (size_t at = s.find(needle); at != std::string::npos; at = s.find(needle, at + 1)) ++n;
  return n;
}

// False for a template that may run for a long time in minja (see the header).
bool within_budget(const std::string &source) {
  if (source.size() > 4096) return false;
  // Loops over a computed range, and strings built by repetition: time and memory with no bound.
  if (source.find("range") != std::string::npos || source.find('*') != std::string::npos) return false;
  // minja finds each tag with a regular-expression search over the rest of the template: 96
  // tags took 8 s under AddressSanitizer and 400 took 46 s
  // (known-findings/fuzz_chat_template/deep_blocks). 32 keeps one input under two seconds.
  if (count_of(source, "{%") > 32) return false;
  return true;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  const std::vector<std::string> parts = tnd_fuzz::split_parts(tnd_fuzz::as_string(data, size), 2);
  const std::string &source = parts[0];
  const std::string &body = parts[1];

  ChatCompletionRequest req;
  bool have_req = false;
  try {
    req = ChatCompletionRequest::from_json(body);
    have_req = true;
  } catch (const std::exception &) {
  }
  if (!have_req) {
    // The template is still compiled and rendered, with one fixed conversation.
    ChatMessage m;
    m.role = "user";
    m.content = "hi";
    req.messages.push_back(m);
    req.messages_json = nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}});
  }

  if (within_budget(source) || std::getenv("TND_FUZZ_NO_BUDGET") != nullptr) try {
    // What the server does with the template at start-up.
    (void)select_chat_format(source, [](const std::string &) { return true; }, nullptr);
    (void)detect_tool_format(false, source);
    (void)detect_tool_format(true, source);
    ChatTemplate tmpl(source, "<s>", "</s>");
    (void)tmpl.set_reasoning_split(ReasoningSplit::kAuto);
    try {
      (void)tmpl.apply(req.messages, /*add_generation_prompt=*/true);
    } catch (const std::exception &) {
    }
    try {
      (void)tmpl.apply(req.messages, req.tools, /*add_generation_prompt=*/false, req.chat_template_kwargs);
    } catch (const std::exception &) {
    }
    const RenderedChat r = tmpl.render(req);
    (void)think_reply_view(r.prompt, true, r.think_start);
    (void)think_reply_view(r.prompt, false, ThinkStart::kInReply);
  } catch (const std::exception &) {
    // A template minja refuses, or a message it cannot render: start-up stops or the request is 400.
  }
  try {
    (void)dsv4_encode_messages(req.messages_json, dsv4_options_from_request(req), req.tools);
  } catch (const std::exception &) {
  }
  return 0;
}
