// Fuzz target: the parsers that read the model's reply.
//
// Outside bytes: text the model generated. A client steers that text with its prompt, so it is
// as hostile as the request. Covered: the tool-call parsers of every reply format (whole text and
// streamed in pieces), the forced-tool-choice parser, the Harmony channel splitter and the
// reasoning views. The first byte picks how the text is cut into stream pieces.
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "csrc/server/chat_template.h"
#include "csrc/server/dsv4_chat.h"
#include "csrc/server/harmony_stream.h"
#include "csrc/server/tool_calls.h"
#include "tests/fuzz/fuzz_util.h"

using namespace tnd::server;

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  if (size < 1) return 0;
  const size_t piece = 1 + data[0] % 17;
  const std::string text = tnd_fuzz::as_string(data + 1, size - 1);
  const auto strip = std::make_shared<const std::vector<std::string>>(
      std::vector<std::string>{"<|im_end|>", "<tool_call>", "</tool_call>", "</s>"});

  for (ToolFormat fmt : {ToolFormat::kHermes, ToolFormat::kHarmony, ToolFormat::kDeepseekV4}) {
    try {
      const ToolParseResult whole = parse_tool_calls(fmt, text);
      (void)tool_calls_json(whole.calls, /*parallel=*/true);
      (void)tool_calls_json(whole.calls, /*parallel=*/false);
    } catch (const std::exception &) {
    }
    try {
      ToolStream stream(fmt, /*parallel=*/true, strip);
      for (size_t at = 0; at < text.size(); at += piece)
        (void)stream.push(text.substr(at, piece), /*final=*/false);
      (void)stream.push("", /*final=*/true);
    } catch (const std::exception &) {
    }
    try {
      const std::unique_ptr<ToolCallParser> p = make_tool_call_parser(fmt);
      if (p) {
        for (size_t end = piece; end < text.size(); end += piece) (void)p->feed(text.substr(0, end), false);
        (void)p->feed(text, true);
      }
    } catch (const std::exception &) {
    }
  }
  for (ToolChoice choice : {ToolChoice::kRequired, ToolChoice::kNamed}) {
    try {
      (void)parse_forced_tool_calls(choice, "get_weather", text);
      ForcedToolStream stream(choice, "get_weather", /*parallel=*/true);
      for (size_t at = 0; at < text.size(); at += piece)
        (void)stream.push(text.substr(at, piece), /*final=*/false);
      (void)stream.push("", /*final=*/true);
    } catch (const std::exception &) {
    }
  }
  try {
    (void)parse_dsv4_tool_calls(text);
    (void)dsv4_reply_view(text, false);
    (void)dsv4_reply_view(text, true);
    (void)harmony_view(text);
    (void)HarmonyStreamSplitter().split(text);
    (void)think_reply_view(text, false, ThinkStart::kOpened);
    (void)think_reply_view(text, true, ThinkStart::kInReply);
    std::string s = text;
    strip_special_texts(s, *strip, {"<tool_call>"});
    StreamTextFilter filter(strip);
    for (size_t at = 0; at < text.size(); at += piece) (void)filter.push(text.substr(at, piece), false);
    (void)filter.push("", true);
  } catch (const std::exception &) {
  }
  return 0;
}
