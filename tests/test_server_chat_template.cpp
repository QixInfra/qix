#include <gtest/gtest.h>

#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "csrc/server/chat_template.h"
#include "csrc/server/tool_calls.h"
#include "csrc/tokenize/tokenizer.h"

using namespace tnd::server;

TEST(ChatTemplate, RendersMessagesWithGenerationPrompt) {
    std::string tmpl =
        "{% for m in messages %}<|{{m.role}}|>\n{{m.content}}</s>\n{% endfor "
        "%}<|assistant|>\n";
    ChatTemplate ct(tmpl);
    auto out = ct.apply({{"user", "hi"}}, true);
    EXPECT_NE(out.find("<|user|>"), std::string::npos);
    EXPECT_NE(out.find("hi"), std::string::npos);
    EXPECT_NE(out.find("<|assistant|>"), std::string::npos);
}

TEST(ChatTemplate, EmptyTemplateFallsBackToNewlineJoin) {
    ChatTemplate ct("");
    EXPECT_EQ(ct.apply({{"user", "a"}, {"assistant", "b"}}, true), "a\nb\n");
}

// csrc/server/patch_minja.py: minja's `dict()` and `str.split(sep, maxsplit)`. DeepSeek-V4.1's
// chat template calls both; without them every V4.1 chat request returned HTTP 500
// "Object is not callable: null at row 99" (4x B200, 2026-12-15).
TEST(ChatTemplate, DictBuiltinCopiesMappingThenKeywords) {
    // The V4.1 template's row 99: a copy of a message with one more key.
    std::string tmpl =
        "{%- for m in messages -%}"
        "{%- set d = dict(m, content_blocks=[m.content, 'x']) -%}"
        "{{ d.role }}|{{ d.content }}|{{ d.content_blocks | join(',') }};"
        "{%- endfor -%}";
    ChatTemplate ct(tmpl);
    EXPECT_EQ(ct.apply({{"user", "hi"}}, false), "user|hi|hi,x;");
}

TEST(ChatTemplate, DictBuiltinTakesSplatPairsAndOverrides) {
    // `dict(d, **{k: v})` (V4.1's tool schema loop), a list of pairs, a later key
    // overriding an earlier one in place, and the empty call.
    std::string tmpl =
        "{%- set a = dict(**{'k': 1}) -%}"
        "{%- set b = dict(a, k=2, z=3) -%}"
        "{%- set c = dict([['p', 4], ['q', 5]]) -%}"
        "{{ a.k }} {{ b | tojson }} {{ c | tojson }} {{ dict() | length }}";
    ChatTemplate ct(tmpl);
    EXPECT_EQ(ct.apply({{"user", "hi"}}, false), "1 {\"k\": 2, \"z\": 3} {\"p\": 4, \"q\": 5} 0");
}

TEST(ChatTemplate, SplitTakesMaxsplit) {
    // V4.1 splits a tool name once on "::" (`name.split("::", 1)`).
    std::string tmpl =
        "{{ 'a::b::c'.split('::', 1) | tojson }} {{ 'a::b::c'.split('::') | length }} "
        "{{ 'abc'.split('::', 1) | tojson }} {{ 'a,b'.split(',', 0) | tojson }}";
    ChatTemplate ct(tmpl);
    EXPECT_EQ(ct.apply({{"user", "hi"}}, false),
              "[\"a\", \"b::c\"] 3 [\"abc\"] [\"a,b\"]");
}

// csrc/server/patch_minja.py, the nesting bound. Each of these templates nests past it and is
// refused with an error.
namespace {
// What rendering `tmpl` threw, or "" when it rendered. A template can be refused when it is read
// (the constructor) or when it is rendered.
std::string render_error(const std::string &tmpl) {
    try {
        ChatTemplate ct(tmpl);
        (void)ct.apply({{"user", "hi"}}, true);
    } catch (const std::exception &e) {
        return e.what();
    }
    return "";
}
std::string times(const std::string &unit, int n) {
    std::string s;
    for (int i = 0; i < n; ++i) s += unit;
    return s;
}
}  // namespace

TEST(ChatTemplate, AMacroThatCallsItselfIsRefused) {
    EXPECT_NE(render_error("{% macro f(n) %}{{ f(n + 1) }}{% endmacro %}{{ f(0) }}").find("512 levels"),
              std::string::npos);
    // Two macros that call each other.
    EXPECT_NE(render_error("{% macro a(n) %}{{ b(n) }}{% endmacro %}{% macro b(n) %}{{ a(n) }}{% endmacro %}{{ a(1) }}")
                  .find("512 levels"),
              std::string::npos);
}

TEST(ChatTemplate, AnExpressionNestedPastTheBoundIsRefused) {
    EXPECT_NE(render_error("{{ " + times("(", 3000) + "1" + times(")", 3000) + " }}").find("256 levels"),
              std::string::npos);
    EXPECT_NE(render_error("{{ " + times("not ", 3000) + "true }}").find("256 levels"), std::string::npos);
    EXPECT_NE(render_error(times("{% if true %}", 300) + "x" + times("{% endif %}", 300)).find("256 levels"),
              std::string::npos);
}

TEST(ChatTemplate, NestingBelowTheBoundStillRenders) {
    // A macro that recurses 20 deep, 40 nested parentheses and 40 nested blocks: more than any
    // shipped template uses.
    EXPECT_EQ(render_error("{% macro f(n) %}{% if n > 0 %}{{ f(n - 1) }}{% endif %}{% endmacro %}{{ f(20) }}"), "");
    ChatTemplate parens("{{ " + times("(", 40) + "7" + times(")", 40) + " }}");
    EXPECT_EQ(parens.apply({{"user", "hi"}}, false), "7");
    ChatTemplate blocks(times("{% if true %}", 40) + "x" + times("{% endif %}", 40));
    EXPECT_EQ(blocks.apply({{"user", "hi"}}, false), "x");
}

// csrc/server/patch_minja.py, the weak context: a macro and a `{% call %}` block still render.
// (That their context is freed is checked by LeakSanitizer on the fuzz seeds macro_plain and
// call_block; this test has no way to see a leak.)
TEST(ChatTemplate, AMacroAndACallBlockRender) {
    ChatTemplate macro("{% macro say(m) %}<{{ m.role }}>{{ m.content }}{% endmacro %}"
                       "{% for m in messages %}{{ say(m) }}{% endfor %}");
    EXPECT_EQ(macro.apply({{"user", "hi"}, {"assistant", "yo"}}, false), "<user>hi<assistant>yo");
    ChatTemplate call("{% macro box(tag) %}<{{ tag }}>{{ caller() }}</{{ tag }}>{% endmacro %}"
                      "{% for m in messages %}{% call box(m.role) %}{{ m.content }}{% endcall %}{% endfor %}");
    EXPECT_EQ(call.apply({{"user", "hi"}}, false), "<user>hi</user>");
}

// The server handed every template an empty bos_token and eos_token,
// so a Gemma or Llama 3 chat prompt reached the model without its first token
// and a TinyLlama turn without its </s>. The ids are compared, not the text:
// the literal "<s>" must also come back as the one BOS token.
TEST(ChatTemplate, ACheckpointsTemplateGetsItsOwnBosAndEos) {
    std::string dir = ::testing::TempDir() + "tnd_chat_bos_XXXXXX";
    ASSERT_NE(::mkdtemp(dir.data()), nullptr);
    std::ofstream(dir + "/tokenizer.json") << R"({"version":"1.0","truncation":null,"padding":null,
      "added_tokens":[
        {"id":0,"content":"<s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
        {"id":4,"content":"</s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
      "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
      "model":{"type":"WordLevel","vocab":{"<s>":0,"hello":1,"world":2,"[UNK]":3,"</s>":4},"unk_token":"[UNK]"}})";
    const std::string tmpl =
        "{{ bos_token }}{% for m in messages %}{{ m['content'] }}{{ eos_token }}{% endfor %}";
    std::string why;
    const auto prompt_ids = [&](const std::string& config) {
        std::ofstream(dir + "/tokenizer_config.json") << config;
        auto tok = tnd::tokenize::Tokenizer::from_pretrained(dir, 1);
        const ChatTemplate ct = chat_template_for(*tok, &why);
        EXPECT_EQ(ct.format(), ChatTemplate::Format::kJinja) << why;
        return tok->encode(ct.apply({{"user", "hello"}, {"assistant", "world"}}, true));
    };
    using Ids = std::vector<int32_t>;
    const std::string t = "\"chat_template\":\"" + tmpl + "\"";
    // The token as a string, and as the {"content": ...} object older files hold.
    EXPECT_EQ(prompt_ids("{" + t + R"(,"bos_token":"<s>","eos_token":{"content":"</s>"}})"),
              Ids({0, 1, 4, 2, 4}));
    EXPECT_EQ(why.find("no BOS"), std::string::npos) << why;
    // A model with no BOS (Qwen: null) gets none.
    EXPECT_EQ(prompt_ids("{" + t + R"(,"bos_token":null,"eos_token":"</s>"})"), Ids({1, 4, 2, 4}));
    // A name this tokenizer does not hold as one token is not written: it would
    // reach the model as several wrong tokens. The start-up line says so.
    EXPECT_EQ(prompt_ids("{" + t + R"(,"bos_token":"<no such>","eos_token":"</s>"})"),
              Ids({1, 4, 2, 4}));
    EXPECT_NE(why.find("no BOS"), std::string::npos) << why;
    std::filesystem::remove_all(dir);
}

// Hermes-2-Pro ships a list of two named templates. The server read only a
// single text, so its chat prompts were the messages joined with newlines and
// every request with tools was refused.
TEST(ChatTemplate, ACheckpointWithTwoTemplatesUsesToolUseForTools) {
    std::string dir = ::testing::TempDir() + "tnd_chat_list_XXXXXX";
    ASSERT_NE(::mkdtemp(dir.data()), nullptr);
    std::ofstream(dir + "/tokenizer.json") << R"({"version":"1.0","truncation":null,"padding":null,
      "added_tokens":[{"id":1,"content":"<s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
      "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
      "model":{"type":"WordLevel","vocab":{"[UNK]":0,"<s>":1},"unk_token":"[UNK]"}})";
    // `rag` comes last: a name no request can ask for must not win.
    std::ofstream(dir + "/tokenizer_config.json") << R"({"bos_token":"<s>","chat_template":[
      {"name":"tool_use","template":"{{ bos_token }}T:{{ tools[0].function.name }}:{{ messages[0].content }}<tool_call>{\"name\": \"arguments\"}</tool_call>"},
      {"name":"default","template":"D:{{ messages[0].content }}"},
      {"name":"rag","template":"R"}, {"name":"default"}, 7]})";
    const auto tools = nlohmann::ordered_json::parse(
        R"([{"type":"function","function":{"name":"f","parameters":{}}}])");
    std::string why;
    const auto load = [&] {
        return chat_template_for(*tnd::tokenize::Tokenizer::from_pretrained(dir, 1), &why);
    };
    const std::vector<ChatMessage> hi{{"user", "hi"}};
    {
        const ChatTemplate ct = load();
        EXPECT_EQ(ct.apply(hi, true), "D:hi");
        EXPECT_EQ(ct.apply(hi, nlohmann::ordered_json::array(), true), "D:hi");
        EXPECT_EQ(ct.apply(hi, tools, true).rfind("<s>T:f:hi", 0), 0u);
        // A tool result in the history without `tools` keeps "default".
        ChatMessage result{"tool", "42"};
        result.tool_call_id = "c1";
        const std::vector<ChatMessage> history{{"user", "hi"}, result};
        EXPECT_EQ(ct.apply(history, nullptr, true), "D:hi");
        EXPECT_EQ(ct.apply(history, nlohmann::ordered_json::array(), true), "D:hi");
        // The server accepts tools only when it finds a tool format here.
        EXPECT_EQ(detect_tool_format(false, ct.tool_source(), false), ToolFormat::kHermes);
    }
    // The newer layout, one file per template, replaces the whole list.
    std::ofstream(dir + "/chat_template.jinja") << "FD:{{ messages[0].content }}";
    EXPECT_EQ(load().apply(hi, tools, true), "FD:hi");
    std::filesystem::create_directory(dir + "/additional_chat_templates");
    std::ofstream(dir + "/additional_chat_templates/tool_use.jinja") << "FT:{{ messages[0].content }}";
    EXPECT_EQ(load().apply(hi, tools, true), "FT:hi");
    EXPECT_EQ(load().apply(hi, true), "FD:hi");
    // A tool_use template that does not parse, or is not UTF-8, is left out and
    // named in the start-up line. The server still starts.
    for (const char* bad : {"{% nonsense %}", "FT:\xE9"}) {
        std::ofstream(dir + "/additional_chat_templates/tool_use.jinja") << bad;
        EXPECT_EQ(load().apply(hi, tools, true), "FD:hi") << bad;
        EXPECT_NE(why.find("tool_use template is ignored"), std::string::npos) << why;
    }
    // A request the template refuses is the client's error (400), with the reason.
    std::ofstream(dir + "/chat_template.jinja") << "{{ raise_exception('roles must alternate') }}";
    try {
        load().render(ChatCompletionRequest::from_json(
            R"({"model":"m","messages":[{"role":"user","content":"hi"}]})"));
        ADD_FAILURE() << "rendered";
    } catch (const ChatRequestError& e) {
        EXPECT_NE(std::string(e.what()).find("roles must alternate"), std::string::npos) << e.what();
    }
    std::filesystem::remove_all(dir);
}

// A macro with no end is refused as the request's error, and the next request
// renders.
TEST(ChatTemplate, AMacroThatNeverStopsIsTheRequestsError) {
    const ChatTemplate ct(
        "{% macro py(t) %}{% if t == 'string' %}str{% else %}{{ py(t) }}{% endif %}{% endmacro %}"
        "{{ py(tools[0].function.parameters.properties.x.type) }}");
    const auto body = [](const std::string& type) {
        return ChatCompletionRequest::from_json(
            R"({"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function",)"
            R"("function":{"name":"f","parameters":{"type":"object","properties":{"x":{"type":")" +
            type + R"("}}}}}]})");
    };
    EXPECT_THROW(ct.render(body("any")), ChatRequestError);
    // The refusal leaves nothing behind: the next request renders.
    EXPECT_EQ(ct.render(body("string")).prompt, "str");
}

// Hermes-2-Pro's tool_use template lists `parameters.properties` with the items
// and length filters. A tool without that list is valid; Jinja2 reads the
// missing value as empty, and minja raised an error.
TEST(ChatTemplate, AToolWithoutAParameterListRenders) {
    const ChatTemplate ct(
        "{% set p = tools[0].function.parameters.properties %}"
        "{% for k, v in p|items %}{{ k }},{% endfor %}{{ p|length }}{{ p|count }}");
    const auto prompt = [&ct](const std::string& parameters) {
        return ct.render(ChatCompletionRequest::from_json(
            R"({"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function",)"
            R"("function":{"name":"f","parameters":)" + parameters + "}}]}")).prompt;
    };
    EXPECT_EQ(prompt("{}"), "00");
    EXPECT_EQ(prompt(R"({"type":"object"})"), "00");
    EXPECT_EQ(prompt(R"({"type":"object","properties":{"x":{"type":"string"}}})"), "x,11");
    // Only a missing value is empty: a list of parameters is still refused.
    EXPECT_THROW(prompt(R"({"type":"object","properties":["x"]})"), ChatRequestError);
}
