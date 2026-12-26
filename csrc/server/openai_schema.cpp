#include "csrc/server/openai_schema.h"


#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <limits>
#include <mutex>
#include <stdexcept>

#include <utility>

namespace tnd {
namespace server {

using nlohmann::json;

namespace {

// A request field that is absent or null takes its default. Returns the value
// of a field the body names, or nullptr. A body that is not a JSON object (an
// array, a string) has no fields; from_json refuses it before any field is read.
const json* field(const json& j, const char* k) {
    const auto it = j.find(k);
    return (it == j.end() || it->is_null()) ? nullptr : &*it;
}

// The typed readers below refuse a field of the wrong JSON type, so a request
// never runs on a default in place of a value its client sent.
bool read_bool(const json& j, const char* k, bool d) {
    const json* v = field(j, k);
    if (v == nullptr) return d;
    if (!v->is_boolean()) throw std::invalid_argument(std::string(k) + " must be a boolean");
    return v->get<bool>();
}

std::string read_string(const json& j, const char* k) {
    const json* v = field(j, k);
    if (v == nullptr) return std::string();
    if (!v->is_string()) throw std::invalid_argument(std::string(k) + " must be a string");
    return v->get<std::string>();
}

// A float field. The value must fit a float.
float read_float(const json& j, const char* k, float d) {
    const json* v = field(j, k);
    if (v == nullptr) return d;
    if (!v->is_number()) throw std::invalid_argument(std::string(k) + " must be a number");
    const double x = v->get<double>();
    if (!(std::fabs(x) <= static_cast<double>(FLT_MAX)))
        throw std::invalid_argument(std::string(k) + " is outside the range of a 32-bit float");
    return static_cast<float>(x);
}

// An integer field, as int64. A float with a whole value (8.0) is taken, as
// parse_output_limit takes it; 1.5 is refused. A value past int64 is held at
// the range's end.
// True for a JSON whole number: an integer literal, or a float with no
// fraction (8.0, 1e3). vLLM's request model takes both as an integer.
bool is_whole_number(const json& v) {
    if (v.is_number_integer()) return true;
    if (!v.is_number_float()) return false;
    const double f = v.get<double>();
    return std::isfinite(f) && f == std::floor(f);
}

// A whole number as int64, held at the int64 range's end when it is past it
// (1e30 is whole, as 5e9 is: both are held, neither is "not an integer").
// The caller has checked is_whole_number.
int64_t whole_to_int64(const json& v) {
    constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
    constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
    if (v.is_number_unsigned()) {
        const auto u = v.get<uint64_t>();
        return u > static_cast<uint64_t>(kMax) ? kMax : static_cast<int64_t>(u);
    }
    if (v.is_number_integer()) return v.get<int64_t>();
    const double f = v.get<double>();
    // 2^63 as a double: every whole double below it fits int64.
    if (f >= 9223372036854775808.0) return kMax;
    if (f < -9223372036854775808.0) return kMin;
    return static_cast<int64_t>(f);
}

int64_t read_int64(const json& j, const char* k, int64_t d) {
    const json* v = field(j, k);
    if (v == nullptr) return d;
    if (!is_whole_number(*v)) throw std::invalid_argument(std::string(k) + " must be an integer");
    return whole_to_int64(*v);
}

// read_int64, held to the int range (a top_k of 5e9 keeps every token, as
// 2147483647 does).
int read_int(const json& j, const char* k, int d) {
    const int64_t x = read_int64(j, k, d);
    return static_cast<int>(std::clamp<int64_t>(x, std::numeric_limits<int32_t>::min(),
                                                std::numeric_limits<int32_t>::max()));
}

// A content part's `type`: "" for an absent or null one. Any other non-string
// is refused.
std::string part_type(const json& part, const std::string& where) {
    const auto type = part.find("type");
    if (type == part.end() || type->is_null()) return std::string();
    if (!type->is_string())
        throw std::invalid_argument(where + ".content has a part of type " + type->dump() +
                                    "; a part's `type` must be a string");
    return type->get<std::string>();
}

// A message's `content`: a string, an array of parts, null or absent. `where`
// names the message for the error ("messages[2]"). Anything else is refused:
// extract_content below drops what it cannot read, so a number, an object or
// an image part used to reach the model as an empty or shortened message, and
// the client got an answer to a prompt it did not send.
//
// A part with no `type` (or a null one) is a text part and needs a string
// `text`. Two kinds of part that are not text stay valid:
//   - In a tool message, a part of any other type (a tool that returns a
//     screenshot sends `image_url`), and a text part with no `text`. The
//     DeepSeek-V4 encoder writes the first as "[Unsupported TYPE]" and reads
//     the second as "" (dsv4_chat.cpp tool_result_text, fixture
//     `tool_result_parts`); every other template drops both, as before this
//     check existed. A part with neither `type` nor `text` is the same case.
//   - In an assistant message, OpenAI's `{"type":"refusal","refusal":"..."}`:
//     a client that replays a history holding one sends it back. It is not
//     rendered.
void check_content(const json& c, const std::string& role, const std::string& where) {
    if (c.is_null() || c.is_string()) return;
    if (!c.is_array())
        throw std::invalid_argument(where + ".content must be a string or an array of text parts");
    const bool tool = role == "tool";
    for (const auto& part : c) {
        if (!part.is_object())
            throw std::invalid_argument(where + ".content parts must be objects");
        const std::string type = part_type(part, where);
        const auto text = part.find("text");
        if (type.empty() || type == "text") {
            if (text != part.end() && text->is_string()) continue;
            if (tool && text == part.end()) continue;
            throw std::invalid_argument(where + ".content text parts need a string `text`");
        }
        if (tool) continue;
        if (role == "assistant" && type == "refusal") {
            const auto refusal = part.find("refusal");
            if (refusal != part.end() && refusal->is_string()) continue;
            throw std::invalid_argument(where + ".content refusal parts need a string `refusal`");
        }
        throw std::invalid_argument(where + ".content has a part of type " + json(type).dump() +
                                    "; this server reads text parts only");
    }
}

// The text of a part check_content passed, or null for a part that carries
// none (a tool message's non-text part, an assistant's refusal).
const std::string* part_text(const json& part) {
    const auto type = part.find("type");
    if (type != part.end() && !type->is_null() &&
        type->get_ref<const std::string&>() != "text")
        return nullptr;
    const auto text = part.find("text");
    return text == part.end() ? nullptr : &text->get_ref<const std::string&>();
}

// OpenAI `content` may be a string or an array of typed parts (multimodal).
// v1 supports text: a string passes through; an array concatenates text parts.
// check_content has refused every other shape before this runs.
std::string extract_content(const json& c) {
    if (c.is_string()) return c.get<std::string>();
    if (c.is_array()) {
        std::string out;
        for (const auto& part : c)
            if (const std::string* t = part_text(part)) out += *t;
        return out;
    }
    return std::string();
}

// `stop` may be a string, an array of strings, null, or absent. Any other
// value is refused: a dropped stop sequence lets the reply run past the place
// the client asked it to end.
std::vector<std::string> parse_stop(const json& j) {
    std::vector<std::string> out;
    const json* s = field(j, "stop");
    if (s == nullptr) return out;
    if (s->is_string()) {
        out.push_back(s->get<std::string>());
    } else if (s->is_array()) {
        for (const auto& e : *s) {
            if (!e.is_string())
                throw std::invalid_argument("stop must be a string or an array of strings");
            out.push_back(e.get<std::string>());
        }
    } else {
        throw std::invalid_argument("stop must be a string or an array of strings");
    }
    return out;
}

// The output limit a client sends (`max_tokens`, `max_completion_tokens`): a
// whole number of at least 1. Downstream a value of 0 or less means "no limit of
// the request's own" (spec_tokens_within_limit, the context check in
// serve_loop.cpp), so `"max_tokens": -5` was served to its natural end. A float
// with a whole value (16.0) is taken, as vLLM's request model takes it. A value
// above the int range is held at the range's top: the context check refuses it.
int parse_output_limit(const json& v, const char* name) {
    constexpr int64_t kMax = std::numeric_limits<int32_t>::max();
    if (v.is_number_unsigned()) {
        const auto u = v.get<uint64_t>();
        if (u >= 1) return static_cast<int>(u > static_cast<uint64_t>(kMax) ? kMax : u);
    } else if (v.is_number_integer()) {
        const auto x = v.get<int64_t>();
        if (x >= 1) return static_cast<int>(x > kMax ? kMax : x);
    } else if (v.is_number_float()) {
        const double f = v.get<double>();
        if (f >= 1.0 && f == std::floor(f)) return static_cast<int>(f > static_cast<double>(kMax) ? kMax : static_cast<int64_t>(f));
    }
    throw std::invalid_argument(std::string(name) + " must be an integer of at least 1");
}

// The most top logprobs a request may ask for. vLLM's default max_logprobs
// (vllm/config/model.py) and OpenAI's documented top_logprobs range (0-20).
inline constexpr int kMaxLogprobs = 20;

// The sampler works in fp32. Two request values scale a logit, and both are
// bounded:
//   - temperature divides it. A sampling temperature below
//     kMinSamplingTemperature is raised to it, as vLLM's SamplingParams does
//     (sampling_params.py _MAX_TEMP = 1e-2). 0 stays greedy.
//   - repetition_penalty divides a positive logit and multiplies a negative
//     one. It must lie in [1 / kMaxRepetitionScale, kMaxRepetitionScale].
// The static_assert covers a logit of up to kSamplerLogitBound in magnitude:
// the value the sampler writes for +-inf (python/tnd/sampler.py,
// the two nan_to_num calls), and far above what a model emits (tens). It is
// not a bound on every input: nan_to_num leaves a finite logit as it is, so a
// forward that emits a finite logit above 1e4 has less room than this.
inline constexpr double kSamplerLogitBound = 1e4;
inline constexpr float kMinSamplingTemperature = 1e-2f;
inline constexpr float kMaxRepetitionScale = 1e30f;
static_assert(kSamplerLogitBound * static_cast<double>(kMaxRepetitionScale) /
                      static_cast<double>(kMinSamplingTemperature) <
                  static_cast<double>(FLT_MAX),
              "a penalised, temperature-scaled logit of 1e4 must stay finite in fp32");

// Refuse sampling values the engine cannot honour, with the message vLLM's
// SamplingParams._verify_args gives, so the handler answers 400 instead of
// serving a request shaped by a value it ignored. Fields this server does not
// implement (n > 1, best_of > 1, echo) are refused, not dropped.
void check_sampling(const json& j, ServerSamplingParams& p) {
    auto bad = [](const std::string& m) { throw std::invalid_argument(m); };
    if (read_int64(j, "n", 1) != 1)
        bad("n must be 1: this server returns one choice per request");
    if (read_int64(j, "best_of", 1) > 1)
        bad("best_of is not supported");
    if (read_bool(j, "echo", false))
        bad("echo is not supported");
    if (!(p.temperature >= 0.0f))
        bad("temperature must be non-negative, got " + std::to_string(p.temperature));
    if (p.temperature > 0.0f && p.temperature < kMinSamplingTemperature)
        p.temperature = kMinSamplingTemperature;
    if (!(p.top_p > 0.0f && p.top_p <= 1.0f))
        bad("top_p must be in (0, 1], got " + std::to_string(p.top_p));
    if (p.top_k == 0) p.top_k = -1;  // vLLM: 0 and -1 both disable top-k
    if (p.top_k < -1)
        bad("top_k must be -1 (disable), or at least 1, got " + std::to_string(p.top_k));
    if (!(p.min_p >= 0.0f && p.min_p <= 1.0f))
        bad("min_p must be in [0, 1], got " + std::to_string(p.min_p));
    if (!(p.frequency_penalty >= -2.0f && p.frequency_penalty <= 2.0f))
        bad("frequency_penalty must be in [-2, 2], got " + std::to_string(p.frequency_penalty));
    if (!(p.presence_penalty >= -2.0f && p.presence_penalty <= 2.0f))
        bad("presence_penalty must be in [-2, 2], got " + std::to_string(p.presence_penalty));
    if (!(p.repetition_penalty > 0.0f))
        bad("repetition_penalty must be greater than zero, got " +
            std::to_string(p.repetition_penalty));
    if (!(p.repetition_penalty >= 1.0f / kMaxRepetitionScale &&
          p.repetition_penalty <= kMaxRepetitionScale))
        bad("repetition_penalty must be in [1e-30, 1e30]");
    if (p.min_tokens < 0)
        bad("min_tokens must be greater than or equal to 0, got " + std::to_string(p.min_tokens));
    if (p.output_limit_given && p.min_tokens > p.max_new_tokens)
        bad("min_tokens must be less than or equal to max_tokens");
    for (const char* k : {"logprobs", "top_logprobs"}) {
        const json* f = field(j, k);
        if (f == nullptr || (f->is_boolean() && std::string(k) == "logprobs")) continue;
        if (!is_whole_number(*f))
            bad(std::string(k) + (std::string(k) == "logprobs"
                                      ? " must be a boolean or an integer"
                                      : " must be an integer"));
        const auto v = read_int64(j, k, 0);
        if (v < 0 || v > kMaxLogprobs)
            bad(std::string(k) + " must be in [0, " + std::to_string(kMaxLogprobs) + "], got " +
                std::to_string(v));
    }
}

// `d` supplies the value for every sampling field the body does not name. The
// checkpoint's own generation_config.json arrives that way, so `j.contains(k)`
// stays the presence bit at the one moment it exists: resolving after the parse
// could not tell an omitted temperature from one sent at the protocol default.
ServerSamplingParams parse_sampling(const json& j, const ServerSamplingParams& d) {
    ServerSamplingParams p;
    auto getf = [&](const char* k, float d) -> float { return read_float(j, k, d); };
    auto geti = [&](const char* k, int d) -> int { return read_int(j, k, d); };
    p.temperature = getf("temperature", d.temperature);
    p.top_p = getf("top_p", d.top_p);
    p.top_k = geti("top_k", d.top_k);
    p.min_p = getf("min_p", d.min_p);
    // Hugging Face does not serialize these two, so they keep their literals.
    p.frequency_penalty = getf("frequency_penalty", 0.0f);
    p.presence_penalty = getf("presence_penalty", 0.0f);
    p.repetition_penalty = getf("repetition_penalty", d.repetition_penalty);

    // max_completion_tokens (newer) wins over max_tokens. Null is "no limit of
    // the request's own"; a string or a boolean is refused by parse_output_limit.
    if (const json* v = field(j, "max_completion_tokens")) {
        p.max_new_tokens = parse_output_limit(*v, "max_completion_tokens");
        p.output_limit_given = true;
    } else if (const json* v2 = field(j, "max_tokens")) {
        p.max_new_tokens = parse_output_limit(*v2, "max_tokens");
        p.output_limit_given = true;
    }

    // A seed is a whole number that fits int64 (vLLM's range). -1 means none.
    // 42.0 is 42, as for every other integer field; a seed past the range is
    // refused, not held: a held seed would be a different seed.
    if (const json* v = field(j, "seed")) {
        bool fits = is_whole_number(*v);
        if (fits && v->is_number_unsigned())
            fits = v->get<uint64_t>() <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        if (fits && v->is_number_float()) {
            const double f = v->get<double>();
            fits = f >= -9223372036854775808.0 && f < 9223372036854775808.0;
        }
        if (!fits) throw std::invalid_argument("seed must be an integer in the int64 range");
        p.seed = static_cast<long>(whole_to_int64(*v));
    }

    // Bench-only: full-length decode regardless of EOS. Default off.
    p.ignore_eos = read_bool(j, "ignore_eos", p.ignore_eos);

    // min_tokens: EOS finishes are suppressed until the request has produced
    // this many output tokens (0 => off). Enforced driver-side in
    // serve_loop.cpp's fan-out, which clears the finished mask while
    // gen_tokens < min_tokens -- mirroring vllm_adapter.py:202.
    p.min_tokens = geti("min_tokens", 0);

    p.skip_special_tokens = read_bool(j, "skip_special_tokens", p.skip_special_tokens);

    // chat: boolean `logprobs` + integer `top_logprobs`. completions: integer
    // `logprobs`. check_sampling refuses any other type and any value outside
    // [0, kMaxLogprobs], so the narrowing below is of a checked value.
    if (const json* t = field(j, "top_logprobs"); t != nullptr && is_whole_number(*t)) {
        p.logprobs = read_int(j, "top_logprobs", 0);
    } else if (const json* l = field(j, "logprobs")) {
        if (is_whole_number(*l)) {
            p.logprobs = read_int(j, "logprobs", 0);
        } else if (l->is_boolean() && l->get<bool>()) {
            p.logprobs = 1;
        }
    }
    check_sampling(j, p);
    return p;
}

// Structured output. The accepted shapes are the ones vLLM accepts (checked
// against vLLM main 46042d71: entrypoints/generate/base/protocol.py
// ResponseFormat / structured_outputs_from_response_format, and
// sampling_params.py StructuredOutputsParams):
//   response_format: {"type": "text" | "json_object" | "json_schema",
//                     "json_schema": {"name", "schema", "strict", "description"}}
//   structured_outputs: exactly one of {"json", "regex", "choice", "grammar",
//                       "json_object"}
// A malformed value throws; the handler's phase-1 catch answers 400. vLLM
// removed guided_json / guided_regex / guided_grammar / guided_choice: it
// ignores them, answers 200 and warns once. So does this parser.
[[noreturn]] void bad_grammar(const std::string& what) {
    throw std::invalid_argument(what);
}

GrammarSpec parse_structured_outputs(const json& so) {
    if (!so.is_object()) bad_grammar("structured_outputs must be an object");
    // Options vLLM takes and this server does not apply. Refused when set, so
    // a client never gets output shaped by a default it turned off.
    for (const char* k : {"structural_tag", "whitespace_pattern"}) {
        if (so.contains(k) && !so[k].is_null())
            bad_grammar(std::string("structured_outputs.") + k + " is not supported");
    }
    for (const char* k : {"disable_any_whitespace", "disable_additional_properties"}) {
        if (!so.contains(k) || so[k].is_null()) continue;
        if (!so[k].is_boolean())
            bad_grammar(std::string("structured_outputs.") + k + " must be a boolean");
        if (so[k].get<bool>())
            bad_grammar(std::string("structured_outputs.") + k + " is not supported");
    }
    GrammarSpec g;
    int count = 0;
    auto present = [&](const char* k) { return so.contains(k) && !so[k].is_null(); };
    if (present("json")) {
        ++count;
        const json& v = so["json"];
        if (v.is_object()) {
            g.text = v.dump();
        } else if (v.is_string()) {
            // vLLM: "Invalid JSON grammar specification." when it does not parse.
            const json parsed = json::parse(v.get<std::string>(), nullptr, /*allow_exceptions=*/false);
            if (parsed.is_discarded())
                bad_grammar("structured_outputs.json is a string that is not valid JSON");
            g.text = v.get<std::string>();
        } else {
            bad_grammar("structured_outputs.json must be a JSON schema object or a string");
        }
        g.kind = GrammarSpec::Kind::kJsonSchema;
    }
    if (present("regex")) {
        ++count;
        if (!so["regex"].is_string()) bad_grammar("structured_outputs.regex must be a string");
        g.kind = GrammarSpec::Kind::kRegex;
        g.text = so["regex"].get<std::string>();
    }
    if (present("choice")) {
        ++count;
        const json& c = so["choice"];
        if (!c.is_array() || c.empty())
            bad_grammar("structured_outputs.choice must be a non-empty array of strings");
        for (const auto& e : c)
            if (!e.is_string())
                bad_grammar("structured_outputs.choice must be a non-empty array of strings");
        g.kind = GrammarSpec::Kind::kChoice;
        g.text = c.dump();
    }
    if (present("grammar")) {
        ++count;
        if (!so["grammar"].is_string()) bad_grammar("structured_outputs.grammar must be a string");
        g.kind = GrammarSpec::Kind::kEbnf;
        g.text = so["grammar"].get<std::string>();
    }
    if (present("json_object")) {
        ++count;
        if (!so["json_object"].is_boolean() || !so["json_object"].get<bool>())
            bad_grammar("structured_outputs.json_object must be true when present");
        g.kind = GrammarSpec::Kind::kJsonObject;
        g.text.clear();
    }
    if (count > 1)
        bad_grammar("You can only use one kind of structured outputs constraint "
                    "('json', 'regex', 'choice', 'grammar' or 'json_object')");
    if (count < 1)
        bad_grammar("You must use one kind of structured outputs constraint "
                    "('json', 'regex', 'choice', 'grammar' or 'json_object')");
    return g;
}

GrammarSpec parse_grammar(const json& j) {
    GrammarSpec g;
    for (const char* k : {"guided_json", "guided_regex", "guided_grammar", "guided_choice"}) {
        if (!j.contains(k)) continue;
        static std::once_flag warned;
        std::call_once(warned, [k] {
            std::fprintf(stderr,
                         "[tnd] a request carries the removed field '%s': it is ignored and the "
                         "output is NOT constrained (as in vLLM). Use structured_outputs or "
                         "response_format.\n", k);
        });
        break;
    }
    const bool has_so = j.contains("structured_outputs") && !j["structured_outputs"].is_null();
    if (has_so) g = parse_structured_outputs(j["structured_outputs"]);

    if (!j.contains("response_format") || j["response_format"].is_null()) return g;
    const json& rf = j["response_format"];
    if (!rf.is_object()) bad_grammar("response_format must be an object");
    if (!rf.contains("type") || !rf["type"].is_string())
        bad_grammar("response_format.type must be one of 'text', 'json_object', 'json_schema'");
    const std::string type = rf["type"].get<std::string>();
    if (type == "text") return g;  // vLLM: structured_outputs stands
    GrammarSpec from_rf;
    if (type == "json_object") {
        from_rf.kind = GrammarSpec::Kind::kJsonObject;
    } else if (type == "json_schema") {
        if (!rf.contains("json_schema") || rf["json_schema"].is_null())
            bad_grammar("When response_format type is 'json_schema', the 'json_schema' "
                        "field must be provided.");
        const json& js = rf["json_schema"];
        if (!js.is_object()) bad_grammar("response_format.json_schema must be an object");
        if (!js.contains("name") || !js["name"].is_string())
            bad_grammar("response_format.json_schema.name must be a string");
        if (js.contains("strict") && !js["strict"].is_null() && !js["strict"].is_boolean())
            bad_grammar("response_format.json_schema.strict must be a boolean");
        if (!js.contains("schema") || js["schema"].is_null())
            bad_grammar("response_format.json_schema.schema must be provided");
        if (!js["schema"].is_object())
            bad_grammar("response_format.json_schema.schema must be a JSON schema object");
        from_rf.kind = GrammarSpec::Kind::kJsonSchema;
        from_rf.text = js["schema"].dump();
    } else if (type == "structural_tag") {
        bad_grammar("response_format type 'structural_tag' is not supported");
    } else {
        bad_grammar("response_format.type must be one of 'text', 'json_object', 'json_schema'");
    }
    // vLLM lays response_format over structured_outputs (dataclasses.replace,
    // entrypoints/generate/base/protocol.py structured_outputs_from_response_format)
    // and then counts the constraints. The same kind in both: response_format's
    // value replaces the other and the count is one. Two kinds: an error.
    if (g.active() && g.kind != from_rf.kind)
        bad_grammar("You can only use one kind of structured outputs constraint: "
                    "response_format and structured_outputs name different kinds");
    return from_rf;
}

using ojson = nlohmann::ordered_json;

[[noreturn]] void bad(const std::string& msg) { throw std::invalid_argument(msg); }

// Refuses (400) JSON text nested deeper than kMaxRequestJsonDepth, before it is
// parsed: past that depth the recursive steps after the parse could overflow the
// worker's stack (openai_schema.h). `what` names the text in the message.
void check_request_depth(std::string_view text, const char* what) {
    if (json_nesting_depth(text, kMaxRequestJsonDepth) > kMaxRequestJsonDepth)
        bad(std::string(what) + " nests JSON arrays and objects more than " +
            std::to_string(kMaxRequestJsonDepth) + " levels deep; this server accepts at most " +
            std::to_string(kMaxRequestJsonDepth));
}

// A tool message's content: an array of text parts is joined with "\n"
// (vLLM chat_message.py, the `role == "tool"` branch).
std::string tool_message_content(const json& c) {
    if (!c.is_array()) return extract_content(c);
    std::string out;
    bool first = true;
    for (const auto& part : c) {
        const std::string* t = part_text(part);
        if (t == nullptr) continue;
        if (!first) out += "\n";
        out += *t;
        first = false;
    }
    return out;
}

// An assistant message's `tool_calls`, checked and with each
// `function.arguments` turned into an object: a JSON string is parsed; a
// malformed string, a non-object value, null and "" become {} (vLLM
// `_postprocess_messages`: a bad string in the history must not fail every
// later turn). Returns null for an absent, null or empty list.
ojson parse_message_tool_calls(const ojson& m) {
    auto it = m.find("tool_calls");
    if (it == m.end() || it->is_null()) return ojson();
    if (!it->is_array()) bad("`tool_calls` of an assistant message must be an array.");
    if (it->empty()) return ojson();
    ojson out = *it;
    for (auto& item : out) {
        if (!item.is_object()) bad("assistant tool_calls entries must be objects.");
        auto type = item.find("type");
        auto fn = item.find("function");
        const bool type_ok = type == item.end() ||
                             (type->is_string() && type->get<std::string>() == "function");
        if (!type_ok || fn == item.end() || !fn->is_object())
            bad("chat completions only support assistant tool_calls of type 'function'.");
        auto name = fn->find("name");
        if (name == fn->end() || !name->is_string())
            bad("an assistant tool_calls entry needs a string `function.name`.");
        ojson args = ojson::object();
        auto a = fn->find("arguments");
        if (a != fn->end()) {
            if (a->is_object()) {
                args = *a;
            } else if (a->is_string()) {
                const std::string& text = a->get_ref<const std::string&>();
                check_request_depth(text, "an assistant tool call's `function.arguments`");
                ojson parsed = ojson::parse(text, nullptr, /*allow_exceptions=*/false);
                if (parsed.is_object()) args = std::move(parsed);
            }
        }
        (*fn)["arguments"] = std::move(args);
    }
    return out;
}

// `tools`, `tool_choice` and `parallel_tool_calls`. Names, defaults and error
// texts follow vLLM's check_tool_usage (see the ToolChoice comment).
void parse_tools(const ojson& j, ChatCompletionRequest& r) {
    if (auto it = j.find("tools"); it != j.end() && !it->is_null()) {
        if (!it->is_array()) bad("`tools` must be an array of function tools.");
        for (const auto& t : *it) {
            if (!t.is_object()) bad("each entry of `tools` must be an object.");
            auto type = t.find("type");
            if (type != t.end() && !(type->is_string() && type->get<std::string>() == "function"))
                bad("each entry of `tools` must have `type`: \"function\".");
            auto fn = t.find("function");
            if (fn == t.end() || !fn->is_object())
                bad("each entry of `tools` needs a `function` object.");
            auto name = fn->find("name");
            if (name == fn->end() || !name->is_string())
                bad("each entry of `tools` needs a string `function.name`.");
            auto params = fn->find("parameters");
            if (params != fn->end() && !params->is_null() && !params->is_object())
                bad("`function.parameters` of a tool must be an object.");
        }
        if (!it->empty()) r.tools = *it;  // [] is normalised to "no tools"
    }

    if (auto it = j.find("parallel_tool_calls"); it != j.end() && !it->is_null()) {
        if (!it->is_boolean()) bad("`parallel_tool_calls` must be a boolean.");
        r.parallel_tool_calls = it->get<bool>();
    }

    const bool has_tools = !r.tools.is_null();
    auto tc = j.find("tool_choice");
    if (tc == j.end() || tc->is_null()) {
        r.tool_choice = has_tools ? ToolChoice::kAuto : ToolChoice::kNone;
        return;
    }
    if (tc->is_string()) {
        const std::string v = tc->get<std::string>();
        if (v == "none") { r.tool_choice = ToolChoice::kNone; return; }
        if (v == "auto") {
            r.tool_choice = has_tools ? ToolChoice::kAuto : ToolChoice::kNone;
            return;
        }
        if (!has_tools) bad("When using `tool_choice`, `tools` must be set.");
        if (v == "required") { r.tool_choice = ToolChoice::kRequired; return; }
        bad("Invalid value for `tool_choice`: " + v +
            "! Only named tools, \"none\", \"auto\" or \"required\" are supported.");
    }
    if (!has_tools) bad("When using `tool_choice`, `tools` must be set.");
    if (!tc->is_object())
        bad("Invalid value for `tool_choice`: " + tc->dump() +
            "! Only named tools, \"none\", \"auto\" or \"required\" are supported.");
    const std::string usage =
        "Correct usage: `{\"type\": \"function\", \"function\": {\"name\": \"my_function\"}}`";
    auto fn = tc->find("function");
    if (fn == tc->end() || !fn->is_object())
        bad("Invalid value for `function` in `tool_choice`! " + usage);
    auto name = fn->find("name");
    if (name == fn->end()) bad("Expected field `name` in `function` in `tool_choice`! " + usage);
    if (!name->is_string() || name->get<std::string>().empty())
        bad("Invalid `name` in `function` in `tool_choice`! " + usage);
    const std::string want = name->get<std::string>();
    for (const auto& t : r.tools) {
        if (t["function"]["name"].get<std::string>() == want) {
            r.tool_choice = ToolChoice::kNamed;
            r.tool_choice_name = want;
            return;
        }
    }
    bad("The tool `" + want + "` specified in `tool_choice` does not match any of the "
        "specified `tools`");
}

// True when the body carries a field parse_tools or parse_message_tool_calls
// reads. Only then is the body parsed a second time, in key order.
bool has_tool_fields(const json& j) {
    if (j.contains("tools") || j.contains("tool_choice") || j.contains("parallel_tool_calls"))
        return true;
    if (j.contains("messages") && j["messages"].is_array())
        for (const auto& m : j["messages"])
            if (m.is_object() && m.contains("tool_calls")) return true;
    return false;
}

// vLLM's request `priority`: an integer, lower runs first, 0 when
// absent or null. Anything else is a client error, as in vLLM (pydantic int):
// a fraction, a string, or a value outside int32 (tnd_request_ctx.priority).
// A client may only lower its own priority: a negative value is clamped to 0,
// so no client runs ahead of default traffic. A quota (ADMISSION) stage may
// still set a negative value (Decision (owner, 2026-11-27), plan §3).
int parse_priority(const json& j) {
    if (!j.contains("priority") || j["priority"].is_null()) return 0;
    const auto& v = j["priority"];
    if (v.is_number_integer()) {
        if (v.is_number_unsigned()) {
            const auto u = v.get<uint64_t>();
            if (u <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
                return static_cast<int>(u);
        } else {
            const auto x = v.get<int64_t>();
            if (x >= std::numeric_limits<int32_t>::min() &&
                x <= std::numeric_limits<int32_t>::max())
                return x < 0 ? 0 : static_cast<int>(x);
        }
    }
    throw std::invalid_argument("priority must be an integer in the int32 range");
}

}  // namespace

// vLLM's request `cache_salt`: a non-empty string, or absent / null for none.
// Anything else is a client error, with vLLM's own message.
static std::string parse_cache_salt(const json& j) {
    if (!j.contains("cache_salt") || j["cache_salt"].is_null()) return std::string();
    const auto& v = j["cache_salt"];
    if (v.is_string() && !v.get_ref<const std::string&>().empty()) return v.get<std::string>();
    throw std::invalid_argument("Parameter 'cache_salt' must be a non-empty string if provided.");
}

// The fields both routes read first. A body that is not a JSON object has no
// fields at all. `model`, `stream` and `stream_options` of the wrong type were a
// 400 already, with the JSON library's text ("type must be boolean, but is
// string"); these name the field.
template <typename Request>
static void parse_common(const json& j, Request& r) {
    if (!j.is_object()) throw std::invalid_argument("the request body must be a JSON object");
    r.model = read_string(j, "model");
    r.stream = read_bool(j, "stream", false);
    if (const json* so = field(j, "stream_options")) {
        if (!so->is_object()) throw std::invalid_argument("stream_options must be an object");
        if (const json* u = field(*so, "include_usage")) {
            if (!u->is_boolean())
                throw std::invalid_argument("stream_options.include_usage must be a boolean");
            r.include_usage = u->get<bool>();
        }
    }
}

ChatCompletionRequest ChatCompletionRequest::from_json(const std::string& body) {
    return from_json(body, ServerSamplingParams{});
}

ChatCompletionRequest ChatCompletionRequest::from_json(
        const std::string& body, const ServerSamplingParams& defaults) {
    check_request_depth(body, "the request body");
    json j = json::parse(body);  // throws on malformed → caller returns HTTP 400
    // Read before `messages` is moved into messages_json below: a message's
    // `tool_calls` is one of the fields it looks for.
    ChatCompletionRequest r;
    parse_common(j, r);
    const bool tool_fields = has_tool_fields(j);
    // `messages` is the prompt: an array of objects, each with a string `role`.
    // A body without such an array is refused.
    if (!j.contains("messages") || !j["messages"].is_array())
        throw std::invalid_argument("messages is required and must be an array of messages");
    {
        size_t idx = 0;
        for (const auto& m : j["messages"]) {
            const std::string where = "messages[" + std::to_string(idx++) + "]";
            if (!m.is_object()) throw std::invalid_argument(where + " must be an object");
            if (!m.contains("role") || !m["role"].is_string())
                throw std::invalid_argument(where + ".role must be a string");
            ChatMessage cm;
            cm.role = m["role"].get<std::string>();
            const json c = m.contains("content") ? m["content"] : json();
            check_content(c, cm.role, where);
            cm.content = cm.role == "tool" ? tool_message_content(c) : extract_content(c);
            if (m.contains("tool_call_id") && m["tool_call_id"].is_string())
                cm.tool_call_id = m["tool_call_id"].get<std::string>();
            if (m.contains("name") && m["name"].is_string())
                cm.name = m["name"].get<std::string>();
            r.messages.push_back(std::move(cm));
        }
        r.messages_json = std::move(j["messages"]);
    }
    if (j.contains("chat_template_kwargs"))
        r.chat_template_kwargs = std::move(j["chat_template_kwargs"]);
    if (j.contains("reasoning_effort"))
        r.reasoning_effort = std::move(j["reasoning_effort"]);
    if (j.contains("tools") && j["tools"].is_array() && !j["tools"].empty())
        r.tools_requested = true;
    r.stop = parse_stop(j);
    r.sampling = parse_sampling(j, defaults);
    r.grammar = parse_grammar(j);

    // Tool fields. The second, ordered parse keeps the client's key order, so
    // the chat template prints a tool definition the way Hugging Face would.
    // A body with no tool field is parsed once, as before.
    if (tool_fields) {
        const ojson oj = ojson::parse(body);
        parse_tools(oj, r);
        if (oj.contains("messages") && oj["messages"].is_array()) {
            size_t i = 0;
            for (const auto& m : oj["messages"]) {
                if (i < r.messages.size() && m.is_object() && r.messages[i].role == "assistant")
                    r.messages[i].tool_calls = parse_message_tool_calls(m);
                ++i;
            }
        }
    }
    r.priority = parse_priority(j);
    r.cache_salt = parse_cache_salt(j);
    return r;
}

CompletionRequest CompletionRequest::from_json(const std::string& body) {
    return from_json(body, ServerSamplingParams{});
}

CompletionRequest CompletionRequest::from_json(
        const std::string& body, const ServerSamplingParams& defaults) {
    check_request_depth(body, "the request body");
    json j = json::parse(body);
    CompletionRequest r;
    parse_common(j, r);
    // A prompt is a string, a list of one string, a list of token ids, or a
    // list of one list of token ids. Anything else is a 400: before this, a
    // token-id list became an empty prompt that the engine never answered.
    if (!j.contains("prompt") || j["prompt"].is_null())
        throw std::invalid_argument("'prompt' is required");
    const json& p = j["prompt"];
    auto read_ids = [&r](const json& ids) {
        r.prompt_token_ids.reserve(ids.size());
        for (const auto& t : ids) {
            if (!t.is_number_integer())
                throw std::invalid_argument("'prompt' token ids must be integers");
            const auto v = t.get<int64_t>();
            if (v < 0 || v > std::numeric_limits<int32_t>::max())
                throw std::invalid_argument("'prompt' token id out of range: " + std::to_string(v));
            r.prompt_token_ids.push_back(static_cast<int32_t>(v));
        }
        r.has_prompt_token_ids = true;
    };
    if (p.is_string()) {
        r.prompt = p.get<std::string>();
    } else if (p.is_array() && !p.empty() && p[0].is_string()) {
        if (p.size() != 1)
            throw std::invalid_argument("'prompt' holds one prompt per request (batched prompts are not supported)");
        r.prompt = p[0].get<std::string>();
    } else if (p.is_array() && !p.empty() && p[0].is_array()) {
        if (p.size() != 1)
            throw std::invalid_argument("'prompt' holds one prompt per request (batched prompts are not supported)");
        read_ids(p[0]);
    } else if (p.is_array() && !p.empty() && p[0].is_number()) {
        read_ids(p);
    } else if (p.is_array()) {
        throw std::invalid_argument("'prompt' cannot be empty");
    } else {
        throw std::invalid_argument("'prompt' must be a string, a list of one string, or a list of token ids");
    }
    r.stop = parse_stop(j);
    r.sampling = parse_sampling(j, defaults);
    r.grammar = parse_grammar(j);
    r.priority = parse_priority(j);
    r.cache_salt = parse_cache_salt(j);
    return r;
}

ChatCompletionChunk ChatCompletionChunk::delta(std::string id, std::string model,
                                               std::string content, int index) {
    ChatCompletionChunk c;
    c.id = std::move(id);
    c.model = std::move(model);
    c.content = std::move(content);
    c.index = index;
    c.is_final = false;
    return c;
}

ChatCompletionChunk ChatCompletionChunk::final_(std::string id, std::string model,
                                                std::string finish_reason, int index) {
    ChatCompletionChunk c;
    c.id = std::move(id);
    c.model = std::move(model);
    c.index = index;
    c.is_final = true;
    c.finish_reason = std::move(finish_reason);
    return c;
}

json ChatCompletionChunk::to_json() const {
    json choice = {{"index", index}};
    if (!role.empty()) {
        choice["delta"] = {{"role", role}, {"content", content}};
        choice["finish_reason"] = nullptr;
    } else if (is_final || !tool_calls.is_null()) {
        // Without content, reasoning and tool_calls this is the old final
        // chunk: an empty delta.
        json d = json::object();
        if (!reasoning.empty()) d["reasoning_content"] = reasoning;
        if (!tool_calls.is_null()) {
            if (content.empty()) d["content"] = nullptr; else d["content"] = content;
            d["tool_calls"] = tool_calls;
        } else if (!content.empty()) {
            d["content"] = content;
        }
        choice["delta"] = std::move(d);
        if (is_final) choice["finish_reason"] = finish_reason; else choice["finish_reason"] = nullptr;
    } else {
        if (reasoning.empty()) {
            choice["delta"] = {{"content", content}};
        } else {
            choice["delta"] = {{"reasoning_content", reasoning}};
            if (!content.empty()) choice["delta"]["content"] = content;
        }
        choice["finish_reason"] = nullptr;
    }
    return {{"id", id},
            {"object", "chat.completion.chunk"},
            {"created", static_cast<long>(std::time(nullptr))},
            {"model", model},
            {"choices", json::array({choice})}};
}

// OpenAI usage. prompt_tokens_details appears only when the cached count is
// known, so a caller that passes nothing gets the old three-field shape.
static json usage_json(int prompt_tokens, int completion_tokens, int cached_tokens) {
    json u = {{"prompt_tokens", prompt_tokens},
              {"completion_tokens", completion_tokens},
              {"total_tokens", prompt_tokens + completion_tokens}};
    if (cached_tokens >= 0)
        u["prompt_tokens_details"] = {{"cached_tokens", std::min(cached_tokens, prompt_tokens)}};
    return u;
}

json usage_chunk_json(const std::string& id, const std::string& model,
                      const std::string& object,
                      int prompt_tokens, int completion_tokens, int cached_tokens) {
    return {{"id", id},
            {"object", object},
            {"created", static_cast<long>(std::time(nullptr))},
            {"model", model},
            {"choices", json::array()},
            {"usage", usage_json(prompt_tokens, completion_tokens, cached_tokens)}};
}

json error_json(const std::string& message, const std::string& type) {
    return {{"error", {{"message", message}, {"type", type}}}};
}

json models_json(const std::string& model_id) {
    json model = {{"id", model_id},
                  {"object", "model"},
                  {"created", static_cast<long>(std::time(nullptr))},
                  {"owned_by", "tnd"}};
    return {{"object", "list"}, {"data", json::array({model})}};
}

json full_chat_response(const std::string& id, const std::string& model,
                        const std::string& text, const std::string& finish_reason,
                        int prompt_tokens, int completion_tokens, int cached_tokens,
                        const std::string& reasoning) {
    json message = {{"role", "assistant"}, {"content", text}};
    if (!reasoning.empty()) message["reasoning_content"] = reasoning;
    json choice = {{"index", 0},
                   {"message", message},
                   {"finish_reason", finish_reason}};
    return {{"id", id},
            {"object", "chat.completion"},
            {"created", static_cast<long>(std::time(nullptr))},
            {"model", model},
            {"choices", json::array({choice})},
            {"usage", usage_json(prompt_tokens, completion_tokens, cached_tokens)}};
}

nlohmann::ordered_json full_chat_tool_response(
        const std::string& id, const std::string& model, const std::string& text,
        const nlohmann::ordered_json& tool_calls, const std::string& finish_reason,
        int prompt_tokens, int completion_tokens, int cached_tokens,
        const std::string& reasoning) {
    using ojson = nlohmann::ordered_json;
    ojson message = ojson::object();
    message["role"] = "assistant";
    if (text.empty()) message["content"] = nullptr;
    else message["content"] = text;
    if (!reasoning.empty()) message["reasoning_content"] = reasoning;
    message["tool_calls"] = tool_calls;
    ojson choice = ojson::object();
    choice["index"] = 0;
    choice["message"] = std::move(message);
    choice["finish_reason"] = finish_reason;
    ojson out = ojson::object();
    out["id"] = id;
    out["object"] = "chat.completion";
    out["created"] = static_cast<long>(std::time(nullptr));
    out["model"] = model;
    out["choices"] = ojson::array({std::move(choice)});
    out["usage"] = ojson::parse(usage_json(prompt_tokens, completion_tokens, cached_tokens).dump());
    return out;
}

json full_completion_response(const std::string& id, const std::string& model,
                              const std::string& text, const std::string& finish_reason,
                              int prompt_tokens, int completion_tokens, int cached_tokens) {
    json choice = {{"index", 0},
                   {"text", text},
                   {"finish_reason", finish_reason},
                   {"logprobs", nullptr}};
    return {{"id", id},
            {"object", "text_completion"},
            {"created", static_cast<long>(std::time(nullptr))},
            {"model", model},
            {"choices", json::array({choice})},
            {"usage", usage_json(prompt_tokens, completion_tokens, cached_tokens)}};
}

size_t json_nesting_depth(std::string_view text, size_t stop_above) noexcept {
    size_t depth = 0;
    size_t deepest = 0;
    bool in_string = false;
    bool escaped = false;
    for (const char c : text) {
        if (in_string) {
            if (escaped) escaped = false;
            else if (c == '\\') escaped = true;
            else if (c == '"') in_string = false;
            continue;
        }
        switch (c) {
        case '"':
            in_string = true;
            break;
        case '[':
        case '{':
            if (++depth > deepest) {
                deepest = depth;
                if (deepest > stop_above) return deepest;
            }
            break;
        case ']':
        case '}':
            if (depth > 0) --depth;  // a stray closer: the parser rejects the text later
            break;
        default:
            break;
        }
    }
    return deepest;
}

}  // namespace server
}  // namespace tnd
