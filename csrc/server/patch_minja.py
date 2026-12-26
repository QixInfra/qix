"""BUILD DEPENDENCY - DO NOT DELETE.

Invoked by CMakeLists.txt FetchContent PATCH_COMMAND for minja
(FetchContent_Declare(minja ... PATCH_COMMAND python3
${CMAKE_SOURCE_DIR}/csrc/server/patch_minja.py include/minja/minja.hpp)), in the minja
checkout. Deleting it breaks every cold-cache build at the patch step.

minja is the C++ Jinja engine that renders a checkpoint's chat template
(csrc/server/chat_template.cpp). It lacks two Python features that
DeepSeek-V4.1-Flash's chat_template.jinja uses, so every
/v1/chat/completions request to V4.1 failed with HTTP 500 "Object is not
callable: null at row 99" (4x B200, 2026-12-15). What this script changes in
include/minja/minja.hpp:

1. A global `dict(mapping=(), **kwargs)`: a new object holding the mapping's
   keys (or a list of [key, value] pairs), then the keyword arguments. The
   template calls it nine times, e.g. `dict(msg, content_blocks=blocks)` and
   `dict(schema.d, **{k: v})`.
2. `str.split(sep, maxsplit)`: upstream takes only `sep`. The template calls
   `name.split("::", 1)` when it renders tools.

With both, minja renders the V4.1 template byte-identical to transformers'
`apply_chat_template` (plain chat, system prompt, multi-turn, reasoning
effort, tool schemas, tool calls and tool results; tests/test_server_chat_template.cpp
holds the cases).

And one fix, in include/minja/chat-template.hpp (the file beside the header named on the command
line):

3. The capability probe in `chat_template`'s constructor checks that `full` has a byte before it
   reads the last one: a template may render a conversation to the empty string. The seed is
   tests/fuzz/corpus/fuzz_chat_template/crash-empty-render.

And one more fix in include/minja/minja.hpp:

4. Integer `/`, `//` and `%` go through two checked helpers: a zero divisor raises an error the
   renderer reports, like Python's ZeroDivisionError. Integer `+`, `-` and `*` wrap on overflow,
   with defined (unsigned) arithmetic. The seed is
   tests/fuzz/corpus/fuzz_chat_template/crash-divide-by-zero.

5. A bound on nesting. Rendering and evaluation count their nesting on the thread (at most 512
   levels), and so does the parser (at most 256: blocks, expressions and runs of `not`). Past the
   bound the template is
   refused with a one-line error the renderer reports, as Python refuses with RecursionError.
   The chat-template, tool-call and DSV4 unit tests that were there before this edit (53
   tests) also pass with both bounds set to 64, so no template they hold comes within a factor
   of four of a bound. The seeds are tests/fuzz/corpus/fuzz_chat_template/crash-recursive-macro,
   crash-macro-pair and crash-deep-parens. Loops are not bounded: a template that loops for a long
   time is slow.

6. A macro's callable, and a `{% call %}` block's, hold the render context weakly, because the
   context holds the callable. The seeds are tests/fuzz/corpus/fuzz_chat_template/macro_plain and
   call_block.

7. The filters `items`, `length` and `count` raised an error on a missing value. Jinja2 reads it as
   empty. Hermes-2-Pro's template applies both to a tool's `parameters.properties`, so a tool with no
   parameter list (`"parameters": {}`) was refused. minja has one value for missing and for null, so
   an explicit null counts as empty here too; Jinja2 refuses that one.


Each edit is idempotent: a marker comment says it is in, and a re-run leaves
the file alone. An anchor that is missing (an upstream change) fails the build
with the anchor named, rather than shipping an unpatched engine.
"""
from __future__ import annotations

import argparse
import os
import sys

DICT_MARKER = "// TND patch: dict()"
DICT_ANCHOR = '  globals.set("namespace", Value::callable('
DICT_CODE = r'''  // TND patch: dict() -- Python's dict(mapping=(), **kwargs), a new object
  // (csrc/server/patch_minja.py). DeepSeek-V4.1's chat template calls it, e.g.
  // `dict(msg, content_blocks=blocks)`.
  globals.set("dict", Value::callable([=](const std::shared_ptr<Context> &, ArgumentsValue & args) {
    args.expectArgs("dict", {0, 1}, {0, (std::numeric_limits<size_t>::max)()});
    auto out = Value::object();
    if (!args.args.empty()) {
      auto & src = args.args[0];
      if (src.is_object()) {
        for (auto & key : src.keys()) out.set(key, src.at(key));
      } else if (src.is_array()) {
        for (size_t i = 0; i < src.size(); ++i) {
          auto & kv = src.at(i);
          if (!kv.is_array() || kv.size() != 2)
            throw std::runtime_error("dict expects a list of [key, value] pairs, got: " + kv.dump());
          out.set(kv.at(0), kv.at(1));
        }
      } else if (!src.is_null()) {
        throw std::runtime_error("dict expects a mapping or a list of pairs, got: " + src.dump());
      }
    }
    for (auto & [name, value] : args.kwargs) out.set(name, value);
    return out;
  }));
'''

SPLIT_MARKER = "// TND patch: split maxsplit"
SPLIT_OLD = '''            vargs.expectArgs("split method", {1, 1}, {0, 0});
            auto sep = vargs.args[0].get<std::string>();
            auto parts = split(str, sep);
            Value result = Value::array();
            for (const auto& part : parts) {
              result.push_back(Value(part));
            }
            return result;'''
SPLIT_NEW = '''            // TND patch: split maxsplit -- Python's optional second argument
            // (csrc/server/patch_minja.py). DeepSeek-V4.1's template calls `name.split("::", 1)`.
            vargs.expectArgs("split method", {1, 2}, {0, 0});
            auto sep = vargs.args[0].get<std::string>();
            int64_t maxsplit = vargs.args.size() > 1 ? vargs.args[1].get<int64_t>() : -1;
            if (sep.empty()) throw std::runtime_error("split method: empty separator");
            Value result = Value::array();
            size_t start = 0;
            for (int64_t n = 0; maxsplit < 0 || n < maxsplit; ++n) {
              auto pos = str.find(sep, start);
              if (pos == std::string::npos) break;
              result.push_back(Value(str.substr(start, pos - start)));
              start = pos + sep.size();
            }
            result.push_back(Value(str.substr(start)));
            return result;'''

DIV_MARKER = "// TND patch: checked integer division"
DIV_ANCHOR = "namespace minja {\n\nclass Context;\n"
DIV_HELPERS = r'''namespace minja {

// TND patch: checked integer division (csrc/server/patch_minja.py). A zero divisor is an error
// the renderer reports; INT64_MIN / -1 wraps.
inline int64_t tnd_checked_div(int64_t a, int64_t b) {
  if (b == 0) throw std::runtime_error("integer division by zero");
  if (b == -1) return static_cast<int64_t>(uint64_t{0} - static_cast<uint64_t>(a));
  return a / b;
}
inline int64_t tnd_checked_mod(int64_t a, int64_t b) {
  if (b == 0) throw std::runtime_error("integer modulo by zero");
  if (b == -1) return 0;
  return a % b;
}
// Integer +, - and * wrap, as they did on every machine this ran on; written with unsigned
// arithmetic so that the overflow is defined.
inline int64_t tnd_wrap_add(int64_t a, int64_t b) { return static_cast<int64_t>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b)); }
inline int64_t tnd_wrap_sub(int64_t a, int64_t b) { return static_cast<int64_t>(static_cast<uint64_t>(a) - static_cast<uint64_t>(b)); }
inline int64_t tnd_wrap_mul(int64_t a, int64_t b) { return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b)); }

class Context;
'''
# (old, new, times): the integer arithmetic in the header.
DIV_EDITS = (
    ("        return get<int64_t>() / rhs.get<int64_t>();\n",
     "        return tnd_checked_div(get<int64_t>(), rhs.get<int64_t>());\n", 1),
    ("    return get<int64_t>() % rhs.get<int64_t>();\n",
     "    return tnd_checked_mod(get<int64_t>(), rhs.get<int64_t>());\n", 1),
    ("        return -get<int64_t>();\n", "        return tnd_wrap_sub(0, get<int64_t>());\n", 1),
    ("        return get<int64_t>() + rhs.get<int64_t>();\n",
     "        return tnd_wrap_add(get<int64_t>(), rhs.get<int64_t>());\n", 1),
    ("        return get<int64_t>() - rhs.get<int64_t>();\n",
     "        return tnd_wrap_sub(get<int64_t>(), rhs.get<int64_t>());\n", 1),
    ("        return get<int64_t>() * rhs.get<int64_t>();\n",
     "        return tnd_wrap_mul(get<int64_t>(), rhs.get<int64_t>());\n", 1),
    ("return l.get<int64_t>() / r.get<int64_t>();", "return tnd_checked_div(l.get<int64_t>(), r.get<int64_t>());", 1),
    ("return l.get<int64_t>() % r.get<int64_t>();", "return tnd_checked_mod(l.get<int64_t>(), r.get<int64_t>());", 1),
)

EMPTY_OLD = "(full[full.size() - 1] == '\\n' && (eos_pos_last == full.size() - eos_token_.size() - 1))"
EMPTY_NEW = ("(/* TND patch: empty render (csrc/server/patch_minja.py) */ !full.empty() &&\n"
             "                       full[full.size() - 1] == '\\n' && "
             "(eos_pos_last == full.size() - eos_token_.size() - 1))")
# The marker is a line comment in the docstring above and a block comment in the code.
EMPTY_IN = "TND patch: empty render"

DEPTH_MARKER = "// TND patch: nesting bound"
DEPTH_ANCHOR = "class Expression {\nprotected:\n"
DEPTH_HELPERS = r"""// TND patch: nesting bound (csrc/server/patch_minja.py). Each recursive entry below holds
// one of these; past the bound the template is refused with an error.
constexpr int kTndMaxRenderDepth = 512;  // render() and evaluate() frames on one thread
constexpr int kTndMaxParseDepth = 256;   // parseTemplate(), parseExpression() and `not` frames
inline int & tnd_render_depth() { static thread_local int depth = 0; return depth; }
inline int & tnd_parse_depth() { static thread_local int depth = 0; return depth; }
// Its own type, so that the frames it unwinds through do not each add a source location to it.
struct TndDepthError : std::runtime_error { using std::runtime_error::runtime_error; };
struct TndDepthGuard {
    int & depth;
    TndDepthGuard(int & d, int limit, const char * what) : depth(d) {
        if (depth >= limit) throw TndDepthError(what);
        ++depth;
    }
    ~TndDepthGuard() { --depth; }
    TndDepthGuard(const TndDepthGuard &) = delete;
    TndDepthGuard & operator=(const TndDepthGuard &) = delete;
};
#define TND_RENDER_GUARD() \
    TndDepthGuard tnd_guard(tnd_render_depth(), kTndMaxRenderDepth, \
                            "the template nests or recurses deeper than 512 levels")
#define TND_PARSE_GUARD() \
    TndDepthGuard tnd_guard(tnd_parse_depth(), kTndMaxParseDepth, \
                            "the template's blocks or expressions nest deeper than 256 levels")

"""
# (old, new): one guard at the top of each function that recurses.
DEPTH_EDITS = (
    ("    Value evaluate(const std::shared_ptr<Context> & context) const {\n        try {\n"
     "            return do_evaluate(context);\n        } catch (const std::exception & e) {\n",
     "    Value evaluate(const std::shared_ptr<Context> & context) const {\n        TND_RENDER_GUARD();\n        try {\n"
     "            return do_evaluate(context);\n        } catch (const TndDepthError &) {\n            throw;\n"
     "        } catch (const std::exception & e) {\n"),
    ("    void render(std::ostringstream & out, const std::shared_ptr<Context> & context) const {\n        try {\n"
     "            do_render(out, context);\n        } catch (const LoopControlException & e) {\n",
     "    void render(std::ostringstream & out, const std::shared_ptr<Context> & context) const {\n"
     "        TND_RENDER_GUARD();\n        try {\n"
     "            do_render(out, context);\n        } catch (const TndDepthError &) {\n            throw;\n"
     "        } catch (const LoopControlException & e) {\n"),
    ("    std::shared_ptr<Expression> parseExpression(bool allow_if_expr = true) {\n",
     "    std::shared_ptr<Expression> parseExpression(bool allow_if_expr = true) {\n        TND_PARSE_GUARD();\n"),
    ("    std::shared_ptr<Expression> parseLogicalNot() {\n",
     "    std::shared_ptr<Expression> parseLogicalNot() {\n        TND_PARSE_GUARD();\n"),
    ("          bool fully = false) const {\n        std::vector<std::shared_ptr<TemplateNode>> children;\n",
     "          bool fully = false) const {\n        TND_PARSE_GUARD();\n"
     "        std::vector<std::shared_ptr<TemplateNode>> children;\n"),
)

LEAK_MARKER = "// TND patch: weak context"
# (old, new): the two callables that were stored in the context they captured.
LEAK_EDITS = (
    ("        auto callable = Value::callable([this, macro_context](const std::shared_ptr<Context> & call_context, ArgumentsValue & args) {\n"
     "            auto execution_context = Context::make(Value::object(), macro_context);\n",
     "        // TND patch: weak context (csrc/server/patch_minja.py). The callable is stored in macro_context;\n"
     "        // a strong reference would make a cycle.\n"
     "        std::weak_ptr<Context> tnd_weak_context = macro_context;\n"
     "        auto callable = Value::callable([this, tnd_weak_context](const std::shared_ptr<Context> & call_context, ArgumentsValue & args) {\n"
     "            auto macro_context = tnd_weak_context.lock();\n"
     "            if (!macro_context) throw std::runtime_error(\"macro \" + name->get_name() + \" was called after its scope ended\");\n"
     "            auto execution_context = Context::make(Value::object(), macro_context);\n"),
    ("        auto caller = Value::callable([this, context](const std::shared_ptr<Context> &, ArgumentsValue &) -> Value {\n"
     "            return Value(body->render(context));\n",
     "        std::weak_ptr<Context> tnd_weak_context = context;  // TND patch: weak context, as in MacroNode\n"
     "        auto caller = Value::callable([this, tnd_weak_context](const std::shared_ptr<Context> &, ArgumentsValue &) -> Value {\n"
     "            auto context = tnd_weak_context.lock();\n"
     "            if (!context) throw std::runtime_error(\"caller() was called after its call block ended\");\n"
     "            return Value(body->render(context));\n"),
)

MISSING_MARKER = "// TND patch: missing is empty"
# (old, new): the filters that Jinja2 lets run on an undefined value.
MISSING_EDITS = (
    ("      if (!obj.is_object()) {\n        throw std::runtime_error(\"Can only get item pairs from a mapping\");\n",
     "      if (obj.is_null()) return items;  // TND patch: missing is empty (csrc/server/patch_minja.py)\n"
     "      if (!obj.is_object()) {\n        throw std::runtime_error(\"Can only get item pairs from a mapping\");\n"),
    ("      return (int64_t) items.size();\n", "      return (int64_t) (items.is_null() ? 0 : items.size());\n"),
    ("    return Value((int64_t) args.at(\"items\").size());\n",
     "    auto & items = args.at(\"items\");\n    return Value((int64_t) (items.is_null() ? 0 : items.size()));\n"),
)


def patch_chat_template(src: str) -> str:
    """The edit to include/minja/chat-template.hpp (item 3 of the module docstring)."""
    if EMPTY_IN in src:
        return src
    if src.count(EMPTY_OLD) != 1:
        raise SystemExit(f"patch_minja.py: anchor for the empty-render fix not found once: {EMPTY_OLD!r}")
    return src.replace(EMPTY_OLD, EMPTY_NEW)


def patch(src: str) -> str:
    if DICT_MARKER not in src:
        if src.count(DICT_ANCHOR) != 1:
            raise SystemExit(f"patch_minja.py: anchor for dict() not found once: {DICT_ANCHOR!r}")
        src = src.replace(DICT_ANCHOR, DICT_CODE + DICT_ANCHOR)
    if SPLIT_MARKER not in src:
        if src.count(SPLIT_OLD) != 1:
            raise SystemExit("patch_minja.py: upstream str.split body not found once")
        src = src.replace(SPLIT_OLD, SPLIT_NEW)
    if DIV_MARKER not in src:
        if src.count(DIV_ANCHOR) != 1:
            raise SystemExit(f"patch_minja.py: anchor for the division helpers not found once: {DIV_ANCHOR!r}")
        src = src.replace(DIV_ANCHOR, DIV_HELPERS)
        for old, new, times in DIV_EDITS:
            if src.count(old) != times:
                raise SystemExit(f"patch_minja.py: unchecked division not found {times} time(s): {old!r}")
            src = src.replace(old, new)
    if DEPTH_MARKER not in src:
        if src.count(DEPTH_ANCHOR) != 1:
            raise SystemExit(f"patch_minja.py: anchor for the nesting bound not found once: {DEPTH_ANCHOR!r}")
        src = src.replace(DEPTH_ANCHOR, DEPTH_HELPERS + DEPTH_ANCHOR)
        for old, new in DEPTH_EDITS:
            if src.count(old) != 1:
                raise SystemExit(f"patch_minja.py: recursive entry not found once: {old!r}")
            src = src.replace(old, new)
    if LEAK_MARKER not in src:
        for old, new in LEAK_EDITS:
            if src.count(old) != 1:
                raise SystemExit(f"patch_minja.py: context-capturing callable not found once: {old!r}")
            src = src.replace(old, new)
    if MISSING_MARKER not in src:
        for old, new in MISSING_EDITS:
            if src.count(old) != 1:
                raise SystemExit(f"patch_minja.py: filter on a missing value not found once: {old!r}")
            src = src.replace(old, new)
    return src


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("header", help="include/minja/minja.hpp, relative to the minja checkout")
    ap.add_argument("--sha", default="", help="this script's SHA-256 (CMake passes it so an "
                    "edit here changes the PATCH_COMMAND); unused")
    a = ap.parse_args(argv)
    with open(a.header, encoding="utf-8") as f:
        old = f.read()
    new = patch(old)
    if new != old:
        with open(a.header, "w", encoding="utf-8") as f:
            f.write(new)
    sibling = os.path.join(os.path.dirname(a.header), "chat-template.hpp")
    with open(sibling, encoding="utf-8") as f:
        old = f.read()
    new = patch_chat_template(old)
    if new != old:
        with open(sibling, "w", encoding="utf-8") as f:
            f.write(new)
    return 0


if __name__ == "__main__":
    sys.exit(main())
