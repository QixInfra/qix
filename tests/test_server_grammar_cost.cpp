// The compile-cost check (csrc/server/grammar_cost.h) and how the compiler
// service uses it: what the estimate counts, that no real pattern is refused,
// that the known slow inputs are refused before a compile slot is taken, which
// lane a constraint gets, and that a short compile finishes while long ones
// hold the long lane.

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <functional>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "csrc/server/engine_metrics_page.h"
#include "csrc/server/grammar_compiler.h"
#include "csrc/server/grammar_cost.h"
#include "csrc/tokenize/tokenizer.h"

namespace {

using namespace tnd::server;

constexpr int kFixtureVocab = 30522; // tests/fixtures/tokenizer/tokenizer.json

// CPU time of the calling thread, in ms. The bounds on how long a refusal or
// an estimate takes use it and not the wall clock: both run on the calling
// thread, and the wall clock of a loaded machine says nothing about them.
double thread_cpu_ms() {
  timespec ts{};
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
  return static_cast<double>(ts.tv_sec) * 1e3 + static_cast<double>(ts.tv_nsec) / 1e6;
}

std::string times(const std::string &unit, int n) {
  std::string s;
  for (int i = 0; i < n; ++i) s += unit;
  return s;
}

std::string replace_all(std::string s, const std::string &from, const std::string &to) {
  for (size_t p = 0; (p = s.find(from, p)) != std::string::npos; p += to.size())
    s.replace(p, from.size(), to);
  return s;
}

std::string json_string(const std::string &s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    o += c;
  }
  return o + "\"";
}

std::unique_ptr<GrammarCompilerService> fixture_service(GrammarCompilerOptions options = {}) {
  auto tok = tnd::tokenize::Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR);
  return GrammarCompilerService::from_tokenizer_json(
      std::string(TND_TEST_TOKENIZER_DIR) + "/tokenizer.json", kFixtureVocab, tok->stop_token_ids(),
      options);
}

GrammarSpec spec_of(GrammarSpec::Kind kind, std::string text) {
  GrammarSpec s;
  s.kind = kind;
  s.text = std::move(text);
  return s;
}

// One row of tests/fixtures/server_grammar_cost/realistic_patterns.tsv.
struct CorpusRow {
  std::string name;
  GrammarSpec spec;
};

std::vector<CorpusRow> realistic_corpus() {
  std::ifstream in(std::string(TND_TEST_GRAMMAR_COST_DIR) + "/realistic_patterns.tsv");
  std::vector<CorpusRow> rows;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    const size_t t1 = line.find('\t'), t2 = line.find('\t', t1 + 1);
    const std::string kind = line.substr(0, t1), text = line.substr(t2 + 1);
    CorpusRow row;
    row.name = line.substr(t1 + 1, t2 - t1 - 1);
    if (kind == "regex")
      row.spec = spec_of(GrammarSpec::Kind::kRegex, text);
    else if (kind == "pattern")
      row.spec = spec_of(GrammarSpec::Kind::kJsonSchema,
                         "{\"type\":\"string\",\"pattern\":" + json_string(text) + "}");
    else if (kind == "schema")
      row.spec = spec_of(GrammarSpec::Kind::kJsonSchema, text);
    else
      row.spec = spec_of(GrammarSpec::Kind::kEbnf, replace_all(text, "<LF>", "\n"));
    rows.push_back(std::move(row));
  }
  return rows;
}

// ---- The estimate --------------------------------------------------------------

TEST(GrammarCost, ARunOfOptionalItemsCostsMoreThanTheSquareOfItsLength) {
  const double c8 = regex_cost(times(".?", 8)).run_units;
  const double c16 = regex_cost(times(".?", 16)).run_units;
  const double c32 = regex_cost(times(".?", 32)).run_units;
  EXPECT_GT(c8, 0);
  EXPECT_GT(c16, 4 * c8);
  EXPECT_GT(c32, 4 * c16);
  const GrammarCost c = regex_cost(times(".?", 64));
  EXPECT_EQ(c.run_items, 64);
  EXPECT_NEAR(c.run_weight, kWeightAnyChar, 1e-6);
  EXPECT_TRUE(c.readable);
  // The length of the text bounds nothing: 512 literal characters cost less
  // than 8 optional ones.
  EXPECT_LT(regex_cost(times("a", 512)).units, 10);
  EXPECT_EQ(regex_cost(times("a", 512)).run_units, 0);
  EXPECT_EQ(regex_cost("").units, 0);
}

TEST(GrammarCost, AnItemWeighsByTheCharactersItAccepts) {
  auto run16 = [](const char *item) { return regex_cost(times(item, 16)).run_units; };
  EXPECT_LT(run16("a?"), run16("[a-z]?"));
  EXPECT_LT(run16("[a-z]?"), run16("[a-zA-Z]?"));
  EXPECT_LT(run16("[a-zA-Z]?"), run16("\\s?"));
  EXPECT_LT(run16("\\s?"), run16(".?"));
  EXPECT_NEAR(run16(".?") / run16("a?"), kWeightAnyChar, 0.5);
  // The same class, however it is written.
  EXPECT_DOUBLE_EQ(run16("[^\\n]?"), run16("[^\\x0a]?"));
  EXPECT_DOUBLE_EQ(run16("\\d?"), run16("[0-9]?"));
  EXPECT_DOUBLE_EQ(run16("\\w?"), run16("[a-zA-Z0-9_]?"));
  EXPECT_GT(run16("[^a]?"), run16("\\w?"));
  EXPECT_GT(run16("[\\u0080-\\U0010FFFF]?"), run16("a?"));
  // Every way to write "may be empty" is an item of the run.
  for (const char *item : {"a*", "(a|)", "(|a)", "(a)?", "(?:a)?", "a{0,1}", "a??", "(a?)", "(a*)+"})
    EXPECT_GE(regex_cost(times(item, 16)).run_items, 16) << item;
  for (const char *item : {"a", "a+", "(a|b)", "a{1,2}", "[ab]", "\\.", "\\?"})
    EXPECT_EQ(regex_cost(times(item, 16)).run_items, 0) << item;
}

TEST(GrammarCost, RequiredTextAfterARunMakesItCostMoreAndRunsAddUp) {
  const double alone = regex_cost(times(".?", 8)).run_units;
  const double followed = regex_cost(times(".?", 8) + "a").run_units;
  EXPECT_NEAR(followed / alone, 4.0, 0.01);
  // Two runs with text between them cost two runs, not one run of both. A run
  // at the end of a sequence that has required text is charged as followed.
  const double two = regex_cost(times(".?", 8) + "a" + times(".?", 8)).run_units;
  EXPECT_NEAR(two, 2 * followed, 1e-3);
  EXPECT_LT(two, regex_cost(times(".?", 16) + "a").run_units / 2);
  // One optional item between required ones is the cheap, common shape: 16
  // columns of `[^,]*,`.
  EXPECT_LT(regex_cost(times("[^,]*,", 16)).units, 250);
  EXPECT_LT(regex_cost(times("[^,]*,", 64)).run_units, 2000);
}

TEST(GrammarCost, NestingAndRepeatsAreCountedAsXGrammarCompilesThem) {
  const double run8 = regex_cost(times(".?", 8)).run_units;
  // A group that may be empty passes its run to the sequence around it.
  EXPECT_EQ(regex_cost("(" + times(".?", 8) + ")?").run_items, 8);
  EXPECT_EQ(regex_cost(times("(.?.?)?", 8)).run_items, 16);
  EXPECT_EQ(regex_cost("(a?b?|c)" + times("d?", 6)).run_items, 8);
  // A star over a run: measured 4 to 6 times the run.
  EXPECT_GT(regex_cost("(" + times(".?", 8) + ")*").run_units, 4 * run8);
  // `(x?){n}` loops over one copy: (.?){64} and ((.?){100}){100} cost little.
  EXPECT_LT(regex_cost("(.?){64}").units, 50);
  EXPECT_LT(regex_cost("((.?){100}){100}").units, 50);
  EXPECT_LT(regex_cost("(.?.?){1000}").units, 100);
  // ... but a run written out inside a repeat is still a run.
  EXPECT_GE(regex_cost("(" + times(".?", 64) + "){3}").run_units, regex_cost(times(".?", 64)).run_units);
  EXPECT_GE(regex_cost("(a" + times(".?", 64) + "b){0,5}").run_units,
            regex_cost(times(".?", 64)).run_units);
  // A counted repeat of an optional group straight after an optional item
  // costs what a run of its copies costs.
  EXPECT_GT(regex_cost(".?.?.?.?(.?){0,32}").run_units, 5000);
  EXPECT_GT(regex_cost(".?.?(.?.?){0,32}").run_units, 2500);
  EXPECT_GT(regex_cost(".?.?.?.?(.?.?.?.?){0,128}").run_units, 20000);
  EXPECT_GT(regex_cost(".?(.?){0,32}x").run_units, 20000);
  EXPECT_GT(regex_cost(".?.?.?.?((.?){0,32}x?)").run_units, 5000) << "through a group";
  EXPECT_GT(ebnf_cost("root ::= [^\"]? [^\"]? [^\"]? [^\"]? a{0,32}\na ::= [^\"]? [^\"]?").run_units, 5000)
      << "through a rule";
  EXPECT_LT(regex_cost("(.?.?.?.?){0,32}").units, 250);
  EXPECT_LT(regex_cost("(.?.?){0,32}.?.?.?.?").units, 250);
  EXPECT_LT(regex_cost("a?a?a?a?(.?.?.?.?){0,32}").units, 500);
  EXPECT_LT(regex_cost(".?.?.?.?x(.?.?){0,32}").units, 500);
  EXPECT_LT(regex_cost(times("(.?){8}", 16)).units, 2000) << "a counted repeat of an optional item is no run";
  // A counted repeat grows in a straight line and stops growing at 256 copies.
  const double r64 = regex_cost(".{0,64}").units, r128 = regex_cost(".{0,128}").units;
  EXPECT_NEAR(r128 / r64, 2.0, 0.05);
  EXPECT_NEAR(regex_cost(".{0,256}").units, regex_cost(".{0,100000}").units, 1e-6);
  EXPECT_LT(regex_cost(".{0,64}").run_units, 10) << "its copies are nested: not a run";
  EXPECT_GT(regex_cost(".{100,200}").units, regex_cost(".{0,100}").units);
  // Required classes cost by their weight; literals cost almost nothing.
  EXPECT_GT(regex_cost(".{128}").units, 1000);
  EXPECT_LT(regex_cost("[0-9a-f]{64}").units, 250);
  EXPECT_LT(regex_cost("a{1024}").units, 10);
  EXPECT_LT(regex_cost("((((a{9}){9}){9}){9}){4}").units, 10);
  // A bounded field or line: a counted repeat of a wide class, then one
  // character outside it. It costs the same at any count, and far more when
  // nothing or a character of the class follows.
  EXPECT_LT(regex_cost("^[^\\n]{0,120}\\n$").units, 100);
  EXPECT_LT(regex_cost("^([^,\\n]{0,100},){20}[^\\n]{0,100}\\n$").units, 250);
  EXPECT_LT(ebnf_cost("root ::= line{1,10}\nline ::= [0-9]+ \". \" [^\\n]{1,200} \"\\n\"").units, 100);
  EXPECT_GT(regex_cost("^[^\\n]{0,120}$").units, 1000);
  EXPECT_GT(regex_cost("^[^,]{0,120}x$").units, 1000);      // `x` is in the class
  EXPECT_GT(regex_cost("^[^,]{0,120}[,;]$").units, 1000);   // a class follows
  EXPECT_GT(regex_cost("^[a-z]{0,120}-$").units, 200);      // an ASCII class
  EXPECT_GT(schema_pattern_cost("^[^,]{0,120},$").units, 1000); // a schema's pattern
  // A schema's pattern: a repeat above 128 copies is cheap there (^.{0,256}$
  // and ^.{0,500}$), one up to 128 is not.
  EXPECT_LT(schema_pattern_cost("^.{0,500}$").units, 250);
  EXPECT_NEAR(schema_pattern_cost("^.{0,64}$").units, r64, 1e-6);
  EXPECT_NEAR(schema_pattern_cost(times(".?", 32)).run_units, regex_cost(times(".?", 32)).run_units, 1e-6);
}

TEST(GrammarCost, TheRegexReaderFollowsXGrammarsDialect) {
  // Escapes, classes, groups and lazy quantifiers XGrammar accepts.
  for (const char *ok : {"\\d{2}\\s\\w+[^\\x00-\\x1f]*(?:a|b)?", "(?<year>\\d{4})-\\d\\d", "a+?b*?c??d{2,3}?",
                         "[\\]\\-a]+", "\\u00e9+[\\u03b1-\\u03c9]\\x41\\u{1F600}", "^$", "a||b", "(|a)", "x{3,}",
                         "\\cA\\.\\$\\{\\}", "é+[α-ω]"})
    EXPECT_TRUE(regex_cost(ok).readable) << ok;
  // What XGrammar rejects reads as "not readable": XGrammar reports the error.
  for (const char *bad : {"(unclosed", "a)", "[abc", "*a", "a{x}", "(?<=a)b", "(?x)a", "(?=a", "(?P=n)", "a\\"})
    EXPECT_FALSE(regex_cost(bad).readable) << bad;
  // A quantifier binds the last character of a literal, and a class escape
  // inside a class is the class.
  EXPECT_EQ(regex_cost("abc?abc?abc?").run_items, 1);
  EXPECT_EQ(regex_cost("abc?d?e?").run_items, 3);
  EXPECT_EQ(regex_cost("[\\d\\s]?[\\w.]?").run_items, 2);
  // 100,000 nested groups: read with a heap stack, no recursion.
  const std::string deep = times("(", 100000) + "a?" + times(")", 100000);
  EXPECT_TRUE(regex_cost(deep).readable);
  EXPECT_FALSE(regex_cost(times("(", 100000)).readable);
}

// A schema's `pattern` and the EBNF macro `Regex("...")` go through another
// XGrammar parser than `structured_outputs.regex` (ParseRegexToIR,
// fsm_builder.cc), and that one accepts a leading `(?i)`, a lookahead it then
// ignores, `(?P<name>...)` and the macro's `flags`. Each form costs what the
// pattern costs without it.
TEST(GrammarCost, AFormOnlyTheSchemaAndMacroParserAcceptsIsReadAndCosted) {
  for (int n : {16, 24, 32}) {
    const std::string run = times(".?", n);
    const GrammarCost plain = schema_pattern_cost("^" + run + "a$");
    ASSERT_TRUE(plain.readable);
    ASSERT_GT(plain.run_units, kDefaultMaxRunCost) << n;
    for (const std::string &pattern :
         {"^(?=a)" + run + "a$", "^(?!b)" + run + "a$", "(?i)^" + run + "a$", "^(?P<n>" + run + ")a$",
          "^(?<n>" + run + ")a$", "^(?=[)(]\\)x)" + run + "a$", "^" + run + "(?=a)a$"}) {
      const GrammarCost c = schema_pattern_cost(pattern);
      EXPECT_TRUE(c.readable) << pattern;
      EXPECT_NEAR(c.run_units, plain.run_units, plain.run_units * 1e-9) << pattern;
      EXPECT_EQ(c.run_items, n) << pattern;
    }
    const GrammarCost in_rule = ebnf_cost("root ::= Regex(\"" + run + "a\")");
    ASSERT_TRUE(in_rule.readable);
    ASSERT_GT(in_rule.run_units, kDefaultMaxRunCost);
    for (const std::string &grammar :
         {"root ::= Regex(\"(?i)" + run + "a\")", "root ::= Regex(\"(?=a)" + run + "a\")",
          "root ::= Regex(\"" + run + "a\", flags=\"i\")", "root ::= Regex(\"(?P<n>" + run + ")a\")"}) {
      const GrammarCost c = ebnf_cost(grammar);
      EXPECT_TRUE(c.readable) << grammar;
      EXPECT_NEAR(c.run_units, in_rule.run_units, in_rule.run_units * 1e-9) << grammar;
    }
  }
  // A lookahead is an item that matches nothing: a quantifier after it binds
  // it, as in XGrammar, and what stands inside it is not counted.
  EXPECT_TRUE(schema_pattern_cost("^(?=a)*b$").readable);
  EXPECT_EQ(schema_pattern_cost("^(?=" + times(".?", 64) + ")ab$").run_items, 0);
  // Without regard to case a letter is two characters: `(?i)[a-f]?` weighs as
  // `[a-fA-F]?`: the two measured the same, and `[a-f]?` less.
  const double folded = schema_pattern_cost("(?i)^" + times("[a-f]?", 32) + "x$").run_units;
  EXPECT_NEAR(folded, schema_pattern_cost("^" + times("[a-fA-F]?", 32) + "x$").run_units, folded * 1e-9);
  EXPECT_GT(folded, schema_pattern_cost("^" + times("[a-f]?", 32) + "x$").run_units);
  EXPECT_NEAR(ebnf_cost("root ::= Regex(\"" + times("[a-f]?", 32) + "x\", flags=\"i\")").run_units, folded,
              folded * 1e-9);
  // `(?i)` is a flag only where the text starts; elsewhere XGrammar refuses it.
  EXPECT_FALSE(schema_pattern_cost("a(?i)b").readable);
}

TEST(GrammarCost, AnEbnfGrammarIsCostedThroughItsRules) {
  // Inline, as the finding was reported.
  const GrammarCost inline_run = ebnf_cost("root ::= " + times("[^\\n]? ", 64));
  EXPECT_TRUE(inline_run.readable);
  EXPECT_EQ(inline_run.run_items, 64);
  EXPECT_NEAR(inline_run.run_units, regex_cost(times("[^\\n]?", 64)).run_units, 1e-6);
  // Through rules: a rule that may be empty is an item, and a rule made of
  // such rules brings all of them.
  EXPECT_EQ(ebnf_cost("root ::= " + times("a ", 64) + "\na ::= [^\\n]?").run_items, 64);
  EXPECT_EQ(ebnf_cost("root ::= " + times("a ", 64) + "\na ::= [^\\n] | \"\"").run_items, 64);
  EXPECT_EQ(ebnf_cost("root ::= a a a a\na ::= b b b b\nb ::= c c c c\nc ::= [^\\n]?").run_items, 64);
  EXPECT_EQ(ebnf_cost("c ::= [^\\n]?\nb ::= c c c c\na ::= b b b b\nroot ::= a a a a").run_items, 64)
      << "the order of the rules does not matter";
  EXPECT_EQ(ebnf_cost("root ::= " + times("item? ", 32) + "\nitem ::= [a-z]+").run_items, 32);
  EXPECT_EQ(ebnf_cost("root ::= (\"a\" | \"\") (\"b\")? [c]* d{0,1} \"e\"\nd ::= \"d\"").run_items, 4);
  // Comments, rule attributes, lookahead and macros are read.
  const GrammarCost full = ebnf_cost(
      "# a comment with ::= in it\n"
      "root ::= ws item (\",\" ws item)* ws (= \"\\n\")  # trailing comment\n"
      "item[max_tokens=4] ::= Regex(\"[a-z]{1,8}\") | TagDispatch((\"<a>\", x), stop_eos=true)\n"
      "x ::= [0-9]+\n"
      "ws ::= [ \\t\\n]*\n");
  EXPECT_TRUE(full.readable);
  EXPECT_LT(full.run_units, 100);
  // A pattern inside the Regex macro is costed as a regex.
  EXPECT_EQ(ebnf_cost("root ::= Regex(\"" + times(".?", 64) + "\")").run_items, 64);
  // Recursion settles: the usual list and nesting idioms are cheap.
  EXPECT_LT(ebnf_cost("root ::= \"a\" | \"b\" root").units, 10);
  EXPECT_LT(ebnf_cost("root ::= item root | \"\"\nitem ::= [a-z]").run_units, 10);
  EXPECT_LT(ebnf_cost("root ::= a\na ::= b?\nb ::= a? \"x\"").run_units, 1e6);
  // 5,000 rules that each name the next: no recursion, and it ends.
  std::string chain = "root ::= r0\n";
  for (int i = 0; i < 5000; ++i)
    chain += "r" + std::to_string(i) + " ::= r" + std::to_string(i + 1) + "\n";
  chain += "r5000 ::= \"x\"\n";
  EXPECT_TRUE(ebnf_cost(chain).readable);
  // Not a grammar: XGrammar will say why.
  // A name no rule defines, and a macro name with no `(` after it, are XGrammar's
  // parser errors too: never an item that costs nothing.
  for (const char *bad : {"", "no rules here", "root ::= (\"a\"", "root ::= \"a\"\nroot ::= \"b\"",
                          "root ::= \"unclosed", "root ::= ?", "root ::= missing_rule", "root ::= \"a\" Regex \"b\"",
                          "root ::= Regex(= \"a\")", "root ::= Token\n"})
    EXPECT_FALSE(ebnf_cost(bad).readable) << bad;
}

// The EBNF reader's two passes must find the same rules. On each text below
// they once did not, and pass 2 read past the end of the rule index.
TEST(GrammarCost, BothPassesOfTheEbnfReaderFindTheSameRules) {
  // A comment inside a macro's arguments runs to the line end in pass 1. Pass 2
  // skipped the arguments to the first `)` and then found rule `b`.
  EXPECT_FALSE(ebnf_cost("root ::= Regex(#) b ::= \"x\"").readable);
  EXPECT_FALSE(ebnf_cost("c ::= Token(#) b ::= \"x\"").readable);
  // A character class inside the arguments hid rule `c` from pass 1; pass 2
  // closed the arguments at the `)` inside the class. Both now read the class.
  // Pass 1 read the attribute block as a character class that ended at the `]`
  // inside the string, and so missed rule `b`. For these two only "no crash" is
  // asserted: XGrammar refuses both.
  (void)ebnf_cost("root ::= Token([) c ::= \"x\" ])");
  (void)ebnf_cost("root[capture=\"]\"] ::= \"x\" b ::= \"y\" [\"]");
  // A comment in the arguments that ends before the `)`: XGrammar compiles it,
  // and so does this server.
  auto svc = fixture_service(GrammarCompilerOptions::derive(4));
  for (const std::string &ok : {std::string("root ::= Regex(\"a\" # note) b ::= \"x\"\n)"),
                                std::string("root ::= TagDispatch((\"<a>\", b) # call b\n)\nb ::= \"x\"")}) {
    const GrammarCost c = ebnf_cost(ok);
    EXPECT_TRUE(c.readable) << ok;
    EXPECT_NO_THROW(EXPECT_NE(svc->compile(spec_of(GrammarSpec::Kind::kEbnf, ok)), nullptr)) << ok;
  }
  // The texts XGrammar refuses get its own error, through the service.
  for (const char *wrong : {"root ::= Regex(#) b ::= \"x\"", "c ::= Token(#) b ::= \"x\"",
                            "root ::= Token([) c ::= \"x\" ])", "root[capture=\"]\"] ::= \"x\" b ::= \"y\" [\"]"}) {
    try {
      svc->compile(spec_of(GrammarSpec::Kind::kEbnf, wrong));
      ADD_FAILURE() << "compiled: " << wrong;
    } catch (const GrammarCompileError &e) {
      EXPECT_EQ(std::string(e.what()).find("the structured-output constraint did not compile: "), 0u) << e.what();
    }
  }
}

// XGrammar's parser lets line ends and comments stand between a rule's name
// and its `::=`, and inside `{m,n}`. The estimate reads them too, or it would
// answer 400 to grammars that compile.
TEST(GrammarCost, AnEbnfRuleMaySpanLines) {
  auto svc = fixture_service(GrammarCompilerOptions::derive(4));
  for (const std::string &g : {std::string("root\n  ::= \"yes\" | \"no\"\n"), std::string("root # the a: answer\n::= \"a\""),
                               std::string("root ::= a\na # c\n::= \"x\""), std::string("root ::= \"a\"{1,\n3}"),
                               std::string("root ::= \"a\"{1 # c\n,3}"), std::string("root ::= \"a\"{ 1 , 3 }")}) {
    const GrammarCost c = ebnf_cost(g);
    EXPECT_TRUE(c.readable) << g;
    EXPECT_NO_THROW(EXPECT_NE(svc->compile(spec_of(GrammarSpec::Kind::kEbnf, g)), nullptr)) << g;
  }
  // The body starts after the `::=`, not after the first `:` (here the one in
  // the comment), and a costly body behind such a comment is still costed.
  const GrammarCost run = ebnf_cost("root # the a: answer\n::= " + times("[^\\n]? ", 32));
  EXPECT_TRUE(run.readable);
  EXPECT_EQ(run.run_items, 32);
  EXPECT_NEAR(run.run_units, ebnf_cost("root ::= " + times("[^\\n]? ", 32)).run_units, 1e-9);
  const GrammarCost split = ebnf_cost("root ::= [^\\n]{0,\n4} " + times("[^\\n]? ", 8));
  EXPECT_TRUE(split.readable);
  EXPECT_NEAR(split.units, ebnf_cost("root ::= [^\\n]{0,4} " + times("[^\\n]? ", 8)).units, 1e-9);
  // The regex reader is unchanged: there a line end inside `{m,n}` is not read.
  EXPECT_FALSE(regex_cost("a{1,\n3}").readable);

  // A carriage return ends a comment, as a line feed does. A line end or a
  // comment may stand between a macro's name and its `(`.
  for (const std::string &g :
       {std::string("root ::= \"a\" # c\r\"b\""), std::string("root ::= Regex\n(\"a.?b\")"),
        std::string("root ::= Regex # c\n(\"a.?b\")"), std::string("root ::= Regex# c \"\n(\"a.?5a\", flags=\"i\")"),
        std::string("root ::= Regex(# c\r\"a.?b\")")}) {
    const GrammarCost c = ebnf_cost(g);
    EXPECT_TRUE(c.readable) << g;
    EXPECT_NO_THROW(EXPECT_NE(svc->compile(spec_of(GrammarSpec::Kind::kEbnf, g)), nullptr)) << g;
  }
  // So what follows the carriage return is costed, as after a line feed.
  const std::string tail = times("[a-z]? ", 32) + "\"y\"";
  EXPECT_NEAR(ebnf_cost("root ::= \"x\" # c\r" + tail).run_units, ebnf_cost("root ::= \"x\" # c\n" + tail).run_units,
              1e-9);
  EXPECT_GT(ebnf_cost("root ::= \"x\" # c\r" + tail).run_units, 100);
  // And the macro after a line end is costed as the macro after a space.
  const std::string dots = "(\"" + times(".?", 24) + "x\")";
  EXPECT_NEAR(ebnf_cost("root ::= Regex\n" + dots).units, ebnf_cost("root ::= Regex " + dots).units, 1e-9);
  EXPECT_NEAR(ebnf_cost("root ::= Regex # c\n" + dots).units, ebnf_cost("root ::= Regex " + dots).units, 1e-9);
  EXPECT_GT(ebnf_cost("root ::= Regex\n" + dots).run_units, 100);
}

TEST(GrammarCost, EveryPatternOfASchemaIsCounted) {
  const std::string slow = times(".?", 64);
  const double one = schema_pattern_cost(slow).run_units;
  EXPECT_NEAR(schema_patterns_cost("{\"type\":\"string\",\"pattern\":\"" + slow + "\"}").run_units, one,
              1e-6);
  // Three different patterns, deep in the schema, one of them a
  // patternProperties key: all summed.
  const std::string slow_b = "b" + slow, slow_c = "c" + slow;
  const std::string nested =
      "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"array\",\"items\":{\"anyOf\":[{\"type\":"
      "\"string\",\"pattern\":\"" + slow + "\"},{\"type\":\"integer\"}]}},\"b\":{\"$ref\":\"#/$defs/s\"}},"
      "\"$defs\":{\"s\":{\"type\":\"string\",\"pattern\":\"" + slow_b + "\"}},"
      "\"patternProperties\":{\"" + slow_c + "\":{\"type\":\"integer\"}}}";
  EXPECT_NEAR(schema_patterns_cost(nested).run_units,
              one + schema_pattern_cost(slow_b).run_units + schema_pattern_cost(slow_c).run_units, 1e-6);
  // With a stop limit the reading ends at the first pattern that passes it: the
  // sum is then above the limit and below the whole.
  for (const bool run_limit : {true, false}) {
    const GrammarCost stopped = run_limit ? schema_patterns_cost(nested, nullptr, 0, kDefaultMaxRunCost, 0)
                                          : schema_patterns_cost(nested, nullptr, 0, 0, kDefaultMaxRunCost);
    EXPECT_GT(stopped.run_units, kDefaultMaxRunCost);
    EXPECT_LT(stopped.run_units, schema_patterns_cost(nested).run_units * 0.75) << "one pattern of three";
  }
  // Data is not schema: a value under enum, const, default or examples.
  for (const char *key : {"enum", "const", "default", "examples"})
    EXPECT_EQ(schema_patterns_cost(std::string("{\"type\":\"object\",\"") + key +
                                   "\":[{\"pattern\":\"" + slow + "\"}]}")
                  .units,
              0)
        << key;
  // A property NAMED pattern is not a pattern.
  EXPECT_EQ(schema_patterns_cost("{\"type\":\"object\",\"properties\":{\"pattern\":{\"type\":\"string\"}}}")
                .units,
            0);
  EXPECT_EQ(grammar_spec_cost(spec_of(GrammarSpec::Kind::kJsonObject, "")).units, 0);
  EXPECT_EQ(grammar_spec_cost(spec_of(GrammarSpec::Kind::kChoice, "[\"a\",\"b\"]")).units, 0);
}

// The walker skips `default`, `enum`, `const` and `examples` only where they
// are keywords. A property or a `$defs` entry with one of those NAMES is a
// schema, and its pattern is charged.
TEST(GrammarCost, APropertyNamedLikeADataKeywordIsStillASchema) {
  const std::string slow = times(".?", 32);
  const double one = schema_pattern_cost(slow).run_units;
  ASSERT_GT(one, 2000);
  const std::string sub = "{\"type\":\"string\",\"pattern\":\"" + slow + "\"}";
  for (const char *name : {"default", "enum", "const", "examples"}) {
    const std::string n = std::string("\"") + name + "\"";
    for (const char *map : {"properties", "$defs", "definitions", "patternProperties", "dependentSchemas"})
      EXPECT_NEAR(schema_patterns_cost("{\"type\":\"object\",\"" + std::string(map) + "\":{" + n + ":" + sub + "}}")
                      .run_units,
                  one, 1e-6)
          << map << " / " << name;
    // Two levels down, and as the name of a property of a property.
    EXPECT_NEAR(schema_patterns_cost("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"object\","
                                     "\"properties\":{" + n + ":" + sub + "}}}}")
                    .run_units,
                one, 1e-6)
        << name;
    // Where it IS the keyword, its value is still data.
    EXPECT_EQ(schema_patterns_cost("{\"type\":\"object\",\"properties\":{\"a\":{" + n + ":[" + sub + "]}}}").units,
              0)
        << name;
  }
  // A property and a `$defs` entry named like a keyword, each with a costly pattern.
  EXPECT_GT(schema_patterns_cost("{\"type\":\"object\",\"properties\":{\"default\":{\"type\":\"string\","
                                 "\"pattern\":\"^" + slow + "$\"}},\"required\":[\"default\"]}")
                .run_units,
            2000);
  EXPECT_GT(schema_patterns_cost("{\"$defs\":{\"const\":{\"type\":\"string\",\"pattern\":\"^" + times(".?", 24) +
                                 "a$\"}},\"type\":\"object\",\"properties\":{\"v\":{\"$ref\":\"#/$defs/const\"}}}")
                .run_units,
            2000);
  // A `$ref` into data makes that data a schema: XGrammar follows the pointer.
  EXPECT_NEAR(schema_patterns_cost("{\"default\":" + sub + ",\"$ref\":\"#/default\"}").run_units, one, 1e-6);
  EXPECT_NEAR(schema_patterns_cost("{\"type\":\"object\",\"properties\":{\"v\":{\"$ref\":\"#/examples/0\"}},"
                                   "\"examples\":[" + sub + "]}")
                  .run_units,
              one, 1e-6);
}

// XGrammar compiles one pattern text once, so a pattern that 200 properties
// carry is charged once.
TEST(GrammarCost, TheSamePatternIsChargedOnce) {
  auto schema_with = [](int n, bool distinct) {
    std::string props;
    for (int i = 0; i < n; ++i)
      props += std::string(i ? "," : "") + "\"field_" + std::to_string(i) +
               "\":{\"type\":\"string\",\"pattern\":\"^[a-z0-9_-]{1," + std::to_string(distinct ? 32 + i : 32) +
               "}$\"}";
    return "{\"type\":\"object\",\"properties\":{" + props + "}}";
  };
  const double one = schema_pattern_cost("^[a-z0-9_-]{1,32}$").units;
  EXPECT_NEAR(schema_patterns_cost(schema_with(1, false)).units, one, 1e-6);
  EXPECT_NEAR(schema_patterns_cost(schema_with(200, false)).units, one, 1e-6);
  EXPECT_LT(schema_patterns_cost(schema_with(200, false)).units, kLongLaneCost);
  // Different patterns still add up.
  EXPECT_GT(schema_patterns_cost(schema_with(20, true)).units, 20 * one);
  // The same text as a pattern and as a patternProperties key: once.
  EXPECT_NEAR(schema_patterns_cost("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\",\"pattern\":"
                                   "\"^[a-z0-9_-]{1,32}$\"}},\"patternProperties\":{\"^[a-z0-9_-]{1,32}$\":{}}}")
                  .units,
              one, 1e-6);
}

// `x{0,n}` of a group whose copies can end in more than one place, after an
// optional item and before required text, is charged by its copies.
TEST(GrammarCost, ARepeatWhoseCopiesCanEndInSeveralPlacesIsCharged) {
  auto run = [](const std::string &r) { return regex_cost(r).run_units; };
  // All refused.
  for (const char *slow : {".?(.+.?){0,32}x", "\\s?(\\S+\\s?){0,64}x", "\\s?(\\S+\\s?){0,32}x", ".?(.+.?){0,16}x",
                           ".?(.+){0,16}x", "\\s?(\\S+){0,16}x", "\\s?\\s?(\\S+\\s?){0,16}x",
                           "\\s?((\\S+\\s?){0,4}){0,4}x", "\\s?(\\S+,?){0,16}x", "\\s*(\\S+\\s?){0,16}x"})
    EXPECT_GT(run(slow), kDefaultMaxRunCost) << slow;
  // It grows with the count, and stops growing at 64 copies as the compile does.
  EXPECT_NEAR(run("\\s?(\\S+\\s?){0,32}x") / run("\\s?(\\S+\\s?){0,16}x"), 2.0, 0.1);
  EXPECT_NEAR(run("\\s?(\\S+\\s?){0,128}x"), run("\\s?(\\S+\\s?){0,64}x"), 1.0);
  // The long lane, not refused.
  for (const char *longish : {" ?(\\w+ ?){0,8}x", "\\s?(\\S+\\s?){0,8}x", "\\s?(\\S+\\s?){1,8}x",
                              "\\s?(\\S+\\s?){16}x", "\\s?(\\S+\\s?)+x", "\\s?(\\S+\\s?)*x", ".?([a-z]+){0,16}x",
                              "\\s?([a-z]+\\s?){0,16}x", "^\\s*(\\w+\\s*){0,8}\\.$"}) {
    EXPECT_GE(regex_cost(longish).units, kLongLaneCost) << longish;
    EXPECT_LT(run(longish), kDefaultMaxRunCost) << longish;
  }
  EXPECT_GE(schema_pattern_cost("^\\s?(\\S+\\s?){0,16}x$").run_units, kDefaultMaxRunCost) << "as a pattern";
  EXPECT_GE(ebnf_cost("root ::= [ \\t]? (word [ \\t]?){0,16} \"x\"\nword ::= [a-z]+").units, kLongLaneCost)
      << "through a rule";
  // The same repeats without one of the three parts are fast and stay in
  // the short lane: no optional item before it,
  // required text before it, nothing after it, or copies that end in one place.
  for (const char *fast : {"(\\S+\\s?){0,32}x", "(.+){0,16}x", "(\\w+ ?){0,32}x", "x(\\S+\\s?){0,16}x",
                           "\\s?(\\S+\\s?){0,16}", ".?(.+.?){0,16}", "\\s?(\\S+\\s){0,32}x",
                           "\\s?(\\S{4}\\s?){0,16}x", "\\s?(\\S\\s?){0,32}x", "[a-z]?([a-z]+-){0,32}x",
                           "-?([0-9]{3}){0,32}x", " ?(\\w+ ){0,16}x", "(\\S+\\s?){0,16}\\s?x",
                           "^-?[0-9]+(\\.[0-9]+)?$", "^[a-z]+(-[a-z]+){0,8}$", "^(\\w+\\s?){1,32}$"})
    EXPECT_LT(regex_cost(fast).units, kLongLaneCost) << fast;
  // The refusal says what to change.
  const GrammarCost c = regex_cost(".?(.+.?){0,32}x");
  EXPECT_GT(c.repeat_units, c.run_units / 2);
  EXPECT_EQ(c.repeat_copies, 32);
  const std::string why = describe_cost_refusal("the regular expression", c, kDefaultMaxRunCost, kDefaultMaxCompileCost);
  EXPECT_NE(why.find("repeats up to 32 times"), std::string::npos) << why;
  EXPECT_NE(why.find("can end in more than one place"), std::string::npos) << why;
}

// Rows of 10 to 20 optional items next to blanks are served. Nearly every token that starts with a space goes on with a letter, so
// it stops at its second byte unless the row can take that letter. (The served
// shapes are the `opt-row-` rows of the corpus.)
TEST(GrammarCost, ABlankIsChargedForWhatCanFollowIt) {
  auto run = [](const std::string &unit, int n, const char *after) {
    return regex_cost(times(unit, n) + after).run_units;
  };
  // Before a `-`: nothing but another blank or the `-` can follow the space.
  EXPECT_LT(run("\\s?", 32, "-"), run("\\s?(s[a-z]+)?", 32, "-") / 10);
  // A longer fixed text lets fewer tokens through.
  EXPECT_LT(run("\\s?(string [a-z]+)?", 32, "-"), run("\\s?(s[a-z]+)?", 32, "-") / 2);
  // Any letter can follow, or what follows is not known: the full weight.
  EXPECT_NEAR(run(" ?", 16, "") / run("a?", 16, ""), 21.0, 0.01);
  EXPECT_GT(run("\\s?[a-z]?", 16, "-"), 9000);
  // The slow neighbours stay refused.
  EXPECT_GT(run("\\s?(s[a-z]+)?", 32, "-"), kDefaultMaxRunCost);
  EXPECT_GT(run(" *", 32, "-"), kDefaultMaxRunCost) << "a rule that names itself, not a loop on one state";
  EXPECT_GT(run("(\\s*|(s[a-z]+)?)", 32, "-"), kDefaultMaxRunCost) << "two ways through one item";
  EXPECT_GT(run("(\\s+)?(st )*", 28, "-"), kDefaultMaxRunCost);
  EXPECT_GT(regex_cost("(" + times(" ?,?", 32) + ")?-").run_units, kDefaultMaxRunCost)
      << "a blank can end the group, and what follows the group is checked token by token";
  // A group that ends in some repeat is not a loop over blanks.
  EXPECT_LT(regex_cost("(" + times("\\s?(ab[a-z]+)?", 9) + ")?-").run_units, 1500);
  // The same through an EBNF rule: ten optional fields apart by `ws`.
  EXPECT_LT(ebnf_cost("root ::= \"{\" " + times("ws (\"f\" ws \",\"?)? ", 10) + "ws \"}\"\nws ::= [ \\t\\n]*").run_units, 400);
}

// A schema's `pattern` is one automaton. A repeat that an optional group ends
// with is compiled there against every item after it.
TEST(GrammarCost, ARepeatAtTheEndOfAnOptionalGroupIsChargedInAPattern) {
  auto pattern = [](const std::string &unit, int n) { return schema_pattern_cost("^" + times(unit, n) + "$").run_units; };
  EXPECT_GT(pattern("(st: .+)?", 30), kDefaultMaxRunCost);
  EXPECT_GT(pattern(" ?(st: .+)?", 16), kDefaultMaxRunCost);
  EXPECT_LT(regex_cost("^" + times("(st: .+)?", 30) + "$").run_units, 250);
  EXPECT_GT(ebnf_cost("root ::= Regex(\"" + times("(st: .+)?", 30) + "\")").run_units, kDefaultMaxRunCost);
  // Not when text ends the group, nor for digits.
  EXPECT_LT(pattern("(st: .+\\n)?", 30), 250);
  EXPECT_LT(pattern("(st: \\d+)?", 30), 250);
  // Nor much for blanks or capitals, which few tokens repeat; fifteen `\s*,?`
  // in a row stay served.
  EXPECT_LT(pattern("(st: \\s+)?", 30), 250);
  EXPECT_LT(pattern("(st: [A-Z]+)?", 30), 500);
  EXPECT_LT(pattern("\\s*,?", 15), kDefaultMaxRunCost);
  EXPECT_GT(pattern("(st:[A-Z0-9]{1,20})?", 30), kDefaultMaxRunCost) << "counted copies cost";
  // One optional item after a bounded line is free: a title with an optional full stop.
  EXPECT_LT(schema_pattern_cost("^.{1,128}(\\.|!|\\?)?$").run_units, 10);
  // The refusal says what to change.
  const std::string why = describe_cost_refusal("a `pattern`", schema_pattern_cost("^" + times("(st: .+)?", 30) + "$"),
                                                kDefaultMaxRunCost, kDefaultMaxCompileCost);
  EXPECT_NE(why.find("End each item with a required character"), std::string::npos) << why;
}

// At the end of a rule XGrammar does not know what follows, and an item that ends
// in a blank leaves about every token that starts with one to be checked. So a
// row pays for what its items end with.
TEST(GrammarCost, WhatAnItemEndsWithIsChargedAtTheEndOfARule) {
  auto run = [](const std::string &unit, int n, const char *after = "") {
    return regex_cost(times(unit, n) + after).run_units;
  };
  struct Row { const char *unit; int n; };
  const std::vector<Row> slow = {
      {"( a )?", 128},           {"( , )?", 128},        {"(   \\s*)?", 115},
      {"(  )?", 85},             {"(a )?", 77},          {"(  .+\\n\\s*)?", 85},
      {"((\\s*,)?,\\s*)?", 70}, {"(\\s*,\\s*)?", 77}, {"(, [^\\s]{1,3})?", 77}};
  for (const Row &r : slow)
    EXPECT_GT(run(r.unit, r.n), kDefaultMaxRunCost) << r.n << " times " << r.unit;
  EXPECT_GE(regex_cost(times("(   \\s*)?", 40)).units, kLongLaneCost) << "the long lane, not the short one";
  EXPECT_GT(ebnf_cost("root ::= " + times("(\" a \")? ", 128)).run_units, kDefaultMaxRunCost);
  // Not in a schema's `pattern` unless a character above ASCII is written in
  // it as itself, and little for an item that ends in text.
  EXPECT_LT(schema_pattern_cost("^" + times("( a )?", 40) + "$").run_units, 100);
  EXPECT_GT(schema_pattern_cost("^" + times("(\u00e9 )?", 85) + "$").run_units, kDefaultMaxRunCost);
  EXPECT_LT(run("(a,)?", 40), run("(a )?", 40) / 5);
  // Fields apart by `\s*` or `ws` are served.
  EXPECT_LT(run("\\s*(name:\\s*[^\\n]+\\n)?", 30), kDefaultMaxRunCost);
  EXPECT_LT(ebnf_cost("root ::= \"{\" " + times("ws f? ", 30) + "ws \"}\"\nws ::= [ \\t\\n]*\n"
                      "f ::= \"f\" ws \":\" ws [0-9]+ ws \",\"?").run_units, kDefaultMaxRunCost);
}

// What a token that starts with a blank can go on with when text follows the row.
TEST(GrammarCost, ARowPaysForTheTokensThatGoOnBehindABlank) {
  auto run = [](const std::string &unit, int n, const char *after) {
    return regex_cost(times(unit, n) + after).run_units;
  };
  // The low byte of U+0961 to U+097A is `a` to `z`, and XGrammar's filter reads it so.
  EXPECT_GT(run(" ?[\\u0900-\\u097f]*", 28, "-"), kDefaultMaxRunCost);
  EXPECT_LT(run(" ?[\\u0180-\\u01ff]*", 16, "-"), kDefaultMaxRunCost / 2) << "no such low byte";
  EXPECT_GT(schema_pattern_cost("^" + times(" ?[\u0900-\u097f]*", 28) + "-$").run_units, kDefaultMaxRunCost)
      << "the characters themselves";
  // Tokens of up to 96 `-` or `/`.
  EXPECT_GT(run(" ?-*", 28, "x"), kDefaultMaxRunCost);
  EXPECT_GT(run("/*", 32, "a"), kDefaultMaxRunCost);
  // Tokens of up to 86 spaces, over blanks that must come.
  EXPECT_GT(run(" ( +)?", 64, "x"), kDefaultMaxRunCost);
  EXPECT_GT(run("(( +)? )?", 15, "x"), kDefaultMaxRunCost);
  EXPECT_GT(run("( ,? ( +)?)?", 30, "x"), kDefaultMaxRunCost);
  EXPECT_LT(run("a( +)?", 64, "x"), kLongLaneCost) << "each blank run follows a required `a`";
  // Words that may be left out are split over the row; `[a-z]*` in their place is not.
  EXPECT_GT(run("([a-z]+)?(, )?", 11, "-"), kDefaultMaxRunCost);
  EXPECT_LT(run("[a-z]*(, )?", 11, "-"), kDefaultMaxRunCost);
  EXPECT_LT(run("([a-z]+, )?", 11, "-"), kDefaultMaxRunCost) << "a word and its comma left out together";
  // In a `pattern` the class in front of the loops pays.
  auto pattern = [](const std::string &before, const std::string &unit, int n) {
    return schema_pattern_cost("^" + before + times(unit, n) + "$").run_units;
  };
  EXPECT_GT(pattern("", "(, .)?(, [a-z]+)?", 16), kDefaultMaxRunCost);
  EXPECT_LT(pattern("", "(, a)?(, [a-z]+)?", 16), kDefaultMaxRunCost);
  // A JSON string holds `"` only escaped. An item that needs one leads nowhere, and
  // a whole pattern that does compiles as a regex.
  EXPECT_LT(pattern("", "(\\s*\"a\": \\w+,?)?", 20), kLongLaneCost);
  EXPECT_GT(pattern("", "(\\s*a: \\w+,?)?", 20), kDefaultMaxRunCost);
  EXPECT_GT(pattern("\"", "(a )?", 40), kDefaultMaxRunCost);
  EXPECT_LT(pattern("/", "(a )?", 40), kDefaultMaxRunCost);
}

// Every reader is linear in its text: twice the text, about twice the time.
TEST(GrammarCost, TheReadersAreLinearInTheText) {
  auto ms = [](const std::function<void()> &f) {
    double best = 1e18;
    for (int i = 0; i < 3; ++i) { // the best of three: other work on the machine only adds
      const double t0 = thread_cpu_ms();
      f();
      best = std::min(best, thread_cpu_ms() - t0);
    }
    return best;
  };
  struct Shape { const char *name; bool ebnf; std::string unit; };
  const std::vector<Shape> shapes = {
      {"ebnf a[[]", true, "a[[]"},       {"ebnf a[ ", true, "a[ "},     {"ebnf a[\"x\" ", true, "a[\"x\" "},
      {"ebnf Regex(", true, "Regex( "},  {"regex (?<", false, "(?<"},   {"regex (?<a>x)?", false, "(?<a>x)?"},
      {"regex .?", false, ".?"},         {"regex (a*)*", false, "(a*)*"}, {"regex a{1,2}", false, "a{1,2}"},
      {"regex \\s?(\\S+\\s?){0,9}x", false, "\\s?(\\S+\\s?){0,9}x"},
  };
  for (const Shape &sh : shapes) {
    auto text = [&](size_t bytes) {
      return (sh.ebnf ? std::string("root ::= ") : std::string()) + times(sh.unit, static_cast<int>(bytes / sh.unit.size()));
    };
    const std::string small = text(160 << 10), large = text(320 << 10);
    auto cost = [&](const std::string &t) { sh.ebnf ? (void)ebnf_cost(t) : (void)regex_cost(t); };
    const double t_small = ms([&] { cost(small); }), t_large = ms([&] { cost(large); });
    // The bound on the ratio is loose (a quadratic reader gives 4) and has a
    // floor for texts read in well under a millisecond.
    EXPECT_LT(t_small, 1500.0) << sh.name;
    EXPECT_LT(t_large, std::max(3.2 * t_small, 20.0)) << sh.name << ": " << t_small << " ms, then " << t_large;
  }
}

// The estimate is a finite number from 0 up. Were it NaN or negative, every
// limit would admit the text.
TEST(GrammarCost, TheEstimateIsAFiniteNumberFromZeroUp) {
  auto svc = fixture_service(GrammarCompilerOptions::derive(4));
  auto nested_star = [](int levels) { return std::string(levels, '(') + "a" + times(")*", levels) + times(".?", 40); };
  auto nested_count = [](const std::string &tail) { return std::string(20, '(') + ".+" + times("){0,9}", 20) + tail; };
  struct Case { std::string name; std::string text; bool refused; };
  const std::vector<Case> cases = {
      {"star 460", nested_star(460), true},
      {"star 1000", nested_star(1000), true},
      {"counted, then 90 times .?", nested_count(times(".?", 90)), true},
      {"counted, then (c.+)?x", nested_count("(c.+)?x"), false},
  };
  for (const Case &c : cases) {
    for (const bool pattern : {false, true}) {
      const GrammarCost cost = pattern ? schema_pattern_cost(c.text) : regex_cost(c.text);
      const std::string where = c.name + (pattern ? " as a pattern" : " as a regex");
      EXPECT_TRUE(std::isfinite(cost.units) && cost.units >= 0) << where << ": " << cost.units;
      EXPECT_TRUE(std::isfinite(cost.run_units) && cost.run_units >= 0) << where << ": " << cost.run_units;
      if (!c.refused) continue;
      EXPECT_GT(cost.run_units, kDefaultMaxRunCost) << where;
      const GrammarSpec spec =
          pattern ? spec_of(GrammarSpec::Kind::kJsonSchema, "{\"type\":\"string\",\"pattern\":" + json_string(c.text) + "}")
                  : spec_of(GrammarSpec::Kind::kRegex, c.text);
      EXPECT_THROW(svc->compile_lane(spec), GrammarCompileError) << where;
    }
  }
}

// A class above ASCII weighs by the share of the vocabulary's tokens it can
// start, not by its share of code points.
TEST(GrammarCost, AClassAboveAsciiWeighsByTheTokensItCanStart) {
  const std::string cjk = "[\\u4e00-\\u9fff]?";
  EXPECT_GE(regex_cost(times(cjk, 36)).units, kLongLaneCost);
  EXPECT_GT(regex_cost(times(cjk, 64)).run_units, kDefaultMaxRunCost);
  EXPECT_LT(regex_cost(times(cjk, 16)).units, kLongLaneCost) << "16 of them stay in the short lane";
  // The built-in table: CJK starts 55 % of the tokens above ASCII, Latin-1 few.
  const VocabProfile builtin;
  EXPECT_NEAR(builtin.other_share(0x4E00, 0x9FFF), 0.55, 0.01);
  EXPECT_NEAR(builtin.other_share(0x80, 0x10FFFF), 1.0, 1e-9);
  EXPECT_LT(builtin.other_share(0xC0, 0xFF), 0.02);
  EXPECT_EQ(builtin.other_share('a', 'z'), 0);
  const double w_cjk = regex_cost(times(cjk, 16)).run_weight;
  EXPECT_NEAR(w_cjk, 6.7 * 0.55, 0.1);
  // Inside an EBNF Regex macro a character above ASCII weighs as it does in a
  // regex: the three spellings cost the same, above the run limit.
  const std::string cjk48 = times(cjk, 48) + "x";
  const GrammarCost escaped = ebnf_cost("root ::= Regex(\"" + replace_all(cjk48, "\\", "\\\\") + "\")");
  const GrammarCost one_backslash = ebnf_cost("root ::= Regex(\"" + cjk48 + "\")");
  const GrammarCost itself = ebnf_cost("root ::= Regex(\"" + times("[\xE4\xB8\x80-\xE9\xBF\xBF]?", 48) + "x\")");
  EXPECT_GT(escaped.run_units, kDefaultMaxRunCost);
  EXPECT_NEAR(one_backslash.units, escaped.units, 1e-9);
  EXPECT_NEAR(itself.units, escaped.units, 1e-9);
  EXPECT_NEAR(regex_cost(times("[\\u00c0-\\u00ff]?", 16)).run_weight, 1.0, 1e-9) << "measured below 1";
  EXPECT_NEAR(regex_cost(times(".?", 16)).run_weight, kWeightAnyChar, 1e-6) << "`.` is unchanged";
  // A vocabulary of its own: 300 tokens that start with a Greek letter, 100
  // with a CJK character, and ASCII ones. Greek then weighs three times CJK.
  std::vector<std::string> vocab;
  for (int i = 0; i < 300; ++i) vocab.push_back(std::string("\xCE") + static_cast<char>(0x91 + i % 24) + "x");
  for (int i = 0; i < 100; ++i) vocab.push_back(std::string("\xE4\xB8") + static_cast<char>(0x80 + i % 60));
  for (int i = 0; i < 1000; ++i) vocab.push_back("tok" + std::to_string(i));
  vocab.push_back("");                       // a blanked special token
  vocab.push_back(std::string("\xE4"));      // a token that ends inside a character: counted near U+4800
  const VocabProfile greek(vocab);
  EXPECT_NEAR(greek.other_share(0x370, 0x3FF), 300.0 / 401, 1e-9);
  EXPECT_NEAR(greek.other_share(0x4E00, 0x9FFF), 100.0 / 401, 1e-9);
  EXPECT_NEAR(greek.other_share(0x80, 0x10FFFF), 1.0, 1e-9);
  EXPECT_NEAR(regex_cost(times("[\\u0370-\\u03ff]?", 16), &greek).run_weight, 6.7 * 300 / 401, 1e-6);
  EXPECT_NEAR(regex_cost(times(cjk, 16), &greek).run_weight, 6.7 * 100 / 401, 1e-6);
  // Too few tokens above ASCII to say anything: the built-in table.
  const VocabProfile tiny(std::vector<std::string>{"a", "b", "\xCE\x91"});
  EXPECT_NEAR(tiny.other_share(0x4E00, 0x9FFF), builtin.other_share(0x4E00, 0x9FFF), 1e-12);
  // The service reads its tokenizer's vocabulary once, at start-up.
  EXPECT_NE(fixture_service()->describe().find("characters above ASCII are weighed by"), std::string::npos);
  // The space is almost all of `\s`.
  EXPECT_NEAR(regex_cost(times(" ?", 16)).run_weight, 21.0, 1e-9);
  EXPECT_NEAR(regex_cost(times("\\s?", 16)).run_weight, 23.0, 0.05) << "the six ASCII ones, and a trace for the blanks above ASCII";
  EXPECT_NEAR(regex_cost(times("[\\t\\n\\r]?", 16)).run_weight, 1.2, 1e-9);
}

// ---- The rule: no real pattern is refused ---------------------------------------

TEST(GrammarCostCorpus, NoRealisticPatternIsRefusedAndEachOneCompiles) {
  auto svc = fixture_service(GrammarCompilerOptions::derive(4));
  const auto rows = realistic_corpus();
  ASSERT_GE(rows.size(), 120u);
  double worst_run = 0, worst_total = 0, worst_row = 0;
  std::string worst_run_name, worst_total_name, worst_row_name;
  int compiled = 0;
  for (const CorpusRow &row : rows) {
    const GrammarCost cost = grammar_spec_cost(row.spec);
    EXPECT_TRUE(cost.readable) << row.name << ": the reader must follow every real pattern";
    if (row.name.rfind("opt-row-", 0) == 0) { // long rows of optional items, chosen for their cost
      if (cost.run_units > worst_row) worst_row = cost.run_units, worst_row_name = row.name;
    } else if (cost.run_units > worst_run) {
      worst_run = cost.run_units, worst_run_name = row.name;
    }
    if (cost.units > worst_total) worst_total = cost.units, worst_total_name = row.name;
    CompileLane lane = CompileLane::kShort;
    EXPECT_NO_THROW(lane = svc->compile_lane(row.spec)) << row.name << " was refused";
    // The short-lane ones are compiled for real, against the fixture
    // vocabulary: the corpus holds no pattern XGrammar itself rejects. (The
    // long-lane ones take seconds each; the bench compiles those.)
    if (lane == CompileLane::kShort) {
      EXPECT_NO_THROW(EXPECT_NE(svc->compile(row.spec), nullptr)) << row.name;
      ++compiled;
    }
  }
  EXPECT_GE(compiled, 100);
  // The margins the limits were chosen for (grammar_compiler.h).
  EXPECT_LT(worst_run * 20, kDefaultMaxRunCost)
      << worst_run_name << " has the costliest run of the corpus: " << worst_run;
  EXPECT_GT(worst_row, 0);
  EXPECT_LT(worst_row * 5, kDefaultMaxRunCost)
      << worst_row_name << " is the costliest of the long optional rows: " << worst_row;
  EXPECT_LT(worst_total * 2, kDefaultMaxCompileCost)
      << worst_total_name << " has the highest estimate of the corpus: " << worst_total;
  RecordProperty("worst_run", std::to_string(worst_run) + " " + worst_run_name);
  RecordProperty("worst_total", std::to_string(worst_total) + " " + worst_total_name);
}

// ---- The refusals ----------------------------------------------------------------

TEST(GrammarCostRefusal, TheKnownSlowInputsAreRefusedBeforeASlotIsTaken) {
  auto svc = fixture_service(GrammarCompilerOptions::derive(4));
  // 512 times `.?` as a regex and as a schema's pattern. Then runs of optional
  // items: 32 to 128 times `.?`, `[^\n]?` in a grammar, 64 times `[a-z]?`.
  const std::string dots512 = times(".?", 512);
  struct Case {
    const char *name;
    GrammarSpec spec;
    const char *names;
    const char *says = "items in a row that may each be empty";
  };
  const std::string dots32 = times(".?", 32);
  const std::vector<Case> cases = {
      // A property and a $defs entry named like a data keyword, and two repeats
      // whose copies can end in several places. (A class above ASCII is weighed
      // by this server's vocabulary, so its refusal is tested on the estimate:
      // GrammarCost.AClassAboveAsciiWeighsByTheTokensItCanStart.)
      {"schema, a property named default",
       spec_of(GrammarSpec::Kind::kJsonSchema,
               "{\"type\":\"object\",\"properties\":{\"default\":{\"type\":\"string\",\"pattern\":\"^" + dots32 +
                   "$\"}},\"required\":[\"default\"]}"),
       "a `pattern` in the JSON schema"},
      {"schema, a $defs entry named const",
       spec_of(GrammarSpec::Kind::kJsonSchema,
               "{\"$defs\":{\"const\":{\"type\":\"string\",\"pattern\":\"^" + times(".?", 24) +
                   "a$\"}},\"type\":\"object\",\"properties\":{\"v\":{\"$ref\":\"#/$defs/const\"}}}"),
       "a `pattern` in the JSON schema"},
      {"regex .?(.+.?){0,32}x", spec_of(GrammarSpec::Kind::kRegex, ".?(.+.?){0,32}x"), "the regular expression",
       "can end in more than one place"},
      {"regex \\s?(\\S+\\s?){0,64}x", spec_of(GrammarSpec::Kind::kRegex, "\\s?(\\S+\\s?){0,64}x"),
       "the regular expression", "can end in more than one place"},
      {"regex .? x512", spec_of(GrammarSpec::Kind::kRegex, dots512), "the regular expression"},
      {"pattern .? x512",
       spec_of(GrammarSpec::Kind::kJsonSchema, "{\"type\": \"string\", \"pattern\": \"^" + dots512 + "$\"}"),
       "a `pattern` in the JSON schema"},
      {"regex .? x32", spec_of(GrammarSpec::Kind::kRegex, times(".?", 32)), "the regular expression"},
      {"regex .? x64", spec_of(GrammarSpec::Kind::kRegex, times(".?", 64)), "the regular expression"},
      {"regex .? x128", spec_of(GrammarSpec::Kind::kRegex, times(".?", 128)), "the regular expression"},
      {"pattern .? x32",
       spec_of(GrammarSpec::Kind::kJsonSchema, "{\"type\":\"string\",\"pattern\":\"" + times(".?", 32) + "\"}"),
       "a `pattern` in the JSON schema"},
      {"ebnf [^\\n]? x32", spec_of(GrammarSpec::Kind::kEbnf, "root ::= " + times("[^\\n]? ", 32)), "the grammar"},
      {"ebnf [^\\n]? x64", spec_of(GrammarSpec::Kind::kEbnf, "root ::= " + times("[^\\n]? ", 64)), "the grammar"},
      {"regex [a-z]? x64", spec_of(GrammarSpec::Kind::kRegex, times("[a-z]?", 64)), "the regular expression"},
      {"nested", spec_of(GrammarSpec::Kind::kRegex, "(a(" + times(".?", 24) + ")b){2,5}"), "the regular expression"},
      {"repeat after a run", spec_of(GrammarSpec::Kind::kRegex, ".?.?.?.?(.?.?.?.?){0,128}"), "the regular expression"},
      {"schema, second pattern",
       spec_of(GrammarSpec::Kind::kJsonSchema,
               "{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"string\",\"pattern\":\"^a+$\"},"
               "\"slow\":{\"type\":\"string\",\"pattern\":\"" + times(".?", 64) + "\"}}}"),
       "a `pattern` in the JSON schema"},
      // Characters above ASCII in a Regex macro, written as themselves (U+0080
      // and U+FFFF).
      {"ebnf, Regex macro above ASCII",
       spec_of(GrammarSpec::Kind::kEbnf,
               "root ::= Regex(\"" + times("(st: [\xC2\x80-\xEF\xBF\xBF]{1,20})?", 16) + "\")"),
       "the grammar"},
      // The same macro after a line end, and after a comment: XGrammar compiles
      // both as the macro.
      {"ebnf, Regex macro after a line end",
       spec_of(GrammarSpec::Kind::kEbnf,
               "root ::= Regex\n(\"" + times("(st: [\xC2\x80-\xEF\xBF\xBF]{1,20})?", 16) + "\")"),
       "the grammar"},
      {"ebnf, Regex macro after a comment",
       spec_of(GrammarSpec::Kind::kEbnf,
               "root ::= Regex # c\n(\"" + times("(st: [\xC2\x80-\xEF\xBF\xBF]{1,20})?", 16) + "\")"),
       "the grammar"},
      // A comment that a carriage return ends: XGrammar compiles what follows.
      {"ebnf, a comment ended by a carriage return",
       spec_of(GrammarSpec::Kind::kEbnf, "root ::= \"x\" # c\r" + times("[a-z]?", 64) + " \"y\""), "the grammar"},
  };
  // Every slot is busy: a refusal must not wait for one.
  auto busy = svc->hold_compile_slots_for_test();
  for (const Case &c : cases) {
    const double t0 = thread_cpu_ms();
    try {
      // The deadline is for a case that is not refused: it then fails here
      // and does not wait for a slot for ever.
      svc->compile(c.spec, tnd::server::now_ns() + 300 * 1000000ull);
      ADD_FAILURE() << c.name << " was not refused";
    } catch (const GrammarCompileTimeout &) {
      ADD_FAILURE() << c.name << " was not refused: it waited for a slot";
    } catch (const GrammarCompileError &e) {
      const std::string why = e.what();
      EXPECT_NE(why.find(c.names), std::string::npos) << c.name << ": " << why;
      EXPECT_NE(why.find("too costly to compile"), std::string::npos) << why;
      EXPECT_NE(why.find(c.says), std::string::npos) << c.name << ": " << why;
      EXPECT_NE(why.find("at most 2000"), std::string::npos) << why;
    }
    EXPECT_LT(thread_cpu_ms() - t0, 2000.0) << c.name << ": CPU ms of this thread";
  }
  // The other limit: counted repeats of wide classes that add up.
  try {
    svc->compile(spec_of(GrammarSpec::Kind::kRegex, "^.{1,300}\n[^a]{1,300}\n[^b]{1,300}\n[^c]{1,300}\n[^d]{1,300}$"),
                 tnd::server::now_ns() + 300 * 1000000ull);
    ADD_FAILURE() << "five wide repeats were not refused";
  } catch (const GrammarCompileTimeout &) {
    ADD_FAILURE() << "five wide repeats were not refused: the compile waited for a slot";
  } catch (const GrammarCompileError &e) {
    EXPECT_NE(std::string(e.what()).find("counted repeats"), std::string::npos) << e.what();
    EXPECT_NE(std::string(e.what()).find("at most 25000"), std::string::npos) << e.what();
  }
  EXPECT_EQ(svc->lanes().stats().short_admitted + svc->lanes().stats().long_admitted, 0u)
      << "no refused request reached a lane";
  const auto stats = svc->stats();
  EXPECT_EQ(stats.refused_run_cost, cases.size());
  EXPECT_EQ(stats.refused_compile_cost, 1u);
}

// A text the estimate cannot read has no estimate, so nothing shows that it is
// under the limit. The forms a client could use to hide a costly pattern are
// read and refused by cost, and whatever else the estimate cannot read is
// parsed by XGrammar and never compiled.
TEST(GrammarCostRefusal, ATextTheEstimateCannotReadIsNeverCompiled) {
  auto svc = fixture_service(GrammarCompilerOptions::derive(4));
  const std::string run = times(".?", 32);
  // The four forms only the schema and macro parser accepts, around a costly run.
  int refused = 0;
  for (const GrammarSpec &spec :
       {spec_of(GrammarSpec::Kind::kJsonSchema, "{\"type\":\"string\",\"pattern\":\"^(?=a)" + run + "a$\"}"),
        spec_of(GrammarSpec::Kind::kJsonSchema, "{\"type\":\"string\",\"pattern\":\"(?i)^" + run + "a$\"}"),
        spec_of(GrammarSpec::Kind::kJsonSchema, "{\"type\":\"string\",\"pattern\":\"^(?P<n>" + run + ")a$\"}"),
        spec_of(GrammarSpec::Kind::kEbnf, "root ::= Regex(\"(?i)" + run + "a\")"),
        spec_of(GrammarSpec::Kind::kEbnf, "root ::= Regex(\"(?=a)" + run + "a\")"),
        spec_of(GrammarSpec::Kind::kEbnf, "root ::= Regex(\"" + run + "a\", flags=\"i\")")}) {
    const double t0 = thread_cpu_ms();
    try {
      svc->compile(spec);
      ADD_FAILURE() << "compiled: " << spec.text;
    } catch (const GrammarCompileTimeout &e) {
      ADD_FAILURE() << e.what();
    } catch (const GrammarCompileError &e) {
      EXPECT_NE(std::string(e.what()).find("32 items in a row that may each be empty"), std::string::npos)
          << e.what();
      ++refused;
    }
    EXPECT_LT(thread_cpu_ms() - t0, 500.0) << "CPU ms of this thread: " << spec.text;
  }
  auto s = svc->stats();
  EXPECT_EQ(s.refused_run_cost, static_cast<uint64_t>(refused));
  EXPECT_EQ(refused, 6);
  EXPECT_EQ(s.lanes.short_admitted + s.lanes.long_admitted, 0u) << "a refusal by cost takes no slot";

  // What is left unreadable. XGrammar's parser accepts this grammar (it checks
  // a macro's pattern only when it compiles), and the estimate cannot read the
  // pattern. It gets a short slot for the parse and is refused; the long lane
  // never sees it.
  const GrammarSpec unread = spec_of(GrammarSpec::Kind::kEbnf, "root ::= Regex(\"\\\\p{L}" + run + "a\")");
  ASSERT_FALSE(svc->estimate(unread).readable);
  EXPECT_EQ(svc->compile_lane(unread), CompileLane::kShort);
  try {
    svc->compile(unread);
    ADD_FAILURE() << "an unreadable grammar was compiled";
  } catch (const GrammarCompileTimeout &e) {
    ADD_FAILURE() << e.what();
  } catch (const GrammarCompileError &e) {
    const std::string why = e.what();
    EXPECT_NE(why.find("the grammar was not compiled: this server could not read it to estimate"),
              std::string::npos)
        << why;
  }
  // A text XGrammar rejects keeps XGrammar's error, readable or not.
  for (const GrammarSpec &wrong :
       {spec_of(GrammarSpec::Kind::kEbnf, "not a grammar"), spec_of(GrammarSpec::Kind::kRegex, "(unclosed"),
        spec_of(GrammarSpec::Kind::kJsonSchema, "{\"type\":\"string\",\"pattern\":\"^(?<=a)b$\"}")}) {
    ASSERT_FALSE(svc->estimate(wrong).readable) << wrong.text;
    try {
      svc->compile(wrong);
      ADD_FAILURE() << "compiled: " << wrong.text;
    } catch (const GrammarCompileTimeout &e) {
      ADD_FAILURE() << e.what();
    } catch (const GrammarCompileError &e) {
      const std::string why = e.what();
      EXPECT_EQ(why.find("the structured-output constraint did not compile: "), 0u) << why;
      EXPECT_EQ(why.find("could not read"), std::string::npos) << why;
    }
  }
  s = svc->stats();
  EXPECT_EQ(s.refused_unreadable, 1u);
  EXPECT_EQ(s.lanes.long_admitted, 0u) << "nothing unreadable reached the long lane";
  EXPECT_EQ(s.lanes.short_admitted, 4u) << "the four parses";
  EXPECT_EQ(s.lanes.counts.short_running + s.lanes.counts.long_running, 0);
  EXPECT_NE(svc->prometheus("").find("tnd_grammar_compile_refusals_total{reason=\"unreadable\"} 1\n"),
            std::string::npos);
  // A refused text is not remembered as compiled: the second request is refused too.
  EXPECT_THROW(svc->compile(unread), GrammarCompileError);
  EXPECT_EQ(svc->stats().refused_unreadable, 2u);

  // With both cost limits off the operator asked for no refusal by cost: the
  // text is compiled, in the long lane, and XGrammar judges the pattern.
  GrammarCompilerOptions off = GrammarCompilerOptions::derive(4);
  off.max_run_cost = 0;
  off.max_compile_cost = 0;
  auto open_svc = fixture_service(off);
  const GrammarSpec small = spec_of(GrammarSpec::Kind::kEbnf, "root ::= Regex(\"\\\\p{L}a\")");
  EXPECT_EQ(open_svc->compile_lane(small), CompileLane::kLong);
  try {
    open_svc->compile(small);
    ADD_FAILURE() << "XGrammar compiled \\p";
  } catch (const GrammarCompileError &e) {
    EXPECT_NE(std::string(e.what()).find("Unicode property escape"), std::string::npos) << e.what();
  }
  EXPECT_EQ(open_svc->stats().refused_unreadable, 0u);
  EXPECT_EQ(open_svc->stats().lanes.long_admitted, 1u);
}

// A text too long to read is refused before anything reads it. The limit is an
// option and an environment variable.
TEST(GrammarCostRefusal, ATextPastTheSizeLimitIsRefusedUnread) {
  GrammarCompilerOptions o = GrammarCompilerOptions::derive(4);
  ASSERT_EQ(o.max_text_bytes, kDefaultMaxTextBytes);
  ASSERT_EQ(o.max_schema_bytes, kDefaultMaxSchemaBytes);
  auto svc = fixture_service(o);
  auto busy = svc->hold_compile_slots_for_test();
  const std::string big(kDefaultMaxTextBytes + 1, 'a');
  // A JSON schema one byte past its own limit.
  auto schema_of_size = [](size_t bytes) {
    const std::string head = "{\"type\":\"string\",\"description\":\"", tail = "\"}";
    return head + std::string(bytes - head.size() - tail.size(), 'a') + tail;
  };
  struct Case { const char *name; GrammarSpec spec; const char *names; const char *limit; };
  const char *text_limit = "bytes long, and this server reads at most 262144 bytes";
  const std::vector<Case> cases = {
      {"regex", spec_of(GrammarSpec::Kind::kRegex, big), "the regular expression", text_limit},
      {"grammar", spec_of(GrammarSpec::Kind::kEbnf, "root ::= \"" + big + "\""), "the grammar", text_limit},
      {"pattern",
       spec_of(GrammarSpec::Kind::kJsonSchema,
               "{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"string\",\"pattern\":\"^a$\"},"
               "\"big\":{\"type\":\"string\",\"pattern\":\"" + big + "\"}}}"),
       "a `pattern` in the JSON schema", text_limit},
      // 320 KB of `a[[]`.
      {"a[[]", spec_of(GrammarSpec::Kind::kEbnf, "root ::= " + times("a[[]", 80000)), "the grammar", text_limit},
      {"schema", spec_of(GrammarSpec::Kind::kJsonSchema, schema_of_size(kDefaultMaxSchemaBytes + 1)),
       "the JSON schema is 2097153 bytes long", "bytes long, and this server reads at most 2097152 bytes of one JSON schema"},
  };
  for (const Case &c : cases) {
    const double t0 = thread_cpu_ms();
    try {
      svc->compile(c.spec, tnd::server::now_ns() + 300 * 1000000ull);
      ADD_FAILURE() << c.name << " was not refused";
    } catch (const GrammarCompileTimeout &) {
      ADD_FAILURE() << c.name << " was not refused: it waited for a slot";
    } catch (const GrammarCompileError &e) {
      const std::string why = e.what();
      EXPECT_NE(why.find(c.names), std::string::npos) << why;
      EXPECT_NE(why.find(c.limit), std::string::npos) << why;
    }
    EXPECT_LT(thread_cpu_ms() - t0, 500.0) << c.name << ": CPU ms of this thread";
  }
  EXPECT_EQ(svc->stats().refused_text_size, cases.size());
  // A schema at its limit is read and admitted; 0 turns the limit off.
  EXPECT_NO_THROW(svc->compile_lane(spec_of(GrammarSpec::Kind::kJsonSchema, schema_of_size(kDefaultMaxSchemaBytes))));
  GrammarCompilerOptions no_schema_limit = o;
  no_schema_limit.max_schema_bytes = 0;
  EXPECT_NO_THROW(fixture_service(no_schema_limit)
                      ->compile_lane(spec_of(GrammarSpec::Kind::kJsonSchema, schema_of_size(kDefaultMaxSchemaBytes + 1))));
  // At the limit it is read (and here refused for its cost: nothing is compiled).
  EXPECT_EQ(svc->estimate(spec_of(GrammarSpec::Kind::kRegex, std::string(kDefaultMaxTextBytes, 'a'))).longest_text, 0u);
  // 0 turns the limit off; a smaller one refuses sooner.
  o.max_text_bytes = 0;
  EXPECT_EQ(fixture_service(o)->estimate(spec_of(GrammarSpec::Kind::kRegex, big)).longest_text, 0u);
  o.max_text_bytes = 16;
  EXPECT_THROW(fixture_service(o)->compile_lane(spec_of(GrammarSpec::Kind::kRegex, "aaaaaaaaaaaaaaaaa")),
               GrammarCompileError);
  EXPECT_NO_THROW(fixture_service(o)->compile_lane(spec_of(GrammarSpec::Kind::kRegex, "aaaaaaaaaaaaaaaa")));
}

TEST(GrammarCostRefusal, TheLimitsAreOptionsAndEnvironmentVariables) {
  const GrammarSpec run12 = spec_of(GrammarSpec::Kind::kRegex, times("a?", 12) + "b");
  // The default limits pass it; a low run limit refuses it; 0 turns the refusal off.
  EXPECT_NO_THROW(fixture_service()->compile_lane(run12));
  GrammarCompilerOptions strict;
  strict.max_run_cost = 10;
  EXPECT_THROW(fixture_service(strict)->compile_lane(run12), GrammarCompileError);
  strict.max_run_cost = 0;
  EXPECT_NO_THROW(fixture_service(strict)->compile_lane(run12));
  GrammarCompilerOptions low_total;
  low_total.max_compile_cost = 5;
  EXPECT_THROW(fixture_service(low_total)->compile_lane(spec_of(GrammarSpec::Kind::kRegex, "[a-z]{1,64}")),
               GrammarCompileError);
  // The total limit sees a schema's width too (Copilot, 2026-12-26: it was added
  // after the check). 200 optional properties are 531 units and no pattern.
  std::string wide = "{\"type\":\"object\",\"properties\":{";
  for (int i = 0; i < 200; ++i) wide += (i ? "," : "") + std::string("\"p") + std::to_string(i) + "\":{\"type\":\"string\"}";
  wide += "}}";
  const GrammarSpec wide_schema = spec_of(GrammarSpec::Kind::kJsonSchema, wide);
  low_total.max_compile_cost = 100;
  auto low_svc = fixture_service(low_total);
  try {
    low_svc->compile_lane(wide_schema);
    ADD_FAILURE() << "200 optional properties were admitted under a total limit of 100";
  } catch (const GrammarCompileError &e) {
    const std::string why = e.what();
    EXPECT_NE(why.find("its 200 object properties"), std::string::npos) << why;
    EXPECT_NE(why.find("at most 100"), std::string::npos) << why;
    EXPECT_EQ(why.find("`pattern`"), std::string::npos) << why;
  }
  EXPECT_EQ(low_svc->stats().refused_compile_cost, 1u);
  EXPECT_EQ(fixture_service()->compile_lane(wide_schema), CompileLane::kLong) << "531 units: the default admits it";
  low_total.max_compile_cost = 0;
  EXPECT_NO_THROW(fixture_service(low_total)->compile_lane(wide_schema));

  ::unsetenv(kMaxRunCostEnv);
  ::unsetenv(kMaxCompileCostEnv);
  const GrammarCompilerOptions base = GrammarCompilerOptions::derive(8);
  EXPECT_EQ(base.with_environment().max_run_cost, kDefaultMaxRunCost);
  EXPECT_EQ(base.with_environment().max_compile_cost, kDefaultMaxCompileCost);
  ::setenv(kMaxRunCostEnv, "150.5", 1);
  ::setenv(kMaxCompileCostEnv, "0", 1);
  EXPECT_EQ(base.with_environment().max_run_cost, 150.5);
  EXPECT_EQ(base.with_environment().max_compile_cost, 0);
  // A value that is not a number from 0 up is ignored, and said to be: an
  // operator who mistyped a limit must not believe it took effect.
  for (const char *ignored : {"abc", "-1", "12x", "nan", "inf"}) {
    ::setenv(kMaxRunCostEnv, ignored, 1);
    std::vector<std::string> warnings;
    EXPECT_EQ(base.with_environment(&warnings).max_run_cost, kDefaultMaxRunCost) << "'" << ignored << "'";
    ASSERT_EQ(warnings.size(), 1u) << "'" << ignored << "'";
    EXPECT_NE(warnings[0].find(std::string(kMaxRunCostEnv) + "=" + ignored), std::string::npos) << warnings[0];
    EXPECT_NE(warnings[0].find("ignored"), std::string::npos) << warnings[0];
  }
  {
    ::setenv(kMaxRunCostEnv, "", 1); // set and empty: as if unset, no warning
    std::vector<std::string> warnings;
    EXPECT_EQ(base.with_environment(&warnings).max_run_cost, kDefaultMaxRunCost);
    EXPECT_TRUE(warnings.empty());
  }
  ::unsetenv(kMaxRunCostEnv);
  ::unsetenv(kMaxCompileCostEnv);
  // The two size limits and the two queue bounds.
  EXPECT_EQ(base.with_environment().max_schema_bytes, kDefaultMaxSchemaBytes);
  ::setenv(kMaxTextBytesEnv, "4096", 1);
  ::setenv(kMaxSchemaBytesEnv, "0", 1);
  ::setenv(kMaxShortWaitingEnv, "7", 1);
  ::setenv(kMaxLongWaitingEnv, "0", 1);
  {
    std::vector<std::string> warnings;
    const GrammarCompilerOptions e = base.with_environment(&warnings);
    EXPECT_TRUE(warnings.empty());
    EXPECT_EQ(e.max_text_bytes, 4096u);
    EXPECT_EQ(e.max_schema_bytes, 0u);
    EXPECT_EQ(e.lanes().max_short_waiting, 7);
    EXPECT_EQ(e.lanes().max_long_waiting, 0);
  }
  ::setenv(kMaxLongWaitingEnv, "many", 1);
  ::setenv(kMaxSchemaBytesEnv, "-5", 1);
  {
    std::vector<std::string> warnings;
    const GrammarCompilerOptions e = base.with_environment(&warnings);
    EXPECT_EQ(e.lanes().max_long_waiting, kLongWaitingPerSlot);
    EXPECT_EQ(e.max_schema_bytes, kDefaultMaxSchemaBytes);
    EXPECT_EQ(warnings.size(), 2u);
  }
  ::unsetenv(kMaxSchemaBytesEnv);
  ::unsetenv(kMaxTextBytesEnv);
  ::unsetenv(kMaxShortWaitingEnv);
  ::unsetenv(kMaxLongWaitingEnv);
  // An explicit long_slots never takes the last slot: rule 1 needs one that is never long.
  GrammarCompilerOptions all_long = GrammarCompilerOptions::derive(8);
  all_long.long_slots = all_long.compile_slots;
  EXPECT_EQ(all_long.lanes().long_slots, all_long.compile_slots - 1);
  all_long.compile_slots = 6;
  all_long.long_slots = 99;
  EXPECT_EQ(all_long.lanes().long_slots, 5);
  // One slot: both lanes share it, and the start-up line says so.
  EXPECT_NE(fixture_service(GrammarCompilerOptions{})->describe().find("1 slot, shared by short and long compiles"),
            std::string::npos);
  EXPECT_NE(base.describe().find("compile cost limits 2000 for runs and 25000 in all"), std::string::npos)
      << base.describe();
  EXPECT_NE(fixture_service(base)->describe().find("lanes: at most 1 of 2 slots for long compiles"),
            std::string::npos);
}

// ---- The lanes, through the service ------------------------------------------------

TEST(GrammarCompileLaneChoice, TheEstimatePicksTheLane) {
  auto svc = fixture_service(GrammarCompilerOptions::derive(4));
  auto lane = [&](GrammarSpec::Kind kind, const std::string &text) {
    return svc->compile_lane(spec_of(kind, text));
  };
  const auto R = GrammarSpec::Kind::kRegex;
  const auto S = GrammarSpec::Kind::kJsonSchema;
  EXPECT_EQ(lane(R, "(yes|no)"), CompileLane::kShort);
  EXPECT_EQ(lane(R, "^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"), CompileLane::kShort);
  EXPECT_EQ(lane(GrammarSpec::Kind::kJsonObject, ""), CompileLane::kShort);
  EXPECT_EQ(lane(GrammarSpec::Kind::kChoice, "[\"a\",\"b\"]"), CompileLane::kShort);
  EXPECT_EQ(lane(GrammarSpec::Kind::kEbnf, "root ::= \"yes\" | \"no\""), CompileLane::kShort);
  EXPECT_EQ(lane(S, "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}},\"required\":[\"a\"]}"),
            CompileLane::kShort);
  // Costly but real: it compiles, in the long lane.
  EXPECT_EQ(lane(R, "^.{1,280}$"), CompileLane::kLong);
  EXPECT_EQ(lane(R, times(".?", 8) + "x"), CompileLane::kLong);
  EXPECT_EQ(lane(S, "{\"type\":\"string\",\"pattern\":\"^.{0,100}$\"}"), CompileLane::kLong);
  // A text the reader cannot follow is only parsed, then refused: a short slot
  // (GrammarCostRefusal.ATextTheEstimateCannotReadIsNeverCompiled).
  EXPECT_EQ(lane(R, "(?<=a)b"), CompileLane::kShort);
  EXPECT_EQ(lane(GrammarSpec::Kind::kEbnf, "not a grammar"), CompileLane::kShort);
  // A wide schema with no pattern: 1,500 required properties.
  std::string props, required;
  for (int i = 0; i < 1500; ++i) {
    props += std::string(i ? "," : "") + "\"p" + std::to_string(i) + "\":{\"type\":\"integer\"}";
    required += std::string(i ? "," : "") + "\"p" + std::to_string(i) + "\"";
  }
  EXPECT_EQ(lane(S, "{\"type\":\"object\",\"properties\":{" + props + "},\"required\":[" + required + "]}"),
            CompileLane::kLong);
}

// The point of the change, end to end: slow compiles used to hold both slots,
// and every structured-output request waited for them. Now they share the long
// lane's one slot, and a short compile runs beside them.
//
// Nothing here depends on how fast a compile is (the first version of this
// test timed real slow compiles and failed on a loaded machine): the long
// lane's slot is held by a ticket until the test lets go, a real long-lane
// compile waits behind it, and six real short compiles must each finish while
// both are still there.
TEST(GrammarCompileLaneChoice, AShortCompileFinishesWhileLongOnesHoldTheLongLane) {
  auto svc = fixture_service(GrammarCompilerOptions::derive(4)); // 2 slots: 1 long
  ASSERT_EQ(svc->lanes().options().slots, 2);
  ASSERT_EQ(svc->lanes().options().long_slots, 1);
  // Long by its estimate (320 units), and quick to compile against the
  // fixture vocabulary: the test needs a long-lane compile, not a slow one.
  const GrammarSpec slow = spec_of(GrammarSpec::Kind::kRegex, "^[a-z]{1,160}$");
  ASSERT_EQ(svc->compile_lane(slow), CompileLane::kLong);
  CompileLanes::Ticket running_long = svc->lanes().acquire(CompileLane::kLong);
  ASSERT_TRUE(running_long);
  std::atomic<bool> slow_done{false};
  std::thread waiting_long([&] {
    EXPECT_NE(svc->compile(slow), nullptr);
    slow_done.store(true);
  });
  const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (svc->lanes().stats().long_waiting != 1) {
    ASSERT_LT(std::chrono::steady_clock::now(), give_up);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  // Short compiles, with and without a deadline, finish: each returns while
  // one long compile runs and another waits.
  const uint64_t ms = 1000000ull;
  for (int i = 0; i < 6; ++i) {
    const GrammarSpec quick = spec_of(GrammarSpec::Kind::kRegex, "(yes|no|maybe" + std::to_string(i) + ")");
    ASSERT_EQ(svc->compile_lane(quick), CompileLane::kShort);
    EXPECT_NE(svc->compile(quick, i % 2 ? tnd::server::now_ns() + 60000 * ms : 0), nullptr) << "short compile " << i;
    const auto s = svc->lanes().stats();
    EXPECT_EQ(s.counts.long_running, 1) << "short compile " << i;
    EXPECT_EQ(s.long_waiting, 1) << "short compile " << i;
    EXPECT_FALSE(slow_done.load());
  }
  EXPECT_EQ(svc->lanes().stats().short_admitted, 6u);
  running_long.release();
  waiting_long.join();
  const auto s = svc->lanes().stats();
  EXPECT_EQ(s.long_admitted, 2u);
  EXPECT_EQ(s.short_admitted, 6u);
  EXPECT_EQ(s.counts.long_running + s.counts.short_running, 0);
}

// A compiled grammar takes no lane, no slot and no thread: the table of
// compiled grammars is asked before the lane is picked (16 of the corpus's 147
// patterns are long-lane).
TEST(GrammarCompileLaneChoice, ACompiledGrammarIsServedWithNoLane) {
  auto svc = fixture_service(GrammarCompilerOptions::derive(4));
  // Long-lane by its estimate; against the fixture vocabulary it compiles fast.
  const GrammarSpec hostname = spec_of(
      GrammarSpec::Kind::kRegex, "^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?(\\.[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?)*$");
  ASSERT_EQ(svc->compile_lane(hostname), CompileLane::kLong);
  const GrammarSpec schema = spec_of(GrammarSpec::Kind::kJsonSchema,
                                     "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}},\"required\":[\"a\"]}");
  const GrammarSpec object = spec_of(GrammarSpec::Kind::kJsonObject, "");
  for (const GrammarSpec *spec : {&hostname, &schema, &object}) ASSERT_NE(svc->compile(*spec), nullptr);
  auto s = svc->stats();
  EXPECT_EQ(s.cache_misses, 3u);
  EXPECT_EQ(s.cache_hits, 0u);
  EXPECT_EQ(s.lanes.long_admitted, 1u);
  EXPECT_EQ(s.lanes.short_admitted, 2u);
  // Every slot busy, the long lane too: the three are still answered, and a
  // fourth constraint, never compiled, waits and times out.
  auto busy = svc->hold_compile_slots_for_test();
  const uint64_t ms = 1000000ull;
  for (const GrammarSpec *spec : {&hostname, &schema, &object}) {
    EXPECT_NE(svc->compile(*spec), nullptr);
    EXPECT_NE(svc->compile(*spec, tnd::server::now_ns() + 50 * ms), nullptr);
  }
  EXPECT_THROW(svc->compile(spec_of(GrammarSpec::Kind::kRegex, "(never|compiled)"), tnd::server::now_ns() + 50 * ms),
               GrammarCompileTimeout);
  s = svc->stats();
  EXPECT_EQ(s.cache_hits, 6u);
  EXPECT_EQ(s.cache_misses, 4u);
  EXPECT_EQ(s.lanes.long_admitted + s.lanes.short_admitted, 3u) << "a hit takes no lane";
  // The same text as another kind of constraint is another grammar.
  busy.release();
  EXPECT_NE(svc->compile(spec_of(GrammarSpec::Kind::kEbnf, "root ::= \"a\"")), nullptr);
  EXPECT_THROW(svc->compile(spec_of(GrammarSpec::Kind::kRegex, "root ::= \"a\" (")), GrammarCompileError);
  // Two matchers from one compiled grammar do not share state.
  EXPECT_NE(svc->compile(hostname), svc->compile(hostname));
}

// A bound on waiting compiles. A full queue is refused before any thread is
// made, with its own exception (the HTTP handler answers 503 with Retry-After).
TEST(GrammarCompileLaneChoice, AFullCompileQueueIsRefusedAtOnce) {
  GrammarCompilerOptions o = GrammarCompilerOptions::derive(4);
  o.max_short_waiting = 1;
  o.max_long_waiting = 1;
  auto svc = fixture_service(o);
  auto busy = svc->hold_compile_slots_for_test();
  // One short and one long compile wait.
  std::thread w1([&] { EXPECT_NE(svc->compile(spec_of(GrammarSpec::Kind::kRegex, "(a|b)")), nullptr); });
  std::thread w2([&] { EXPECT_NE(svc->compile(spec_of(GrammarSpec::Kind::kRegex, "^[a-z]{1,160}$")), nullptr); });
  const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (true) {
    const auto s = svc->lanes().stats();
    if (s.short_waiting == 1 && s.long_waiting == 1) break;
    ASSERT_LT(std::chrono::steady_clock::now(), give_up);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  // The next of each lane is refused, with no deadline stated: it must not wait.
  const double t0 = thread_cpu_ms();
  try {
    svc->compile(spec_of(GrammarSpec::Kind::kRegex, "(c|d)"));
    ADD_FAILURE() << "a short compile past the bound was not refused";
  } catch (const GrammarCompileBusy &e) {
    EXPECT_STREQ(e.code(), "grammar_compile_queue_full");
    EXPECT_EQ(e.retry_after_ms(), static_cast<uint64_t>(kShortRunLimitMs));
    EXPECT_NE(std::string(e.what()).find("1 grammar compiles are already waiting"), std::string::npos) << e.what();
  }
  try {
    svc->compile(spec_of(GrammarSpec::Kind::kRegex, "^[a-z]{1,161}$"));
    ADD_FAILURE() << "a long compile past the bound was not refused";
  } catch (const GrammarCompileBusy &e) {
    // No long compile has ended here: nothing is measured, so the long lane
    // answers one short_run_limit too.
    EXPECT_EQ(e.retry_after_ms(), static_cast<uint64_t>(kShortRunLimitMs));
    EXPECT_NE(std::string(e.what()).find("slow grammar compiles"), std::string::npos) << e.what();
  }
  EXPECT_LT(thread_cpu_ms() - t0, 500.0) << "CPU ms of this thread: a refusal does no work";
  // It is a GrammarCompileTimeout to a caller that knows only that: a 503.
  EXPECT_THROW(svc->compile(spec_of(GrammarSpec::Kind::kRegex, "(e|f)")), GrammarCompileTimeout);
  auto s = svc->stats();
  EXPECT_EQ(s.lanes.short_queue_full, 2u);
  EXPECT_EQ(s.lanes.long_queue_full, 1u);
  EXPECT_EQ(s.lanes.short_waiting, 1) << "a refused compile left nothing in the queue";
  EXPECT_EQ(s.lanes.long_waiting, 1);
  // The counters, as /metrics shows them.
  const std::string prom = svc->prometheus("model_name=\"m\"");
  for (const char *line : {"# TYPE tnd_grammar_compile_waiting gauge",
                           "tnd_grammar_compile_waiting{lane=\"short\",model_name=\"m\"} 1",
                           "tnd_grammar_compile_waiting{lane=\"long\",model_name=\"m\"} 1",
                           "tnd_grammar_compile_running{lane=\"short\",model_name=\"m\"} 2",
                           "tnd_grammar_compile_running{lane=\"long\",model_name=\"m\"} 0",
                           "tnd_grammar_compile_running{lane=\"recounted\",model_name=\"m\"} 0",
                           "tnd_grammar_compile_refusals_total{reason=\"queue_full_short\",model_name=\"m\"} 2",
                           "tnd_grammar_compile_refusals_total{reason=\"queue_full_long\",model_name=\"m\"} 1",
                           "tnd_grammar_compile_refusals_total{reason=\"run_cost\",model_name=\"m\"} 0",
                           "tnd_grammar_compile_refusals_total{reason=\"deadline\",model_name=\"m\"} 0",
                           "# TYPE tnd_grammar_compile_recounts_total counter",
                           "tnd_grammar_compile_recounts_total{model_name=\"m\"} 0",
                           "tnd_grammar_compile_cache_lookups_total{result=\"miss\",model_name=\"m\"} 5",
                           "tnd_grammar_compile_admitted_total{lane=\"short\",model_name=\"m\"} 0"})
    EXPECT_NE(prom.find(std::string(line) + "\n"), std::string::npos) << line << "\n" << prom;
  EXPECT_NE(svc->prometheus("").find("tnd_grammar_compile_recounts_total 0\n"), std::string::npos);
  busy.release();
  w1.join();
  w2.join();
  s = svc->stats();
  EXPECT_EQ(s.lanes.short_waiting + s.lanes.long_waiting, 0);
  EXPECT_EQ(s.lanes.short_admitted, 1u);
  EXPECT_EQ(s.lanes.long_admitted, 1u);
  // With a free slot nothing waits, so the bound refuses nothing.
  for (int i = 0; i < 8; ++i)
    EXPECT_NE(svc->compile(spec_of(GrammarSpec::Kind::kRegex, "(g|h" + std::to_string(i) + ")")), nullptr);
}

// The one place a per-tenant plugin attaches can be reached. The service takes
// a policy, and each waiting compile carries the request's owner (the tenant id)
// and its estimate.
TEST(GrammarCompileLaneChoice, TheAdmissionPolicySeesTheOwnerAndTheEstimate) {
  auto svc = fixture_service(GrammarCompilerOptions::derive(4));
  std::mutex mu;
  std::vector<WaitingCompile> seen;
  svc->set_admission_policy([&](const LaneCounts &c, const std::vector<WaitingCompile> &w) {
    const int pick = default_admission(c, w);
    if (pick >= 0) {
      std::lock_guard<std::mutex> lk(mu);
      seen.push_back(w[static_cast<size_t>(pick)]);
    }
    return pick;
  });
  EXPECT_NE(svc->compile(spec_of(GrammarSpec::Kind::kRegex, "(yes|no)"), 0, /*owner=*/7), nullptr);
  EXPECT_NE(svc->compile(spec_of(GrammarSpec::Kind::kRegex, "^[a-z]{1,160}$"), 0, /*owner=*/9), nullptr);
  EXPECT_NE(svc->compile(spec_of(GrammarSpec::Kind::kRegex, "(no|yes)")), nullptr);
  {
    std::lock_guard<std::mutex> lk(mu);
    ASSERT_EQ(seen.size(), 3u);
    EXPECT_EQ(seen[0].owner, 7u);
    EXPECT_EQ(seen[0].lane, CompileLane::kShort);
    EXPECT_EQ(seen[1].owner, 9u);
    EXPECT_EQ(seen[1].lane, CompileLane::kLong);
    EXPECT_NEAR(seen[1].cost_units, svc->estimate(spec_of(GrammarSpec::Kind::kRegex, "^[a-z]{1,160}$")).units, 1e-6);
    EXPECT_EQ(seen[2].owner, 0u) << "no tenant";
  }
  // A policy that throws does not fail the request: the default decides.
  svc->set_admission_policy([](const LaneCounts &, const std::vector<WaitingCompile> &) -> int {
    throw std::runtime_error("the policy failed");
  });
  EXPECT_NE(svc->compile(spec_of(GrammarSpec::Kind::kRegex, "(still|served)"), 0, 3), nullptr);
  EXPECT_GE(svc->stats().lanes.policy_errors, 1u);
  svc->set_admission_policy(nullptr);
  EXPECT_NE(svc->compile(spec_of(GrammarSpec::Kind::kRegex, "(default|again)")), nullptr);
}

// The admission policy only orders the queue: it cannot refuse, and a compile
// it holds back keeps its place and its HTTP worker. The gate is asked before a
// compile takes a place and may refuse it or demote it, and it is told what each
// compile used.
TEST(GrammarCompileLaneChoice, TheGateRefusesOrDemotesBeforeTheQueueAndHearsWhatWasUsed) {
  GrammarCompilerOptions o = GrammarCompilerOptions::derive(4);
  o.max_short_waiting = 1;
  auto svc = fixture_service(o);
  std::mutex mu;
  std::vector<CompileRequest> asked;
  std::vector<CompileUsage> used;
  CompileGate gate;
  gate.admit = [&](const CompileRequest &r) {
    std::lock_guard<std::mutex> lk(mu);
    asked.push_back(r);
    CompileVerdict v;
    if (r.owner == 13) { // over its budget
      v.action = CompileVerdict::Action::kRefuse;
      v.status = 429;
      v.retry_after_ms = 7000;
      v.code = "tenant_compile_budget";
      v.reason = "tenant 13 has used its grammar compile budget";
    } else if (r.owner == 21) {
      v.action = CompileVerdict::Action::kDemote;
    } else if (r.owner == 99) {
      throw std::runtime_error("the gate failed");
    }
    return v;
  };
  gate.done = [&](const CompileUsage &u) {
    std::lock_guard<std::mutex> lk(mu);
    used.push_back(u);
  };
  svc->set_compile_gate(gate);
  const auto R = GrammarSpec::Kind::kRegex;
  auto count = [&](size_t *a, size_t *d) {
    std::lock_guard<std::mutex> lk(mu);
    *a = asked.size();
    *d = used.size();
  };
  size_t a = 0, d = 0;

  // Admitted: asked once with the owner, the lane and the estimate; told once.
  ASSERT_NE(svc->compile(spec_of(R, "(yes|no)"), 0, 7), nullptr);
  count(&a, &d);
  ASSERT_EQ(a, 1u);
  ASSERT_EQ(d, 1u) << "done comes before compile() returns";
  EXPECT_EQ(asked[0].owner, 7u);
  EXPECT_EQ(asked[0].lane, CompileLane::kShort);
  EXPECT_NEAR(asked[0].cost_units, svc->estimate(spec_of(R, "(yes|no)")).units, 1e-9);
  EXPECT_EQ(used[0].owner, 7u);
  EXPECT_EQ(used[0].lane, CompileLane::kShort);
  EXPECT_TRUE(used[0].started);
  EXPECT_TRUE(used[0].compiled);
  EXPECT_GT(used[0].ran.count(), 0);

  // Compiled before: no lane, no slot, and the gate is not asked.
  ASSERT_NE(svc->compile(spec_of(R, "(yes|no)"), 0, 13), nullptr);
  count(&a, &d);
  EXPECT_EQ(a, 1u);
  EXPECT_EQ(d, 1u);

  // Refused: the gate's status, code, reason and retry time; no place, no
  // slot, no `done`.
  const auto before = svc->stats();
  try {
    svc->compile(spec_of(R, "(never|compiled)"), 0, 13);
    ADD_FAILURE() << "the gate's refusal was not honoured";
  } catch (const GrammarCompileRefused &e) {
    EXPECT_EQ(e.http_status(), 429);
    EXPECT_STREQ(e.code(), "tenant_compile_budget");
    EXPECT_EQ(e.retry_after_ms(), 7000u);
    EXPECT_STREQ(e.what(), "tenant 13 has used its grammar compile budget");
  }
  auto s = svc->stats();
  EXPECT_EQ(s.refused_by_gate, 1u);
  EXPECT_EQ(s.lanes.short_admitted, before.lanes.short_admitted);
  EXPECT_EQ(s.lanes.short_waiting + s.lanes.long_waiting, 0);
  count(&a, &d);
  EXPECT_EQ(a, 2u);
  EXPECT_EQ(d, 1u);
  // The refused tenant holds nothing: while it is refused again and again, the
  // one waiting place of the short lane stays free for another tenant.
  {
    auto busy = svc->hold_compile_slots_for_test();
    for (int i = 0; i < 5; ++i)
      EXPECT_THROW(svc->compile(spec_of(R, "(x|y" + std::to_string(i) + ")"), 0, 13), GrammarCompileRefused);
    EXPECT_EQ(svc->stats().lanes.short_waiting, 0);
    std::thread other([&] { EXPECT_NE(svc->compile(spec_of(R, "(other|tenant)"), 0, 8), nullptr); });
    const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (svc->lanes().stats().short_waiting != 1) {
      ASSERT_LT(std::chrono::steady_clock::now(), give_up);
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    // The queue is full now. A compile the gate admitted and the queue refused
    // is still reported, as one that never started.
    EXPECT_THROW(svc->compile(spec_of(R, "(one|more)"), 0, 8), GrammarCompileBusy);
    {
      std::lock_guard<std::mutex> lk(mu);
      ASSERT_FALSE(used.empty());
      EXPECT_EQ(used.back().owner, 8u);
      EXPECT_FALSE(used.back().started);
      EXPECT_FALSE(used.back().compiled);
      EXPECT_EQ(used.back().ran.count(), 0);
    }
    busy.release();
    other.join();
  }

  // Demoted: a compile the estimate called short runs in the long lane.
  const auto long_before = svc->stats().lanes.long_admitted;
  ASSERT_NE(svc->compile(spec_of(R, "(sent|down)"), 0, 21), nullptr);
  EXPECT_EQ(svc->stats().lanes.long_admitted, long_before + 1);
  {
    std::lock_guard<std::mutex> lk(mu);
    EXPECT_EQ(asked.back().lane, CompileLane::kShort) << "the gate is asked with the estimate's lane";
    EXPECT_EQ(used.back().owner, 21u);
    EXPECT_EQ(used.back().lane, CompileLane::kLong);
    EXPECT_TRUE(used.back().compiled);
  }
  // XGrammar rejected it: reported as started and not compiled.
  EXPECT_THROW(svc->compile(spec_of(GrammarSpec::Kind::kEbnf, "root ::= missing_rule"), 0, 7), GrammarCompileError);
  {
    std::lock_guard<std::mutex> lk(mu);
    EXPECT_TRUE(used.back().started);
    EXPECT_FALSE(used.back().compiled);
  }
  // A gate that throws is counted, and the compile is admitted.
  ASSERT_NE(svc->compile(spec_of(R, "(still|served)"), 0, 99), nullptr);
  EXPECT_EQ(svc->stats().gate_errors, 1u);
  const std::string prom = svc->prometheus("");
  EXPECT_NE(prom.find("tnd_grammar_compile_refusals_total{reason=\"gate\"} 6\n"), std::string::npos) << prom;
  EXPECT_NE(prom.find("tnd_grammar_compile_gate_errors_total 1\n"), std::string::npos) << prom;
  // An empty gate: everything is admitted again and nobody is asked.
  count(&a, &d);
  svc->set_compile_gate(CompileGate{});
  ASSERT_NE(svc->compile(spec_of(R, "(no|gate)"), 0, 13), nullptr);
  size_t a2 = 0, d2 = 0;
  count(&a2, &d2);
  EXPECT_EQ(a2, a);
  EXPECT_EQ(d2, d);
}

// A compile that waits holds one HTTP worker. Slow requests get half of
// http_workers whatever the engine holds, and quick ones are bounded by the
// whole pool alone, as plain requests are.
TEST(GrammarCompileLaneChoice, TheWaitingBoundsFitTheHttpWorkerPool) {
  const int64_t http = 256, control = 8;
  const int share = static_cast<int>((http - control) * kCompileHttpShare); // 124
  for (unsigned hw : {1u, 4u, 16u, 32u, 64u, 128u, 224u, 512u}) {
    const GrammarCompilerOptions derived = GrammarCompilerOptions::derive(hw);
    const CompileLaneOptions before = derived.lanes();
    const CompileLaneOptions l = derived.within_http_workers(http, control).lanes();
    EXPECT_EQ(l.http_workers, http - control) << "hw " << hw;
    // Both queues are bounded by the whole pool; rule 8 decides for slow requests.
    EXPECT_EQ(l.max_short_waiting, http) << "hw " << hw;
    EXPECT_EQ(l.max_long_waiting, http) << "hw " << hw;
    EXPECT_EQ(l.slots, before.slots);
    EXPECT_EQ(l.long_slots, before.long_slots);
  }
  // A pool no larger than the control workers is never "no bound" (0 means that
  // to the lanes), and a bound a caller turned off stays off.
  const CompileLaneOptions tiny = GrammarCompilerOptions::derive(64).within_http_workers(8, 8).lanes();
  EXPECT_EQ(tiny.http_workers, 1);
  EXPECT_EQ(tiny.max_long_waiting, 8);
  EXPECT_EQ(tiny.max_short_waiting, 8);
  EXPECT_EQ(GrammarCompilerOptions::derive(4).within_http_workers(4096, 8).lanes().max_long_waiting, 4096);
  GrammarCompilerOptions unbounded = GrammarCompilerOptions::derive(64);
  unbounded.max_short_waiting = 0;
  unbounded.max_long_waiting = 0;
  EXPECT_EQ(unbounded.within_http_workers(http, control).lanes().max_short_waiting, 0);
  EXPECT_EQ(unbounded.within_http_workers(http, control).lanes().max_long_waiting, 0);
  // The operator's variable is read after, so it still wins.
  setenv(kMaxShortWaitingEnv, "200", 1);
  const auto set = GrammarCompilerOptions::derive(64).within_http_workers(http, control).with_environment();
  EXPECT_EQ(set.lanes().max_short_waiting, 200);
  unsetenv(kMaxShortWaitingEnv);

  // Every slot is taken here, and the engine holds 200 workers. The slow
  // requests still get half of the 248: each holds its own worker already.
  const auto lanes =
      std::make_shared<CompileLanes>(GrammarCompilerOptions::derive(16).within_http_workers(http, control).lanes());
  lanes->block_slots(lanes->options().slots);
  std::vector<CompileLanes::Seat> slow;
  int held = 200;
  while (slow.size() < 300) {
    CompileLanes::Seat s = lanes->take_seat(CompileLane::kLong, held + 1);
    if (!s) break;
    slow.push_back(std::move(s));
    ++held;
  }
  EXPECT_EQ(slow.size(), static_cast<size_t>(share));
  // Past the share a new long compile still gets a place, one that may wait at
  // most short_run_limit for a slot.
  const auto no_limit = std::chrono::steady_clock::time_point::max();
  {
    const auto before = std::chrono::steady_clock::now();
    const CompileLanes::Place late = lanes->enter(CompileLane::kLong, held + 1);
    ASSERT_TRUE(static_cast<bool>(late));
    EXPECT_GE(late.wait_until(), before + lanes->options().short_run_limit);
    EXPECT_LE(late.wait_until(), std::chrono::steady_clock::now() + lanes->options().short_run_limit);
  }
  // Quick requests are not bounded by rule 8, however many workers are held:
  // each holds its worker for milliseconds, as a request with no grammar does.
  for (int now_held : {248, 249, 256, 1000}) {
    EXPECT_TRUE(static_cast<bool>(lanes->take_seat(CompileLane::kShort, now_held))) << now_held;
    EXPECT_TRUE(static_cast<bool>(lanes->enter(CompileLane::kShort, now_held))) << now_held;
  }
  // Rule 6 bounds them, at the whole pool.
  std::vector<CompileLanes::Place> quick;
  while (quick.size() < 300) {
    CompileLanes::Place p = lanes->enter(CompileLane::kShort, 256);
    if (!p) break;
    quick.push_back(std::move(p));
  }
  EXPECT_EQ(quick.size(), static_cast<size_t>(http));
  EXPECT_EQ(lanes->stats().long_queue_full, 1u) << "the seat past the share";
  EXPECT_EQ(lanes->stats().long_past_share, 1u);
  EXPECT_EQ(lanes->stats().short_queue_full, 1u);
  quick.clear();
  // The share is counted also for a long compile that could start at once.
  lanes->unblock_slots(lanes->options().slots);
  EXPECT_NE(lanes->enter(CompileLane::kLong, 1).wait_until(), no_limit);
  slow.pop_back();
  EXPECT_EQ(lanes->enter(CompileLane::kLong, 1).wait_until(), no_limit);
  // A caller that holds no HTTP worker is not bounded by rule 8.
  slow.emplace_back(lanes->take_seat(CompileLane::kLong, 0));
  EXPECT_TRUE(static_cast<bool>(slow.back()));
  const CompileLanes::Place unheld = lanes->enter(CompileLane::kLong, 0);
  EXPECT_TRUE(static_cast<bool>(unheld));
  EXPECT_EQ(unheld.wait_until(), no_limit);
}

// The Retry-After of a full long queue follows the time long compiles held
// their slot, not the short lane's run limit.
TEST(GrammarCompileLaneChoice, TheRetryTimeOfAFullLongQueueFollowsHowLongLongCompilesRun) {
  GrammarCompilerOptions o = GrammarCompilerOptions::derive(4);
  o.max_long_waiting = 1;
  o.short_run_limit_ms = 10;
  auto svc = fixture_service(o);
  const auto R = GrammarSpec::Kind::kRegex;
  auto refused_retry_ms = [&](const std::string &waiting, const std::string &regex) -> uint64_t {
    auto busy = svc->hold_compile_slots_for_test();
    std::thread waiter([&] { EXPECT_NE(svc->compile(spec_of(R, waiting)), nullptr); });
    const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (svc->lanes().stats().long_waiting != 1) {
      if (std::chrono::steady_clock::now() > give_up) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    uint64_t ms = 0;
    try {
      svc->compile(spec_of(R, regex));
      ADD_FAILURE() << "not refused";
    } catch (const GrammarCompileBusy &e) {
      ms = e.retry_after_ms();
    }
    busy.release();
    waiter.join();
    return ms;
  };
  // No long compile has ended: the server knows nothing of how long they run.
  // It answers one short_run_limit, however many wait, and a retry after that
  // gets a measured answer once a long compile has ended.
  EXPECT_EQ(refused_retry_ms("^[a-z]{1,160}$", "^[a-z]{1,161}$"), 10u);
  // One long compile held its slot for 300 ms or more.
  {
    CompileLanes::Ticket t = svc->lanes().acquire(CompileLane::kLong);
    ASSERT_TRUE(static_cast<bool>(t));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
  }
  EXPECT_GE(svc->lanes().stats().long_run_mean, std::chrono::milliseconds(300));
  // The mean also holds the first waiter's own compile by now; it only went up
  // from the 20 ms the old rule gave.
  EXPECT_GE(refused_retry_ms("^[a-z]{1,163}$", "^[a-z]{1,162}$"), 2u * 40u);

  // Once a long compile has ended, the mean alone sets the time, also when it
  // is shorter than short_run_limit (1 s by default).
  GrammarCompilerOptions fast = GrammarCompilerOptions::derive(4);
  fast.max_long_waiting = 1;
  ASSERT_EQ(fast.short_run_limit_ms, 1000);
  svc = fixture_service(fast);
  {
    CompileLanes::Ticket t = svc->lanes().acquire(CompileLane::kLong);
    ASSERT_TRUE(static_cast<bool>(t));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  const uint64_t quick_retry = refused_retry_ms("^[a-z]{1,164}$", "^[a-z]{1,165}$");
  EXPECT_GE(quick_retry, 2u * 20u) << "the one waiting and the one running, 20 ms or more each";
  EXPECT_LT(quick_retry, 1000u);
}

// Ordinary schemas whose patterns put them in the long lane, each a little
// different, arrive at once while the engine holds most of the HTTP workers.
// They all wait.
TEST(GrammarCompileLaneChoice, ABurstOfDistinctLongLaneSchemasWaitsForTheLongSlot) {
  auto svc = fixture_service(GrammarCompilerOptions::derive(8).within_http_workers(264, 8));
  ASSERT_EQ(svc->lanes().options().long_slots, 1);
  ASSERT_GT(kLongWaitingPerSlot, 0);
  const int n = 3 * kLongWaitingPerSlot;
  // 294 units with this fixture's vocabulary, so the long lane (from 250).
  auto schema = [](int i) {
    const std::string note = "\"note_" + std::to_string(i) + "\"";
    return spec_of(GrammarSpec::Kind::kJsonSchema,
                   "{\"type\":\"object\",\"properties\":{\"id\":{\"type\":\"string\",\"pattern\":\"^.{0,12}$\"}," + note +
                       ":{\"type\":\"string\"}},\"required\":[\"id\"," + note + "]}");
  };
  ASSERT_EQ(svc->compile_lane(schema(0)), CompileLane::kLong);
  auto busy = svc->hold_compile_slots_for_test();
  std::atomic<int> held{200}; // HTTP workers the engine's requests hold
  std::atomic<int> served{0};
  std::vector<std::thread> clients;
  for (int i = 0; i < n; ++i)
    clients.emplace_back([&, i] {
      const int now = ++held;
      try {
        if (svc->compile(schema(i), 0, 0, now)) ++served;
      } catch (const std::exception &e) {
        ADD_FAILURE() << e.what();
      }
      --held;
    });
  const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (true) {
    const auto s = svc->lanes().stats();
    if (s.long_waiting == n || s.long_queue_full > 0 || std::chrono::steady_clock::now() > give_up) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_EQ(svc->lanes().stats().long_waiting, n) << "every one waits for the long slot";
  busy.release();
  for (auto &c : clients) c.join();
  EXPECT_EQ(served, n);
  const auto s = svc->stats();
  EXPECT_EQ(s.lanes.long_queue_full, 0u);
  EXPECT_EQ(s.lanes.long_admitted, static_cast<uint64_t>(n));
  EXPECT_EQ(s.cache_misses, static_cast<uint64_t>(n));
}

// Waits until `n` requests wait for another request's compile.
bool seated(GrammarCompilerService &svc, int n) {
  const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (svc.lanes().stats().seated != n) {
    if (std::chrono::steady_clock::now() > give_up) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}

// Waits until `n` requests wait for another request's compile that has no
// place in the queue yet: they take no seat before it has one.
bool waiting_for_place(GrammarCompilerService &svc, int n) {
  const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (svc.stats().waiting_for_place != n) {
    if (std::chrono::steady_clock::now() > give_up) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}

// Distinct long-lane constraints arrive at once, three times the share of HTTP
// workers that slow requests get with no time limit (rule 8). Past the share
// each may wait short_run_limit for a slot. When the lane drains in that time
// all are served. When no slot frees in time, the ones past the share are
// refused, and so are the requests that wait for those compiles: they do not
// start them over.
TEST(GrammarCompileLaneChoice, LongCompilesPastTheShareWaitAtMostShortRunLimit) {
  const int share = 4, n = 3 * share;
  // Ordinary schemas whose pattern puts them in the long lane, each a little different.
  auto schema = [](int i) {
    const std::string note = "\"note_" + std::to_string(i) + "\"";
    return spec_of(GrammarSpec::Kind::kJsonSchema,
                   "{\"type\":\"object\",\"properties\":{\"id\":{\"type\":\"string\",\"pattern\":\"^.{0,12}$\"}," + note +
                       ":{\"type\":\"string\"}},\"required\":[\"id\"," + note + "]}");
  };
  for (const bool in_time : {true, false}) {
    SCOPED_TRACE(in_time ? "the lane drains in time" : "no slot frees in time");
    // 16 threads, 8 kept for /health: slow requests get 4 of the 8 others.
    GrammarCompilerOptions o = GrammarCompilerOptions::derive(4).within_http_workers(16, 8);
    o.short_run_limit_ms = in_time ? 60000 : 1000;
    auto svc = fixture_service(o);
    ASSERT_EQ(svc->compile_lane(schema(0)), CompileLane::kLong);
    auto busy = svc->hold_compile_slots_for_test();
    std::atomic<int> held{0}, served{0}, refused{0};
    auto send = [&](int i) {
      const int now = ++held;
      try {
        if (svc->compile(schema(i), 0, 0, now)) ++served;
      } catch (const GrammarCompileBusy &) {
        ++refused;
      } catch (const std::exception &e) {
        ADD_FAILURE() << e.what();
      }
    };
    const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    auto until = [&](const auto &done) {
      while (!done(svc->stats()) && std::chrono::steady_clock::now() < give_up)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    };
    std::vector<std::thread> clients;
    // The first `share` one by one, so they hold the places inside the share.
    for (int i = 0; i < share; ++i) {
      clients.emplace_back(send, i);
      until([&](const GrammarCompilerService::Stats &s) { return s.lanes.long_waiting == i + 1; });
    }
    for (int i = share; i < n; ++i) clients.emplace_back(send, i);
    until([&](const GrammarCompilerService::Stats &s) {
      return s.lanes.long_waiting == n || s.lanes.long_queue_full > 0;
    });
    auto s = svc->stats();
    EXPECT_EQ(s.lanes.long_waiting, n) << "every one has a place";
    EXPECT_EQ(s.lanes.long_past_share, static_cast<uint64_t>(n - share));
    // Requests for a constraint whose compile waits past the share.
    for (int j = 0; j < 3; ++j) clients.emplace_back(send, n - 1);
    EXPECT_TRUE(seated(*svc, 3));
    if (in_time) {
      busy.release();
      for (auto &c : clients) c.join();
      EXPECT_EQ(served, n + 3);
      EXPECT_EQ(refused, 0);
    } else {
      until([&](const GrammarCompilerService::Stats &st) {
        return st.lanes.long_queue_full == static_cast<uint64_t>(n - share);
      });
      EXPECT_EQ(svc->lanes().stats().long_waiting, share) << "the places inside the share still wait";
      busy.release();
      for (auto &c : clients) c.join();
      EXPECT_EQ(served, share);
      EXPECT_EQ(refused, n - share + 3);
    }
    s = svc->stats();
    EXPECT_EQ(s.cache_misses, static_cast<uint64_t>(n)) << "no compile started over";
    EXPECT_EQ(s.joined, 3u);
    EXPECT_EQ(s.lanes.long_queue_full, in_time ? 0u : static_cast<uint64_t>(n - share));
    EXPECT_EQ(s.lanes.long_admitted, static_cast<uint64_t>(in_time ? n : share));
    EXPECT_EQ(s.lanes.seated, 0);
  }
}

// Requests for one new long-lane constraint arrive while its leader is still
// with the gate. They wait with no seat until the leader has its place, so their
// seats cannot fill the share of rule 8 first and leave no room for it.
TEST(GrammarCompileLaneChoice, TheLeaderOfANewLongCompileIsNotRefusedByItsOwnJoiners) {
  // 16 threads, 8 kept for /health: slow requests get 4 of the 8 others.
  auto svc = fixture_service(GrammarCompilerOptions::derive(4).within_http_workers(16, 8));
  const GrammarSpec burst = spec_of(GrammarSpec::Kind::kRegex, "^[a-z]{1,160}$");
  ASSERT_EQ(svc->compile_lane(burst), CompileLane::kLong);
  const int n = 12;
  CompileGate gate;
  gate.admit = [&](const CompileRequest &) {
    // The leader stays here until every other request waits for its compile.
    EXPECT_TRUE(waiting_for_place(*svc, n - 1));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_EQ(svc->lanes().stats().seated, 0);
    return CompileVerdict();
  };
  svc->set_compile_gate(gate);
  std::atomic<int> held{0}, served{0}, refused{0};
  std::vector<std::thread> clients;
  for (int i = 0; i < n; ++i)
    clients.emplace_back([&] {
      const int now = ++held;
      try {
        if (svc->compile(burst, 0, 0, now)) ++served;
      } catch (const GrammarCompileBusy &) {
        ++refused;
      } catch (const std::exception &e) {
        ADD_FAILURE() << e.what();
      }
    });
  for (auto &c : clients) c.join();
  EXPECT_EQ(served, n);
  EXPECT_EQ(refused, 0);
  const auto s = svc->stats();
  EXPECT_EQ(s.cache_misses, 1u) << "one estimate, one compile";
  EXPECT_EQ(s.joined, static_cast<uint64_t>(n - 1));
  EXPECT_EQ(s.lanes.long_queue_full, 0u);
  EXPECT_EQ(s.lanes.long_past_share, 0u);
  EXPECT_EQ(s.waiting_for_place, 0);
}

// Requests for one long-lane constraint arrive at once, more of them than the
// share of HTTP workers that slow requests get (rule 8). They add no compile,
// and nothing shows yet that this compile is slow: all of them wait for it.
// Requests that join the same compile once it has had its place for
// short_run_limit are held to the share again.
TEST(GrammarCompileLaneChoice, RequestsThatJoinANewLongCompileAllWait) {
  const GrammarSpec burst = spec_of(GrammarSpec::Kind::kRegex, "^[a-z]{1,160}$");
  for (const bool fresh : {true, false}) {
    SCOPED_TRACE(fresh ? "the compile is new" : "the compile had its place for short_run_limit");
    // 16 threads, 8 kept for /health: slow requests get 4 of the 8 others.
    GrammarCompilerOptions o = GrammarCompilerOptions::derive(4).within_http_workers(16, 8);
    // Fresh: nothing in this test may look old. Old: everything does at once.
    o.short_run_limit_ms = fresh ? 60000 : 1;
    auto svc = fixture_service(o);
    ASSERT_EQ(svc->lanes().options().http_workers, 8);
    const int share = 4;
    ASSERT_EQ(svc->compile_lane(burst), CompileLane::kLong);
    auto busy = svc->hold_compile_slots_for_test();
    std::atomic<int> held{0}, served{0}, refused{0};
    auto send = [&] {
      const int now = ++held;
      try {
        if (svc->compile(burst, 0, 0, now)) ++served;
      } catch (const GrammarCompileBusy &) {
        ++refused;
      } catch (const std::exception &e) {
        ADD_FAILURE() << e.what();
      }
    };
    std::vector<std::thread> clients;
    clients.emplace_back(send); // the leader: one long place
    const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (svc->lanes().stats().long_waiting != 1 && std::chrono::steady_clock::now() < give_up)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    ASSERT_EQ(svc->lanes().stats().long_waiting, 1);
    if (!fresh) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const int joiners = 3 * share;
    for (int i = 0; i < joiners; ++i) clients.emplace_back(send);
    const int expect_seated = fresh ? joiners : share - 1;
    EXPECT_TRUE(seated(*svc, expect_seated));
    while (served + refused + svc->lanes().stats().seated < joiners && std::chrono::steady_clock::now() < give_up)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    busy.release();
    for (auto &c : clients) c.join();
    EXPECT_EQ(served, 1 + expect_seated);
    EXPECT_EQ(refused, joiners - expect_seated);
    const auto s = svc->stats();
    EXPECT_EQ(s.cache_misses, 1u) << "one compile";
    EXPECT_EQ(s.lanes.long_queue_full, static_cast<uint64_t>(joiners - expect_seated));
    EXPECT_EQ(s.lanes.seated, 0);
  }
}

// Equal requests for a constraint that was not compiled yet wait for one
// compile, and take one place in the queue. The pools are what serve.py gives
// 64, 128 and 256 rows.
TEST(GrammarCompileLaneChoice, ABurstOfOneNewConstraintIsOneCompile) {
  struct Server { int http, rows; };
  for (const Server server : {Server{256, 64}, Server{264, 128}, Server{520, 256}}) {
    SCOPED_TRACE(server.rows);
    const int rows = server.rows;
    // A long queue of one place: the queue alone would refuse all but one of
    // them if each took a place.
    GrammarCompilerOptions o = GrammarCompilerOptions::derive(16).within_http_workers(server.http, 8);
    o.max_long_waiting = 1;
    auto svc = fixture_service(o);
    const GrammarSpec burst = spec_of(GrammarSpec::Kind::kRegex, "^[a-z]{1,160}$");
    ASSERT_EQ(svc->compile_lane(burst), CompileLane::kLong);
    const GrammarSpec wrong = spec_of(GrammarSpec::Kind::kEbnf, "root ::= missing_rule");
    auto busy = svc->hold_compile_slots_for_test();
    std::atomic<int> held{0}; // HTTP workers in use, as HttpServer::in_flight() counts them
    auto send = [&](const GrammarSpec &spec, uint64_t deadline = 0) {
      struct Worker {
        std::atomic<int> *n;
        ~Worker() { --*n; }
      } worker{&held};
      const int now = ++held;
      return svc->compile(spec, deadline, 0, now);
    };
    std::atomic<int> served{0}, rejected{0}, quick{0};
    std::mutex mu;
    std::set<std::shared_ptr<tnd::GrammarState>> matchers;
    std::set<std::string> reasons;
    std::vector<std::thread> clients;
    for (int i = 0; i < rows; ++i)
      clients.emplace_back([&] {
        try {
          auto state = send(burst);
          std::lock_guard<std::mutex> lk(mu);
          matchers.insert(std::move(state));
          ++served;
        } catch (const std::exception &e) {
          ADD_FAILURE() << e.what();
        }
      });
    for (int i = 0; i < 4; ++i)
      clients.emplace_back([&] {
        try {
          send(wrong);
          ADD_FAILURE() << "compiled";
        } catch (const GrammarCompileTimeout &e) {
          ADD_FAILURE() << e.what();
        } catch (const GrammarCompileError &e) {
          std::lock_guard<std::mutex> lk(mu);
          reasons.insert(e.what());
          ++rejected;
        }
      });
    EXPECT_TRUE(seated(*svc, rows - 1 + 3));
    // Quick requests, each for another constraint, are not kept out by those.
    for (int i = 0; i < 8; ++i)
      clients.emplace_back([&, i] {
        try {
          if (send(spec_of(GrammarSpec::Kind::kRegex, "(quick|" + std::to_string(i) + ")"))) ++quick;
        } catch (const std::exception &e) {
          ADD_FAILURE() << e.what();
        }
      });
    // A joiner keeps its own deadline; the compile it waited for goes on.
    EXPECT_THROW(send(wrong, tnd::server::now_ns() + 50 * 1000000ull), GrammarCompileTimeout);
    const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (svc->lanes().stats().short_waiting != 1 + 8 && std::chrono::steady_clock::now() < give_up)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    auto s = svc->stats();
    EXPECT_EQ(s.lanes.long_waiting, 1) << "a joiner takes no place";
    EXPECT_EQ(s.lanes.short_waiting, 1 + 8);
    EXPECT_LE(held, svc->lanes().options().http_workers) << "/health keeps its workers";
    busy.release();
    for (auto &c : clients) c.join();
    EXPECT_EQ(served, rows);
    EXPECT_EQ(quick, 8);
    EXPECT_EQ(matchers.size(), static_cast<size_t>(rows)) << "each request has a matcher of its own";
    EXPECT_EQ(rejected, 4);
    EXPECT_EQ(reasons.size(), 1u) << "every joiner gets the error the compile ended with";
    s = svc->stats();
    EXPECT_EQ(s.cache_misses, 2u + 8u);
    EXPECT_EQ(s.joined, static_cast<uint64_t>(rows) - 1 + 3 + 1);
    EXPECT_EQ(s.cache_hits, 0u);
    EXPECT_EQ(s.lanes.long_admitted + s.lanes.short_admitted, 2u + 8u);
    EXPECT_EQ(s.lanes.short_queue_full + s.lanes.long_queue_full, 0u);
    EXPECT_EQ(s.lanes.seated, 0);
    EXPECT_NE(svc->prometheus("").find("tnd_grammar_compile_cache_lookups_total{result=\"joined\"} " +
                                       std::to_string(rows + 3) + "\n"),
              std::string::npos);
  }
}

// The leader gives up for reasons of its own: the gate refuses its owner. Nobody
// who waited for it is refused; the first of them compiles. Then deadlines pass,
// the new leader's too if it has one, and the compile keeps its place in the queue
// for the one that still waits. And the bound on joiners.
TEST(GrammarCompileLaneChoice, WhenTheLeaderGivesUpAJoinerTakesOver) {
  auto svc = fixture_service(GrammarCompilerOptions::derive(4).within_http_workers(16, 8));
  const GrammarSpec spec = spec_of(GrammarSpec::Kind::kRegex, "(take|over)");
  const uint64_t ms = 1000000ull;
  CompileGate gate;
  gate.admit = [&](const CompileRequest &r) {
    CompileVerdict v;
    if (r.owner == 13) { // refused once three others wait for this compile (no seat before its place)
      EXPECT_TRUE(waiting_for_place(*svc, 3));
      EXPECT_EQ(svc->lanes().stats().seated, 0);
      v.action = CompileVerdict::Action::kRefuse;
    }
    return v;
  };
  svc->set_compile_gate(gate);
  auto busy = svc->hold_compile_slots_for_test();
  std::thread refused([&] { EXPECT_THROW(svc->compile(spec, 0, 13), GrammarCompileRefused); });
  // The refused owner must lead: its compile is in flight once it was counted as a miss.
  const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (svc->stats().cache_misses != 1 && std::chrono::steady_clock::now() < give_up)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  std::atomic<int> served{0}, timed_out{0};
  std::vector<std::thread> others;
  // Whichever of the three leads next, the ones with a deadline time out, and the
  // last one is served.
  for (uint64_t wait_ms : {uint64_t{300}, uint64_t{600}, uint64_t{0}})
    others.emplace_back([&, wait_ms] {
      try {
        if (svc->compile(spec, wait_ms == 0 ? 0 : tnd::server::now_ns() + wait_ms * ms, 8)) ++served;
      } catch (const GrammarCompileBusy &e) {
        ADD_FAILURE() << "a joiner got its leader's refusal: " << e.what();
      } catch (const GrammarCompileTimeout &) {
        ++timed_out;
      }
    });
  refused.join();
  others[0].join();
  others[1].join();
  EXPECT_EQ(timed_out, 2);
  EXPECT_EQ(served, 0);
  auto s = svc->stats();
  EXPECT_EQ(s.cache_misses, 2u) << "the compile did not start over";
  EXPECT_EQ(s.lanes.short_waiting, 1);
  EXPECT_EQ(s.lanes.gave_up, 0u);
  // 16 HTTP workers, 8 of them kept for /health. A quick request waits like a
  // request with no grammar, however many workers are held: the 9th and the
  // 17th wait too. (Until 2026-12-26 the 9th got a 503.)
  const int seated_before = svc->lanes().stats().seated;
  std::vector<std::thread> joiners;
  for (int held : {8, 9, 17})
    joiners.emplace_back([&, held] { EXPECT_NE(svc->compile(spec, 0, 0, held), nullptr); });
  while (svc->lanes().stats().seated != seated_before + 3 && std::chrono::steady_clock::now() < give_up)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  EXPECT_EQ(svc->lanes().stats().seated, seated_before + 3);
  busy.release();
  others[2].join();
  for (auto &j : joiners) j.join();
  EXPECT_EQ(served, 1);
  EXPECT_EQ(svc->lanes().stats().seated, 0);
  EXPECT_EQ(svc->lanes().stats().short_queue_full, 0u);
}

} // namespace
