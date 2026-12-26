#include "csrc/server/grammar_cost.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdio>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace tnd {
namespace server {

namespace {

using nlohmann::json;

constexpr double kSaturated = 1e18;
constexpr uint32_t kFirstAboveAscii = 0x80, kLastCodePoint = 0x10FFFF;

// NaN saturates too: a cost that is not a number must refuse, not pass every limit.
double sat(double v) { return v > kSaturated || std::isnan(v) ? kSaturated : v; }

// ---- The fitted model --------------------------------------------------------
//
// Every constant below is fitted to calibration runs: XGrammar v0.2.9, Qwen2.5's
// 152,064-token vocabulary, one compile thread, CPU time on an Apple M-series laptop.
// The same compile measured between 144 and 376 ms from one run to the next on that
// machine, so no constant is better than a factor of 3. Run
// tests/bench_server_grammar_compile_cost.cpp to measure them again.
//
// A run of L possibly-empty items of weight w costs kRunUnit * w * L^kRunPower.
// Over every family measured the time grew by 4.4 to 9.5 times per doubling of L:
// a power of 2.6 fits the long runs from above and the short ones within a factor
// of 1.3. kRunUnit sets the cost of 16 times `a?` to its compile time in the
// calibration run, in milliseconds.
constexpr double kRunPower = 2.6;
constexpr double kRunUnit = 28.0 / 1351.2; // 1351.2 = 16^2.6
// A run that required text follows costs this many times more. Runs apart by
// required text add up.
constexpr double kFollowedRun = 4.0;
// `(run)*` costs like a run of twice the items.
constexpr double kStarOfRun = 2.0;
// A required character class costs kClassUnit * w. An optional copy inside
// `x{m,n}` costs kCountedUnit * w. XGrammar writes a repeat out up to 128 copies
// and counts above that; the time stops growing near 256 copies.
constexpr double kClassUnit = 0.26;
constexpr double kCountedUnit = 0.4;
constexpr double kRepeatPlateau = 256;
// One literal character.
constexpr double kLiteralUnit = 0.007;
// A JSON schema's `pattern` goes through a different XGrammar path (one
// automaton for the string). A repeat of up to 128 copies costs there what it
// costs in a regex. Above 128 the automaton counts instead of writing the copies
// out, and the repeat is cheap: such a repeat costs kPatternCountedUnit * w. 128
// is XGrammar's kUnzipThreshold (grammar_functor.cc). A pattern's runs cost what
// a regex's cost.
constexpr double kPatternCountedUnit = 2.0;
// A counted repeat of a class that holds non-ASCII characters, followed at
// once by one literal character outside the class, is cheap at any count. It is
// the usual way to write a bounded field or line (`^[^\n]{0,120}\n$`,
// `^[^.!?]{1,200}\.$`), so it must not add up to a refusal. Not so when the next
// character is in the class, when a class follows, for an ASCII class, or in a
// JSON schema's `pattern`.
constexpr double kDelimitedRepeatUnit = 0.5;
// A counted repeat of a group that may be empty costs one copy when nothing
// optional stands before it. Straight after an optional item it costs what a run
// of its copies costs, each copy weighing what the items before it weigh, and
// more before required text. Another repeat before it does not count as an item
// before it.
constexpr int32_t kUnzipThreshold = 128;
// A counted repeat whose copies can end in more than one place (`(\S+\s?){0,16}`,
// `(.+){0,8}`: a copy ends in an unbounded or a variable-length piece), straight
// after an optional item and before required text, costs
// kAmbiguousRepeatUnit * (the optional item's weight) * (the weight of what a copy
// starts with) * copies. The time stops growing near 64 copies. A fixed count
// costs a quarter, `+` or `*` about two copies. None of it without all three
// parts, or with copies that end in one place. The product of the two weights is
// too high for a narrow optional item and never refuses one.
constexpr double kAmbiguousRepeatUnit = 0.2;
constexpr double kAmbiguousPlateau = 64;
constexpr double kAmbiguousFixedShare = 0.25;
constexpr double kAmbiguousUnboundedCopies = 2;
// What can follow a blank decides what the blank costs. XGrammar walks every
// token from every item of a row, byte by byte, and stops at the first byte the
// row cannot take. 53,021 of Qwen2.5's 151,643 tokens start with a space, and
// all but 223 of those go on with a character that is not white space. In
// `\s?\s?\s?-` or `\s?(clause1 .*)?\s?(clause2 .*)?` nearly all of them stop at
// their second byte.
// So a blank's weight is multiplied by the share below, summed over the
// characters that can come after it, at most 1. A row that reaches the end of
// its rule keeps the full weight, because the tokens that leave the rule are
// checked one by one. `[a-z]` alone gives the full weight, and one letter its
// share of the 28,714 tokens that go on with a-z. Everything else gets its share
// of all 53,021: 30 % go on with A-Z, 12 % above ASCII, 2.9 % with a digit or
// punctuation, 0.4 % with a second space. The two tables are those counts on
// Qwen2.5, a to z and A to Z; no other vocabulary was counted.
constexpr std::array<int, 26> kLowerAfterSpace = {1903, 1329, 2717, 1826, 1332, 1142, 967,  874, 1234,
                                                  266,  457,  883,  1488, 813,  724,  2263, 169, 1534,
                                                  2958, 1586, 585,  627,  658,  67,   174,  138};
constexpr std::array<int, 26> kUpperAfterSpace = {1060, 929, 1429, 816,  639, 653, 592,  595, 574,
                                                  293,  304, 641,  1015, 502, 344, 1106, 130, 822,
                                                  1519, 831, 286,  327,  437, 57,  96,   70};
constexpr double kLowerAfterSpaceTokens = 28714;
constexpr double kAfterSpaceTokens = 53021;
constexpr double kLetterAfterBlank = 1.0 / 26; // a letter whose name is not known
constexpr double kOtherAfterBlank = 0.12;
constexpr double kSignAfterBlank = 0.029 / 42;
constexpr double kSpaceAfterBlank = 0.004;
// ` *` and `( )*` are not a loop on one state, as `[ ]*` and `\s*` are: XGrammar
// writes a rule that names itself, and a token of 80 spaces (Qwen2.5 has 86
// tokens of spaces only) walks the whole row at every byte. Such a blank costs
// 0.33 to 0.45 of what the full weight gives.
constexpr double kRepeatedSpaceAfterBlank = 0.42;
// A row inside a group that may be empty: the tokens that leave the group after
// a blank are checked one by one against what follows it, about 0.08 of the full
// weight more than without the group.
constexpr double kGroupEndAfterBlank = 0.08;
// XGrammar settles a token that leaves an item against what can follow the item. At
// the end of a rule it does not know what follows, and an optional group is a rule of
// its own. So each optional item of such a row pays for the tokens that go on past its
// last character: kEndUnit * (the last character's weight) * items^kEndPower.
// - An item that can end in two places pays for both, and one that can start in two
//   places pays twice.
// - Only what is written in the item itself counts. An item that ends in a group, a
//   repeat or another rule leaves through that, as `(a ?)?` and `("a" ws)?` do. A loop
//   on a class is part of the item, as in `(a\s*)?` and `(a[^\n]*)?`. It pays for the
//   tokens that start with a blank and do not stay in the loop.
// - With text after the row only the blanks pay, by what can follow them (above).
// - In a schema's `pattern` nothing pays.
constexpr double kEndUnit = 0.0282;
constexpr double kEndPower = 2.3;
// Words that may be left out, behind an item that ends in a blank: a token such as
// ` the` leaves the item and can then be split over every `([a-z]+)?` that follows in
// the row. Each such item pays kWordRowUnit * (the word items behind it)^kWordRowPower
// when text follows the row. `[a-z]*` or `(the)?` in its place pays nothing, nor does
// `(,\n)?`. Other forms:
// - A word that ends in text of its own, `([a-z]+ )?`, counts kClosedWord.
// - A word group inside another optional group, `(([a-z]+)?)?`, counts kNestedWord.
// - What the item ends in: a class beside the space, as `(a[^a-z])?` and `(a.)?`,
//   counts kLooseClass of its weight, and a loop on a class, as `(a[^a-z]*)?`,
//   counts kLooseLoop.
constexpr double kWordRowUnit = 30;
constexpr double kWordRowPower = 1.5;
constexpr double kClosedWord = 0.26;
constexpr double kNestedWord = 0.4;
constexpr double kLooseClass = 0.3;
constexpr double kLooseLoop = 0.6;
// `(, [a-z]{1,3})?`: a token such as ` them` is longer than the count, and leaves the
// item. The last class pays this share of its weight at the end of a rule.
constexpr double kCountedEnd = 0.5;
// `/*`, `#*`, `\**` and `-*`: a loop on one of these signs, written as a character and
// not as a class, weighs this much, because Qwen2.5 has tokens of up to 96 of them in
// a row and each byte walks the whole row. `=*`, `_*` and `[/]*` need none.
constexpr double kSignLoopWeight = 16;
// Fixed text of n characters keeps about this share of the tokens per further
// character: ` s` starts 2,958 tokens, ` st` 462, ` str` fewer.
constexpr double kFixedTextDecay = 0.25;
// A schema's `pattern` and the EBNF macro Regex("...") become one automaton (a
// regex becomes rules, one per group). There a loop that an optional group ends
// with, as in `(note: .+)?(tag: .+)?`, can be left at every character, so every
// byte of every token is tried against the loop and against every item after it.
// Each pair of a loop and a later item costs
// kOpenTailUnit * (the loop's weight)^kOpenTailPower * (the copies the loop can be
// left at). Digits have no weight here. None of it when text follows the loop
// inside the group, as in `(note: .+\n)?`. The first optional item after a loop
// is free: a bounded line with an optional end, `^.{1,100}(\.|!|\?)?$`. A second
// one is not.
constexpr double kOpenTailUnit = 1.5;
constexpr double kOpenTailPower = 0.62;
// Above kUnzipThreshold copies the automaton counts them, and such a loop costs
// about this share of an unbounded one.
constexpr double kOpenTailCounted = 0.25;
// Few tokens stay in a loop that takes at most half of the lower-case letters:
// upper-case tokens are short, and a token of blanks or signs only is rare. Such
// a loop counts the first share below, and a blank counts in it only beside a
// letter. Written out as copies it costs more for each, the second share.
constexpr size_t kFewLowerLetters = 13;
constexpr double kOpenTailNoWords = 0.07;
constexpr double kOpenTailNoWordsCounted = 0.3;
// Loops over the space, each a rule of its own (` +`, ` *`, `( +)?`), with required blanks
// between them: Qwen2.5 has tokens of up to 86 spaces, and each walks the whole row. The
// row costs kSpaceLoopUnit * (the loops * the required blanks)^(kSpaceLoopPower / 2). A
// single optional blank counts as a loop beside one. An optional item that ends in a
// blank counts as kBlankEndPairs required ones. Without the required blank, or written
// as a class (`\s+`), the loops are cheap.
constexpr double kSpaceLoopUnit = 0.35;
constexpr double kSpaceLoopPower = 2.6;
constexpr double kBlankEndPairs = 3.5;
// The same inside optional groups, a loop and a required blank in each: a row of n groups
// costs kSpaceGroupUnit * n * (the loops in all)^2. Every other optional item of a group
// counts kSpaceGroupItem of a loop, and a loop behind the last required blank
// kSpaceGroupLast.
constexpr double kSpaceGroupUnit = 1.33;
constexpr double kSpaceGroupItem = 0.27;
constexpr double kSpaceGroupLast = 0.6;
// The other characters of an item that ends in such a loop (kOpenTailUnit) pay too: each
// class and each optional blank is a state of the automaton, and a token walks from it
// into every later loop. Each pair of a state and a later loop costs kOpenStateUnit *
// (the class's weight)^kOpenTailPower * sqrt(the loop's weight as above, in units of
// `[a-z]+`).
constexpr double kOpenStateUnit = 0.6;
// The least a blank weighs: `\s?` before a `-` measured 0.23 of the full weight at
// 32 items and 0.27 at 64. Every other item weighs at least 1 (item_weight).
constexpr double kLeastItemWeight = 0.3;
// Every character above ASCII (item_weight, below).
constexpr double kWeightAboveAscii = 6.7;
// A character-class escape or a group name is this long at most; a longer one
// makes the text unreadable instead of being scanned again and again.
constexpr size_t kMaxNameBytes = 256;
// A character set keeps at most this many ranges above ASCII; the two closest
// are joined past it.
constexpr size_t kMaxOtherRanges = 32;

// ---- Which characters an item can start with ---------------------------------

struct CharSet {
  std::bitset<128> ascii;
  // Code points above 127: sorted ranges that do not touch.
  std::vector<std::pair<uint32_t, uint32_t>> other;
  void add(uint32_t lo, uint32_t hi) {
    if (lo > hi) std::swap(lo, hi);
    hi = std::min(hi, kLastCodePoint);
    for (uint32_t c = lo; c <= hi && c < 128; ++c) ascii.set(c);
    if (hi >= kFirstAboveAscii) add_other(std::max(lo, kFirstAboveAscii), hi);
  }
  void negate() {
    ascii.flip();
    std::vector<std::pair<uint32_t, uint32_t>> rest;
    uint32_t next = kFirstAboveAscii;
    for (const auto &r : other) {
      if (r.first > next) rest.emplace_back(next, r.first - 1);
      next = r.second + 1;
    }
    if (next <= kLastCodePoint) rest.emplace_back(next, kLastCodePoint);
    other = std::move(rest);
  }
  void unite(const CharSet &o) {
    ascii |= o.ascii;
    for (const auto &r : o.other) add_other(r.first, r.second);
  }
  static CharSet all() {
    CharSet s;
    s.negate();
    return s;
  }
  // ASCII case-insensitive matching (`(?i)`): a letter brings its other case.
  void fold_case() {
    for (int c = 'a'; c <= 'z'; ++c) {
      if (ascii.test(static_cast<size_t>(c)) || ascii.test(static_cast<size_t>(c - 32))) {
        ascii.set(static_cast<size_t>(c));
        ascii.set(static_cast<size_t>(c - 32));
      }
    }
  }
  bool has_other() const { return !other.empty(); }
  // Characters in the set, saturating: only "one or more than one" is asked.
  double size() const {
    double n = static_cast<double>(ascii.count());
    for (const auto &r : other) n += double(r.second) - double(r.first) + 1;
    return n;
  }

private:
  void add_other(uint32_t lo, uint32_t hi) {
    // Insert, then join every range the new one touches.
    auto it = std::lower_bound(other.begin(), other.end(), std::make_pair(lo, hi));
    it = other.insert(it, {lo, hi});
    if (it != other.begin() && std::prev(it)->second + 1 >= it->first) --it;
    while (std::next(it) != other.end() && it->second + 1 >= std::next(it)->first) {
      it->second = std::max(it->second, std::next(it)->second);
      other.erase(std::next(it));
    }
    while (other.size() > kMaxOtherRanges) { // join the two closest: the set only grows
      size_t best = 0;
      for (size_t i = 1; i + 1 < other.size(); ++i)
        if (other[i + 1].first - other[i].second < other[best + 1].first - other[best].second) best = i;
      other[best].second = other[best + 1].second;
      other.erase(other.begin() + static_cast<std::ptrdiff_t>(best) + 1);
    }
  }
};

// ---- The grammar, as a flat list of nodes -------------------------------------
//
// A node's children are always created before it, so one pass over the list in
// order sees every child before its parent. No function below recurses.

enum class Kind : uint8_t {
  kEmpty,  // matches nothing but the empty string
  kChars,  // `count` characters in a row; the first is one of `set`
  kOpaque, // a construct this reader does not model: not empty, starts with anything
  kSeq,
  kAlt,
  kRepeat, // kids[0], lo..hi times; hi < 0: no upper bound
  kRef,    // an EBNF rule, by index
};

struct Node {
  Kind kind = Kind::kEmpty;
  int32_t lo = 1, hi = 1;
  int32_t ref = -1;
  int32_t set = -1; // index into sets
  int32_t first_kid = 0, num_kids = 0; // into kid_ids
  double count = 1;
  uint32_t last = 0, before_last = 0; // kChars with count > 1: how the text ends
  bool bracket = false;   // kChars: written as a class, `[ ]` or `\\s`, not as a character
  bool automaton = false; // read from a schema's `pattern` or a Regex macro (kOpenTailUnit)
  double escapes = 0; // kChars: of its characters, those that JSON writes with a backslash
};

struct Rule {
  std::string name;
  int32_t body = -1;
};

struct Ast {
  std::vector<Node> nodes;
  std::vector<int32_t> kid_ids;
  std::vector<CharSet> sets;
  std::vector<Rule> rules; // EBNF; a regex has one unnamed rule
  bool readable = true;
  bool automaton = false; // what is read now goes into one automaton

  int32_t add(Node n) {
    n.automaton = automaton;
    nodes.push_back(n);
    return static_cast<int32_t>(nodes.size() - 1);
  }
  int32_t empty() { return add(Node{}); }
  int32_t chars(const CharSet &s, double count = 1) {
    Node n;
    n.kind = Kind::kChars;
    n.set = static_cast<int32_t>(sets.size());
    n.count = count;
    sets.push_back(s);
    return add(n);
  }
  static bool needs_escape(uint32_t c) { return c < 0x20 || c == 0x7F || c == '"' || c == '\\'; }
  int32_t char_class(const CharSet &s) {
    bool all = !s.has_other() && s.ascii.any();
    for (uint32_t c = 0; c < 128; ++c) all = all && (!s.ascii.test(c) || needs_escape(c));
    const int32_t id = chars(s);
    nodes[static_cast<size_t>(id)].escapes = all;
    nodes[static_cast<size_t>(id)].bracket = true;
    return id;
  }
  int32_t text(const std::vector<uint32_t> &cps) {
    CharSet first;
    first.add(cps[0], cps[0]);
    const int32_t id = chars(first, static_cast<double>(cps.size()));
    nodes[static_cast<size_t>(id)].last = cps.back();
    return id;
  }
  int32_t opaque() {
    Node n;
    n.kind = Kind::kOpaque;
    return add(n);
  }
  int32_t ref(int32_t rule) {
    Node n;
    n.kind = Kind::kRef;
    n.ref = rule;
    return add(n);
  }
  int32_t repeat(int32_t kid, int32_t lo, int32_t hi) {
    Node n;
    n.kind = Kind::kRepeat;
    n.lo = lo;
    n.hi = hi;
    n.first_kid = static_cast<int32_t>(kid_ids.size());
    n.num_kids = 1;
    kid_ids.push_back(kid);
    return add(n);
  }
  int32_t group(Kind kind, const std::vector<int32_t> &kids) {
    if (kids.empty()) return empty();
    if (kids.size() == 1) return kids[0];
    Node n;
    n.kind = kind;
    n.first_kid = static_cast<int32_t>(kid_ids.size());
    n.num_kids = static_cast<int32_t>(kids.size());
    kid_ids.insert(kid_ids.end(), kids.begin(), kids.end());
    return add(n);
  }
};

// Both readers drive this: open a group, add items, `|`, close. Heap stack.
class Builder {
public:
  explicit Builder(Ast *ast) : ast_(ast) { stack_.emplace_back(); }
  void open() { stack_.emplace_back(); }
  bool can_close() const { return stack_.size() > 1; }
  void bar() {
    Frame &f = stack_.back();
    f.alts.push_back(ast_->group(Kind::kSeq, f.seq));
    f.seq.clear();
    f.last_is_literal_run = false;
  }
  // Ends the innermost group; the caller adds the returned node as an item.
  int32_t close() {
    bar();
    const int32_t id = ast_->group(Kind::kAlt, stack_.back().alts);
    stack_.pop_back();
    return id;
  }
  void item(int32_t id) {
    stack_.back().seq.push_back(id);
    stack_.back().last_is_literal_run = false;
  }
  // One more literal character. Literals in a row share one node.
  // `fold_case`: the text is matched without regard to ASCII case.
  void literal(uint32_t cp, bool fold_case = false) {
    Frame &f = stack_.back();
    if (!f.seq.empty() && f.last_is_literal_run) {
      Node &n = ast_->nodes[static_cast<size_t>(f.seq.back())];
      n.count += 1;
      n.before_last = n.last;
      n.last = cp;
      n.escapes += Ast::needs_escape(cp);
      return;
    }
    CharSet s;
    s.add(cp, cp);
    if (fold_case) s.fold_case();
    f.seq.push_back(ast_->chars(s));
    ast_->nodes.back().last = cp;
    ast_->nodes.back().escapes = Ast::needs_escape(cp);
    f.last_is_literal_run = true;
  }
  void end_literal_run() { stack_.back().last_is_literal_run = false; }
  // Wraps the last item. A quantifier after a literal run binds its last character.
  bool quantify(int32_t lo, int32_t hi) {
    Frame &f = stack_.back();
    if (f.seq.empty()) return false;
    Node &last = ast_->nodes[static_cast<size_t>(f.seq.back())];
    if (f.last_is_literal_run && last.count > 1) {
      const bool escape = Ast::needs_escape(last.last);
      last.escapes -= escape;
      last.count -= 1;
      last.last = last.before_last;
      // It gets the set of the run's first character, so the blank of `- ?` weighs what
      // the `-` does.
      const CharSet any_one = ast_->sets[static_cast<size_t>(last.set)];
      f.seq.push_back(ast_->chars(any_one));
      ast_->nodes.back().escapes = escape;
    }
    f.last_is_literal_run = false;
    f.seq.back() = ast_->repeat(f.seq.back(), lo, hi);
    return true;
  }
  size_t depth() const { return stack_.size(); }

private:
  struct Frame {
    std::vector<int32_t> alts, seq;
    bool last_is_literal_run = false;
  };
  Ast *ast_;
  std::vector<Frame> stack_;
};

// ---- Shared lexing ------------------------------------------------------------

int hex_value(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

// One UTF-8 character at s[i]; steps i past it. A stray byte counts as itself.
uint32_t next_utf8(std::string_view s, size_t *i) {
  const auto b = static_cast<unsigned char>(s[*i]);
  int extra = b >= 0xF0 ? 3 : b >= 0xE0 ? 2 : b >= 0xC0 ? 1 : 0;
  uint32_t cp = extra == 3 ? b & 0x07 : extra == 2 ? b & 0x0F : extra == 1 ? b & 0x1F : b;
  ++*i;
  while (extra-- > 0 && *i < s.size() && (static_cast<unsigned char>(s[*i]) & 0xC0) == 0x80)
    cp = (cp << 6) | (static_cast<unsigned char>(s[(*i)++]) & 0x3F);
  return cp;
}

// The UTF-8 bytes of one code point, appended to *out; next_utf8 reads them back
// as the same value. Any value next_utf8 returns (below 0x200000) round-trips.
void append_utf8(uint32_t cp, std::string *out) {
  if (cp < 0x80) {
    out->push_back(static_cast<char>(cp));
    return;
  }
  const int extra = cp < 0x800 ? 1 : cp < 0x10000 ? 2 : 3;
  static constexpr unsigned char kLead[] = {0, 0xC0, 0xE0, 0xF0};
  out->push_back(static_cast<char>(kLead[extra] | (cp >> (6 * extra))));
  for (int k = extra - 1; k >= 0; --k) out->push_back(static_cast<char>(0x80 | ((cp >> (6 * k)) & 0x3F)));
}

// The code point of the escape whose backslash is at s[*i]; steps past it.
// Only the value's rough place matters here (ASCII or not), so an escape
// XGrammar rejects reads as its own character.
uint32_t read_escape(std::string_view s, size_t *i) {
  ++*i; // the backslash
  if (*i >= s.size()) return '\\';
  const char c = s[(*i)++];
  auto hex = [&](size_t max_digits) {
    uint32_t v = 0;
    size_t n = 0;
    while (*i < s.size() && n < max_digits && hex_value(s[*i]) >= 0) {
      v = v < 0x1000000 ? v * 16 + static_cast<uint32_t>(hex_value(s[*i])) : 0x10FFFF;
      ++*i;
      ++n;
    }
    return std::min<uint32_t>(v, 0x10FFFF);
  };
  switch (c) {
  case 'n': return '\n';
  case 't': return '\t';
  case 'r': return '\r';
  case 'f': return '\f';
  case 'v': return '\v';
  case '0': return 0;
  case 'e': return 0x1B;
  case 'x': return hex(static_cast<size_t>(-1));
  case 'U': return hex(8);
  case 'u':
    if (*i < s.size() && s[*i] == '{') {
      ++*i;
      const uint32_t v = hex(6);
      if (*i < s.size() && s[*i] == '}') ++*i;
      return v;
    }
    return hex(4);
  case 'c':
    if (*i < s.size()) return static_cast<uint32_t>(s[(*i)++]) % 32;
    return 'c';
  default:
    --*i;
    return next_utf8(s, i);
  }
}

void add_class_escape(char c, CharSet *set) {
  CharSet e;
  switch (c) {
  case 'd': case 'D': e.add('0', '9'); break;
  case 'w': case 'W': e.add('a', 'z'); e.add('A', 'Z'); e.add('0', '9'); e.add('_', '_'); break;
  default: // s, S
    e.add('\t', '\r'); e.add(' ', ' '); e.add(0xA0, 0xA0); e.add(0x2000, 0x200A); e.add(0x3000, 0x3000);
    break;
  }
  if (c == 'D' || c == 'W' || c == 'S') e.negate();
  set->unite(e);
}

bool is_class_escape(char c) {
  return c == 'd' || c == 'D' || c == 'w' || c == 'W' || c == 's' || c == 'S';
}

// A character class whose `[` is at s[*i]; steps past its `]`. False: unclosed.
bool read_char_class(std::string_view s, size_t *i, CharSet *out) {
  ++*i;
  bool negated = false;
  if (*i < s.size() && s[*i] == '^') {
    negated = true;
    ++*i;
  }
  CharSet set;
  bool have_prev = false;
  uint32_t prev = 0;
  while (*i < s.size() && s[*i] != ']') {
    if (s[*i] == '\\' && *i + 1 < s.size() && is_class_escape(s[*i + 1])) {
      add_class_escape(s[*i + 1], &set);
      *i += 2;
      have_prev = false;
      continue;
    }
    if (s[*i] == '-' && have_prev && *i + 1 < s.size() && s[*i + 1] != ']') {
      ++*i;
      const uint32_t hi = s[*i] == '\\' ? read_escape(s, i) : next_utf8(s, i);
      set.add(prev, hi);
      have_prev = false;
      continue;
    }
    prev = s[*i] == '\\' ? read_escape(s, i) : next_utf8(s, i);
    set.add(prev, prev);
    have_prev = true;
  }
  if (*i >= s.size()) return false;
  ++*i;
  if (negated) set.negate();
  *out = set;
  return true;
}

int32_t clamp_count(int64_t v) { return static_cast<int32_t>(std::min<int64_t>(v, 1 << 30)); }

// A `#` comment whose `#` is at s[*i]: steps to the line end that ends it. XGrammar's
// EBNF lexer (EBNFLexer::Impl::ConsumeSpace) ends a comment at `\n` or at `\r`, so a
// carriage return alone ends it too.
void skip_comment(std::string_view s, size_t *i) {
  while (*i < s.size() && s[*i] != '\n' && s[*i] != '\r') ++*i;
}

// White space and `#` comments, as XGrammar's EBNF lexer skips them.
void skip_blank(std::string_view s, size_t *i) {
  while (*i < s.size()) {
    const char c = s[*i];
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
      ++*i;
    } else if (c == '#') {
      skip_comment(s, i);
    } else {
      break;
    }
  }
}

// `{n}`, `{n,}` or `{n,m}` whose `{` is at s[*i]; steps past its `}`.
// `ebnf`: the EBNF reader calls it. XGrammar's grammar parser lets line ends and
// `#` comments stand between the parts (`"a"{1,\n3}` and `"a"{1 # c\n,3}` compile);
// in a regex only spaces and tabs are skipped there.
bool read_repeat_range(std::string_view s, size_t *i, int32_t *lo, int32_t *hi, bool ebnf = false) {
  size_t p = *i + 1;
  auto skip_space = [&] {
    if (ebnf) {
      skip_blank(s, &p);
      return;
    }
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) ++p;
  };
  auto number = [&](int32_t *out) {
    int64_t v = 0;
    const size_t start = p;
    while (p < s.size() && s[p] >= '0' && s[p] <= '9') {
      v = std::min<int64_t>(v * 10 + (s[p] - '0'), int64_t{1} << 31);
      ++p;
    }
    *out = clamp_count(v);
    return p > start;
  };
  skip_space();
  if (!number(lo)) return false;
  skip_space();
  if (p < s.size() && s[p] == '}') {
    *hi = *lo;
  } else if (p < s.size() && s[p] == ',') {
    ++p;
    skip_space();
    if (p + 1 < s.size() && s[p] == '-' && s[p + 1] == '1') { // EBNF's `{n,-1}`
      p += 2;
      *hi = -1;
    } else if (!number(hi)) {
      *hi = -1;
    }
    skip_space();
    if (p >= s.size() || s[p] != '}') return false;
  } else {
    return false;
  }
  *i = p + 1;
  if (*hi >= 0 && *hi < *lo) *hi = *lo;
  return true;
}

// ---- The regex reader ---------------------------------------------------------
//
// XGrammar reads a regular expression with one of two parsers:
//   * `structured_outputs.regex`: regex_converter.cc;
//   * a JSON schema's `pattern` and the EBNF macro `Regex("...")`:
//     ParseRegexToIR in fsm_builder.cc.
// The second accepts four forms the first refuses: a leading `(?i)`, a
// lookahead `(?=...)` / `(?!...)` (skipped, it matches the empty string),
// `(?P<name>...)`, and the macro's `flags="i"`. This reader follows all of
// them for both paths: reading a form that XGrammar then refuses costs
// nothing, and not reading a form that XGrammar accepts leaves an expensive
// pattern with no estimate at all.

// The end of the lookahead group whose `(` is at s[open], as ParseRegexToIR
// skips it: a backslash hides the next character, a character class hides
// its brackets. npos: not closed.
size_t skip_lookahead(std::string_view s, size_t open) {
  int depth = 1;
  size_t j = open + 3; // past `(?=`
  while (j < s.size() && depth > 0) {
    if (s[j] == '\\') {
      j += 2;
      continue;
    }
    if (s[j] == '[') {
      ++j;
      if (j < s.size() && s[j] == '^') ++j;
      while (j < s.size() && s[j] != ']') j += s[j] == '\\' ? 2 : 1;
      if (j >= s.size()) return std::string_view::npos;
      ++j;
      continue;
    }
    if (s[j] == '(') ++depth;
    if (s[j] == ')') --depth;
    ++j;
  }
  return depth == 0 && j <= s.size() ? j : std::string_view::npos;
}

// Adds the regex as items of the builder's current group. False: not readable.
// `fold_case`: the caller knows the text is matched without regard to case
// (the macro's flags); a leading `(?i)` says the same.
bool read_regex(std::string_view s, Ast *ast, Builder *b, bool fold_case = false) {
  const size_t base_depth = b->depth();
  size_t i = 0;
  if (s.substr(0, 4) == "(?i)") {
    fold_case = true;
    i = 4;
  }
  while (i < s.size()) {
    const char c = s[i];
    if (c == '^' || c == '$') {
      b->end_literal_run();
      ++i;
    } else if (c == '[') {
      CharSet set;
      if (!read_char_class(s, &i, &set)) return false;
      if (fold_case) set.fold_case();
      b->end_literal_run();
      b->item(ast->char_class(set));
    } else if (c == '(') {
      b->end_literal_run();
      if (i + 2 < s.size() && s[i + 1] == '?' && (s[i + 2] == '=' || s[i + 2] == '!')) {
        const size_t end = skip_lookahead(s, i);
        if (end == std::string_view::npos) return false;
        b->item(ast->empty()); // an item: `(?=a)*` is a repeat of it
        i = end;
        continue;
      }
      ++i;
      b->open();
      if (i < s.size() && s[i] == '?') { // (?:  (?<name>  (?P<name>  ; the rest XGrammar refuses
        ++i;
        if (i + 1 < s.size() && s[i] == 'P' && s[i + 1] == '<') ++i;
        if (i < s.size() && s[i] == ':') {
          ++i;
        } else if (i < s.size() && s[i] == '<') {
          const size_t name_end = std::min(s.size(), i + kMaxNameBytes);
          while (i < name_end && s[i] != '>' && s[i] != '(' && s[i] != ')') ++i;
          if (i >= s.size() || s[i] != '>') return false;
          ++i;
        } else {
          return false;
        }
      }
    } else if (c == ')') {
      if (b->depth() <= base_depth) return false;
      const int32_t g = b->close();
      b->item(g);
      b->end_literal_run();
      ++i;
    } else if (c == '|') {
      b->bar();
      b->end_literal_run();
      ++i;
    } else if (c == '*' || c == '+' || c == '?' || c == '{') {
      int32_t lo = 0, hi = -1;
      if (c == '{') {
        if (!read_repeat_range(s, &i, &lo, &hi)) return false;
      } else {
        lo = c == '+' ? 1 : 0;
        hi = c == '?' ? 1 : -1;
        ++i;
      }
      if (!b->quantify(lo, hi)) return false;
      if (i < s.size() && s[i] == '?') ++i; // lazy: XGrammar ignores it
    } else if (c == '.') {
      b->end_literal_run();
      b->item(ast->char_class(CharSet::all()));
      ++i;
    } else if (c == '\\') {
      if (i + 1 >= s.size()) return false;
      if (is_class_escape(s[i + 1])) {
        CharSet set;
        add_class_escape(s[i + 1], &set);
        b->end_literal_run();
        b->item(ast->char_class(set));
        i += 2;
      } else {
        b->literal(read_escape(s, &i), fold_case);
      }
    } else {
      b->literal(next_utf8(s, &i), fold_case);
    }
  }
  return b->depth() == base_depth;
}

// ---- The EBNF reader (XGrammar's grammar_parser.cc) ---------------------------

bool name_char(char c, bool first) {
  return c == '_' || c == '-' || c == '.' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
         (!first && c >= '0' && c <= '9');
}

// A string literal whose `"` is at s[*i]: its characters, unescaped.
bool read_string(std::string_view s, size_t *i, std::vector<uint32_t> *out) {
  ++*i;
  while (*i < s.size() && s[*i] != '"' && s[*i] != '\n' && s[*i] != '\r')
    out->push_back(s[*i] == '\\' ? read_escape(s, i) : next_utf8(s, i));
  if (*i >= s.size() || s[*i] != '"') return false;
  ++*i;
  return true;
}

// A macro's `(...)` argument list, whose `(` is at s[*i]; steps past the `)` that
// closes it. Strings, character classes and `#` comments are skipped whole, as
// XGrammar's lexer reads them there (`TagDispatch(("<a>", b) # call b\n)` compiles,
// `stop_str=["]"]` is a lexer error) and as pass 1 of read_ebnf reads them
// everywhere. Before 2026-12-26 only strings were: `root ::= Regex(#) b ::= "x"` made
// pass 2 find a rule `b` that pass 1 had read as part of a comment, and the reader
// crashed the server.
bool skip_arguments(std::string_view s, size_t *i) {
  int depth = 0;
  while (*i < s.size()) {
    const char c = s[*i];
    if (c == '"') {
      std::vector<uint32_t> ignored;
      if (!read_string(s, i, &ignored)) return false;
      continue;
    }
    if (c == '[') {
      CharSet ignored;
      if (!read_char_class(s, i, &ignored)) return false;
      continue;
    }
    if (c == '#') {
      skip_comment(s, i);
      continue;
    }
    ++*i;
    if (c == '(') ++depth;
    if (c == ')' && --depth == 0) return true;
  }
  return false;
}

// A rule's attribute block, `[max_tokens=10, capture="x"]`, whose `[` is at
// s[*i]; steps past its `]`. XGrammar reads such a block on one line, with no
// `[` inside it (grammar_parser.cc). The scan stops at the first `[`, line end
// or kMaxNameBytes, so a text of many `name[` costs its length once.
bool skip_attributes(std::string_view s, size_t *i) {
  const size_t end = std::min(s.size(), *i + kMaxNameBytes);
  for (size_t p = *i + 1; p < end; ++p) {
    const char c = s[p];
    if (c == ']') {
      *i = p + 1;
      return true;
    }
    if (c == '[' || c == '\n' || c == '\r') return false;
    if (c == '"') {
      for (++p; p < end && s[p] != '"' && s[p] != '\n'; ++p)
        if (s[p] == '\\') ++p;
      if (p >= end || s[p] != '"') return false;
    }
  }
  return false;
}

// Is the name that ends at `after` a rule being defined (`name ::=`, or
// `name[attributes] ::=`)? Then *body is where its body starts, past the `::=`.
// Line ends and `#` comments may stand before the `::=`: XGrammar compiles
// `root\n  ::= "a"` and `root # the a: answer\n::= "a"` (2026-12-26). It wants an
// attribute block and its `::=` on one line; reading them on two only lets the
// estimate read a text that XGrammar then refuses.
bool defines_rule(std::string_view s, size_t after, size_t *body) {
  size_t p = after;
  if (p < s.size() && s[p] == '[' && !skip_attributes(s, &p)) return false;
  skip_blank(s, &p);
  if (s.substr(p, 3) != "::=") return false;
  *body = p + 3;
  return true;
}

void read_ebnf(std::string_view s, Ast *ast) {
  // Pass 1: the rule names, in order, so a body can refer to a later rule.
  // Both passes must find the same rules, so both skip strings, character
  // classes, comments and attribute blocks the same way.
  std::unordered_map<std::string, int32_t> index;
  for (size_t i = 0; i < s.size();) {
    skip_blank(s, &i);
    if (i >= s.size()) break;
    const char c = s[i];
    if (c == '"') {
      std::vector<uint32_t> ignored;
      if (!read_string(s, &i, &ignored)) { ast->readable = false; return; }
    } else if (c == '[') {
      CharSet ignored;
      if (!read_char_class(s, &i, &ignored)) { ast->readable = false; return; }
    } else if (name_char(c, true)) {
      const size_t start = i;
      while (i < s.size() && name_char(s[i], i == start)) ++i;
      size_t body = 0;
      if (defines_rule(s, i, &body)) {
        std::string name(s.substr(start, i - start));
        if (index.emplace(name, static_cast<int32_t>(ast->rules.size())).second)
          ast->rules.push_back(Rule{std::move(name), -1});
        // Past the attribute block: read as a character class, `[capture="]"]`
        // hid the rule after it from this pass and not from pass 2.
        i = body;
      }
    } else {
      ++i;
    }
  }
  if (ast->rules.empty()) { ast->readable = false; return; }

  // Pass 2: the bodies.
  Builder b(ast);
  int32_t current = -1;
  auto end_rule = [&] {
    if (current < 0) return true;
    if (b.depth() != 2) return false;
    ast->rules[static_cast<size_t>(current)].body = b.close();
    return true;
  };
  size_t i = 0;
  while (true) {
    skip_blank(s, &i);
    if (i >= s.size()) break;
    const char c = s[i];
    if (name_char(c, true)) {
      const size_t start = i;
      while (i < s.size() && name_char(s[i], i == start)) ++i;
      const std::string name(s.substr(start, i - start));
      size_t body = 0;
      if (defines_rule(s, i, &body)) {
        if (!end_rule()) { ast->readable = false; return; }
        i = body;
        // Pass 1 found this rule too, unless the two passes disagree about the
        // text before it. Then the text is not read: it must never index past
        // the rules.
        const auto it = index.find(name);
        if (it == index.end()) { ast->readable = false; return; }
        current = it->second;
        if (ast->rules[static_cast<size_t>(current)].body >= 0) current = -1; // defined twice: XGrammar refuses it
        if (current < 0) { ast->readable = false; return; }
        b.open();
        continue;
      }
      if (current < 0) { ast->readable = false; return; }
      b.end_literal_run();
      // XGrammar's parser (EBNFParser::ParseElement) reads these six names as
      // macros wherever they stand in a body, and wants a `(` next. White space,
      // line ends and comments may stand between: `Regex\n(...)` and
      // `Regex # c\n(...)` compile as the macro. Any other next token is
      // XGrammar's parser error, so the text is not read.
      const bool macro = name == "Regex" || name == "TagDispatch" || name == "Token" || name == "ExcludeToken" ||
                         name == "TokenTagDispatch" || name == "Substring";
      if (macro) {
        size_t p = i;
        skip_blank(s, &p);
        if (p >= s.size() || s[p] != '(' || (p + 1 < s.size() && s[p + 1] == '=')) { ast->readable = false; return; }
        const size_t args = p;
        if (!skip_arguments(s, &p)) { ast->readable = false; return; }
        i = p;
        if (name == "Regex") {
          // Regex("pattern", ...): the pattern is costed as a regex.
          size_t q = args + 1;
          skip_blank(s, &q);
          std::vector<uint32_t> cps;
          if (q < s.size() && s[q] == '"' && read_string(s, &q, &cps)) {
            // The string's characters, as UTF-8 again: the regex reader reads
            // them so.
            std::string pattern;
            for (uint32_t cp : cps) append_utf8(cp, &pattern);
            // `flags="i"`: without regard to case. Any `flags` is read so;
            // the wider set is the dearer one.
            const bool fold_case = s.substr(q, p - q).find("flags") != std::string_view::npos;
            b.open();
            ast->automaton = true;
            const bool read = read_regex(pattern, ast, &b, fold_case);
            if (!read) { ast->readable = false; return; }
            b.item(b.close());
            ast->automaton = false;
            continue;
          }
        }
        b.item(ast->opaque());
        continue;
      }
      // A name no rule defines is XGrammar's parser error ("Rule ... is not
      // defined"), so the text is not read. A reader that misses a macro, or a
      // rule, then refuses the text; it never costs the part it missed at 0.
      const auto it = index.find(name);
      if (it == index.end()) { ast->readable = false; return; }
      b.item(ast->ref(it->second));
      continue;
    }
    if (current < 0) { ast->readable = false; return; }
    if (c == '"') {
      std::vector<uint32_t> cps;
      if (!read_string(s, &i, &cps)) { ast->readable = false; return; }
      b.end_literal_run();
      if (cps.empty()) {
        b.item(ast->empty());
      } else {
        b.item(ast->text(cps));
      }
    } else if (c == '[') {
      CharSet set;
      if (!read_char_class(s, &i, &set)) { ast->readable = false; return; }
      b.end_literal_run();
      b.item(ast->char_class(set));
    } else if (c == '(') {
      // `(= ...)` is a lookahead: it constrains what follows the rule and
      // consumes nothing, so it is read as a group that may be empty.
      const bool lookahead = i + 1 < s.size() && s[i + 1] == '=';
      i += lookahead ? 2 : 1;
      b.end_literal_run();
      b.open();
      if (lookahead) b.bar();
    } else if (c == ')') {
      if (b.depth() <= 2) { ast->readable = false; return; }
      b.item(b.close());
      ++i;
    } else if (c == '|') {
      b.bar();
      ++i;
    } else if (c == '*' || c == '+' || c == '?' || c == '{') {
      int32_t lo = 0, hi = -1;
      if (c == '{') {
        if (!read_repeat_range(s, &i, &lo, &hi, /*ebnf=*/true)) { ast->readable = false; return; }
      } else {
        lo = c == '+' ? 1 : 0;
        hi = c == '?' ? 1 : -1;
        ++i;
      }
      if (!b.quantify(lo, hi)) { ast->readable = false; return; }
    } else {
      ast->readable = false;
      return;
    }
  }
  if (!end_rule()) ast->readable = false;
}

// ---- The estimate -------------------------------------------------------------

constexpr bool is_blank(int c) { return c == ' ' || (c >= '\t' && c <= '\r'); }

// The ASCII characters by the table above ("What can follow a blank").
struct AsciiKinds {
  std::bitset<128> blank, letters, lower, sign, loop_sign;
  AsciiKinds() {
    for (const char c : {'/', '#', '*', '-'}) loop_sign.set(static_cast<size_t>(c)); // kSignLoopWeight
    for (int c = 0; c < 128; ++c) {
      const auto i = static_cast<size_t>(c);
      if (is_blank(c)) blank.set(i);
      else if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) letters.set(i);
      else sign.set(i);
      if (c >= 'a' && c <= 'z') lower.set(i);
    }
  }
};
const AsciiKinds &ascii_kinds() {
  static const AsciiKinds kinds;
  return kinds;
}

// How a node can start, split by what comes after the first character: a
// character after which the text is open (a class, a single character), or
// fixed text of two or more characters, which few tokens go along with.
struct Lead {
  std::bitset<128> ascii; // open
  double other = 0;       // open, above ASCII: the share of those tokens
  double fixed = 0;       // fixed texts: the sum of their shares after a blank
  std::bitset<128> fixed_first; // what they start with: together they get no more than these characters do
  double spaces = 0;      // kRepeatedSpaceAfterBlank when a repeated space can come
  void unite(const Lead &o) {
    ascii |= o.ascii;
    other = std::min(1.0, other + o.other);
    fixed = std::min(1.0, fixed + o.fixed);
    fixed_first |= o.fixed_first;
    spaces = std::max(spaces, o.spaces);
  }
  bool operator==(const Lead &o) const {
    return ascii == o.ascii && other == o.other && fixed == o.fixed && fixed_first == o.fixed_first &&
           spaces == o.spaces;
  }
  static Lead all() {
    Lead l;
    l.ascii.set();
    l.other = 1;
    return l;
  }
};

// Of the tokens that start with a blank, the share that goes on when `next` can
// follow the blank.
double share_after_blank(const std::bitset<128> &next) {
  const AsciiKinds &k = ascii_kinds();
  double s = kSignAfterBlank * double((next & k.sign).count()) + (next.test(' ') ? kSpaceAfterBlank : 0.0);
  if ((next & k.letters).any()) {
    int lower = 0, upper = 0;
    for (size_t c = 0; c < 26; ++c) {
      if (next.test('a' + c)) lower += kLowerAfterSpace[c];
      if (next.test('A' + c)) upper += kUpperAfterSpace[c];
    }
    s += lower / kLowerAfterSpaceTokens + upper / kAfterSpaceTokens;
  }
  return s;
}
double share_after_blank(const Lead &next) {
  const double fixed = next.fixed > 0 ? std::min(next.fixed, share_after_blank(next.fixed_first)) : 0;
  return std::min(1.0, share_after_blank(next.ascii) + fixed + kOtherAfterBlank * next.other + next.spaces);
}

// Of the tokens that start with a blank, the share that cannot stay in a loop over
// `set`. All 53,021 are counted, so a-z alone keeps 54 % of them.
double share_leaving(const CharSet &set, double other_share) {
  const AsciiKinds &k = ascii_kinds();
  const std::bitset<128> lower = set.ascii & k.lower;
  const double stays = share_after_blank(set.ascii & ~k.lower) + kOtherAfterBlank * std::min(1.0, other_share) +
                       share_after_blank(lower) * kLowerAfterSpaceTokens / kAfterSpaceTokens;
  return std::max(0.0, 1 - stays);
}

// The weight of the characters an item can end with (kEndUnit). `blank`: of the
// blanks among them.
// `loose`: how many of them take a space and let a word go on behind the item, a space
// alone as 1 (kWordRowUnit).
struct Ends {
  double all = 0, blank = 0, loose = 0;
  void add(const Ends &o) {
    all = sat(all + o.all);
    blank = sat(blank + o.blank);
    loose = sat(loose + o.loose);
  }
  bool operator==(const Ends &o) const { return all == o.all && blank == o.blank && loose == o.loose; }
};

// What one node contributes to a run when it may be empty.
struct Run {
  double items = 0;  // optional items in a row
  double full = 0;   // sum over those items of item_weight()
  // The same sum with each blank charged for what can follow it. `weight` is
  // what is known already. `blank` is the weight of the blanks an item can end
  // right after, and `open` the part of it that `weight` does not hold yet:
  // what follows the item decides how much of it counts (run_weight).
  double weight = 0, blank = 0, open = 0;
  // "A counted repeat of a group that may be empty", below: the items that
  // are not inside such a repeat, and the copies a repeat asks for while no
  // such item stands before it.
  double plain = 0;
  double copies = 0;
  Ends ends; // kEndUnit: the sum over the items
  // kWordRowUnit: the items that end in a blank, the items that are a word, and for
  // each of the first the number of the second behind it, summed.
  double blank_ends = 0, words = 0, words_behind = 0;
  // The part of `open` that comes from loops on a class of blanks, `\s*` or `\s{0,3}`.
  // At the end of a rule such a blank costs only what the row itself lets through.
  // As a group, `(\s*)?`, it costs like any other blank.
  double loops = 0;
  void scale_weights(double by) {
    loops = sat(loops * by);
    words_behind = sat(by * words_behind + by * (by - 1) / 2 * blank_ends * words);
    blank_ends = sat(blank_ends * by);
    words = sat(words * by);
    ends.all = sat(ends.all * by);
    ends.blank = sat(ends.blank * by);
    full = sat(full * by);
    weight = sat(weight * by);
    blank = sat(blank * by);
    open = sat(open * by);
  }
  void add_weights(const Run &o) {
    full = sat(full + o.full);
    weight = sat(weight + o.weight);
    blank = sat(blank + o.blank);
    open = sat(open + o.open);
    loops = sat(loops + o.loops);
    ends.add(o.ends);
    words_behind = sat(words_behind + o.words_behind + blank_ends * o.words);
    blank_ends = sat(blank_ends + o.blank_ends);
    words = sat(words + o.words);
  }
  // The same for the loops alone: the row's own items can always follow them.
  void charge_blanks_of_loops(double share) {
    const double now = loops * share;
    weight = sat(weight + now);
    open -= now;
    loops -= now;
  }
  // `share` of the tokens that start with a blank go on, whatever follows.
  void charge_blanks(double share) {
    const double now = std::min(open, blank * share);
    weight = sat(weight + now);
    loops = open > 0 ? loops * (1 - now / open) : 0;
    open -= now;
  }
};

// What comes after a run. rule_ends: not known, the run reaches the end of its rule.
// after_blank: the share of the tokens that start with a blank that go on.
struct Next {
  bool rule_ends = true;
  double after_blank = 1;
};

double run_weight(const Run &r, const Next &next) {
  const double open = next.rule_ends ? r.open - r.loops : std::min(r.open, r.blank * next.after_blank);
  return std::max(kLeastItemWeight * r.items, r.weight + open);
}

double end_cost(const Run &r, const Next &next) {
  if (r.items <= 0) return 0;
  const double w = next.rule_ends ? r.ends.all : r.ends.blank * next.after_blank;
  const double split = next.rule_ends || r.words_behind <= 0
                           ? 0
                           : kWordRowUnit * r.blank_ends * std::pow(r.words_behind / r.blank_ends, kWordRowPower);
  return sat(kEndUnit * (w / r.items) * std::pow(r.items, kEndPower) + split);
}

double run_cost(const Run &r, double factor, const Next &next) {
  if (r.items <= 0) return 0;
  return sat(factor * kRunUnit * (run_weight(r, next) / r.items) * std::pow(r.items, kRunPower) +
             end_cost(r, next));
}

struct NodeFacts {
  bool nullable = false;
  Run run;       // when nullable
  CharSet first; // the characters it can start with
  bool is_class = false; // one character class, such as `.` or `[a-z]`
  bool class_charged = false; // this node was charged kClassUnit for it
  bool is_literal = false; // literal text; `first` is its first character
  Lead lead;               // how it can start
  // When it starts with a blank: what can follow that blank inside this node,
  // and whether the node can end right after it, so that what comes after the
  // node follows the blank too.
  Lead after_blank;
  bool ends_after_blank = false;
  // A counted repeat of a non-ASCII class: what it was charged above
  // kDelimitedRepeatUnit. A sequence gives it back when a delimiter follows.
  double delimited_refund = 0;
  // "A counted repeat whose copies can end in more than one place", above.
  // var_tail: a match of this node can end in an unbounded or variable-length
  // piece. amb_copies / amb_weight: this node is, or starts with, such a
  // repeat: the copies it is charged for and the weight of what a copy starts
  // with. amb_pending: what such repeats inside this node cost if required text
  // follows the node; whoever sees that text charges it.
  bool var_tail = false;
  double amb_copies = 0, amb_weight = 0;
  double amb_pending = 0, amb_pending_copies = 0;
  // kOpenTailUnit: the loops this node can end in, each as weight * copies.
  // fresh_tail: the part of it that no optional item follows yet.
  // tight_tail: the part of it that no blank stays in.
  double open_tail = 0, fresh_tail = 0, tight_tail = 0;
  // In a schema's `pattern`: every way through this node needs a character that a JSON
  // string holds only escaped (schema_pattern_cost).
  bool dead = false;
  // kOpenStateUnit: the states no fixed text follows, by weight, those that wait for a
  // blank only and that nothing required follows, and the loops over words.
  double states = 0, blank_states = 0, tails = 0;
  // kEndUnit. ends: what a match can end with. starts: in how many places it can
  // start. own_rule: XGrammar makes this node a rule of its own. leaf: characters and
  // `*` loops and counted repeats of a class only; a named rule made of these is written
  // into the place that names it, and any other named rule leaves at its own end.
  Ends ends;
  double starts = 1;
  bool own_rule = false, leaf = false;
  double words = 0;   // kWordRowUnit: it starts with a loop over letters that is not a `*`
  Ends counted_ends;  // kCountedEnd: what it ends with when a blank stands before it
  double space_group = 0; // kSpaceGroupUnit: the loops of a group of blanks
};

struct Estimate {
  bool pattern = false; // the text is a JSON schema's `pattern`
  const VocabProfile *vocab = nullptr;
  double run_units = 0, other_units = 0, repeat_units = 0, repeat_copies = 0, open_tail_units = 0;
  Run worst;
  double worst_cost = 0;
  void charge_other(double c) { other_units = sat(other_units + c); }
  void charge_run(const Run &r, double factor, const Next &next = {}) {
    const double c = run_cost(r, factor, next);
    run_units = sat(run_units + c);
    if (c > worst_cost) {
      worst_cost = c;
      worst = r;
    }
  }
  void charge_ends(const Run &r) { run_units = sat(run_units + end_cost(r, {})); }
  void charge_open_tail(double pairs) {
    run_units = sat(run_units + kOpenTailUnit * pairs);
    open_tail_units = sat(open_tail_units + kOpenTailUnit * pairs);
  }
  void charge_spaces(double pairs) {
    run_units = sat(run_units + kSpaceLoopUnit * std::pow(pairs, kSpaceLoopPower / 2));
  }
  void charge_space_groups(double groups, double loops) {
    run_units = sat(run_units + kSpaceGroupUnit * groups * loops * loops);
  }
  void charge_open_states(double pairs) {
    run_units = sat(run_units + kOpenStateUnit * pairs);
    open_tail_units = sat(open_tail_units + kOpenStateUnit * pairs);
  }
  void charge_repeat(double cost, double copies) {
    run_units = sat(run_units + cost);
    repeat_units = sat(repeat_units + cost);
    repeat_copies = std::max(repeat_copies, copies);
  }
};

double other_share_of(const CharSet &set, const VocabProfile &vocab) {
  double share = 0;
  for (const auto &r : set.other) share += vocab.other_share(r.first, r.second);
  return share;
}

double weight_of(const CharSet &set, const VocabProfile &vocab) {
  return item_weight(set.ascii, other_share_of(set, vocab));
}

// One copy of a loop over `set`, for kOpenTailUnit. Digits do not count, and
// see kOpenTailNoWords. `counted`: the loop has an upper bound.
double open_tail_of(const CharSet &set, bool counted, const VocabProfile &vocab) {
  std::bitset<128> ascii = set.ascii;
  for (size_t c = '0'; c <= '9'; ++c) ascii.reset(c);
  if (ascii.none() && !set.has_other()) return 0;
  const double above_ascii = other_share_of(set, vocab);
  // `\s` holds a few blanks above ASCII; they start next to no token.
  const bool words = (ascii & ascii_kinds().lower).count() > kFewLowerLetters || kWeightAboveAscii * above_ascii >= 1;
  if (!words && (ascii & ascii_kinds().letters).none()) ascii &= ~ascii_kinds().blank;
  const double cost = std::pow(item_weight(ascii, words ? above_ascii : 0), kOpenTailPower);
  return words ? cost : cost * (counted ? kOpenTailNoWordsCounted : kOpenTailNoWords);
}

// `copies` states that wait for a character of `set`, for kOpenStateUnit. Digits do not count.
void add_state(const CharSet &set, double copies, const VocabProfile &vocab, NodeFacts *f) {
  std::bitset<128> ascii = set.ascii;
  for (size_t c = '0'; c <= '9'; ++c) ascii.reset(c);
  if (ascii.none() && !set.has_other()) return;
  const bool blank = (ascii & ~ascii_kinds().blank).none(); // `\s` holds a few blanks above ASCII too
  double &states = blank ? f->blank_states : f->states;
  states = copies * std::pow(item_weight(ascii, other_share_of(set, vocab)), kOpenTailPower);
}

// Characters that follow one another: `set`, then `count - 1` fixed ones when
// it is literal text.
void read_lead(const CharSet &set, double count, const VocabProfile &vocab, NodeFacts *f) {
  const bool starts_blank = (set.ascii & ascii_kinds().blank).any();
  if (f->is_literal && count > 1 && !set.has_other()) {
    f->lead.fixed_first = set.ascii;
    if (starts_blank) {
      // ` st`: after the blank, count - 1 fixed characters. Which ones is not
      // kept, so the first counts as a letter.
      f->after_blank.fixed = kLetterAfterBlank * std::pow(kFixedTextDecay, count - 2);
      f->after_blank.fixed_first = ascii_kinds().letters;
      f->lead.fixed = kSpaceAfterBlank;
    } else {
      f->lead.fixed = share_after_blank(set.ascii) * std::pow(kFixedTextDecay, count - 1);
    }
    return;
  }
  f->lead.ascii = set.ascii;
  f->lead.other = std::min(1.0, other_share_of(set, vocab));
  f->ends_after_blank = starts_blank;
}

// In a `*` loop on a class XGrammar's first-character filter takes each character
// above ASCII for the low byte of its number: U+0161 to U+017A pass where `a` to `z` do.
// A schema's `pattern` written with escapes takes another path, which has no such
// filter. Only letters count: the blanks above ASCII in `\s*` have the low bytes of
// `(`, `)`, `/` and `_`, and optional tags apart by `\s*` cost what they cost apart by
// `[ \t\n]*`.
void add_low_bytes(const CharSet &set, std::bitset<128> *ascii) {
  for (const auto &r : set.other) {
    const uint32_t n = std::min(r.second - r.first, 255u);
    for (uint32_t k = 0; k <= n; ++k)
      if (const uint32_t low = (r.first + k) & 0xFF; low < 128 && ascii_kinds().letters.test(low)) ascii->set(low);
  }
}

// The characters a text can end with, or a loop over `set` can be left at.
Ends read_ends(const CharSet &set, bool loop, const VocabProfile &vocab) {
  const std::bitset<128> blanks = set.ascii & ascii_kinds().blank;
  Ends e;
  e.blank = blanks.any() ? item_weight(blanks, 0) : 0;
  if (set.ascii.test(' ')) {
    const std::bitset<128> lower = set.ascii & ascii_kinds().lower;
    const double beside = weight_of(set, vocab) - item_weight(lower, 0) - e.blank;
    e.loose = 1 + (loop ? kLooseLoop : kLooseClass) * std::max(0.0, beside) / e.blank;
    if (loop) e.loose *= std::max(0.0, 1 - share_after_blank(lower)); // the word stays in the loop
  }
  if (loop) e.blank *= share_leaving(set, other_share_of(set, vocab));
  e.all = loop ? e.blank : weight_of(set, vocab);
  return e;
}

// One optional item that starts as `f` says. `automaton`: it is part of one.
Run item_run(const NodeFacts &f, const VocabProfile &vocab, bool automaton) {
  const AsciiKinds &kinds = ascii_kinds();
  Run r;
  r.items = r.plain = 1;
  const std::bitset<128> blanks = f.first.ascii & kinds.blank;
  const std::bitset<128> others = f.first.ascii & ~kinds.blank;
  const double above_ascii = other_share_of(f.first, vocab);
  if (others.any() || blanks.none())
    r.weight = item_weight(others, above_ascii);
  else
    r.weight = kWeightAboveAscii * std::min(1.0, above_ascii); // the no-break space and its like in `\s`
  r.full = item_weight(f.first.ascii, above_ascii);
  if (blanks.any()) {
    const double blank = item_weight(blanks, 0), inside = share_after_blank(f.after_blank);
    r.weight += blank * inside;
    if (f.ends_after_blank) {
      r.blank = blank;
      r.open = blank * (1 - inside);
    }
  }
  // An item that ends right after the blank it starts with is charged above.
  if (!automaton && !f.ends_after_blank) {
    r.ends = f.ends;
    r.ends.all *= f.starts;
    r.ends.blank *= f.starts;
  }
  if (!automaton) {
    r.words = f.words;
    // ` ?` counts too, and `( [^a-z]*)?`. Not `\s*`, which is no rule of its own.
    if (f.own_rule) r.blank_ends = f.ends.loose > 0 || !f.ends_after_blank ? f.ends.loose : f.first.ascii.test(' ');
  }
  return r;
}

// One pass over the nodes, children first. `rule_facts` holds what is known of
// each rule so far; `est` (may be null) receives every cost.
void evaluate(const Ast &ast, const std::vector<NodeFacts> &rule_facts, const VocabProfile &vocab,
              std::vector<NodeFacts> *facts, Estimate *est) {
  facts->resize(ast.nodes.size());
  for (size_t id = 0; id < ast.nodes.size(); ++id) {
    const Node &n = ast.nodes[id];
    NodeFacts f;
    auto node_of = [&](int32_t kid_index) -> const Node & {
      return ast.nodes[static_cast<size_t>(ast.kid_ids[static_cast<size_t>(kid_index)])];
    };
    auto kid_node = [&](int32_t k) -> const Node & { return node_of(n.first_kid + k); };
    auto kid = [&](int32_t k) -> const NodeFacts & {
      return (*facts)[static_cast<size_t>(ast.kid_ids[static_cast<size_t>(n.first_kid + k)])];
    };
    // A row that fills a group: the group is a rule, and the row ends with it.
    auto end_row = [&](Run *r) {
      if (est) est->charge_ends(*r);
      r->ends = Ends{};
      // In the row around it the group is one word item at most, and no token leaves it:
      // `(([a-z]+)?(, )?x11)?-` costs more than `(([a-z]+)?(, )?)?` 11 times before a `-`.
      r->blank_ends = 0;
      r->words = std::min(r->words, 1.0);
      r->words_behind = 0;
    };
    switch (n.kind) {
    case Kind::kEmpty:
      f.nullable = true;
      break;
    case Kind::kChars: {
      f.first = ast.sets[static_cast<size_t>(n.set)];
      f.is_class = f.first.size() > 1;
      f.class_charged = f.is_class;
      f.is_literal = !f.is_class && f.first.size() > 0;
      read_lead(f.first, n.count, vocab, &f);
      if (n.count > 1) {
        CharSet last;
        last.add(n.last, n.last);
        f.ends = read_ends(last, false, vocab);
      } else {
        f.ends = read_ends(f.first, false, vocab);
      }
      f.leaf = true;
      f.dead = n.escapes > 0;
      if (n.automaton && f.is_class) add_state(f.first, 1, vocab, &f);
      // Charged as required; a repeat around it takes this back (below).
      if (est) est->charge_other(f.is_class ? kClassUnit * weight_of(f.first, vocab) : kLiteralUnit * n.count);
      break;
    }
    case Kind::kOpaque:
      f.first = CharSet::all();
      f.lead = f.after_blank = Lead::all();
      f.var_tail = true;
      f.ends = read_ends(f.first, false, vocab);
      if (est) est->charge_other(kClassUnit * weight_of(f.first, vocab));
      break;
    case Kind::kRef:
      f = rule_facts[static_cast<size_t>(n.ref)];
      // What the rule's own body was charged, or given back, happened once
      // there, not at each place that names the rule.
      f.class_charged = false;
      f.is_literal = false;
      f.delimited_refund = 0;
      // Another rule is another automaton.
      f.open_tail = f.fresh_tail = f.tight_tail = f.states = f.blank_states = f.tails = 0;
      if (f.run.items > 1) f.run.charge_blanks(kGroupEndAfterBlank);
      if (!f.leaf || f.run.items > 1) f.ends = f.run.ends = Ends{};
      f.run.loops = 0;
      f.starts = 1;
      f.own_rule = true;
      f.leaf = false;
      break;
    case Kind::kRepeat: {
      const NodeFacts &k = kid(0);
      const Node &repeated = kid_node(0);
      const double w = weight_of(k.first, vocab);
      f.first = k.first;
      f.lead = k.lead;
      f.after_blank = k.after_blank;
      f.ends_after_blank = k.ends_after_blank;
      if (k.ends_after_blank && (n.hi < 0 || n.hi > 1)) f.after_blank.unite(k.lead); // the next copy
      // A loop over blanks in a rule of its own: ` *`, `( |\n)*`, `(\s+)?`. Not
      // a group that holds a row and only ends in some loop.
      if (f.first.ascii.test(' ') &&
          ((n.hi < 0 && !k.is_class) || (k.var_tail && k.ends_after_blank && k.run.items <= 1)))
        f.after_blank.spaces = kRepeatedSpaceAfterBlank;
      f.nullable = n.lo == 0 || k.nullable;
      f.starts = k.starts;
      const bool class_loop = repeated.bracket && n.lo == 0 && n.hi < 0; // no rule of its own
      f.leaf = class_loop || (repeated.bracket && n.hi > 1);
      f.own_rule = !class_loop;
      if (class_loop) {
        f.ends = read_ends(k.first, true, vocab);
        if (k.first.has_other() && !n.automaton) add_low_bytes(k.first, &f.lead.ascii);
      } else if (n.hi <= 1 && repeated.automaton == n.automaton &&
                 !(repeated.kind == Kind::kChars && repeated.count == 1)) {
        // `x?`, `x*`. Not `x{0,3}`, whose ends cost nothing here, and one character has
        // no second one.
        f.ends = k.ends;
      } else if (n.hi == 1) {
        f.ends.loose = k.ends.loose; // ` ?`
      }
      if (n.lo == 0 && n.hi == 1) f.space_group = k.space_group;
      // Every further group around a word is one more rule it can leave.
      f.words = k.words + (k.nullable ? kNestedWord * std::min(1.0, k.words) : 0);
      if (k.is_class && n.lo >= 1 && (n.hi < 0 || n.hi > 1)) {
        // `([a-z]{3})?(, )?` 8 times is a row of words.
        if ((k.first.ascii & ascii_kinds().letters).any())
          f.words = share_after_blank(k.lead) * (n.hi == n.lo ? kClosedWord : 1);
        if (n.hi > 1) f.counted_ends = {kCountedEnd * k.ends.all, 0};
      }
      f.var_tail = n.hi < 0 || (n.hi != n.lo && n.hi > 1) || k.var_tail;
      f.amb_pending = k.amb_pending;
      f.amb_pending_copies = k.amb_pending_copies;
      if (n.automaton) {
        // The copies written out; above kUnzipThreshold the automaton counts.
        const double most = double(std::max(n.lo, n.hi)), written = most > kUnzipThreshold ? 1 : most;
        if (k.is_class) {
          const double left_at = most > kUnzipThreshold ? kOpenTailCounted : n.hi < 0 ? 1 : double(n.hi) - n.lo;
          if (n.hi != 1) f.open_tail = f.fresh_tail = left_at * open_tail_of(k.first, n.hi >= 0, vocab);
          f.tight_tail = k.first.ascii.test(' ') ? 0 : f.open_tail;
          static const double word_tail = std::pow(item_weight(ascii_kinds().lower, 0), kOpenTailPower); // `[a-z]+`
          // A loop over words is charged above; ` {0,3}` is three states, `\s*` one.
          if (f.open_tail >= word_tail) f.tails = std::sqrt(f.open_tail / word_tail);
          else add_state(k.first, n.hi < 0 ? 1 : written, vocab, &f);
        } else {
          const double ends = n.hi < 0 ? 1 : k.nullable ? written : std::max(1.0, std::min(written, double(n.hi) - n.lo));
          // Saturated, as every sum here: 20 nested `{0,9}` give 9^20 = 1.2e19 ends,
          // and an unsaturated fresh_tail then made a later charge negative.
          f.open_tail = sat(k.open_tail * ends);
          f.fresh_tail = sat(k.fresh_tail * ends);
          f.tight_tail = sat(k.tight_tail * ends);
          const double copies = n.hi < 0 ? 1 : written;
          f.states = k.states * copies;
          f.blank_states = k.blank_states * copies;
          if (k.is_literal && repeated.count == 1 && k.first.ascii.test(' ')) // ` ?`
            add_state(k.first, copies, vocab, &f);
          f.tails = k.tails * ends;
          // Copies that may be empty: each loop is followed by every later copy.
          // (Any other copy is followed by the next one only: that one is free.)
          if (est && k.nullable && k.open_tail > 0 && n.hi != 1) {
            const double pairs = n.hi < 0 ? 1 : written * (written - 1) / 2;
            est->charge_open_tail(k.open_tail * std::max(1.0, k.run.items) * pairs);
            est->charge_open_states((k.states + k.blank_states) * k.tails * pairs);
          }
        }
        f.dead = k.dead && n.lo > 0;
        if (est && est->pattern && k.dead) // nothing goes on from its loops
          f.open_tail = f.fresh_tail = f.tight_tail = f.states = f.blank_states = f.tails = 0;
      }
      if ((n.hi < 0 || n.hi > 1) && ((k.var_tail && !k.nullable) || k.amb_copies > 0)) {
        const double copies = n.hi < 0       ? kAmbiguousUnboundedCopies
                              : n.hi == n.lo ? kAmbiguousFixedShare * std::min(double(n.hi), kAmbiguousPlateau)
                                             : std::min(double(n.hi), kAmbiguousPlateau);
        // A repeat of such a repeat multiplies the copies: `\s?((\S+\s?){0,4}){0,4}x`.
        f.amb_copies = k.amb_copies > 0 ? sat(k.amb_copies * std::max(1.0, copies)) : copies;
        f.amb_weight = k.amb_copies > 0 ? k.amb_weight : w;
      } else if (n.hi == 1) {
        f.amb_copies = k.amb_copies; // (x{0,16})?
        f.amb_weight = k.amb_weight;
      }
      // XGrammar compiles the repeated part once and refers to it from each
      // copy, so a repeat does not multiply what is inside it: `(.{0,16}){16}`
      // costs about what `.{0,16}` costs, and `((((a{9}){9}){9}){9}){4}` and
      // `(ab|cd|ef){128}` cost almost nothing. Only the copies of one character
      // class cost, each by the class's weight: `.{0,64}` costs more than `[a-z]{128}`.
      if (est && k.is_class) {
        // Not required once: the repeat says how often.
        if (k.class_charged) est->charge_other(-kClassUnit * w);
        const double required = std::min(double(n.lo), kRepeatPlateau);
        const double optional = n.hi < 0 ? 0 : std::min(double(n.hi) - n.lo, kRepeatPlateau);
        if (est->pattern && std::max(n.lo, n.hi) > kUnzipThreshold)
          est->charge_other(w * kPatternCountedUnit);
        else if (n.hi > 1 || n.lo > 1) {
          const double full = w * (kClassUnit * required + kCountedUnit * optional);
          est->charge_other(full);
          if (k.first.has_other() && !est->pattern)
            f.delimited_refund = std::max(0.0, full - w * kDelimitedRepeatUnit);
        }
        else if (n.lo == 1)
          est->charge_other(kClassUnit * w); // x+
      }
      if (k.nullable) {
        // `(x?){n}` loops over one copy of what x? brings, as in `(.?){64}`,
        // `(.?.?){32}` and `((.?){100}){100}`. A star doubles it.
        const double times = n.hi < 0 ? kStarOfRun : 1.0;
        f.run = k.run.items < 1 ? item_run(k, vocab, n.automaton) : k.run;
        if (w > f.run.full) { // the run is one alternative, and the others start with more
          f.run.weight += w - f.run.full;
          f.run.full = w;
        }
        if (k.run.items > 1) f.run.charge_blanks(kGroupEndAfterBlank);
        else if (!n.automaton) f.run.words = f.words;
        f.run.loops = 0;
        f.run.scale_weights(times);
        // `(( a )?x40)?` before a `-`, and twice the ends for `(...)*`.
        if (k.run.items > 1) end_row(&f.run);
        // Saturated: each `*` doubles the items. In `(((a)*)*)*...` 450 deep the
        // power of 2^450 items overflowed, 0 times infinity gave a cost of NaN,
        // and no limit refuses NaN.
        f.run.items = sat(std::max(1.0, k.run.items) * times);
        f.run.copies = k.run.copies;
        f.run.plain = sat(k.run.plain * times);
        if (n.hi > 1 || n.lo > 1) {
          f.run.copies = std::max(f.run.copies, std::min(double(std::max(n.lo, n.hi)), kRepeatPlateau));
          f.run.plain = 0;
        }
      } else if (n.lo == 0) {
        // x?  x*  x{0,n}: one optional item. The copies of x{0,n} sit one
        // inside the other, so they are not a run.
        // (Unless a copy can end in more than one place: amb_copies above.)
        f.run = item_run(f, vocab, n.automaton);
        f.run.loops = repeated.bracket && n.hi != 1 ? f.run.open : 0;
        if (n.hi < 0 && k.is_literal && !repeated.bracket && !n.automaton && repeated.count == 1 &&
            (f.first.ascii & ascii_kinds().loop_sign).any())
          f.run.weight = f.run.full = kSignLoopWeight;
      }
      break;
    }
    case Kind::kSeq: {
      f.nullable = f.leaf = true;
      f.starts = 0;
      bool first_open = true;
      int32_t open_kids = 0; // the kids this sequence can start with
      Run open;
      Lead row; // what can follow a blank inside `open`
      double pending = 0, pending_copies = 0;
      // rule -> the last row it was in, times charged there
      std::unordered_map<int32_t, std::pair<int32_t, int32_t>> named;
      double space_loops = 0, single_blanks = 0, required_blanks = 0, blank_ends = 0; // kSpaceLoopUnit
      double groups = 0, grouped_loops = 0, loops_before_blank = 0;                   // kSpaceGroupUnit
      bool only_space = !n.automaton;
      auto end_spaces = [&] {
        if (est && !n.automaton && space_loops > 1 && required_blanks > 1)
          est->charge_spaces((space_loops + std::min(single_blanks, space_loops)) *
                             (required_blanks + kBlankEndPairs * std::min(blank_ends, required_blanks)));
        if (est && groups > 1) est->charge_space_groups(groups, grouped_loops);
        space_loops = single_blanks = required_blanks = blank_ends = 0;
        groups = grouped_loops = loops_before_blank = 0;
      };
      int32_t rows = 0, loose_blanks = 0; // loose_blanks: items of blanks in this row that are no named rule
      for (int32_t k = 0; k < n.num_kids; ++k) {
        const NodeFacts &c = kid(k);
        if (est && c.delimited_refund > 0 && k + 1 < n.num_kids) {
          const NodeFacts &next = kid(k + 1);
          if (next.is_literal && (next.first.ascii & c.first.ascii).none() && !next.first.has_other())
            est->charge_other(-c.delimited_refund);
        }
        if (k == 0) {
          f.amb_copies = c.amb_copies;
          f.amb_weight = c.amb_weight;
        }
        // Required text after an ambiguous repeat: the repeat is charged now.
        if (!c.nullable && pending > 0) {
          if (est) est->charge_repeat(pending, pending_copies);
          pending = pending_copies = 0;
        }
        pending = sat(pending + c.amb_pending);
        pending_copies = std::max(pending_copies, c.amb_pending_copies);
        if (c.amb_copies > 0 && open.plain > 0) {
          // An optional item stands right before the repeat.
          pending = sat(pending + kAmbiguousRepeatUnit * (open.full / open.items) * c.amb_weight * c.amb_copies);
          pending_copies = std::max(pending_copies, c.amb_copies);
        }
        if (first_open) {
          f.first.unite(c.first);
          f.lead.unite(c.lead);
          f.after_blank.unite(c.after_blank);
          f.starts += c.starts;
          ++open_kids;
        }
        f.leaf = f.leaf && c.leaf;
        f.dead = f.dead || c.dead;
        row.unite(c.lead);
        row.unite(c.after_blank);
        if (n.automaton) {
          if (c.nullable) {
            // An item that starts with a loop over blanks is met twice: in `(, [a-z]+)?X`
            // 12 times, `(\s*a)?` for X costs more than `(a)?`, and `([\s,]*, )?` more again.
            const bool twice = c.starts > 1 && !c.ends_after_blank && c.first.ascii.test(' ');
            // Never below 0: a charge takes nothing back.
            if (est && f.open_tail > 0)
              est->charge_open_tail(std::max(
                  0.0, (f.open_tail + (twice ? f.tight_tail : 0)) * std::max(1.0, c.run.items) - f.fresh_tail));
            if (est) est->charge_open_states((f.states + f.blank_states) * c.tails);
            f.open_tail = sat(f.open_tail + c.open_tail);
            f.tight_tail = sat(f.tight_tail + c.tight_tail);
            f.states = sat(f.states + c.states);
            f.blank_states = sat(f.blank_states + c.blank_states);
            f.tails = sat(f.tails + c.tails);
          } else {
            f.open_tail = c.open_tail; // required text ends the row
            f.tight_tail = c.tight_tail;
            // The states before a class still count: `, .[a-z]+` 12 times costs more
            // than `, \s\s[a-z]+` 12 times.
            f.states = c.is_literal ? 0 : sat(f.states + c.states);
            f.blank_states = c.blank_states;
            f.tails = c.tails;
          }
          f.fresh_tail = c.fresh_tail;
        }
        const Node &item_node = kid_node(k);
        const bool only_blanks = c.first.ascii.test(' ') && (c.first.ascii & ~ascii_kinds().blank).none();
        // ` [ ]*`: a loop over a class of blanks is not a loop over spaces here.
        const bool of_class = item_node.kind == Kind::kRepeat && item_node.lo == 0 && item_node.hi < 0 &&
                              node_of(item_node.first_kid).bracket;
        if (only_blanks && c.ends_after_blank && c.after_blank.spaces > 0 && !of_class) ++space_loops;
        else if (c.nullable && c.ends_after_blank && c.first.ascii.test(' ') && !of_class) ++single_blanks;
        if (!c.nullable) {
          if (only_blanks && (item_node.kind != Kind::kChars || item_node.count == 1 || item_node.last == ' ')) {
            ++required_blanks;
            loops_before_blank = space_loops;
          } else {
            end_spaces();
            only_space = false;
          }
        } else if (!only_blanks && !c.ends_after_blank && c.ends.blank > 0) {
          ++blank_ends;
        } else if (c.space_group > 0) {
          ++groups;
          grouped_loops += c.space_group;
        }
        // The same rule of blanks again in a row, as `ws` between fields: XGrammar
        // compiles it once. Not when other blanks stand between, as in `ws " "?`.
        bool again = false;
        if (c.nullable && c.run.items <= 1 && !c.first.has_other() &&
            (c.first.ascii & ~ascii_kinds().blank).none()) {
          if (kid_node(k).kind == Kind::kRef) {
            auto &[in_row, charged] = named.emplace(kid_node(k).ref, std::make_pair(rows, 0)).first->second;
            if (in_row != rows) charged = 0;
            in_row = rows;
            again = charged > loose_blanks;
            if (!again) ++charged;
          } else {
            ++loose_blanks;
          }
        }
        if (again) continue;
        if (c.nullable) {
          if (open.plain > 0 && c.run.copies > c.run.items) {
            // The repeat's copies join the run, at the weight of what is before them.
            open.scale_weights(1 + c.run.copies / open.items);
            open.items = sat(open.items + c.run.copies);
            open.plain = sat(open.plain + c.run.copies);
          } else {
            if (open.plain == 0) open.copies = std::max(open.copies, c.run.copies); // nothing before it yet
            open.items = sat(open.items + c.run.items);
            Run item = c.run;
            // A Regex macro in a row is an item like any other, as `Regex("( a )?")`
            // is. The items inside one macro do not pay.
            if (!n.automaton && kid_node(k).automaton && item.items <= 1) {
              item.ends.add(c.ends);
              item.blank_ends = c.ends.loose;
            }
            open.add_weights(item);
            open.plain = sat(open.plain + item.plain);
          }
        } else {
          first_open = false;
          f.nullable = false;
          if (est) est->charge_run(open, kFollowedRun, {false, share_after_blank(row)});
          open = Run{};
          row = Lead{};
          ++rows;
          loose_blanks = 0;
        }
      }
      // A blank this sequence starts with, and what the kids after it bring.
      if ((f.first.ascii & ascii_kinds().blank).any()) {
        Lead next;            // how the kids after k can start
        bool next_empty = true; // they can all be empty
        for (int32_t k = n.num_kids - 1; k >= 0; --k) {
          const NodeFacts &c = kid(k);
          if (k < open_kids && c.ends_after_blank) {
            f.after_blank.unite(next);
            f.ends_after_blank = f.ends_after_blank || next_empty;
          }
          if (!c.nullable) next = Lead{};
          next.unite(c.lead);
          next_empty = next_empty && c.nullable;
        }
      }
      if (n.num_kids == 1)
        f.space_group = kid(0).space_group;
      else if (only_space && required_blanks > 0 && space_loops > 0)
        f.space_group = loops_before_blank + kSpaceGroupLast * (space_loops - loops_before_blank) +
                        kSpaceGroupItem * (n.num_kids - space_loops - required_blanks);
      end_spaces();
      f.amb_pending = pending;
      f.amb_pending_copies = pending_copies;
      for (int32_t k = n.num_kids - 1; k >= 0; --k) {
        if (!kid(k).own_rule) f.ends.add(kid(k).ends);
        if (k > 0 && kid(k - 1).ends.blank > 0) f.ends.add(kid(k).counted_ends);
        if (!kid(k).nullable) break;
      }
      // `-?[a-z]+` starts with the word too.
      for (int32_t k = 0; k < n.num_kids; ++k) {
        f.words = kid(k).words * (k + 1 < n.num_kids ? kClosedWord : 1);
        if (!kid(k).nullable || f.words > 0) break;
      }
      // From the end: an unbounded piece, or one behind pieces that may be empty.
      for (int32_t k = n.num_kids - 1; k >= 0; --k) {
        const NodeFacts &c = kid(k);
        if (c.var_tail) f.var_tail = true;
        if (c.var_tail || !c.nullable) break;
      }
      if (open.loops > 0) open.charge_blanks_of_loops(share_after_blank(row));
      if (f.nullable)
        f.run = open; // the whole sequence may be empty: the run goes on in the parent
      else if (est)
        est->charge_run(open, kFollowedRun); // the parent may put text after it
      break;
    }
    case Kind::kAlt: {
      double best = -1;
      f.leaf = f.own_rule = f.dead = true;
      for (int32_t k = 0; k < n.num_kids; ++k) {
        const NodeFacts &c = kid(k);
        f.leaf = f.leaf && c.leaf;
        f.dead = f.dead && c.dead;
        f.starts = std::max(f.starts, c.starts);
        f.words = std::max(f.words, c.words);
        f.space_group = std::max(f.space_group, c.space_group);
        f.ends.all = std::max(f.ends.all, c.ends.all); // `(a |bc )?` costs what `(a )?` does
        f.ends.blank = std::max(f.ends.blank, c.ends.blank);
        f.first.unite(c.first);
        f.lead.unite(c.lead);
        f.after_blank.unite(c.after_blank);
        f.ends_after_blank = f.ends_after_blank || c.ends_after_blank;
        f.var_tail = f.var_tail || c.var_tail;
        if (n.automaton) {
          f.open_tail = sat(f.open_tail + c.open_tail);
          f.fresh_tail = sat(f.fresh_tail + c.fresh_tail);
          f.tight_tail = sat(f.tight_tail + c.tight_tail);
          f.states = sat(f.states + c.states);
          f.blank_states = sat(f.blank_states + c.blank_states);
          f.tails = sat(f.tails + c.tails);
        }
        if (c.amb_copies * c.amb_weight > f.amb_copies * f.amb_weight) {
          f.amb_copies = c.amb_copies;
          f.amb_weight = c.amb_weight;
        }
        if (c.amb_pending > f.amb_pending) {
          f.amb_pending = c.amb_pending;
          f.amb_pending_copies = c.amb_pending_copies;
        }
        if (!c.nullable) continue;
        f.nullable = true;
        Run run = c.run;
        run.loops = 0; // a loop that is one of several ways is not a loop of the row
        if (run.items > 1) end_row(&run);
        const double cost = run_cost(run, 1, {});
        if (cost > best) {
          if (est && best >= 0) est->charge_run(f.run, kFollowedRun);
          best = cost;
          f.run = run;
        } else if (est) {
          est->charge_run(run, kFollowedRun);
        }
      }
      // Two ways through one item, as in `(\s*|(s[a-z]+)?)`: its blanks keep their
      // full weight.
      f.run.charge_blanks(1);
      if (f.nullable && f.run.items < 1) { // (x|)
        f.run = item_run(f, vocab, n.automaton);
      }
      break;
    }
    }
    (*facts)[id] = std::move(f);
  }
}

const VocabProfile &builtin_vocab() {
  static const VocabProfile profile;
  return profile;
}

// `dead` (may be null): no JSON string can match the first rule.
GrammarCost estimate(const Ast &ast, bool pattern, const VocabProfile *vocab_or_null, bool *dead = nullptr) {
  const VocabProfile &vocab = vocab_or_null != nullptr ? *vocab_or_null : builtin_vocab();
  GrammarCost out;
  out.readable = ast.readable;
  if (ast.nodes.empty()) return out;
  // A rule's facts depend on the rules it names. Start from "matches nothing,
  // brings nothing" and evaluate until nothing changes. Rules that name later
  // rules, the usual order, settle in two or three passes; the pass bound keeps
  // an adversarial order near linear, and a rule that reaches itself through a
  // possibly-empty path would otherwise grow without end.
  constexpr int kMaxPasses = 12;
  std::vector<NodeFacts> rule_facts(ast.rules.size());
  std::vector<NodeFacts> facts;
  // A regex is one rule that names no rule: nothing to settle.
  for (int pass = 0; pass < kMaxPasses && ast.rules.size() > 1; ++pass) {
    evaluate(ast, rule_facts, vocab, &facts, nullptr);
    bool changed = false;
    for (size_t r = 0; r < ast.rules.size(); ++r) {
      if (ast.rules[r].body < 0) continue;
      const NodeFacts &now = facts[static_cast<size_t>(ast.rules[r].body)];
      NodeFacts &was = rule_facts[r];
      if (now.nullable != was.nullable || now.run.items != was.run.items ||
          now.first.ascii != was.first.ascii || now.first.other != was.first.other ||
          !(now.lead == was.lead) || !(now.after_blank == was.after_blank) ||
          now.ends_after_blank != was.ends_after_blank || !(now.ends == was.ends) || now.leaf != was.leaf ||
          now.words != was.words ||
          now.var_tail != was.var_tail || now.amb_copies != was.amb_copies ||
          now.amb_pending != was.amb_pending)
        changed = true;
      was = now;
    }
    if (!changed) break;
  }
  Estimate est;
  est.pattern = pattern;
  est.vocab = &vocab;
  evaluate(ast, rule_facts, vocab, &facts, &est);
  for (const Rule &r : ast.rules) {
    if (r.body < 0) continue;
    // A run that reaches the end of a rule. Nothing follows the root rule;
    // another rule is charged as followed where it is named.
    const NodeFacts &f = facts[static_cast<size_t>(r.body)];
    if (f.nullable) est.charge_run(f.run, 1);
  }
  if (dead != nullptr && ast.rules[0].body >= 0) *dead = facts[static_cast<size_t>(ast.rules[0].body)].dead;
  out.run_units = est.run_units;
  out.repeat_units = est.repeat_units;
  out.open_tail_units = est.open_tail_units;
  out.repeat_copies = est.repeat_copies;
  out.units = sat(est.run_units + est.other_units);
  if (est.worst.items > 0) {
    out.run_items = est.worst.items;
    out.run_weight = est.worst.full / est.worst.items; // what the items can start with
  }
  return out;
}

void add_cost(GrammarCost *total, const GrammarCost &c) {
  total->units = sat(total->units + c.units);
  total->run_units = sat(total->run_units + c.run_units);
  total->repeat_units = sat(total->repeat_units + c.repeat_units);
  total->open_tail_units = sat(total->open_tail_units + c.open_tail_units);
  total->repeat_copies = std::max(total->repeat_copies, c.repeat_copies);
  total->readable = total->readable && c.readable;
  if (c.run_items * c.run_items * c.run_weight > total->run_items * total->run_items * total->run_weight) {
    total->run_items = c.run_items;
    total->run_weight = c.run_weight;
  }
}

} // namespace

// ---- The vocabulary -----------------------------------------------------------

namespace {
// Qwen2.5's vocabulary (151,643 tokens, 46,465 of them starting above ASCII),
// counted on 2026-12-25: the tokens whose first character is in each range.
struct BuiltinRange {
  uint32_t lo, hi;
  double tokens;
};
constexpr BuiltinRange kBuiltinRanges[] = {
    {0x80, 0x3FF, 1305},     {0x400, 0x1FFF, 10141},  {0x2000, 0x2FFF, 1457},  {0x3000, 0x4DFF, 2098},
    {0x4E00, 0x9FFF, 25635}, {0xA000, 0xFFFF, 3965},  {0x10000, 0x10FFFF, 1864},
};
constexpr double kBuiltinOtherTokens = 46465;
// A vocabulary with fewer tokens above ASCII than this says too little about
// them (a test's vocabulary of a few hundred tokens): the built-in table is used.
constexpr size_t kMinOtherTokensForProfile = 256;
} // namespace

VocabProfile::VocabProfile() = default;

VocabProfile::VocabProfile(const std::vector<std::string> &decoded_vocab) {
  vocab_size_ = decoded_vocab.size();
  for (const std::string &t : decoded_vocab) {
    if (t.empty()) continue;
    const auto b0 = static_cast<unsigned char>(t[0]);
    if (b0 < 0xC0) continue; // ASCII, or the middle of a character
    const int need = b0 >= 0xF0 ? 4 : b0 >= 0xE0 ? 3 : 2;
    uint32_t cp = need == 4 ? b0 & 0x07 : need == 3 ? b0 & 0x0F : b0 & 0x1F;
    for (int k = 1; k < need; ++k) {
      // A token that ends inside its first character: the middle of what it can become.
      const uint32_t bits = static_cast<size_t>(k) < t.size() ? static_cast<unsigned char>(t[static_cast<size_t>(k)]) & 0x3F : 0x20;
      cp = (cp << 6) | bits;
    }
    firsts_.push_back(std::min(std::max(cp, kFirstAboveAscii), kLastCodePoint));
  }
  if (firsts_.size() < kMinOtherTokensForProfile)
    firsts_.clear();
  else
    std::sort(firsts_.begin(), firsts_.end());
}

double VocabProfile::other_share(uint32_t lo, uint32_t hi) const {
  lo = std::max(lo, kFirstAboveAscii);
  if (hi < lo) return 0;
  if (!firsts_.empty()) {
    const auto a = std::lower_bound(firsts_.begin(), firsts_.end(), lo);
    const auto b = std::upper_bound(firsts_.begin(), firsts_.end(), hi);
    return static_cast<double>(b - a) / static_cast<double>(firsts_.size());
  }
  // No vocabulary: Qwen2.5's counts. Inside a range the tokens are not spread
  // evenly (a few characters start most of them), so a part of a range gets
  // the square root of its share of the range, which errs high.
  double tokens = 0;
  for (const BuiltinRange &r : kBuiltinRanges) {
    const uint32_t a = std::max(lo, r.lo), b = std::min(hi, r.hi);
    if (a > b) continue;
    tokens += r.tokens * std::sqrt((double(b) - a + 1) / (double(r.hi) - r.lo + 1));
  }
  return std::min(1.0, tokens / kBuiltinOtherTokens);
}

std::string VocabProfile::describe() const {
  if (firsts_.empty()) return "the built-in table (Qwen2.5)";
  return std::to_string(firsts_.size()) + " of " + std::to_string(vocab_size_) + " tokens of this vocabulary";
}

double item_weight(const std::bitset<128> &ascii, double other_share) {
  // The weight follows how many of the vocabulary's tokens a run of the item
  // can swallow, not how many characters the class has: 16 times `\s?` (6
  // ASCII characters) costs more than 16 times `[a-z]?`, because a vocabulary
  // holds many tokens that start with a blank. The shares below are measured
  // runs of 16 items, with `a?` as 1: `[a-z]?` 5, `[a-zA-Z]?` 12.3, `\s?` 23,
  // every character above ASCII 6.7, `.?` 61. Of `\s`, the space is almost all
  // (Qwen2.5: 53,021 of its 54,396 tokens that start with a blank start with a
  // space). Digits measured near 0 with Qwen2.5, whose tokens hold one digit
  // each; they get the share of punctuation, because other vocabularies have
  // tokens of several digits.
  //
  // Above ASCII the weight is 6.7 times the share of the vocabulary's tokens
  // above ASCII that the class can start (VocabProfile::other_share), not the
  // share of code points: `[\u4e00-\u9fff]?` holds 55 % of those tokens and 2 %
  // of the code points, and costs a little more than half of what every
  // character above ASCII costs. Cyrillic, Latin-1, kana, Hangul and emoji each
  // cost less than a tenth of it.
  double w = 0;
  for (int c = 0; c < 128; ++c) {
    if (!ascii.test(static_cast<size_t>(c))) continue;
    if (c >= 'a' && c <= 'z') w += 5.0 / 26;
    else if (c >= 'A' && c <= 'Z') w += 7.3 / 26;
    else if (c == ' ') w += 21.0;
    else if (c >= '\t' && c <= '\r') w += 2.0 / 5;
    else if (c > ' ' && c < 127) w += 19.0 / 42;
  }
  w += kWeightAboveAscii * std::clamp(other_share, 0.0, 1.0);
  return std::max(1.0, w);
}

namespace {
GrammarCost regex_cost_with(const std::string &regex, bool pattern, const VocabProfile *vocab,
                            bool *dead = nullptr) {
  Ast ast;
  ast.automaton = pattern;
  ast.rules.push_back(Rule{});
  Builder b(&ast);
  b.open();
  if (!read_regex(regex, &ast, &b)) {
    ast.readable = false;
    while (b.depth() > 2) b.item(b.close());
  }
  ast.rules[0].body = b.close();
  return estimate(ast, pattern, vocab, dead);
}

// Where a JSON schema keeps sub-schemas by name: every value is a schema,
// whatever its key is called.
bool is_schema_map_keyword(const std::string &key) {
  return key == "properties" || key == "patternProperties" || key == "$defs" || key == "definitions" ||
         key == "dependentSchemas";
}
// Keywords whose value is data, not schema.
bool is_data_keyword(const std::string &key) {
  return key == "enum" || key == "const" || key == "default" || key == "examples";
}
// Does a `$ref` step through a data keyword (`#/default/x`)? XGrammar follows
// a `$ref` wherever it points, so the data there is then a schema.
bool ref_enters_data(const std::string &ref) {
  size_t start = 0;
  while (start <= ref.size()) {
    const size_t end = std::min(ref.find('/', start), ref.size());
    if (is_data_keyword(ref.substr(start, end - start))) return true;
    start = end + 1;
  }
  return false;
}
} // namespace

GrammarCost regex_cost(const std::string &regex, const VocabProfile *vocab) {
  return regex_cost_with(regex, false, vocab);
}
// A JSON string holds `"`, a backslash and a control character only escaped, and XGrammar
// reads a `pattern` as the text of the string. So an item that needs one of them leads
// nowhere, as in `(\s*"a": \w+,?)?`. And when the whole pattern needs one, XGrammar
// compiles it as it compiles a regex. One character above ASCII, or a control character,
// written as itself anywhere has the second effect too. The higher of the two estimates
// then.
GrammarCost schema_pattern_cost(const std::string &pattern, const VocabProfile *vocab) {
  bool dead = false;
  GrammarCost cost = regex_cost_with(pattern, true, vocab, &dead);
  if (dead && cost.readable) return regex_cost_with(pattern, false, vocab);
  auto plain = [](unsigned char c) { return c >= 0x20 && c < 0x7F; };
  if (std::all_of(pattern.begin(), pattern.end(), plain)) return cost;
  GrammarCost regex = regex_cost_with(pattern, false, vocab);
  const double units = std::max(cost.units, regex.units);
  if (regex.run_units > cost.run_units) cost = std::move(regex);
  cost.units = units;
  return cost;
}

GrammarCost ebnf_cost(const std::string &ebnf, const VocabProfile *vocab) {
  Ast ast;
  read_ebnf(ebnf, &ast);
  if (!ast.readable) {
    GrammarCost c;
    c.readable = false;
    return c;
  }
  return estimate(ast, false, vocab);
}

GrammarCost schema_patterns_cost(const std::string &text, const VocabProfile *vocab, size_t max_pattern_bytes,
                                 double stop_run_units, double stop_units) {
  const json root = json::parse(text);
  // Two tries. The first reads the keywords as JSON Schema defines them. If a
  // `$ref` points into data, the second reads every object as a schema.
  for (const bool data_is_schema : {false, true}) {
    GrammarCost total;
    bool ref_into_data = false;
    // Past a stop limit the rest is not read: the sum only grows, and a 4 MB
    // schema of 16 costly patterns held the HTTP worker for 6.6 s before its 400.
    bool over = false;
    // XGrammar compiles one string pattern once however many properties carry
    // it, so a pattern is charged the first time it is seen.
    std::unordered_set<std::string_view> seen;
    auto charge = [&](const std::string &pattern) {
      if (over || !seen.insert(pattern).second) return;
      if (max_pattern_bytes > 0 && pattern.size() > max_pattern_bytes) {
        total.longest_text = std::max(total.longest_text, pattern.size());
        return;
      }
      add_cost(&total, schema_pattern_cost(pattern, vocab));
      over = (stop_run_units > 0 && total.run_units > stop_run_units) || (stop_units > 0 && total.units > stop_units);
    };
    struct Item {
      const json *node;
      bool is_map; // an object of name -> schema
    };
    std::vector<Item> todo{{&root, false}};
    while (!todo.empty() && !over) {
      const Item item = todo.back();
      todo.pop_back();
      if (item.node->is_array()) {
        for (const auto &e : *item.node) todo.push_back({&e, false});
      } else if (item.node->is_object()) {
        for (auto it = item.node->begin(); it != item.node->end(); ++it) {
          const std::string &key = it.key();
          if (item.is_map) { // the key is a name, not a keyword
            todo.push_back({&it.value(), false});
            continue;
          }
          if (is_data_keyword(key) && !data_is_schema) continue;
          if (key == "pattern" && it.value().is_string()) charge(it.value().get_ref<const std::string &>());
          if (key == "$ref" && it.value().is_string() &&
              ref_enters_data(it.value().get_ref<const std::string &>()))
            ref_into_data = true;
          if (key == "patternProperties" && it.value().is_object())
            for (auto p = it.value().begin(); p != it.value().end(); ++p) charge(p.key());
          todo.push_back({&it.value(), is_schema_map_keyword(key) && it.value().is_object()});
        }
      }
    }
    if (over || !ref_into_data || data_is_schema) return total;
  }
  return GrammarCost{}; // not reached
}

GrammarCost grammar_spec_cost(const GrammarSpec &spec, const VocabProfile *vocab, size_t max_text_bytes,
                              double stop_run_units, double stop_units) {
  if (max_text_bytes > 0 && (spec.kind == GrammarSpec::Kind::kRegex || spec.kind == GrammarSpec::Kind::kEbnf) &&
      spec.text.size() > max_text_bytes) {
    GrammarCost c;
    c.longest_text = spec.text.size();
    return c;
  }
  switch (spec.kind) {
  case GrammarSpec::Kind::kRegex:
    return regex_cost(spec.text, vocab);
  case GrammarSpec::Kind::kEbnf:
    return ebnf_cost(spec.text, vocab);
  case GrammarSpec::Kind::kJsonSchema:
    return schema_patterns_cost(spec.text, vocab, max_text_bytes, stop_run_units, stop_units);
  default:
    return GrammarCost{};
  }
}

std::string describe_cost_refusal(const char *what, const GrammarCost &cost, double run_limit,
                                  double total_limit) {
  char buf[720];
  const char *width = cost.run_weight >= 30   ? "almost any character"
                      : cost.run_weight >= 8  ? "many different characters"
                      : cost.run_weight >= 2  ? "several different characters"
                                              : "one character";
  if (run_limit > 0 && cost.run_units > run_limit && cost.repeat_units > cost.run_units / 2)
    std::snprintf(buf, sizeof buf,
                  "%s is too costly to compile: an optional item stands right before a group "
                  "that repeats up to %.0f times, each copy can end in more than one place "
                  "(such as `\\s?(\\S+\\s?){0,16}`), and required text follows. Its estimated "
                  "cost is %.0f, and this server compiles at most %.0f. Make the item before the "
                  "repeat required, end each copy with a required separator, or lower the count",
                  what, cost.repeat_copies, cost.run_units, run_limit);
  else if (run_limit > 0 && cost.run_units > run_limit && cost.open_tail_units > cost.run_units / 2)
    std::snprintf(buf, sizeof buf,
                  "%s is too costly to compile: it has %.0f items in a row that may each be "
                  "empty, and items that end in a repeat (such as `(a: .+)?` or `(a: \\w{1,20})?`). "
                  "Each such repeat is compiled against every item after it. Its estimated cost is "
                  "%.0f, and this server compiles at most %.0f. End each item with a required "
                  "character such as `;` or `\\n`, or make some of the items required",
                  what, cost.run_items, cost.run_units, run_limit);
  else if (run_limit > 0 && cost.run_units > run_limit)
    std::snprintf(buf, sizeof buf,
                  "%s is too costly to compile: it has %.0f items in a row that may each be "
                  "empty (such as `x?` or `x*`), and each can start with %s. Compile time grows "
                  "faster than the square of such a run. Its estimated cost is %.0f, and this "
                  "server compiles at most %.0f. Make some of the items required, or write the "
                  "run as one counted repeat such as `x{0,%.0f}`",
                  what, cost.run_items, width, cost.run_units, run_limit, cost.run_items);
  else
    std::snprintf(buf, sizeof buf,
                  "%s is too costly to compile: its character classes and counted repeats "
                  "(`x{m,n}`) add up to an estimated cost of %.0f, and this server compiles at "
                  "most %.0f. Use fewer or shorter repeats of wide classes such as `.`",
                  what, cost.units, total_limit);
  return buf;
}

std::string describe_size_refusal(const char *what, size_t bytes, size_t limit) {
  return std::string(what) + " is " + std::to_string(bytes) + " bytes long, and this server reads at most " +
         std::to_string(limit) + " bytes of one regular expression, grammar or `pattern`";
}

} // namespace server
} // namespace tnd
