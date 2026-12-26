// Measures XGrammar compile time against grammar_cost.h's estimate, so the
// model's constants and the refusal limit can be fitted again when XGrammar or
// the reference vocabulary changes. Not a test: no ctest entry.
//
//   tnd_grammar_compile_cost_bench <tokenizer.json> <vocab_size> <stop_id> <cases.tsv>
//       [--threads N] [--stop-family-after-ms M] [--estimate-only 1]
//
// One case per line of cases.tsv: `kind <TAB> counts <TAB> text`.
//   kind    regex | pattern (the regex as a JSON schema's `pattern`) |
//           ebnf (the text is the body of `root ::= `) | grammar (a whole EBNF
//           grammar) | schema (a whole JSON schema)
//   counts  comma-separated values of N, or `-` (or a name) for a text with no
//           placeholder; tests/fixtures/server_grammar_cost/realistic_patterns.tsv
//           has a name there, so the bench reads that file too
//   text    `@N@` is replaced by N, `@R:unit@` by `unit` written N times, and
//           `<LF>` by a line feed (between the rules of a grammar)
// A family (one line) stops at the first N that takes longer than M ms (default
// 8,000), because XGrammar cannot be stopped.
//
// Output, one line per compile: kind, N, estimate, the estimate's run part,
// readable, wall ms, CPU ms, text. The estimate is the service's: it weighs
// characters above ASCII with the loaded vocabulary. --estimate-only 1 prints
// the estimates and compiles nothing (ms and CPU ms are then 0).
// Each compile gets a new compiler, so no cache of an earlier case helps it.

#include <chrono>
#include <sys/resource.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "csrc/server/grammar_compiler.h"
#include "csrc/server/grammar_cost.h"

namespace {

std::string replace_all(std::string s, const std::string &from, const std::string &to) {
  for (size_t p = 0; (p = s.find(from, p)) != std::string::npos; p += to.size())
    s.replace(p, from.size(), to);
  return s;
}

std::string expand(const std::string &text, int n) {
  std::string out = replace_all(text, "<LF>", "\n");
  out = replace_all(out, "@N@", std::to_string(n));
  for (size_t p; (p = out.find("@R:")) != std::string::npos;) {
    const size_t end = out.find('@', p + 3);
    if (end == std::string::npos) break;
    const std::string unit = out.substr(p + 3, end - p - 3);
    std::string rep;
    for (int i = 0; i < n; ++i) rep += unit;
    out.replace(p, end - p + 1, rep);
  }
  return out;
}

// CPU time this process has used, in ms. On a busy machine it says more than
// the wall clock: the bench does nothing but the compile.
double cpu_ms() {
  rusage u{};
  getrusage(RUSAGE_SELF, &u);
  return (u.ru_utime.tv_sec + u.ru_stime.tv_sec) * 1e3 + (u.ru_utime.tv_usec + u.ru_stime.tv_usec) / 1e3;
}

std::string json_string(const std::string &s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    if (c == '\n') { o += "\\n"; continue; }
    o += c;
  }
  return o + "\"";
}

} // namespace

int main(int argc, char **argv) {
  using namespace tnd::server;
  if (argc < 5) {
    std::fprintf(stderr, "usage: %s <tokenizer.json> <vocab_size> <stop_id> <cases.tsv> "
                         "[--threads N] [--stop-family-after-ms M]\n", argv[0]);
    return 2;
  }
  const std::string tokenizer = argv[1];
  const int vocab_size = std::atoi(argv[2]);
  const int stop_id = std::atoi(argv[3]);
  int threads = 1;
  double stop_after_ms = 8000;
  bool estimate_only = false;
  for (int i = 5; i + 1 < argc; i += 2) {
    const std::string flag = argv[i];
    if (flag == "--threads") threads = std::atoi(argv[i + 1]);
    if (flag == "--stop-family-after-ms") stop_after_ms = std::atof(argv[i + 1]);
    if (flag == "--estimate-only") estimate_only = std::atoi(argv[i + 1]) != 0;
  }
  GrammarCompilerOptions options;
  options.compile_slots = 1;
  options.compile_threads = threads;
  options.max_run_cost = 0; // measure everything: no refusal
  options.max_compile_cost = 0;
  options.max_text_bytes = 0;
  std::unique_ptr<GrammarCompilerService> estimator;

  std::ifstream in(argv[4]);
  std::string line;
  std::printf("kind\tN\testimate\trun_estimate\treadable\tms\tcpu_ms\ttext\n");
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    const size_t t1 = line.find('\t'), t2 = line.find('\t', t1 + 1);
    if (t1 == std::string::npos || t2 == std::string::npos) continue;
    const std::string kind = line.substr(0, t1), counts = line.substr(t1 + 1, t2 - t1 - 1);
    const std::string text = line.substr(t2 + 1);
    std::vector<int> ns;
    const bool named = counts != "-" && counts.find_first_not_of("0123456789,") != std::string::npos;
    if (counts == "-" || named) {
      ns.push_back(0);
    } else {
      for (size_t p = 0; p < counts.size();) {
        ns.push_back(std::atoi(counts.c_str() + p));
        const size_t comma = counts.find(',', p);
        if (comma == std::string::npos) break;
        p = comma + 1;
      }
    }
    for (int n : ns) {
      const std::string body = expand(text, n);
      GrammarSpec spec;
      if (kind == "regex") {
        spec = {GrammarSpec::Kind::kRegex, body};
      } else if (kind == "pattern") {
        spec = {GrammarSpec::Kind::kJsonSchema,
                "{\"type\":\"string\",\"pattern\":" + json_string(body) + "}"};
      } else if (kind == "ebnf") {
        spec = {GrammarSpec::Kind::kEbnf, "root ::= " + body + "\n"};
      } else if (kind == "grammar") {
        spec = {GrammarSpec::Kind::kEbnf, body};
      } else if (kind == "schema") {
        spec = {GrammarSpec::Kind::kJsonSchema, body};
      } else {
        continue;
      }
      if (!estimator || !estimate_only)
        estimator = GrammarCompilerService::from_tokenizer_json(tokenizer, vocab_size, {stop_id}, options);
      GrammarCompilerService *service = estimator.get();
      GrammarCost cost;
      std::string error;
      try {
        cost = service->estimate(spec);
      } catch (const std::exception &e) {
        error = e.what();
      }
      const auto t0 = std::chrono::steady_clock::now();
      const double cpu0 = cpu_ms();
      try {
        if (!estimate_only && error.empty()) service->compile(spec);
      } catch (const std::exception &e) {
        error = e.what();
      }
      const double ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      const double cpu = cpu_ms() - cpu0;
      std::string shown = named ? counts : body.size() > 60 ? body.substr(0, 57) + "..." : body;
      shown = replace_all(shown, "\n", "\\n");
      std::printf("%s\t%d\t%.1f\t%.1f\t%d\t%.1f\t%.1f\t%s%s\n", kind.c_str(), n, cost.units, cost.run_units,
                  cost.readable ? 1 : 0, ms, cpu,
                  shown.c_str(), error.empty() ? "" : ("\tERROR " + error.substr(0, 80)).c_str());
      std::fflush(stdout);
      if (cpu > stop_after_ms) break;
    }
  }
  return 0;
}
