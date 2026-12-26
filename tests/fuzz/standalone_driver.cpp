// standalone_driver.cpp -- runs a libFuzzer-style target without libFuzzer.
//
// Every target in this directory defines LLVMFuzzerTestOneInput. Built with clang and
// -fsanitize=fuzzer, libFuzzer supplies main() and this file is not compiled. Any other compiler
// (GCC, Apple clang) links this file instead, so the same targets build and run everywhere:
//
//   fuzz_x [-runs=N] [-max_total_time=S] [-max_len=N] [-seed=N] [-timeout=S] [-artifact_prefix=P]
//          [corpus dir or file]...
//
// It first replays every corpus file, then mutates corpus inputs (bit flips, byte edits, block
// copies, splices of two inputs, tokens taken from the corpus) until N runs or S seconds have passed.
// It has no coverage feedback, so it is a smoke test and a regression replay, not a replacement for
// libFuzzer. The flag names are libFuzzer's, so one CTest command line drives both engines.
//
// An input that crashes, throws out of the target or runs past -timeout is written to
// <artifact_prefix>crash-<hash> before the process dies (-artifact_prefix=DIR/, as in libFuzzer;
// the working directory without it), so it can be replayed: fuzz_x crash-<hash>.
#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

namespace {

// The input being run, for the signal handler. Written before each call, read only on a crash.
const uint8_t *g_cur = nullptr;
size_t g_cur_size = 0;

// -artifact_prefix, as in libFuzzer: where a crashing input is written. Fixed before the first run.
char g_artifact_prefix[512] = "";

// Async-signal-safe: open/write/_exit only.
void dump_current_input(int sig) {
  uint64_t h = 1469598103934665603ull;  // FNV-1a, to name the file
  for (size_t i = 0; i < g_cur_size; ++i) h = (h ^ g_cur[i]) * 1099511628211ull;
  char name[sizeof(g_artifact_prefix) + 32];
  size_t n = 0;
  while (g_artifact_prefix[n] != '\0') { name[n] = g_artifact_prefix[n]; ++n; }
  for (const char *c = "crash-"; *c != '\0'; ++c) name[n++] = *c;
  static const char hex[] = "0123456789abcdef";
  for (int i = 0; i < 16; ++i) name[n++] = hex[(h >> (60 - 4 * i)) & 15];
  name[n] = '\0';
  const int fd = ::open(name, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd >= 0) {
    size_t off = 0;
    while (off < g_cur_size) {
      const ssize_t w = ::write(fd, g_cur + off, g_cur_size - off);
      if (w <= 0) break;
      off += static_cast<size_t>(w);
    }
    ::close(fd);
  }
  const char *what = sig == SIGALRM ? "\nfuzz: TIMEOUT, input saved to " : "\nfuzz: CRASH, input saved to ";
  (void)!::write(2, what, std::strlen(what));
  (void)!::write(2, name, n);
  (void)!::write(2, "\n", 1);
  if (sig == 0) return;  // a sanitizer report: the sanitizer ends the process itself
  if (sig == SIGALRM) ::_exit(70);
  std::signal(sig, SIG_DFL);
  ::raise(sig);
}

// AddressSanitizer and UBSan call this on a report. Looked up by name at start, so the driver
// links the same way with and without a sanitizer runtime.
void on_sanitizer_death() { dump_current_input(0); }

struct Rng {  // splitmix64: the run is reproducible from -seed
  uint64_t s;
  uint64_t next() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  size_t below(size_t n) { return n == 0 ? 0 : static_cast<size_t>(next() % n); }
};

using Bytes = std::vector<uint8_t>;

bool read_file(const std::string &path, Bytes *out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  out->assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  return true;
}

void collect(const std::string &path, std::vector<std::pair<std::string, Bytes>> *corpus) {
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) {
    std::fprintf(stderr, "fuzz: cannot read %s\n", path.c_str());
    std::exit(2);
  }
  if (S_ISDIR(st.st_mode)) {
    std::vector<std::string> names;
    if (DIR *d = ::opendir(path.c_str())) {
      while (const dirent *e = ::readdir(d))
        if (e->d_name[0] != '.') names.emplace_back(e->d_name);
      ::closedir(d);
    }
    std::sort(names.begin(), names.end());  // a fixed order, so a seed reproduces a run
    for (const std::string &n : names) collect(path + "/" + n, corpus);
    return;
  }
  Bytes b;
  if (read_file(path, &b)) corpus->emplace_back(path, std::move(b));
}

// Tokens for the dictionary mutation: runs of printable bytes between JSON-ish separators.
std::vector<Bytes> tokens_of(const std::vector<std::pair<std::string, Bytes>> &corpus) {
  std::vector<Bytes> out;
  for (const auto &entry : corpus) {
    const Bytes &b = entry.second;
    size_t i = 0;
    while (i < b.size() && out.size() < 4096) {
      size_t j = i;
      while (j < b.size() && j - i < 48 && b[j] > 0x20 && b[j] < 0x7f && b[j] != ',' && b[j] != ':') ++j;
      if (j > i + 1) out.emplace_back(b.begin() + i, b.begin() + j);
      i = j + 1;
    }
  }
  static const char *const kExtra[] = {"{", "}", "[", "]", "\"", "\\", "\\u0000", "\\ud800", "null", "true",
                                       "-1", "0", "1e999", "-0", "2147483648", "9223372036854775808",
                                       "4294967295", "1e-400", "NaN", "\xff", "\xc0\x80", "\xed\xa0\x80",
                                       "{{", "}}", "{%", "%}", "$ref", "\n", "\r\n", ":", ","};
  for (const char *t : kExtra) out.emplace_back(t, t + std::strlen(t));
  return out;
}

void mutate(Bytes &b, Rng &rng, const std::vector<std::pair<std::string, Bytes>> &corpus,
            const std::vector<Bytes> &tokens, size_t max_len) {
  static const uint8_t kInteresting[] = {0x00, 0x01, 0x7f, 0x80, 0xff, '"', '\\', '{', '}', '[', ']', '\n'};
  const int rounds = 1 + static_cast<int>(rng.below(4));
  for (int r = 0; r < rounds; ++r) {
    switch (rng.below(10)) {
      case 0:  // flip one bit
        if (!b.empty()) b[rng.below(b.size())] ^= static_cast<uint8_t>(1u << rng.below(8));
        break;
      case 1:  // set one byte to a boundary value
        if (!b.empty()) b[rng.below(b.size())] = kInteresting[rng.below(sizeof(kInteresting))];
        break;
      case 2:  // set one byte to a random value
        if (!b.empty()) b[rng.below(b.size())] = static_cast<uint8_t>(rng.next());
        break;
      case 3: {  // erase a block
        if (b.empty()) break;
        const size_t at = rng.below(b.size());
        const size_t n = 1 + rng.below(std::min<size_t>(b.size() - at, 32));
        b.erase(b.begin() + at, b.begin() + at + n);
        break;
      }
      case 4: {  // insert random bytes
        const size_t at = rng.below(b.size() + 1);
        const size_t n = 1 + rng.below(8);
        Bytes ins(n);
        for (uint8_t &c : ins) c = static_cast<uint8_t>(rng.next());
        b.insert(b.begin() + at, ins.begin(), ins.end());
        break;
      }
      case 5: {  // copy a block of the input to another place in it
        if (b.empty()) break;
        const size_t from = rng.below(b.size());
        const size_t n = 1 + rng.below(std::min<size_t>(b.size() - from, 64));
        const Bytes block(b.begin() + from, b.begin() + from + n);
        const size_t at = rng.below(b.size() + 1);
        b.insert(b.begin() + at, block.begin(), block.end());
        break;
      }
      case 6: {  // splice: this input's head, another input's tail
        if (corpus.empty()) break;
        const Bytes &other = corpus[rng.below(corpus.size())].second;
        if (other.empty()) break;
        const size_t cut = rng.below(b.size() + 1);
        const size_t from = rng.below(other.size());
        b.resize(cut);
        b.insert(b.end(), other.begin() + from, other.end());
        break;
      }
      case 7:
      case 8: {  // insert or overwrite with a token
        const Bytes &t = tokens[rng.below(tokens.size())];
        const size_t at = rng.below(b.size() + 1);
        if (rng.below(2) == 0 && at + t.size() <= b.size()) std::copy(t.begin(), t.end(), b.begin() + at);
        else b.insert(b.begin() + at, t.begin(), t.end());
        break;
      }
      default: {  // repeat a block many times: deep nesting and long runs
        if (b.empty()) break;
        const size_t from = rng.below(b.size());
        const size_t n = 1 + rng.below(std::min<size_t>(b.size() - from, 4));
        const Bytes block(b.begin() + from, b.begin() + from + n);
        const size_t times = 1 + rng.below(512);
        const size_t at = rng.below(b.size() + 1);
        Bytes rep;
        for (size_t i = 0; i < times && rep.size() < max_len; ++i) rep.insert(rep.end(), block.begin(), block.end());
        b.insert(b.begin() + at, rep.begin(), rep.end());
        break;
      }
    }
  }
  if (b.size() > max_len) b.resize(max_len);
}

bool flag(const char *arg, const char *name, long long *value) {
  const size_t n = std::strlen(name);
  if (std::strncmp(arg, name, n) != 0 || arg[n] != '=') return false;
  *value = std::atoll(arg + n + 1);
  return true;
}

}  // namespace

// libFuzzer refuses one allocation above its -malloc_limit_mb (2 GB by default). This is the
// same bound for a build with AddressSanitizer and no libFuzzer: a length field that asks for
// more is reported at the allocation, not when the machine runs out of memory.
extern "C" __attribute__((used, visibility("default"))) const char *__asan_default_options() {
  return "max_allocation_size_mb=2048:allocator_may_return_null=0";
}

int main(int argc, char **argv) {
  long long runs = -1, max_total_time = 0, max_len = 4096, seed = 1, timeout = 25;
  std::vector<std::pair<std::string, Bytes>> corpus;
  for (int i = 1; i < argc; ++i) {
    const char *a = argv[i];
    if (a[0] == '-') {
      if (flag(a, "-runs", &runs) || flag(a, "-max_total_time", &max_total_time) ||
          flag(a, "-max_len", &max_len) || flag(a, "-seed", &seed) || flag(a, "-timeout", &timeout))
        continue;
      if (std::strncmp(a, "-artifact_prefix=", 17) == 0) {
        std::snprintf(g_artifact_prefix, sizeof(g_artifact_prefix), "%s", a + 17);
        continue;
      }
      std::fprintf(stderr, "fuzz: ignoring %s (a libFuzzer flag this driver does not have)\n", a);
      continue;
    }
    collect(a, &corpus);
  }
  if (max_len < 1) max_len = 1;
  // With neither bound given, replay the corpus only.
  if (runs < 0 && max_total_time <= 0) runs = 0;

  for (int sig : {SIGSEGV, SIGBUS, SIGABRT, SIGFPE, SIGILL, SIGALRM}) std::signal(sig, dump_current_input);
  if (void *set_cb = ::dlsym(RTLD_DEFAULT, "__sanitizer_set_death_callback"))
    reinterpret_cast<void (*)(void (*)(void))>(set_cb)(on_sanitizer_death);

  auto run_one = [&](const Bytes &b) {
    // A copy with no spare capacity, so AddressSanitizer sees a read one byte past the end.
    uint8_t *copy = static_cast<uint8_t *>(std::malloc(b.size() ? b.size() : 1));
    if (!b.empty()) std::memcpy(copy, b.data(), b.size());
    g_cur = copy;
    g_cur_size = b.size();
    if (timeout > 0) ::alarm(static_cast<unsigned>(timeout));
    LLVMFuzzerTestOneInput(copy, b.size());
    ::alarm(0);
    g_cur = nullptr;
    g_cur_size = 0;
    std::free(copy);
  };

  const auto start = std::chrono::steady_clock::now();
  auto elapsed = [&] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  };

  for (const auto &entry : corpus) run_one(entry.second);
  const size_t replayed = corpus.size();
  run_one(Bytes{});  // the empty input, always

  const std::vector<Bytes> tokens = tokens_of(corpus);
  Rng rng{static_cast<uint64_t>(seed)};
  long long done = 0;
  Bytes cur;
  while ((runs < 0 || done < runs) && (max_total_time <= 0 || elapsed() < static_cast<double>(max_total_time))) {
    // Mostly a fresh corpus input; sometimes keep mutating the last one, to drift further.
    if (cur.empty() || corpus.empty() || rng.below(4) != 0)
      cur = corpus.empty() ? Bytes{} : corpus[rng.below(corpus.size())].second;
    mutate(cur, rng, corpus, tokens, static_cast<size_t>(max_len));
    run_one(cur);
    ++done;
  }
  std::fprintf(stderr, "fuzz: standalone driver: %zu corpus inputs replayed, %lld mutated inputs run, %.1f s, seed %lld: no crash\n",
               replayed, done, elapsed(), seed);
  return 0;
}
