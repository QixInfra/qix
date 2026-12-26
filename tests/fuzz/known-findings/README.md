# Open findings

Inputs for findings of `fuzz_chat_template` that are not fixed yet. The smoke run (`ctest -L fuzz`)
does not replay this directory, and that target skips templates that can only be slow.
`TND_FUZZ_NO_BUDGET=1` turns that skip off:

```bash
TND_FUZZ_NO_BUDGET=1 build-fuzz/tests/fuzz/fuzz_chat_template -timeout=300 tests/fuzz/known-findings/fuzz_chat_template/deep_blocks
```

When a finding is fixed: move its input to `corpus/<target>/crash-<what>`, and remove the skip
from the target if no other finding needs it.


## fuzz_chat_template: a template can run for a long time in the renderer

| Input | What happens |
|---|---|
| `fuzz_chat_template/deep_blocks` | 400 nested `{% if %}` blocks: 46 s to read the template; 96 took 8 s, 48 took 1.7 s |
| `fuzz_chat_template/big_loop` | two nested `range(100000)` loops: did not finish in 60 s |

The renderer is minja, a fetched dependency. The time of the first input goes to minja's
tokenizer, which runs a regular-expression search over the rest of the template for each tag; the
template is then refused, because it nests deeper than 256 levels. The times are from a build with
AddressSanitizer on an Apple M-series laptop.

Neither input crashes, and neither is a vulnerability under `SECURITY.md`: the template comes from
the checkpoint (`tokenizer_config.json` or `chat_template.jinja`), not from a request, and resource
use by a model file you do not trust is out of scope. A request cannot reach these: its JSON may
nest at most 128 levels and it cannot add template code. They are written down so that the skip in
the target has a reason. A fix is a step budget in minja, through `csrc/server/patch_minja.py` or
upstream.

The nesting bound in `csrc/server/patch_minja.py` refuses a macro that calls itself (seed
`corpus/fuzz_chat_template/crash-recursive-macro`).

The seed `corpus/fuzz_chat_template/crash-deep-parens` (1,500 nested parentheses) is refused by
the same bound, but only after about 4 s of processor time under AddressSanitizer, against
0.03 s for an ordinary seed: the cost is the tokenizer's search described above, once per level
until the bound stops it. Every smoke run replays the seed, so on a machine under heavy load
that one input can pass the driver's 25 s limit; run it again when the machine is quiet before
reading it as a hang.

The server refuses a hex escape that names no code point before XGrammar reads it
(`csrc/server/grammar_compiler.cpp`), in a regular expression, an EBNF grammar and a schema's
`pattern` or `patternProperties` key. The schema check reads the parsed strings, because JSON can
write the `x` as `\u0078`.

