<!-- DRAFT. Placeholders: <SECURITY_EMAIL> (the security contact is not named yet) and the response targets in "What happens after you report" (not signed off). -->

# Security policy

## Supported versions

Security fixes go to the default branch and into the latest `0.x` release only. Older releases get no
fixes.

## Reporting a vulnerability

Report vulnerabilities privately. **Do not open a public issue, discussion or pull request for a
suspected vulnerability.**

Use either channel:

1. **GitHub private vulnerability reporting** (preferred):
   https://github.com/Iturainfra/qix/security/advisories/new
2. **Email**: `<SECURITY_EMAIL>` (placeholder: the address is not published yet)

Please include:

- The affected commit SHA or version.
- The component (see [Scope](#scope)) and the entry point an attacker uses: an HTTP route, a
  command-line flag, a file or an environment variable.
- A minimal reproduction: a script, a request or a file, and the command that runs it.
- What the attacker gains, and what access they need first.
- Whether you plan to publish, and when.

A report must describe a problem you reproduced. A report written by an AI tool with no
reproduction is closed. A duplicate of a known issue is credited to the first reporter only.

## What happens after you report

| Step | Meaning | Target (placeholder) |
|---|---|---|
| Acknowledged | A maintainer replies to the reporter | Within 3 business days of receipt |
| Triaged | Scope and severity are decided and sent to the reporter, with the reasoning | Within 10 business days of the acknowledgement |
| Fix in progress | A fix is developed, in private for a serious issue | A status update at least every 14 days |
| Disclosed | The GitHub security advisory is published, with a CVE where one applies | On or after the fix; 90 days after the acknowledgement at the latest, unless the reporter agrees to another date |

Reporters are credited in the advisory unless they ask not to be.

## What qix trusts today

Read [docs/user/trusted-network.md](docs/user/trusted-network.md) before you expose a port. In
short:

- The server binds `127.0.0.1` by default. Another address needs an explicit `--host`.
- The server has no authentication and no TLS of its own. Whoever reaches the port can call every
  route, unless an admission plugin adds an identity check ([docs/user/plugins.md](docs/user/plugins.md)).
- The sockets between the ranks of a multi-GPU group have no authentication. Run them on one host
  or on an isolated network.

## Scope

### In scope

- **The HTTP server**: request parsing, JSON handling, streaming, chat-template rendering and
  structured output.
- **The launcher and the Python package**: argument and environment handling, and the files qix
  writes.
- **Native modules and GPU kernels**: memory-safety bugs (an out-of-bounds read or write, a
  use-after-free, an integer overflow in a size) that an API input can reach, such as the prompt
  length, `max_tokens`, sampling parameters or the batch shape.
- **The plugin host**: loading and calling plugins named in `--plugin-config`.
- **The build**: the build files and workflows in this repository.

### Out of scope

These are not treated as vulnerabilities in qix. Some are still worth a normal bug report.

- **Untrusted model files.** Weights, tokenizers, configuration or pickled files from a source
  you do not trust. A model file can run code when it is loaded.
- **What a model says.** Prompt injection, jailbreaks, and harmful or wrong output. A chat
  template that corrupts memory or runs code in the renderer **is** in scope.
- **A deployment that ignores the trust model above.** For example, a server bound to a public
  interface with no identity check in front of it.
- **Resource use inside the configured limits.** A request that uses the GPU time or memory its
  parameters ask for.
- **Vulnerabilities in third-party code** (listed in [NOTICE](NOTICE)) that qix does not make
  reachable or worse. Report those upstream.
- **Physical and side-channel attacks on shared GPUs.**

## Fuzzed parsers

The parsers in this repository that read a request, a model file, a config file or the frames
of a tensor-parallel group have fuzz tests in [tests/fuzz](tests/fuzz/README.md); the table lists
them, and the paragraph under it lists what has none yet. A test passes an input when the parser returns or refuses it
with an error. A crash or a sanitizer report is a bug, and it is fixed in this repository; so is
a hang on bytes a request can send. Each crashing input stays in the test's seed set.

`fuzz_chat_template` skips a template that loops over a computed range or has more than 32 tags,
so that a run stays short (a template is a model file, and its run time is
[out of scope](#out-of-scope)). `fuzz_structured_output` reads a regular expression, a grammar or a
schema with a `pattern` of at most 256 bytes.

| Target | The bytes it reads | The code it runs |
|---|---|---|
| `fuzz_request_body` | The JSON body of `/v1/chat/completions` and `/v1/completions` | `csrc/server/openai_schema.cpp`, the tool and structured-output checks, prompt rendering and tokenizing |
| `fuzz_structured_output` | `response_format` and `structured_outputs`: a JSON schema, a regular expression, an EBNF grammar, a list of choices | `csrc/server/grammar_compiler.cpp` |
| `fuzz_chat_template` | A checkpoint's Jinja chat template, with a request's messages, tools and `chat_template_kwargs` | `csrc/server/chat_template.cpp`, `csrc/server/dsv4_chat.cpp` |
| `fuzz_tool_calls` | The text a model generates: tool calls in each reply format, Harmony channels, reasoning blocks | `csrc/server/tool_calls.cpp`, `csrc/server/harmony_stream.cpp`, `csrc/server/dsv4_chat.cpp` |
| `fuzz_tokenizer_files` | `tokenizer_config.json`, `generation_config.json`, `chat_template.jinja`, `tokenizer.json` | `csrc/tokenize/tokenizer.cpp` |
| `fuzz_plugin_file` | The plugin config file (`--plugin-config`) | `csrc/plugin_host/config.cpp` |
| `fuzz_tp_frame` | The frames between the GPU processes of a tensor-parallel group | `csrc/distributed/tp_batch_channel.cpp` |
| `fuzz_rank_mesh` | The rank mesh file of a multi-node group | `csrc/distributed/rank_mesh.cpp` |
| `fuzz_node_router` | What the node router reads of a request: the JSON body, the session header, `X-Request-Deadline-Ms`; an `--upstream` address | `csrc/distributed/node_router.cpp`, `csrc/server/deadline_header.h` |
| `fuzz_launcher` | A checkpoint's `config.json`, a serving profile file, `QIX_ARGS`, `--assume-node`, `CUDA_VISIBLE_DEVICES` | `csrc/serve_auto/` |
| `test_fuzz_python_parsers.py` | Safetensors file headers, `generation_config.json`, the sampling profile registry, `nvidia-smi topo -m` output, the `QIX_*` variables | `python/tnd/serve.py`, `generation_config.py`, `sampling_profiles.py`, `tp_topology.py`, `qix_settings.py` |

Not fuzzed here: the HTTP wire format (cpp-httplib), the tokenizer model inside `tokenizer.json`
(the Hugging Face tokenizers library), tensor data in weight files (the safetensors library),
and Raft messages (NuRaft). Those parsers are third-party code. Also not fuzzed: the fixed-size
frames of the expert-parallel coordinator and of the rank rendezvous, which are read inside their
socket loops. Slow inputs that `fuzz_chat_template` skips are listed in
[tests/fuzz/known-findings](tests/fuzz/known-findings/README.md).

