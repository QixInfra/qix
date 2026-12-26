"""Token sampling from logits."""

import logging
import os

import numpy as np
import torch
from typing import NamedTuple

from tnd.kernels.argmax_rows import argmax_rows

from tnd import _abi
from tnd import _cuda_ops as _cops
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Try to load CUDA sampling ops.
#
# This .so also registers the `torch.classes.tnd_paged.CUDAGraphBuffers`
# custom class consumed by CUDAGraphRunner. If we fail to load it here the
# decode path silently falls back to eager (10-20% throughput regression on
# small batches, much worse on large ones). Make every reasonable install
# layout discoverable, and always try the ld.so cache as a last resort.
# Torch-free bundle: the CUDA ops come from tnd._paged_cuda (loaded by tnd._cuda_ops),
# so skip the libtnd_paged_cuda.so (torch dispatcher) dlopen entirely — it may not
# exist, and loading it is unnecessary when TND_TORCHFREE_OPS=1.
_cuda_ops_available = _cops.torchfree_enabled()
_lib_dir = os.path.dirname(os.path.abspath(__file__))
# A pip-installed CUDA wheel records the torch its library was linked against
# (tnd/abi.json). Another torch cannot load it; refuse here with both versions
# named instead of warning and serving eager (tnd/_abi.py). No manifest, no check.
if not _cuda_ops_available:
    _abi.require_matching_torch(torch.__version__, _lib_dir)
_lib_candidates = [
    os.path.join(_lib_dir, "libtnd_paged_cuda.so"),                     # package-local (sdist / wheel)
    os.path.join(_lib_dir, "..", "libtnd_paged_cuda.so"),               # CMake build dir (build/, build_t28/, …): lib sits one level up from the copied tnd/ package — NOT hardcoded to a dir named "build"
    os.path.join(_lib_dir, "..", "..", "build", "libtnd_paged_cuda.so"),
    os.path.join(_lib_dir, "..", "..", "lib", "libtnd_paged_cuda.so"),
    os.path.join(_lib_dir, "..", "lib", "libtnd_paged_cuda.so"),
    "/usr/lib/x86_64-linux-gnu/libtnd_paged_cuda.so",                   # DEB install (amd64)
    "/usr/lib/aarch64-linux-gnu/libtnd_paged_cuda.so",                  # DEB install (arm64)
    "/usr/local/lib/libtnd_paged_cuda.so",                              # `make install` default
    "/usr/lib/libtnd_paged_cuda.so",
]
for _lib_path in ([] if _cuda_ops_available else _lib_candidates):
    try:
        if os.path.exists(_lib_path):
            torch.ops.load_library(_lib_path)
            _cuda_ops_available = True
            logger.info(f"Loaded CUDA sampling ops from {_lib_path}")
            break
    except Exception as e:
        logger.warning(f"load_library({_lib_path}) failed: {e}")

# Final fallback: let the dynamic linker resolve via LD_LIBRARY_PATH /
# /etc/ld.so.cache. This is the path that actually works post-`ldconfig`
# on a DEB install when none of the explicit candidates above exist
# (e.g. distro-specific multiarch dirs).
if not _cuda_ops_available:
    try:
        torch.ops.load_library("libtnd_paged_cuda.so")
        _cuda_ops_available = True
        logger.info("Loaded CUDA sampling ops via ldconfig cache")
    except Exception as e2:
        logger.warning(
            "CUDA sampling ops and CUDAGraphBuffers torch class are NOT loaded — "
            "decode will use eager fallback (slower). "
            f"Last dlopen error: {e2}"
        )


# ---------------------------------------------------------------------------
# Seeded sampling (B2)
#
# Per-request reproducible sampling via the Gumbel-max trick, enhanced from
# SGLang's ``multinomial_with_seed``
# (examples/sglang/python/sglang/srt/layers/sampler.py:559-599) and its
# Triton MurmurHash3 (examples/sglang/.../layers/utils/hash.py). We keep a
# pure-torch hash (no Triton dependency, runs on any device, capture-safe)
# because the RNG is a *pure function* of (seed, token-position, vocab-column)
# — never the global generator state. That is the only sampling method that is
# simultaneously reproducible, independent across rows, and correct under CUDA
# graph replay (torch.multinomial captured in a graph freezes its RNG offset).
#
# float64 throughout: over a 128K-152K vocab, fp32 Gumbel noise mis-ranks
# low-probability tokens (SGLang keeps this in fp64 for the same reason).

_FMIX32_C1 = 0x85EBCA6B
_FMIX32_C2 = 0xC2B2AE35
_U32 = 0xFFFFFFFF


def _murmur_hash32(seeds_i64: torch.Tensor, positions_i64: torch.Tensor,
                   col_i64: torch.Tensor) -> torch.Tensor:
    """Deterministic well-mixed 32-bit hash of (seed, position, column).

    Args:
        seeds_i64: [n] int64 per-row seed.
        positions_i64: [n] int64 per-row token position (advances the stream
            each decode step so successive tokens draw fresh noise).
        col_i64: [m] int64 vocab column indices (``arange(vocab)``).

    Returns:
        [n, m] int64 with values in ``[0, 2**32)`` — a uniform hash per cell.

    Uses MurmurHash3's ``fmix32`` finalizer over a 32-bit mix of the four
    inputs (seed split into hi/lo words). Not a cryptographic hash; a
    well-distributed, branch-free, fully-vectorized mixer sufficient for
    sampling noise.
    """
    n = seeds_i64.shape[0]
    m = col_i64.shape[0]
    s_lo = (seeds_i64 & _U32).view(n, 1)
    s_hi = ((seeds_i64 >> 32) & _U32).view(n, 1)
    pos = (positions_i64 & _U32).view(n, 1)
    col = (col_i64 & _U32).view(1, m)
    # Initial avalanche of the four 32-bit lanes with distinct odd constants.
    h = (s_lo * 0x9E3779B1 + s_hi * 0x85EBCA77
         + pos * 0xC2B2AE3D + col * 0x27D4EB2F) & _U32
    # fmix32 finalizer.
    h ^= h >> 16
    h = (h * _FMIX32_C1) & _U32
    h ^= h >> 13
    h = (h * _FMIX32_C2) & _U32
    h ^= h >> 16
    return h


def _gumbel_argmax_seeded(logprobs: torch.Tensor, seeds_i64: torch.Tensor,
                          positions_i64: torch.Tensor) -> torch.Tensor:
    """Reproducible categorical sample = argmax(logprobs + Gumbel(seed,pos)).

    Args:
        logprobs: [n, vocab] natural log of the (already top-k/top-p/min-p
            filtered, renormalized) probabilities. Filtered tokens are
            ``-inf`` (log of 0) and can never be selected.
        seeds_i64: [n] int64 per-row seed.
        positions_i64: [n] int64 per-row token position.

    Returns:
        [n] int64 sampled token ids.
    """
    n, m = logprobs.shape
    col = torch.arange(m, device=logprobs.device, dtype=torch.int64)
    h = _murmur_hash32(
        seeds_i64.to(device=logprobs.device, dtype=torch.int64),
        positions_i64.to(device=logprobs.device, dtype=torch.int64),
        col,
    )
    # Midpoint-centered mapping keeps u strictly in (0, 1) (exact in float64:
    # min = 0.5 / 2^32, max = 1 - 0.5 / 2^32). Dividing by _U32 (= 2^32 - 1)
    # produced u = 1.0 when h == _U32 -> gumbel = +inf -> -inf + (+inf) = NaN
    # on masked/filtered tokens, letting argmax pick a filtered token.
    u = (h.to(torch.float64) + 0.5) / float(_U32 + 1)
    gumbel = -torch.log(-torch.log(u))            # Gumbel(0,1), always finite
    scores = logprobs.to(torch.float64) + gumbel
    return scores.argmax(dim=1)


class SamplingParams:
    """Sampling parameters for text generation.

    OpenAI-parity controls. Every field defaults to a no-op, so the
    existing greedy/temperature-only path is bit-identical unless a
    feature is explicitly requested.

    Penalties (``frequency_penalty``/``presence_penalty``) and
    ``repetition_penalty`` are applied by the fused
    ``torch.ops.tnd_paged.fused_penalties`` kernel (one launch, count +
    all three penalties); ``min_p`` is a relative nucleus filter applied
    after top-k/top-p; ``logprobs`` requests on-GPU top-k logprob
    extraction; ``seed`` makes T>0 sampling reproducible via a
    Gumbel-argmax keyed on (seed, token position).
    """

    def __init__(
        self,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = -1,
        max_new_tokens: int = 128,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,      # A1 — count-based, OpenAI semantics
        presence_penalty: float = 0.0,       # A1 — presence-based
        min_p: float = 0.0,                  # A2 — relative nucleus filter
        stop_token_ids: list[int] | None = None,
        json_schema: str | None = None,
        regex: str | None = None,
        json_object: bool = False,           # A6 — any-valid-JSON grammar
        grammar: str | None = None,          # A6 — raw EBNF/GBNF
        logprobs: int | None = None,         # A4 — top-k logprobs per token
        prompt_logprobs: int | None = None,  # A4 — (field wired; compute is a follow-up)
        seed: int | None = None,             # B2 — reproducible T>0 sampling
        ignore_eos: bool = False,            # bench-only — never stop on EOS
    ):
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.max_new_tokens = max_new_tokens
        self.repetition_penalty = repetition_penalty
        self.frequency_penalty = frequency_penalty
        self.presence_penalty = presence_penalty
        self.min_p = min_p
        self.stop_token_ids = set(stop_token_ids) if stop_token_ids else set()
        self.json_schema = json_schema
        self.regex = regex
        self.json_object = json_object
        self.grammar = grammar
        self.logprobs = logprobs
        self.prompt_logprobs = prompt_logprobs
        self.seed = seed
        self.ignore_eos = ignore_eos

    @property
    def penalties_active(self) -> bool:
        """True iff any of rep/freq/pres penalties is non-default.

        This is the *union* gate that decides whether the per-request
        output-token history must be assembled (worker.py / llm.py) and
        whether the fused-penalty kernel fires (Sampler.sample). The
        previous code gated on ``repetition_penalty`` alone, which made
        frequency/presence penalties dead even when set.
        """
        return (
            self.repetition_penalty != 1.0
            or self.frequency_penalty != 0.0
            or self.presence_penalty != 0.0
        )


class RowSampling:
    """Per-row sampling settings for one step, as device tensors.

    The C++ server batches requests with different sampling settings in one
    step and hands each row's settings over in the batch dict
    (``csrc/server/forward_bridge.h`` RowSampling). A step whose rows all share
    the batch-wide settings is "uniform" and never builds this object: it is
    sampled through the scalar ``Sampler.sample`` path exactly as before.

    Attributes are ``[n]`` tensors in batch-row order: ``temperature`` (0 =
    greedy), ``top_p`` (>= 1 = off), ``top_k`` (<= 0 = off), ``min_p`` (0 =
    off). ``all_greedy`` is a host bool computed from the host arrays, so no
    device synchronisation is needed to take the argmax-only path.
    """

    __slots__ = ("temperature", "top_p", "top_k", "min_p", "all_greedy")

    def __init__(self, temperature, top_p, top_k, min_p, all_greedy: bool):
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.all_greedy = all_greedy

    @classmethod
    def from_host(cls, rows: dict, n: int, device) -> "RowSampling":
        """Build from the host arrays ``row_sampling_inputs`` returns."""
        import numpy as np

        temp = np.asarray(rows["temperature"], dtype=np.float32)[:n]
        if temp.shape[0] != n:
            raise ValueError(
                f"row sampling arrays have {temp.shape[0]} rows, expected {n}")
        arrays = (
            temp,
            np.asarray(rows["top_p"], dtype=np.float32)[:n],
            np.asarray(rows["top_k"], dtype=np.int64)[:n],
            np.asarray(rows["min_p"], dtype=np.float32)[:n],
        )
        # On CUDA each array is copied from its own pinned buffer with
        # non_blocking=True: the copy is enqueued on the current stream and the host
        # does not wait for the work queued before it (a prompt-graph replay). The
        # buffers are allocated per call, so none is reused before its copy ends;
        # the caching host allocator keeps a pinned block until that copy completes.
        pin = torch.device(device).type == "cuda"
        tensors = []
        for a in arrays:
            t = torch.from_numpy(np.ascontiguousarray(a))
            if pin:
                t = t.pin_memory()
            tensors.append(t.to(device, non_blocking=pin))
        return cls(*tensors, all_greedy=bool((temp == 0.0).all()))


def row_filtered_probs(
    logits_fp32: torch.Tensor,
    temperature: torch.Tensor,
    top_p: torch.Tensor,
    top_k: torch.Tensor,
    min_p: torch.Tensor,
) -> torch.Tensor:
    """Each row's sampling distribution, filtered with that row's own settings.

    The same chain as the scalar branch of ``Sampler.sample``, with every
    setting a ``[B]`` tensor: temperature scale -> softmax -> top-k mask ->
    top-p mask on the top-k-masked mass -> min-p mask against the surviving
    peak -> renormalise. One sort serves top-k, top-p and min-p.

    No host synchronisation and fixed shapes, so it runs inside a captured
    CUDA graph. A row with temperature <= 0 is not scaled, matching the
    scalar path; a greedy row (temperature == 0) takes the argmax instead.

    One difference from the scalar path: top-k keeps exactly ``k`` tokens by
    rank, while the scalar path keeps every token tied with the k-th value.
    The two differ only when probabilities tie at the k-th place.
    """
    t = torch.where(temperature > 0, temperature, torch.ones_like(temperature))
    probs = torch.softmax(logits_fp32 / t.unsqueeze(1), dim=-1)
    vocab = probs.shape[-1]
    sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
    rank = torch.arange(vocab, device=probs.device).unsqueeze(0)
    k = torch.where(top_k > 0, top_k, torch.full_like(top_k, vocab))
    zero = torch.zeros_like(sorted_probs)
    sorted_probs = torch.where(rank < k.unsqueeze(1), sorted_probs, zero)
    cumsum = torch.cumsum(sorted_probs, dim=-1)
    keep_p = ((cumsum - sorted_probs) <= top_p.unsqueeze(1)) | (top_p >= 1.0).unsqueeze(1)
    sorted_probs = torch.where(keep_p, sorted_probs, zero)
    # Rank 0 always survives top-k (k >= 1) and top-p (cumsum - x == 0), so it
    # is the post-filter peak, and the renormalise below never divides by 0.
    peak = sorted_probs[:, :1]
    sorted_probs = torch.where(
        sorted_probs >= peak * min_p.unsqueeze(1), sorted_probs, zero)
    probs = torch.zeros_like(probs).scatter_(1, sorted_idx, sorted_probs)
    return probs / probs.sum(dim=-1, keepdim=True)


def sample_rows_tokens(
    logits_fp32: torch.Tensor,
    temperature: torch.Tensor,
    top_p: torch.Tensor,
    top_k: torch.Tensor,
    min_p: torch.Tensor,
) -> torch.Tensor:
    """Sample one token per row with that row's settings. Graph-capturable.

    Greedy rows (temperature == 0) take the argmax of their logits; the rest
    draw from ``row_filtered_probs`` with ``torch.multinomial``. A negative
    temperature samples unscaled, as the scalar path does.
    """
    probs = row_filtered_probs(logits_fp32, temperature, top_p, top_k, min_p)
    drawn = torch.multinomial(probs, num_samples=1).squeeze(-1)
    return torch.where(temperature == 0, logits_fp32.argmax(dim=-1), drawn)


class Sampler:
    """Stateless token sampler."""

    @staticmethod
    @torch.inference_mode()
    def sample(
        logits: torch.Tensor,
        params: SamplingParams,
        output_token_ids: list[list[int]] | None = None,
        seeds: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        seed_mask: torch.Tensor | None = None,
        penalty=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample next tokens from logits.

        Args:
            logits: [batch, vocab_size]
            params: Sampling configuration.
            output_token_ids: Per-request previously generated token IDs
                for rep/frequency/presence penalties. List of length
                batch_size.
            seeds: [batch] int64 per-row seed (B2). When provided together
                with ``positions``, the T>0 sampling step uses a
                reproducible Gumbel-argmax instead of ``torch.multinomial``.
            positions: [batch] int64 per-row token position, advancing the
                seeded RNG stream each decode step.
            seed_mask: [batch] bool, True where that row asked for a seed.
                Supply it ONLY when the batch is genuinely mixed. None means
                every row in ``seeds`` is seeded, which keeps the Gumbel-only
                fast path; the caller decides this from its host-side seed
                array, so no device synchronisation is needed to find out.
            penalty: the served path's penalties, ``(state, step)``:
                a ``PenaltyState`` (below) and the step's
                ``PenaltyStep``. The logits become fp32, the penalties (then
                the step's grammar mask, if it carries one) apply
                before temperature, and the sampled tokens are added to the
                state. None (every in-process call, every step with no
                penalised row) changes nothing.

        Returns:
            token_ids: [batch] sampled token IDs.
            finished: [batch] bool tensor (True if stop token sampled).
        """
        # Dtype policy
        # ------------
        # Greedy (T=0) is dtype-safe: argmax only compares values and is
        # invariant under monotonic transforms, so it runs in the model's
        # native dtype (fp32 / fp16 / bf16) with no cost.
        #
        # Sampling (T>0) is NOT dtype-safe in fp16 or bf16 over large
        # vocabularies (128K-152K for Llama-3.1 / Qwen-2.5 / Mistral-v0.3).
        # F.softmax -> torch.cumsum -> top-p renormalization accumulates
        # enough rounding error in low-precision floats that top-p can zero
        # entire rows (0/0 -> NaN), and torch.multinomial then asserts at
        # TensorCompare.cu:110 ("probability tensor contains either inf,
        # nan or element < 0").
        #
        # Fix: promote logits to fp32 before any sampling math. The cast
        # supports any input floating dtype (fp32 no-op, fp16, bf16, fp64).
        # It also enables the fused rep-penalty CUDA fast path, which
        # currently requires fp32 (csrc/sampling/fused_penalties.cu).
        sampling_active = params.temperature != 0
        if sampling_active and logits.dtype != torch.float32:
            logits = logits.float()

        # Defense layer for bug T-sampler-fp16-nan, second-half.
        # ----------------------------------------------------
        # c6f3aa2 removed the in-sampler precision cliff (cumsum rounding in
        # fp16 zeroing the dominant token -> 0/0 -> NaN). It does NOT address
        # the other source of non-finite logits: fp16/bf16 model forward
        # overflowing in attention scores or MLP residuals on 7B+ models at
        # high concurrency. When that happens the model emits NaN/Inf rows
        # that survive the fp32 cast, propagate through softmax, and
        # torch.multinomial asserts at TensorCompare.cu:110 — same symptom,
        # different origin.
        #
        # Sanitize per-row instead of aborting the whole step. NaN -> 0
        # (uniform-ish softmax over that row), +inf -> +1e4 (clamped peak),
        # -inf -> -1e4 (clamped trough). This always preserves the
        # multinomial precondition (sum > 0, all entries finite & >= 0 after
        # softmax) so the request degrades to a random-ish sample for that
        # step instead of taking down the entire batch.
        #
        # The previous implementation used `bool(nonfinite_mask.any().item())`
        # as a pre-check before calling nan_to_num. That `.item()` is a
        # GPU->CPU sync on every decode step and capped bs=1 throughput at
        # ~29 tok/s on A100 (model forward is ~5 ms; the sync pushed each
        # step to ~35 ms). nan_to_num is a single cheap GPU kernel that is
        # a no-op on finite inputs, so the pre-check saved no work.
        #
        # Run the sanitiser unconditionally. The optional warning still
        # exists but is opt-in via TND_LOG_NONFINITE_LOGITS=1 — the sync
        # only fires when the client is debugging fp16/bf16 overflow.
        if sampling_active:
            if os.environ.get("TND_LOG_NONFINITE_LOGITS", "0") == "1":
                with torch.no_grad():
                    nonfinite_mask = ~torch.isfinite(logits)
                    if bool(nonfinite_mask.any().item()):
                        n_bad_rows = int(nonfinite_mask.any(dim=-1).sum().item())
                        logger.warning(
                            "sampler: %d/%d row(s) had non-finite logits "
                            "before softmax; sanitising with nan_to_num "
                            "(NaN->0, +inf->+1e4, -inf->-1e4). Upstream "
                            "model forward likely overflowed fp16/bf16 — "
                            "set TND_DETECT_NONFINITE=1 in ModelRunner to "
                            "pin the request id.",
                            n_bad_rows, logits.size(0),
                        )
            logits = torch.nan_to_num(
                logits, nan=0.0, posinf=1e4, neginf=-1e4,
            )

        # Served path: per-row penalties from the device state, on
        # fp32 logits (PenaltyState.apply casts and sanitises).
        if penalty is not None:
            logits = penalty[0].apply(logits, penalty[1])

        # Apply rep/frequency/presence penalties (single fused kernel).
        if params.penalties_active and output_token_ids is not None:
            logits = _apply_penalties(
                logits, output_token_ids,
                params.repetition_penalty,
                params.frequency_penalty,
                params.presence_penalty,
            )

        # Temperature scaling
        if params.temperature > 0 and params.temperature != 1.0:
            logits = logits / params.temperature

        if params.temperature == 0:
            # Greedy: torch.argmax's result, split over many CTAs on a GPU (`argmax_rows`)
            token_ids = argmax_rows(logits)
        else:
            probs = F.softmax(logits, dim=-1)

            # Top-k filtering
            if params.top_k > 0:
                topk_vals, _ = torch.topk(probs, min(params.top_k, probs.shape[-1]))
                threshold = topk_vals[:, -1].unsqueeze(-1)
                probs = probs.masked_fill(probs < threshold, 0.0)

            # Top-p (nucleus) filtering
            if params.top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cumsum = torch.cumsum(sorted_probs, dim=-1)
                mask = cumsum - sorted_probs > params.top_p
                sorted_probs[mask] = 0.0
                probs.scatter_(1, sorted_idx, sorted_probs)

            # Min-p (relative) filtering (A2): keep tokens with
            # prob >= peak * min_p, measured against the post top-k/top-p
            # peak. Scalar min_p — the cohort batcher guarantees one value
            # per call. Argmax-invariant, so greedy (above) is untouched.
            # The row peak always survives (peak >= peak*min_p for min_p<=1),
            # so the renormalize below can never divide by zero.
            if params.min_p > 0.0:
                threshold = probs.amax(dim=-1, keepdim=True) * params.min_p
                probs = probs.masked_fill(probs < threshold, 0.0)

            # Re-normalize and sample
            probs = probs / probs.sum(dim=-1, keepdim=True)
            if seeds is not None and positions is not None:
                # Reproducible Gumbel-argmax on the filtered log-probs (B2).
                # Filtered tokens are log(0) = -inf and can never win.
                token_ids = _gumbel_argmax_seeded(
                    torch.log(probs), seeds, positions
                )
                if seed_mask is not None:
                    # A MIXED batch: some rows asked for a seed and some did
                    # not. Seeding an unseeded row is not a harmless extra
                    # guarantee -- _murmur_hash32 takes no row identifier, so
                    # every unseeded row handed the same stand-in seed draws a
                    # byte-identical Gumbel vector, and independent requests
                    # stop being independent. Those rows must come from the
                    # unseeded generator, so both are drawn and selected per
                    # row. Only mixed batches pay for the second draw; a
                    # fully-seeded batch reaches here with seed_mask None.
                    unseeded = torch.multinomial(probs, num_samples=1).squeeze(-1)
                    token_ids = torch.where(seed_mask, token_ids, unseeded)
            else:
                token_ids = torch.multinomial(probs, num_samples=1).squeeze(-1)

        if penalty is not None:
            penalty[0].update(penalty[1], token_ids)

        # Check for stop tokens
        finished = torch.zeros(token_ids.shape[0], dtype=torch.bool, device=token_ids.device)
        if params.stop_token_ids:
            for stop_id in params.stop_token_ids:
                finished |= token_ids == stop_id

        return token_ids, finished

    @staticmethod
    @torch.inference_mode()
    def sample_rows(
        logits: torch.Tensor,
        rows: RowSampling,
        output_token_ids: list[list[int]] | None = None,
        seeds: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        seed_mask: torch.Tensor | None = None,
        penalty=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a MIXED step: each row with its own settings.

        Same contract as ``sample`` (returns ``(token_ids, finished)``; the
        caller applies EOS), except that the settings come per row from
        ``rows``. Seeded rows draw with the same seeded Gumbel-argmax as
        ``sample``, over the same filtered distribution, so a seed gives the
        same token here as on the scalar path.

        Penalties on the serve path come as ``penalty`` (``(state, step)``, see
        ``sample``), never as a host history: ``output_token_ids`` is None there.
        A history here means a caller this path does not support, so it is
        refused rather than silently ignored.
        """
        if output_token_ids is not None:
            raise NotImplementedError(
                "per-row sampling with penalty history: the serve path never "
                "sends output_token_ids; a caller that does must use the "
                "scalar Sampler.sample path")
        if penalty is not None:
            logits = penalty[0].apply(logits, penalty[1])
        if rows.all_greedy:
            token_ids = argmax_rows(logits)
        else:
            logits_fp32 = torch.nan_to_num(
                logits.float(), nan=0.0, posinf=1e4, neginf=-1e4)
            if seeds is not None and positions is not None:
                probs = row_filtered_probs(
                    logits_fp32, rows.temperature, rows.top_p, rows.top_k,
                    rows.min_p)
                drawn = _gumbel_argmax_seeded(torch.log(probs), seeds, positions)
                if seed_mask is not None:
                    # Unseeded rows of a mixed batch keep their own noise
                    # stream; see the same branch in ``sample``.
                    unseeded = torch.multinomial(probs, num_samples=1).squeeze(-1)
                    drawn = torch.where(seed_mask, drawn, unseeded)
                token_ids = torch.where(
                    rows.temperature == 0, logits_fp32.argmax(dim=-1), drawn)
            else:
                token_ids = sample_rows_tokens(
                    logits_fp32, rows.temperature, rows.top_p, rows.top_k,
                    rows.min_p)
        if penalty is not None:
            penalty[0].update(penalty[1], token_ids)
        finished = torch.zeros(
            token_ids.shape[0], dtype=torch.bool, device=token_ids.device)
        return token_ids, finished

    @staticmethod
    @torch.inference_mode()
    def compute_logprobs(
        raw_logits: torch.Tensor,
        sampled_ids: torch.Tensor,
        k: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Top-k + sampled-token logprobs, fully on-GPU (A4).

        Enhanced from vLLM v1 ``gather_logprobs``
        (examples/vllm/vllm/v1/sample/sampler.py:303-351): computed on the
        RAW model logits (before temperature/penalty/grammar) so the
        returned values reflect the true model distribution and match HF /
        vLLM. Three batched kernels (log_softmax, gather, topk) + one rank
        reduction; one batched D2H at the call site.

        We omit vLLM's ``@torch.compile`` on the rank reduction — TND
        batches are small (<=128) so the [B,V] bool broadcast is cheap, and
        a compile dependency in the eager hot path is not worth it.

        log_softmax is forced fp32 regardless of temperature: the
        ``Sampler.sample`` fp32 promotion is gated on T>0, so a greedy
        request would otherwise yield fp16 logprobs.

        Args:
            raw_logits: [B, V] raw logits (any float dtype).
            sampled_ids: [B] the token actually sampled this step.
            k: number of top logprobs to return (0/None -> sampled only).

        Returns:
            ids:    [B, k+1] int32 — column 0 is the sampled token, then top-k.
            lps:    [B, k+1] fp32 — matching logprobs (sampled-first).
            ranks:  [B] int32 — 1-indexed rank of the sampled token
                    (rank==1 means it was the argmax).
        """
        logprobs = raw_logits.log_softmax(dim=-1, dtype=torch.float32)
        sampled = sampled_ids.view(-1, 1).long()
        sampled_lp = logprobs.gather(-1, sampled)                  # [B,1]
        # Rank = #vocab entries with logprob >= sampled (monotone in logits).
        ranks = (logprobs >= sampled_lp).sum(-1, dtype=torch.int32)  # [B]
        if k and k > 0:
            topk_lp, topk_idx = torch.topk(logprobs, k, dim=-1)    # [B,k]
            ids = torch.cat((sampled.int(), topk_idx.int()), dim=1)
            lps = torch.cat((sampled_lp, topk_lp), dim=1)
        else:
            ids = sampled.int()
            lps = sampled_lp
        return ids, lps, ranks


class TokenHistory(list):
    """A request's output tokens (the list itself) with its prompt attached.

    The in-process engine (``worker.py``) hands the sampler one per row, so the
    repetition penalty covers prompt and output, as Hugging Face and vLLM apply it,
    while frequency and presence count output only. A plain list (no prompt) keeps
    the old output-only repetition.
    """

    def __init__(self, output_token_ids=(), prompt_token_ids=()):
        super().__init__(output_token_ids)
        self.prompt_token_ids = list(prompt_token_ids)


def _apply_penalties(
    logits: torch.Tensor,
    output_token_ids: list[list[int]],
    repetition_penalty: float,
    frequency_penalty: float,
    presence_penalty: float,
) -> torch.Tensor:
    """Apply repetition + frequency + presence penalties (A1).

    Routes through the fused CUDA kernel (`torch.ops.tnd_paged.fused_penalties`)
    when available — a single launch does the per-vocab bin-count and all
    three penalties (csrc/sampling/fused_penalties.cu). Falls back to a
    vectorized PyTorch path otherwise.

    Semantics (OpenAI / vLLM): repetition divides positive / multiplies
    negative logits for seen tokens; frequency subtracts ``freq * count``
    (count-based); presence subtracts ``pres`` once per seen token
    (presence-based).

    A row given as a ``TokenHistory`` with a prompt takes its repetition penalty
    over prompt and output. The fused kernel counts output only, so such a step
    with ``repetition_penalty != 1`` takes the torch path below.
    """
    with_prompt = repetition_penalty != 1.0 and any(
        getattr(h, "prompt_token_ids", None) for h in output_token_ids)
    if (
        not with_prompt
        and _cuda_ops_available
        and logits.is_cuda
        and logits.dtype == torch.float32
        and _cops.available("fused_penalties")
    ):
        # C++ schema: fused_penalties(logits[B,V], output_tokens[B,L_max] int32,
        # output_lens[B] int32, rep_penalties[B], freq_penalties[B], pres_penalties[B]).
        # Pack per-request token histories into a dense [B, L_max] tensor.
        num_seqs = logits.size(0)
        max_len = max((len(h) for h in output_token_ids), default=0)
        if max_len == 0:
            return logits  # no history to penalise
        device = logits.device
        out_tokens = torch.zeros((num_seqs, max_len), dtype=torch.int32, device=device)
        out_lens = torch.zeros(num_seqs, dtype=torch.int32, device=device)
        for i, hist in enumerate(output_token_ids):
            n = len(hist) if hist else 0
            if n > 0:
                out_tokens[i, :n] = torch.tensor(hist, dtype=torch.int32, device=device)
            out_lens[i] = n
        # Per-request penalty tensors (broadcasting the cohort scalar).
        rep_p = torch.full((num_seqs,), float(repetition_penalty), dtype=torch.float32, device=device)
        freq_p = torch.full((num_seqs,), float(frequency_penalty), dtype=torch.float32, device=device)
        pres_p = torch.full((num_seqs,), float(presence_penalty), dtype=torch.float32, device=device)
        logits = logits.clone()
        _cops.fused_penalties(
            logits, out_tokens, out_lens, rep_p, freq_p, pres_p,
        )
        return logits

    # Eager fallback (vectorized per-request; rep then freq then pres, matching
    # the kernel's apply order on each token's logit).
    logits = logits.clone()
    vocab = logits.size(1)
    for i, token_ids in enumerate(output_token_ids):
        prompt = getattr(token_ids, "prompt_token_ids", None) or []
        if not token_ids and not prompt:
            continue
        toks = torch.tensor(list(token_ids), dtype=torch.long, device=logits.device)
        if repetition_penalty != 1.0:
            seen = torch.tensor(sorted(set(prompt) | set(token_ids)), dtype=torch.long,
                                device=logits.device)
            score = logits[i, seen]
            score = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
            logits[i, seen] = score
        if toks.numel() and (frequency_penalty != 0.0 or presence_penalty != 0.0):
            counts = torch.bincount(toks, minlength=vocab).to(logits.dtype)
            if frequency_penalty != 0.0:
                logits[i] -= frequency_penalty * counts
            if presence_penalty != 0.0:
                logits[i] -= presence_penalty * (counts > 0).to(logits.dtype)
    return logits


# ===========================================================================
# Served-path penalty state
# ===========================================================================
# Repetition, frequency and presence penalties on the served path.
#
# The C++ serve loop gives every penalised request a slot (``ServeLoop::fill_rows``,
# ``csrc/server/forward_bridge.h`` ``RowSampling``). This module keeps, per slot, the
# request's token history as two GPU tables over the vocabulary:
#
# * ``count``: int16 ``[slots, vocab]``, how often each token was generated (saturates at
#   32767);
# * ``prompt_seen``: bool ``[slots, vocab]``, whether the token is in the prompt.
#
# The history never crosses the host per step. A slot is filled once (`seed`) from the
# request's whole prompt and the outputs it has so far, and each step adds the tokens it
# sampled on the device (`update`), in stream order. On the async serve loop step k+1 is
# launched before the host has collected step k's token, so only a device update sees
# that token in time.
#
# Math (`apply`), as vLLM and Hugging Face apply it: repetition over prompt and output,
# frequency and presence over output only, on fp32 logits, before temperature, top-k and
# top-p. A repetition-penalised logit is divided by the penalty when positive and
# multiplied by it otherwise (``transformers`` ``RepetitionPenaltyLogitsProcessor``).
#
# Cost. A step with no penalised row never builds a `PenaltyStep` (one dict lookup in
# `penalty_step`). A step with one runs these torch ops on the penalised rows only, eagerly
# after the step's forward (or graph replay): two gathers of ``[P, vocab]``, the
# comparisons and selects of the penalties the step uses, and one gather/scatter of ``P``
# counts.
#
# Memory: 3 bytes per slot per vocabulary entry, allocated once, at its final size: no
# doubling, so no old+new peak. Qwen2.5 (vocab 151,936): 456 KB per slot, 117 MB at 256
# slots, 234 MB on the async loop (twice the slots). When the server's default penalties are
# active (``served_default_penalties``) the memory probe allocates the tables at start-up
# and the KV pool keeps the peak of a penalised sampling step free
# (``GenerationModelRunner._measure_sampler``, ``_keep_penalised_step``). When they are not,
# the first request that sends a penalty allocates the tables while the server runs, out of
# the memory kept free for one step (``seed_from_batch``): nothing priced them.
#
# Per step `apply` makes one fp32 copy of the step's logits (the tensor the pick reads) and
# works on the penalised rows only: the NaN guard, the history gathers and the penalty
# selects run on ``[P, vocab]``, in place where torch allows. The fp32 copy comes from the
# caching allocator, not a fixed workspace: steps of the async loop run on two streams and a
# shared buffer would need a cross-stream wait; the allocator already reuses the block.

#: int16 saturation of the per-token output count.
COUNT_MAX = 32767

#: fp32 copies of the ``[rows, vocab]`` logits that one penalised sampling step holds at its
#: worst point, beside the logits themselves. Counted from `Sampler.sample` and
#: `PenaltyState.apply` with repetition on and all rows but one penalised: the caller's
#: sanitised copy 1, ``out`` 1, ``sub`` 1, the int16 counts 0.5, three bool masks
#: (``in_out``, ``seen``, ``head > 0``) 0.75, ``head / rep`` 1, ``head * rep`` 1, the select's
#: result 1. With every row penalised ``sub`` is ``out`` and the count is 6.25.
#: `tests/test_sampler_penalty_state.py` counts the live bytes on the CPU. UNMEASURED on a GPU.
PENALISED_FP32_COPIES = 7.25


def penalised_step_bytes(rows: int, vocab: int, logits_bytes: int = 2) -> int:
    """Device bytes one penalised sampling step takes at ``rows`` rows, counted from the code:
    the logits (``logits_bytes`` per element) plus `PENALISED_FP32_COPIES`. The start-up probe
    measures this step and uses the count only when the measurement fails
    (`GenerationModelRunner._measure_penalised_sampler`)."""
    return int(int(rows) * int(vocab) * (int(logits_bytes) + 4 * PENALISED_FP32_COPIES))

#: The per-row penalty keys the C++ bridge sets on a step with a penalised row
#: (forward_bridge.cpp ``put_penalty_rows``). Every per-row slicer of a batch dict carries them.
PENALTY_ROW_KEYS = ("penalty_slots", "repetition_penalty", "frequency_penalty",
                    "presence_penalty")
#: The step's slot seeds (CSR), consumed once at the forward's entry (`seed_from_batch`).
PENALTY_SEED_KEYS = ("penalty_seed_slots", "penalty_seed_prompt_len", "penalty_seed_offsets",
                     "penalty_seed_tokens")


class PenaltyStep(NamedTuple):
    """One step's penalised rows, on the device.

    ``rows``: int64 ``[P]`` batch rows that carry a penalty, or None when every row does.
    ``slots``: int64 ``[P]``. ``rep``/``freq``/``pres``: fp32 ``[P, 1]``.
    ``use_rep``/``use_freq``/``use_pres``: host bools, whether any row uses that penalty,
    so a step skips the ops of a penalty no row asked for.
    ``grammar_mask``: the step's token masks, int32 or uint32 ``[B, words]``, bit 1 = allowed,
    or None. A caller whose pick applies no mask of its own sets it instead of masking the
    logits first, and `PenaltyState.apply` masks last.
    """

    rows: torch.Tensor | None
    slots: torch.Tensor
    rep: torch.Tensor
    freq: torch.Tensor
    pres: torch.Tensor
    use_rep: bool
    use_freq: bool
    use_pres: bool
    grammar_mask: torch.Tensor | None = None


def _to_device(arr: np.ndarray, device) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(arr))
    if torch.device(device).type == "cuda":
        # A pinned staging copy lets the H2D copy run in stream order without the host
        # waiting; the caching host allocator keeps the block until the copy is done.
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


def penalty_step(batch, num_reqs: int, device) -> PenaltyStep | None:
    """The step's penalised rows, or None for a step with none (no keys: one dict lookup).

    The host arrays come from the C++ bridge, in batch-row order; a row with slot -1 is
    not penalised. The four per-row arrays travel to the device as one packed fp32 copy
    (slots are exact in fp32 below 2**24).
    """
    if batch is None:
        return None
    slots_h = batch.get("penalty_slots")
    if slots_h is None:
        return None
    slots_h = np.asarray(slots_h)[:num_reqs]
    sel = np.flatnonzero(slots_h >= 0)
    if sel.size == 0:
        return None
    rep = np.asarray(batch["repetition_penalty"], dtype=np.float32)[:num_reqs][sel]
    freq = np.asarray(batch["frequency_penalty"], dtype=np.float32)[:num_reqs][sel]
    pres = np.asarray(batch["presence_penalty"], dtype=np.float32)[:num_reqs][sel]
    every = sel.size == num_reqs
    packed = np.empty((5 if not every else 4, sel.size), dtype=np.float32)
    packed[0] = slots_h[sel]
    packed[1] = rep
    packed[2] = freq
    packed[3] = pres
    if not every:
        packed[4] = sel
    dev = _to_device(packed, device)
    return PenaltyStep(
        rows=None if every else dev[4].long(),
        slots=dev[0].long(),
        rep=dev[1].unsqueeze(1),
        freq=dev[2].unsqueeze(1),
        pres=dev[3].unsqueeze(1),
        use_rep=bool((rep != 1.0).any()),
        use_freq=bool((freq != 0.0).any()),
        use_pres=bool((pres != 0.0).any()),
    )


class PenaltyState:
    """Per-slot token history on the device; see the module docstring."""

    def __init__(self, vocab: int, device, max_slots: int):
        self.vocab = int(vocab)
        self.device = torch.device(device)
        self.max_slots = int(max_slots)
        self.count = torch.zeros((0, self.vocab), dtype=torch.int16, device=self.device)
        self.prompt_seen = torch.zeros((0, self.vocab), dtype=torch.bool, device=self.device)

    @property
    def slots(self) -> int:
        return int(self.count.shape[0])

    def _grow(self, need: int) -> None:
        """Hold at least ``need`` slots. The first call allocates all ``max_slots`` at once
        (no doubling later: the memory probe priced the final size, and a doubling would
        hold old and new tables together in the middle of serving)."""
        if need <= self.slots:
            return
        if need > self.max_slots:
            raise ValueError(
                f"penalty slot {need - 1} lies outside the {self.max_slots} slots the serve "
                f"loop announced (penalty_num_slots)")
        size = self.max_slots
        if self.device.type == "cuda" and self.slots:
            # Steps on other streams (the overlap path's decode stream) may still read
            # the old tables. Only reachable if max_slots changed, which the loop never does.
            torch.cuda.synchronize(self.device)
        count = torch.zeros((size, self.vocab), dtype=torch.int16, device=self.device)
        seen = torch.zeros((size, self.vocab), dtype=torch.bool, device=self.device)
        if self.slots:
            count[:self.slots].copy_(self.count)
            seen[:self.slots].copy_(self.prompt_seen)
        self.count, self.prompt_seen = count, seen

    def seed(self, slot_ids, prompt_len, offsets, tokens) -> None:
        """Fill slots from their requests' histories (host arrays, CSR).

        Seed ``j`` fills slot ``slot_ids[j]`` from ``tokens[offsets[j]:offsets[j+1]]``,
        whose first ``prompt_len[j]`` are the prompt and the rest outputs. A slot's old
        content (a previous owner's) is wiped first. Runs on the current stream, before
        the step's forward.
        """
        slot_ids = np.asarray(slot_ids, dtype=np.int64).reshape(-1)
        n = slot_ids.size
        if n == 0:
            return
        prompt_len = np.asarray(prompt_len, dtype=np.int64).reshape(-1)[:n]
        offsets = np.asarray(offsets, dtype=np.int64).reshape(-1)[:n + 1]
        tokens = np.asarray(tokens, dtype=np.int64).reshape(-1)[:int(offsets[-1])]
        if tokens.size and (tokens.min() < 0 or tokens.max() >= self.vocab):
            raise ValueError(
                f"penalty seed tokens lie outside the vocabulary [0, {self.vocab})")
        self._grow(int(slot_ids.max()) + 1)
        lens = np.diff(offsets)
        owner = np.repeat(slot_ids, lens)
        pos = np.arange(tokens.size, dtype=np.int64) - np.repeat(offsets[:-1], lens)
        in_prompt = pos < np.repeat(prompt_len, lens)
        # Output counts per (slot, token), on the host: the seed is the one place the
        # whole history is at hand.
        out_key = owner[~in_prompt] * self.vocab + tokens[~in_prompt]
        keys, cnt = np.unique(out_key, return_counts=True)
        p_key = np.unique(owner[in_prompt] * self.vocab + tokens[in_prompt])
        packed = np.concatenate([slot_ids, keys, np.minimum(cnt, COUNT_MAX), p_key])
        dev = _to_device(packed, self.device)
        s_t = dev[:n]
        k_t = dev[n:n + keys.size]
        c_t = dev[n + keys.size:n + 2 * keys.size]
        p_t = dev[n + 2 * keys.size:]
        self.count.index_fill_(0, s_t, 0)
        self.prompt_seen.index_fill_(0, s_t, False)
        if keys.size:
            self.count.view(-1).index_copy_(0, k_t, c_t.to(torch.int16))
        if p_key.size:
            self.prompt_seen.view(-1).index_fill_(0, p_t, True)

    def apply(self, logits: torch.Tensor, step: PenaltyStep) -> torch.Tensor:
        """``logits`` (``[B, vocab]``, any float dtype) with the step's penalties applied,
        as a new fp32 tensor. Rows without a penalty come out as ``logits.float()``, bit
        for bit (no NaN guard: the pick that reads them guards as it did before). The
        penalised rows get the NaN guard and the penalties. ``logits`` itself is never
        written.

        ``step.grammar_mask`` is applied after the penalties, to every row. A penalty scales
        a masked entry like any other: at repetition 1e-4 the -65,504 of an fp16 mask becomes
        -6.6, above an allowed token at -20. Masked last, on fp32, an entry is -1e38, below
        every value a penalty the server accepts can give (at most 1e30 times the logit).

        One ``[B, vocab]`` fp32 copy; everything else is ``[P, vocab]`` over the penalised
        rows, in place where possible."""
        out = logits.float()
        if out is logits:
            out = out.clone()
        # The logits may be wider than the vocabulary the state was sized for (an output
        # layer padded past the tokenizer) or narrower; a column past either never holds a
        # history token, so only the common width is penalised.
        w = min(int(out.shape[1]), self.vocab)
        # sub: the penalised rows. With every row penalised it is ``out`` itself, and the
        # in-place ops below write ``out`` directly; otherwise an owned [P, vocab] copy.
        sub = out if step.rows is None else out.index_select(0, step.rows)
        torch.nan_to_num_(sub, nan=0.0, posinf=1e4, neginf=-1e4)
        head = sub[:, :w]
        cnt = self.count.index_select(0, step.slots)[:, :w]
        in_out = cnt > 0
        if step.use_rep:
            seen = self.prompt_seen.index_select(0, step.slots)[:, :w]
            seen |= in_out
            scaled = torch.where(head > 0, head / step.rep, head * step.rep)
            head.copy_(torch.where(seen, scaled, head))
            del scaled, seen
        if step.use_freq:
            head.sub_(step.freq * cnt)
        if step.use_pres:
            head.sub_(step.pres * in_out)
        if step.rows is not None:
            out.index_copy_(0, step.rows, sub)
        if step.grammar_mask is not None:
            _cops.apply_grammar_penalty(out, step.grammar_mask)
        return out

    def update(self, step: PenaltyStep, tokens: torch.Tensor) -> None:
        """Add each penalised row's sampled token (``tokens``: ``[B]``, the whole step) to
        its slot's count. A request has one row per step, so the (slot, token) pairs are
        distinct and a gather then scatter needs no atomics."""
        tok = tokens.reshape(-1)
        if step.rows is not None:
            tok = tok.index_select(0, step.rows)
        # A token past the state's vocabulary (a padded output entry) is never counted.
        tok = tok.long().clamp(max=self.vocab - 1)
        flat = step.slots * self.vocab + tok.long()
        view = self.count.view(-1)
        cur = view.index_select(0, flat)
        # Clamp first: the count is int16, and 32,767 + 1 wraps to -32,768.
        view.index_copy_(0, flat, torch.clamp(cur, max=COUNT_MAX - 1) + 1)


def seed_from_batch(state_holder, batch, vocab: int, device) -> None:
    """Run the step's slot seeds, if it carries any, on ``state_holder._penalty_state``
    (created here on the first seed). Called once per step at the forward's entry, before
    any forward or replay, so the sub-batches of a split step never seed again."""
    if batch is None:
        return
    seeds = batch.get("penalty_seed_slots")
    if seeds is None:
        return
    st = getattr(state_holder, "_penalty_state", None)
    if st is None:
        st = PenaltyState(vocab, device, int(batch["penalty_num_slots"]))
        state_holder._penalty_state = st
    st.seed(seeds, batch["penalty_seed_prompt_len"], batch["penalty_seed_offsets"],
            batch["penalty_seed_tokens"])
