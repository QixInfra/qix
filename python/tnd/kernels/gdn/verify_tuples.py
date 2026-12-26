# TND kernel (not vendored). Tuple verify and replay of the Gated DeltaNet recurrent state, for a
# speculative verify step that must read the state without writing it and later fold only the
# accepted positions into it, bit for bit.
#
# Semantics come from qvac-grid `patches/sglang/0005-gdn-lossless-tuple-verify.patch`
# (https://github.com/tetherto/qvac-grid, Apache-2.0; the patch targets SGLang, also Apache-2.0).
# Taken from it: the three per-position values it stores (the corrected value `u`, the L2-normalised
# `k` and the log-decay `g`), and the replay `h = fma(k outer u, h * exp(g))` with the decay multiply
# rounded before the fma, spelled as inline PTX `mul.rn.f32` then `fma.rn.f32` so that LLVM cannot
# contract across them. TND's own: the `[slots, HV, K, V]` state layout (the patch uses V first), the
# argument conventions of `fused_recurrent.fused_recurrent_gated_delta_rule_fwd` (fla-org/
# flash-linear-attention, MIT, vendored in that file), and the pure-torch reference.
#
# The recurrence of `fused_recurrent_verify_tuples` is the one of `fused_recurrent`, with one change:
# its state update is `decay_rank1_update`, the same function `replay_verify_tuples` applies, so a
# replayed state equals the state the verify recurrence holds at that position.

"""Tuple verify and replay of the Gated DeltaNet state (``tnd.kernels.gdn.verify_tuples``).

A speculative verify step runs ``T`` draft tokens through a layer's recurrence. It must not write the
layer's state: most draft tokens may be rejected. Instead of a full ``[HV, K, V]`` state per
position, it stores three small tensors per position and value head:

- ``u``, the corrected value ``beta * (v - S^T k)`` (``[V]``, fp32),
- ``k``, the L2-normalised key (``[K]``, fp32),
- ``g``, the log-decay (a scalar, fp32).

Position ``t`` then updates a state as ``S <- k outer u + exp(g) * S``. Once the verifier knows how many
positions were accepted, `replay_verify_tuples` applies that update ``steps + 1`` times to the state
slot. No full state is ever stored per draft position.

Two entry points, each with a Triton kernel (CUDA tensors) and a pure-torch reference (any other
tensor, or a host without Triton):

- `fused_recurrent_verify_tuples`: the recurrence for ``T`` positions per row. Reads
  ``ssm[slots[i]]``, never writes ``ssm``, returns every position's output and writes the tuples.
- `replay_verify_tuples`: folds positions ``0..steps[i]`` of tuple row ``rows[i]`` into a slot.

The state is one layer's pool ``ssm [slots, HV, K, V]``, K outer and V inner, as
``fused_recurrent_gated_delta_rule`` reads it (``state_v_first=False``). Its dtype is the served
state dtype: fp32, bf16 or fp16 (`LinearStateStore.ssm` is in the model dtype, bf16 when served).
Both entry points compute in fp32. With a bf16 or fp16 state they round the running state to that
dtype after every position (`round_state`), because a plain decode step stores its state in that
dtype and the next step reads it back. So ``a + 1`` replayed positions give the state that ``a + 1``
plain decode steps give, and the output of position ``t`` comes from the unrounded state, as a
decode step's output does. With an fp32 state nothing is rounded and the results are the ones of
the fp32-only version, bit for bit. The tuples (``u``, ``k``, ``g``) stay fp32 in every case.
"""

import math

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # no Triton: the pure-torch reference below is the only backend
    triton = None
    tl = None

HAS_TRITON = triton is not None

_BACKENDS = ('auto', 'kernel', 'reference')
_INDEX_DTYPES = (torch.int32, torch.int64)
#: The state dtypes both entry points accept. Not fp32: the state is rounded after every position.
STATE_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


# ------------------------------------------------------------------------------------ reference


def _exp_f32(x: float) -> float:
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _decay_factor(g: torch.Tensor) -> torch.Tensor:
    """``exp(g)`` in fp32, one value at a time in double precision.

    `torch.exp` is not promised to return the same bits for one value when it sits in a vector lane
    of a long tensor and when it sits in the scalar tail of a short one. The recurrence calls this on
    ``[N, HV]`` and the replay on ``[HV]``, so each element gets the same factor wherever it sits:
    that is what makes the two paths equal by construction.
    """
    values = [_exp_f32(x) for x in g.reshape(-1).tolist()]
    return torch.tensor(values, dtype=torch.float32, device=g.device).reshape(g.shape)


def decay_rank1_update(h: torch.Tensor, e: torch.Tensor, k: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """One position's state update, ``h * e`` rounded to fp32, then ``k outer u`` added in one rounding.

    ``h [..., K, V]``, ``e [...]`` (the decay factor ``exp(g)``), ``k [..., K]``, ``u [..., V]``, all
    fp32. The reference recurrence and the reference replay both call this one function, so they
    cannot disagree. The single rounding of the add emulates the kernels' ``fma.rn.f32`` by exact
    products and a sum in fp64; the two can differ by one fp32 ulp when the fp64 sum lands exactly on
    an fp32 rounding tie.
    """
    decayed = h * e[..., None, None]
    exact = k.double()[..., :, None] * u.double()[..., None, :] + decayed.double()
    return exact.float()


def round_state(h: torch.Tensor, state_dtype: torch.dtype | None) -> torch.Tensor:
    """``h`` (fp32) rounded to ``state_dtype`` and read back as fp32, as a plain decode step stores
    its state and the next step loads it. ``None`` or fp32: ``h`` unchanged."""
    if state_dtype is None or state_dtype == torch.float32:
        return h
    return h.to(state_dtype).float()


def reference_recurrence(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor,
                         beta: torch.Tensor, scale: float, h0: torch.Tensor, *,
                         use_qk_l2norm_in_kernel: bool = False, use_gate_in_kernel: bool = False,
                         A_log: torch.Tensor | None = None, dt_bias: torch.Tensor | None = None,
                         use_beta_sigmoid_in_kernel: bool = False,
                         state_dtype: torch.dtype | None = None):
    """The verify recurrence in torch, for ``N`` rows that each start from their own state.

    ``q, k [N, T, H, K]``, ``v [N, T, HV, V]``, ``g, beta [N, T, HV]``, ``h0 [N, HV, K, V]`` (any
    float dtype, read as fp32; it is not modified). The arguments mean what they mean in
    ``fused_recurrent_gated_delta_rule``. ``state_dtype`` bf16 or fp16 rounds the running state to
    it after every position's output (`round_state`); ``None`` or fp32 rounds nothing.

    Returns ``(o, u, k_tuple, g_tuple, h_final)``, all fp32: ``o [N, T, HV, V]``, ``u [N, T, HV, V]``,
    ``k_tuple [N, T, HV, K]`` (L2-normalised, repeated to the value heads), ``g_tuple [N, T, HV]``
    (the log-decay after the in-kernel gate) and ``h_final [N, HV, K, V]``, the state after ``T``
    tokens.
    """
    N, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[3]
    q, k, v, g, beta = q.float(), k.float(), v.float(), g.float(), beta.float()
    if use_qk_l2norm_in_kernel:
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    q = (q * scale).repeat_interleave(HV // H, dim=2)
    k = k.repeat_interleave(HV // H, dim=2)
    if use_beta_sigmoid_in_kernel:
        beta = torch.sigmoid(beta)
    if use_gate_in_kernel:
        x = g if dt_bias is None else g + dt_bias.float()
        g = -torch.exp(A_log.float()) * torch.where(x < 20.0, torch.log(1 + torch.exp(x)), x)

    h = h0.float().clone()
    outputs, corrected = [], []
    for t in range(T):
        e = _decay_factor(g[:, t])
        decayed = h * e[..., None, None]
        k_t = k[:, t]
        u = beta[:, t, :, None] * (v[:, t] - (decayed * k_t[..., :, None]).sum(-2))
        h = decay_rank1_update(h, e, k_t, u)
        outputs.append((h * q[:, t][..., :, None]).sum(-2))
        corrected.append(u)
        h = round_state(h, state_dtype)
    o = torch.stack(outputs, 1) if outputs else h.new_zeros(N, 0, HV, V)
    u = torch.stack(corrected, 1) if corrected else h.new_zeros(N, 0, HV, V)
    return o, u, k, g, h


def _reference_verify(q, k, v, g, beta, scale, ssm, slots, o, u_out, k_out, g_out, flags):
    """`fused_recurrent_verify_tuples` on the reference: valid rows only, as the kernel skips a pad row."""
    valid = ((slots >= 0) & (slots < ssm.shape[0])).nonzero().flatten()
    if valid.numel() == 0:
        return
    source = slots[valid].long()
    o_f, u, k_t, g_t, _ = reference_recurrence(q[valid], k[valid], v[valid], g[valid], beta[valid],
                                               scale, ssm[source], state_dtype=ssm.dtype, **flags)
    o[valid] = o_f.to(o.dtype)
    u_out[valid] = u
    k_out[valid] = k_t
    g_out[valid] = g_t


def _reference_replay(ssm, u, k, g, slots, rows, steps, dest):
    """`replay_verify_tuples` on the reference: one request at a time, state read before it is written."""
    num_slots, num_rows, T = ssm.shape[0], u.shape[0], u.shape[1]
    targets = slots if dest is None else dest
    for source, row, step, target in zip(slots.tolist(), rows.tolist(), steps.tolist(), targets.tolist()):
        if step < 0 or not 0 <= source < num_slots or not 0 <= target < num_slots \
                or not 0 <= row < num_rows:
            continue
        h = ssm[source].float().clone()
        for t in range(min(step + 1, T)):
            h = decay_rank1_update(h, _decay_factor(g[row, t]), k[row, t], u[row, t])
            h = round_state(h, ssm.dtype)
        ssm[target] = h.to(ssm.dtype)


# --------------------------------------------------------------------------------------- kernels

if HAS_TRITON:
    from tnd.kernels.gdn import configs
    from tnd.kernels.gdn._utils import IS_NVIDIA, custom_device_ctx
    from tnd.kernels.gdn.op import exp
    from tnd.kernels.gdn.softplus import softplus

    @triton.jit
    def _mul_rn_f32(left, right):
        # The decayed state is also read by the delta reduction, so its rounding is part of the
        # recurrence. Spelled as one instruction so LLVM cannot contract it into the add below.
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [left, right],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _fma_rn_f32(left, right, addend):
        return tl.inline_asm_elementwise(
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            [left, right, addend],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _decay(h, e, USE_PTX: tl.constexpr):
        """``h * e``, rounded to fp32."""
        if USE_PTX:
            return _mul_rn_f32(h, e)
        else:
            return h * e

    @triton.jit
    def _rank1(k, u, decayed, USE_PTX: tl.constexpr):
        """``decayed + k outer u`` in one rounding on an NVIDIA GPU. The interpreter and any other
        target take two roundings; verify and replay take the same branch, so they still agree."""
        if USE_PTX:
            return _fma_rn_f32(k, u, decayed)
        else:
            return decayed + k * u

    @triton.jit(do_not_specialize=['num_slots'])
    def _verify_tuples_kernel(
        q,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        o,
        ssm,
        slots,
        u_out,
        k_out,
        g_out,
        scale,
        num_slots,
        T: tl.constexpr,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
        USE_GATE_IN_KERNEL: tl.constexpr,
        HAS_DT_BIAS: tl.constexpr,
        APPLY_BETA_SIGMOID: tl.constexpr,
        USE_PTX: tl.constexpr,
        ROUND_STATE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        NV = tl.cdiv(V, BV)
        i_v, i_nh = pid % NV, pid // NV
        i_n, i_hv = i_nh // HV, i_nh % HV
        i_h = i_hv // (HV // H)

        # A pad row (slot -1) or a slot past the pool: return before any load or store, so `o` and
        # the tuples stay unwritten for it.
        i_slot = tl.load(slots + i_n).to(tl.int64)
        if i_slot < 0:
            return
        if i_slot >= num_slots:
            return

        bos = i_n * T
        o_k = tl.arange(0, BK)
        o_v = i_v * BV + tl.arange(0, BV)
        mask_k = o_k < K
        mask_v = o_v < V
        mask_h = mask_k[:, None] & mask_v[None, :]

        p_q = q + (bos * H + i_h) * K + o_k
        p_k = k + (bos * H + i_h) * K + o_k
        p_v = v + (bos * HV + i_hv) * V + o_v
        p_g = g + bos * HV + i_hv
        p_beta = beta + bos * HV + i_hv
        p_o = o + (bos * HV + i_hv) * V + o_v
        p_u = u_out + (bos * HV + i_hv) * V + o_v
        p_kt = k_out + (bos * HV + i_hv) * K + o_k
        p_gt = g_out + bos * HV + i_hv

        # Read only: this kernel never stores to `ssm`.
        p_h0 = ssm + (i_slot * HV + i_hv) * K * V + o_k[:, None] * V + o_v[None, :]
        b_h = tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

        for _ in tl.range(0, T):
            b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
            b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
            b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
            if USE_QK_L2NORM_IN_KERNEL:
                b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
                b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            b_q = b_q * scale
            b_beta = tl.load(p_beta).to(tl.float32)
            if APPLY_BETA_SIGMOID:
                b_beta = tl.sigmoid(b_beta)

            b_g = tl.load(p_g).to(tl.float32)
            if USE_GATE_IN_KERNEL:
                b_A = tl.load(A_log + i_hv).to(tl.float32)
                if HAS_DT_BIAS:
                    b_g = b_g + tl.load(dt_bias + i_hv).to(tl.float32)
                b_g = -exp(b_A) * softplus(b_g)

            b_hd = _decay(b_h, exp(b_g), USE_PTX)
            b_u = b_beta * (b_v - tl.sum(b_hd * b_k[:, None], 0))
            b_h = _rank1(b_k[:, None], b_u[None, :], b_hd, USE_PTX)
            b_o = tl.sum(b_h * b_q[:, None], 0)
            if ROUND_STATE:
                # A plain decode step stores its state in the pool's dtype and the next step
                # reads it back: round here, after the output, as that step does.
                b_h = b_h.to(ssm.dtype.element_ty).to(tl.float32)

            tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
            tl.store(p_u, b_u.to(p_u.dtype.element_ty), mask=mask_v)
            # k and g do not depend on the V block: one program per (row, value head) stores them.
            if i_v == 0:
                tl.store(p_kt, b_k.to(p_kt.dtype.element_ty), mask=mask_k)
                tl.store(p_gt, b_g.to(p_gt.dtype.element_ty))

            p_q += H * K
            p_k += H * K
            p_v += HV * V
            p_g += HV
            p_beta += HV
            p_o += HV * V
            p_u += HV * V
            p_kt += HV * K
            p_gt += HV

    @triton.jit(do_not_specialize=['num_slots', 'num_rows'])
    def _replay_tuples_kernel(
        ssm,
        u,
        k,
        g,
        slots,
        rows,
        steps,
        dest,
        num_slots,
        num_rows,
        T: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        USE_DEST: tl.constexpr,
        USE_PTX: tl.constexpr,
        ROUND_STATE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        NV = tl.cdiv(V, BV)
        i_v, i_nh = pid % NV, pid // NV
        i_n, i_hv = i_nh // HV, i_nh % HV

        # A request that is not valid returns before any load or store of the state. One check per
        # line: a scalar branch each, as `fused_recurrent` does for its pad rows.
        step = tl.load(steps + i_n)
        if step < 0:
            return
        i_slot = tl.load(slots + i_n).to(tl.int64)
        if i_slot < 0:
            return
        if i_slot >= num_slots:
            return
        if USE_DEST:
            i_dest = tl.load(dest + i_n).to(tl.int64)
            if i_dest < 0:
                return
            if i_dest >= num_slots:
                return
        else:
            i_dest = i_slot
        i_row = tl.load(rows + i_n).to(tl.int64)
        if i_row < 0:
            return
        if i_row >= num_rows:
            return

        o_k = tl.arange(0, BK)
        o_v = i_v * BV + tl.arange(0, BV)
        mask_k = o_k < K
        mask_v = o_v < V
        mask_h = mask_k[:, None] & mask_v[None, :]

        b_h = tl.load(ssm + (i_slot * HV + i_hv) * K * V + o_k[:, None] * V + o_v[None, :],
                      mask=mask_h, other=0).to(tl.float32)

        base = i_row * T
        p_u = u + (base * HV + i_hv) * V + o_v
        p_k = k + (base * HV + i_hv) * K + o_k
        p_g = g + base * HV + i_hv
        for t in tl.range(0, T):
            if t <= step:
                b_g = tl.load(p_g).to(tl.float32)
                b_u = tl.load(p_u, mask=mask_v, other=0).to(tl.float32)
                b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
                b_h = _rank1(b_k[:, None], b_u[None, :], _decay(b_h, exp(b_g), USE_PTX), USE_PTX)
                if ROUND_STATE:
                    b_h = b_h.to(ssm.dtype.element_ty).to(tl.float32)
            p_u += HV * V
            p_k += HV * K
            p_g += HV

        p_ht = ssm + (i_dest * HV + i_hv) * K * V + o_k[:, None] * V + o_v[None, :]
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)

    def replay_launch_config(K: int, V: int) -> dict:
        """``BV`` and ``num_warps`` of the replay kernel. UNMEASURED: the replay is elementwise (no
        reduction), so the tile shape cannot change a result. ``BV = min(32, next_pow2(V))`` and
        ``num_warps`` aims at 32 fp32 state values a thread (4 warps at K = V = 128), capped at 8.
        Candidates to measure on sm_90, sm_100/103 and sm_120: BV in {16, 32, 64, 128} x num_warps in
        {1, 2, 4, 8} at K = V = 128, T in {2, 4, 8}, against the same replay done by T launches of
        `fused_recurrent`."""
        BV = min(32, triton.next_power_of_2(V))
        tile = triton.next_power_of_2(K) * BV
        return {'BV': BV, 'num_warps': min(8, triton.next_power_of_2(max(1, tile // 1024)))}

    def _launch_verify(q, k, v, g, beta, scale, ssm, slots, u_out, k_out, g_out, o, *,
                       use_qk_l2norm_in_kernel, use_gate_in_kernel, A_log, dt_bias,
                       use_beta_sigmoid_in_kernel):
        N, T, H, K = k.shape
        HV, V = v.shape[2], v.shape[3]
        # The recurrence's own launch config: the same tile and warps give `tl.sum` the same order of
        # additions as `fused_recurrent`, so `u` and `o` are computed the way it computes them.
        cfg = configs.fused_recurrent(q.device, K, V, False, False, False)
        BV = cfg.pop('BV')
        grid = (triton.cdiv(V, BV) * N * HV,)
        with custom_device_ctx(q.device.index if q.is_cuda else None):
            _verify_tuples_kernel[grid](
                q=q, k=k, v=v, g=g, beta=beta,
                A_log=A_log.contiguous() if use_gate_in_kernel else None,
                dt_bias=dt_bias.contiguous() if use_gate_in_kernel and dt_bias is not None else None,
                o=o, ssm=ssm, slots=slots, u_out=u_out, k_out=k_out, g_out=g_out,
                scale=scale, num_slots=ssm.shape[0],
                T=T, H=H, HV=HV, K=K, V=V, BK=triton.next_power_of_2(K), BV=BV,
                USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
                USE_GATE_IN_KERNEL=use_gate_in_kernel,
                HAS_DT_BIAS=use_gate_in_kernel and dt_bias is not None,
                APPLY_BETA_SIGMOID=use_beta_sigmoid_in_kernel,
                USE_PTX=IS_NVIDIA,
                ROUND_STATE=ssm.dtype != torch.float32,
                **cfg,
            )

    def _launch_replay(ssm, u, k, g, slots, rows, steps, dest):
        HV, K, V = ssm.shape[1], ssm.shape[2], ssm.shape[3]
        cfg = replay_launch_config(K, V)
        BV = cfg.pop('BV')
        grid = (triton.cdiv(V, BV) * slots.shape[0] * HV,)
        with custom_device_ctx(ssm.device.index if ssm.is_cuda else None):
            _replay_tuples_kernel[grid](
                ssm=ssm, u=u, k=k, g=g, slots=slots, rows=rows, steps=steps, dest=dest,
                num_slots=ssm.shape[0], num_rows=u.shape[0],
                T=u.shape[1], HV=HV, K=K, V=V, BK=triton.next_power_of_2(K), BV=BV,
                USE_DEST=dest is not None, USE_PTX=IS_NVIDIA,
                ROUND_STATE=ssm.dtype != torch.float32,
                **cfg,
            )


# ----------------------------------------------------------------------------------- public API


def _use_kernel(backend: str, ssm: torch.Tensor) -> bool:
    if backend not in _BACKENDS:
        raise ValueError(f'`backend` is one of {_BACKENDS}, got {backend!r}.')
    if backend == 'reference':
        return False
    if backend == 'kernel':
        if not HAS_TRITON:
            raise RuntimeError('backend="kernel" needs Triton, which is not importable.')
        return True
    return HAS_TRITON and ssm.is_cuda


def _check_tensor(name: str, t: torch.Tensor, shape: tuple, dtype,
                  device: torch.device, contiguous: bool = False) -> None:
    """``dtype``: one dtype, a tuple of accepted dtypes, or None (any)."""
    if tuple(t.shape) != shape:
        raise ValueError(f'`{name}` must have shape {list(shape)}, got {list(t.shape)}.')
    if isinstance(dtype, tuple):
        if t.dtype not in dtype:
            raise ValueError(f'`{name}` must be one of {dtype}, got {t.dtype}.')
    elif dtype is not None and t.dtype != dtype:
        raise ValueError(f'`{name}` must be {dtype}, got {t.dtype}.')
    if t.device != device:
        raise ValueError(f'`{name}` must be on {device}, got {t.device}.')
    if contiguous and not t.is_contiguous():
        raise ValueError(f'`{name}` is written or read in place and must be contiguous.')


def _check_index(name: str, t: torch.Tensor, n: int, device: torch.device) -> None:
    if t.dtype not in _INDEX_DTYPES:
        raise ValueError(f'`{name}` must be an int32 or int64 tensor, got {t.dtype}.')
    _check_tensor(name, t, (n,), None, device)


@torch.no_grad()
def fused_recurrent_verify_tuples(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None,
    ssm: torch.Tensor,
    slots: torch.Tensor,
    u_out: torch.Tensor,
    k_out: torch.Tensor,
    g_out: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    use_beta_sigmoid_in_kernel: bool = False,
    backend: str = 'auto',
) -> torch.Tensor:
    """Run ``T`` positions per row from the state in ``ssm[slots[i]]``, store the tuples, keep ``ssm``.

    Every row has the same ``T`` positions. A caller whose rows hold fewer valid draft tokens pads
    them to ``T``; the padded positions are computed and ignored, because `replay_verify_tuples` stops
    at ``steps[i]``.

    Args:
        q, k: ``[N, T, H, K]``. ``v``: ``[N, T, HV, V]``, with ``HV % H == 0`` (key head
            ``i_hv // (HV // H)`` serves value head ``i_hv``).
        g: ``[N, T, HV]``, the log-decay, or the raw gate input with ``use_gate_in_kernel``.
        beta: ``[N, T, HV]``, post-sigmoid, or raw logits with ``use_beta_sigmoid_in_kernel``. One
            beta per value head only (``fused_recurrent`` also takes one per value element).
        scale: multiplies ``q``; ``None`` means ``K ** -0.5``.
        ssm: one layer's state pool ``[slots, HV, K, V]``, fp32, bf16 or fp16, contiguous. Read,
            never written. Not fp32: the running state is rounded to its dtype after every
            position (the module docstring).
        slots: ``[N]`` int32 or int64; row ``i`` starts from ``ssm[slots[i]]``. A slot below 0 or at
            or past ``ssm.shape[0]`` marks a pad row: nothing is read or written for it, and its
            ``o`` and tuples are unspecified.
        u_out: ``[R, T, HV, V]`` fp32, ``k_out``: ``[R, T, HV, K]`` fp32, ``g_out``: ``[R, T, HV]``
            fp32, all contiguous, ``R >= N``. Row ``i`` writes tuple row ``i``. ``k_out`` holds the
            L2-normalised key repeated to the value heads. ``g_out`` holds the log-decay after the
            in-kernel gate.
        out: optional preallocated output ``[N, T, HV, V]``, contiguous, ``v``'s dtype.
        use_qk_l2norm_in_kernel, use_gate_in_kernel, A_log, dt_bias, use_beta_sigmoid_in_kernel: as
            in ``fused_recurrent_gated_delta_rule``. ``A_log`` and ``dt_bias`` are ``[HV]``.
        backend: ``'auto'`` uses the Triton kernel for a CUDA ``ssm`` when Triton imports, else the
            reference; ``'kernel'`` and ``'reference'`` force one (``'kernel'`` on CPU tensors runs
            under ``TRITON_INTERPRET=1``).

    Returns ``o [N, T, HV, V]`` in ``v``'s dtype, equal to the output of
    ``fused_recurrent_gated_delta_rule`` for the same rows.
    """
    if k.ndim != 4 or v.ndim != 4:
        raise ValueError('`k` must be [N, T, H, K] and `v` [N, T, HV, V].')
    N, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[3]
    if HV % H != 0:
        raise ValueError(f'num_v_heads (HV={HV}) must be divisible by num_heads (H={H}).')
    device = ssm.device
    _check_tensor('q', q, (N, T, H, K), None, device)
    _check_tensor('k', k, (N, T, H, K), None, device)
    _check_tensor('v', v, (N, T, HV, V), None, device)
    _check_tensor('g', g, (N, T, HV), None, device)
    _check_tensor('beta', beta, (N, T, HV), None, device)
    _check_tensor('ssm', ssm, (ssm.shape[0], HV, K, V), STATE_DTYPES, device, contiguous=True)
    _check_index('slots', slots, N, device)
    rows = u_out.shape[0]
    if rows < N:
        raise ValueError(f'`u_out` has {rows} tuple rows for {N} rows.')
    _check_tensor('u_out', u_out, (rows, T, HV, V), torch.float32, device, contiguous=True)
    _check_tensor('k_out', k_out, (rows, T, HV, K), torch.float32, device, contiguous=True)
    _check_tensor('g_out', g_out, (rows, T, HV), torch.float32, device, contiguous=True)
    if use_gate_in_kernel:
        if A_log is None:
            raise ValueError('`A_log` must be provided when `use_gate_in_kernel=True`.')
        _check_tensor('A_log', A_log, (HV,), None, device)
        if dt_bias is not None:
            _check_tensor('dt_bias', dt_bias, (HV,), None, device)
    use_kernel = _use_kernel(backend, ssm)
    if out is None:
        o = torch.empty_like(v) if use_kernel else torch.zeros_like(v)
    else:
        _check_tensor('out', out, (N, T, HV, V), v.dtype, device, contiguous=True)
        o = out
    if scale is None:
        scale = K ** -0.5
    if N == 0 or T == 0:
        return o

    flags = dict(use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, use_gate_in_kernel=use_gate_in_kernel,
                 A_log=A_log, dt_bias=dt_bias, use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel)
    if use_kernel:
        _launch_verify(q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous(),
                       beta.contiguous(), scale, ssm, slots.contiguous(), u_out, k_out, g_out, o,
                       **flags)
    else:
        _reference_verify(q, k, v, g, beta, scale, ssm, slots, o, u_out, k_out, g_out, flags)
    return o


@torch.no_grad()
def replay_verify_tuples(
    ssm: torch.Tensor,
    u: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    slots: torch.Tensor,
    rows: torch.Tensor,
    steps: torch.Tensor,
    dest: torch.Tensor | None = None,
    *,
    backend: str = 'auto',
) -> None:
    """Fold the accepted positions of each request into a state slot.

    For request ``i``, apply tuple positions ``0..steps[i]`` of tuple row ``rows[i]`` to
    ``ssm[slots[i]]``, in order, each as ``h = k outer u + exp(g) * h`` with the product rounded
    before the add (`decay_rank1_update`), and store the result in ``ssm[dest[i]]``, or in
    ``ssm[slots[i]]`` when ``dest`` is None. The result equals, bit for bit, the state that
    `fused_recurrent_verify_tuples` holds after the same positions, because both apply the same update
    to the same stored ``u``, ``k`` and ``g``.

    A request is skipped, with nothing read or written, when ``steps[i] < 0`` or when ``slots[i]``,
    ``dest[i]`` or ``rows[i]`` is below 0 or at or past its range (``ssm.shape[0]``, ``ssm.shape[0]``,
    ``u.shape[0]``). A ``steps[i]`` past the last position replays all ``T`` positions.

    The requests run in no order. The caller keeps the ``slots`` distinct from each other, and every
    ``dest[i]`` out of every ``slots[j]`` with ``j != i``.

    Args:
        ssm: ``[slots, HV, K, V]`` fp32, bf16 or fp16, contiguous, updated in place. Not fp32: the
            state is rounded to its dtype after every replayed position (the module docstring).
        u: ``[R, T, HV, V]``, k: ``[R, T, HV, K]``, g: ``[R, T, HV]``, fp32, contiguous: the tuples
            `fused_recurrent_verify_tuples` wrote.
        slots, rows, steps, dest: ``[n]`` int32 or int64.
        backend: as in `fused_recurrent_verify_tuples`.
    """
    if ssm.ndim != 4:
        raise ValueError('`ssm` must be [slots, HV, K, V].')
    _, HV, K, V = ssm.shape
    device = ssm.device
    R, T = u.shape[0], u.shape[1]
    _check_tensor('ssm', ssm, tuple(ssm.shape), STATE_DTYPES, device, contiguous=True)
    _check_tensor('u', u, (R, T, HV, V), torch.float32, device, contiguous=True)
    _check_tensor('k', k, (R, T, HV, K), torch.float32, device, contiguous=True)
    _check_tensor('g', g, (R, T, HV), torch.float32, device, contiguous=True)
    n = slots.shape[0]
    _check_index('slots', slots, n, device)
    _check_index('rows', rows, n, device)
    _check_index('steps', steps, n, device)
    if dest is not None:
        _check_index('dest', dest, n, device)
    use_kernel = _use_kernel(backend, ssm)
    if n == 0:
        return
    if use_kernel:
        _launch_replay(ssm, u, k, g, slots.contiguous(), rows.contiguous(), steps.contiguous(),
                       None if dest is None else dest.contiguous())
    else:
        _reference_replay(ssm, u, k, g, slots, rows, steps, dest)


# ------------------------------------------------------------------ the flat verify step, fused
#
# A decode-only step of a flat speculative verify (`tnd.models.qwen3_x_moe.FlatVerify`) in two
# launches a layer, the count `fused_decode.fused_gdn_decode` and `conv_decode.conv_decode_update`
# need for plain decode. The step's ``n`` rows are one-token decode rows grouped into entries: entry
# ``r`` owns rows ``first[r] .. first[r] + lens[r] - 1`` (its positions ``0 .. lens[r] - 1``) of
# slot ``slots[r]``. A row index at or past ``n`` is skipped. Pad rows of a graph bucket are entries
# of their own on the trash slot (``lens = 1``, ``steps = -1``), so every row below ``n`` gets a
# finite output.
#
# Each entry first folds the positions of its previous verify that were accepted
# (``0 .. steps[r]``, stored as tuples and conv inputs at ``[slot, t]``) into its window and state,
# when ``steps[r] >= 0`` and ``applied[slot] == base[r]``. Then it verifies its positions from the
# folded state, storing their tuples and conv inputs at ``[slot, t]`` and never the state. Its
# folded state is read once and written once.
#
# `flat_verify_conv` is the first launch (the window fold, the conv of each row, the conv inputs);
# `flat_verify_recurrent` the second (the state fold, the delta rule of each row, the gated
# RMSNorm, ``applied``). The eager path (`_flat_verify` plus `flat_commit_rows` in the model) does
# the same work with the same buffers, so the two paths can follow each other step by step.
#
# Races. The conv launch reads ``applied`` and never writes it, so all its channel blocks of one
# entry make the same fold decision; its channel block 0 writes that decision to ``fold``. The
# recurrent launch reads ``fold``, never ``applied``, and only its value head 0 writes ``applied``
# (as `fused_gdn_decode` does). Within a program, every load of the slot's window, conv inputs,
# state or tuples comes before a `tl.debug_barrier`, and every store of them after it. Entries name
# distinct slots, except pad entries, which share the trash slot and never fold.


def _flat_conv_reference(mixed, n, conv_state, conv_in, weight, slots, first, lens, steps, base,
                         applied, fold, key_dim, out):
    C, KW = conv_state.shape[1], conv_state.shape[2]
    T = conv_in.shape[1]
    w = weight.float()
    vd = C - 2 * key_dim
    q_out = out[:n * key_dim].view(n, key_dim)
    k_out = out[n * key_dim:2 * n * key_dim].view(n, key_dim)
    v_out = out[2 * n * key_dim:].view(n, vd)
    for r, (s, f0, ln, st, b) in enumerate(zip(slots.tolist(), first.tolist(), lens.tolist(),
                                               steps.tolist(), base.tolist())):
        live = st >= 0 and int(applied[s]) == b
        fold[r] = st if live else -1
        s0 = st + 1 if live else 0
        rows = [f0 + t for t in range(min(ln, T)) if f0 + t < n]
        fresh = (mixed[rows].to(conv_state.dtype).t() if rows
                 else conv_state.new_zeros(C, 0))
        seq = torch.cat([conv_state[s], conv_in[s, :s0].t(), fresh], dim=1)   # [C, KW + s0 + m]
        for t, row in enumerate(rows):
            win = seq[:, s0 + t + 1:s0 + t + 1 + KW]
            x = _silu((win.to(weight.dtype).float() * w).sum(-1)).to(out.dtype)
            q_out[row], k_out[row], v_out[row] = x[:key_dim], x[key_dim:2 * key_dim], x[2 * key_dim:]
        if live:
            conv_state[s] = seq[:, s0:s0 + KW]
        for t, row in enumerate(rows):
            conv_in[s, t] = mixed[row].to(conv_in.dtype)


def _silu(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(x)


def _flat_recurrent_reference(qkv, proj, ssm, u_buf, k_buf, g_buf, slots, first, lens, base, fold,
                              applied, A_log, dt_bias, norm_w, out, *, n, H, z_offset, b_offset,
                              a_offset, scale, eps):
    HV, K, V = ssm.shape[1], ssm.shape[2], ssm.shape[3]
    T = u_buf.shape[1]
    q_all = qkv[:n * H * K].view(n, H, K)
    k_all = qkv[n * H * K:2 * n * H * K].view(n, H, K)
    v_all = qkv[2 * n * H * K:].view(n, HV, V)
    for s, f0, ln, b, f in zip(slots.tolist(), first.tolist(), lens.tolist(), base.tolist(),
                               fold.tolist()):
        h = ssm[s].float().clone()
        for t in range(min(f + 1, T)):
            h = decay_rank1_update(h, _decay_factor(g_buf[s, t]), k_buf[s, t], u_buf[s, t])
            h = round_state(h, ssm.dtype)
        if f >= 0:
            ssm[s] = h.to(ssm.dtype)
            applied[s] = b + f + 1
        rows = [f0 + t for t in range(min(ln, T)) if f0 + t < n]
        if not rows:
            continue
        p = proj[rows].float()
        o, u, k_t, g_t, _ = reference_recurrence(
            q_all[rows][None], k_all[rows][None], v_all[rows][None],
            p[:, a_offset:a_offset + HV][None], p[:, b_offset:b_offset + HV][None], scale, h[None],
            use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, A_log=A_log, dt_bias=dt_bias,
            use_beta_sigmoid_in_kernel=True, state_dtype=ssm.dtype)
        m = len(rows)
        u_buf[s, :m], k_buf[s, :m], g_buf[s, :m] = u[0], k_t[0], g_t[0]
        x = o[0].to(out.dtype).float()                                        # [m, HV, V]
        rstd = 1 / torch.sqrt((x * x).mean(-1, keepdim=True) + eps)
        z = p[:, z_offset:z_offset + HV * V].view(m, HV, V)
        y = x * rstd * norm_w.float() * (z * torch.sigmoid(z))
        out[rows] = y.reshape(m, HV * V).to(out.dtype)


if HAS_TRITON:

    @triton.jit(do_not_specialize=['n'])
    def _flat_conv_kernel(
        mixed,          # [>= n, stride_mixed] this step's projected qkv (a strided view is fine)
        conv_state,     # [slots, C, KW] the layer's window pool, folded in place
        conv_in,        # [slots, T, C] the conv inputs of each slot's verify positions
        weight,         # [C, KW]
        slots, first, lens, steps, base,   # [grid] per entry
        applied,        # [slots] read only
        out,            # [n * C] q, then k, then v, each contiguous over the rows
        fold_out,       # [grid] int32: the positions folded (steps), or -1
        n,
        stride_mixed,
        T: tl.constexpr,
        C: tl.constexpr,
        KW: tl.constexpr,
        KEY_DIM: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        i_r = tl.program_id(0).to(tl.int64)
        i_c = tl.program_id(1)
        slot = tl.load(slots + i_r).to(tl.int64)
        f0 = tl.load(first + i_r).to(tl.int64)
        ln = tl.load(lens + i_r).to(tl.int64)
        st = tl.load(steps + i_r).to(tl.int64)
        live = (st >= 0) & (tl.load(applied + slot).to(tl.int64) == tl.load(base + i_r).to(tl.int64))
        s0 = tl.where(live, st + 1, 0)

        o_c = i_c * BLOCK_C + tl.arange(0, BLOCK_C)
        o_k = tl.arange(0, BLOCK_K)
        m_c = o_c < C
        m_ck = m_c[:, None] & (o_k[None, :] < KW)
        p_conv = conv_state + slot * C * KW + o_c[:, None] * KW
        p_in = conv_in + slot * T * C + o_c[:, None]
        w = tl.load(weight + o_c[:, None] * KW + o_k[None, :], mask=m_ck, other=0).to(tl.float32)

        # The window of position t is columns s0 + t + 1 .. s0 + t + KW of the sequence
        # [stored window (KW columns), conv inputs 0 .. s0 - 1, this step's rows]. Each tile column
        # comes from exactly one of the three; the other two loads are masked to 0.
        a = o_k[None, :] + s0
        folded = (tl.load(p_conv + a, mask=m_ck & (a < KW), other=0).to(tl.float32)
                  + tl.load(p_in + (a - KW) * C, mask=m_ck & (a >= KW), other=0).to(tl.float32))
        for t in tl.static_range(T):
            row = f0 + t
            if t < ln:
                if row < n:
                    a = o_k[None, :] + (s0 + t + 1)
                    win = (tl.load(p_conv + a, mask=m_ck & (a < KW), other=0).to(tl.float32)
                           + tl.load(p_in + (a - KW) * C, mask=m_ck & (a >= KW) & (a < KW + s0),
                                     other=0).to(tl.float32)
                           + tl.load(mixed + (f0 + a - KW - s0) * stride_mixed + o_c[:, None],
                                     mask=m_ck & (a >= KW + s0), other=0)
                           .to(conv_state.dtype.element_ty).to(tl.float32))
                    win = win.to(conv_state.dtype.element_ty)
                    acc = tl.sum(win.to(weight.dtype.element_ty).to(tl.float32) * w, axis=1)
                    x = acc * tl.sigmoid(acc)
                    dst = tl.where(o_c < KEY_DIM, row * KEY_DIM + o_c,
                                   tl.where(o_c < 2 * KEY_DIM,
                                            n * KEY_DIM + row * KEY_DIM + (o_c - KEY_DIM),
                                            2 * n * KEY_DIM + row * (C - 2 * KEY_DIM)
                                            + (o_c - 2 * KEY_DIM)))
                    tl.store(out + dst, x.to(out.dtype.element_ty), mask=m_c)
        # Every load of this channel block's window and conv inputs is above, every store below.
        tl.debug_barrier()
        if live:
            tl.store(p_conv + o_k[None, :], folded.to(conv_state.dtype.element_ty), mask=m_ck)
        for t in tl.static_range(T):
            row = f0 + t
            if t < ln:
                if row < n:
                    new = tl.load(mixed + row * stride_mixed + o_c, mask=m_c, other=0)
                    tl.store(conv_in + (slot * T + t) * C + o_c,
                             new.to(conv_in.dtype.element_ty), mask=m_c)
        if i_c == 0:
            tl.store(fold_out + i_r, tl.where(live, st, -1).to(tl.int32))

    @triton.jit(do_not_specialize=['n'])
    def _flat_recurrent_kernel(
        qkv,            # `flat_verify_conv`'s output
        proj,           # [>= n, stride_proj] merged projection; z, b, a read in place
        ssm,            # [slots, HV, K, V] folded in place
        u_buf, k_buf, g_buf,               # [slots, T, HV, V], [slots, T, HV, K], [slots, T, HV]
        slots, first, lens, base, fold,    # [grid] per entry; `fold` from the conv launch
        applied,        # [slots] written by value head 0 of a folding entry, never read
        A_log, dt_bias, norm_w,
        out,            # [n, HV * V] out_proj's input, in the model dtype
        n,
        stride_proj,
        scale,
        eps,
        T: tl.constexpr,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        Z_OFF: tl.constexpr,
        B_OFF: tl.constexpr,
        A_OFF: tl.constexpr,
        USE_PTX: tl.constexpr,
        ROUND_STATE: tl.constexpr,
    ):
        KEY_DIM = H * K
        VALUE_DIM = HV * V
        pid = tl.program_id(0).to(tl.int64)
        i_r, i_hv = pid // HV, pid % HV
        i_h = i_hv // (HV // H)
        slot = tl.load(slots + i_r).to(tl.int64)
        f0 = tl.load(first + i_r).to(tl.int64)
        ln = tl.load(lens + i_r).to(tl.int64)
        f = tl.load(fold + i_r).to(tl.int64)

        o_k = tl.arange(0, BK)
        o_v = tl.arange(0, BV)
        mask_k = o_k < K
        mask_v = o_v < V
        mask_h = mask_k[:, None] & mask_v[None, :]
        p_h = ssm + (slot * HV + i_hv) * K * V + o_k[:, None] * V + o_v[None, :]
        b_h = tl.load(p_h, mask=mask_h, other=0).to(tl.float32)
        p_u = u_buf + (slot * T * HV + i_hv) * V + o_v
        p_kt = k_buf + (slot * T * HV + i_hv) * K + o_k
        p_gt = g_buf + slot * T * HV + i_hv

        # The fold: positions 0 .. f of the previous verify, as `_replay_tuples_kernel` applies them.
        for t in tl.static_range(T):
            if t <= f:
                b_g = tl.load(p_gt + t * HV).to(tl.float32)
                b_u = tl.load(p_u + t * HV * V, mask=mask_v, other=0).to(tl.float32)
                b_k = tl.load(p_kt + t * HV * K, mask=mask_k, other=0).to(tl.float32)
                b_h = _rank1(b_k[:, None], b_u[None, :], _decay(b_h, exp(b_g), USE_PTX), USE_PTX)
                if ROUND_STATE:
                    b_h = b_h.to(ssm.dtype.element_ty).to(tl.float32)
        # Every load of this head's state and tuples is above, every store below.
        tl.debug_barrier()
        if f >= 0:
            tl.store(p_h, b_h.to(p_h.dtype.element_ty), mask=mask_h)
            if i_hv == 0:
                tl.store(applied + slot,
                         (tl.load(base + i_r).to(tl.int64) + f + 1).to(applied.dtype.element_ty))

        b_A = -exp(tl.load(A_log + i_hv).to(tl.float32))
        b_dt = tl.load(dt_bias + i_hv).to(tl.float32)
        b_w = tl.load(norm_w + o_v, mask=mask_v, other=0).to(tl.float32)
        for t in tl.static_range(T):
            row = f0 + t
            if t < ln:
                if row < n:
                    b_q = tl.load(qkv + row * KEY_DIM + i_h * K + o_k, mask=mask_k,
                                  other=0).to(tl.float32)
                    b_k = tl.load(qkv + n * KEY_DIM + row * KEY_DIM + i_h * K + o_k, mask=mask_k,
                                  other=0).to(tl.float32)
                    b_v = tl.load(qkv + 2 * n * KEY_DIM + row * VALUE_DIM + i_hv * V + o_v,
                                  mask=mask_v, other=0).to(tl.float32)
                    b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
                    b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
                    b_q = b_q * scale
                    p_row = proj + row * stride_proj
                    b_beta = tl.sigmoid(tl.load(p_row + B_OFF + i_hv).to(tl.float32))
                    b_g = b_A * softplus(tl.load(p_row + A_OFF + i_hv).to(tl.float32) + b_dt)
                    b_hd = _decay(b_h, exp(b_g), USE_PTX)
                    b_u = b_beta * (b_v - tl.sum(b_hd * b_k[:, None], 0))
                    b_h = _rank1(b_k[:, None], b_u[None, :], b_hd, USE_PTX)
                    b_o = tl.sum(b_h * b_q[:, None], 0)
                    if ROUND_STATE:
                        b_h = b_h.to(ssm.dtype.element_ty).to(tl.float32)
                    tl.store(p_u + t * HV * V, b_u, mask=mask_v)
                    tl.store(p_kt + t * HV * K, b_k, mask=mask_k)
                    tl.store(p_gt + t * HV, b_g)
                    # Gated RMSNorm, as `fused_gdn_decode`: the output rounded to the model dtype.
                    x = b_o.to(out.dtype.element_ty).to(tl.float32)
                    b_rstd = 1 / tl.sqrt(tl.sum(tl.where(mask_v, x * x, 0.0), axis=0) / V + eps)
                    b_z = tl.load(p_row + Z_OFF + i_hv * V + o_v, mask=mask_v,
                                  other=0).to(tl.float32)
                    b_y = x * b_rstd * b_w * (b_z * tl.sigmoid(b_z))
                    tl.store(out + row * VALUE_DIM + i_hv * V + o_v,
                             b_y.to(out.dtype.element_ty), mask=mask_v)


@torch.no_grad()
def flat_verify_conv(mixed: torch.Tensor, n: int, conv_state: torch.Tensor, conv_in: torch.Tensor,
                     weight: torch.Tensor, slots: torch.Tensor, first: torch.Tensor,
                     lens: torch.Tensor, steps: torch.Tensor, base: torch.Tensor,
                     applied: torch.Tensor, fold: torch.Tensor, key_dim: int,
                     out_dtype: torch.dtype, *, backend: str = 'auto') -> torch.Tensor:
    """The first launch of a fused flat verify step (the section comment above), for ``n`` rows
    and ``n`` entries.

    Per entry ``r``: when ``steps[r] >= 0`` and ``applied[slot] == base[r]``, the window of slot
    ``slots[r]`` becomes the last ``KW`` columns of [the window, ``conv_in[slot, 0 .. steps]``]
    and ``fold[r] = steps[r]``, else ``fold[r] = -1`` and the window stays. Row ``first[r] + t``
    (``t < lens[r]``) gets ``silu(sum(window_t * weight))``, with ``window_t`` the folded window
    shifted by ``t + 1`` columns of this step's rows; its input is stored at ``conv_in[slot, t]``.
    ``applied`` is read, not written. Returns ``qkv`` ``[n * C]`` laid out as
    `conv_decode.conv_decode_update` lays it out. ``fold``: ``[>= n]`` int32, written."""
    C, KW = int(conv_state.shape[1]), int(conv_state.shape[2])
    T = int(conv_in.shape[1])
    if tuple(weight.shape) != (C, KW) or mixed.shape[-1] != C or mixed.stride(-1) != 1:
        raise ValueError(f"flat_verify_conv: weight [{C}, {KW}] and mixed [>= n, {C}] with unit "
                         f"last stride, got {tuple(weight.shape)} and {tuple(mixed.shape)}")
    if not (conv_state.is_contiguous() and conv_in.is_contiguous() and weight.is_contiguous()):
        raise ValueError("flat_verify_conv: conv_state, conv_in and weight are written or read "
                         "in place and must be contiguous")
    if tuple(conv_in.shape) != (conv_state.shape[0], T, C) or mixed.shape[0] < n:
        raise ValueError(f"flat_verify_conv: conv_in must be [{conv_state.shape[0]}, T, {C}] and "
                         f"mixed must hold {n} rows")
    out = torch.empty(n * C, dtype=out_dtype, device=mixed.device)
    if n == 0:
        return out
    if _use_kernel(backend, conv_state):
        BLOCK_C = min(256, triton.next_power_of_2(C))          # `conv_decode_update`'s block
        _flat_conv_kernel[(n, triton.cdiv(C, BLOCK_C))](
            mixed, conv_state, conv_in, weight, slots, first, lens, steps, base, applied, out,
            fold, n, mixed.stride(0), T=T, C=C, KW=KW, KEY_DIM=key_dim, BLOCK_C=BLOCK_C,
            BLOCK_K=triton.next_power_of_2(KW))
    else:
        _flat_conv_reference(mixed, n, conv_state, conv_in, weight, slots[:n], first[:n],
                             lens[:n], steps[:n], base[:n], applied, fold, key_dim, out)
    return out


@torch.no_grad()
def flat_verify_recurrent(qkv: torch.Tensor, proj: torch.Tensor, ssm: torch.Tensor,
                          u: torch.Tensor, k: torch.Tensor, g: torch.Tensor,
                          slots: torch.Tensor, first: torch.Tensor, lens: torch.Tensor,
                          base: torch.Tensor, fold: torch.Tensor, applied: torch.Tensor,
                          A_log: torch.Tensor, dt_bias: torch.Tensor, norm_weight: torch.Tensor,
                          out: torch.Tensor, *, n: int, num_k_heads: int, z_offset: int,
                          b_offset: int, a_offset: int, scale: float, eps: float,
                          backend: str = 'auto') -> None:
    """The second launch of a fused flat verify step, for ``n`` rows and ``n`` entries.

    Per entry ``r``: when ``fold[r] >= 0`` (the conv launch's decision), tuple positions
    ``0 .. fold[r]`` at ``[slot]`` are folded into ``ssm[slot]`` as `replay_verify_tuples` folds
    them, the state is stored once and ``applied[slot] = base[r] + fold[r] + 1``. Then rows
    ``first[r] + t`` (``t < lens[r]``) run the gates, the delta rule and the gated RMSNorm of
    `fused_gdn_decode` from that state, with the state rounded after every position as a plain
    decode step stores it. Their outputs go to ``out[row]``, their tuples to ``u, k, g`` at
    ``[slot, t]``; the state is not stored again."""
    HV, K, V = int(ssm.shape[1]), int(ssm.shape[2]), int(ssm.shape[3])
    H = int(num_k_heads)
    T = int(u.shape[1])
    if H <= 0 or HV % H:
        raise ValueError(f"value heads {HV} must be a multiple of key heads {H}")
    for name, t in (("ssm", ssm), ("u", u), ("k", k), ("g", g), ("out", out)):
        if not t.is_contiguous():
            raise ValueError(f"flat_verify_recurrent: `{name}` must be contiguous")
    if proj.stride(-1) != 1 or proj.shape[0] < n or qkv.numel() != n * (2 * H * K + HV * V):
        raise ValueError("flat_verify_recurrent: proj [>= n, W] with unit last stride and qkv of "
                         f"{n} rows, got {tuple(proj.shape)} and {qkv.numel()} values")
    if tuple(out.shape) != (n, HV * V):
        raise ValueError(f"out must be [{n}, {HV * V}], got {tuple(out.shape)}")
    if n == 0:
        return
    if _use_kernel(backend, ssm):
        from tnd.kernels.gdn.fused_decode import launch_config
        _flat_recurrent_kernel[(n * HV,)](
            qkv, proj, ssm, u, k, g, slots, first, lens, base, fold, applied, A_log, dt_bias,
            norm_weight, out, n, proj.stride(0), scale, eps,
            T=T, H=H, HV=HV, K=K, V=V, BK=triton.next_power_of_2(K),
            BV=triton.next_power_of_2(V), Z_OFF=z_offset, B_OFF=b_offset, A_OFF=a_offset,
            USE_PTX=IS_NVIDIA, ROUND_STATE=ssm.dtype != torch.float32, **launch_config(K, V))
    else:
        _flat_recurrent_reference(qkv, proj, ssm, u, k, g, slots[:n], first[:n], lens[:n],
                                  base[:n], fold[:n], applied, A_log, dt_bias, norm_weight, out,
                                  n=n, H=H, z_offset=z_offset, b_offset=b_offset,
                                  a_offset=a_offset, scale=scale, eps=eps)
