"""Tuple verify and replay of the GDN recurrent state (`tnd.kernels.gdn.verify_tuples`).

Five tests, each calling `fused_recurrent_verify_tuples` and `replay_verify_tuples` (or the fused
flat step, `flat_verify_conv` and `flat_verify_recurrent`) directly on CPU
tensors, which runs the pure-torch reference (`backend="reference"`).

The Triton kernels run inside the same tests only where they can: on a CUDA GPU with Triton, or on CPU
tensors with Triton under ``TRITON_INTERPRET=1`` (the kernel pre-flight sets it). The tests then
call the kernels with ``backend="kernel"`` and compare them with the reference (kernel and reference
add in a different order, so the comparison is ``assert_close``, not bit equality). On a host with
neither (a laptop without Triton) this part does not run, and the tests pass on the reference alone.

Run: ``python3 -m pytest -q tests/test_gdn_verify_tuples.py``.
"""
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

torch = pytest.importorskip("torch")

from tnd.kernels.gdn import verify_tuples as vt  # noqa: E402  (after the path insert)

N, T, H, HV, K, V, S = 3, 4, 2, 4, 8, 16, 6
SCALE = K ** -0.5
SENTINEL = 7.0
RTOL, ATOL = 1e-4, 1e-5


def _kernel_device():
    """The device the kernels can run on here, or None when only the reference can run."""
    if not vt.HAS_TRITON:
        return None
    if os.environ.get("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    return torch.device("cuda") if torch.cuda.is_available() else None


def _case():
    """Random inputs on CPU: ``N`` rows of ``T`` positions over a pool of ``S`` slots."""
    gen = torch.Generator().manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, generator=gen)

    return dict(
        q=rand(N, T, H, K), k=rand(N, T, H, K), v=rand(N, T, HV, V),
        g=-torch.rand(N, T, HV, generator=gen),          # a log-decay is <= 0
        beta=torch.rand(N, T, HV, generator=gen),
        ssm=0.1 * rand(S, HV, K, V),
    )


def _to(case, device):
    return {name: t.to(device) for name, t in case.items()}


def _verify(c, slots, backend, **flags):
    """Run the verify; returns ``o`` and the three tuple tensors, pre-filled with a sentinel."""
    dev = c["ssm"].device
    u = torch.full((N, T, HV, V), SENTINEL, device=dev)
    kt = torch.full((N, T, HV, K), SENTINEL, device=dev)
    gt = torch.full((N, T, HV), SENTINEL, device=dev)
    o = vt.fused_recurrent_verify_tuples(
        c["q"], c["k"], c["v"], c["g"], c["beta"], SCALE, c["ssm"], slots.to(dev), u, kt, gt,
        use_qk_l2norm_in_kernel=True, backend=backend, **flags)
    return o, u, kt, gt


def _prefix_state(c, slots, tokens):
    """The state of each row after ``tokens`` tokens: the reference recurrence run on them alone."""
    n = slice(None, tokens)
    return vt.reference_recurrence(
        c["q"][:, n], c["k"][:, n], c["v"][:, n], c["g"][:, n], c["beta"][:, n], SCALE,
        c["ssm"][slots], use_qk_l2norm_in_kernel=True)[4]


def _naive(c, slots):
    """An independent float64 delta rule, one (row, head) at a time: ``o`` and ``u`` per position."""
    c = {name: t.double() for name, t in c.items()}
    o = torch.zeros(N, T, HV, V, dtype=torch.float64)
    u = torch.zeros(N, T, HV, V, dtype=torch.float64)
    for n in range(N):
        for hv in range(HV):
            h = c["ssm"][slots[n], hv].clone()                     # [K, V]
            for t in range(T):
                q, k = c["q"][n, t, hv // (HV // H)], c["k"][n, t, hv // (HV // H)]
                q = q / torch.sqrt(q @ q + 1e-6) * SCALE
                k = k / torch.sqrt(k @ k + 1e-6)
                h = h * torch.exp(c["g"][n, t, hv])
                u[n, t, hv] = c["beta"][n, t, hv] * (c["v"][n, t, hv] - k @ h)
                h = h + torch.outer(k, u[n, t, hv])
                o[n, t, hv] = q @ h
    return o, u


def test_replay_of_steps_0_to_a_equals_the_recurrence_after_a_plus_1_tokens():
    """Replaying positions ``0..a`` gives, bit for bit, the state the recurrence holds after
    ``a + 1`` tokens, for ``a`` in {0, 1, T-1}, with one step count per request, and into a
    separate destination slot. The Triton kernels, where they can run (see the module docstring),
    must land within ``assert_close`` of the same state; on a host without them that part is not run."""
    c = _case()
    slots, rows = torch.tensor([4, 0, 2]), torch.arange(N)
    _, u, kt, gt = _verify(c, slots, "reference")
    unused = [s for s in range(S) if s not in slots.tolist()]

    for a in (0, 1, T - 1):
        pool = c["ssm"].clone()
        vt.replay_verify_tuples(pool, u, kt, gt, slots, rows, torch.full((N,), a), backend="reference")
        assert torch.equal(pool[slots], _prefix_state(c, slots, a + 1))
        assert torch.equal(pool[unused], c["ssm"][unused])

    steps, dest = torch.tensor([T - 1, 0, 1]), torch.tensor([5, 1, 3])
    pool = c["ssm"].clone()
    vt.replay_verify_tuples(pool, u, kt, gt, slots, rows, steps, dest, backend="reference")
    for i in range(N):
        assert torch.equal(pool[dest[i]], _prefix_state(c, slots, int(steps[i]) + 1)[i])
    assert torch.equal(pool[slots], c["ssm"][slots])

    device = _kernel_device()
    if device is not None:
        ck = _to(c, device)
        _, uk, ktk, gtk = _verify(ck, slots, "kernel")
        for a in (0, 1, T - 1):
            pool = ck["ssm"].clone()
            vt.replay_verify_tuples(pool, uk, ktk, gtk, slots.to(device), rows.to(device),
                                    torch.full((N,), a, device=device), backend="kernel")
            torch.testing.assert_close(pool[slots.to(device)].cpu(), _prefix_state(c, slots, a + 1),
                                       rtol=RTOL, atol=ATOL)
        pool = ck["ssm"].clone()
        vt.replay_verify_tuples(pool, uk, ktk, gtk, slots.to(device), rows.to(device),
                                steps.to(device), dest.to(device), backend="kernel")
        for i in range(N):
            torch.testing.assert_close(pool[dest[i]].cpu(),
                                       _prefix_state(c, slots, int(steps[i]) + 1)[i],
                                       rtol=RTOL, atol=ATOL)


def test_verify_leaves_ssm_unchanged_and_matches_a_float64_delta_rule():
    """Verify never writes the pool, and its output and tuples match an independent float64 delta
    rule (the gate-in-kernel and sigmoid-in-kernel forms too). Where the Triton kernel can run (see
    the module docstring) it must match the reference; on a host without it that part is not run."""
    c = _case()
    slots = torch.tensor([4, 0, 2])
    before = c["ssm"].clone()
    o, u, kt, gt = _verify(c, slots, "reference")
    assert torch.equal(c["ssm"], before)

    o_naive, u_naive = _naive(c, slots)
    torch.testing.assert_close(o.double(), o_naive, rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(u.double(), u_naive, rtol=RTOL, atol=ATOL)
    assert torch.equal(gt, c["g"])
    key = c["k"] / torch.sqrt((c["k"] ** 2).sum(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(kt, key.repeat_interleave(HV // H, dim=2), rtol=RTOL, atol=ATOL)

    # The in-kernel gate and beta sigmoid give the same run as passing their results.
    a_log, dt_bias, raw_g = torch.randn(HV), torch.randn(HV), torch.randn(N, T, HV)
    raw_beta = torch.randn(N, T, HV)
    gate = -torch.exp(a_log) * torch.nn.functional.softplus(raw_g + dt_bias)
    gated = dict(c, g=raw_g, beta=raw_beta)
    o_in, u_in, _, g_in = _verify(gated, slots, "reference", use_gate_in_kernel=True, A_log=a_log,
                                  dt_bias=dt_bias, use_beta_sigmoid_in_kernel=True)
    o_out, u_out, _, g_out = _verify(dict(c, g=gate, beta=torch.sigmoid(raw_beta)), slots, "reference")
    torch.testing.assert_close(g_in, gate, rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(o_in, o_out, rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(u_in, u_out, rtol=RTOL, atol=ATOL)
    assert torch.equal(c["ssm"], before)

    device = _kernel_device()
    if device is not None:
        ck = _to(c, device)
        ok, uk, ktk, gtk = _verify(ck, slots, "kernel")
        assert torch.equal(ck["ssm"].cpu(), before)
        for got, want in ((ok, o), (uk, u), (ktk, kt), (gtk, gt)):
            torch.testing.assert_close(got.cpu(), want, rtol=RTOL, atol=ATOL)
        o_in_k, _, _, g_in_k = _verify(_to(gated, device), slots, "kernel", use_gate_in_kernel=True,
                                       A_log=a_log.to(device), dt_bias=dt_bias.to(device),
                                       use_beta_sigmoid_in_kernel=True)
        torch.testing.assert_close(o_in_k.cpu(), o_in, rtol=RTOL, atol=ATOL)
        torch.testing.assert_close(g_in_k.cpu(), g_in, rtol=RTOL, atol=ATOL)


def test_pad_and_out_of_range_requests_touch_nothing():
    """A verify row with slot -1 reads and writes nothing (its tuple row keeps the sentinel). A
    replay request with slot -1, a slot or destination or tuple row out of range, or a negative step
    leaves the whole pool as it was; the last slot, which index -1 would wrap to, stays untouched.
    The Triton kernels, where they can run (see the module docstring), obey the same rules; on a
    host without them that part is not run."""
    backends = [("reference", torch.device("cpu"))]
    if _kernel_device() is not None:
        backends.append(("kernel", _kernel_device()))

    for backend, device in backends:
        c = _to(_case(), device)
        before = c["ssm"].clone()
        slots = torch.tensor([4, -1, 2], device=device)
        _, u, kt, gt = _verify(c, slots, backend)
        assert torch.equal(c["ssm"], before)
        assert bool((u[1] == SENTINEL).all() and (kt[1] == SENTINEL).all() and (gt[1] == SENTINEL).all())
        assert not bool((u[0] == SENTINEL).any() or (u[2] == SENTINEL).any())

        def replay(slot, row=0, step=T - 1, dest=None):
            def one(value):
                return torch.tensor([value], device=device)
            pool = before.clone()
            vt.replay_verify_tuples(pool, u, kt, gt, one(slot), one(row), one(step),
                                    None if dest is None else one(dest), backend=backend)
            return pool

        pool = before.clone()
        vt.replay_verify_tuples(pool, u, kt, gt, slots, torch.arange(N, device=device),
                                torch.full((N,), T - 1, device=device), backend=backend)
        assert torch.equal(pool[[0, 1, 3, 5]], before[[0, 1, 3, 5]])
        assert not torch.equal(pool[4], before[4]) and not torch.equal(pool[2], before[2])

        for pad in (replay(-1), replay(S), replay(4, step=-1), replay(4, dest=-1),
                    replay(4, dest=S), replay(4, row=-1), replay(4, row=N)):
            assert torch.equal(pad, before)


def test_bf16_state_verify_and_replay_equal_plain_decode_steps():
    """With the served bf16 state (`LinearStateStore.ssm` is in the model dtype), verify and
    replay round the running state to bf16 after every position, as a plain decode step stores
    it. So the verify output at each position equals that of one decode step at a time, and a
    replay of ``0..a`` equals ``a + 1`` decode steps, bit for bit, each step starting from the
    bf16 state the previous one stored. The kernels, where they can run, land within bf16
    rounding of the reference."""
    c = _case()
    c["ssm"] = c["ssm"].to(torch.bfloat16)
    slots, rows = torch.tensor([4, 0, 2]), torch.arange(N)
    before = c["ssm"].clone()
    o, u, kt, gt = _verify(c, slots, "reference")
    assert torch.equal(c["ssm"], before)
    assert u.dtype == kt.dtype == gt.dtype == torch.float32

    # One decode step at a time: fp32 compute from the stored bf16 state, store in bf16.
    h = c["ssm"][slots]
    plain_o, plain_h = [], []
    for t in range(T):
        one = slice(t, t + 1)
        o_t, *_, h_t = vt.reference_recurrence(
            c["q"][:, one], c["k"][:, one], c["v"][:, one], c["g"][:, one], c["beta"][:, one],
            SCALE, h, use_qk_l2norm_in_kernel=True)
        h = h_t.to(torch.bfloat16)
        plain_o.append(o_t[:, 0])
        plain_h.append(h)
    assert torch.equal(o, torch.stack(plain_o, 1).to(o.dtype))

    for a in (0, 1, T - 1):
        pool = c["ssm"].clone()
        vt.replay_verify_tuples(pool, u, kt, gt, slots, rows, torch.full((N,), a), backend="reference")
        assert pool.dtype == torch.bfloat16
        assert torch.equal(pool[slots], plain_h[a])

    device = _kernel_device()
    if device is not None:
        ck = _to(c, device)
        ok, uk, ktk, gtk = _verify(ck, slots, "kernel")
        torch.testing.assert_close(ok.cpu(), o, rtol=1e-2, atol=1e-2)
        pool = ck["ssm"].clone()
        vt.replay_verify_tuples(pool, uk, ktk, gtk, slots.to(device), rows.to(device),
                                torch.full((N,), T - 1, device=device), backend="kernel")
        torch.testing.assert_close(pool[slots.to(device)].cpu().float(), plain_h[T - 1].float(),
                                   rtol=1e-2, atol=1e-2)


def test_fused_flat_step_equals_plain_decode_steps_with_folds_pads_and_a_repeat():
    """The two launches of a fused flat verify step (`flat_verify_conv`, `flat_verify_recurrent`)
    against plain decode, one token a step, with a bf16 state: ragged entries (1 to T rows), a
    rejected draft, pad entries on the trash slot, and a step run twice (``applied != base`` on
    the second run, so nothing is folded twice). The reference is equal to plain decode bit for
    bit (both use the same reference arithmetic). Where the kernels can run, they are compared
    with the reference: the fold decisions and ``applied`` equal, the rest within 2e-2 (bf16)."""
    torch.manual_seed(7)
    H, HV, K, V, KW, T = 1, 2, 4, 4, 4, 4
    key_dim, C = H * K, 2 * H * K + HV * V
    Z, B, A = C, C + HV * V, C + HV * V + HV                       # proj = [qkv | z | b | a]
    W = C + HV * V + 2 * HV
    S, trash = 3, 3
    dt = torch.bfloat16
    weight = torch.randn(C, KW).to(dt)
    A_log, dt_bias, norm_w = torch.randn(HV) * 0.3, torch.randn(HV) * 0.3, 1 + 0.1 * torch.randn(V)
    conv0 = torch.randn(S + 1, C, KW).to(dt)
    ssm0 = (0.3 * torch.randn(S + 1, HV, K, V)).to(dt)
    seq = {s: torch.randn(8, W).to(dt) for s in (0, 1)}             # the true input of each position
    wrong = seq[0][2].clone()
    wrong[:C] += 1                                                  # slot 0's second draft is wrong
    rows1 = torch.stack([seq[0][0], seq[0][1], wrong, seq[1][0], torch.randn(W).to(dt)])
    ents1 = [(0, 0, 3, -1, -2), (1, 3, 1, -1, -2), (trash, 4, 1, -1, -2), (trash, 5, 1, -1, -2),
             (trash, 6, 1, -1, -2)]
    # Step 2: slot 0 accepted 1 draft (positions 0, 1 fold: steps 1), slot 1 one token (steps 0).
    rows2 = torch.stack([seq[0][2], seq[0][3], seq[0][4], seq[0][5], seq[1][1], seq[1][2]])
    ents2 = [(0, 0, 4, 1, -1), (1, 4, 2, 0, -1), (trash, 6, 1, -1, -2), (trash, 7, 1, -1, -2),
             (trash, 8, 1, -1, -2), (trash, 9, 1, -1, -2)]

    def norm(o, z):
        x = o.to(dt).float()
        y = x * (1 / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6)) * norm_w
        return (y * z * torch.sigmoid(z)).reshape(-1).to(dt)

    def plain(s, upto):
        win, h, outs = conv0[s].clone(), ssm0[s].float(), []
        for p in range(upto):
            win = torch.cat([win[:, 1:], seq[s][p, :C, None]], dim=1)
            x = torch.nn.functional.silu((win.float() * weight.float()).sum(-1)).to(dt)
            q, k, v = x[:key_dim], x[key_dim:2 * key_dim], x[2 * key_dim:]
            row = seq[s][p].float()
            o, *_, h = vt.reference_recurrence(
                q.view(1, 1, H, K), k.view(1, 1, H, K), v.view(1, 1, HV, V),
                row[A:A + HV].view(1, 1, HV), row[B:B + HV].view(1, 1, HV), K ** -0.5, h[None],
                use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, A_log=A_log,
                dt_bias=dt_bias, use_beta_sigmoid_in_kernel=True, state_dtype=dt)
            h = h[0]
            outs.append(norm(o[0, 0], row[Z:Z + HV * V].view(HV, V)))
        return win, h.to(dt), torch.stack(outs)

    def run(backend, dev):
        st = dict(conv=conv0.clone().to(dev), ssm=ssm0.clone().to(dev),
                  applied=torch.full((S + 1,), -1, dtype=torch.int32, device=dev),
                  conv_in=torch.zeros(S + 1, T, C, dtype=dt, device=dev),
                  u=torch.zeros(S + 1, T, HV, V, device=dev),
                  k=torch.zeros(S + 1, T, HV, K, device=dev), g=torch.zeros(S + 1, T, HV, device=dev))

        def step(rows, ents):
            rows, n = rows.to(dev), rows.shape[0]
            sl, fi, le, sp, ba = (torch.tensor(c, dtype=torch.int64, device=dev)
                                  for c in zip(*ents))
            fold = torch.full((n,), 7, dtype=torch.int32, device=dev)
            qkv = vt.flat_verify_conv(rows[:, :C], n, st["conv"], st["conv_in"], weight.to(dev),
                                      sl, fi, le, sp, ba, st["applied"], fold, key_dim, dt,
                                      backend=backend)
            out = torch.empty(n, HV * V, dtype=dt, device=dev)
            vt.flat_verify_recurrent(qkv, rows, st["ssm"], st["u"], st["k"], st["g"], sl, fi, le,
                                     ba, fold, st["applied"], A_log.to(dev), dt_bias.to(dev),
                                     norm_w.to(dev), out, n=n, num_k_heads=H, z_offset=Z,
                                     b_offset=B, a_offset=A, scale=K ** -0.5, eps=1e-6,
                                     backend=backend)
            return out.cpu(), fold.cpu()

        res = [step(rows1, ents1)]
        res.append(step(rows2, ents2))
        after = {k: v.clone().cpu() for k, v in st.items()}
        res.append(step(rows2, ents2))                              # the same step again
        return res, after, {k: v.cpu() for k, v in st.items()}

    ref_res, ref_after, ref_end = run("reference", torch.device("cpu"))
    (o1, f1), (o2, f2), (o2b, f2b) = ref_res
    _, _, p0 = plain(0, 6)
    _, _, p1 = plain(1, 3)
    win_a, h_a, _ = plain(0, 2)
    assert f1.tolist() == [-1] * 5
    assert torch.equal(o1[:2], p0[:2]) and torch.equal(o1[3:4], p1[:1])
    assert torch.isfinite(o1[4].float()).all()                     # the pad row
    assert f2.tolist()[:2] == [1, 0] and ref_after["applied"][:2].tolist() == [1, 0]
    assert torch.equal(o2[:4], p0[2:6]) and torch.equal(o2[4:6], p1[1:3])
    assert torch.equal(ref_after["conv"][0], win_a) and torch.equal(ref_after["ssm"][0], h_a)
    assert f2b.tolist()[:2] == [-1, -1] and torch.equal(o2b, o2)   # nothing folded twice
    for key in ("conv", "ssm", "applied"):
        assert torch.equal(ref_end[key], ref_after[key])

    device = _kernel_device()
    if device is None:
        return
    got, _, got_end = run("kernel", device)
    for (go, gf), (ro, rf) in zip(got, ref_res):
        assert torch.equal(gf, rf)
        torch.testing.assert_close(go.float(), ro.float(), rtol=2e-2, atol=2e-2)
    assert torch.equal(got_end["applied"], ref_end["applied"])
    for key in ("conv", "ssm", "u", "k", "g"):
        torch.testing.assert_close(got_end[key].float(), ref_end[key].float(), rtol=2e-2,
                                   atol=2e-2)
