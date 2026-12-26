"""The Hopper grouped expert GEMM (step G2a): the parts a CPU can check.

* the one-time load transform the kernel needs: N and K padded to 128 and the E8M0 scale bytes
  moved into the vendored collective's 64 x 128 fold blocks (2026-11-20: unpadded, on an H100,
  the collective refused every gpt-oss shape), and that the torch oracle it is checked against
  matches a hand-built dequant;
* that the kernel is one source with the weight type as a template parameter, built in the
  sm_90a directory scope, and that its op exists only behind the Hopper gate;
* that the K tile covers whole 32-value scale groups and is at least 64 deep. Those two rules
  together are what CUTLASS's own collective could not satisfy (preflight 2026-11-15), and they
  are why the TensorRT-LLM collective is vendored.

The kernel itself runs in tests/test_moe_gemm_sm90_gpu.py on an H100 / H200.
"""

import re
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from tnd.kernels import moe_gemm  # noqa: E402


def _code(path: str) -> str:
    """Source without // comments, so a comment cannot satisfy a check."""
    return "\n".join(l.split("//", 1)[0] for l in (REPO / path).read_text(encoding="utf-8").splitlines())


def test_load_transform_keeps_the_weights_extents_and_folds_the_scale_bytes(monkeypatch):
    """gpt-oss's 2880 is stored as 2880: only the scales pad to the kernel's 2944. The weights
    padded to 2944 (the layout before 2026-12-24, 1.69 GiB more for gpt-oss-120b) are the same
    bytes plus zero edges, which is what TMA reads past the stored extents."""
    monkeypatch.delenv("TND_MOE_SM90_DECODE_VARIANT", raising=False)
    monkeypatch.delenv("TND_MOE_SM90_WEIGHT_LAYOUT", raising=False)
    E, N, K = 2, 2880, 2880
    w = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8)
    s = torch.randint(0, moe_gemm.SM90_SCALE_MAX + 1, (E, N, K // 32), dtype=torch.uint8)
    wp, folded = moe_gemm.prepare_mxfp4_for_sm90(w, s)
    assert wp.shape == (E, N, K // 2) and folded.shape == (E, 2944 // 64, 2944 // 128, 256)
    assert moe_gemm.sm90_stored_shape(N, K) == (2880, 2880, 2944, 2944)
    assert moe_gemm.sm90_stored_shape(5760, K) == (5760, 2880, 5760, 2944)
    assert moe_gemm.sm90_stored_shape(100, 96) == (112, 128, 128, 128)   # whole 16 x 64 word blocks
    assert (moe_gemm.sm90_pad_bytes(5760, K), moe_gemm.sm90_pad_bytes(N, K)) == (11520, 11648)
    assert wp.is_contiguous() and folded.is_contiguous() and folded.dtype == torch.uint8
    assert torch.equal(moe_gemm.deinterleave_mxfp4_for_sm90(wp), w)     # kernel word order
    monkeypatch.setenv("TND_MOE_SM90_WEIGHT_LAYOUT", "tile")            # the A/B arm: padded weights
    tile_w, tile_s = moe_gemm.prepare_mxfp4_for_sm90(w, s)
    assert tile_w.shape == (E, 2944, 2944 // 2) and torch.equal(tile_s, folded)
    assert torch.equal(tile_w[:, :N, :K // 2], wp)                      # the same bytes ...
    assert not tile_w[:, N:].any() and not tile_w[:, :, K // 2:].any()  # ... plus zero edges
    assert moe_gemm.sm90_pad_bytes(5760, K) + moe_gemm.sm90_pad_bytes(N, K) == 195840 + 198016
    with pytest.raises(ValueError, match="stored, tile"):
        moe_gemm.sm90_weight_layout("padded")
    monkeypatch.delenv("TND_MOE_SM90_WEIGHT_LAYOUT")
    unfolded = moe_gemm.unfold_mxfp4_scales_for_sm90(folded)
    assert torch.equal(unfolded[:, :N, :K // 32], s)                   # bytes moved, not converted
    assert (unfolded[:, N:] == moe_gemm.SCALE_ONE).all()
    # One byte by hand, from the collective's SmemLayoutWeightScaleExpanded: in fold block
    # (m64, k128), byte fm*16 + ms*4 + g holds weight row 64*m64 + 16*ms + fm, group 4*k128 + g.
    e, m64, k128, fm, ms, g = 1, 3, 5, 7, 2, 1
    assert folded[e, m64, k128, fm * 16 + ms * 4 + g] == s[e, 64 * m64 + 16 * ms + fm, 4 * k128 + g]
    # Boundary: byte 0 is MX's zero block and stays 0.
    _, z = moe_gemm.prepare_mxfp4_for_sm90(torch.zeros(1, 128, 64, dtype=torch.uint8),
                                           torch.zeros(1, 128, 4, dtype=torch.uint8))
    assert not z.any()
    with pytest.raises(ValueError):
        moe_gemm.prepare_mxfp4_for_sm90(w, s.to(torch.int16))


def test_the_oracle_matches_a_hand_built_dequant_per_expert():
    """Rows of an expert with no rows stay zero; each expert uses its own weights and scales."""
    torch.manual_seed(0)
    E, N, K = 3, 16, 64
    w = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8)
    s = torch.randint(120, 130, (E, N, K // 32), dtype=torch.uint8)
    x = torch.randn(5, K, dtype=torch.bfloat16)
    offsets = torch.tensor([0, 2, 2, 5])  # expert 1 gets no rows
    got = moe_gemm.reference_grouped_mxfp4(x, w, s, offsets)

    table = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
    def dense(e):
        lo, hi = (w[e] & 0xF).long(), (w[e] >> 4).long()
        vals = torch.stack([table[lo], table[hi]], dim=-1).reshape(N, K)  # low nibble first
        return vals * torch.exp2(s[e].float() - 127).repeat_interleave(32, dim=1)
    want = torch.cat([x[0:2].float() @ dense(0).T, x[2:5].float() @ dense(2).T]).to(torch.bfloat16)
    assert torch.equal(got, want)


def _kernel_convert_word(word: torch.Tensor) -> list[torch.Tensor]:
    """`psx_cvt_triton_fp4x8_to_bf16x8_interleaved` (mixed_input_utils.hpp:59-101) on uint32 words
    held in int64: the same masks, shifts and lop3s, bf16 bits times 2^126. Returns the 8 outputs
    in register order: field A of the low lane, A of the high lane, then B, C, D the same way."""
    m32 = 0xFFFFFFFF
    first = word & 0x81C081C0
    second = (word << 3) & m32 & 0x81C081C0
    third = (word << 6) & m32 & 0x81C081C0
    fourth_e = ((word >> 3) & 0x01800180) | ((word << 1) & m32 & 0x80008000)   # (a & b) | c
    fourth = ((word >> 7) & 0x00400040) | fourth_e
    out = []
    for f in (first, second, third, fourth):
        for lane in (f & 0xFFFF, f >> 16):
            out.append((lane << 16).to(torch.int32).view(torch.float32) * 2.0 ** 126)
    return out


def emulate_w4a16(x, packed, scales, offsets, out_features):
    """The sm_90 kernel's arithmetic on a CPU, read from the vendored collective, not the oracle.

    Weight: thread (t0 = lane % 4, t1 = lane / 4) of a warp's 16-row slice reads, for k-block
    `4c + r`, the 32-bit word at row `t1 + 8*(r%2)`, bytes `32c + 16*(r//2) + 4*t0` (ldmatrix of
    the 4-bit tile as bf16, then `tCrA_load_4b_layout`), and output v of the converter is MMA
    A-fragment value v: row `t1 + 8*v1`, column `16*(4c + r) + 2*t0 + v0 + 8*v2`
    (`ALayout_64x16`). Scale: fold block `m64 * (K/128) + k128`, byte `(n%16)*16 + (n%64)/16*4 + g`
    (the load loop and `SmemLayoutWeightScaleExpanded`), value `bits(byte << 23)`. The kernel
    walks whole tiles over the scales' N and K. x is zero-filled past its width and the weights
    past their stored rows and K (TMA: `prepare_groups` gives each descriptor the stored
    extents). Accumulation is fp32, output bf16.
    """
    E, w_rows, half_k = packed.shape
    n_pad, k_pad = scales.shape[1] * 64, scales.shape[2] * 128
    packed = torch.nn.functional.pad(packed, (0, k_pad // 2 - half_k, 0, n_pad - w_rows))
    xp = torch.nn.functional.pad(x, (0, k_pad - x.shape[1])).float()
    n = torch.arange(n_pad).unsqueeze(1)
    k = torch.arange(k_pad).unsqueeze(0)
    s_off = ((n // 64) * (k_pad // 128) + k // 128) * 256 + (n % 16) * 16 + (n % 64) // 16 * 4 \
        + (k % 128) // 32
    out = torch.zeros(x.shape[0], n_pad)
    offs = offsets.tolist()
    for e in range(E):
        lo, hi = offs[e], offs[e + 1]
        if hi <= lo:
            continue
        p = packed[e].reshape(n_pad // 16, 16, k_pad // 64, 32).to(torch.int64)
        w = torch.empty(n_pad // 16, 16, k_pad // 64, 64)
        for t1 in range(8):
            for r in range(4):
                row = t1 + 8 * (r % 2)
                for t0 in range(4):
                    b = 16 * (r // 2) + 4 * t0
                    word = p[:, row, :, b] | (p[:, row, :, b + 1] << 8) | \
                        (p[:, row, :, b + 2] << 16) | (p[:, row, :, b + 3] << 24)
                    for v, val in enumerate(_kernel_convert_word(word)):
                        w[:, t1 + 8 * ((v >> 1) & 1), :, 16 * r + 2 * t0 + (v & 1) + 8 * (v >> 2)] = val
        scale = (scales[e].reshape(-1).to(torch.int64)[s_off] << 23).to(torch.int32).view(torch.float32)
        out[lo:hi] = xp[lo:hi] @ (w.reshape(n_pad, k_pad) * scale).T
    return out[:, :out_features].to(torch.bfloat16)


@pytest.mark.parametrize("interleaved_gate_up,n,k,rows", [
    (True, 5760, 2880, [0, 1, 6]),       # gate_up: the kernel's K is 2944; an empty and a 1-row expert
    (False, 2880, 2880, [2, 0, 1, 3]),   # down: the kernel's N and K are both 2944
])
def test_the_stored_stack_decodes_through_the_kernel_to_the_oracle(interleaved_gate_up, n, k, rows):
    """gpt-oss-120b on an H100 (a benchmark run on 2026-11-21) answered every probe with one repeated
    token: the stored bytes were the checkpoint's plain nibbles, which the kernel's word decoder
    reads as weights uncorrelated with the checkpoint (cosine -0.0006 against the oracle here)."""
    from tnd.models.gpt_oss import load_expert_stack

    gen = torch.Generator().manual_seed(5)
    E = len(rows)
    blocks = torch.randint(0, 256, (E, n, k // 32, 16), dtype=torch.uint8, generator=gen)
    scales = torch.randint(118, 128, (E, n, k // 32), dtype=torch.uint8, generator=gen)
    bias = torch.zeros(E, n)
    packed, folded, _ = load_expert_stack(blocks, scales, bias, interleaved_gate_up=interleaved_gate_up)
    x = torch.randn(sum(rows), k, dtype=torch.bfloat16, generator=gen)
    offsets = torch.tensor([0] + torch.tensor(rows).cumsum(0).tolist())
    flat = blocks.reshape(E, n, k // 2)
    if interleaved_gate_up:          # the oracle reads the de-interleaved rows the stack holds
        order = torch.cat([torch.arange(0, n, 2), torch.arange(1, n, 2)])
        flat, scales = flat[:, order], scales[:, order]
    want = moe_gemm.reference_grouped_mxfp4(x, flat, scales, offsets).float()
    got = emulate_w4a16(x, packed, folded, offsets, n).float()
    cos = torch.nn.functional.cosine_similarity(got.flatten(), want.flatten(), dim=0).item()
    assert cos > 0.9999, cos
    torch.testing.assert_close(got, want, rtol=1e-2, atol=1e-2 * want.abs().max().item())


def test_one_source_templated_on_the_weight_type_in_the_sm90_scope():
    header = _code("csrc/quant/moe/moe_grouped_gemm.cuh")
    assert header.count("struct MoeGroupedGemm") == 1
    assert "cutlass::arch::Sm90" not in header and "float_e2m1_t" not in header  # chosen by the TU
    tu = _code("csrc/quant/moe/moe_gemm_sm90.cu")
    assert '#include "csrc/quant/moe/moe_grouped_gemm.cuh"' in tu
    assert "cutlass::arch::Sm90," in tu and "cutlass::float_e2m1_t," in tu
    assert "CollectiveBuilder" not in tu  # the TU carries no kernel body of its own
    # The K tile: a multiple of the 32-value scale group, and at least 64 deep.
    tile = re.search(r"Sm90MoeTile = cute::Shape<cute::_(\d+), cute::_(\d+), cute::_(\d+)>", tu)
    assert tile, "the TU must name its tile"
    tile_k = int(tile.group(3))
    assert tile_k % 32 == 0 and tile_k >= 64, tile_k
    cmake = _code("csrc/quant/sm90/CMakeLists.txt")
    assert "_tnd_sm90_tu(tnd_moe_gemm_sm90_obj ../moe/moe_gemm_sm90.cu)" in cmake
    bindings = _code("csrc/torch_bindings.cpp")
    gate = bindings.index("moe_grouped_gemm_w4a16_sm90_torch(torch::Tensor x")
    assert bindings.rfind("#ifdef TND_ENABLE_FP8_SM90", 0, gate) > bindings.rfind("#endif", 0, gate)


def test_the_vendored_collective_is_recorded_and_unmodified_apache_2():
    """A vendored kernel that names no source commit cannot be refreshed or audited."""
    readme = (REPO / "csrc" / "quant" / "moe" / "trtllm" / "README.md").read_text(encoding="utf-8")
    assert "0132cbc015787b0fcb04f2357ee31d405dc2b9c5" in readme, "the source commit must be recorded"
    headers = sorted((REPO / "csrc" / "quant" / "moe" / "trtllm").rglob("*.hpp")) + \
        sorted((REPO / "csrc" / "quant" / "moe" / "trtllm").rglob("*.inl"))
    assert len(headers) == 6, [h.name for h in headers]
    for h in headers:
        head = h.read_text(encoding="utf-8")[:900]
        assert "Apache License" in head and "NVIDIA CORPORATION" in head, h.name
        assert "TND" not in head, f"{h.name}: vendored files are kept verbatim"
    # The header builds the vendored collective, not CUTLASS's own.
    header = _code("csrc/quant/moe/moe_grouped_gemm.cuh")
    assert "CollectiveBuilderMixedInput<" in header
    assert "MixedInputScaleMode::kPostMma" in header


def test_the_token_tile_follows_rows_per_expert_and_mirrors_the_kernel():
    """Small steps run the 16-token kernel, prompt steps the 64- or the 128-token one.

    The Python mirror must name the tiles the TU instantiates and state the TU's comparisons, or a
    benchmark sized around a switch measures the wrong kernel. The scratch function and the launch
    must name the same kernel per tile, and both prompt kernels fold the scale before the MMA."""
    tu = _code("csrc/quant/moe/moe_gemm_sm90.cu")
    want = {"Sm90MoeTile": moe_gemm.SM90_DECODE_TOKEN_TILE,
            "Sm90MoePrefillTile": moe_gemm.SM90_PREFILL_TOKEN_TILE,
            "Sm90MoePrefill128Tile": moe_gemm.SM90_WIDE_PREFILL_TOKEN_TILE}
    for name, tokens in want.items():
        # Same weight-row and K tile: one scale fold layout and one N padding serve every kernel.
        assert f"using {name} = cute::Shape<cute::_128, cute::_{tokens}, cute::_128>" in tu, name
    assert "if (rows <= static_cast<int64_t>(kDecodeTokenTile) * num_experts)" in tu
    assert "if (rows < static_cast<int64_t>(kPrefillTokenTile) * num_experts)" in tu

    scratch = _function_body(tu, "size_t moe_w4a16_mxfp4_sm90_scratch_bytes(")
    launch = _function_body(tu, "void launch_moe_w4a16_mxfp4_sm90(")
    # The tile name comes last: the secret scan reads `...Token...", "<name>"` as a credential.
    for alias, shape, tile in (("MoeW4A16Sm90Prefill", "Sm90MoePrefillTile", "kPrefillTokenTile"),
                               ("MoeW4A16Sm90Prefill128", "Sm90MoePrefill128Tile",
                                "kWidePrefillTokenTile")):
        assert re.search(rf"token_tile == {tile}\) \{{\s*return moe_gemm::scratch_bytes<{alias}>", scratch)
        assert re.search(rf"token_tile == {tile}\) \{{\s*moe_gemm::run<{alias}>", launch)
        assert re.search(rf"using {alias} = moe_gemm::MoeGroupedGemm<[^;]*{shape},[^;]*true>;", tu)
    # The loader's limit is the kernel's: 2^(s - 1 - shift) must stay a finite bf16.
    shift = int(re.search(r"kFoldShift = (\d+);", _code("csrc/quant/moe/moe_prescale_mainloop.cuh")).group(1))
    assert moe_gemm.SM90_SCALE_MAX == 128 + shift
    w, s = torch.zeros(1, 16, 32, dtype=torch.uint8), torch.full((1, 16, 2), 161, dtype=torch.uint8)
    with pytest.raises(ValueError, match="scale byte 161"):
        moe_gemm.prepare_mxfp4_for_sm90(w, s)

    tile = moe_gemm.sm90_token_tile
    # gpt-oss-120b: 128 experts, top-4 -> 16 rows per expert at 512 tokens, 64 at 2,048.
    assert [tile(t, 128, 4) for t in (0, 1, 256, 512)] == [16] * 4
    assert [tile(t, 128, 4) for t in (513, 1024, 2047)] == [64] * 3
    assert [tile(t, 128, 4) for t in (2048, 4096, 8192)] == [128] * 3
    # gpt-oss-20b: 32 experts, top-4.
    assert [tile(t, 32, 4) for t in (128, 129, 511, 512)] == [16, 64, 64, 128]
    # The op's own view (top_k = 1, rows already expanded): the GPU suite's 19-row and 4,096-row
    # cases over 8 experts run the 16- and the 128-token kernel.
    assert (tile(19, 8), tile(4096, 8)) == (16, 128)


def _function_body(source: str, signature: str) -> str:
    """The text of one top-level C++ function: from its signature to the first closing brace
    at column 0."""
    start = source.index(signature)
    return source[start:source.index("\n}\n", start)]


def test_every_decode_variant_is_instantiated_and_dispatched_by_scratch_and_run():
    """`TND_MOE_SM90_DECODE_VARIANT` picks a decode kernel for an A/B.

    The scratch the op allocates must fit the kernel that runs, so the scratch function and the
    launch map each variant to the same kernel, and every variant name the variable accepts has
    a kernel. Unset runs the 128 x 16 Pingpong kernel, the fastest measured on 1x H100 (2026-12-24)."""
    tu = _code("csrc/quant/moe/moe_gemm_sm90.cu")
    # The names the C++ accepts, in the order it lists them, and the mirror's.
    table = re.search(r"kDecodeVariants\[\] = \{(.*?)\};", tu, re.S)
    assert table, "the TU must list its decode variants"
    names = dict(re.findall(r'\{"(\w+)", DecodeVariant::(\w+)\}', table.group(1)))
    assert list(names) == list(moe_gemm.SM90_DECODE_VARIANTS), names
    assert names[moe_gemm.SM90_DEFAULT_DECODE_VARIANT] == "k128Pingpong"
    assert "return DecodeVariant::k128Pingpong;" in _function_body(tu, "DecodeVariant decode_variant()")

    scratch = _function_body(tu, "size_t moe_w4a16_mxfp4_sm90_scratch_bytes(")
    launch = _function_body(tu, "void launch_moe_w4a16_mxfp4_sm90(")
    by_scratch = dict(re.findall(r"case DecodeVariant::(\w+):\s*return moe_gemm::scratch_bytes<(\w+)>",
                                 scratch))
    by_launch = dict(re.findall(r"case DecodeVariant::(\w+):\s*moe_gemm::run<(\w+)>", launch))
    assert set(by_scratch) == set(by_launch) == set(names.values()), (by_scratch, by_launch)
    assert by_scratch == by_launch, "scratch and launch must name the same kernel per variant"
    assert by_scratch["k128Coop"] == "MoeW4A16Sm90"   # unset: today's kernel, unchanged

    shape = r"cute::Shape<cute::_(\d+), cute::_(\d+), cute::_(\d+)>"
    tiles = dict((m.group(1), m.groups()[1:]) for m in re.finditer(r"using (\w+) = " + shape, tu))
    for name, enum in names.items():
        alias = by_scratch[enum]
        inst = re.search(r"using " + alias + r" = moe_gemm::MoeGroupedGemm<\s*cutlass::arch::Sm90,"
                         r"\s*cutlass::float_e2m1_t,\s*(\w+),\s*Sm90MoeCluster,"
                         r"\s*cutlass::gemm::(\w+),\s*cutlass::epilogue::(\w+)>;", tu)
        assert inst, f"{name}: no instantiation of {alias}"
        rows, tokens, k = tiles[inst.group(1)]
        want_rows, schedule = moe_gemm.SM90_DECODE_VARIANTS[name]
        assert (int(rows), int(tokens), int(k)) == (want_rows, moe_gemm.SM90_DECODE_TOKEN_TILE, 128)
        # The kernel and the epilogue schedule must be the same kind.
        kind = {"cooperative": "Cooperative", "pingpong": "Pingpong"}[schedule]
        assert inst.group(2) == f"KernelPtrArrayTmaWarpSpecialized{kind}", (name, inst.group(2))
        assert inst.group(3) == f"PtrArrayTmaWarpSpecialized{kind}", (name, inst.group(3))

    # The mirror's selector: unset and empty give the default; a bad name is refused.
    assert moe_gemm.sm90_decode_variant("") == "128pingpong"
    assert moe_gemm.sm90_decode_variant("128coop") == "128coop"
    with pytest.raises(ValueError, match="128coop, 256coop, 128pingpong"):
        moe_gemm.sm90_decode_variant("256")


def test_the_scales_are_padded_for_the_decode_variant_in_force(monkeypatch):
    """`run()` refuses an N that is not a multiple of the tile's weight rows. The kernel's N is
    the scales': the loader pads them for the variant and stores the weights the same either way."""
    w = torch.randint(0, 256, (1, 160, 64), dtype=torch.uint8)
    s = torch.randint(100, 140, (1, 160, 4), dtype=torch.uint8)
    monkeypatch.delenv("TND_MOE_SM90_DECODE_VARIANT", raising=False)
    monkeypatch.delenv("TND_MOE_SM90_WEIGHT_LAYOUT", raising=False)
    base_w, base_s = moe_gemm.prepare_mxfp4_for_sm90(w, s)
    assert [moe_gemm.pad_rows(n) for n in (5760, 2880)] == [5760, 2944]
    assert base_w.shape[1] == 160 and base_s.shape[1] * 64 == moe_gemm.pad128(160) == 256
    for name, (rows, _) in moe_gemm.SM90_DECODE_VARIANTS.items():
        monkeypatch.setenv("TND_MOE_SM90_DECODE_VARIANT", name)
        assert all(moe_gemm.pad_rows(n) % rows == 0 for n in (5760, 2880, 160))
    monkeypatch.setenv("TND_MOE_SM90_DECODE_VARIANT", "256coop")
    assert [moe_gemm.pad_rows(n) for n in (5760, 2880)] == [5888, 3072]
    assert moe_gemm.sm90_stored_shape(2880, 2880) == (2880, 2880, 3072, 2944)
    small_w, small_s = moe_gemm.prepare_mxfp4_for_sm90(w[:, :100], s[:, :100])
    assert small_w.shape[1] == 112 and small_s.shape[1] == 4    # 100 rows end inside a word block
    wide_w, wide_s = moe_gemm.prepare_mxfp4_for_sm90(w, s)
    assert torch.equal(wide_w, base_w) and torch.equal(wide_s, base_s)
