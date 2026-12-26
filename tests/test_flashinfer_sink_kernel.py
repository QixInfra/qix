"""The one-launch attention sink (`tnd.kernels.attention_sink`) against the torch formula.

The kernel runs on a CUDA GPU, or on CPU tensors under ``TRITON_INTERPRET=1`` (`/kernel-preflight`).
Without either, the first test is skipped and the second still checks the torch fallback.
"""
from __future__ import annotations

import os
import unittest

import torch

from tnd.kernels import attention_sink as ak

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_KERNEL_RUNS = ak._HAS_TRITON and (torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1")


class SinkKernelTest(unittest.TestCase):
    @unittest.skipUnless(_KERNEL_RUNS, "needs Triton on a CUDA GPU or TRITON_INTERPRET=1")
    def test_kernel_equals_the_torch_formula_on_strided_views_with_a_null_sink_head(self):
        torch.manual_seed(3)
        rows, heads, dim = 5, 64, 64                     # gpt-oss-120b: 64 query heads, head dim 64
        big = torch.randn(rows, heads + 8, dim).to(torch.bfloat16).to(_DEVICE)
        out = big[:, :heads]                             # row stride (heads + 8) * dim
        # FlashInfer's [rows, heads] base-2 lse, as a view: row stride 2 * heads, unit last stride
        lse = (torch.randn(rows, 2 * heads) * 3.0).to(_DEVICE)[:, :heads]
        sink = torch.linspace(-3.0, 3.0, heads).to(_DEVICE)
        sink[7] = float("-inf")
        self.assertTrue(ak.fused_ok(out, lse, sink))
        before = out.clone()
        got = ak.sink_correct(out, lse, sink)
        want = ak.sink_reference(out, lse, sink)
        self.assertEqual(got.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(out, before))       # the input is left as it is
        torch.testing.assert_close(got.float(), want.float(), rtol=8e-3, atol=1e-5)  # 1 bf16 ulp
        self.assertTrue(torch.equal(got[:, 7], out[:, 7]))                         # -inf sink: no-op
        self.assertEqual(ak.sink_correct(out[:0], lse[:0], sink).shape, (0, heads, dim))

    @unittest.skipUnless(_KERNEL_RUNS, "needs Triton on a CUDA GPU or TRITON_INTERPRET=1")
    def test_masked_heads_and_dims_fp16_and_a_minus_inf_lse_row(self):
        torch.manual_seed(5)
        out = torch.randn(3, 12, 40).to(torch.float16).to(_DEVICE)     # neither a power of two
        lse = torch.randn(3, 12).to(_DEVICE)
        lse[1] = float("-inf")                           # a row that attended nothing: factor 0
        sink = torch.randn(12).to(_DEVICE)
        self.assertTrue(ak.fused_ok(out, lse, sink))
        got = ak.sink_correct(out, lse, sink)
        want = ak.sink_reference(out, lse, sink)
        torch.testing.assert_close(got.float(), want.float(), rtol=2e-3, atol=1e-5)  # 1 fp16 ulp
        self.assertTrue(torch.equal(got[1], torch.zeros_like(got[1])))

    def test_the_fallback_is_the_torch_formula_where_the_kernel_cannot_run(self):
        sink = torch.tensor([-1.0, 0.0, 2.0, float("-inf")]).to(_DEVICE)
        lse = torch.randn(3, 4).to(_DEVICE)
        strided = torch.randn(3, 16, 4).to(torch.bfloat16).to(_DEVICE).transpose(1, 2)   # [3, 4, 16]
        self.assertEqual(strided.stride(2), 4)
        wide = torch.randn(3, 4, 2048).to(torch.bfloat16).to(_DEVICE)                     # 4 x 2048 tile
        for out, why in ((strided, "head dim not unit-stride"), (wide, "tile past _MAX_TILE")):
            self.assertFalse(ak.fused_ok(out, lse, sink), why)
            got = ak.sink_correct(out, lse, sink)
            factor = torch.reciprocal(1.0 + torch.exp2(sink * ak._LOG2E - lse))
            self.assertTrue(torch.equal(got, (out.float() * factor.unsqueeze(-1)).to(out.dtype)), why)
        self.assertFalse(ak.fused_ok(strided.contiguous(), lse[:, :3], sink))   # lse heads disagree

if __name__ == "__main__":
    unittest.main()
