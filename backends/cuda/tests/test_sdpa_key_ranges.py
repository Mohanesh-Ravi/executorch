# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from executorch.backends.cuda.triton.kernels.sdpa_key_ranges import (
    _check_head_offsets,
    _sdpa_key_ranges_kernel,
    _tiles,
    sdpa_key_ranges,
)
from torch._subclasses.fake_tensor import FakeTensorMode


def _windows(lengths, device="cuda"):
    """Key ranges and the equivalent dense mask of block-diagonal windows."""
    ranges = []
    start = 0
    for length in lengths:
        ranges += [(start, start + length)] * length
        start += length
    ranges = torch.tensor(ranges, dtype=torch.int32, device=device).view(-1, 2)
    keys = torch.arange(start, device=device)
    mask = (keys >= ranges[:, :1]) & (keys < ranges[:, 1:])
    return ranges, mask


def _ranges_mask(ranges, length):
    """The dense mask of ``ranges`` clipped to ``[0, length)``."""
    keys = torch.arange(length, device=ranges.device)
    return (keys >= ranges[:, :1]) & (keys < ranges[:, 1:])


def _reference(q, k, v, mask, scale):
    groups = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(groups, dim=1)
    v = v.repeat_interleave(groups, dim=1)
    return F.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), attn_mask=mask, scale=scale
    )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class SdpaKeyRangesTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def _qkv(self, length, heads=4, kv_heads=None, dim=96, dtype=torch.bfloat16):
        kv_heads = kv_heads or heads

        def make(h):
            return torch.randn(1, h, length, dim, device="cuda", dtype=dtype)

        return make(heads), make(kv_heads), make(kv_heads)

    def _check(self, q, k, v, ranges, mask, atol=2e-2):
        scale = q.shape[-1] ** -0.5
        out = sdpa_key_ranges(q, k, v, ranges, scale)
        self.assertEqual(out.shape, q.shape)
        self.assertEqual(out.dtype, q.dtype)
        torch.testing.assert_close(
            out.float(), _reference(q, k, v, mask, scale), atol=atol, rtol=0
        )
        return out

    def test_block_diagonal_windows(self):
        for lengths in (
            [1],
            [4],
            [5, 3],
            [1024, 1024, 64, 1024, 32],
            [17, 200, 1, 129, 64],
            # Two images' windows back to back.
            [1024, 512, 960, 1024, 96, 4],
        ):
            with self.subTest(lengths=lengths):
                ranges, mask = _windows(lengths)
                self._check(*self._qkv(sum(lengths)), ranges, mask)

    def test_head_dims_and_grouped_heads(self):
        ranges, mask = _windows([300, 77, 150])
        for dim, heads, kv_heads in (
            (8, 2, 2),
            (64, 4, 4),
            (80, 4, 2),
            (128, 8, 1),
            (256, 2, 2),
        ):
            with self.subTest(dim=dim, heads=heads, kv_heads=kv_heads):
                self._check(
                    *self._qkv(527, heads=heads, kv_heads=kv_heads, dim=dim),
                    ranges,
                    mask,
                )

    def test_float16(self):
        ranges, mask = _windows([100, 28])
        self._check(*self._qkv(128, dtype=torch.float16), ranges, mask, atol=5e-3)

    def test_without_ranges_every_row_sees_every_key(self):
        q, k, v = self._qkv(1100)
        out = self._check(q, k, v, None, None)
        full = torch.tensor([[0, 1100]], dtype=torch.int32, device="cuda")
        self.assertTrue(
            torch.equal(
                out,
                sdpa_key_ranges(q, k, v, full.expand(1100, 2).contiguous(), 96**-0.5),
            )
        )

    def test_overlapping_and_empty_ranges(self):
        length = 300
        lo = torch.randint(0, length, (length,), device="cuda")
        hi = lo + torch.randint(0, 200, (length,), device="cuda")
        hi[::7] = lo[::7]
        ranges = torch.stack([lo, hi], dim=1).to(torch.int32)
        keys = torch.arange(length, device="cuda")
        mask = (keys >= lo[:, None]) & (keys < hi[:, None])
        q, k, v = self._qkv(length)
        out = sdpa_key_ranges(q, k, v, ranges, 96**-0.5)
        empty = ~mask.any(dim=1)
        self.assertTrue(empty.any())
        self.assertTrue(
            torch.equal(out[:, :, empty], torch.zeros_like(out[:, :, empty]))
        )
        torch.testing.assert_close(
            out[:, :, ~empty].float(),
            _reference(q, k, v, mask, 96**-0.5)[:, :, ~empty],
            atol=2e-2,
            rtol=0,
        )

    def _check_rows(self, q, k, v, ranges, values_seen=None):
        """Rows that see keys match the dense reference over ``values_seen``
        (default ``v``); rows that see none are zeros."""
        scale = q.shape[-1] ** -0.5
        out = sdpa_key_ranges(q, k, v, ranges, scale)
        mask = _ranges_mask(ranges, k.shape[2])
        empty = ~mask.any(dim=1)
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(
            torch.equal(out[:, :, empty], torch.zeros_like(out[:, :, empty]))
        )
        expected = _reference(
            q, k, v if values_seen is None else values_seen, mask, scale
        )
        torch.testing.assert_close(
            out[:, :, ~empty].float(), expected[:, :, ~empty], atol=2e-2, rtol=0
        )
        return empty

    def test_skips_key_tiles_outside_the_ranges(self):
        # Each 128-row query tile sees one 128-key tile; the values between
        # them are NaN, which reach the output if a tile visits them. Empty
        # rows in the second tile, its first row among them, must not widen
        # its key span either.
        q, _, _ = self._qkv(256)
        _, k, v = self._qkv(512)
        lo = torch.where(torch.arange(256, device="cuda") < 128, 0, 384)
        ranges = torch.stack([lo, lo + 128], dim=1).to(torch.int32)
        ranges[128] = torch.tensor([0, 0])
        ranges[130] = torch.tensor([0, 0])
        ranges[131] = torch.tensor([600, 700])
        ranges[132] = torch.tensor([50, 20])
        seen = v.clone()
        v[:, :, 128:384] = float("nan")
        seen[:, :, 128:384] = 0
        empty = self._check_rows(q, k, v, ranges, values_seen=seen)
        self.assertEqual(empty.nonzero().flatten().tolist(), [128, 130, 131, 132])

    def test_clips_ranges(self):
        ranges = torch.tensor(
            [
                [-5, 64],
                [-100, -1],
                [500, 9999],
                [512, 600],
                [600, 700],
                [50, 20],
                [7, 7],
                [0, 512],
            ],
            dtype=torch.int32,
            device="cuda",
        ).repeat(32, 1)
        q, _, _ = self._qkv(256)
        _, k, v = self._qkv(512)
        empty = self._check_rows(q, k, v, ranges)
        self.assertEqual(
            empty[:8].tolist(), [False, True, False, True, True, True, True, False]
        )

    def test_batches_strides_and_longer_keys(self):
        # Two batches in the [B, L, H, D] layout attention projections produce,
        # with more keys than queries.
        q, k, v = (
            torch.randn(
                2, length, 4, 80, device="cuda", dtype=torch.bfloat16
            ).transpose(1, 2)
            for length in (300, 500, 500)
        )
        lo = torch.randint(0, 400, (300,), device="cuda")
        ranges = torch.stack([lo, lo + 100], dim=1).to(torch.int32)
        keys = torch.arange(500, device="cuda")
        self._check(q, k, v, ranges, (keys >= lo[:, None]) & (keys < lo[:, None] + 100))
        self._check(q, k, v, None, None)

    def test_rejects_bad_ranges(self):
        q, k, v = self._qkv(16)
        ranges, _ = _windows([16])
        for bad in (
            ranges.long(),
            ranges[:8],
            ranges.t().contiguous().t(),
            ranges.cpu(),
        ):
            with self.assertRaises(ValueError):
                sdpa_key_ranges(q, k, v, bad, 1.0)

    def test_rejects_bad_query_key_value(self):
        q, k, v = self._qkv(16)
        with self.assertRaises(ValueError):
            sdpa_key_ranges(q.cpu(), k.cpu(), v.cpu(), None, 1.0)
        # The fake implementation checks the rest: export traces on host
        # tensors.
        for args in (
            (q, k, v.half()),
            (q, k.half(), v),
            (q.float(), k.float(), v.float()),
            (q, k, v.cpu()),
            (q, k[0], v[0]),
            (q, k[..., :8], v),
            (q, k[:, :0], v[:, :0]),
            (q[:, :1].expand(1, 65536, -1, -1), k, v),
        ):
            for fake in (False, True):
                with self.subTest(fake=fake, args=[(t.dtype, t.shape) for t in args]):
                    with self.assertRaises(ValueError):
                        if fake:
                            with FakeTensorMode(allow_non_fake_inputs=True) as mode:
                                torch.ops.triton.sdpa_key_ranges(
                                    *(mode.from_tensor(t) for t in args), None, 1.0
                                )
                        else:
                            sdpa_key_ranges(*args, None, 1.0)

    @unittest.skipUnless(torch.cuda.device_count() > 1, "two GPUs required")
    def test_rejects_tensors_on_two_devices(self):
        q, k, v = self._qkv(16)
        with self.assertRaises(ValueError):
            sdpa_key_ranges(q, k, v.to("cuda:1"), None, 1.0)

    def test_rejects_heads_past_32_bit_offsets(self):
        def rows(length):
            return torch.empty_strided(
                (1, 1, length, 128), (0, 0, 2**14, 1), device="meta"
            )

        _check_head_offsets(rows(2**17 - 1))
        with self.assertRaises(ValueError):
            _check_head_offsets(rows(2**17))


class _WindowAttention(torch.nn.Module):
    """Attention over windows of ``window`` tokens, with the ranges built in
    the graph from the sequence length."""

    def __init__(self, heads, dim, window):
        super().__init__()
        self.heads, self.dim, self.window = heads, dim, window

    def forward(self, x):
        # x: Float[L, 3 * heads * dim]
        length = x.shape[0]
        q, k, v = (
            t.view(1, length, self.heads, self.dim).transpose(1, 2)
            for t in x.to(torch.bfloat16).chunk(3, dim=1)
        )
        lo = torch.arange(length, device=x.device) // self.window * self.window
        hi = torch.clamp(lo + self.window, max=length)
        ranges = torch.stack([lo, hi], dim=1).to(torch.int32)
        out = torch.ops.triton.sdpa_key_ranges(q, k, v, ranges, self.dim**-0.5)
        return out.transpose(1, 2).reshape(length, -1).float()


def _execute(program, inputs):
    """Runs forward of a lowered program once per input, as an app would."""
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "model.pte")
        with open(path, "wb") as f:
            program.write_to_file(f)
        program.write_tensor_data_to_file(directory)
        runner = os.environ.get("RUN_CUDA_PROGRAM")
        if runner:
            # Buck runs CUDA's AOTI shims separately from LibTorch's symbols.
            first, second = inputs
            np.save(os.path.join(directory, "input.npy"), first.numpy())
            np.save(os.path.join(directory, "input2.npy"), second.numpy())
            subprocess.run([runner, directory], check=True)
            return [
                torch.from_numpy(np.load(os.path.join(directory, name)))
                for name in ("output.npy", "output2.npy")
            ]

        from executorch.runtime import Runtime

        (data,) = [
            os.path.join(directory, name)
            for name in os.listdir(directory)
            if name.endswith(".ptd")
        ]
        method = Runtime.get().load_program(path, data_path=data).load_method("forward")
        return [method.execute([x])[0] for x in inputs]


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
@unittest.skipIf(
    torch.version.hip is not None,
    "loads through the Python runtime, which the ROCm build does not include",
)
class SdpaKeyRangesExportTest(unittest.TestCase):
    def test_lowers_with_a_dynamic_sequence_length(self):
        from executorch.backends.cuda.cuda_backend import CudaBackend
        from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
        from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
        from torch.export import Dim, export

        torch.manual_seed(0)
        module = _WindowAttention(heads=2, dim=64, window=96).eval()
        length = Dim("length", min=1, max=1024)
        # Traced on the host, as models are, before lowering moves it to the GPU.
        with torch.no_grad():
            exported = export(
                module,
                (torch.randn(300, 384),),
                dynamic_shapes=({0: length},),
                strict=True,
            )
        program = to_edge_transform_and_lower(
            exported,
            partitioner=[
                CudaPartitioner(
                    [CudaBackend.generate_method_name_compile_spec("forward")]
                )
            ],
            compile_config=EdgeCompileConfig(
                _check_ir_validity=False, _skip_dim_order=True
            ),
        ).to_executorch()

        inputs = [torch.randn(n, 384) for n in (200, 517)]
        for x, output in zip(inputs, _execute(program, inputs)):
            with torch.no_grad():
                expected = module(x.cuda()).cpu()
            self.assertEqual(output.shape, expected.shape)
            torch.testing.assert_close(output, expected, atol=1e-2, rtol=0)


@triton.jit
def _with_fp64_scale(
    q, k, v, o, ranges, H, LQ, LK, D, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10,
    s11, scale, NUM_GROUPS: tl.constexpr, BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):  # fmt: skip
    _sdpa_key_ranges_kernel(
        q, k, v, o, ranges, H, LQ, LK, D, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9,
        s10, s11, scale.to(tl.float64), NUM_GROUPS, True, BLOCK_M, BLOCK_N,
        BLOCK_D,
    )  # fmt: skip


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class SdpaKeyRangesCompileTest(unittest.TestCase):
    """Inductor and AOTI can hand the kernel its float scale as fp64."""

    def setUp(self):
        torch.manual_seed(0)
        self.module = _WindowAttention(heads=2, dim=64, window=96).eval()

    def test_kernel_takes_an_fp64_scale(self):
        q, k, v = (
            torch.randn(1, 2, 300, 64, device="cuda", dtype=torch.bfloat16)
            for _ in range(3)
        )
        ranges, mask = _windows([96, 96, 96, 12])
        out = torch.empty_like(q)
        block_m, block_n, num_warps, num_stages = _tiles(64, False)
        _with_fp64_scale[(triton.cdiv(300, block_m), 2)](
            q, k, v, out, ranges, 2, 300, 300, 64,
            *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *out.stride()[:3],
            0.125, NUM_GROUPS=1, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_D=64,
            num_warps=num_warps, num_stages=num_stages,
        )  # fmt: skip
        torch.testing.assert_close(
            out.float(), _reference(q, k, v, mask, 0.125), atol=2e-2, rtol=0
        )

    def test_torch_compile_fullgraph(self):
        compiled = torch.compile(self.module, fullgraph=True)
        for length in (200, 517):
            x = torch.randn(length, 384, device="cuda")
            with torch.no_grad():
                torch.testing.assert_close(
                    compiled(x), self.module(x), atol=1e-2, rtol=0
                )

    def test_aoti_compile_and_package(self):
        from torch.export import Dim, export

        for dynamic in (False, True):
            with self.subTest(dynamic=dynamic), tempfile.TemporaryDirectory() as d:
                shapes = ({0: Dim("length", min=1, max=1024)},) if dynamic else None
                with torch.no_grad():
                    exported = export(
                        self.module,
                        (torch.randn(300, 384, device="cuda"),),
                        dynamic_shapes=shapes,
                        strict=True,
                    )
                torch._inductor.aoti_compile_and_package(
                    exported, package_path=os.path.join(d, "model.pt2")
                )
                inputs = [
                    torch.randn(n, 384, device="cuda")
                    for n in ((200, 517) if dynamic else (300,))
                ]
                torch.save(inputs, os.path.join(d, "inputs.pt"))
                # In a fresh process: once the ExecuTorch CUDA backend is
                # loaded, its AOTI shims shadow LibTorch's.
                subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "import sys, torch; d = sys.argv[1]; "
                        "run = torch._inductor.aoti_load_package(d + '/model.pt2'); "
                        "inputs = torch.load(d + '/inputs.pt', weights_only=True); "
                        "torch.save([run(x) for x in inputs], "
                        "d + '/outputs.pt')",
                        d,
                    ],
                    check=True,
                )
                outputs = torch.load(os.path.join(d, "outputs.pt"), weights_only=True)
                for x, output in zip(inputs, outputs):
                    with torch.no_grad():
                        torch.testing.assert_close(
                            output, self.module(x), atol=1e-2, rtol=0
                        )


if __name__ == "__main__":
    unittest.main()
