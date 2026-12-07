"""Core arithmetic, checkpoint, and CUDA parity checks for TAME."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from tame_core.axm_layer import ViTAxMLayer, replace_wrappers
from tame_core.axgemm.gemm import (SignedLUT, _ApproxGemm, _cuda_extension,
                                 approximate_gemm, resolve_lut)
from tame_core.calibration import Correction, Moments, fold_correction
from tame_core.checkpoint import (load_calibrated, load_ptq, save_calibrated,
                                  save_ptq)
from tame_core.quantization import (ActivationQuantizer, ActivationWrapper,
                                    WeightQuantizer, wrap_linears)


class _TinyModel(nn.Module):
    """Provide one real linear projection for checkpoint round trips."""

    def __init__(self):
        """Create a stable two-input test projection."""
        super().__init__()
        self.proj = nn.Linear(2, 2)

    def forward(self, x):
        """Evaluate the wrapped or restored projection."""
        return self.proj(x)


class CoreTests(unittest.TestCase):
    """Exercise numerical behavior and artifact compatibility."""

    def test_bfloat16_activation_uses_float32_scale(self):
        """Preserve FP32 clipping scales for BF16 LLM and ViT inputs."""
        inputs = torch.tensor([[-1.125, 0.5, 2.25, 0.0],
                               [0.25, -3.0, 1.0, 0.5]], dtype=torch.bfloat16)
        for per_layer in (False, True):
            quantizer = ActivationQuantizer(per_layer=per_layer,
                                            clip_ratio=0.9)
            quantizer.find_params(inputs)
            peak = inputs.float().abs().amax(
                dim=None if per_layer else -1,
                keepdim=not per_layer)
            expected_scale = peak * 0.9 / 127
            self.assertEqual(quantizer.scale.dtype, torch.float32)
            self.assertTrue(torch.equal(quantizer.scale.flatten(),
                                        expected_scale.flatten()))
            expected = (torch.round(inputs / expected_scale)
                        .clamp(-127, 127) * expected_scale).to(inputs.dtype)
            self.assertTrue(torch.equal(quantizer(inputs), expected))

    def test_streaming_moments_and_gamma(self):
        """Check fitted coefficients over uneven batches and gamma endpoints."""
        approx = torch.tensor([[0., 4.], [1., 4.], [2., 4.], [3., 4.]])
        exact = torch.tensor([[1., 9.], [3., 9.], [5., 9.], [7., 9.]])
        moments = Moments()
        moments.update(approx[:1], exact[:1])
        moments.update(approx[1:], exact[1:])
        ordinary = moments.solve(0)
        self.assertTrue(torch.allclose(ordinary.scale,
                                       torch.tensor([2., 1.])))
        self.assertTrue(torch.allclose(ordinary.bias,
                                       torch.tensor([1., 5.])))
        bias_only = moments.solve(float("inf"))
        self.assertTrue(torch.equal(bias_only.scale,
                                    torch.ones_like(bias_only.scale)))
        self.assertTrue(torch.allclose(bias_only.bias,
                                       torch.tensor([2.5, 5.])))

    def test_lut_layout_and_bound(self):
        """Verify all bundled tables, exact 1KV6 and the cached LUT bound."""
        for name in ("1KV6", "1KV9", "1KVP", "1KVQ", "1L2H", "1KX5"):
            lut = resolve_lut(name)
            self.assertEqual(lut.cpu.numel(), 66560)
            table = lut.cpu[:256 * 258].reshape(256, 258)
            self.assertTrue(torch.equal(table[0, :256],
                                        torch.zeros(256, dtype=torch.int16)))
            if name == "1KV6":
                values = torch.arange(-127, 128, dtype=torch.int32)
                expected = values[:, None] * values[None, :]
                self.assertTrue(torch.equal(table[1:, 1:256].int(), expected))
            self.assertIsInstance(lut.cpu._tame_lut_bound, int)
            self.assertEqual(lut.cpu._tame_lut_bound,
                             int(table[:, :256].int().abs().max()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_gemm_float32_rounding(self):
        """Check exact small sums and documented rounding above 2**24."""
        lut = resolve_lut("1KV6")
        for depth in (1040, 1041):
            for sign in (-1, 1):
                a = torch.full((1, depth), 127, dtype=torch.int8, device="cuda")
                b = torch.full((depth, 1), sign * 127, dtype=torch.int8,
                               device="cuda")
                exact = torch.tensor([[sign * depth * 127 * 127]],
                                     dtype=torch.int32)
                raw = _cuda_extension().forward(a, b, lut.tensor(a.device))
                self.assertTrue(torch.equal(raw.cpu(), exact))
                with self.subTest(depth=depth, sign=sign):
                    actual = approximate_gemm(a, b, lut).cpu()
                    self.assertEqual(actual.dtype, torch.float32)
                    # The public API casts the integer oracle to float32.
                    self.assertTrue(torch.equal(actual, exact.float()))
                    if depth == 1040:
                        self.assertTrue(torch.equal(actual.int(), exact))
                    else:
                        self.assertEqual(actual.item(), sign * 16_790_288)
                        self.assertFalse(torch.equal(actual.int(), exact))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_gemm_accumulation_limits(self):
        """Accept the conservative int32 limit and reject larger sizes early."""
        lut = resolve_lut("1KV6")
        maximum = int(lut.cpu.int().abs().max())
        safe_depth = (2**31 - 1) // maximum
        a = torch.ones((1, safe_depth), dtype=torch.int8, device="cuda")
        b = torch.ones((safe_depth, 1), dtype=torch.int8, device="cuda")
        actual = approximate_gemm(a, b, lut)
        self.assertEqual(actual.item(), safe_depth)
        # Even cancelling or zero operands use the same worst-case contract.
        a = torch.zeros((1, safe_depth + 1), dtype=torch.int8, device="cuda")
        b = torch.zeros((safe_depth + 1, 1), dtype=torch.int8, device="cuda")
        table = lut.tensor(a.device)
        with patch("tame_core.axgemm.gemm._cuda_extension") as kernel:
            with self.assertRaisesRegex(ValueError, "int32 accumulation"):
                approximate_gemm(a, b, lut)
            with self.assertRaisesRegex(ValueError, "int32 accumulation"):
                _ApproxGemm.apply(a, b, table, torch.empty((), device=a.device))
            kernel.assert_not_called()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_gemm_custom_lut_bounds(self):
        """Handle int16's negative extreme and zero LUTs supplied as tensors."""
        for product, depth in ((-32768, 65535), (0, 65536)):
            with self.subTest(product=product):
                table = torch.zeros(66560, dtype=torch.int16, device="cuda")
                table[129 * 258 + 129] = product
                a = torch.ones((1, depth), dtype=torch.int8, device="cuda")
                b = torch.ones((depth, 1), dtype=torch.int8, device="cuda")
                anchor = torch.empty((), device=a.device)
                exact = torch.tensor([[product * depth]], dtype=torch.int32)
                actual = _ApproxGemm.apply(a, b, table, anchor)
                self.assertTrue(torch.equal(actual.cpu(), exact.float()))
                self.assertEqual(table._tame_lut_bound, abs(product))
                if product:
                    a = torch.ones((1, depth + 1), dtype=torch.int8, device="cuda")
                    b = torch.ones((depth + 1, 1), dtype=torch.int8, device="cuda")
                    with self.assertRaisesRegex(ValueError, "int32 accumulation"):
                        _ApproxGemm.apply(a, b, table, anchor)

    def test_portable_checkpoints(self):
        """Restore PTQ and calibrated weights without the old source tree."""
        with tempfile.TemporaryDirectory() as directory:
            ptq_path = Path(directory) / "ptq.pt"
            calibrated_path = Path(directory) / "calibrated.pt"
            original = _TinyModel()
            wrap_linears(original)
            quantizer = WeightQuantizer()
            quantizer.find_params(original.proj.module.weight)
            save_ptq(ptq_path, original, {"proj.module": quantizer},
                     model_name="tiny", pipeline="vit")
            restored = _TinyModel()
            wrap_linears(restored)
            quantizers = load_ptq(ptq_path, restored)
            self.assertTrue(torch.equal(restored.proj.module.weight,
                                        original.proj.module.weight))
            inputs = torch.tensor([[0.2, -0.7]])
            exact = restored(inputs)
            lut = resolve_lut("1KV9")
            replace_wrappers(restored, quantizers, ViTAxMLayer, lut)
            self.assertTrue(torch.equal(exact, restored(inputs)))
            fold_correction(restored.proj, Correction(
                torch.tensor([1.1, 1.2]), torch.tensor([2., 3.])))
            restored.proj.use_appmult = True
            save_calibrated(calibrated_path, restored, model_name="tiny",
                            pipeline="vit", lut="1KV9", gamma=0)
            loaded = _TinyModel()
            wrap_linears(loaded)
            load_calibrated(calibrated_path, loaded, ViTAxMLayer)
            self.assertTrue(loaded.proj.use_appmult)
            self.assertTrue(loaded.proj.use_correction)
            for name, value in restored.state_dict().items():
                self.assertTrue(
                    torch.equal(value, loaded.state_dict()[name]), name)

    def test_gemm_rejects_invalid_operands(self):
        """Reject invalid operands before LUT transfer or backend work."""
        lut = resolve_lut("1KV6")
        a = torch.ones((2, 3), dtype=torch.int8)
        b = torch.ones((3, 4), dtype=torch.int8)
        cases = []
        for dtype in (torch.float16, torch.bfloat16, torch.float32,
                      torch.float64, torch.int16, torch.int32, torch.int64,
                      torch.uint8, torch.bool):
            cases.extend([
                (f"left_{dtype}", torch.full_like(a, 1.9, dtype=dtype), b,
                 TypeError, "Approximate GEMM needs int8 operands"),
                (f"right_{dtype}", a, torch.full_like(b, 1.9, dtype=dtype),
                 TypeError, "Approximate GEMM needs int8 operands"),
            ])
        for shape in ((), (6,), (1, 2, 3)):
            invalid = torch.ones(shape, dtype=torch.int8)
            cases.extend([
                (f"left_shape_{shape}", invalid, b, ValueError,
                 "Approximate GEMM needs compatible matrices"),
                (f"right_shape_{shape}", a, invalid, ValueError,
                 "Approximate GEMM needs compatible matrices"),
            ])
        cases.extend([
            ("inner_dimensions", a, b[:2], ValueError,
             "Approximate GEMM needs compatible matrices"),
            ("cpu", a, b, ValueError, "Approximate GEMM requires CUDA"),
        ])
        with (patch.object(lut, "tensor") as transfer,
              patch("tame_core.axgemm.gemm._cuda_extension") as kernel):
            for name, left, right, error, message in cases:
                with self.subTest(case=name):
                    with self.assertRaisesRegex(error, message):
                        approximate_gemm(left, right, lut)
            transfer.assert_not_called()
            kernel.assert_not_called()

    def test_gemm_rejects_32bit_offset_overflow(self):
        """Reject shapes whose 32-bit kernel offsets could overflow."""
        lut = resolve_lut("1KV6")

        def gemm(m, k, n):
            """Validate meta operands, which allocate no memory."""
            a = torch.empty((m, k), dtype=torch.int8, device="meta")
            b = torch.empty((k, n), dtype=torch.int8, device="meta")
            approximate_gemm(a, b, lut)

        # M*K, K*N and M*N of 2^31; then M*N just below 2^31, where the output
        # offsets of the threads past the last row (128-row tiles) overflow.
        for shape in ((2**16, 2**15, 8), (8, 2**15, 2**16), (2**16, 8, 2**15),
                      (715_827_882, 2, 3)):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, "32-bit kernel offsets"):
                    gemm(*shape)
        # The largest paper GEMMs (K = 11,008 in Llama-2-7B) pass the guard
        # and reach the CUDA check.
        with self.assertRaisesRegex(ValueError, "requires CUDA"):
            gemm(16384, 11008, 4096)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_gemm_rejects_invalid_cuda_inputs(self):
        """Reject fractional CUDA operands, mixed devices, and invalid LUTs."""
        lut = resolve_lut("1KV6")
        a = torch.ones((2, 3), dtype=torch.int8, device="cuda")
        b = torch.ones((3, 4), dtype=torch.int8, device="cuda")
        table = lut.tensor(a.device)
        cases = [
            ("fractional_left", torch.full_like(a, 1.9, dtype=torch.float32),
             b, table, TypeError, "Approximate GEMM needs int8 operands"),
            ("fractional_right", a,
             torch.full_like(b, 1.9, dtype=torch.float32), table, TypeError,
             "Approximate GEMM needs int8 operands"),
            ("left_cpu", a.cpu(), b, table, ValueError,
             "Operands and LUT must be on one device"),
            ("right_cpu", a, b.cpu(), table, ValueError,
             "Operands and LUT must be on one device"),
            ("lut_cpu", a, b, lut.cpu, ValueError,
             "Operands and LUT must be on one device"),
            ("lut_dtype", a, b, table.int(), ValueError,
             "Invalid signed LUT layout"),
            ("lut_size", a, b, table[:-1], ValueError,
             "Invalid signed LUT layout"),
        ]
        with patch("tame_core.axgemm.gemm._cuda_extension") as kernel:
            for name, left, right, invalid_table, error, message in cases:
                with (patch.object(lut, "tensor", return_value=invalid_table),
                      self.subTest(case=name)):
                    with self.assertRaisesRegex(error, message):
                        approximate_gemm(left, right, lut)
            kernel.assert_not_called()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_exact_lut_gemm_matches_torch_integer_gemm(self):
        """Require exact 1KV6 LUT GEMM equality to PyTorch CUDA int8 GEMM."""
        lut = resolve_lut("1KV6")
        generator = torch.Generator().manual_seed(0)
        # -128 is a padding sentinel, outside the W8A8 quantization range.
        values = torch.arange(-127, 128, dtype=torch.int8)
        cases = [("all_operand_pairs", values[:, None], values[None, :])]
        for rows, depth, columns in ((3, 5, 7), (32, 8, 40),
                                     (129, 17, 131), (8, 1024, 136)):
            a = torch.randint(-127, 128, (rows, depth), dtype=torch.int8,
                              generator=generator)
            # Match the noncontiguous transpose used for projection weights.
            b = torch.randint(-127, 128, (columns, depth), dtype=torch.int8,
                              generator=generator).t()
            self.assertFalse(b.is_contiguous())
            cases.append((f"random_{rows}_{depth}_{columns}", a, b))
        zero = torch.zeros((3, 5), dtype=torch.int8)
        cases.extend([
            ("zero_left", zero, cases[1][2]),
            ("zero_right", cases[1][1], zero.t()),
            ("signed_extremes",
             torch.tensor([[127], [-127]], dtype=torch.int8).expand(2, 1024),
             torch.tensor([[127, -127]], dtype=torch.int8).expand(1024, 2)),
        ])
        for name, a, b in cases:
            with self.subTest(case=name):
                a, b = a.cuda(), b.cuda()
                rows, depth = a.shape
                columns = b.shape[1]
                # _int_mm requires aligned, nontrivial dimensions.
                padded_rows, padded_depth, padded_columns = (
                    max(32, (size + 7) // 8 * 8)
                    for size in (rows, depth, columns))
                padded_a = torch.zeros(
                    (padded_rows, padded_depth), dtype=torch.int8,
                    device=a.device)
                padded_b = torch.zeros(
                    (padded_depth, padded_columns), dtype=torch.int8,
                    device=a.device)
                padded_a[:rows, :depth].copy_(a)
                padded_b[:depth, :columns].copy_(b)
                expected = torch._int_mm(padded_a, padded_b)
                expected = expected[:rows, :columns].float()
                actual = approximate_gemm(a, b, lut)
                self.assertEqual(actual.shape, (rows, columns))
                self.assertEqual(actual.dtype, torch.float32)
                self.assertEqual(actual.device, a.device)
                # K <= 1024 keeps every possible sum below 2**24, so
                # float32 output conversion cannot hide integer errors.
                self.assertTrue(torch.equal(actual, expected))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_gemm_matches_cpp_reference(self):
        """Match every bundled LUT's raw CUDA int32 output to serial C++."""
        from torch.utils.cpp_extension import load

        test_dir = Path(__file__).resolve().parent
        paths = sorted((test_dir.parent / "axms").glob("*_lut.txt"))
        self.assertTrue(paths, "No bundled multiplier LUTs were found")
        reference = load(
            name="tame_test_lut_gemm_reference",
            sources=[str(test_dir / "lut_gemm_reference.cpp")],
            extra_cflags=["-O2"], with_cuda=False, verbose=False)
        cuda_kernel = _cuda_extension()
        generator = torch.Generator().manual_seed(0)
        cases = []
        for rows, depth, columns in ((128, 128, 128), (130, 66, 258),
                                     (129, 131, 133), (256, 384, 320)):
            a = torch.randint(-127, 128, (rows, depth), dtype=torch.int8,
                              generator=generator)
            b = torch.randint(-127, 128, (columns, depth), dtype=torch.int8,
                              generator=generator).t()
            self.assertFalse(b.is_contiguous())
            cases.append((f"{rows}_{depth}_{columns}", a, b))
        # The effective LUT maps the -128 sentinel to zero for either operand.
        cases.append((
            "edge_values",
            torch.tensor([[-128, -127, -1, 0, 1, 127],
                          [127, 1, 0, -1, -127, -128]], dtype=torch.int8),
            torch.tensor([[-128, -127, 127], [-127, 0, 1], [-1, 1, 127],
                          [0, -128, -1], [1, 127, -127], [127, -1, 0]],
                         dtype=torch.int8)))
        # Slice after transferring to CUDA so the unaligned address survives.
        for size in (4, 6):
            for offset in (1, 2, 3):
                for a_offset, b_offset in ((offset, 0), (0, offset),
                                            (offset, offset)):
                    a = torch.randint(-127, 128, (size * size + a_offset,),
                                      dtype=torch.int8, generator=generator)
                    b = torch.randint(-127, 128, (size * size + b_offset,),
                                      dtype=torch.int8, generator=generator)
                    a = a.cuda()[a_offset:].reshape(size, size)
                    b = b.cuda()[b_offset:].reshape(size, size)
                    self.assertTrue(a.is_contiguous() and b.is_contiguous())
                    self.assertEqual(a.data_ptr() % 4, a_offset)
                    self.assertEqual(b.data_ptr() % 4, b_offset)
                    self.assertEqual(a.contiguous().data_ptr(), a.data_ptr())
                    self.assertEqual(b.contiguous().data_ptr(), b.data_ptr())
                    cases.append((f"offset_{size}_{a_offset}_{b_offset}", a, b))
        for path in paths:
            lut = SignedLUT(path)
            # Compact indexing is independent of CUDA's 258-element row stride.
            table = lut.cpu[:256 * 258].reshape(256, 258)[:, :256]
            table = table.contiguous().numpy()
            for name, a, b in cases:
                with self.subTest(multiplier=path.stem, case=name):
                    expected = torch.from_numpy(reference.forward(
                        a.cpu().contiguous().numpy(),
                        b.cpu().contiguous().numpy(), table))
                    a_cuda = a.cuda().contiguous()
                    b_cuda = b.cuda().contiguous()
                    # The raw extension output is int32 (before the float32 cast).
                    actual = cuda_kernel.forward(
                        a_cuda, b_cuda, lut.tensor(a_cuda.device))
                    shape = (a.shape[0], b.shape[1])
                    self.assertEqual(expected.dtype, torch.int32)
                    self.assertEqual(actual.dtype, torch.int32)
                    self.assertEqual(expected.shape, shape)
                    self.assertEqual(actual.shape, shape)
                    self.assertTrue(torch.equal(actual.cpu(), expected))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_gemm_and_backward(self):
        """Check the LUT GEMM against an int32 oracle and reject backward."""
        lut = resolve_lut("1KV9")
        table = lut.cpu[:256 * 258].reshape(256, 258)
        for rows, depth, columns in ((3, 5, 7), (32, 8, 40),
                                     (128, 17, 136), (3, 3072, 7)):
            a = torch.randint(-127, 128, (rows, depth), dtype=torch.int8)
            b = torch.randint(-127, 128, (depth, columns), dtype=torch.int8)
            lookup = table[(a.long() + 128)[:, :, None],
                           (b.long() + 128)[None, :, :]]
            expected = lookup.int().sum(1, dtype=torch.int32)
            # Keep the transposed projection weights that AxM layers pass.
            a, b = a.cuda(), b.t().contiguous().cuda().t()
            with (self.subTest(shape=(rows, depth, columns)),
                  torch.enable_grad()):
                actual = approximate_gemm(a, b, lut)
                self.assertEqual(actual.dtype, torch.float32)
                self.assertEqual(actual.shape, (rows, columns))
                self.assertEqual(actual.device, a.device)
                self.assertTrue(torch.equal(actual.cpu().int(), expected))
                with self.assertRaises(NotImplementedError):
                    actual.sum().backward()


if __name__ == "__main__":
    unittest.main()
