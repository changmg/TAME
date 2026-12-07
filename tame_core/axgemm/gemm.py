"""Load signed multiplier tables and call the shared forward CUDA kernel.

An AxM (approximate multiplier) is described by its product table
AM(a, b) for all signed 8-bit a, b (tame/axms/mul8s_<name>_lut.txt). An
approximate GEMM replaces every product in an integer matrix product by a
table lookup and sums the looked-up products exactly in int32:

    C[i, j] = sum_k AM(a[i, k], b[k, j]),   a: int8 [M, K], b: int8 [K, N].

GEMM names here: in an AxM layer, M = tokens, K = layer inputs, N = layer
outputs, a = activations and b = transposed weights (axm_layer.py).

The CUDA kernel (cuda/signed_lut_gemm.cu) does one table lookup per product.

The table row is the first operand a (port A of the multiplier circuit),
the column the second operand b. AxM layers pass activations as a. For
non-commutative AxMs (1KVP, 1KVQ, 1KX5) this order matters; see
axm_layer.py.
The int32 sums are returned as float32, which is exact for
|sum| <= 2^24 = 16,777,216, i.e. for sums of up to 25 bits.
The CUDA kernel computes element offsets in 32-bit int, so M*K, K*N and
M*N must stay below 2^31 (_validate_inputs checks this).
On the paper's models the sums need up to 25 bits, and every result in the
paper uses this int32 accumulation. The RTL in hardware/rtl keeps the
20-bit accumulator synthesized for Table I, which would wrap such sums; a
deployment needs at least 25 bits.
"""

from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def _cuda_extension():
    """Compile the internal CUDA GEMM; callers must validate its inputs.

    Built once per process with torch.utils.cpp_extension (JIT, cached in
    TORCH_EXTENSIONS_DIR). The target GPU architecture comes from
    TORCH_CUDA_ARCH_LIST, or from the visible GPU when it is unset.
    """
    from torch.utils.cpp_extension import load

    source_dir = Path(__file__).with_name("cuda")
    return load(
        name="tame_signed_lut_gemm",
        sources=[str(source_dir / "binding.cpp"),
                 str(source_dir / "signed_lut_gemm.cu")],
        extra_include_paths=[str(source_dir)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


class SignedLUT:
    """Store an immutable signed 8-bit multiplier table in CUDA layout.

    File format (EvoApproxLib-style text): after the header line
    "LUT for approximate multiplier:", one line "a b product" per operand
    pair, for all 65,536 pairs a, b in [-128, 127]. Reading stops at the
    next line that starts with "LUT for ".

    In-memory layout (self.cpu): int16, 257 * 258 + 254 = 66,560 entries;
    AM(a, b) sits at (a + 128) * 258 + (b + 128) (row stride 258). The row
    and column of -128 are set to 0, so -128 works as a padding value whose
    products vanish. Real operands are in [-127, 127] (symmetric
    quantization), so this never changes a real product.

    The paper's Table I error metrics are over the full domain, including
    -128; on [-127, 127] the error rate is slightly higher and MaxED is
    unchanged.
    """

    def __init__(self, path: str | Path) -> None:
        """Read the LUT and zero its unused -128 sentinel row and column."""
        self.path = Path(path)
        # The CUDA kernel uses a 258-element row stride and extra tail padding.
        values = torch.zeros(257 * 258 + 254, dtype=torch.int16)
        seen = torch.zeros((256, 256), dtype=torch.bool)
        reading = False
        with self.path.open(encoding="utf-8") as source:
            for line in source:
                if line.startswith("LUT for approximate multiplier:"):
                    reading = True
                    continue
                if not reading:
                    continue
                if line.startswith("LUT for "):
                    break
                fields = line.split()
                if not fields or fields[0].startswith("#"):
                    continue
                if len(fields) != 3:
                    raise ValueError(f"Malformed LUT row: {line.strip()}")
                a, b, product = map(int, fields)
                if not (-128 <= a <= 127 and -128 <= b <= 127):
                    raise ValueError("Signed LUT operands must be int8")
                if not (-32768 <= product <= 32767):
                    raise ValueError("Signed LUT result must fit int16")
                values[(a + 128) * 258 + b + 128] = product
                seen[a + 128, b + 128] = True
        if not seen.all():
            raise ValueError("Signed LUT is missing operand pairs")
        # -128 is reserved for masked GEMM tiles; valid quantized values
        # occupy [-127, 127].
        values[:256] = 0  # row a = -128
        values[0:256 * 258:258] = 0  # column b = -128
        # Promote before abs() so the int16 value -32768 has magnitude 32768.
        values._tame_lut_bound = int(values.int().abs().max())
        self.cpu = values
        self._device_cache = {}

    def tensor(self, device: torch.device) -> torch.Tensor:
        """Return a cached LUT tensor on the requested device."""
        key = str(device)
        if key not in self._device_cache:
            table = self.cpu.to(device)
            table._tame_lut_bound = self.cpu._tame_lut_bound
            self._device_cache[key] = table
        return self._device_cache[key]


def _validate_inputs(a: torch.Tensor, b: torch.Tensor,
                     table: torch.Tensor | None = None) -> None:
    """Require compatible CUDA int8 matrices, a signed LUT, and safe sums.

    The offset check: the kernel computes memory offsets in 32-bit int,
    some of them for threads past the matrix edge. With M and N rounded up to
    the 128 x 128 output tile and K up to the 8-wide K step, the products
    M*K, K*N and M*N bound every offset and must not exceed 2^31 - 1. The
    paper's largest GEMMs stay below 2 * 10^8.

    The overflow check: every |AM(a, b)| <= max|LUT|, so each int32 sum is
    bounded by K * max|LUT|, which must not exceed 2^31 - 1. The paper's
    LUTs have max|LUT| <= 16,384 (1L2H), so K up to 131,071 is safe.
    """
    if a.dtype != torch.int8 or b.dtype != torch.int8:
        raise TypeError("Approximate GEMM needs int8 operands")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("Approximate GEMM needs compatible matrices")
    m, k = a.shape
    n = b.shape[1]
    padded_m, padded_n = -(-m // 128) * 128, -(-n // 128) * 128
    padded_k = -(-k // 8) * 8
    if max(padded_m * padded_k, padded_k * padded_n,
           padded_m * padded_n) > 2**31 - 1:
        raise ValueError(
            "Approximate GEMM uses 32-bit kernel offsets; "
            f"M={m}, K={k}, N={n} is too large (split the rows)")
    if a.device != b.device or (table is not None and a.device != table.device):
        raise ValueError("Operands and LUT must be on one device")
    if a.device.type != "cuda":
        raise ValueError("Approximate GEMM requires CUDA")
    if table is not None:
        if table.dtype != torch.int16 or table.numel() != 257 * 258 + 254:
            raise ValueError("Invalid signed LUT layout")
        if not hasattr(table, "_tame_lut_bound"):
            # Direct tensor callers also cache the bound once, on CPU.
            values = table.detach().cpu().reshape(-1)[:256 * 258]
            values = values.reshape(256, 258)[:, :256]
            table._tame_lut_bound = int(values.int().abs().max())
        bound = a.shape[1] * table._tame_lut_bound
        if bound > 2**31 - 1:
            raise ValueError(
                "Unsupported int32 accumulation bound: "
                f"K={a.shape[1]}, max_abs_lut={table._tame_lut_bound}, "
                f"bound={bound} > {2**31 - 1}")


class _ApproxGemm(torch.autograd.Function):
    """Apply approximate GEMM without a training backward pass."""

    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor,
                table: torch.Tensor, _anchor: torch.Tensor) -> torch.Tensor:
        """Compute int32 sums and return their potentially rounded FP32 cast."""
        _validate_inputs(a, b, table)
        result = _cuda_extension().forward(a.contiguous(), b.contiguous(),
                                           table.contiguous())
        return result.float()

    @staticmethod
    def backward(ctx, *_grad):
        """Reject training through approximate multiplication explicitly."""
        raise NotImplementedError("TAME approximate GEMM has no backward pass")


def approximate_gemm(a: torch.Tensor, b: torch.Tensor,
                     lut: SignedLUT) -> torch.Tensor:
    """Multiply signed int8 matrices and return float32 sums.

    Require K * max(abs(LUT)) <= 2**31 - 1 for safe int32 accumulation.
    Integer sums through +/-2**24 are represented exactly; larger sums may
    round during the float32 cast. The normalized LUT must remain immutable.
    Use no_grad() or inference_mode() for inference. With gradients enabled,
    a private autograd guard makes backward raise NotImplementedError.

    An operand of -128 would silently contribute 0: the LUT's -128 row and
    column are zero (they pad the kernel's tiles). The quantizers never
    produce -128.

    Args:
        a: int8 [M, K] on CUDA, values in [-127, 127] (first operand, port A).
        b: int8 [K, N] on the same device (second operand, port B).
        lut: the AxM's SignedLUT.

    Returns:
        float32 [M, N] with C[i, j] = sum_k AM(a[i, k], b[k, j]).
    """
    _validate_inputs(a, b)
    table = lut.tensor(a.device)
    # Int8 operands cannot require gradients; this leaf reaches the backward error.
    anchor = torch.empty((), device=a.device,
                         requires_grad=torch.is_grad_enabled())
    return _ApproxGemm.apply(a, b, table, anchor)


def resolve_lut(value: str) -> SignedLUT:
    """Load a named paper multiplier or a user-supplied signed LUT file.

    Bundled names (tame/axms/mul8s_<name>_lut.txt): the signed 8x8
    EvoApproxLib multipliers of the paper, 1KV9, 1KVP, 1KVQ, 1L2H, 1KX5
    (Table I, in increasing error), and the exact 1KV6. Any other value is
    read as a path to a LUT file in the same format.
    """
    bundled = {"1KV6", "1KV9", "1KVP", "1KVQ", "1L2H", "1KX5"}
    path = (Path(__file__).parents[2] / "axms" / f"mul8s_{value}_lut.txt"
            if value in bundled else Path(value))
    return SignedLUT(path)
