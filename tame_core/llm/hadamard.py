"""Compact QuaRot Hadamard transforms required by the LLM path.

A normalized Hadamard transform of width n multiplies by H_n / sqrt(n), an
orthogonal matrix. For n = order * 2^m (order from _ORDERS, or 1), H_n is
the Kronecker product H_order (x) H_{2^m}, with H_{2^m} in Sylvester
(natural) order, as in QuaRot. The same construction is used offline (folded
into weights) and online (applied to activations), so the two cancel exactly
in exact arithmetic.

hadamard_matrices.npz holds the non-power-of-two bases H_12 ... H_172 (+-1
entries) from N. J. A. Sloane's library of Hadamard matrices, as shipped with
QuaRot and QuIP#. Widths used by the paper's models: Llama-2-7B
intermediate 11008 = 172 * 64; Qwen3-0.6B intermediate 3072 = 12 * 256;
all other widths are powers of two.
"""

# Hadamard bases and factorization trace to QuIP# through QuaRot:
# https://github.com/Cornell-RelaxML/quip-sharp/blob/main/lib/utils/matmul_had.py
# https://github.com/spcl/QuaRot
# CUDA transforms call fast-hadamard-transform:
# https://github.com/Dao-AILab/fast-hadamard-transform
# Transform layout and normalization follow GPTAQ's Hadamard utilities:
# https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/main/fake_quant/hadamard_utils.py

from functools import lru_cache
import math
from pathlib import Path

import numpy as np
import torch


_MATRIX_PATH = Path(__file__).with_name("hadamard_matrices.npz")
_ORDERS = (172, 156, 140, 108, 60, 52, 36, 28, 40, 20, 12)


@lru_cache(maxsize=None)
def _small_hadamard(order: int) -> torch.Tensor:
    """Load one exact non-power-of-two Hadamard basis."""
    with np.load(_MATRIX_PATH) as matrices:
        return torch.from_numpy(matrices[str(order)].astype(np.float32))


def hadamard_factor(width: int) -> tuple[torch.Tensor | None, int]:
    """Choose the same tensor-product basis as the original QuaRot code.

    Returns (H_order as float32, order) for the first order in _ORDERS with
    width / order a power of two, or (None, 1) for a power-of-two width.
    """
    for order in _ORDERS:
        if width % order == 0 and (width // order).bit_count() == 1:
            return _small_hadamard(order), order
    if width > 0 and width.bit_count() == 1:
        return None, 1
    raise ValueError(f"No Hadamard factorization for width {width}")


def dense_hadamard(x: torch.Tensor, *, transpose: bool = False) -> torch.Tensor:
    """Apply the normalized basis to a CPU matrix used for model rotation.

    Multiplies every row of x (last dimension = width) by the normalized
    H_width with butterfly steps, then the small basis. Also the CPU
    fallback of fast_hadamard.
    """
    width = x.shape[-1]
    small, order = hadamard_factor(width)
    data = x.reshape(-1, width, 1)
    while data.shape[1] > order:
        pairs = data.reshape(data.shape[0], data.shape[1] // 2, 2, -1)
        data = torch.stack((pairs[:, :, 0] + pairs[:, :, 1],
                            pairs[:, :, 0] - pairs[:, :, 1]), 2)
        data = data.reshape(data.shape[0], pairs.shape[1], -1)
    if small is not None:
        basis = small.t() if transpose else small
        data = basis.to(data) @ data
    # GPTAQ computes this scalar in FP32, even for FP64 rotation matrices.
    # (sqrt of an int64 tensor is float32; exact only for perfect squares.)
    return data.reshape(x.shape) / torch.tensor(width).sqrt()


def random_hadamard_matrix(width: int, device: torch.device) -> torch.Tensor:
    """Draw QuaRot's randomized orthogonal hidden-state rotation.

    Random +-1 signs (torch's global RNG) times the normalized Hadamard;
    float64 [width, width].
    """
    signs = torch.randint(0, 2, (width,), dtype=torch.float64) * 2 - 1
    return dense_hadamard(torch.diag(signs)).to(device)


def fast_hadamard(x: torch.Tensor, small: torch.Tensor | None,
                  order: int) -> torch.Tensor:
    """Apply the normalized basis to activations on CUDA.

    The power-of-two part runs in the fast-hadamard-transform CUDA kernel,
    the small basis (if any) as a matrix product.
    """
    if x.device.type != "cuda":
        return dense_hadamard(x)
    from fast_hadamard_transform import hadamard_transform

    width = x.shape[-1]
    scale = 1.0 / torch.tensor(width).sqrt()
    if order == 1:
        return hadamard_transform(x.contiguous(), scale=scale)
    data = x.reshape(-1, order, width // order)
    data = hadamard_transform(data.contiguous(), scale=scale)
    return (small.to(device=x.device, dtype=x.dtype) @ data).reshape(x.shape)


def online_rotation(x: torch.Tensor, wrapper) -> torch.Tensor:
    """Apply an LLM projection's stored full or partial online rotation.

    online_full_had (down_proj): the full normalized Hadamard of the input.
    online_partial_had (o_proj): split the input into blocks of had_dim and
    apply a normalized Hadamard across the blocks (position by position);
    together with the per-block Hadamard folded into v_proj this gives the
    full Hadamard that rotate_model folded into o_proj's input.
    The transform runs in the input dtype unless fp32_had is set (off in the
    paper configuration).
    """
    from fast_hadamard_transform import hadamard_transform

    dtype = x.dtype
    data = x.float() if wrapper.fp32_had else x
    if wrapper.online_full_had:
        data = fast_hadamard(data, wrapper.had_K, wrapper.K)
    elif wrapper.online_partial_had:
        shape = data.shape
        heads = shape[-1] // wrapper.had_dim
        data = data.reshape(-1, heads, wrapper.had_dim)
        if wrapper.K == 1:
            data = data.transpose(1, 2)
            data = (hadamard_transform(data.contiguous(),
                                       scale=1 / math.sqrt(heads))
                    if data.device.type == "cuda" else dense_hadamard(data))
            data = data.transpose(1, 2)
        else:
            data = (wrapper.had_K.to(data) @ data) / math.sqrt(heads)
        data = data.reshape(shape)
    return data.to(dtype)


def rotate_linear_hadamard(linear: torch.nn.Linear, *, output: bool,
                           width: int | None = None) -> None:
    """Bake an exact Hadamard transform into a projection's weights.

    output=False: transform every weight row (the input dimension) the way
    an input vector is transformed; output=True: transform every column (the
    output dimension). width=None uses the full width; otherwise blocks of
    `width` are transformed separately (v_proj's per-head Hadamard).
    Computed in float32 on the GPU, then cast back to the weight dtype.
    """
    matrix = linear.weight.data
    data = matrix.t() if output else matrix
    data = data.float().cuda()
    if width is None:
        small, order = hadamard_factor(data.shape[-1])
        data = fast_hadamard(data, small, order)
    else:
        from fast_hadamard_transform import hadamard_transform

        data = hadamard_transform(
            data.reshape(-1, data.shape[-1] // width, width).contiguous(),
            scale=1 / math.sqrt(width),
        ).reshape(data.shape)
    linear.weight.data = (data.t() if output else data).to(
        device=matrix.device, dtype=matrix.dtype)
