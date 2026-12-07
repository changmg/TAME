"""Symmetric quantizers shared by the language and vision pipelines.

The W8A8 setup of the paper:

  weights      symmetric int8, fitted once by PTQ (WeightQuantizer, with
               GPTQ's clipping search; the integers come from GPTQ/GPTAQ,
               see ptq_math.py). One scale per output channel for LLMs; one
               scale per layer for ViTs (vit/ptq.py, as in TransAxx), stored
               as M equal entries. TAME's alpha makes it per channel.
  activations  symmetric int8 with dynamic scales, recomputed on every
               forward pass (ActivationQuantizer): one scale per token for
               LLMs (clip ratio 0.9, set in llm/util.prepare_wrappers), one
               per whole input tensor for ViTs (vit/ptq.py).

All codes lie in [-127, 127]. The most negative int8 code, -128, is never
produced; the AxM kernel uses it as its padding value (axgemm/gemm.py).
Quantized values stay floating-point tensors that hold integers until an AxM
layer casts them to int8.

Attribute names (maxq, perlayer, perchannel, had_K, K, had_dim,
online_full_had, ...) follow GPTQ and QuaRot, so the paper-era checkpoints
still load (checkpoint._LegacyUnpickler).
"""

# The weight clipping search and its defaults follow GPTQ:
# https://github.com/IST-DASLab/gptq/blob/main/quant.py

import torch
from torch import nn


def _symmetric_max(bits: int) -> int:
    """Validate 2–8 bits or 16 for bypass and return the signed bound."""
    if isinstance(bits, bool) or not isinstance(bits, int):
        raise TypeError("bits must be an integer")
    if not 2 <= bits <= 8 and bits != 16:
        raise ValueError("bits must be 2–8, or 16 to bypass quantization")
    return 2 ** (bits - 1) - 1


def symmetric_quantize(x: torch.Tensor, scale: torch.Tensor,
                       *, bits: int = 8) -> torch.Tensor:
    """Round to [-maxq, maxq] for 2–8 bits, or return x for 16.

    Values remain floating-point tensors containing integers. The most
    negative signed code is excluded; at 8 bits, -128 is a LUT sentinel.

    x / scale is computed in the promoted dtype (float32 for the float32
    scales used here), and torch.round rounds halves to even.
    """
    maxq = _symmetric_max(bits)
    if bits == 16:
        return x
    return torch.round(x / scale).clamp(-maxq, maxq)


class ActivationQuantizer(nn.Module):
    """Quantize activations per token or per complete layer input.

    scale is a float32 tensor that broadcasts against the input:
    [..., 1] per token (per_layer=False) or [1, ..., 1] per tensor
    (per_layer=True). It depends on the current input only and is released
    by free() after each forward pass, so it is never stored in checkpoints.
    """

    def __init__(self, *, bits: int = 8, per_layer: bool = False,
                 clip_ratio: float = 1.0):
        """Select 2–8 bits, defaulting to A8; 16 disables quantization."""
        super().__init__()
        self.bits = bits
        self.sym = True
        self.perlayer = per_layer
        self.clip_ratio = clip_ratio
        self.register_buffer("maxq", torch.tensor(_symmetric_max(bits)))
        self.register_buffer("scale", None)
        self.register_buffer("zero", None)

    def find_params(self, x: torch.Tensor) -> None:
        """Fit FP32 scales to the current activations, including BF16 inputs.

        scale = clip_ratio * max(|min(x, 0)|, max(x, 0)) / maxq (127 at 8 bits),
        over the whole tensor (per layer) or over each last-dimension vector
        (per token).
        A zero peak gives scale 1, so an all-zero input quantizes to zeros.
        """
        if self.bits == 16:
            return
        zero = torch.zeros((), device=x.device)
        if self.perlayer:
            low = torch.minimum(x.min(), zero) * self.clip_ratio
            high = torch.maximum(x.max(), zero) * self.clip_ratio
            peak = torch.maximum(low.abs(), high).reshape([1] * x.ndim)
        else:
            # Each last-dimension vector gets a scale, regardless of batch shape.
            flattened = x.reshape(-1, x.shape[-1])
            zeros = torch.zeros(flattened.shape[0], device=x.device)
            low = (torch.minimum(flattened.min(1).values, zeros)
                   * self.clip_ratio)
            high = (torch.maximum(flattened.max(1).values, zeros)
                    * self.clip_ratio)
            peak = torch.maximum(low.abs(), high).reshape(*x.shape[:-1], 1)
        self.maxq = self.maxq.to(x.device)
        self.scale = torch.where(
            peak == 0, torch.ones_like(peak), peak / self.maxq)
        self.zero = torch.zeros_like(self.scale)

    def quantize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return integer values and scales, or x and an FP32 unit scale.

        With clip_ratio < 1, values beyond the clipped peak saturate at
        +-127 (symmetric_quantize clamps them).
        """
        if self.bits == 16:
            return x, torch.ones((), dtype=torch.float32, device=x.device)
        if self.scale is None:
            self.find_params(x)
        return symmetric_quantize(x, self.scale, bits=self.bits), self.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply fake quantization for ordinary PTQ model forwards."""
        if self.bits == 16:
            return x
        integers, scale = self.quantize(x)
        return (integers * scale).to(x.dtype)

    def free(self) -> None:
        """Release batch-dependent scales after a forward pass."""
        self.scale = None
        self.zero = None


class WeightQuantizer(nn.Module):
    """Fit symmetric GPTQ scales per output channel or per full layer.

    scale is float32 [M, 1] (one per output row; per_channel=False repeats a
    single layer-wide value M times). TAME later multiplies it in place by
    alpha (calibration.fold_correction).
    """

    def __init__(self, *, bits: int = 8, per_channel: bool = True):
        """Select 2–8 bits, defaulting to W8; 16 disables quantization."""
        super().__init__()
        self.bits = bits
        self.sym = True
        self.perchannel = per_channel
        self.mse = True
        # Retain GPTQ's search defaults for paper reproduction.
        self.norm = 2.4  # Minimize sum(abs(reconstruction error) ** norm).
        self.grid = 100  # Lower the clipping threshold by 1% per step.
        self.maxshrink = 0.8  # 80 candidates, retaining 100% down to 21%.
        self.register_buffer("maxq", torch.tensor(_symmetric_max(bits)))
        self.register_buffer("scale", torch.zeros(1))
        self.register_buffer("zero", torch.zeros(1))

    def find_params(self, weight: torch.Tensor) -> None:
        """Fit scales for [out_features, in_features] using GPTQ clipping.

        For each row, try the clipping thresholds peak * (1 - step/100),
        step = 0..79, and keep the one whose round-to-nearest reconstruction
        has the smallest sum |error|^2.4 (the first one wins a tie).
        """
        if self.bits == 16:
            return
        # Fit each output row separately, or fit all weights as one row.
        x = (weight.float().flatten(1) if self.perchannel else
             weight.float().flatten()[None, :])
        self.maxq = self.maxq.to(weight.device)
        zeros = torch.zeros(x.shape[0], device=x.device)
        xmin = torch.minimum(x.min(1).values, zeros)
        xmax = torch.maximum(x.max(1).values, zeros)
        # The floor of 1e-5 keeps an all-zero row from getting scale 0.
        peak = torch.maximum(xmin.abs(), xmax).clamp_min(1e-5)
        scale = peak / self.maxq
        if self.mse:
            best = torch.full_like(scale, float("inf"))
            for step in range(int(self.maxshrink * self.grid)):
                fraction = 1 - step / self.grid
                candidate = peak * fraction / self.maxq
                recovered = symmetric_quantize(
                    x, candidate[:, None], bits=self.bits)
                error = ((recovered * candidate[:, None] - x).abs()
                         .pow(self.norm).sum(1))
                better = error < best
                best = torch.where(better, error, best)
                scale = torch.where(better, candidate, scale)
        if not self.perchannel:
            scale = scale.repeat(weight.shape[0])
        self.scale = scale.reshape(-1, 1)
        self.zero = torch.zeros_like(self.scale)

    def quantize(self, weight: torch.Tensor) -> torch.Tensor:
        """Fake-quantize with fitted row scales, or return weights in bypass."""
        if self.bits == 16:
            return weight
        if not self.ready():
            self.find_params(weight)
        quantized = symmetric_quantize(
            weight, self.scale, bits=self.bits) * self.scale
        return quantized.to(weight.dtype)

    def ready(self) -> bool:
        """Report whether row scales have been fitted or restored."""
        return bool(torch.all(self.scale != 0))

    def record(self) -> dict:
        """Return plain tensors and scalars for a portable PTQ checkpoint."""
        return {
            "bits": self.bits, "sym": self.sym,
            "perchannel": self.perchannel,
            "scale": self.scale.detach().cpu(),
            "zero": self.zero.detach().cpu(),
            "maxq": self.maxq.detach().cpu(),
        }

    @classmethod
    def from_record(cls, data: dict) -> "WeightQuantizer":
        """Restore a weight quantizer from a portable checkpoint record."""
        quantizer = cls(bits=data["bits"],
                        per_channel=bool(data["perchannel"]))
        quantizer.sym = bool(data["sym"])
        quantizer.scale = data["scale"]
        quantizer.zero = data["zero"]
        quantizer.maxq = data["maxq"]
        return quantizer


class ActivationWrapper(nn.Module):
    """Run activation fake quantization around one linear projection.

    The PTQ model replaces every nn.Linear by this wrapper (wrap_linears);
    TAME later replaces the wrappers by AxM layers (axm_layer.replace_wrappers).
    The online-rotation fields (had_K, K, had_dim, online_full_had,
    online_partial_had, fp32_had) configure QuaRot's online Hadamard
    transform for LLMs (llm/util.prepare_wrappers, llm/hadamard.py); ViTs
    leave them off.
    """

    def __init__(self, linear: nn.Linear):
        """Wrap a linear layer without duplicating its parameters."""
        super().__init__()
        self.module = linear
        self.quantizer = ActivationQuantizer()
        self.out_quantizer = ActivationQuantizer()
        self.out_quantizer.bits = 16  # Keep projection outputs unquantized.
        self.register_buffer("had_K", None)
        self.K = 1
        self.had_dim = 0
        self.online_full_had = False
        self.online_partial_had = False
        self.fp32_had = False

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the fixed online QuaRot transform when the LLM needs it."""
        if not self.online_full_had and not self.online_partial_had:
            return x
        from .llm.hadamard import online_rotation

        return online_rotation(x, self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the projection with its configured activation quantizers."""
        x = self.rotate(x)
        if self.quantizer.bits < 16:
            self.quantizer.find_params(x)
            x = self.quantizer(x)
            self.quantizer.free()
        out = self.module(x)
        if self.out_quantizer.bits < 16:
            self.out_quantizer.find_params(out)
            out = self.out_quantizer(out)
            self.out_quantizer.free()
        return out


def wrap_linears(module: nn.Module) -> None:
    """Replace each linear leaf with one activation wrapper."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, ActivationWrapper(child))
        elif not isinstance(child, ActivationWrapper):
            wrap_linears(child)


def find_layers(module: nn.Module, kind: type) -> dict[str, nn.Module]:
    """Index leaves of one type by their qualified module names."""
    return {name: child for name, child in module.named_modules()
            if isinstance(child, kind)}
