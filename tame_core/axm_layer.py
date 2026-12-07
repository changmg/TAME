"""Shared AxM forward mechanics; model-specific layers choose input handling.

An AxM layer replaces one quantized linear projection of the model (a
quantization.ActivationWrapper produced by PTQ). Its forward pass is the
software model of the W8A8 datapath in paper Sec. II and Sec. IV:

    x (model dtype, [..., N])
      -> prepare_input            LLM: online Hadamard rotation; ViT: unchanged
      -> A8 quantizer             X_int in [-127, 127] (integer values, float32)
                                  and its float32 scale s_X (per token or per tensor)
      -> approximate_gemm         A = AxM-GEMM(X_int, W_int): [tokens, M] int32 sums,
                                  returned as float32
      -> + B                      TAME integer bias (only after folding)
      -> * (s_X * s'_W)           dequantize; s'_W = s_W * alpha after folding
      -> model dtype, + model bias (ViT projections have biases)

Flags on each layer:
    use_appmult     False: exact W8A8 reference (fake quantization through the
                    original nn.Linear). True: the AxM path above. "appmult"
                    is the code's older name for an AxM.
    use_correction  add TAME's integer bias B (set by calibration.fold_correction).
    cali_mode       also save X_int and A for calibration.LayerCalibrator.

Operand order: approximate_gemm(flattened, self.weight_int.t(), lut) makes
the activation the AxM's first operand (port A of the multiplier, the LUT
row) and the weight the second (port B). 1KVP, 1KVQ and 1KX5 are not
commutative, so the published accuracy numbers belong to this order. The
released RTL (hardware/rtl, PE.v) wires the same order.

The exact path is fake quantization: the integers times their scales, cast
to the model dtype, through nn.Linear (cuBLAS). The AxM path instead sums
integers exactly and dequantizes in float32. With an exact multiplier (1KV6)
the two paths agree closely but not bit for bit. The paper's "Exact" rows
use the exact path.
"""

from abc import ABC, abstractmethod

import torch
from torch import nn

from .axgemm.gemm import SignedLUT, approximate_gemm
from .quantization import ActivationWrapper, WeightQuantizer, symmetric_quantize


class AxMLayerBase(nn.Module, ABC):
    """Run a W8A8 projection with exact or approximate integer products."""

    def __init__(self, wrapper: ActivationWrapper, lut: SignedLUT):
        """Keep the PTQ linear and allocate per-channel TAME buffers.

        Args:
            wrapper: the PTQ ActivationWrapper. Its .module is the nn.Linear
                whose weight holds the fake-quantized PTQ weights s_W * q, and
                its .quantizer is the A8 activation quantizer.
            lut: the AxM's product table (axgemm.gemm.SignedLUT).

        Buffers (saved in state_dicts and TAME checkpoints):
            am_scale     alpha, float32 [M], 1 until TAME is folded.
            am_bias      beta, float32 [M], in accumulator units.
            am_bias_int  B = round(beta / alpha), int32 [M]; the only one of
                         the three that the forward pass reads.
        """
        super().__init__()
        self.qlayer = wrapper
        self.lut = lut
        self.w_quantizer = None
        self.use_appmult = False
        self.use_correction = False
        self.cali_mode = False
        self.x_int_hook = None
        self.y_app_int_hook = None
        channels = wrapper.module.out_features
        self.register_buffer("am_scale", torch.ones(channels))
        self.register_buffer("am_bias", torch.zeros(channels))
        self.register_buffer(
            "am_bias_int", torch.zeros(channels, dtype=torch.int32))

    def init_weight(self, quantizer: WeightQuantizer) -> None:
        """Cache signed integer PTQ weights before TAME changes their scales.

        weight_int = round(W / s_W), clamped to [-127, 127], as int8 [M, N].
        W is the stored PTQ weight s_W * q in the model dtype. Its relative
        rounding error is at most 2^-8 (bfloat16; less for float16/float32),
        i.e. below 0.5 units for |q| <= 127, so this recovers the PTQ
        integers q exactly.

        Must run before fold_correction, which rescales quantizer.scale in
        place; weight_int itself never changes afterwards.
        """
        if quantizer.bits != 8 or not quantizer.sym:
            raise ValueError("AxM needs symmetric W8 weight quantization")
        self.w_quantizer = quantizer
        integers = symmetric_quantize(
            self.qlayer.module.weight.detach(), quantizer.scale)
        self.register_buffer("weight_int", integers.to(torch.int8))

    @abstractmethod
    def prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        """Return the activation in this model's projection basis."""
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply exact PTQ or the forward-only approximate GEMM.

        Args:
            x: [..., N] in the model dtype (e.g. [batch, seq, N] for LLMs,
               [images, tokens, N] for ViTs).

        Returns:
            [..., M] in the model dtype.

        The activation scale is recomputed from x on every call (dynamic
        quantization) and released at the end (quantizer.free()).
        ViT layers use one scale per input tensor, i.e. per batch of images,
        so a ViT's outputs depend on which images share the batch. LLM
        layers use one scale per token (clip ratio 0.9).
        """
        if self.w_quantizer is None:
            raise RuntimeError("Initialize the AxM weight quantizer first")
        x = self.prepare_input(x)
        quantizer = self.qlayer.quantizer
        quantizer.find_params(x)
        integers, scale = quantizer.quantize(x)
        if not self.use_appmult:
            # Exact W8A8 reference: dequantized activations through nn.Linear.
            result = self.qlayer.module((integers * scale).to(x.dtype))
            quantizer.free()
            return result
        # [tokens, N] int8, one row per token of the whole batch.
        flattened = integers.reshape(-1, integers.shape[-1]).to(torch.int8)
        # A = AxM-GEMM(X_int, W_int^T): [tokens, M], integer sums in float32.
        # Activation = first operand (port A), weight = second (port B).
        accumulator = approximate_gemm(
            flattened, self.weight_int.t(), self.lut)
        if self.cali_mode:
            self.x_int_hook = flattened
            self.y_app_int_hook = accumulator
        # TAME's scale is folded into weight scales; apply only its integer bias.
        # (Eq. 6: the hardware starts the accumulator at B instead of 0.)
        if self.use_correction:
            accumulator = accumulator + self.am_bias_int
        shape = (*integers.shape[:-1], self.weight_int.shape[0])
        # s_X: [..., 1] per token, or [1, ..., 1] per tensor (ViT).
        activation_scale = scale[..., :1]
        # s'_W: [M, 1] -> [1, ..., 1, M], one scale per output channel.
        weight_scale = self.w_quantizer.scale.reshape(
            *([1] * (integers.ndim - 1)), -1)
        result = accumulator.reshape(shape) * (activation_scale * weight_scale)
        result = result.to(x.dtype)
        if self.qlayer.module.bias is not None:
            result = result + self.qlayer.module.bias
        quantizer.free()
        return result


class LLMAxMLayer(AxMLayerBase):
    """Apply the LLM projection's Hadamard before shared AxM arithmetic."""

    def prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        """Match the input rotation used by the PTQ activation wrapper.

        Only down_proj (full online Hadamard) and o_proj (per-head
        Hadamard) rotate online; all other projections return x unchanged.
        llm.util.rotate_model rotated the weights to match.
        """
        return self.qlayer.rotate(x)


class ViTAxMLayer(AxMLayerBase):
    """Use shared AxM arithmetic in the vision transformer's native basis."""

    def prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        """Keep the vision projection's input in its native basis."""
        return x


def replace_wrappers(model: nn.Module, quantizers: dict,
                     layer_type: type[AxMLayerBase], lut: SignedLUT,
                     *, vit_names: bool = False) -> None:
    """Replace quantized projections and attach their saved weight scales.

    Every ActivationWrapper except the classifier heads (lm_head, head,
    head_dist) becomes a layer_type AxM layer. PTQ leaves the heads in
    floating point (unquantized activations, no GPTQ), and so does TAME.

    Args:
        quantizers: {PTQ module name: WeightQuantizer} from the PTQ checkpoint.
            Names end in ".module" (the wrapper's inner nn.Linear). The ViT
            PTQ names its blocks "model.layers.<i>", which vit_names=True maps
            to timm's "blocks.<i>".
        lut: one AxM for every replaced layer.

    Raises:
        ValueError: a PTQ quantizer has no matching AxM layer.
    """
    for name, wrapper in list(model.named_modules()):
        if not isinstance(wrapper, ActivationWrapper):
            continue
        if name.endswith(("lm_head", "head", "head_dist")):
            continue
        parent_name, _, attribute = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attribute, layer_type(wrapper, lut))
    for name, quantizer in quantizers.items():
        path = name.removesuffix(".module")
        if vit_names:
            path = path.replace("model.layers.", "blocks.", 1)
        layer = model.get_submodule(path)
        if not isinstance(layer, layer_type):
            raise ValueError(f"No AxM layer for PTQ quantizer {name}")
        layer.init_weight(quantizer)
