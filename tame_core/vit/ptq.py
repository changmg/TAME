"""ViT W8A8 GPTAQ traversal and its fixed paper configuration.

`python -m tame_core.vit.main ptq` runs, on a pretrained timm ViT/DeiT:
  1. prepare_model: wrap every projection with A8 fake quantization, one
     scale per input tensor (the heads stay unquantized);
  2. quantize_model: GPTAQ W8 with one scale per layer, block by block and
     projection group by group (qkv -> proj -> fc1 -> fc2), on 128 ImageNet
     training images processed as one batch. For each block, a
     full-precision pass (activation quantization off, original weights)
     provides GPTAQ's reference inputs X_fp and the next block's
     full-precision inputs.
Per-layer W8A8 matches TransAxx's setup, against which Table II compares.
"""

# The full-precision reference and quantized-input traversal follows GPTAQ:
# https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ

from dataclasses import dataclass

import torch
from torch import nn

from ..ptq_math import GPTQAccumulator
from ..quantization import ActivationWrapper, find_layers, wrap_linears
from .util import projection_groups


@dataclass(frozen=True)
class PTQDefaults:
    """Record the ViT PTQ values used in the paper experiments.

    The code reads only seed, calibration_samples,
    per_channel_weights, per_layer_activations, damp, act_order and
    batch_size from here; the other fields document settings fixed in the
    code (e.g. asymmetric_error=True in quantize_model).
    """

    weight_bits: int = 8          # Signed W8 weights.
    activation_bits: int = 8      # Signed A8 activations.
    seed: int = 0                 # Reproduce calibration image order.
    calibration_samples: int = 128  # ImageNet training images for GPTAQ.
    weight_group_size: int = -1   # No weight subgroups.
    activation_group_size: int = -1  # No activation subgroups.
    per_channel_weights: bool = False  # One PTQ scale per projection.
    per_layer_activations: bool = True  # One A8 scale per input batch.
    activation_clip: float = 1.0  # Keep the observed activation range.
    clip_weights: bool = True     # Search MSE-optimal weight clipping.
    damp: float = 0.1            # GPTAQ Hessian dampening fraction.
    act_order: bool = True        # Quantize high-activation columns first.
    asymmetric_error: bool = True  # Use GPTAQ input correction.
    batch_size: int = 256        # ImageNet validation batch size.


DEFAULTS = PTQDefaults()


def prepare_model(model) -> None:
    """Add activation quantization before PTQ or checkpoint loading.

    Wraps every nn.Linear in an ActivationWrapper. The classifier heads
    (head, head_dist) keep 16-bit (unquantized) inputs; all other projections
    get one A8 scale per input tensor (see AxMLayerBase.forward in
    axm_layer.py).
    """
    wrap_linears(model)
    for name, wrapper in find_layers(model, ActivationWrapper).items():
        if name.endswith("head") or name.endswith("head_dist"):
            wrapper.quantizer.bits = 16
        else:
            wrapper.quantizer.perlayer = DEFAULTS.per_layer_activations


class _StopCapture(Exception):
    """Stop a model forward after the first transformer block input."""


def capture_inputs(model, images: torch.Tensor,
                   device: torch.device) -> tuple[torch.Tensor, dict]:
    """Capture ViT stem outputs once for blockwise PTQ or TAME.

    Runs the patch embedding, class/distillation tokens and position
    embeddings for all images (128 per forward pass) and stops at block 0.

    Returns:
        inputs: [images, tokens, width] on the CPU (197 tokens for a 224px
            ViT, 198 for distilled DeiT);
        keywords: the extra arguments timm passed to block 0 (usually none).
    """
    blocks = model.blocks
    captured = []
    keywords = {}
    original = blocks[0]

    class Catcher(nn.Module):
        """Intercept the first block without changing its parameters."""

        def __init__(self, block):
            """Keep the original block accessible for restoration."""
            super().__init__()
            self.block = block

        def forward(self, x, **kwargs):
            """Save the stem output and end this partial forward."""
            captured.append(x.detach().cpu())
            keywords.update(kwargs)
            raise _StopCapture

    model.to(device)
    blocks[0] = Catcher(original)
    try:
        for start in range(0, len(images), 128):
            try:
                model(images[start:start + 128].to(device))
            except _StopCapture:
                pass
    finally:
        blocks[0] = original
        model.cpu()
    return torch.cat(captured), keywords


@torch.no_grad()
def quantize_model(model, images: torch.Tensor,
                   device: torch.device) -> dict:
    """Run block-sequential GPTAQ and clean up temporary collection state.

    images: the 128 PTQ calibration images [128, 3, H, W]; every block
    sees them as one batch. Returns {"model.layers.<i>.<projection>.module":
    WeightQuantizer}, the naming that axm_layer.replace_wrappers maps back
    to timm's "blocks.<i>".
    """
    inputs, keywords = capture_inputs(model, images, device)
    full_precision_inputs = inputs.clone()
    groups = projection_groups(model, wrapped=True)
    quantizers = {}
    for index, block in enumerate(model.blocks):
        block.to(device)
        linears = find_layers(block, nn.Linear)
        wrappers = find_layers(block, ActivationWrapper)
        saved_bits = {name: wrapper.quantizer.bits
                      for name, wrapper in wrappers.items()}
        reference_inputs = {}
        hooks = []
        try:
            for wrapper in wrappers.values():
                wrapper.quantizer.bits = 16
            for group in groups:
                for name in group:
                    if name not in reference_inputs:
                        reference_inputs[name] = []

                        def save_reference(_module, args, _out, key=name):
                            """Store one unquantized input for GPTAQ moments."""
                            reference_inputs[key].append(args[0].detach().cpu())

                        hooks.append(
                            linears[name].register_forward_hook(save_reference))
            full_precision_outputs = block(full_precision_inputs.to(device),
                                           **keywords).detach().cpu()
        finally:
            for hook in hooks:
                hook.remove()
            for name, wrapper in wrappers.items():
                wrapper.quantizer.bits = saved_bits[name]
        for group in groups:
            accumulators = {
                name: GPTQAccumulator(linears[name], asymmetric_error=True,
                                      per_channel=DEFAULTS.per_channel_weights)
                for name in group
            }
            hooks = []
            try:
                for name in group:
                    def save_quantized(_module, args, _out, key=name):
                        """Pair quantized and reference inputs for GPTAQ."""
                        reference = reference_inputs[key].pop(0)
                        accumulators[key].add_batch(args[0].detach(), reference)

                    hooks.append(
                        linears[name].register_forward_hook(save_quantized))
                block(inputs.to(device), **keywords)
            finally:
                for hook in hooks:
                    hook.remove()
            for name in group:
                quantizers[f"model.layers.{index}.{name}"] = (
                    accumulators[name].quantize(
                        damp=DEFAULTS.damp, act_order=DEFAULTS.act_order))
        inputs = block(inputs.to(device), **keywords).detach().cpu()
        full_precision_inputs = full_precision_outputs
        model.blocks[index] = block.cpu()
        torch.cuda.empty_cache()
    return quantizers
