"""LLM W8A8 GPTQ traversal and its fixed paper configuration.

`python -m tame_core.llm.main ptq` runs, on a pretrained Llama or Qwen3 model:
  1. prepare_model: fuse the RMSNorm scales into the next projections and
     apply QuaRot's rotations (util.fuse_norms, util.rotate_model), then wrap
     every projection with per-token A8 fake quantization (util.prepare_wrappers);
  2. quantize_model: GPTQ W8 per output channel, one decoder block at a time
     and, inside a block, one projection group at a time (_GROUPS), on 128
     WikiText-2 training windows of 2048 tokens.
The result is saved as a tame.ptq.v1 checkpoint (checkpoint.save_ptq). TAME
reloads it for every gamma candidate.
"""

# Sequential projection groups and Hessian hooks follow GPTAQ's GPTQ path:
# https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/main/fake_quant/gptq_utils.py

from dataclasses import dataclass

import torch
from torch import nn

from ..ptq_math import GPTQAccumulator
from ..quantization import find_layers
from .util import (fuse_norms, position_embeddings, prepare_fused_layout,
                   prepare_wrappers, rotate_model)


@dataclass(frozen=True)
class PTQDefaults:
    """Record fixed LLM PTQ settings used by the paper experiment.

    The code reads only seed, calibration_samples,
    per_channel_weights, damp and act_order from here. The other fields
    document settings that are fixed in the code itself (activation_clip in
    util.prepare_wrappers, asymmetric_error in quantize_model,
    evaluation_batch in util.perplexity, ...), so editing them changes nothing.
    """

    weight_bits: int = 8          # Signed W8 weights.
    activation_bits: int = 8      # Signed A8 activations.
    seed: int = 0                 # Reproduce calibration sample order.
    calibration_samples: int = 128  # WikiText-2 training windows for GPTQ.
    weight_group_size: int = -1   # Quantize the complete weight row.
    activation_group_size: int = -1  # Quantize the complete token.
    per_channel_weights: bool = True  # One PTQ scale per output channel.
    per_layer_activations: bool = False  # One A8 scale per token.
    clip_weights: bool = True     # Search MSE-optimal weight clipping.
    activation_clip: float = 0.9  # Clip per-token activation maxima.
    damp: float = 0.01           # GPTQ Hessian dampening fraction.
    act_order: bool = False       # Keep the original projection column order.
    asymmetric_error: bool = False  # Use GPTQ, without GPTAQ cross moments.
    rotate: bool = True          # Fuse RMSNorm and apply QuaRot.
    fp32_hadamard: bool = False   # Keep online Hadamards at input precision.
    key_bits: int = 16           # Leave K cache at full precision.
    value_bits: int = 16         # Leave V cache at full precision.
    evaluation_batch: int = 8    # Original WikiText-2 batch setting.


DEFAULTS = PTQDefaults()
# Projection groups of one decoder block, in data-flow order. GPTQ and TAME
# both process them in this order; the layers of a group share their inputs.
_GROUPS = (
    ("self_attn.k_proj.module", "self_attn.v_proj.module",
     "self_attn.q_proj.module"),
    ("self_attn.o_proj.module",),
    ("mlp.up_proj.module", "mlp.gate_proj.module"),
    ("mlp.down_proj.module",),
)


def prepare_model(model, *, from_checkpoint: bool,
                  device: torch.device) -> None:
    """Build the rotated LLM layout before PTQ or checkpoint loading.

    from_checkpoint=False (before PTQ): fuse the norms and rotate the
    pretrained weights. from_checkpoint=True (before load_ptq): build only
    the same module layout; the checkpoint brings the rotated weights.
    """
    if from_checkpoint:
        prepare_fused_layout(model)
    else:
        fuse_norms(model)
        rotate_model(model, device)
    prepare_wrappers(model)


class _StopCapture(Exception):
    """End a model forward after saving the first decoder block input."""


def capture_inputs(model, windows: list[torch.Tensor],
                   device: torch.device) -> tuple[torch.Tensor, dict]:
    """Capture decoder inputs and rotary arguments for blockwise passes.

    Runs the embedding of every window and stops at decoder block 0.

    Returns:
        inputs: [windows, 2048, hidden] hidden states on the CPU;
        keywords: {"attention_mask", "position_embeddings"} for calling a
            decoder block directly (RoPE cos/sin for positions 0..2047).
    """
    blocks = model.model.layers
    original = blocks[0]
    captured = []
    keywords = {}

    class Catcher(nn.Module):
        """Intercept the first decoder block and retain its input."""

        def __init__(self, block):
            """Keep the wrapped block for exact restoration."""
            super().__init__()
            self.block = block

        def forward(self, x, **kwargs):
            """Save one hidden-state sequence and stop the partial forward."""
            captured.append(x.detach().cpu())
            keywords.update(kwargs)
            raise _StopCapture

    model.model.embed_tokens.to(device)
    model.model.norm.to(device)
    model.model.rotary_emb.to(device)
    blocks[0] = Catcher(original.to(device))
    try:
        for ids in windows:
            try:
                model(ids.to(device))
            except _StopCapture:
                pass
    finally:
        blocks[0] = original.cpu()
        model.model.embed_tokens.cpu()
        model.model.norm.cpu()
    positions = keywords.get("position_ids")
    if positions is None:
        positions = torch.arange(windows[0].shape[-1], device=device)[None, :]
    else:
        positions = positions.to(device)
    rotary = position_embeddings(model, positions, captured[0].dtype, device)
    return torch.cat(captured), {
        "attention_mask": keywords.get("attention_mask"),
        "position_embeddings": rotary,
    }


@torch.no_grad()
def quantize_model(model, windows: list[torch.Tensor],
                   device: torch.device) -> dict:
    """Run GPTQ with A8 calibration and one decoder block on GPU.

    Activation quantization is already enabled by prepare_model, matching
    GPTAQ's --enable_aq_calibration mode.
    """
    inputs, keywords = capture_inputs(model, windows, device)
    quantizers = {}
    for index, block in enumerate(model.model.layers):
        block.to(device)
        linears = find_layers(block, nn.Linear)
        for group in _GROUPS:
            accumulators = {
                name: GPTQAccumulator(linears[name], asymmetric_error=False,
                                      per_channel=DEFAULTS.per_channel_weights)
                for name in group
            }
            hooks = []
            for name in group:
                def save_input(_module, args, _out, key=name):
                    """Accumulate the projection Hessian from current inputs."""
                    accumulators[key].add_batch(args[0].detach())

                hooks.append(linears[name].register_forward_hook(save_input))
            for sample in inputs:
                block(sample[None].to(device), **keywords)
            for hook in hooks:
                hook.remove()
            for name in group:
                quantizers[f"model.layers.{index}.{name}"] = (
                    accumulators[name].quantize(
                        damp=DEFAULTS.damp, act_order=DEFAULTS.act_order))
        outputs = []
        for sample in inputs:
            outputs.append(block(sample[None].to(device),
                                 **keywords)[0].detach().cpu())
        inputs = torch.cat(outputs)
        model.model.layers[index] = block.cpu()
        torch.cuda.empty_cache()
    model.model.rotary_emb.cpu()
    return quantizers
