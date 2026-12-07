"""Portable PTQ checkpoints and explicit legacy quantizer compatibility.

Two checkpoint kinds, both written with torch.save:

  tame.ptq.v1          output of `python -m tame_core.{llm,vit}.main ptq`:
                       the W8A8 PTQ model (state_dict) plus one plain record per
                       GPTQ weight quantizer (scale [M, 1], zero, maxq, bits, ...).
                       TAME starts every gamma candidate from this file.
  tame.calibrated.v1   output of `... calibrate`: the PTQ model with AxM layers
                       and the folded TAME correction (weight_int, am_bias_int,
                       am_scale, am_bias, and the folded weight scales s'_W),
                       plus the LUT name and the selected gamma.

Warning: load_ptq calls torch.load(weights_only=False), which can run
arbitrary code from a crafted file. It needs this to read the paper-era
checkpoints, which pickled the old WeightQuantizer class (resolved by
_LegacyUnpickler below). Load only PTQ files you produced or trust.
load_calibrated uses weights_only=True.
"""

import pickle
from pathlib import Path

import torch

from .quantization import WeightQuantizer


class _LegacyUnpickler(pickle.Unpickler):
    """Resolve only the old weight-quantizer class into the new package."""

    def find_class(self, module: str, name: str):
        """Map checkpoint quantizers without importing old project folders.

        The paper-era code pickled quantizers as quant_utils.WeightQuantizer
        (fake_quant/ for LLMs, vit_quant/ for ViTs). The new class keeps the
        same attribute names, so unpickling them as quantization.WeightQuantizer
        restores the same scales.
        """
        if (module in {"quant_utils", "fake_quant.quant_utils",
                       "vit_quant.quant_utils"} and name == "WeightQuantizer"):
            return WeightQuantizer
        return super().find_class(module, name)


class _CompatPickle:
    """Give torch.load the standard pickle API with our legacy resolver."""

    __name__ = "pickle"
    Unpickler = _LegacyUnpickler
    Pickler = pickle.Pickler
    dump = staticmethod(pickle.dump)
    load = staticmethod(pickle.load)


def save_ptq(path: str | Path, model, quantizers: dict,
             *, model_name: str, pipeline: str) -> None:
    """Write model tensors and plain quantizer records as TAME PTQ v1.

    Args:
        model: the PTQ model, still with ActivationWrappers (no AxM layers).
        quantizers: {"model.layers.<i>.<projection>.module": WeightQuantizer}.
        model_name: Hugging Face or timm model id, for the record.
        pipeline: "llm" or "vit".
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": "tame.ptq.v1",
        "pipeline": pipeline,
        "model_name": model_name,
        "model": model.state_dict(),
        "w_quantizers": {name: quantizer.record()
                         for name, quantizer in quantizers.items()},
    }, destination)


def load_ptq(path: str | Path, model) -> dict[str, WeightQuantizer]:
    """Load new or legacy PTQ weights into a prepared model.

    The model must already be prepared by its pipeline's prepare_model
    (wrapped linears; for LLMs, from_checkpoint=True builds the fused-norm
    layout and the online-rotation wrappers, and this file supplies the
    rotated weights), so that the state dict keys match. Loading is
    non-strict, but every projection weight (*.module.weight) must be present.

    Returns:
        {name: WeightQuantizer} on the CPU, all symmetric W8.

    Warning: unpickles arbitrary objects; see the module docstring.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False,
                            pickle_module=_CompatPickle)
    if "model" not in checkpoint or "w_quantizers" not in checkpoint:
        raise ValueError("PTQ checkpoint lacks model or weight quantizers")
    state = checkpoint["model"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    important = [key for key in missing if key.endswith(".module.weight")]
    if important:
        raise ValueError(
            f"PTQ checkpoint lacks projection weights: {important[:3]}")
    quantizers = {}
    for name, saved in checkpoint["w_quantizers"].items():
        # tame.ptq.v1 stores plain records (dict); legacy files store objects.
        quantizer = (WeightQuantizer.from_record(saved)
                     if isinstance(saved, dict) else saved)
        if not isinstance(quantizer, WeightQuantizer):
            raise TypeError(f"Unknown quantizer type for {name}")
        if quantizer.bits != 8 or not quantizer.sym:
            raise ValueError("TAME needs symmetric W8 PTQ quantizers")
        quantizers[name] = quantizer.cpu()
    return quantizers


def save_calibrated(path: str | Path, model, *, model_name: str,
                    pipeline: str, lut: str, gamma: float) -> None:
    """Save a calibrated AxM state and the settings needed to rebuild it.

    The weight-quantizer records hold the folded scales s'_W = s_W * alpha,
    keyed by the AxM layers' own module names.
    """
    from .axm_layer import AxMLayerBase

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    quantizers = {}
    for name, layer in model.named_modules():
        if isinstance(layer, AxMLayerBase):
            quantizers[name] = layer.w_quantizer.record()
    torch.save({
        "format": "tame.calibrated.v1",
        "model_name": model_name,
        "pipeline": pipeline,
        "lut": lut,
        "gamma": gamma,
        "model": model.state_dict(),
        "w_quantizers": quantizers,
    }, destination)


def load_calibrated(path: str | Path, model, layer_type,
                    *, lut_override: str | None = None):
    """Restore a complete calibrated model from its standalone artifact.

    Args:
        model: a freshly prepared model, as for load_ptq.
        layer_type: LLMAxMLayer or ViTAxMLayer.
        lut_override: evaluate the saved correction with another AxM's LUT.

    Returns:
        The model with AxM layers in AxM mode and the TAME correction on.

    replace_wrappers first derives weight_int from the stored weights and
    the folded scale s'_W, which is not the PTQ integer grid when alpha != 1.
    The strict load_state_dict that follows overwrites weight_int, the am_*
    buffers and w_quantizer.scale (a submodule buffer) with the saved
    values, so the restored layers equal the saved ones exactly.
    """
    from .axm_layer import AxMLayerBase, replace_wrappers
    from .axgemm.gemm import resolve_lut

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "tame.calibrated.v1":
        raise ValueError("Unsupported calibrated checkpoint format")
    quantizers = {
        name: WeightQuantizer.from_record(saved)
        for name, saved in checkpoint["w_quantizers"].items()
    }
    lut = resolve_lut(lut_override or checkpoint["lut"])
    replace_wrappers(model, quantizers, layer_type, lut)
    model.load_state_dict(checkpoint["model"], strict=True)
    for layer in model.modules():
        if isinstance(layer, AxMLayerBase):
            layer.use_appmult = True
            layer.use_correction = True
    return model
