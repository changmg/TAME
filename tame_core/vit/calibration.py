"""Block-sequential TAME traversal for vision transformers.

Paper Sec. III-B, as in llm/calibration.py: for each transformer block in
order, fit and fold the projection groups qkv -> proj -> fc1 -> fc2 one after
the other, then run the corrected block to produce the next block's inputs.

ViT activations use one A8 scale per input tensor (see AxMLayerBase.forward
in axm_layer.py), so the scale depends on which images share a forward pass.
Calibration therefore always runs fixed, complete 128-image chunks in the
same order, which makes the scales, and hence the fitted corrections,
independent of anything but the image list.
"""

from contextlib import ExitStack

import torch

from ..axm_layer import ViTAxMLayer
from ..calibration import LayerCalibrator, fold_correction
from ..quantization import find_layers
from .ptq import capture_inputs
from .util import projection_groups


def _forward_chunks(block, inputs: torch.Tensor, keywords: dict,
                    device: torch.device) -> torch.Tensor:
    """Run complete 128-image chunks to preserve per-layer A8 scales.

    inputs: [images, tokens, width] on the CPU. Returns the block outputs
    in the same order, on the CPU.
    """
    if len(inputs) == 0 or len(inputs) % 128 != 0:
        raise ValueError("ViT calibration needs a positive multiple of 128 images")
    outputs = []
    for start in range(0, len(inputs), 128):
        batch = inputs[start:start + 128].to(device)
        outputs.append(block(batch, **keywords).detach().cpu())
    return torch.cat(outputs)


@torch.no_grad()
def calibrate(model, images: torch.Tensor, *, gamma: float,
              device: torch.device) -> None:
    """Fit TAME in ViT dependency order using complete 128-image chunks.

    Args:
        model: the PTQ model with ViTAxMLayer projections (exact mode),
            freshly loaded from the PTQ checkpoint.
        images: preprocessed fit images [n, 3, 224, 224], n a multiple of
            128 (256 in the paper).
        gamma: the regularization strength for every layer (Eq. 4).
        device: the GPU.
    """
    if len(images) == 0 or len(images) % 128 != 0:
        raise ValueError("ViT calibration needs a positive multiple of 128 images")
    # Token embeddings entering block 0 (patch embedding, class/distillation
    # tokens and position embeddings already applied), on the CPU.
    inputs, keywords = capture_inputs(model, images, device)
    groups = projection_groups(model, wrapped=False)
    for index, block in enumerate(model.blocks):
        block.to(device)
        layers = find_layers(block, ViTAxMLayer)
        for group in groups:
            calibrators = {}
            with ExitStack() as active:
                for name in group:
                    # AxM mode on, and record (A, E) pairs through a forward hook.
                    layer = layers[name]
                    layer.use_appmult = True
                    layer.cali_mode = True
                    calibrators[name] = active.enter_context(
                        LayerCalibrator(layer))
                _forward_chunks(block, inputs, keywords, device)
            for name in group:
                layer = layers[name]
                layer.cali_mode = False
                fold_correction(layer, calibrators[name].moments.solve(gamma))
        # Next block's inputs: this block, fully approximate and corrected.
        inputs = _forward_chunks(block, inputs, keywords, device)
        model.blocks[index] = block.cpu()
        torch.cuda.empty_cache()
