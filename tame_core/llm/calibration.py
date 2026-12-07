"""Block-sequential TAME traversal for decoder-only language models.

Paper Sec. III-B. TAME fits one correction per AxM projection, in the order
in which data flows through the model, so that each fit sees the inputs
produced by the already-approximated (and already-corrected) layers before
it:

    for each decoder block, in order:
        for each projection group: (q, k, v) -> o -> (up, gate) -> down
            switch the group's layers to AxM mode and record (A, E) pairs
            for all calibration windows; fit (alpha, beta) per layer
            (calibration.Moments.solve); fold them (fold_correction)
        run the block once more, now fully approximate and corrected, to
        produce the next block's inputs

Layers of later groups still run in exact W8A8 mode while a group is being
fitted; that does not change the group's own inputs. One block at a time
sits on the GPU; the rest of the model stays on the CPU.
"""

from contextlib import ExitStack

import torch

from ..axm_layer import LLMAxMLayer
from ..calibration import LayerCalibrator, fold_correction
from ..quantization import find_layers
from .ptq import _GROUPS, capture_inputs


@torch.no_grad()
def calibrate(model, windows: list[torch.Tensor], *, gamma: float,
              device: torch.device) -> None:
    """Fit and fold TAME corrections in LLM projection order.

    Args:
        model: the PTQ model with LLMAxMLayer projections (all still in
            exact mode), freshly loaded from the PTQ checkpoint.
        windows: the fit windows, token ids [1, 2048] each (128 in the paper).
        gamma: the regularization strength for every layer (Eq. 4).
        device: the GPU.

    The model is modified in place: every AxM layer ends in AxM mode with
    its correction folded.
    """
    # Hidden states entering decoder block 0, one row per window (CPU), and
    # the keyword arguments every block needs (e.g. rotary position embeddings).
    inputs, keywords = capture_inputs(model, windows, device)
    groups = tuple(tuple(name.removesuffix(".module") for name in group)
                   for group in _GROUPS)
    for index, block in enumerate(model.model.layers): # here, block is a decoder block
        block.to(device)
        layers = find_layers(block, LLMAxMLayer) # find all LLMAxMLayer layers in the decoder block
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
                # One window per forward pass (batch 1); the hooks collect
                # all 2048 tokens of every window.
                for sample in inputs:
                    block(sample[None].to(device), **keywords)
            for name in group:
                layer = layers[name]
                layer.cali_mode = False
                fold_correction(layer, calibrators[name].moments.solve(gamma))
        # Inputs of the next block: outputs of this block with all of its
        # projections approximate and corrected.
        outputs = []
        for sample in inputs:
            outputs.append(block(sample[None].to(device),
                                 **keywords)[0].detach().cpu())
        inputs = torch.cat(outputs)
        model.model.layers[index] = block.cpu()
        torch.cuda.empty_cache()
    model.model.rotary_emb.cpu()
