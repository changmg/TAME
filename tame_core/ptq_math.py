"""Blockwise GPTQ math shared by LLM and ViT PTQ traversals.

PTQ quantizes each projection weight W [M, N] (M outputs, N inputs) to W8
column by column. After rounding column j, it spreads that column's rounding
error over the columns not yet quantized, using the inverse Hessian of the
layer's least-squares objective (GPTQ, Frantar et al., ICLR 2023):

    GPTQ   min_Q || W X_q - Q X_q ||^2          (asymmetric_error=False, LLMs)
    GPTAQ  min_Q || W X_fp - Q X_q ||^2         (asymmetric_error=True, ViTs)

X_q holds the layer inputs of the partly quantized model and X_fp those of
the full-precision model. GPTAQ (Li et al., ICML 2025) adds a correction term
for the difference between them.

Settings per pipeline (llm/ptq.py, vit/ptq.py PTQDefaults):
    LLM  GPTQ,  damp 0.01, act_order off, 128 WikiText-2 windows, per-channel W8
    ViT  GPTAQ, damp 0.1,  act_order on,  128 ImageNet training images, per-layer W8

This is a reimplementation; the formulas and constants (128-column blocks,
the upper Cholesky factor of H^-1, dampening, act-order, the 0.25 factor of
the GPTAQ term) follow the reference code, GPTAQ's gptq_utils.py.
"""

# The blockwise GPTQ math and optional asymmetric updates follow GPTAQ:
# https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ

import math

import torch

from .quantization import WeightQuantizer


class GPTQAccumulator:
    """Collect Hessian statistics and quantize one linear weight matrix.

    Usage: call add_batch for every calibration batch of this layer's
    inputs, then quantize() once. quantize() overwrites linear.weight with
    the dequantized W8 weights s_W * q (in the weight's dtype) and returns
    the fitted WeightQuantizer.
    """

    def __init__(self, linear: torch.nn.Linear, *, asymmetric_error: bool,
                 per_channel: bool = True):
        """Allocate the GPTQ Hessian and optional GPTAQ cross-covariance.

        hessian  H = (2/n) * sum_t x_t x_t^T                 float32 [N, N]
        cross    (2/n) * sum_t (x_fp,t - x_t) x_t^T           float32 [N, N]
        with x_t the quantized model's input token t, x_fp,t the
        full-precision one, and n the number of samples (sequences or
        images, GPTQ's convention), not tokens.
        """
        self.linear = linear
        self.columns = linear.weight.shape[1]
        device = linear.weight.device
        self.hessian = torch.zeros((self.columns, self.columns), device=device)
        self.cross = (torch.zeros_like(self.hessian)
                      if asymmetric_error else None)
        self.samples = 0
        self.quantizer = WeightQuantizer(per_channel=per_channel).to(device)

    @torch.no_grad()
    def add_batch(self, activation: torch.Tensor,
                  full_precision: torch.Tensor | None = None) -> None:
        """Update GPTQ moments from one batch of layer inputs.

        Args:
            activation: inputs of the partly quantized model,
                [samples, tokens, N] or [tokens, N] (one sample).
            full_precision: the same inputs in the full-precision model
                (GPTAQ only), same shape.

        The running sums are rescaled by n_old/n_new before adding the new
        batch, so H is always the average over all samples seen so far.
        """
        if activation.ndim == 2:
            activation = activation.unsqueeze(0)
        batch = activation.shape[0]
        quantized = activation.reshape(-1, self.columns).t().float()
        old_weight = self.samples / (self.samples + batch)
        self.samples += batch
        self.hessian *= old_weight
        multiplier = math.sqrt(2 / self.samples)
        scaled = quantized * multiplier
        self.hessian += scaled @ scaled.t()
        if self.cross is not None:
            if full_precision is None:
                raise ValueError("GPTAQ needs matching full-precision inputs")
            original = full_precision.reshape(-1, self.columns).t().to(
                device=scaled.device, dtype=torch.float32)
            self.cross *= old_weight
            self.cross += (original * multiplier - scaled) @ scaled.t()

    @torch.no_grad()
    def quantize(self, *, damp: float, act_order: bool) -> WeightQuantizer:
        """Apply original blockwise GPTQ or GPTAQ error propagation.

        Args:
            damp: add damp * mean(diag H) to the diagonal of H before
                inverting it (GPTQ's percdamp).
            act_order: quantize columns in descending order of diag(H)
                (GPTQ's act-order), then restore the original order.

        The scales are fitted once, before the column loop, on the original
        weights (quantization.WeightQuantizer.find_params); the loop only
        rounds the error-updated columns with those fixed scales.
        """
        if not self.samples:
            raise ValueError("GPTQ received no calibration inputs")
        weight = self.linear.weight.detach().float().clone()
        if not self.quantizer.ready():
            self.quantizer.find_params(weight)
        hessian = self.hessian
        # "Dead" inputs were always zero: their weights cannot matter, so
        # zero them and make H invertible there.
        dead = hessian.diag() == 0
        hessian[dead, dead] = 1
        weight[:, dead] = 0
        if self.cross is not None:
            self.cross[:, dead] = 0
        if act_order:
            order = torch.argsort(hessian.diag(), descending=True)
            undo = torch.argsort(order)
            weight = weight[:, order]
            hessian = hessian[order][:, order]
            if self.cross is not None:
                self.cross = self.cross[order][:, order]
        diagonal = torch.arange(self.columns, device=weight.device)
        hessian[diagonal, diagonal] += damp * hessian.diag().mean()
        # U = upper Cholesky factor of H^-1 (H^-1 = U^T U), as in GPTQ.
        inverse = torch.linalg.cholesky(hessian)
        inverse = torch.cholesky_inverse(inverse)
        inverse = torch.linalg.cholesky(inverse, upper=True)
        correction = None
        if self.cross is not None:
            # GPTAQ: P = 0.25 * triu(cross @ U^T, 1) @ U.
            correction = 0.25 * (self.cross @ inverse.t()).triu(1) @ inverse
        result = torch.zeros_like(weight)
        # Blocks of 128 columns: exact updates inside a block, one batched
        # ("lazy") update of all later columns after each block.
        for start in range(0, self.columns, 128):
            stop = min(start + 128, self.columns)
            current = weight[:, start:stop].clone()
            errors = torch.zeros_like(current)
            inverse_block = inverse[start:stop, start:stop]
            correction_block = (None if correction is None else
                                correction[start:stop, start:stop])
            for offset in range(stop - start):
                column = current[:, offset]
                diagonal_value = inverse_block[offset, offset]
                # Round to the nearest grid point of the fixed scale.
                rounded = self.quantizer.quantize(column[:, None]).flatten()
                result[:, start + offset] = rounded
                error = (column - rounded) / diagonal_value
                update = (error[:, None] @
                          inverse_block[offset, offset:][None, :])
                if correction_block is not None:
                    update -= (column[:, None] @
                               correction_block[offset, offset:][None, :])
                current[:, offset:] -= update
                errors[:, offset] = error
            if stop < self.columns:
                update = errors @ inverse[start:stop, stop:]
                if correction is not None:
                    update -= current @ correction[start:stop, stop:]
                weight[:, stop:] -= update
        if act_order:
            result = result[:, undo]
        if not torch.isfinite(result).all():
            raise ValueError("GPTQ produced nonfinite weights")
        # Store s_W * q in the model dtype; AxM layers later recover q
        # (axm_layer.AxMLayerBase.init_weight).
        self.linear.weight.data.copy_(result.to(self.linear.weight.dtype))
        self.hessian = None
        self.cross = None
        return self.quantizer.cpu()
