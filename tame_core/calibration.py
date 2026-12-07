"""TAME's per-channel error model, fitted in the integer accumulator domain.

This module is the arithmetic core of TAME (paper Sec. III and Sec. IV,
Eqs. 1-7). The LLM pipeline (tame_core/llm/) and the ViT pipeline
(tame_core/vit/) both use it.

Notation, paper -> code, for one AxM projection with N inputs and M outputs:

    W      int8 weights, W[m, n] ........................ layer.weight_int, [M, N]
    X      int8 activations; column k is one token ...... x, [K, N] (one row per token)
    A      approximate accumulator,
           A[m, k] = sum_n AM(X[n, k], W[m, n]) .......... approx, [K, M]
    E      exact accumulator, E = W @ X ................. exact,  [K, M]

"Token" means one row fed to the projection: a text token (LLM) or a
patch/class token of one image (ViT). K counts the tokens of all calibration
samples. A and E are integer sums stored in float32 tensors ("accumulator
units"): no dequantization scale and no model bias is applied yet.

The model (Eq. 1) corrects each output channel m with a scale and a bias:
    A'[m, k] = alpha_m * A[m, k] + beta_m.
TAME fits (alpha_m, beta_m) by least squares over the K tokens, with a ridge
penalty that pulls alpha_m toward 1 (Eq. 4):
    min (1/K) sum_k (alpha_m A[m,k] + beta_m - E[m,k])^2 + lambda_l (alpha_m - 1)^2,
    lambda_l = gamma * median_c Var[A_c]   (median over the M channels of layer l).
The closed form (Eq. 5) is
    alpha_m = (Cov[A_m, E_m] + lambda_l) / (Var[A_m] + lambda_l),
    beta_m  = mean(E_m) - alpha_m * mean(A_m).
gamma = 0 gives the unregularized fit (Eqs. 2-3); gamma = inf gives alpha = 1,
i.e. bias-only compensation.

Folding (Sec. IV, Eqs. 6-7): the weight scale absorbs alpha, s'_W = s_W * alpha,
and the accumulator starts from the integer bias B_m = round(beta_m / alpha_m):
    Y'[m, k] = s'_W[m] * s_X[k] * (A[m, k] + B_m)
             ~ s_W[m] * s_X[k] * (alpha_m A[m, k] + beta_m),
with the rounding error |alpha_m B_m - beta_m| <= |alpha_m| / 2 (Eq. 7).

Flow: LayerCalibrator hooks one AxM layer while calibration data runs through
the model. Each forward pass yields (A, E) pairs that Moments accumulates.
Moments.solve(gamma) returns a Correction, and fold_correction writes it into
the layer.

The code evaluates AM(activation, weight): the activation is the
multiplier's first operand (port A, the LUT row). Three of the five AxMs in
the paper (1KVP, 1KVQ, 1KX5) are not commutative, so the order is part of
the evaluated design. See axm_layer.py and axgemm/gemm.py.
"""

from dataclasses import dataclass
import math

import torch


@dataclass
class Correction:
    """Hold per-output-channel scale and bias in integer-accumulator units.

    scale: alpha, float32 [M]. Dimensionless.
    bias:  beta, float32 [M], in accumulator units (the units of A and E),
           not yet divided by alpha and not yet rounded.
    """

    scale: torch.Tensor
    bias: torch.Tensor


class Moments:
    """Accumulate the four moments needed for per-channel least squares.

    The four running means are taken over all calibration tokens:
        mean_approx     mean(A_m)       [M]
        mean_exact      mean(E_m)       [M]
        mean_approx_sq  mean(A_m^2)     [M]
        mean_cross      mean(A_m E_m)   [M]
    Var and Cov follow from them in solve(). All four are float32.

    This is a one-pass, float32 computation, so
    Var = mean(A^2) - mean(A)^2 can lose digits when |mean| >> std. A
    two-pass or float64 computation would change the last digits of the
    published results, so this one is kept.
    """

    def __init__(self) -> None:
        """Start an empty streaming accumulator."""
        self.count = 0  # number of tokens seen so far (K)
        self.mean_approx = None
        self.mean_exact = None
        self.mean_approx_sq = None
        self.mean_cross = None

    @torch.no_grad()
    def update(self, approx: torch.Tensor, exact: torch.Tensor) -> None:
        """Add paired [samples, channels] integer-domain outputs.

        Args:
            approx: A for one batch, [tokens, M], integer values (float32 or int).
            exact:  E for the same tokens, [tokens, M].

        The batch means are merged into the running means with weights
        count/(count + n) and n/(count + n), so the result is the mean over
        all tokens seen so far (up to float32 rounding), whatever the batch
        sizes were.
        """
        if approx.shape != exact.shape or approx.ndim != 2:
            raise ValueError("Expected paired [samples, channels] outputs")
        if approx.shape[0] == 0:
            return
        approx = approx.float()
        exact = exact.float()
        values = (
            approx.mean(0), exact.mean(0),
            (approx * approx).mean(0), (approx * exact).mean(0),
        )
        old_weight = self.count / (self.count + approx.shape[0])
        new_weight = approx.shape[0] / (self.count + approx.shape[0])
        for name, value in zip(
            ("mean_approx", "mean_exact", "mean_approx_sq", "mean_cross"),
            values,
        ):
            previous = getattr(self, name)
            setattr(self, name, value if previous is None else
                    previous * old_weight + value * new_weight)
        self.count += approx.shape[0]

    def solve(self, gamma: float = 0.0) -> Correction:
        """Fit scale and bias, shrinking scale toward one when gamma grows.

        Implements Eq. 5 with lambda_l = gamma * median_c Var[A_c] (Eq. 4).

        Args:
            gamma: regularization strength, >= 0 or math.inf. The paper's
                candidate sets are {0, 1, 3, 30, inf} (ViT) and {0, inf} (LLM).

        Returns:
            Correction(alpha [M], beta [M]), float32.

        Special cases:
            gamma = inf: alpha = 1 and beta = mean(E) - mean(A) (bias-only).
            |Var[A_m]| < 1e-8 (the paper's tau): alpha_m = 1 for that channel,
                again bias-only. The paper writes Var < tau; abs() differs
                only when float32 round-off makes Var slightly negative.

        torch.median returns the lower of the two middle values when M is
        even (numpy.median would average them). This fixes which value
        "median" means for the published results.
        Nothing here bounds alpha away from 0 or from negative values;
        fold_correction rejects only alpha = 0 and non-finite values.
        """
        if not self.count:
            raise ValueError("Cannot fit TAME without calibration samples")
        variance = self.mean_approx_sq - self.mean_approx.square()  # Var[A_m]
        covariance = (self.mean_cross -
                      self.mean_approx * self.mean_exact)  # Cov[A_m, E_m]
        degenerate = variance.abs() < 1e-8
        if math.isinf(gamma):
            scale = torch.ones_like(variance)
        else:
            # NaN also lands here: it is neither infinite nor finite.
            if gamma < 0 or not math.isfinite(gamma):
                raise ValueError("Gamma must be nonnegative or infinity")
            ridge = gamma * variance.median() # shape of variance is [channels]
            # lambda_l above; one value per layer (median over channels).
            denominator = torch.where(degenerate, torch.ones_like(variance),
                                      variance + ridge)
            scale = torch.where(degenerate, torch.ones_like(variance),
                                (covariance + ridge) / denominator)
        bias = self.mean_exact - scale * self.mean_approx  # beta_m (Eq. 5)
        return Correction(scale, bias)


def fold_correction(layer, correction: Correction) -> None:
    """Fold TAME into integer bias and the weight dequantization scale.

    Implements Sec. IV (Eq. 6) on an AxM layer (axm_layer.AxMLayerBase):
        layer.w_quantizer.scale  *= alpha            (s'_W = s_W * alpha)
        layer.am_bias_int         = round(beta / alpha)   (B, int32 [M])
    The forward pass then adds B to the approximate accumulator and multiplies
    by s'_W, so it computes s_X * s_W * alpha * (A + B).

    layer.am_scale and layer.am_bias keep alpha and beta (float32) for
    inspection and checkpoints; the forward pass does not read them.

    Call this once per fitted correction on a layer that still has its PTQ
    weight scale: the scale is multiplied in place, so a second call would
    apply alpha twice. The pipelines reload the PTQ checkpoint before every
    gamma candidate and before the final fit, which guarantees this.

    round(beta / alpha) is evaluated in float32, so for large |B| the error
    |alpha*B - beta| can slightly exceed the bound |alpha|/2 of Eq. 7. With
    gamma = inf (alpha = 1) the bound holds.
    B is stored as int32. The RTL in hardware/rtl starts each accumulator at
    B in a 20-bit register, so |B| must stay below 2^19 = 524,288. The
    accumulated sums can need more bits (see the module docstring of
    axgemm/gemm.py).
    """
    scale = correction.scale.to(layer.am_scale.device)
    bias = correction.bias.to(layer.am_bias.device)
    if not torch.isfinite(scale).all() or (scale == 0).any():
        raise ValueError("TAME scale must be finite and nonzero")
    layer.am_scale.copy_(scale)
    layer.am_bias.copy_(bias)
    # torch.round rounds halves to even; the paper's bound (Eq. 7) holds either way.
    layer.am_bias_int.copy_(torch.round(bias / scale).to(torch.int32))
    layer.w_quantizer.scale.mul_(scale.view_as(layer.w_quantizer.scale))
    layer.use_correction = True


class LayerCalibrator:
    """Collect paired exact and approximate outputs from an AxM layer.

    Usage (see llm/calibration.py and vit/calibration.py):
        layer.cali_mode = True; layer.use_appmult = True
        with LayerCalibrator(layer) as calibrator:
            model(...)                     # every layer(x) call adds tokens
        correction = calibrator.moments.solve(gamma)
        fold_correction(layer, correction)
    """

    def __init__(self, layer) -> None:
        """Bind the layer without retaining its activation tensors."""
        self.layer = layer
        self.moments = Moments()
        self.handle = None

    def __enter__(self):
        """Register the calibration hook once per context entry.
        The context entries are:
        in tame/tame_core/llm/calibration.py, with ExitStack() as active ...
        in tame/tame_core/vit/calibration.py, with ExitStack() as active ...

        After each successful layer(x) call, _collect accumulates paired
        exact and approximate outputs until __exit__ removes the hook.
        Direct layer.forward(x) calls bypass the hook.
        """
        self.handle = self.layer.register_forward_hook(self._collect)
        return self

    def __exit__(self, *_exc) -> None:
        """Remove the hook and release saved integer activations."""
        self.handle.remove()
        self.layer.x_int_hook = None
        self.layer.y_app_int_hook = None

    @torch.no_grad()
    def _collect(self, layer, _inputs, _output) -> None:
        """Compare GEMM accumulators before dequantization or model bias.

        In cali_mode the layer's forward pass saved its int8 activations
        (x_int_hook, [tokens, N]) and its approximate accumulator
        (y_app_int_hook, A, [tokens, M], before the TAME bias). The exact
        accumulator E is recomputed here from the same integers.

        E is a float32 matmul of integer-valued tensors with TF32 disabled
        (both pipelines set torch.backends.cuda.matmul.allow_tf32 = False).
        It is exact when sum_n |x_n w_n| stays below 2^24 = 16,777,216 for
        every output; some layers of Llama-2-7B and Llama-3.2-1B exceed this
        sufficient bound.
        """
        x = layer.x_int_hook
        y = layer.y_app_int_hook
        if x is None or y is None:
            raise RuntimeError("AxM calibration did not save integer outputs")
        exact = x.float() @ layer.weight_int.t().float()
        self.moments.update(y, exact)
        layer.x_int_hook = None
        layer.y_app_int_hook = None
