"""LLM model loading, QuaRot preparation, and WikiText-2 helpers.

QuaRot (Ashkboos et al., NeurIPS 2024) rotates the hidden state with an
orthogonal Hadamard-based matrix so that activations have fewer outliers and
quantize better, without changing the full-precision function:
  - the RMSNorm scales are folded into the next projections (fuse_norms),
    leaving parameter-free norms (RMSN) that commute with the rotation;
  - one random Hadamard rotation R of the hidden state is folded into the
    embeddings, lm_head and every projection that reads or writes the
    residual stream (rotate_model);
  - down_proj and o_proj get extra Hadamards: folded into their weights
    offline, and applied to their inputs online at run time
    (prepare_wrappers, hadamard.online_rotation).

The per-head Hadamards use hidden_size // num_attention_heads as the head
width. For Llama-2-7B and Llama-3.2-1B this is the real head_dim. Qwen3-0.6B
has head_dim 128 but hidden_size // heads = 64; the offline per-64-block
Hadamard on v_proj's output and the online Hadamard across the 32 blocks of
o_proj's input then compose to H_32 (x) H_64 = H_2048 (Sylvester order), the
same matrix as the intended H_16 (x) H_128, so the full-precision function
stays unchanged. A v_proj bias would also need the output rotation; none of
the evaluated models has one.

RMSN upcasts only float16 inputs, so bfloat16 models (Qwen3, Llama-3.2)
normalize in bfloat16, while Hugging Face's RMSNorm uses float32.
Perplexity computes cross-entropy on logits in the model dtype, as GPTQ's
evaluation does.
"""

# Norm fusion and LLM rotation placement follow QuaRot:
# https://github.com/spcl/QuaRot

import random

import torch
from torch import nn
from transformers import AutoModelForCausalLM

from ..quantization import ActivationWrapper, find_layers, wrap_linears
from .hadamard import (hadamard_factor, random_hadamard_matrix,
                       rotate_linear_hadamard)


# Model loading and normalization.
class RMSN(nn.Module):
    """Apply RMS normalization after its learned scale has been fused.

    y = x / sqrt(mean(x^2) + eps), with no learned scale (it was fused into
    the following projections). See the module docstring on bfloat16 inputs.
    """

    def __init__(self, width: int, eps: float):
        """Keep the legacy one-element weight for checkpoint compatibility."""
        super().__init__()
        self.width = width
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize a hidden state without another learned affine scale."""
        dtype = x.dtype
        data = x.float() if dtype == torch.float16 else x
        variance = data.square().sum(-1, keepdim=True) / self.width
        return (data * torch.rsqrt(variance + self.eps)).to(dtype)


def load_model(name: str, *, seqlen: int = 2048) -> nn.Module:
    """Load a pretrained Llama/Qwen3 and initialize its token window length.

    The weights keep their stored dtype (torch_dtype="auto"): float16 for
    Llama-2-7b-hf, bfloat16 for Llama-3.2-1B and Qwen3-0.6B-Base.
    """
    if seqlen < 2:
        raise ValueError("Sequence length must be at least 2")
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype="auto", low_cpu_mem_usage=True)
    if model.config.model_type not in {"llama", "qwen3"}:
        raise ValueError("TAME LLM supports Llama and Qwen3 models")
    initialized = getattr(model, "seqlen", None)
    if initialized is not None and initialized != seqlen:
        raise ValueError(
            f"Requested sequence length {seqlen} differs from initialized "
            f"length {initialized}")
    model.seqlen = seqlen
    model.eval()
    return model


def position_embeddings(model: nn.Module, positions: torch.Tensor,
                        dtype: torch.dtype, device: torch.device):
    """Build RoPE tensors for a decoder block's direct forward call."""
    rotary = model.model.rotary_emb
    head_dim = model.model.layers[0].self_attn.head_dim
    dummy = torch.empty(1, 1, positions.shape[-1], head_dim,
                        device=device, dtype=dtype)
    try:
        return rotary(dummy, positions)
    except TypeError:
        return rotary(positions)

# QuaRot preparation.
def _untie_head(model) -> None:
    """Separate the output head before the final RMSNorm is fused into it.

    Llama-3.2-1B and Qwen3-0.6B share lm_head and the embedding matrix.
    """
    if model.lm_head.weight is model.model.embed_tokens.weight:
        model.lm_head.weight = torch.nn.Parameter(
            model.lm_head.weight.detach().clone())
    model.config.tie_word_embeddings = False


@torch.no_grad()
def fuse_norms(model) -> None:
    """Fold each learned RMSNorm scale into its following projections.

    W' = W diag(g) for the projections that read norm(x) * g, computed in
    float64 and cast back to the weight dtype.
    """
    _untie_head(model)
    for block in model.model.layers:
        for norm, projections in (
            (block.input_layernorm,
             (block.self_attn.q_proj, block.self_attn.k_proj,
              block.self_attn.v_proj)),
            (block.post_attention_layernorm,
             (block.mlp.up_proj, block.mlp.gate_proj)),
        ):
            original = norm.weight.detach().double()
            for linear in projections:
                data = linear.weight.data
                linear.weight.data = (data.double() * original).to(data.dtype)
        eps = getattr(model.config, "rms_norm_eps", 1e-6)
        block.input_layernorm = RMSN(model.config.hidden_size, eps)
        block.post_attention_layernorm = RMSN(model.config.hidden_size, eps)
    original = model.model.norm.weight.detach().double()
    data = model.lm_head.weight.data
    model.lm_head.weight.data = (data.double() * original).to(data.dtype)
    model.model.norm = RMSN(
        model.config.hidden_size,
        getattr(model.config, "rms_norm_eps", 1e-6),
    )


def prepare_fused_layout(model) -> None:
    """Create fused-norm modules before loading an existing PTQ checkpoint."""
    _untie_head(model)
    eps = getattr(model.config, "rms_norm_eps", 1e-6)
    for block in model.model.layers:
        block.input_layernorm = RMSN(model.config.hidden_size, eps)
        block.post_attention_layernorm = RMSN(model.config.hidden_size, eps)
    model.model.norm = RMSN(model.config.hidden_size, eps)


@torch.no_grad()
def rotate_model(model, device: torch.device) -> None:
    """Bake one random hidden rotation and fixed online Hadamards into LLM.

    With R the random orthogonal rotation of the hidden state (drawn from
    torch's global RNG, which main.py seeds):
        embed_tokens, lm_head, q/k/v/up/gate_proj:  W' = W R   (read the stream)
        o_proj, down_proj:                          W' = R^T W (write the stream)
    plus the Hadamards that pair with the online ones: on down_proj's input,
    on v_proj's output (per head) and on o_proj's input. See the module
    docstring on the head width.
    """
    rotation = random_hadamard_matrix(model.config.hidden_size, device)

    def apply(linear, *, left: bool) -> None:
        """Rotate a projection on its output or input dimension."""
        weight = linear.weight.data
        data = weight.to(device=device, dtype=torch.float64)
        data = rotation.t() @ data if left else data @ rotation
        linear.weight.data = data.to(device=weight.device, dtype=weight.dtype)
        if left and linear.bias is not None:
            bias = linear.bias.data
            linear.bias.data = (rotation.t() @ bias.to(rotation)).to(bias)

    apply(model.model.embed_tokens, left=False)
    apply(model.lm_head, left=False)
    # hidden_size // num_attention_heads, not the config head_dim; equivalent
    # for every evaluated model (module docstring).
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    for block in model.model.layers:
        for projection in (block.self_attn.q_proj, block.self_attn.k_proj,
                           block.self_attn.v_proj, block.mlp.up_proj,
                           block.mlp.gate_proj):
            apply(projection, left=False)
        apply(block.self_attn.o_proj, left=True)
        apply(block.mlp.down_proj, left=True)
        rotate_linear_hadamard(block.mlp.down_proj, output=False)
        # A nonzero v_proj.bias would need this output Hadamard too; no
        # evaluated model has one.
        rotate_linear_hadamard(block.self_attn.v_proj, output=True,
                               width=head_dim)
        rotate_linear_hadamard(block.self_attn.o_proj, output=False)


def prepare_wrappers(model) -> None:
    """Wrap projections and assign online rotations and W8 scales.

    Every projection gets a per-token A8 quantizer with clip ratio 0.9,
    except lm_head, which stays unquantized. down_proj rotates its input with
    a full Hadamard of width intermediate_size, and o_proj with a Hadamard
    across its head blocks, both online (hadamard.online_rotation).
    """
    wrap_linears(model)
    for name, wrapper in find_layers(model, ActivationWrapper).items():
        if name.endswith("lm_head"):
            wrapper.quantizer.bits = 16
            continue
        wrapper.quantizer.clip_ratio = 0.9
        if name.endswith("mlp.down_proj"):
            wrapper.had_K, wrapper.K = hadamard_factor(
                model.config.intermediate_size)
            wrapper.online_full_had = True
        elif name.endswith("self_attn.o_proj"):
            wrapper.had_K, wrapper.K = hadamard_factor(
                model.config.num_attention_heads)
            # Must match the v_proj block width used in rotate_model (both
            # hidden_size // heads; module docstring).
            wrapper.had_dim = (model.config.hidden_size //
                               model.config.num_attention_heads)
            wrapper.online_partial_had = True

# WikiText-2 calibration and evaluation.
def token_ids(model_name: str, *, split: str) -> torch.Tensor:
    """Tokenize the original WikiText-2 raw split as one document.

    The split's lines are joined with blank lines into one text, as in GPTQ,
    and tokenized with the slow tokenizer (use_fast=False). Returns token
    ids [1, n]. The paper uses "train" for fitting and selection and "test"
    for the reported perplexity.
    """
    import datasets
    from transformers import AutoTokenizer

    text = datasets.load_dataset(
        "Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    return tokenizer("\n\n".join(text["text"]),
                     return_tensors="pt").input_ids


def training_windows(tokens: torch.Tensor, *, length: int, fit: int,
                     selection: int = 0, seed: int = 0):
    """Draw fitting windows and nonoverlapping held-out selection windows.

    Args:
        tokens: [1, n] training-split token ids.
        length: window length (2048).
        fit, selection: numbers of windows (128 and 128 in the paper).
        seed: seeds Python's random.Random (0 in the paper).

    Returns:
        (fit windows, selection windows), lists of [1, length] views.

    Fit windows start at random positions and may overlap each other.
    Selection windows overlap neither the fit windows nor each other, so
    gamma is chosen on text the fit never saw. (GPU check, Qwen3-0.6B-Base:
    no held-out window overlaps a fit window or another held-out window.)
    """
    # fit means the number of windows used for fitting TAME
    # a window is a sequence of tokens of length `length`
    if length <= 0 or fit <= 0 or selection < 0 or tokens.numel() < length + 1:
        raise ValueError("Invalid WikiText-2 calibration request")
    rng = random.Random(seed)
    limit = tokens.numel() - length - 1
    fit_starts = [rng.randint(0, limit) for _ in range(fit)]
    held_out = []
    for _ in range(1_000_000):
        if len(held_out) == selection:
            break
        start = rng.randint(0, limit)
        if all(start + length <= other or other + length <= start
               for other in fit_starts + held_out):
            held_out.append(start)
    if len(held_out) != selection:
        # Random choices can strand usable space. Earliest packing finds the
        # maximum number of equal-length windows around the fitting windows.
        held_out = []
        cursor = 0
        for blocked in sorted(fit_starts) + [limit + length]:
            while cursor + length <= blocked and len(held_out) < selection:
                held_out.append(cursor)
                cursor += length
            cursor = max(cursor, blocked + length)
            if len(held_out) == selection:
                break
        if len(held_out) != selection:
            raise ValueError("WikiText-2 has too few disjoint selection windows")
    def windows(starts):
        """Slice the selected starts without copying token storage."""
        return [tokens[:, start:start + length] for start in starts]

    return windows(fit_starts), windows(held_out)


@torch.no_grad()
def perplexity(model, windows: list[torch.Tensor],
               *, device: torch.device, batch_size: int = 8) -> float:
    """Score WikiText windows in the paper's blockwise batch order.

    Args:
        windows: [1, length] token windows (util.test_windows for the paper's
            test perplexity; selection windows for choosing gamma).
        batch_size: windows per forward pass (8, as in the paper runs).

    Returns:
        exp(mean next-token cross-entropy over all predicted tokens).

    Runs one decoder block at a time on the GPU, like calibration, so that
    7B models fit; the result does not depend on that. Logits stay in the
    model dtype (module docstring).
    """
    if not windows or batch_size <= 0:
        raise ValueError("Perplexity needs windows and a positive batch size")
    length = windows[0].shape[-1]
    if length < 2:
        raise ValueError("Perplexity needs at least two tokens per window")
    if any(window.shape != (1, length) for window in windows):
        raise ValueError("Expected equal-length, single-sequence windows")
    ids = torch.cat(windows).to(device)
    batches = list(ids.split(batch_size))
    model.eval()
    original_cache = model.config.use_cache
    model.config.use_cache = False
    blocks = model.model.layers
    original_first = blocks[0]
    inputs = []
    attention_masks = []
    captured = {}

    class _StopCapture(Exception):
        """End a model forward after its decoder input is saved."""

    class Catcher(nn.Module):
        """Retain the first block input for blockwise PPL evaluation."""

        def forward(self, x, **kwargs):
            """Capture hidden states and rotary arguments for each batch."""
            inputs.append(x)
            attention_masks.append(kwargs.get("attention_mask"))
            captured.update(kwargs)
            raise _StopCapture

    try:
        model.model.embed_tokens.to(device)
        blocks[0] = Catcher()
        for batch in batches:
            try:
                model(batch)
            except _StopCapture:
                pass
        blocks[0] = original_first
        model.model.embed_tokens.cpu()
        if len(inputs) != len(batches):
            raise RuntimeError("Could not capture every decoder input")
        positions = captured.get("position_ids")
        if positions is None:
            positions = torch.arange(length, device=device)[None, :]
        for index, block in enumerate(blocks):
            block.to(device)
            rotary = position_embeddings(model, positions, inputs[0].dtype,
                                         device)
            outputs = [block(hidden, attention_mask=mask,
                             position_embeddings=rotary)[0]
                       for hidden, mask in zip(inputs, attention_masks)]
            blocks[index] = block.cpu()
            inputs = outputs
        model.model.norm.to(device)
        model.lm_head.to(device)
        losses = []
        loss_fn = nn.CrossEntropyLoss(reduction="none")
        for hidden, batch in zip(inputs, batches):
            logits = model.lm_head(model.model.norm(hidden))
            loss = loss_fn(logits[:, :-1].permute(0, 2, 1), batch[:, 1:])
            losses.append(loss.float().mean(dim=1))
        return torch.exp(torch.cat(losses).mean()).item()
    finally:
        blocks[0] = original_first
        model.config.use_cache = original_cache
        model.cpu()


def test_windows(tokens: torch.Tensor, *, length: int) -> list[torch.Tensor]:
    """Split test text into nonoverlapping sequence-length windows.

    The last partial window is dropped, as in GPTQ's evaluation.
    """
    return [tokens[:, start:start + length]
            for start in range(0, tokens.numel() - length + 1, length)]
