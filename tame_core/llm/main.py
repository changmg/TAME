"""Small command-line entry point for LLM PTQ and TAME calibration."""

# (The module docstring above doubles as the argparse description, so the
# details live in this comment.)
#
#   python -m tame_core.llm.main ptq --model M --output ptq.pt
#       W8A8 PTQ (QuaRot + GPTQ, llm/ptq.py) on 128 WikiText-2 training
#       windows; prints the W8A8 test perplexity ("Exact" rows of Table III).
#   python -m tame_core.llm.main calibrate --model M --checkpoint ptq.pt
#           --lut 1KX5 --output DIR [--gamma auto]
#       TAME on the PTQ checkpoint with one AxM; writes DIR/calibrated.pt
#       and DIR/report.json (selection scores, chosen gamma, test perplexity).
#
# Gamma selection (paper Sec. III-C, LLMs: candidates {0, inf}): for each
# candidate, reload the PTQ checkpoint, fit TAME on the fit windows, and
# score perplexity on the held-out selection windows. The lowest score wins;
# a tie goes to the smaller gamma. The chosen gamma is then refitted from a
# fresh PTQ checkpoint (same windows, so the same result) and scored on the
# WikiText-2 test split.
#
# Reproducibility: every run seeds Python, NumPy and PyTorch (--seed,
# default 0) and disables TF32, so float32 matrix products are true float32.

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from ..axgemm.gemm import resolve_lut
from ..axm_layer import LLMAxMLayer, replace_wrappers
from ..checkpoint import load_ptq, save_calibrated, save_ptq
from .calibration import calibrate
from .ptq import DEFAULTS, prepare_model, quantize_model
from .util import (load_model, perplexity, test_windows, token_ids,
                   training_windows)


def _parser(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate model paths, TAME settings, and run options."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ptq = commands.add_parser("ptq", help="Build the fixed W8A8 PTQ checkpoint")
    ptq.add_argument("--model", required=True)
    ptq.add_argument("--output", required=True)
    tame = commands.add_parser("calibrate", help="Fit TAME on a PTQ checkpoint")
    tame.add_argument("--model", required=True)
    tame.add_argument("--checkpoint", required=True)
    tame.add_argument("--lut", required=True,
                      help="Paper multiplier name or signed LUT path")
    tame.add_argument("--output", required=True,
                      help="Directory for calibrated.pt and report.json")
    tame.add_argument("--fit-samples", type=int, default=128)
    tame.add_argument("--selection-samples", type=int, default=128)
    tame.add_argument("--gamma", default="auto",
                      help="auto or a nonnegative numeric value, including inf")
    for command in (ptq, tame):
        command.add_argument("--seqlen", type=int, default=2048,
                             help="Tokens per window (default: 2048)")
        command.add_argument("--seed", type=int, default=DEFAULTS.seed,
                             help="Model and sampling seed (default: 0)")
    args = parser.parse_args(argv)
    if args.seqlen < 2:
        parser.error("--seqlen must be at least 2")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 2**32 - 1")
    return args


def setup_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch, including CUDA generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def setup_precision() -> None:
    """Disable TF32 for float32 matrix multiplication and cuDNN operations."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _candidate(args, device: torch.device):
    """Reload uncalibrated PTQ weights and install the requested AxM.

    Called once per gamma candidate and once for the final fit, so every fit
    starts from the same PTQ model (fold_correction modifies it in place).
    """
    model = load_model(args.model, seqlen=args.seqlen)
    prepare_model(model, from_checkpoint=True, device=device)
    quantizers = load_ptq(args.checkpoint, model)
    lut = resolve_lut(args.lut)
    replace_wrappers(model, quantizers, LLMAxMLayer, lut)
    return model


def _run_ptq(args, device: torch.device) -> dict:
    """Quantize a pretrained LLM and measure its W8A8 perplexity."""
    model = load_model(args.model, seqlen=args.seqlen)
    prepare_model(model, from_checkpoint=False, device=device)
    train = token_ids(args.model, split="train")
    windows, _ = training_windows(
        train, length=model.seqlen, fit=DEFAULTS.calibration_samples,
        seed=args.seed)
    quantizers = quantize_model(model, windows, device)
    save_ptq(args.output, model, quantizers,
             model_name=args.model, pipeline="llm")
    test = test_windows(token_ids(args.model, split="test"),
                        length=model.seqlen)
    score = perplexity(model, test, device=device)
    return {"checkpoint": args.output, "ptq_perplexity": score,
            "seqlen": model.seqlen, "seed": args.seed}


def _run_calibration(args, device: torch.device) -> dict:
    """Select gamma on held-out WikiText-2 and evaluate test perplexity.

    --gamma auto tries {0, inf}; a number (or "inf") skips the selection.
    """
    train = token_ids(args.model, split="train")
    auto = args.gamma == "auto"
    if auto and args.selection_samples <= 0:
        raise ValueError("Auto gamma needs held-out training windows")
    gammas = (0.0, float("inf")) if auto else (float(args.gamma),)
    if any(value < 0 or value != value for value in gammas):
        raise ValueError("Gamma must be nonnegative")
    model = _candidate(args, device)
    fitting, held_out = training_windows(
        train, length=model.seqlen, fit=args.fit_samples,
        selection=args.selection_samples if auto else 0,
        seed=args.seed)
    scores = {}
    if auto:
        for index, gamma in enumerate(gammas):
            if index:
                model = _candidate(args, device)
            calibrate(model, fitting, gamma=gamma, device=device)
            scores[str(gamma)] = perplexity(model, held_out, device=device)
            del model
        chosen = min(gammas, key=lambda value: (scores[str(value)], value))
        model = _candidate(args, device)
    else:
        chosen = gammas[0]
    calibrate(model, fitting, gamma=chosen, device=device)
    test = test_windows(token_ids(args.model, split="test"), length=model.seqlen)
    score = perplexity(model, test, device=device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    save_calibrated(output / "calibrated.pt", model,
                    model_name=args.model, pipeline="llm",
                    lut=args.lut, gamma=chosen)
    report = {"model": args.model, "lut": args.lut,
              "gamma": "inf" if chosen == float("inf") else chosen,
              "seqlen": model.seqlen, "seed": args.seed,
              "fit_samples": args.fit_samples, "selection_scores": scores,
              "wikitext2_perplexity": score}
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv: list[str] | None = None) -> None:
    """Run LLM PTQ or TAME on the CUDA device visible to PyTorch."""
    args = _parser(argv)
    setup_seed(args.seed)
    setup_precision()
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device is visible; check CUDA_VISIBLE_DEVICES")
    device = torch.device("cuda")
    result = (_run_ptq(args, device) if args.command == "ptq" else
              _run_calibration(args, device))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
