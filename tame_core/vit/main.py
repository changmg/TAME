"""Small command-line entry point for ViT PTQ and TAME calibration."""

# (The module docstring above doubles as the argparse description, so the
# details live in this comment.)
#
#   python -m tame_core.vit.main ptq --model M --train-dir T --val-dir V
#           --output ptq.pt
#       W8A8 PTQ (GPTAQ, vit/ptq.py) on 128 ImageNet training images;
#       prints the W8A8 top-1 accuracy on the validation set.
#   python -m tame_core.vit.main calibrate --model M --checkpoint ptq.pt
#           --train-dir T --val-dir V --lut 1KX5 --output DIR [--gamma auto]
#       TAME with one AxM; writes DIR/calibrated.pt and DIR/report.json.
#
# T is an ImageFolder tree of training images (the paper uses a fixed
# 100,000-image subset of the ImageNet training set, "subset100k", with
# 55-140 images per class), V the 50,000 ImageNet validation images in
# ImageFolder layout.
#
# Gamma selection (paper Sec. III-C, ViTs: candidates {0, 1, 3, 30, inf}):
# each candidate is fitted from a fresh PTQ model on the 256 fit images and
# scored on 1,024 other training images. The most correct predictions win,
# then the lower mean cross-entropy, then the smaller gamma. The chosen
# gamma is refitted (same images, same result) and evaluated on the
# validation set in batches of 256 (see AxMLayerBase.forward in
# axm_layer.py).
#
# Reproducibility: every run seeds Python, NumPy and PyTorch (--seed,
# default 0) and disables TF32.

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from ..axgemm.gemm import resolve_lut
from ..axm_layer import ViTAxMLayer, replace_wrappers
from ..checkpoint import load_ptq, save_calibrated, save_ptq
from .calibration import calibrate
from .ptq import DEFAULTS, prepare_model, quantize_model
from .util import (accuracy, calibration_splits, images_from_subset,
                   load_model, selection_score)


def _parser(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse model paths and TAME settings, and validate the run seed."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ptq = commands.add_parser("ptq", help="Build the fixed W8A8 PTQ checkpoint")
    ptq.add_argument("--model", required=True)
    ptq.add_argument("--train-dir", required=True)
    ptq.add_argument("--val-dir", required=True)
    ptq.add_argument("--output", required=True)
    tame = commands.add_parser("calibrate", help="Fit TAME on a PTQ checkpoint")
    tame.add_argument("--model", required=True)
    tame.add_argument("--checkpoint", required=True)
    tame.add_argument("--train-dir", required=True)
    tame.add_argument("--val-dir", required=True)
    tame.add_argument("--lut", required=True,
                      help="Paper multiplier name or signed LUT path")
    tame.add_argument("--output", required=True,
                      help="Directory for calibrated.pt and report.json")
    tame.add_argument("--fit-samples", type=int, default=256)
    tame.add_argument("--selection-samples", type=int, default=1024)
    tame.add_argument("--gamma", default="auto",
                      help="auto or a nonnegative numeric value, including inf")
    for command in (ptq, tame):
        command.add_argument("--seed", type=int, default=DEFAULTS.seed,
                             help="Model and sampling seed (default: 0)")
    args = parser.parse_args(argv)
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


def _candidate(args, images: torch.Tensor, gamma: float,
               device: torch.device):
    """Load untouched PTQ state and fit one independent gamma candidate.

    The timm model is built without pretrained weights: the PTQ checkpoint
    provides all of them.
    """
    model = load_model(args.model, pretrained=False)
    prepare_model(model)
    quantizers = load_ptq(args.checkpoint, model)
    lut = resolve_lut(args.lut)
    replace_wrappers(model, quantizers, ViTAxMLayer, lut, vit_names=True)
    calibrate(model, images, gamma=gamma, device=device)
    return model


def _run_ptq(args, device: torch.device) -> dict:
    """Quantize a pretrained ViT and report its exact W8A8 accuracy."""
    model = load_model(args.model, pretrained=True)
    dataset, _ = calibration_splits(
        args.train_dir, model, fit=DEFAULTS.calibration_samples,
        seed=args.seed)
    images = images_from_subset(dataset)
    prepare_model(model)
    quantizers = quantize_model(model, images, device)
    save_ptq(args.output, model, quantizers,
             model_name=args.model, pipeline="vit")
    score = accuracy(model, args.val_dir, batch_size=DEFAULTS.batch_size,
                     device=device)
    return {"checkpoint": args.output, "ptq_top1": score, "seed": args.seed}


def _run_calibration(args, device: torch.device) -> dict:
    """Select gamma on held-out training images and evaluate ImageNet."""
    reference = load_model(args.model, pretrained=False)
    auto = args.gamma == "auto"
    if auto and args.selection_samples <= 0:
        raise ValueError("Auto gamma needs held-out training images")
    fitting, held_out = calibration_splits(
        args.train_dir, reference, fit=args.fit_samples,
        selection=args.selection_samples if auto else 0,
        seed=args.seed)
    images = images_from_subset(fitting)
    del reference
    gammas = ((0.0, 1.0, 3.0, 30.0, float("inf")) if auto else
              (float(args.gamma),))
    if any(value < 0 or value != value for value in gammas):
        raise ValueError("Gamma must be nonnegative")
    scores = {}
    if auto:
        for gamma in gammas:
            model = _candidate(args, images, gamma, device)
            scores[str(gamma)] = selection_score(model, held_out, device=device)
            del model
        chosen = min(gammas,
                     key=lambda value: (-scores[str(value)][0],
                                        scores[str(value)][1], value))
    else:
        chosen = gammas[0]
    model = _candidate(args, images, chosen, device)
    top1 = accuracy(model, args.val_dir, batch_size=DEFAULTS.batch_size,
                    device=device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    save_calibrated(output / "calibrated.pt", model,
                    model_name=args.model, pipeline="vit",
                    lut=args.lut, gamma=chosen)
    report = {"model": args.model, "lut": args.lut,
              "gamma": "inf" if chosen == float("inf") else chosen,
              "seed": args.seed,
              "fit_samples": args.fit_samples, "selection_scores": scores,
              "imagenet_top1": top1}
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv: list[str] | None = None) -> None:
    """Run ViT PTQ or TAME on the CUDA device visible to PyTorch."""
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
