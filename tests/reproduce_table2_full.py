"""Reproduce Table II through the current ViT CLI, with live results.

Run with CUDA_VISIBLE_DEVICES=<one GPU>. Options: --train-dir and --val-dir
(default: the environment variables TAME_IMAGENET_TRAIN and
TAME_IMAGENET_VAL; needed only while stages are pending), --output (default:
tests/reproduce beside this file) and --only MODEL[/AXM] (repeatable) to run
a subset. A selected model always runs the CUDA preflight and its exact PTQ
stage first, because its AxM stages load that PTQ checkpoint.

To split the table across GPUs, give each process its own --output and
--only, then copy the table2/<model>/ folders into one fresh output and run
it without --only: finished stages are reused only if they come from the
same source, and the report is rendered without ImageNet, assets or a GPU.

Seed, batches, models, multipliers and gamma grid are fixed to the paper
protocol. The parent stays on CPU; each isolated worker calls
vit.main.main(). TransAxx-derived columns are deliberately excluded.

Only this experiment adapts archived sampling and the scale-only solver.
Core files are unchanged. The paper's fit/selection image lists are in
tests/reproduce/samples/. Downloads and checkpoints live in /tmp; results
resume only with identical source, packages, datasets and model assets.
"""

# PTQ follows GPTAQ through the native implementation:
# https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distribution
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from unittest.mock import patch


TAME = Path(__file__).resolve().parents[1]
REFERENCE_PATH = TAME / "tests/reproduce/table2_full_reference.json"
REFERENCE = json.loads(REFERENCE_PATH.read_text())
AXMS = tuple(REFERENCE["axms"])
METHODS = ("auto", "gamma0", "scale", "bias")
FINISHED = {"verified", "mismatch", "failed", "blocked"}
sys.path.insert(0, str(TAME))


def now():
    """Return an unambiguous UTC timestamp for logs and progress."""
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    """Atomically publish finite JSON without exposing partial writes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    """Hash source and checkpoints without reading whole weights into RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_identity():
    """Record the runner, core, tables, archived inputs and package versions."""
    files = {Path(__file__).resolve(), REFERENCE_PATH}
    files.update(p for p in (TAME / "tame_core").rglob("*")
                 if p.suffix in {".py", ".cu", ".cpp", ".h"})
    files.update(TAME.glob("axms/*_lut.txt"))
    for spec in REFERENCE["models"].values():
        for row in spec["rows"].values():
            for path, expected in row["sources"].items():
                file = TAME / path
                if sha(file) != expected:
                    raise RuntimeError(f"Archived reference changed: {file}")
                files.add(file)
    packages = {name: distribution(name).version for name in
                (*REFERENCE["packages"], "safetensors", "huggingface-hub")}
    for name, expected in REFERENCE["packages"].items():
        if packages[name].split("+")[0] != expected:
            raise RuntimeError(f"Wrong {name}: {packages[name]} != {expected}")
    return {"files": {str(p.relative_to(TAME)): sha(p)
                      for p in sorted(files)}, "packages": packages,
            "python": sys.version}


def compare(slug, axm, method, row):
    """Check printed accuracy and gamma, while retaining unrounded deltas."""
    spec = REFERENCE["models"][slug]
    expected = spec if axm == "exact" else spec["rows"][axm]
    mismatches, deltas = {}, {}
    keys = ("fp32", "ptq") if axm == "exact" else (method,)
    for key in keys:
        if key not in row:
            continue
        value = row[key]
        if not math.isfinite(value) or not 0 <= value <= 100:
            raise ValueError(f"Invalid {key} accuracy: {value}")
        printed = f"{value:.2f}"
        deltas[key] = value - float(expected[key])
        if printed != expected[key]:
            mismatches[key] = {"actual": printed, "paper": expected[key]}
    if method == "auto" and "gamma" in row:
        if row["gamma"] != expected["gamma"]:
            mismatches["gamma"] = {"actual": row["gamma"],
                                   "paper": expected["gamma"]}
    return {"mismatches": mismatches, "deltas_vs_paper": deltas}


def result_path(output, slug, axm, method):
    """Give each independently resumable evaluation its own result file."""
    name = "exact" if axm == "exact" else f"{axm}-{method}"
    return output / "table2" / slug / f"{name}.json"


def read_result(output, slug, axm, method):
    """Return partial measurements or an empty row for a pending stage."""
    path = result_path(output, slug, axm, method)
    return json.loads(path.read_text()) if path.exists() else {}


def identity_sha256(identity):
    """Hash a source identity so each row records the code that measured it."""
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()).hexdigest()


def parse_only(values):
    """Map --only MODEL[/AXM] values to {model: AxMs}; None selects all."""
    if not values:
        return None
    selected = {}
    for value in values:
        slug, _, axm = value.partition("/")
        if slug not in REFERENCE["models"] or (axm and axm not in AXMS):
            raise ValueError(f"Unknown --only value: {value}")
        selected.setdefault(slug, set()).update([axm] if axm else AXMS)
    return {slug: [axm for axm in AXMS if axm in selected[slug]]
            for slug in REFERENCE["models"] if slug in selected}


def selected_stages(selected):
    """List the stages of a selection in campaign order.

    The CUDA preflight comes first. Each model runs its exact PTQ stage
    before its AxM stages, which load the PTQ checkpoint.
    """
    chosen = selected or {slug: list(AXMS) for slug in REFERENCE["models"]}
    stages = [("cuda", "", "")]
    for slug, axms in chosen.items():
        stages.append((slug, "exact", "ptq"))
        stages.extend((slug, axm, method) for axm in axms for method in METHODS)
    return stages


def render(output, job):
    """Publish accuracy and timing tables without interrupting table rows."""
    lines = ["# Full Table II reproduction", "",
             f"Updated: {now()}. Status: **{job['status']}**.",
             f"Current stage: **{job.get('stage', 'preflight')}**.",
             "Backend: LUT CUDA kernel; seed: **0**; full ImageNet val.",
             "", "TransAxx accuracy, runtime, and its no-compensation "
             "baseline are excluded. Accuracy must match the paper at two "
             "decimal places; selected gamma must match exactly.", "",
             "TAME time includes setup, five candidate fits and selection. "
             "Extra selected refitting and validation are separate. "
             "All timings are seconds.", "",
             f"Logs and row JSON: `table2/`. Scratch: "
             f"`{job.get('scratch', 'pending')}`.", ""]
    if job.get("only"):
        lines += [f"Selection (--only): {', '.join(job['only'])}.", ""]
    if job.get("error"):
        lines += [f"Error: `{job['error'].splitlines()[-1]}`", ""]
    if job.get("last_gpu_check"):
        lines += [f"Last GPU check: `{job['last_gpu_check']}`", ""]
    averages = {method: [] for method in METHODS}
    notes, finished = [], 0
    for slug, spec in REFERENCE["models"].items():
        baseline = read_result(output, slug, "exact", "ptq")
        finished += baseline.get("status") in FINISHED
        lines += [f"## {spec['label']} ({spec['pretrained_id']})", "",
                  "| Baseline | Measured % | Paper % | Status |",
                  "|---|---:|---:|---|"]
        for key in ("fp32", "ptq"):
            measured = (f"{baseline[key]:.3f}" if key in baseline
                        else "pending")
            lines.append(f"| {key} | {measured} | {spec[key]} | "
                         f"{baseline.get('status', 'pending')} |")
        lines += ["", "| AxM | Gamma | TAME % | Gamma=0 % | "
                  "Scale-only % | Bias-only % | Status |",
                  "|---|---:|---:|---:|---:|---:|---|"]
        rows = {}
        for axm in AXMS:
            rows[axm] = {m: read_result(output, slug, axm, m)
                         for m in METHODS}
            values, statuses = [], []
            for method, row in rows[axm].items():
                finished += row.get("status") in FINISHED
                values.append(f"{row[method]:.3f}" if method in row
                              else "pending")
                statuses.append(f"{method}: {row.get('status', 'pending')}")
                if method in row:
                    averages[method].append(row[method])
            gamma = rows[axm]["auto"].get("gamma", "—")
            lines.append("| " + " | ".join(
                [axm, gamma, *values, "; ".join(statuses)]) + " |")
        lines += ["", "| AxM | TAME | Paper TAME | Selected refit | "
                  "Auto val | Gamma=0 total | Scale total | Bias total |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for axm in AXMS:
            auto = rows[axm]["auto"]
            timings = [auto.get(k) for k in
                       ("tame_seconds", "refit_seconds", "validation_seconds")]
            timings.insert(1, spec["rows"][axm]["tame_seconds"])
            timings += [rows[axm][m].get("total_seconds")
                        for m in ("gamma0", "scale", "bias")]
            lines.append("| " + " | ".join(
                [axm] + [f"{v:.3f}" if v is not None else "—"
                         for v in timings]) + " |")
        lines += ["", f"FP32 seconds: {baseline.get('fp32_seconds', '—')}; "
                  f"PTQ seconds: {baseline.get('ptq_seconds', '—')}; "
                  f"exact validation seconds: "
                  f"{baseline.get('validation_seconds', '—')}.", ""]
        for row in [baseline] + [r for methods in rows.values()
                                 for r in methods.values()]:
            label = f"{spec['label']}/{row.get('axm', '')}/{row.get('method', '')}"
            if row.get("status") == "running":
                notes.append(f"- {label}: {row.get('phase', 'starting')}; "
                             f"{row.get('validation_progress', '')}.")
            if row.get("mismatches"):
                notes.append(f"- {label}: `{json.dumps(row['mismatches'])}`.")
            if row.get("error"):
                notes.append(f"- {label}: `{row['error'].splitlines()[-1]}`.")
            if row.get("reused_from"):
                notes.append(f"- {label}: reused fresh {row['reused_from']}; "
                             "no additional fitting or validation.")
    lines += ["## Arithmetic means", "",
              "| Method | Measured % | Paper % | Completed values |",
              "|---|---:|---:|---:|"]
    for method, values in averages.items():
        measured = f"{sum(values)/12:.3f}" if len(values) == 12 else "pending"
        lines.append(f"| {method} | {measured} | "
                     f"{REFERENCE['means'][method]} | {len(values)}/12 |")
    times = [read_result(output, slug, axm, "auto").get("tame_seconds")
             for slug in REFERENCE["models"] for axm in AXMS]
    if all(value is not None for value in times):
        lines += ["", f"Mean TAME runtime: **{sum(times)/12:.3f} s** "
                  "(paper: 79 s)."]
    lines += ["", f"Finished stages: **{finished}/52**.", "",
              "## Notes and differences", "", *(notes or ["None so far."])]
    temporary = output / f".TABLE_II_full.{threading.get_ident()}.md.tmp"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(output / "TABLE_II_full.md")


def map_samples(dataset, samples):
    """Resolve ordered archive paths and reject duplicates or class drift."""
    from torch.utils.data import Subset

    if dataset.classes != samples["classes"]:
        raise ValueError("Archived class mapping differs from ImageFolder")
    indices = {str(Path(path).relative_to(dataset.root)): i
               for i, (path, _label) in enumerate(dataset.samples)}
    ordered = samples["fit"] + samples["selection"]
    if len(set(ordered)) != len(ordered):
        raise ValueError("Fitting and selection images overlap or repeat")
    try:
        fitting = [indices[p] for p in samples["fit"]]
        selection = [indices[p] for p in samples["selection"]]
    except KeyError as error:
        raise ValueError(f"Archived image is missing: {error}") from error
    return Subset(dataset, fitting), Subset(dataset, selection)


def prepare_assets(output, job, *, models=None):
    """Verify dataset inventories and prepare pinned offline model weights.

    models: the model slugs to prepare (default: all). An output folder keeps
    the assets of its first run; later runs must select models it covers.
    """
    from huggingface_hub import hf_hub_download
    from torchvision.datasets import ImageFolder
    from tame_core.axgemm.gemm import resolve_lut

    scratch = Path(job["scratch"])
    previous = output / "table2/assets.json"
    assets = {"models": {}, "datasets": {}, "files": {}}
    for label in ("train", "val"):
        root = Path(job[label + "_dir"])
        dataset = ImageFolder(root)
        files = sorted(Path(p) for p, _ in dataset.samples)
        inventory = "\n".join(
            f"{p.relative_to(root)} {p.stat().st_size}" for p in files)
        identity = {"count": len(files), "classes": dataset.classes,
                    "inventory_sha256": hashlib.sha256(
                        inventory.encode()).hexdigest()}
        expected = REFERENCE["datasets"][label]
        if (identity["count"] != expected["count"]
                or len(dataset.classes) != expected["classes"]
                or identity["inventory_sha256"] != expected["inventory_sha256"]):
            raise RuntimeError(f"ImageNet {label} inventory differs")
        assets["datasets"][label] = identity
        if label == "train":
            training = dataset
    if assets["datasets"]["train"]["classes"] != assets["datasets"]["val"]["classes"]:
        raise RuntimeError("Training and validation labels differ")
    for slug, spec in REFERENCE["models"].items():
        if models is not None and slug not in models:
            continue
        job.update(stage=f"preparing {slug} pretrained weights")
        pin = spec["weights"]
        file = Path(hf_hub_download(
            spec["pretrained_config"]["hf_hub_id"], pin["filename"],
            revision=pin["revision"], cache_dir=os.environ.get(
                "HF_HUB_CACHE", str(scratch / "hub"))))
        if sha(file) != pin["sha256"]:
            raise RuntimeError(f"{slug} pretrained weight hash differs")
        assets["models"][slug] = {"weights": str(file),
                                   "revision": pin["revision"]}
        assets["files"][str(file)] = pin["sha256"]
        for axm in AXMS:
            sources = spec["rows"][axm]["sources"]
            sample = next(p for p in sources if p.endswith("/samples.json"))
            samples = json.loads((TAME / sample).read_text())
            if (len(samples["fit"]) != REFERENCE["fit_samples"]
                    or len(samples["selection"]) != REFERENCE["selection_samples"]):
                raise RuntimeError("Archived calibration sizes differ")
            map_samples(training, samples)
    for axm in AXMS:
        # The widest ViT projection input is 3072 (fc2 of the base models).
        if 3072 * resolve_lut(axm).cpu._tame_lut_bound > 2**31 - 1:
            raise RuntimeError(f"{axm} exceeds the ViT int32 accumulation bound")
    if previous.exists():
        old = json.loads(previous.read_text())
        if old["datasets"] != assets["datasets"] or any(
                old["models"].get(slug) != entry
                for slug, entry in assets["models"].items()):
            raise RuntimeError("Prepared assets changed or lack this "
                               "--only selection; use a fresh --output")
        return old
    write_json(previous, assets)
    return assets


def scale_only(moments, _gamma=0.0):
    """Fit the archived no-intercept regression, with beta fixed to zero."""
    import torch
    from tame_core.calibration import Correction

    if not moments.count:
        raise ValueError("Cannot fit scale-only without samples")
    degenerate = moments.mean_approx_sq.abs() < 1e-8
    denominator = torch.where(degenerate, torch.ones_like(
        moments.mean_approx_sq), moments.mean_approx_sq)
    scale = torch.where(degenerate, torch.ones_like(denominator),
                        moments.mean_cross / denominator)
    return Correction(scale, torch.zeros_like(scale))


def cuda_check():
    """Compare the CUDA LUT GEMM with small int32 LUT sums for every AxM."""
    import torch
    from tame_core.axgemm.gemm import approximate_gemm, resolve_lut

    torch.manual_seed(123)
    with torch.no_grad():
        for axm in AXMS:
            lut = resolve_lut(axm)
            table = lut.cpu[:256 * 258].reshape(256, 258)[:, :256].int()
            for depth in (31, 384, 3072):
                a = torch.randint(-127, 128, (3, depth), dtype=torch.int8)
                b = torch.randint(-127, 128, (depth, 7), dtype=torch.int8)
                expected = table[a.long()[:, :, None] + 128,
                                 b.long()[None, :, :] + 128].sum(
                                     dim=1, dtype=torch.int32)
                actual = approximate_gemm(a.cuda(), b.cuda(), lut)
                if not torch.equal(actual.cpu().int(), expected):
                    raise RuntimeError(f"{axm} CUDA oracle mismatch at K={depth}")


def worker(output, slug, axm, method):
    """Run native CLI PTQ or calibration and save progress even on failure."""
    import timm
    import torch
    from torch.utils.data import DataLoader
    from tame_core.axgemm.gemm import _ApproxGemm
    from tame_core.axm_layer import ViTAxMLayer
    from tame_core.calibration import Moments
    from tame_core.checkpoint import load_calibrated
    from tame_core.vit import main as cli, util

    job = json.loads((output / "table2/job.json").read_text())
    assets = json.loads((output / "table2/assets.json").read_text())
    spec = REFERENCE["models"].get(slug)
    path = (output / "table2/cuda.json" if slug == "cuda" else
            result_path(output, slug, axm, method))
    row = {"model": slug, "axm": axm, "method": method,
           "status": "running", "started_utc": now(),
           "axm_gemm_calls": 0,
           "source_identity_sha256": identity_sha256(
               job.get("source_identity"))}
    started = time.monotonic()

    def save(**updates):
        """Publish completed metrics and the active phase atomically."""
        row.update(updates, updated_utc=now())
        if "phase" in updates:
            row["phase_started_utc"] = now()
        if slug != "cuda":
            row.update(compare(slug, axm, method, row))
        write_json(path, row)

    native_gemm = _ApproxGemm.apply

    def counted_gemm(*args):
        """Count approximate GEMM calls without changing their computation."""
        row["axm_gemm_calls"] += 1
        return native_gemm(*args)

    save(phase="loading verified inputs")
    try:
        cli.setup_seed(REFERENCE["seed"])
        cli.setup_precision()
        with ExitStack() as active:
            active.enter_context(patch.object(_ApproxGemm, "apply", counted_gemm))
            if slug == "cuda":
                save(gpu=torch.cuda.get_device_name(), torch_cuda=torch.version.cuda)
                cuda_check()
                save(status="verified", phase="finished",
                     total_seconds=time.monotonic() - started)
                return
            model_dir = Path(job["scratch"]) / slug
            model_dir.mkdir(exist_ok=True)
            checkpoint = model_dir / "ptq.pt"
            native_create = timm.create_model
            native_load = cli.load_model
            native_accuracy = cli.accuracy
            native_loader = util.DataLoader
            smoke_inputs, smoke_logits = None, None
            fitting_start, refit_start = None, None
            candidates = 0

            def create_model(name, *args, **kwargs):
                """Load pinned local weights while retaining native timm logic."""
                if name != spec["id"]:
                    raise ValueError(f"Unexpected model: {name}")
                kwargs["pretrained_cfg_overlay"] = {
                    "file": assets["models"][slug]["weights"],
                    "hf_hub_id": None, "custom_load": False}
                model = native_create(spec["pretrained_id"], *args, **kwargs)
                for key in ("input_size", "mean", "std", "crop_pct",
                            "crop_mode", "interpolation"):
                    actual = model.pretrained_cfg.get(key)
                    expected = spec["pretrained_config"][key]
                    if isinstance(actual, tuple):
                        actual = list(actual)
                    if actual != expected:
                        raise RuntimeError(f"Preprocessing differs: {key}")
                return model

            def observed_loader(*args, **kwargs):
                """Report image counts while using the native DataLoader."""
                loader = native_loader(*args, **kwargs)
                total = len(loader.dataset)

                class ProgressLoader:
                    """Keep the original batches and their random-seed draws."""

                    def __iter__(self):
                        """Report progress after each native batch is consumed."""
                        seen = 0
                        for batch in loader:
                            yield batch
                            seen += len(batch[0])
                            if total == 50000:
                                save(validation_progress=f"{seen}/{total} images")

                return ProgressLoader()

            def measured_accuracy(model, *args, **kwargs):
                """Time native full validation and save a checkpoint smoke input."""
                nonlocal smoke_logits
                torch.cuda.synchronize()
                if axm != "exact":
                    save(refit_seconds=time.monotonic() - refit_start)
                elif fitting_start is not None:
                    save(ptq_seconds=time.monotonic() - fitting_start)
                save(phase="full ImageNet validation")
                start = time.monotonic()
                value = native_accuracy(model, *args, **kwargs)
                torch.cuda.synchronize()
                key = "ptq" if axm == "exact" else method
                save(**{key: value,
                        "validation_seconds": time.monotonic() - start})
                if smoke_inputs is not None:
                    with torch.no_grad():
                        model.cuda()
                        smoke_logits = model(smoke_inputs.cuda()).cpu()
                        model.cpu()
                return value

            def load_model(name, *, pretrained):
                """Evaluate FP32 before PTQ, preserving archived RNG sequencing."""
                nonlocal fitting_start
                model = native_load(name, pretrained=pretrained)
                if pretrained:
                    save(phase="FP32 full ImageNet validation")
                    torch.cuda.synchronize()
                    start = time.monotonic()
                    value = native_accuracy(model, job["val_dir"],
                                            batch_size=256,
                                            device=torch.device("cuda"))
                    torch.cuda.synchronize()
                    save(fp32=value, fp32_seconds=time.monotonic() - start,
                         phase="PTQ sampling and quantization")
                    fitting_start = time.monotonic()
                return model

            def calibration_splits(folder, model, *, fit, selection=0, seed=0):
                """Supply the archived samples at the CLI's data boundary."""
                from torch.utils.data import Subset

                dataset = util.image_dataset(folder, model)
                if seed != 0:
                    raise ValueError("Table II requires seed 0")
                if axm == "exact":
                    if fit != 128 or selection:
                        raise ValueError("Table II requires 128 PTQ images")
                    # A shuffled loader draws its seed after FP32 evaluation.
                    # Sampling integer indices reproduces those draws without
                    # materializing prefetched images that PTQ never consumes.
                    indices = next(iter(DataLoader(
                        range(len(dataset)), batch_size=128, shuffle=True,
                        num_workers=0))).tolist()
                    identities = [str(Path(dataset.samples[i][0]).relative_to(
                        dataset.root)) for i in indices]
                    save(ptq_samples=identities)
                    return Subset(dataset, indices), Subset(dataset, [])
                sources = spec["rows"][axm]["sources"]
                file = next(p for p in sources if p.endswith("/samples.json"))
                samples = json.loads((TAME / file).read_text())
                fitting, held_out = map_samples(dataset, samples)
                if fit != len(fitting) or selection not in (0, len(held_out)):
                    raise ValueError("Unexpected CLI calibration sizes")
                save(samples_sha256=sha(TAME / file))
                return fitting, held_out

            active.enter_context(patch.object(timm, "create_model", create_model))
            active.enter_context(patch.object(cli, "load_model", load_model))
            active.enter_context(patch.object(cli, "calibration_splits",
                                               calibration_splits))
            active.enter_context(patch.object(cli, "accuracy", measured_accuracy))
            active.enter_context(patch.object(util, "DataLoader", observed_loader))
            common = ["--model", spec["id"], "--train-dir", job["train_dir"],
                      "--val-dir", job["val_dir"], "--seed", "0"]
            if axm == "exact":
                cli.main(["ptq", *common, "--output", str(checkpoint)])
                save(ptq_checkpoint_sha256=sha(checkpoint))
            else:
                baseline = read_result(output, slug, "exact", "ptq")
                if sha(checkpoint) != baseline["ptq_checkpoint_sha256"]:
                    raise RuntimeError("PTQ checkpoint changed")
                native_candidate = cli._candidate
                native_calibrate = cli.calibrate
                native_selection = cli.selection_score
                destination = model_dir / f"{axm}-{method}"
                gamma = {"auto": "auto", "gamma0": "0", "scale": "0",
                         "bias": "inf"}[method]

                def candidate(*args, **kwargs):
                    """End paper timing before the extra chosen-model refit."""
                    nonlocal candidates, refit_start, smoke_inputs
                    candidates += 1
                    smoke_inputs = args[1][:2].clone()
                    if candidates == (6 if method == "auto" else 1):
                        torch.cuda.synchronize()
                        if method == "auto":
                            save(tame_seconds=time.monotonic() - tame_start)
                        refit_start = time.monotonic()
                    return native_candidate(*args, **kwargs)

                def calibrate(*args, **kwargs):
                    """Show each native candidate fit without replacing traversal."""
                    label = "selected refit" if refit_start else "candidate fit"
                    save(phase=f"{label}, gamma={kwargs['gamma']}")
                    return native_calibrate(*args, **kwargs)

                def selection_score(*args, **kwargs):
                    """Preserve native selection arithmetic and publish its scores."""
                    save(phase=f"selection {candidates}/5")
                    value = native_selection(*args, **kwargs)
                    row.setdefault("selection_scores", {})[
                        REFERENCE["gammas"][candidates - 1]] = value
                    save()
                    return value

                active.enter_context(patch.object(cli, "_candidate", candidate))
                active.enter_context(patch.object(cli, "calibrate", calibrate))
                active.enter_context(patch.object(cli, "selection_score",
                                                   selection_score))
                if method == "scale":
                    active.enter_context(patch.object(Moments, "solve", scale_only))
                torch.cuda.synchronize()
                tame_start = time.monotonic()
                cli.main(["calibrate", *common, "--checkpoint", str(checkpoint),
                          "--lut", axm, "--output", str(destination),
                          "--fit-samples", "256", "--selection-samples", "1024",
                          "--gamma", gamma])
                report = json.loads((destination / "report.json").read_text())
                save(gamma=str(report["gamma"]).removesuffix(".0"),
                     ptq_checkpoint_sha256=sha(checkpoint),
                     phase="checkpoint restoration smoke check")
                model = cli.load_model(spec["id"], pretrained=False)
                cli.prepare_model(model)
                load_calibrated(destination / "calibrated.pt", model, ViTAxMLayer)
                with torch.no_grad():
                    model.cuda()
                    restored = model(smoke_inputs.cuda()).cpu()
                    model.cpu()
                if not torch.equal(restored, smoke_logits):
                    raise RuntimeError("Restored checkpoint changes logits")
                if not row["axm_gemm_calls"]:
                    raise RuntimeError(
                        "AxM evaluation did not use the approximate GEMM")
                save(restored_checkpoint_logits_equal=True)
                (destination / "calibrated.pt").unlink()
        save(status="mismatch" if row["mismatches"] else "verified",
             phase="finished", finished_utc=now(),
             total_seconds=time.monotonic() - started)
    except BaseException:
        save(status="failed", error=traceback.format_exc(),
             finished_utc=now(), total_seconds=time.monotonic() - started)
        raise


def wait_for_gpu(output, job):
    """Poll the selected physical GPU every five minutes while occupied."""
    selected = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not selected or "," in selected:
        raise ValueError("Set CUDA_VISIBLE_DEVICES to one GPU, e.g. 0")
    command = ["nvidia-smi", "-i", selected, "--format=csv,noheader,nounits"]
    while True:
        try:
            utilization = subprocess.check_output(
                command + ["--query-gpu=utilization.gpu"], text=True,
                timeout=30).strip()
            processes = subprocess.check_output(
                command + ["--query-compute-apps=pid"], text=True,
                timeout=30).strip()
            job["last_gpu_check"] = {"at": now(), "utilization": utilization,
                                     "compute_pids": processes}
            if utilization == "0" and not processes:
                return
        except (subprocess.SubprocessError, OSError) as error:
            job["last_gpu_check"] = {"at": now(), "error": str(error)}
        job.update(status="waiting", stage="waiting for idle GPU")
        write_json(output / "table2/job.json", job)
        time.sleep(300)


def reuse_auto(output, slug, axm, method):
    """Reuse only a newly measured automatic endpoint with identical math."""
    if method not in {"gamma0", "bias"}:
        return False
    auto = read_result(output, slug, axm, "auto")
    endpoint = "0" if method == "gamma0" else "inf"
    if auto.get("status") not in {"verified", "mismatch"}:
        return False
    if auto.get("gamma") != endpoint:
        return False
    row = {"model": slug, "axm": axm, "method": method,
           method: auto["auto"], "gamma": endpoint,
           "reused_from": f"{axm}-auto.json", "total_seconds": 0.0,
           "ptq_checkpoint_sha256": auto["ptq_checkpoint_sha256"],
           "source_identity_sha256": auto.get("source_identity_sha256"),
           "finished_utc": now()}
    row.update(compare(slug, axm, method, row))
    row["status"] = "mismatch" if row["mismatches"] else "verified"
    write_json(result_path(output, slug, axm, method), row)
    return True


def main(argv=None):
    """Supervise resumable GPU workers and refresh the report in background."""
    import fcntl

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-dir", type=Path,
                        default=os.environ.get("TAME_IMAGENET_TRAIN") or None,
                        help="ImageNet training subset (ImageFolder layout)")
    parser.add_argument("--val-dir", type=Path,
                        default=os.environ.get("TAME_IMAGENET_VAL") or None,
                        help="ImageNet validation set (ImageFolder layout)")
    parser.add_argument("--output", type=Path, default=TAME / "tests/reproduce")
    parser.add_argument("--only", action="append", default=[],
                        metavar="MODEL[/AXM]",
                        help="run only these rows (repeatable)")
    parser.add_argument("--_model", default="", help=argparse.SUPPRESS)
    parser.add_argument("--_axm", default="", help=argparse.SUPPRESS)
    parser.add_argument("--_method", default="", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    selected = parse_only(args.only)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    job_path = output / "table2/job.json"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    if args._model:
        os.environ["HF_HUB_OFFLINE"] = "1"
        worker(output, args._model, args._axm, args._method)
        return
    job_path.parent.mkdir(parents=True, exist_ok=True)
    identity = source_identity()
    digest = identity_sha256(identity)

    def finished(slug, axm, method):
        """Return True for a finished stage of this source; else run it."""
        path = (output / "table2/cuda.json" if slug == "cuda" else
                result_path(output, slug, axm, method))
        if not path.exists():
            return False
        previous = json.loads(path.read_text())
        if slug == "cuda" and previous["status"] == "failed":
            raise RuntimeError("Previous CUDA kernel preflight failed")
        if previous["status"] not in FINISHED:
            return False
        if previous.get("source_identity_sha256") != digest:
            raise RuntimeError(f"{path} comes from a different source; "
                               "use a fresh --output")
        return True

    stages = selected_stages(selected)
    pending = [stage for stage in stages if not finished(*stage)]
    if all(slug == "cuda" for slug, _, _ in pending):
        pending = []  # the CUDA preflight only guards pending GPU work
    if pending and not (args.train_dir and args.val_dir):
        raise ValueError("Pending stages need ImageNet: give --train-dir and "
                         "--val-dir, or set TAME_IMAGENET_TRAIN and "
                         "TAME_IMAGENET_VAL")
    lock = (job_path.parent / "supervisor.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError("A supervisor already owns this output directory") from None
    settings = {"train_dir": str(args.train_dir.resolve()) if args.train_dir else None,
                "val_dir": str(args.val_dir.resolve()) if args.val_dir else None,
                "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "runtime_environment": {key: os.environ.get(key) for key in
                    ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "CUDA_HOME",
                     "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE")}}
    if job_path.exists():
        job = json.loads(job_path.read_text())
        # Settings matter only while stages are pending; a finished output
        # renders from any shell (no ImageNet variables, another GPU).
        if job["source_identity"] != identity or (pending and any(
                job.get(k) != v for k, v in settings.items())):
            lock.close()
            raise RuntimeError("Source/settings changed; use a fresh --output")
    else:
        job = {"created_utc": now(), "source_identity": identity,
               "scratch": tempfile.mkdtemp(prefix="tame-table2-full-"),
               **settings}
    job.update(pid=os.getpid(), status="preparing", error=None, only=args.only)
    write_json(job_path, job)
    render(output, job)
    stopped = threading.Event()

    def heartbeat():
        """Keep the Markdown current during long downloads and GPU waits."""
        while not stopped.wait(15):
            render(output, job)

    reporter = threading.Thread(target=heartbeat, daemon=True)
    reporter.start()
    try:
        if pending:
            prepare_assets(output, job, models=list(selected or REFERENCE["models"]))
        for slug in selected or REFERENCE["models"]:
            if not any(s == slug and a != "exact" for s, a, _ in pending):
                continue  # no pending AxM stage loads this PTQ checkpoint
            baseline = read_result(output, slug, "exact", "ptq")
            if baseline.get("status") in {"verified", "mismatch"}:
                checkpoint = Path(job["scratch"]) / slug / "ptq.pt"
                if not checkpoint.exists() or sha(checkpoint) != baseline[
                        "ptq_checkpoint_sha256"]:
                    raise RuntimeError(f"{slug} PTQ checkpoint changed or disappeared")
        for slug, axm, method in pending:
            path = (output / "table2/cuda.json" if slug == "cuda" else
                    result_path(output, slug, axm, method))
            if slug != "cuda" and axm != "exact":
                baseline = read_result(output, slug, "exact", "ptq")
                if baseline.get("status") not in {"verified", "mismatch"}:
                    write_json(path, {"status": "blocked", "axm": axm,
                                      "method": method, "error": "PTQ failed",
                                      "source_identity_sha256": digest})
                    continue
                if reuse_auto(output, slug, axm, method):
                    continue
            if source_identity() != identity:
                raise RuntimeError("Source changed during campaign")
            wait_for_gpu(output, job)
            job.update(status="running", stage=f"{slug}/{axm}/{method}")
            job.setdefault("started_utc", now())
            command = [sys.executable, "-u", str(Path(__file__).resolve()),
                       "--output", str(output), "--_model", slug,
                       "--_axm", axm, "--_method", method]
            attempt = len(list(path.parent.glob(f"{path.stem}.attempt-*.log"))) + 1
            log_path = path.with_name(f"{path.stem}.attempt-{attempt}.log")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            job.update(command=command, log=str(log_path))
            with log_path.open("w") as log:
                process = subprocess.Popen(command, stdout=log,
                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                job["worker_pid"] = process.pid
                write_json(job_path, job)
                process.wait()
            job["worker_pid"] = None
            if process.returncode and not path.exists():
                write_json(path, {"status": "failed", "axm": axm,
                                  "method": method, "error": f"See {log_path}",
                                  "source_identity_sha256": digest})
            if slug == "cuda" and process.returncode:
                raise RuntimeError(f"CUDA kernel preflight failed: {log_path}")
            write_json(job_path, job)
        rows = [read_result(output, slug, axm, method)
                for slug in REFERENCE["models"]
                for axm, method in [("exact", "ptq")] + [
                    (a, m) for a in AXMS for m in METHODS]]
        if source_identity() != identity:
            raise RuntimeError("Source changed during final measurement")
        means = {}
        for method in METHODS:
            values = [read_result(output, slug, axm, method).get(method)
                      for slug in REFERENCE["models"] for axm in AXMS]
            if all(value is not None for value in values):
                value = sum(values) / 12
                means[method] = {"accuracy": value,
                    "paper": REFERENCE["means"][method],
                    "matches": f"{value:.2f}" == REFERENCE["means"][method]}
        complete = (all(row.get("status") == "verified"
                        and row.get("source_identity_sha256") == digest
                        for row in rows)
                    and len(means) == len(METHODS)
                    and all(value["matches"] for value in means.values()))
        chosen = selected is not None and all(
            read_result(output, slug, axm, method).get("status") == "verified"
            for slug, axm, method in stages if slug != "cuda")
        job.update(status="reproduced" if complete else
                   "selection verified" if chosen else "needs investigation",
                   stage="finished", finished_utc=now())
        job["means"] = means
    except BaseException:
        job.update(status="failed", error=traceback.format_exc(),
                   finished_utc=now())
        raise
    finally:
        stopped.set()
        reporter.join()
        write_json(job_path, job)
        render(output, job)
        lock.close()


if __name__ == "__main__":
    main()
