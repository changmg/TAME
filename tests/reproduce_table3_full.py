"""Reproduce all Table III LLM rows and publish a report every 15 seconds.

Run from the repository root with CUDA_VISIBLE_DEVICES=<one GPU> and
PYTHONPATH=. (the folder that holds tame_core). Options:
--output (default: tests/reproduce beside this file) and --only MODEL[/AXM]
(repeatable) to run a subset. A selected model's exact row always runs
first, because it writes the PTQ checkpoint that its AxM rows load.
To split the table across GPUs, give each process its own --output and
--only, then copy the full/<model>/ folders into one output and run it
without --only: finished rows are reused only if they come from the same
source, and the report is rendered without preparing assets or a GPU.
Checkpoints and downloaded data live in a private /tmp directory, recorded in
full/job.json. Completed stages resume only with identical source, assets,
and settings.
"""

# The zero-shot protocol follows the archived GPTAQ-based experiments:
# https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ
# Task definitions and evaluation come from the pinned EleutherAI harness:
# https://github.com/EleutherAI/lm-evaluation-harness

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import gc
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
REFERENCE_PATH = TAME / "tests/reproduce/table3_full_reference.json"
REFERENCE = json.loads(REFERENCE_PATH.read_text())
TASKS = REFERENCE["tasks"]
AXMS = tuple(REFERENCE["models"]["qwen3-0.6b-base"]["rows"])
TIMINGS = ("ptq_seconds", "raw_ppl_seconds", "tame_seconds",
           "refit_seconds", "ppl_seconds", "zero_shot_seconds",
           "total_seconds")


def configure_caches(scratch):
    """Keep downloaded data, imported metrics, and compiled modules in /tmp."""
    os.environ.update({
        "HF_DATASETS_CACHE": str(scratch / "datasets-cache"),
        "HF_MODULES_CACHE": str(scratch / "modules"),
        "HF_EVALUATE_CACHE": str(scratch / "evaluate"),
        "HF_METRICS_CACHE": str(scratch / "metrics"),
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_DISABLE_XET": "1",
    })


def now():
    """Return UTC timestamps for saved results and progress."""
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    """Atomically save finite JSON so the supervisor never reads half a row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    """Hash cached weights and data without loading entire files into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha(value):
    """Hash token or parameter bytes independently of torch serialization."""
    import torch

    data = value.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(data.tobytes()).hexdigest()


def source_identity():
    """Pin runner, core, LUT, reference, package, and harness task versions."""
    files = [Path(__file__).resolve(), REFERENCE_PATH]
    files.extend(p for p in (TAME / "tame_core").rglob("*")
                 if p.suffix in {".py", ".cu", ".cpp", ".h"})
    files.extend((TAME / "axms").glob("*_lut.txt"))
    harness = distribution("lm_eval")
    direct = json.loads(harness.read_text("direct_url.json") or "{}")
    commit = direct.get("vcs_info", {}).get("commit_id")
    if commit != REFERENCE["harness_commit"]:
        raise RuntimeError(f"Wrong lm-eval commit: {commit}")
    task_root = Path(harness.locate_file("lm_eval/tasks"))
    return {
        "files": {str(p.relative_to(TAME)): sha(p) for p in sorted(files)},
        "packages": {name: distribution(name).version for name in
                     ("torch", "transformers", "datasets", "lm_eval",
                      "fast-hadamard-transform", "numpy", "pyarrow")},
        "harness_commit": commit,
        "task_files": {str(p.relative_to(task_root)): sha(p)
                       for p in sorted(task_root.rglob("*"))
                       if p.suffix in {".yaml", ".py"}},
    }


def compare(slug, row):
    """Compare available numbers at paper precision, retaining full deltas."""
    expected = REFERENCE["models"][slug]["rows"][row["axm"]]
    mismatches, deltas = {}, {}
    for key in ("raw_ppl", "ppl"):
        if key not in row or expected[key] is None:
            continue
        value = row[key]
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite {key}: {value}")
        printed = (f"{value:.1e}" if "e" in expected[key]
                   else f"{value:.2f}")
        deltas[key] = value - float(expected[key])
        if printed != expected[key]:
            mismatches[key] = {"actual": printed, "paper": expected[key]}
    if "gamma" in row and row["gamma"] != expected["gamma"]:
        mismatches["gamma"] = {
            "actual": row["gamma"], "paper": expected["gamma"]}
    for task, value in row.get("accuracy", {}).items():
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid {task} accuracy: {value}")
        printed = f"{100 * value:.2f}"
        deltas[task + "_percentage_points"] = (
            100 * value - float(expected["accuracy"][task]))
        if printed != expected["accuracy"][task]:
            mismatches[task] = {
                "actual": printed, "paper": expected["accuracy"][task]}
    return {"mismatches": mismatches, "deltas_vs_paper": deltas}


def identity_sha256(identity):
    """Hash a source identity so each row records the code that measured it."""
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()).hexdigest()


def parse_only(values):
    """Map --only MODEL[/AXM] values to {model: rows}; None selects all rows.

    A selected model always includes its exact row, which writes the PTQ
    checkpoint that the model's AxM rows load.
    """
    if not values:
        return None
    selected = {}
    for value in values:
        slug, _, axm = value.partition("/")
        if slug not in REFERENCE["models"] or (axm and axm not in AXMS):
            raise ValueError(f"Unknown --only value: {value}")
        rows = selected.setdefault(slug, {AXMS[0]})
        rows.update([axm] if axm else AXMS)
    return {slug: [axm for axm in AXMS if axm in selected[slug]]
            for slug in REFERENCE["models"] if slug in selected}


def render(output, job):
    """Refresh readable PPL, accuracy, and timing tables from saved rows."""
    rows = {}
    for slug in REFERENCE["models"]:
        for axm in AXMS:
            path = output / "full" / slug / f"{axm}.json"
            rows[slug, axm] = json.loads(path.read_text()) if path.exists() else {}
    finished = sum(r.get("status") in {"verified", "measured", "mismatch"}
                   for r in rows.values())
    lines = ["# Full Table III reproduction", "",
             f"Updated: {now()}. Status: **{job['status']}**. "
             f"Finished rows: **{finished}/18**.",
             f"Current stage: **{job.get('stage', 'preflight')}**.",
             "Backend: LUT CUDA kernel; one GPU worker at a time.", "",
             "Qwen3 must match the paper's printed numbers. "
             "Unrounded measurements remain in the row JSON files. "
             "Llama-3.2 and Llama-2 differences are reported without exact "
             "equality.", "",
             "Times are seconds. TAME includes setup, fitting and selection "
             "for both gamma candidates; PTQ, the extra selected-model "
             "refit, and final evaluation are recorded separately.", "",
             f"Logs and machine-readable results: `full/`. "
             f"Temporary weights/data: `{job.get('scratch', 'pending')}`.", ""]
    if job.get("only"):
        lines += [f"Selection (--only): {', '.join(job['only'])}.", ""]
    if job.get("error"):
        lines += [f"Error: {job['error']}", ""]
    if job.get("started_utc"):
        elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(
            job["started_utc"])).total_seconds()
        lines += [f"Wall time since first GPU run: **{elapsed:.0f} s**.", ""]
    for slug, spec in REFERENCE["models"].items():
        lines += [f"## {spec['id']}", "",
                  "| AxM | Gamma | Raw PPL | PPL | Paper PPL | Delta PPL | Status |",
                  "|---|---:|---:|---:|---:|---:|---|"]
        for axm in AXMS:
            r = rows[slug, axm]
            expected = spec["rows"][axm]
            delta = r.get("deltas_vs_paper", {}).get("ppl")
            lines.append(
                f"| {axm} | {r.get('gamma', '—')} | "
                f"{r.get('raw_ppl', '—')} | {r.get('ppl', 'pending')} | "
                f"{expected['ppl']} | "
                f"{delta if delta is not None else '—'} | "
                f"{r.get('status', 'pending')}: {r.get('phase', '')} |")
        lines += ["", "| AxM | PIQA % | HellaSwag % | ARC-E % | ARC-C % | WinoG. % | BoolQ % | Mean % |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for axm in AXMS:
            accuracy = rows[slug, axm].get("accuracy", {})
            values = [f"{100 * accuracy[t]:.2f}" if t in accuracy
                      else "pending" for t in TASKS + ["acc_avg"]]
            lines.append("| " + " | ".join([axm] + values) + " |")
        lines += ["", "| AxM | PTQ | Raw PPL | TAME | Extra refit | Final PPL | Zero-shot | Total | Paper TAME | TAME peak GPU GB (allocated / reserved) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for axm in AXMS:
            r = rows[slug, axm]
            values = [f"{r[t]:.3f}" if t in r else "—" for t in TIMINGS]
            paper_time = spec["rows"][axm]["tame_seconds"]
            peak = (f"{r['tame_peak_gpu_allocated_bytes'] / 1e9:.2f} / "
                    f"{r['tame_peak_gpu_reserved_bytes'] / 1e9:.2f}"
                    if "tame_peak_gpu_reserved_bytes" in r else "—")
            lines.append("| " + " | ".join(
                [axm] + values + [str(paper_time or "—"), peak]) + " |")
            if r.get("status") == "running":
                elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(
                    r["phase_started_utc"])).total_seconds()
                lines += ["", f"{axm}: **{r['phase']}**, "
                          f"{elapsed:.0f} s elapsed in this phase."]
            if r.get("mismatches"):
                lines += ["", f"{axm} differences: "
                          f"`{json.dumps(r['mismatches'])}`."]
            if r.get("error"):
                lines += ["", f"{axm} error: `{r['error'].splitlines()[-1]}`."]
        lines.append("")
    # The heartbeat and stage updates use separate temporary files.
    temporary = output / f".TABLE_III_full.{threading.get_ident()}.md.tmp"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(output / "TABLE_III_full.md")


def prepare_assets(output, job, *, models=None):
    """Prepare pinned models, token windows, and offline benchmark datasets.

    models: the model slugs to prepare (default: all). One output folder
    keeps one asset set, so a later run must not need other models.
    """
    import datasets
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE
    from transformers import AutoTokenizer
    from tame_core.axgemm.gemm import resolve_lut
    from tame_core.llm.util import training_windows

    scratch = Path(job["scratch"])
    assets_path = output / "full/assets.json"
    if assets_path.exists():
        assets = json.loads(assets_path.read_text())
        if assets["reference_sha256"] != sha(REFERENCE_PATH):
            raise RuntimeError("Prepared assets use a different reference")
        if any(not Path(p).is_file() or sha(Path(p)) != digest
               for p, digest in assets["files"].items()):
            raise RuntimeError("Prepared assets changed or disappeared")
        missing = set(models or REFERENCE["models"]) - set(assets["models"])
        if missing:
            raise RuntimeError(f"Prepared assets lack {sorted(missing)}; "
                               "use a fresh --output for this --only")
        return assets
    assets = {"scratch": str(scratch), "reference_sha256": sha(REFERENCE_PATH),
              "models": {}, "datasets": {}, "files": {}}
    for axm in AXMS[1:]:
        # The widest projection input is 11008 (Llama-2-7B down_proj).
        if resolve_lut(axm).cpu._tame_lut_bound * 11008 > 2**31 - 1:
            raise RuntimeError(f"{axm} exceeds the 7B int32 accumulation bound")
    wiki = {}
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    caches = [home / "datasets", Path(os.environ["HF_DATASETS_CACHE"])]
    for split, digest in REFERENCE["wikitext_arrow_sha256"].items():
        matches = [p for cache in caches
                   for p in cache.rglob(f"wikitext-{split}.arrow")
                   if sha(p) == digest]
        if not matches:
            data = datasets.load_dataset(
                "Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
            matches = [Path(data.cache_files[0]["filename"])]
            if sha(matches[0]) != digest:
                raise RuntimeError(f"WikiText {split} Arrow hash differs")
        assets["files"][str(matches[0])] = digest
        wiki[split] = datasets.Dataset.from_file(str(matches[0]))
    for slug, spec in REFERENCE["models"].items():
        if models is not None and slug not in models:
            continue
        job.update(stage=f"preparing {slug} tokens")
        render(output, job)
        folder = "models--" + spec["id"].replace("/", "--")
        roots = [Path(HF_HUB_CACHE)]
        snapshots = [root / folder / "snapshots" / spec["revision"]
                     for root in roots]
        snapshot = next((p for p in snapshots
                         if (p / "config.json").is_file()), None)
        if snapshot is None:
            snapshot = Path(snapshot_download(
                spec["id"], revision=spec["revision"],
                cache_dir=str(scratch / "hub")))
        tokenizer = AutoTokenizer.from_pretrained(snapshot, use_fast=False)
        tokens = {split: tokenizer(
            "\n\n".join(data["text"]), return_tensors="pt").input_ids
                  for split, data in wiki.items()}
        samples = spec["samples"]
        fitting, selection = training_windows(
            tokens["train"], length=REFERENCE["sequence_length"],
            fit=128, selection=128, seed=REFERENCE["seed"])
        identities = {
            "train_tokens_sha256": tensor_sha(tokens["train"]),
            "fitting_tokens_sha256": tensor_sha(torch.cat(fitting, dim=1)),
            "selection_tokens_sha256": tensor_sha(torch.cat(selection, dim=1)),
        }
        if any(samples[k] != v for k, v in identities.items()):
            raise RuntimeError(f"{slug} token/window hashes differ")
        if tensor_sha(tokens["test"]) != spec["test_tokens_sha256"]:
            raise RuntimeError(f"{slug} test token hash differs")
        for label, windows in (("fit", fitting), ("selection", selection)):
            for window, start in zip(windows, samples[label + "_start_indices"]):
                if not torch.equal(window, tokens["train"][
                        :, start:start + REFERENCE["sequence_length"]]):
                    raise RuntimeError(f"{slug} {label} start differs: {start}")
        model_dir = scratch / slug
        model_dir.mkdir(exist_ok=True)
        torch.save(tokens, model_dir / "tokens.pt")
        assets["models"][slug] = {
            "snapshot": str(snapshot), "tokens": str(model_dir / "tokens.pt")}
        for path in sorted(snapshot.iterdir()):
            if path.is_file():
                assets["files"][str(path)] = sha(path)
        assets["files"][str(model_dir / "tokens.pt")] = sha(
            model_dir / "tokens.pt")
    for task, spec in REFERENCE["datasets"].items():
        job.update(stage=f"preparing zero-shot dataset: {task}")
        render(output, job)
        data = {}
        for split in ("train", "validation", "test"):
            file = Path(hf_hub_download(
                spec["repo"], f"{spec['folder']}/{split}/0000.parquet",
                repo_type="dataset", revision=spec["revision"],
                cache_dir=str(scratch / "hub")))
            assets["files"][str(file)] = sha(file)
            data[split] = datasets.Dataset.from_parquet(str(file))
        if len(data[spec["evaluation_split"]]) != spec["evaluation_count"]:
            raise RuntimeError(f"Incomplete {task} evaluation split")
        destination = scratch / "datasets" / task
        datasets.DatasetDict(data).save_to_disk(str(destination))
        for file in destination.rglob("*"):
            if file.is_file():
                assets["files"][str(file)] = sha(file)
        assets["datasets"][task] = str(destination)
    # Warm the harness's imported metric dependencies without opening CUDA.
    subprocess.run(
        [sys.executable, "-c", "from lm_eval.tasks import initialize_tasks; "
         "initialize_tasks()"], check=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    write_json(assets_path, assets)
    return assets


def wait_for_gpu(output, job):
    """Wait for the selected physical GPU to be idle without console reports."""
    selected = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not selected or "," in selected:
        raise ValueError("Set CUDA_VISIBLE_DEVICES to one GPU, e.g. 0")
    command = ["nvidia-smi", "-i", selected,
               "--format=csv,noheader,nounits"]
    confirmations = 0
    while True:
        try:
            utilization = subprocess.check_output(
                command + ["--query-gpu=utilization.gpu"], text=True,
                timeout=30).strip()
            processes = subprocess.check_output(
                command + ["--query-compute-apps=pid"], text=True,
                timeout=30).strip()
            job["last_gpu_check"] = {
                "at": now(), "utilization": utilization,
                "compute_pids": processes}
            if utilization == "0" and not processes:
                confirmations += 1
                if confirmations == 2:
                    return
                continue
        except (subprocess.SubprocessError, OSError) as error:
            job["last_gpu_check"] = {"at": now(), "error": str(error)}
        confirmations = 0
        job.update(status="waiting", stage="waiting for idle GPU")
        write_json(output / "full/job.json", job)
        # Keep the report alive during the five-minute polling interval.
        for _ in range(20):
            render(output, job)
            time.sleep(15)


def zero_shot(model, snapshot, slug, assets, row, save):
    """Run the archived harness on the actual model with its head untied."""
    import datasets
    import lm_eval
    import torch
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import initialize_tasks
    from transformers import AutoTokenizer

    prepared = {task: datasets.load_from_disk(path)
                for task, path in assets["datasets"].items()}
    original_loader = datasets.load_dataset

    def load_dataset(path, name=None, *args, **kwargs):
        """Supply pinned local data while leaving harness task logic intact."""
        for task, spec in REFERENCE["datasets"].items():
            if (path, name) == (spec["legacy_path"], spec["config"]):
                if args or kwargs.get("split") is not None:
                    raise ValueError("Unexpected benchmark split request")
                return prepared[task]
        return original_loader(path, name, *args, **kwargs)

    head = model.lm_head.module.weight
    before = (tensor_sha(model.model.embed_tokens.weight), tensor_sha(head))
    tied = model.config.tie_word_embeddings
    model.config.tie_word_embeddings = False
    batch = REFERENCE["models"][slug]["accuracy_batch_size"]
    tokenizer = AutoTokenizer.from_pretrained(snapshot, use_fast=False)
    started = time.monotonic()
    try:
        model.to("cuda")
        initialize_tasks()
        wrapped = HFLM(pretrained=model, tokenizer=tokenizer,
                       batch_size=batch)
        after = (tensor_sha(model.model.embed_tokens.weight), tensor_sha(
            model.lm_head.module.weight))
        if before != after:
            raise RuntimeError("HFLM changed embedding/output-head weights")
        # Exact baselines were archived task by task. AxM rows used one call
        # for all tasks; keeping that grouping preserves padded batch shapes.
        groups = [[task] for task in TASKS] if row["axm"] == "exact" else [TASKS]
        row["accuracy"], row["task_results"] = {}, {}
        with torch.no_grad(), patch.object(datasets, "load_dataset", load_dataset):
            for group in groups:
                save(phase="zero-shot: " + ", ".join(group))
                measured = lm_eval.simple_evaluate(
                    wrapped, tasks=group, num_fewshot=0, batch_size=batch,
                    limit=None, use_cache=None, log_samples=False,
                    write_out=False)
                for task in group:
                    result = measured["results"][task]
                    row["task_results"][task] = result
                    value = (result["acc_norm,none"] if "acc_norm,none" in result
                             else result["acc,none"])
                    if not math.isfinite(value) or not 0 <= value <= 1:
                        raise ValueError(f"Invalid {task} accuracy: {value}")
                    row["accuracy"][task] = value
                save()
        row["accuracy"]["acc_avg"] = sum(
            row["accuracy"][task] for task in TASKS) / len(TASKS)
        if before != (tensor_sha(model.model.embed_tokens.weight),
                      tensor_sha(model.lm_head.module.weight)):
            raise RuntimeError("Zero-shot evaluation changed model weights")
        save(zero_shot_seconds=time.monotonic() - started,
             accuracy_batch_size=batch, num_fewshot=0)
    finally:
        model.config.tie_word_embeddings = tied
        model.cpu()


def worker(output, slug, axm):
    """Measure one row through the real CLI and persist progress on errors."""
    import torch
    from tame_core.axgemm.gemm import _ApproxGemm
    from tame_core.axm_layer import LLMAxMLayer
    from tame_core.checkpoint import load_calibrated, load_ptq
    from tame_core.llm import main as cli
    from tame_core.llm.ptq import prepare_model
    from tame_core.llm.util import load_model, perplexity, test_windows
    from tame_core.quantization import find_layers

    spec = REFERENCE["models"][slug]
    assets = json.loads((output / "full/assets.json").read_text())
    job = json.loads((output / "full/job.json").read_text())
    scratch = Path(job["scratch"])
    model_dir = scratch / slug
    checkpoint = model_dir / "ptq.pt"
    path = output / "full" / slug / f"{axm}.json"
    row = {"model": spec["id"], "axm": axm, "status": "running",
           "started_utc": now(), "axm_gemm_calls": 0,
           "source_identity_sha256": identity_sha256(
               job.get("source_identity"))}
    started = time.monotonic()

    def save(**updates):
        """Expose completed measurements and the active phase to the parent."""
        updated = {**row, **updates, "updated_utc": now()}
        if "phase" in updates:
            updated["phase_started_utc"] = now()
        updated.update(compare(slug, updated))
        write_json(path, updated)
        row.update(updated)

    native_gemm = _ApproxGemm.apply

    def counted_gemm(*args):
        """Count approximate GEMM calls without changing their computation."""
        row["axm_gemm_calls"] += 1
        return native_gemm(*args)

    save(phase="loading verified inputs")
    try:
        cli.setup_seed(REFERENCE["seed"])
        cli.setup_precision()
        tokens = torch.load(assets["models"][slug]["tokens"], weights_only=True)
        snapshot = assets["models"][slug]["snapshot"]
        test = test_windows(tokens["test"], length=2048)
        common = ["--model", snapshot, "--seqlen", "2048", "--seed", "0"]
        with ExitStack() as active:
            active.enter_context(patch.object(_ApproxGemm, "apply", counted_gemm))
            active.enter_context(patch.object(
                cli, "token_ids", side_effect=lambda _name, *, split: tokens[split]))
            if axm == "exact":
                # Every exact row checks the kernel on its own GPU, so each
                # process of a split campaign (--only) runs these checks.
                from tame_core.axgemm.gemm import approximate_gemm, resolve_lut

                save(phase="CUDA LUT-oracle checks for all five AxMs")
                for name in AXMS[1:]:
                    lut = resolve_lut(name)
                    table = lut.cpu[:256 * 258].reshape(256, 258)[:, :256]
                    for depth in (31, 4096, 11008):
                        a = torch.randint(-127, 128, (3, depth), dtype=torch.int8)
                        b = torch.randint(-127, 128, (depth, 8), dtype=torch.int8)
                        products = table[(a.long() + 128)[:, :, None],
                                         (b.long() + 128)[None, :, :]]
                        expected = products.int().sum(dim=1).float()
                        actual = approximate_gemm(a.cuda(), b.cuda(), lut)
                        if not torch.equal(actual.cpu(), expected):
                            raise RuntimeError(f"{name} CUDA output differs")
                save(kernel_checks="passed: five AxMs, K=31/4096/11008")
                # These kernel checks do not count toward the row.
                row["axm_gemm_calls"] = 0
                save(phase="fresh W8A8 PTQ through LLM main()")
                ptq_start = time.monotonic()
                original_ppl = cli.perplexity

                def exact_ppl(model, windows, **kwargs):
                    """Separate PTQ setup from the CLI's exact PPL evaluation."""
                    save(ptq_seconds=time.monotonic() - ptq_start,
                         phase="exact baseline PPL")
                    start = time.monotonic()
                    value = original_ppl(model, windows, **kwargs)
                    save(ppl=value, ppl_seconds=time.monotonic() - start)
                    return value

                with patch.object(cli, "perplexity", exact_ppl):
                    cli.main(["ptq", *common, "--output", str(checkpoint)])
                model = load_model(snapshot)
                prepare_model(model, from_checkpoint=True,
                              device=torch.device("cuda"))
                quantizers = load_ptq(checkpoint, model)
                if len(quantizers) != spec["layers"] * 7:
                    raise RuntimeError("Incorrect PTQ projection count")
            else:
                args = ["calibrate", *common, "--checkpoint", str(checkpoint),
                        "--lut", axm, "--output", str(model_dir / axm),
                        "--gamma", "auto", "--fit-samples", "128",
                        "--selection-samples", "128"]
                save(phase="uncompensated PPL")
                model = cli._candidate(cli._parser(args), torch.device("cuda"))
                layers = find_layers(model, LLMAxMLayer)
                if len(layers) != spec["layers"] * 7:
                    raise RuntimeError("Incorrect AxM projection count")
                for layer in layers.values():
                    layer.use_appmult = True
                start = time.monotonic()
                raw = perplexity(model, test, device=torch.device("cuda"))
                save(raw_ppl=raw, raw_ppl_seconds=time.monotonic() - start)
                del model, layers
                gc.collect()
                torch.cuda.empty_cache()
                original_candidate = cli._candidate
                original_calibrate = cli.calibrate
                original_ppl = cli.perplexity
                candidates, passes = 0, 0
                # Peak GPU memory of the TAME phase (fits and selection).
                torch.cuda.reset_peak_memory_stats()
                tame_start = time.monotonic()
                refit_start = None

                def candidate(*args):
                    """End paper timing before the CLI rebuilds its chosen model."""
                    nonlocal candidates, refit_start
                    candidates += 1
                    if candidates == 3:
                        save(tame_seconds=time.monotonic() - tame_start,
                             tame_peak_gpu_allocated_bytes=(
                                 torch.cuda.max_memory_allocated()),
                             tame_peak_gpu_reserved_bytes=(
                                 torch.cuda.max_memory_reserved()))
                        refit_start = time.monotonic()
                    return original_candidate(*args)

                def calibrate(*args, **kwargs):
                    """Label each candidate fit and the additional chosen refit."""
                    label = "selected refit" if candidates == 3 else "candidate fit"
                    save(phase=f"{label}, gamma={kwargs['gamma']}")
                    return original_calibrate(*args, **kwargs)

                def measured_ppl(*args, **kwargs):
                    """Record selection scores separately from final test PPL."""
                    nonlocal passes
                    passes += 1
                    if passes == 3:
                        save(refit_seconds=time.monotonic() - refit_start,
                             phase="final test PPL")
                    else:
                        save(phase=f"selection PPL, candidate {passes}/2")
                    start = time.monotonic()
                    value = original_ppl(*args, **kwargs)
                    if passes == 3:
                        save(ppl=value, ppl_seconds=time.monotonic() - start)
                    else:
                        if not math.isfinite(value):
                            raise ValueError(f"Nonfinite selection PPL: {value}")
                        row.setdefault("selection_ppl", {})[
                            "0" if passes == 1 else "inf"] = value
                        save()
                    return value

                with patch.object(cli, "_candidate", candidate), \
                        patch.object(cli, "calibrate", calibrate), \
                        patch.object(cli, "perplexity", measured_ppl):
                    cli.main(args)
                report = json.loads((model_dir / axm / "report.json").read_text())
                save(gamma=str(report["gamma"]).removesuffix(".0"),
                     phase="restoring calibrated checkpoint")
                model = load_model(snapshot)
                prepare_model(model, from_checkpoint=True,
                              device=torch.device("cuda"))
                load_calibrated(model_dir / axm / "calibrated.pt",
                                model, LLMAxMLayer)
                restored = perplexity(model, test, device=torch.device("cuda"))
                if restored != row["ppl"]:
                    raise RuntimeError("Restored checkpoint changes PPL")
                save(restored_checkpoint_ppl=restored)
            zero_shot(model, snapshot, slug, assets, row, save)
            if axm != "exact" and not row["axm_gemm_calls"]:
                raise RuntimeError("AxM row did not use the approximate GEMM")
        save(ptq_checkpoint_sha256=sha(checkpoint))
        status = ("mismatch" if row["mismatches"] else "verified")
        if not spec["require_paper_match"]:
            status = "measured"
        save(status=status, phase="finished", finished_utc=now(),
             total_seconds=time.monotonic() - started)
        if axm != "exact":
            (model_dir / axm / "calibrated.pt").unlink()
    except BaseException:
        save(status="failed", error=traceback.format_exc(),
             total_seconds=time.monotonic() - started)
        raise


def main(argv=None):
    """Run resumable isolated workers while publishing a live Markdown report."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=TAME / "tests/reproduce")
    parser.add_argument("--only", action="append", default=[],
                        metavar="MODEL[/AXM]",
                        help="run only these rows (repeatable)")
    parser.add_argument("--_model", default="", help=argparse.SUPPRESS)
    parser.add_argument("--_axm", default="", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    selected = parse_only(args.only)
    rows_to_run = selected or {slug: list(AXMS) for slug in REFERENCE["models"]}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    job_path = output / "full/job.json"
    if job_path.exists():
        job = json.loads(job_path.read_text())
    else:
        assets_path = output / "full/assets.json"
        scratch = (json.loads(assets_path.read_text())["scratch"]
                   if assets_path.exists() else
                   tempfile.mkdtemp(prefix="tame-table3-full-"))
        job = {"status": "preparing", "created_utc": now(),
               "scratch": scratch}
    configure_caches(Path(job["scratch"]))
    if args._model:
        os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                          HF_EVALUATE_OFFLINE="1")
        worker(output, args._model, args._axm)
        return
    identity = source_identity()
    if job_path.exists():
        if job["source_identity"] != identity:
            raise RuntimeError("Source/settings changed; use a fresh --output")
    else:
        job["source_identity"] = identity
    digest = identity_sha256(identity)
    job.update(pid=os.getpid(), status="preparing", error=None, only=args.only)
    write_json(job_path, job)
    render(output, job)
    stopped = threading.Event()

    def heartbeat():
        """Refresh the report even during downloads and long CPU preparation."""
        while not stopped.wait(15):
            render(output, job)

    reporter = threading.Thread(target=heartbeat, daemon=True)
    reporter.start()
    try:
        def finished(slug, axm):
            """Return True for a reusable row of this source; else rerun it."""
            result_path = output / "full" / slug / f"{axm}.json"
            if not result_path.exists():
                return False
            old = json.loads(result_path.read_text())
            if old["status"] not in {"verified", "measured"}:
                return False
            if old.get("source_identity_sha256") != digest:
                raise RuntimeError(f"{result_path} comes from a different "
                                   "source; use a fresh --output")
            return True

        pending = [(slug, axm) for slug, axms in rows_to_run.items()
                   for axm in axms if not finished(slug, axm)]
        for slug in rows_to_run:
            if (any(s == slug and a != "exact" for s, a in pending)
                    and (slug, "exact") not in pending
                    and not (Path(job["scratch"]) / slug / "ptq.pt").exists()):
                # AxM rows load this model's PTQ checkpoint. A merged output
                # (new scratch) lacks it, so the exact row runs again first.
                pending.append((slug, "exact"))
        if pending:
            prepare_assets(output, job, models=list(rows_to_run))
            wait_for_gpu(output, job)
            job.update(status="running")
            job.setdefault("started_utc", now())
        for slug, axms in rows_to_run.items():
            for axm in axms:
                if (slug, axm) not in pending:
                    continue
                if source_identity() != identity:
                    raise RuntimeError("Source changed during the campaign")
                job.update(stage=f"{slug} / {axm}")
                write_json(job_path, job)
                command = [sys.executable, "-u", str(Path(__file__).resolve()),
                           "--output", str(output), "--_model", slug,
                           "--_axm", axm]
                log_path = output / "full" / slug / f"{axm}.log"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a") as log:
                    process = subprocess.Popen(
                        command, stdout=log, stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL)
                    job["worker_pid"] = process.pid
                    write_json(job_path, job)
                    while process.poll() is None:
                        render(output, job)
                        try:
                            process.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            pass
                job["worker_pid"] = None
                render(output, job)
                if process.returncode and axm == "exact":
                    raise RuntimeError(f"{slug} PTQ/baseline failed: {log_path}")
            model_rows = [output / "full" / slug / f"{axm}.json"
                          for axm in AXMS]
            if all(path.exists() and json.loads(path.read_text())["status"]
                   in {"verified", "measured"} for path in model_rows):
                checkpoint = Path(job["scratch"]) / slug / "ptq.pt"
                checkpoint.unlink(missing_ok=True)
        rows = [json.loads(p.read_text())
                for p in (output / "full").glob("*/*.json")]
        if source_identity() != identity:
            raise RuntimeError("Source changed during the final measurement")
        complete = (len(rows) == 18 and all(
            row["status"] in {"verified", "measured"}
            and row.get("source_identity_sha256") == digest for row in rows))
        chosen = selected is not None and all(
            finished(slug, axm) for slug, axms in rows_to_run.items()
            for axm in axms)
        job.update(status="reproduced" if complete else
                   "selection verified" if chosen else "needs investigation",
                   finished_utc=now(), stage="finished")
    except BaseException:
        job.update(status="failed", error=traceback.format_exc(),
                   finished_utc=now())
        raise
    finally:
        stopped.set()
        reporter.join()
        write_json(job_path, job)
        render(output, job)


if __name__ == "__main__":
    main()
