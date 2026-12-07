# TAME: Training-Free Approximate Multiplier Error Compensation for Transformer Accelerators

This repository implements **TAME**, a training-free technique that
compensates the errors of approximate multipliers (AxMs) in transformer
accelerators. Existing methods recover the accuracy of vision transformers
(ViTs) by AxM-aware retraining, which is too expensive for large language
models (LLMs). TAME instead fits a **scale** $\alpha$ and a **bias** $\beta$
for every output channel of a linear layer, so that $\alpha A + \beta$ maps
the approximate accumulator $A$ to the exact one. The fit is a regularized
closed-form regression on a small calibration set, without gradients or
weight updates. TAME then folds $\alpha$ into the existing weight
quantization scale and $\beta$ into an integer bias $B$, so the accelerator
runs TAME with the arithmetic it already has.

<img src="docs/overview.png" alt="Block-wise offline calibration and conceptual inference datapath of TAME" width="100%">

*Fig. 1 of the paper. Fire icons mark active calibration, and snowflake
icons mark fixed blocks or parameters. The real datapath is integer-based,
as Sec. IV describes.*

The repository holds the Python package, the six multipliers, the scripts
that reproduce Tables II and III of the paper and the RTL of the systolic
array in Sec. IV. For details, please refer to the paper.

[Chang Meng, Xiangfei Hu, Yuyang Ye, and Nirvana Meratnia, "*TAME:
Training-Free Approximate Multiplier Error Compensation for Transformer
Accelerators*," in Design, Automation & Test in Europe Conference &
Exhibition (DATE), 2027.](docs/Meng_Hu_Ye_Meratnia_TAME%20Training-Free%20Approximate%20Multiplier%20Error%20Compensation%20for%20Transformer%20Accelerators_v0.pdf)

TODO(release): arXiv link and DATE 2027 DOI.

## Overview

TAME starts from a model with signed 8-bit weights and activations (W8A8)
after post-training quantization (PTQ). The table maps the paper to the
code.

| Paper | Code |
|---|---|
| Sec. II, approximate GEMM | `tame_core/axgemm/gemm.py`, `tame_core/axgemm/cuda/signed_lut_gemm.cu` |
| Eq. 1, compensated accumulator $\alpha A + \beta$ | `Correction` in `tame_core/calibration.py` |
| Eqs. 2 and 3, least-squares fit | `Moments.update` and `Moments.solve` with $\gamma = 0$ |
| Eqs. 4 and 5, regularized fit with $\lambda = \gamma \cdot \operatorname{median} \operatorname{Var}$ | `Moments.solve` |
| Sec. III-B, block-sequential calibration | `calibrate` in `tame_core/llm/calibration.py` and `tame_core/vit/calibration.py` |
| Sec. III-C, choice of $\gamma$ | `_run_calibration` in `tame_core/llm/main.py` and `tame_core/vit/main.py` |
| Eq. 6, folding $\alpha$ and $\beta$ into the datapath | `fold_correction` in `tame_core/calibration.py`, `AxMLayerBase.forward` in `tame_core/axm_layer.py` |
| Eq. 7, rounding of the integer bias $B$ | `fold_correction` |
| Sec. IV-B, $B$ as the initial partial sum | `hardware/rtl/w8a8s_accum20b_ax/PE.v`, `Systolic_array.v` |
| Table I, the multipliers | `axms/`, `hardware/rtl/multipliers/` |
| Table II, ViTs on ImageNet | `tests/reproduce_table2_full.py`, with the ImageNet folders from `tests/build_imagenet.py` |
| Table III, LLMs | `tests/reproduce_table3_full.py` |
| W8A8 PTQ baselines | `tame_core/llm/ptq.py` with QuaRot and GPTQ, `tame_core/vit/ptq.py` with GPTAQ, `tame_core/ptq_math.py`, `tame_core/quantization.py` |

## Download

```bash
git clone https://github.com/changmg/TAME.git
cd TAME
```

## Dependencies & Build

TAME needs Linux, Python 3.10 or 3.11 and an NVIDIA GPU. PyTorch compiles
the CUDA kernel of the approximate GEMM on its first use, so a CUDA toolkit
with `nvcc` and a C++ compiler that `nvcc` supports must be installed. The
paper's runs used Python 3.11, CUDA 12.9 and GCC 11.4 on RTX 4090 GPUs. The
steps below recreate their Python environment from the repository root.

1. **CUDA toolkit.** Set the toolkit folder and the architecture of your GPU.
   ```bash
   export CUDA_HOME=/usr/local/cuda-12.9   # the folder of your CUDA toolkit
   export PATH="$CUDA_HOME/bin:$PATH"
   export TORCH_CUDA_ARCH_LIST=8.9         # 8.9 is the RTX 4090; use your GPU's value
   ```
2. **Python packages.** `requirements-paper.txt` pins every package, and
   PyTorch 2.3.0 from PyPI is the CUDA 12.1 build.
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements-paper.txt
   ```
3. **fast-hadamard-transform.** Only the LLM pipeline needs it, for its
   rotations.
   ```bash
   pip install --no-build-isolation "fast-hadamard-transform @ git+https://github.com/Dao-AILab/fast-hadamard-transform.git@4ea722e434e3d4f2a14522341959ebdbe62be2de"
   ```
4. **TAME.** Install the package without changing the pinned packages.
   ```bash
   pip install --no-deps -e .
   ```

Without the paper environment, `pip install -e '.[llm,vit,eval]'` installs
the same versions of the main packages, and its `eval` extra adds the pinned
lm-evaluation-harness that Table III uses for zero-shot accuracy. PyTorch
caches the compiled kernel in `TORCH_EXTENSIONS_DIR`, which defaults to
`~/.cache/torch_extensions`, and uses the first GPU it can see. Select a GPU
with `CUDA_VISIBLE_DEVICES`, for example `export CUDA_VISIBLE_DEVICES=1`.

## Project Structure

| Path | Purpose |
|---|---|
| `tame_core/` | The TAME package. Its top-level modules hold the calibration math, the AxM layers, the quantizers, the GPTQ math and the checkpoints that both pipelines share. |
| `tame_core/axgemm/` | The approximate GEMM and its CUDA lookup-table kernel. |
| `tame_core/llm/`, `tame_core/vit/` | The LLM and ViT pipelines, each with its W8A8 PTQ, block-sequential calibration and command line. |
| `axms/` | The six signed 8-bit multipliers as EvoApproxLib Verilog, Yosys BLIF and product tables (LUTs). |
| `tests/` | Unit tests, the runners of Tables II and III and the builder of the ImageNet folders. |
| `tests/reproduce/` | The reference data of the runners and their default output folder. |
| `hardware/rtl/` | Verilog of the processing element and the 8×8 systolic array of Sec. IV, the multipliers of Table I and a testbench. The synthesis scripts and the standard-cell library behind Table I are not part of this release. |
| `docs/` | The paper as a PDF and the figure of this README. |
| `requirements-paper.txt` | Every package version of the paper's runs. |

## Quick Start

Both pipelines run in two steps from the repository root. `ptq` builds a
fixed W8A8 checkpoint, and `calibrate` fits TAME for one multiplier on that
checkpoint and evaluates the result. For an LLM, the PTQ and calibration
data come from WikiText-2.

```bash
python -m tame_core.llm.main ptq \
  --model meta-llama/Llama-3.2-1B --output runs/llm-ptq.pt
python -m tame_core.llm.main calibrate \
  --model meta-llama/Llama-3.2-1B --checkpoint runs/llm-ptq.pt \
  --lut 1KV9 --output runs/llm-tame
```

Each LLM command prints a tokenizer warning that the token sequence is
longer than the model's maximum length. The warning is expected, because the
code tokenizes each WikiText-2 split as one document before it cuts the
split into windows of 2,048 tokens. For Llama-3.2-1B with 1KV9,
`report.json` gives $\gamma = 0$ and a WikiText-2 perplexity of 9.84, as in
Table III.

For a ViT, the PTQ and calibration images come from the ImageNet training
folder, and the reported accuracy comes from the validation folder.

```bash
python -m tame_core.vit.main ptq \
  --model deit_small_patch16_224.fb_in1k \
  --train-dir /data/imagenet/train --val-dir /data/imagenet/val \
  --output runs/vit-ptq.pt
python -m tame_core.vit.main calibrate \
  --model deit_small_patch16_224.fb_in1k --checkpoint runs/vit-ptq.pt \
  --train-dir /data/imagenet/train --val-dir /data/imagenet/val \
  --lut 1KV9 --output runs/vit-tame
```

- **`--lut`** takes a multiplier name or the path of a LUT file. The names
  are the five AxMs of the paper, `1KV9`, `1KVP`, `1KVQ`, `1L2H` and `1KX5`,
  and the exact multiplier `1KV6`. A LUT file uses the EvoApproxLib text
  format. After the line `LUT for approximate multiplier:`, it lists one line
  `a b product` for each of the 65,536 operand pairs with $a$ and $b$ in
  $[-128, 127]$.
- **`--gamma`** defaults to `auto`, which selects $\gamma$ on held-out
  calibration data. The LLM pipeline compares $\gamma = 0$ and
  $\gamma = \infty$ by perplexity on 128 held-out windows, and a tie goes to
  the smaller $\gamma$. The ViT pipeline compares $\gamma = 0$, 1, 3, 30 and
  $\infty$ by the number of correct predictions on 1,024 held-out training
  images, then by the cross-entropy and then by the smaller $\gamma$. A fixed
  value such as `--gamma 0` or `--gamma inf` skips the selection.

By default, the LLM pipeline fits on 128 windows of 2,048 tokens and the ViT
pipeline on 256 images. Calibration writes `report.json` and
`calibrated.pt` to the output folder. `calibrated.pt` holds the corrected
model with its weight quantizers, so it can be restored without the PTQ
checkpoint.

```python
import torch
from tame_core.checkpoint import load_calibrated
from tame_core.axm_layer import LLMAxMLayer
from tame_core.llm.ptq import prepare_model
from tame_core.llm.util import load_model

model = load_model("meta-llama/Llama-3.2-1B")
prepare_model(model, from_checkpoint=True, device=torch.device("cpu"))
load_calibrated("runs/llm-tame/calibrated.pt", model, LLMAxMLayer)
```

The `PTQDefaults` classes of `tame_core/llm/ptq.py` and `tame_core/vit/ptq.py`
fix the PTQ settings below. Both pipelines use signed W8A8 with MSE-based
weight clipping.

| Setting | LLM pipeline | ViT pipeline |
|---|---|---|
| Weights | GPTQ with damping 0.01, one scale per channel | GPTAQ with damping 0.1 and activation ordering, one scale per layer |
| Activations | QuaRot rotations, one scale per token, clipping at 0.9 | One scale per layer |
| PTQ data | 128 WikiText-2 windows | 128 ImageNet training images |
| Models | Llama and Qwen3 from Hugging Face | timm `VisionTransformer` models, which include DeiT. timm EVA models are rejected. |

## Reproducing Tables II and III

Each table has a runner in `tests/`, and both runners work the same way.

- Before it starts, a runner checks every input against its reference file
  in `tests/reproduce/`. These inputs are the package versions, model
  revisions, file hashes, sample lists and dataset inventories.
- It runs every row in a separate process, compares the results with the
  values in the reference file and writes a Markdown report every 15
  seconds.
- A rerun in the same output folder reuses the finished rows, so an
  interrupted run resumes where it stopped. If the source code, the inputs
  or the settings have changed, the runner stops and asks for a new output
  folder instead, which `--output DIR` sets.
- The Table III runner runs a failed row again. The Table II runner keeps
  failed stages, so delete the result file of a stage to run it again.
- The final status `reproduced` means that all rows are finished, come from
  the current source code and pass their checks against the reference.

TransAxx's columns of Table II come from TransAxx's own code, so the runner
does not reproduce them. On one RTX 4090, the rows of Table II take about
5 hours in total and the rows of Table III about 68 hours. Llama-2-7B takes
58 of these hours, about 8 hours per AxM row, mostly for its zero-shot
evaluation.

### Table III, LLMs

Table III uses Qwen3-0.6B-Base, Llama-3.2-1B and Llama-2-7B. The Llama models
are gated on Hugging Face, so accept Meta's license on both model pages and
log in with `hf auth login` before the first run.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python tests/reproduce_table3_full.py
```

The runner fetches the pinned models, WikiText-2 and the six zero-shot
tasks. It keeps its checkpoints and prepared data in a private temporary
folder, which `full/job.json` records. It waits until the selected GPU is
idle and then runs the 18 rows. The report
`tests/reproduce/TABLE_III_full.md` also lists the peak GPU memory of each
TAME fit, and `tests/reproduce/full/` holds the measurements, logs and
timings of each row.

Llama-2-7B sets the hardware needs of this table. In our runs, its AxM rows
used up to 42 GB of host RAM, during the TAME fits and at the start of the
zero-shot evaluation, and its exact row up to 28 GB. Its PTQ and calibrated
checkpoints take 13.5 GB of disk each. Plan for at least 48 GB of host RAM
and about 45 GB of free disk, of which the model weights take about 17 GB
and the checkpoints about 28 GB. The runner reads the weights from the
Hugging Face cache if they are there and otherwise downloads them into its
temporary folder. Python creates that folder under `TMPDIR`, so point
`TMPDIR` to a large disk if needed.

### Table II, ViTs

Table II needs ImageNet-1k in the usual layout with one folder per class.
PTQ and TAME use a fixed subset of 100,000 training images, and the
evaluation uses the 50,000 validation images. The images are not part of
this repository. Instead, `tests/reproduce/imagenet/subset100k_train.txt.gz`
lists the 100,000 training images with their sizes in bytes, and
`tests/build_imagenet.py` builds both folders.

```bash
# The subset, linked out of an extracted ILSVRC-2012 training set with one
# folder per class. Add --copy to copy the images instead.
python tests/build_imagenet.py train /data/ILSVRC2012/train /data/imagenet/subset100k/train
# The validation set, rebuilt from the Hugging Face dataset ILSVRC/imagenet-1k.
# The dataset is gated, so accept its terms on its page and run `hf auth login` first.
python tests/build_imagenet.py val /data/imagenet/val
# Compare an existing folder with the reference.
python tests/build_imagenet.py check train /data/imagenet/subset100k/train
```

The builder checks the size of every listed image before it writes
anything, and it stops with the names of the images that are missing or
have another size. It builds the validation folder from a pinned commit of
`ILSVRC/imagenet-1k`, checks its 14 shards by hash and keeps the original
JPEG files. The paper runs used an older copy of the validation set that no
longer exists, and its inventory differs from the Hugging Face copy. All
four ViTs still reach the same FP32 top-1 accuracy on both copies, to three
decimals, so the reference records the Hugging Face copy.

```bash
export TAME_IMAGENET_TRAIN=/data/imagenet/subset100k/train
export TAME_IMAGENET_VAL=/data/imagenet/val
CUDA_VISIBLE_DEVICES=0 python tests/reproduce_table2_full.py
```

`--train-dir` and `--val-dir` override the two variables. The runner checks
the file count, the classes and an inventory hash of both folders. The hash
covers the name and size of every file, so a missing, renamed or resized
image stops the runner before any GPU work. The runner first compares the
CUDA kernel with the LUTs. It then builds one PTQ checkpoint per model and,
for each multiplier, runs TAME, TAME with $\gamma = 0$, the scale-only fit
and the bias-only fit on the fitting and selection images listed in
`tests/reproduce/samples/`. The report is `tests/reproduce/TABLE_II_full.md`,
and the rows are in `tests/reproduce/table2/`.

## Citation

If you use TAME in your research, please cite the paper.

```bibtex
@inproceedings{meng2027tame,
  title     = {{TAME}: Training-Free Approximate Multiplier Error Compensation for Transformer Accelerators},
  author    = {Meng, Chang and Hu, Xiangfei and Ye, Yuyang and Meratnia, Nirvana},
  booktitle = {Design, Automation \& Test in Europe Conference \& Exhibition (DATE)},
  year      = {2027}
}
```

TODO(release): add the arXiv identifier and the DOI to this entry.

## Acknowledgment

- The weight clipping search and its defaults follow
  [GPTQ](https://github.com/IST-DASLab/gptq), which is under the Apache-2.0
  License.
- The asymmetric PTQ solver and the ViT traversal build on
  [GPTAQ](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ).
- The LLM rotations follow [QuaRot](https://github.com/spcl/QuaRot), whose
  Hadamard matrices trace to
  [QuIP#](https://github.com/Cornell-RelaxML/quip-sharp).
- The CUDA Hadamard transforms use
  [fast-hadamard-transform](https://github.com/Dao-AILab/fast-hadamard-transform).
- The multipliers come from
  [EvoApproxLib](https://github.com/ehw-fit/evoapproxlib), Copyright 2018
  EHW@FIT, Faculty of Information Technology, Brno University of
  Technology. The exact multiplier of Table I was generated with GenMul,
  whose copyright lines stay in its banner. Both are under the MIT License,
  whose text is in `LICENSE`.
- The tiling of the CUDA kernel follows the SGEMM tutorial
  [How_to_optimize_in_GPU](https://github.com/Liu-xiandong/How_to_optimize_in_GPU),
  which is under the Apache-2.0 License.

The code in this repository reimplements the methods of GPTQ, GPTAQ and
QuaRot and the tiling of the SGEMM tutorial.
