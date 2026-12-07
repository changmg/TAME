"""ViT model loading and ImageNet calibration helpers.

Data protocol of the CLI (python -m tame_core.vit.main), with the image
counts of the paper (Sec. V-B):
  fit images        256 images of the training subset (TAME fit), and
  selection images  1,024 further training images (gamma selection),
                    both drawn by one seeded permutation, so they are disjoint;
  PTQ images        the first 128 images of that permutation (GPTAQ);
  evaluation        the 50,000 validation images in ImageFolder (class-sorted)
                    order, batches of 256.
Every image gets the pretrained model's own evaluation transform (timm).

The paper's Table II runs chose their images differently. Fit and
selection images came from archived lists (samples.json of the paper's runs),
and the 128 PTQ images were the first batch of a shuffled DataLoader drawn
after the FP32 evaluation. tests/reproduce_table2_full.py replaces
calibration_splits to reproduce exactly those images; counts, transforms and
evaluation are as above.
"""

import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset


# Supported vision transformer models.
def load_model(name: str, *, pretrained: bool):
    """Create a supported DeiT or ViT at its ImageNet resolution.

    pretrained=False builds the architecture only (TAME loads all weights
    from the PTQ checkpoint).
    """
    import timm

    model = timm.create_model(name, pretrained=pretrained)
    if isinstance(model, timm.models.Eva):
        raise ValueError("timm EVA models are not supported by TAME")
    if not isinstance(model, timm.models.VisionTransformer):
        raise ValueError("TAME ViT supports timm VisionTransformer models only")
    model.eval()
    return model


def projection_groups(model, *, wrapped: bool) -> tuple[tuple[str, ...], ...]:
    """Return the dependency order of each block's quantized projections."""
    import timm

    if isinstance(model, timm.models.Eva):
        raise ValueError("timm EVA models are not supported by TAME")
    suffix = ".module" if wrapped else ""
    groups = (("attn.qkv",), ("attn.proj",),
              ("mlp.fc1",), ("mlp.fc2",))
    return tuple(tuple(name + suffix for name in group) for group in groups)

# ImageNet calibration and evaluation.
def image_dataset(path: str | Path, model):
    """Build the evaluation transform expected by the pretrained ViT.

    Uses timm's data config of the model (resize, center crop, normalization)
    for both training and validation images; no augmentation.
    """
    from timm.data import resolve_data_config
    from timm.data.transforms_factory import create_transform
    from torchvision.datasets import ImageFolder

    folder = Path(path)
    if not folder.is_dir():
        raise FileNotFoundError(f"ImageNet directory is missing: {folder}")
    transform = create_transform(
        **resolve_data_config({}, model=model), is_training=False)
    return ImageFolder(folder, transform)


def calibration_splits(path: str | Path, model, *, fit: int,
                       selection: int = 0, seed: int = 0):
    """Choose disjoint fixed ImageNet training images for fit and selection.

    One permutation of the training folder, from a CPU generator seeded with
    `seed`: images order[:fit] fit TAME, order[fit:fit + selection] select
    gamma. With the same seed, PTQ (fit=128) takes the first 128 of the same
    permutation, i.e. half of TAME's 256 fit images. (The paper's Table II
    runs used archived images instead; see the module docstring.)
    """
    dataset = image_dataset(path, model)
    if fit <= 0 or selection < 0 or fit + selection > len(dataset):
        raise ValueError("ImageNet calibration split is too small")
    order = torch.randperm(len(dataset),
                           generator=torch.Generator().manual_seed(seed))
    fitting = Subset(dataset, order[:fit].tolist())
    held_out = Subset(dataset, order[fit:fit + selection].tolist())
    return fitting, held_out


def images_from_subset(dataset, *, batch_size: int = 128) -> torch.Tensor:
    """Materialize a nonempty calibration subset in dataset order on CPU."""
    if len(dataset) == 0:
        raise ValueError("Calibration subset must be nonempty")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=4)
    return torch.cat([images for images, _ in loader], dim=0)


@torch.no_grad()
def accuracy(model, path: str | Path, *, batch_size: int = 256,
             device: torch.device) -> float:
    """Evaluate top-1 ImageNet accuracy over the complete validation folder.

    Returns the percentage of correct top-1 predictions. Batches follow the
    folder order (no shuffling), which fixes the per-batch A8 scales
    (see AxMLayerBase.forward in axm_layer.py).
    """
    loader = DataLoader(image_dataset(path, model), batch_size=batch_size,
                        shuffle=False, num_workers=4)
    model.to(device).eval()
    correct = total = 0
    for images, labels in loader:
        predictions = model(images.to(device)).argmax(-1).cpu()
        correct += int((predictions == labels).sum())
        total += labels.numel()
    model.cpu()
    return 100 * correct / total


@torch.no_grad()
def selection_score(model, subset, *,
                    device: torch.device) -> tuple[int, float]:
    """Score a nonempty subset by correct count and finite cross-entropy.

    Returns (number of correct top-1 predictions, mean cross-entropy), over
    batches of 128 in subset order. main.py ranks gamma candidates by the
    count first, then by the cross-entropy.
    """
    if len(subset) == 0:
        raise ValueError("Selection subset must be nonempty")
    loader = DataLoader(subset, batch_size=128, shuffle=False,
                        num_workers=4)
    model.to(device).eval()
    correct = total = 0
    cross_entropy = 0.0
    try:
        for images, labels in loader:
            logits = model(images.to(device))
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite selection logits")
            labels = labels.to(device)
            correct += int((logits.argmax(-1) == labels).sum())
            total += labels.numel()
            cross_entropy += float(torch.nn.functional.cross_entropy(
                logits, labels, reduction="sum"))
        mean_cross_entropy = cross_entropy / total
        if not math.isfinite(mean_cross_entropy):
            raise ValueError("Non-finite selection score")
        return correct, mean_cross_entropy
    finally:
        model.cpu()
