"""Build the two ImageNet folders that the Table II runner checks.

The runner (tests/reproduce_table2_full.py) accepts a folder only if its
inventory matches tests/reproduce/table2_full_reference.json: the sha256 of
the sorted "<class>/<file> <bytes>" lines of every image, the same rule as
inventory() below. ImageNet images are not redistributed here. Instead:

train  The paper's calibration subset: 100,000 images of the ILSVRC2012
       training set (55 to 140 per class), listed with their sizes in
       tests/reproduce/imagenet/subset100k_train.txt.gz. The builder links
       (or, with --copy, copies) the listed files out of an extracted
       official training set, laid out as <class>/<file>.JPEG (the layout of
       ILSVRC2012_img_train.tar after extracting each class archive). Every
       size is checked, so a source with re-encoded images is rejected by
       name before anything is written.

val    The 50,000 validation images, rebuilt from the Hugging Face dataset
       ILSVRC/imagenet-1k at the pinned commit below (14 parquet shards,
       sha256 checked). The dataset is gated: accept its terms on the
       dataset page and log in with `hf auth login` first. Each row keeps
       its original file name; its label indexes the sorted class list, as
       in torchvision's ImageFolder.

Usage (from the repository root):
  python tests/build_imagenet.py train IMAGENET_TRAIN_DIR OUT_DIR [--copy]
  python tests/build_imagenet.py val OUT_DIR [--download-dir DIR]
  python tests/build_imagenet.py check train|val DIR
Then set TAME_IMAGENET_TRAIN and TAME_IMAGENET_VAL to the two folders.
"""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys


TAME = Path(__file__).resolve().parents[1]
LIST = TAME / "tests/reproduce/imagenet/subset100k_train.txt.gz"
REFERENCE_PATH = TAME / "tests/reproduce/table2_full_reference.json"
# torchvision.datasets.folder.IMG_EXTENSIONS, compared case-insensitively.
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif",
                  ".tiff", ".webp")
HF_REPO = "ILSVRC/imagenet-1k"
HF_REVISION = "49e2ee26f3810fb5a7536bbf732a7b07389a47b5"
VALIDATION_SHARDS = {  # path in the dataset repo: (sha256, bytes)
    f"data/validation-{index:05d}-of-00014.parquet": (digest, size)
    for index, (digest, size) in enumerate((
        ("5c5ebbf7dacc851d646cf343bf12412adfb79992ae4b4f245a6ed7bd935b7e96", 479922797),
        ("eb6ded350ef050296dec56969998b4d2d51075439afd18a661ed5bc77fc46110", 484701821),
        ("6c3d792bd864876e4617b26d2918178aba5fde869f95b2d2d330583467e5683d", 471258806),
        ("b7f9d8ee5a265171ac245dbaa755b5621134fca5bcf510ad7203c6bcd8c11b9c", 477547459),
        ("507f5443ad75165b5747cd453c13c91309a0141c277301865ee882c9aa2b95cf", 477666614),
        ("0670d7fd838a6486da995ad4f0e09e4b4f5b56a129939dd04b18da1e88692b19", 476033225),
        ("1ede790d2c28fa6f24a6b94f84b8f35e56285c39dd08de48eef04ab1adc3cac0", 479594555),
        ("2721f55f6bff82dac74643a1dfb59b184c82c245f30548ddc86d2d14f174a920", 475711811),
        ("5fc969226a2a246906a8ff919e5be09df5448ba542f28208c43fb3ec87e84168", 476090886),
        ("3488c9aee81cef37c21e51f2264b9ceeb9f178ed5dd1d3231daad8423ebc6690", 470165919),
        ("1bc05111b2dbf6cfe1005c209158faff4a660a462620867cfeb8681add012719", 475451921),
        ("ec035e5b27ed626ed1f1988e60d76f341255b955c8b6485894669a4620112496", 471615473),
        ("423890b715450706dade408a2e2cf0485d769b93511658a5692285e60b6a62f7", 492972415),
        ("edeb352ae89966575738f5d7474c1a14b3bc0c275f4f39ed4d2b537b56c1cedc", 484360024),
    ))}
VALIDATION_NAME = re.compile(r"(ILSVRC2012_val_\d{8})")


def read_list(path=LIST):
    """Return the subset as [(class/file, bytes)], in the runner's order."""
    entries = []
    for line in gzip.decompress(Path(path).read_bytes()).decode().splitlines():
        name, size = line.rsplit(" ", 1)
        entries.append((name, int(size)))
    return entries


def inventory(root):
    """Return (images, classes, sha256) under the runner's inventory rule.

    The runner lists images through torchvision's ImageFolder: files with an
    image suffix one level below the class folders, sorted by path, links
    followed. Each line is "<class>/<file> <bytes>".
    """
    root = Path(root)
    files = sorted(p for p in root.glob("*/*")
                   if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())
    text = "\n".join(f"{p.relative_to(root)} {p.stat().st_size}"
                     for p in files)
    classes = {p.parent.name for p in files}
    return len(files), len(classes), hashlib.sha256(text.encode()).hexdigest()


def _fresh(output):
    """Return OUTPUT's temporary sibling; refuse an existing OUTPUT."""
    output = Path(output)
    if output.exists():
        raise SystemExit(f"{output} exists; choose a new folder")
    temporary = output.with_name(output.name + ".partial")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    return temporary


def build_train(source, output, entries, *, copy=False):
    """Link or copy the listed images from SOURCE into a new OUTPUT folder."""
    source = Path(source).resolve()
    missing, resized = [], []
    for name, size in entries:
        path = source / name
        if not path.is_file():
            missing.append(name)
        elif path.stat().st_size != size:
            resized.append(name)
    if missing or resized:
        lines = [f"{len(missing)} listed images are missing and "
                 f"{len(resized)} have a different size in {source}:"]
        lines += [f"  missing {n}" for n in missing[:10]]
        lines += [f"  resized {n}" for n in resized[:10]]
        raise SystemExit("\n".join(lines))
    temporary = _fresh(output)
    for name, _ in entries:
        target = temporary / name
        target.parent.mkdir(exist_ok=True)
        if copy:
            shutil.copyfile(source / name, target)
        else:
            os.symlink(source / name, target)
    temporary.rename(output)


def write_validation(shards, classes, output):
    """Write rows {"image": {"path", "bytes"}, "label"} as class/name.JPEG.

    shards: iterables of rows. classes: the sorted class folder names, which
    the integer labels index. Stops at a row without its original name or
    with a repeated name, and then writes nothing.
    """
    temporary = _fresh(output)
    seen = set()
    try:
        for rows in shards:
            for row in rows:
                match = VALIDATION_NAME.search(row["image"].get("path") or "")
                if match is None:
                    raise SystemExit("A validation row lacks its original "
                                     "file name; the shards are not the "
                                     "pinned ones")
                stem = match.group(1)
                if stem in seen:
                    raise SystemExit(f"Repeated validation image {stem}")
                seen.add(stem)
                target = temporary / classes[row["label"]] / f"{stem}.JPEG"
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(row["image"]["bytes"])
    except BaseException:
        shutil.rmtree(temporary)
        raise
    temporary.rename(output)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def build_validation(output, download_dir=None):
    """Download the pinned shards, check them, and write the folder."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    paths = []
    for name, (digest, size) in VALIDATION_SHARDS.items():
        print(f"downloading {name}", flush=True)
        path = Path(hf_hub_download(HF_REPO, name, repo_type="dataset",
                                    revision=HF_REVISION,
                                    cache_dir=download_dir))
        if path.stat().st_size != size or _sha256(path) != digest:
            raise SystemExit(f"{name} differs from the pinned shard")
        paths.append(path)
    classes = sorted({name.split("/")[0] for name, _ in read_list()})

    def rows(path):
        table = pq.read_table(path, columns=["image", "label"])
        for image, label in zip(table.column("image").to_pylist(),
                                table.column("label").to_pylist()):
            yield {"image": image, "label": label}

    write_validation((rows(p) for p in paths), classes, output)


def check(label, root):
    """Compare ROOT with the reference inventory; return True if equal."""
    expected = json.loads(REFERENCE_PATH.read_text())["datasets"][label]
    count, classes, digest = inventory(root)
    print(f"{label}: {count} images, {classes} classes, inventory {digest}")
    equal = (count, classes, digest) == (
        expected["count"], expected["classes"], expected["inventory_sha256"])
    print("matches the reference" if equal else
          f"DIFFERS from the reference ({expected['inventory_sha256']})")
    return equal


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="build the 100,000-image subset")
    train.add_argument("source", type=Path,
                       help="extracted ILSVRC2012 training set")
    train.add_argument("output", type=Path)
    train.add_argument("--copy", action="store_true",
                       help="copy the images instead of linking them")
    val = commands.add_parser("val", help="rebuild the validation set")
    val.add_argument("output", type=Path)
    val.add_argument("--download-dir", type=Path, default=None,
                     help="Hugging Face cache folder for the 6.7 GB of shards")
    inspect = commands.add_parser("check", help="compare a folder")
    inspect.add_argument("label", choices=("train", "val"))
    inspect.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command == "train":
        build_train(args.source, args.output, read_list(), copy=args.copy)
        return 0 if check("train", args.output) else 1
    if args.command == "val":
        build_validation(args.output, args.download_dir)
        return 0 if check("val", args.output) else 1
    return 0 if check(args.label, args.folder) else 1


if __name__ == "__main__":
    sys.exit(main())
