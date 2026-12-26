"""Data loading for car-damage image classification.

Supports two sources:
  * a Hugging Face dataset name (default: tahaman/DamageCarDataset)
  * a local folder laid out as <root>/<class_name>/<image files>
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Splits:
    train: list
    val: list
    test: list
    classes: list[str]

    def summary(self) -> str:
        lines = [f"Classes ({len(self.classes)}): {self.classes}"]
        for name in ("train", "val", "test"):
            items = getattr(self, name)
            counts = Counter(self.classes[y] for _, y in items)
            lines.append(f"{name:5s}: {len(items):4d} images  {dict(sorted(counts.items()))}")
        return "\n".join(lines)


def _stratified_split(items: list, frac: float, seed: int) -> tuple[list, list]:
    """Split (image, label) pairs so each class keeps roughly the same share."""
    by_class = defaultdict(list)
    for item in items:
        by_class[item[1]].append(item)
    rng = random.Random(seed)
    keep, held = [], []
    for label in sorted(by_class):
        group = by_class[label][:]
        rng.shuffle(group)
        n_held = max(1, round(len(group) * frac)) if len(group) > 1 else 0
        held += group[:n_held]
        keep += group[n_held:]
    return keep, held


def _load_hf(name: str) -> tuple[dict, list[str]]:
    from datasets import load_dataset

    ds = load_dataset(name)
    cols = ds[next(iter(ds))].column_names
    img_col = next(c for c in cols if "image" in c and "id" not in c)
    lbl_col = next(c for c in cols if "label" in c)
    feature = ds[next(iter(ds))].features[lbl_col]

    if hasattr(feature, "names"):  # already a ClassLabel
        classes = list(feature.names)
        to_idx = lambda v: int(v)
    else:  # string labels
        classes = sorted({v for split in ds.values() for v in split[lbl_col]})
        lookup = {c: i for i, c in enumerate(classes)}
        to_idx = lambda v: lookup[v]

    splits = {
        split: [(row[img_col], to_idx(row[lbl_col])) for row in ds[split]]
        for split in ds
    }
    return splits, classes


def _load_folder(root: str | Path) -> tuple[dict, list[str]]:
    root = Path(root)
    classes = sorted(p.name for p in root.iterdir()
                     if p.is_dir() and any(f.suffix.lower() in IMG_EXTS for f in p.iterdir()))
    items = []
    for idx, cls in enumerate(classes):
        for f in sorted((root / cls).iterdir()):
            if f.suffix.lower() in IMG_EXTS:
                items.append((str(f), idx))
    return {"train": items}, classes


def load_splits(source: str, val_frac: float = 0.2, test_frac: float = 0.2, seed: int = 42,
                use_given_splits: bool = False) -> Splits:
    """Return train/val/test splits, stratified by class.

    By default every image is pooled and re-split so each class appears in train,
    validation and test in the same proportion. Published splits are not always
    stratified: tahaman/DamageCarDataset's test split, for example, holds only one
    class. Pass use_given_splits=True to keep a dataset's own splits instead.
    """
    raw, classes = _load_folder(source) if Path(source).is_dir() else _load_hf(source)

    if use_given_splits:
        train = raw.get("train", [])
        test = raw.get("test")
        val = raw.get("validation") or raw.get("valid") or raw.get("val")
        if test is None:
            train, test = _stratified_split(train, test_frac, seed)
        if val is None:
            train, val = _stratified_split(train, val_frac, seed + 1)
    else:
        pooled = [item for split in raw.values() for item in split]
        train, test = _stratified_split(pooled, test_frac, seed)
        train, val = _stratified_split(train, val_frac / (1 - test_frac), seed + 1)

    splits = Splits(train=train, val=val, test=test, classes=classes)
    _warn_missing_classes(splits)
    return splits


def _warn_missing_classes(splits: Splits) -> None:
    for name in ("train", "val", "test"):
        present = {y for _, y in getattr(splits, name)}
        missing = [c for i, c in enumerate(splits.classes) if i not in present]
        if missing:
            print(f"WARNING: {name} split has no images of {missing}; its metrics will not cover these classes.")


def build_transforms(img_size: int, mean, std) -> tuple[T.Compose, T.Compose]:
    """Augment the training set only; validation and test images are just resized."""
    train_tf = T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    eval_tf = T.Compose([
        T.Resize(int(img_size * 1.14)),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    return train_tf, eval_tf


def open_image(img) -> Image.Image:
    if isinstance(img, (str, Path)):
        img = Image.open(img)
    return img.convert("RGB")


class ImageDataset(Dataset):
    def __init__(self, items: list, transform):
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        img, label = self.items[i]
        return self.transform(open_image(img)), torch.tensor(label)


def class_weights(items: list, n_classes: int) -> torch.Tensor:
    """Inverse-frequency weights so rare damage types count as much as common ones."""
    counts = Counter(y for _, y in items)
    total = sum(counts.values())
    return torch.tensor([total / (n_classes * max(counts.get(c, 0), 1)) for c in range(n_classes)],
                        dtype=torch.float)
