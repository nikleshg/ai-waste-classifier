"""Dataset listing, near-duplicate grouping, splits and transforms."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch.utils.data import Dataset
from torchvision import transforms as T

from . import CLASSES, IMAGE_SIZE, MEAN, STD

# RealWaste folder name -> our class. Food, textile and vegetation have no equivalent.
REALWASTE_MAP = {
    "Cardboard": "cardboard",
    "Glass": "glass",
    "Metal": "metal",
    "Paper": "paper",
    "Plastic": "plastic",
    "Miscellaneous Trash": "trash",
}


def list_images(root: Path, folder_map: dict[str, str] | None = None) -> list[tuple[str, int]]:
    """Return sorted (path relative to root, class index) pairs."""
    folder_map = folder_map or {name: name for name in CLASSES}
    items = []
    for folder, label in folder_map.items():
        files = sorted((root / folder).glob("*.jpg"))
        if not files:
            raise FileNotFoundError(f"No .jpg files in {root / folder}")
        items += [(str(f.relative_to(root)), CLASSES.index(label)) for f in files]
    return sorted(items)


def group_near_duplicates(embeddings: torch.Tensor, threshold: float) -> list[int]:
    """Union images whose cosine similarity is at least `threshold`; return a group id per image."""
    normed = torch.nn.functional.normalize(embeddings.float(), dim=1)
    parent = list(range(len(normed)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = torch.triu(normed @ normed.T >= threshold, diagonal=1).nonzero().tolist()
    for a, b in pairs:
        parent[find(a)] = find(b)
    return [find(i) for i in range(len(normed))]


def group_by_shot_block(
    items: list[tuple[str, int]], groups: list[int], block: int
) -> list[int]:
    """Merge `groups` with runs of `block` consecutively numbered photos of the same class.

    RealWaste numbers its photos in capture order and often shoots one object several times in
    a row, turned between shots. Image similarity alone misses many of those pairs.
    """
    parent = list(range(len(items)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first: dict = {}
    for i, (path, label) in enumerate(items):
        number = int(re.search(r"_(\d+)\.\w+$", path).group(1))
        for key in (("similar", groups[i]), ("block", label, (number - 1) // block)):
            parent[find(i)] = find(first.setdefault(key, i))
    return [find(i) for i in range(len(items))]


def make_split(
    labels: list[int],
    seed: int,
    groups: list[int] | None = None,
    test_folds: int = 3,
    val_folds: int = 3,
) -> dict[str, list[int]]:
    """Stratified 70/15/15 split. With `groups`, a group never spans two splits.

    `test_folds` and `val_folds` are twentieths of the data and apply to grouped splits only.
    """
    index = np.arange(len(labels))
    y = np.asarray(labels)
    if groups is None:
        train, rest = train_test_split(index, test_size=0.3, stratify=y, random_state=seed)
        val, test = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=seed)
    else:
        folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
        parts = [part for _, part in folds.split(index, y, groups)]
        test = np.concatenate(parts[:test_folds])
        val = np.concatenate(parts[test_folds : test_folds + val_folds])
        train = np.concatenate(parts[test_folds + val_folds :])
    parts = {"train": train, "val": val, "test": test}
    return {name: sorted(int(i) for i in part) for name, part in parts.items()}


def save_split(path: Path, items: list[tuple[str, int]], split: dict[str, list[int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: [items[i][0] for i in v] for k, v in split.items()}, indent=0))


def eval_transform() -> T.Compose:
    # Squash to a square: web/preprocess.js reproduces exactly this.
    return T.Compose([T.Resize((IMAGE_SIZE, IMAGE_SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])


def train_transform() -> T.Compose:
    return T.Compose(
        [
            T.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(20, fill=200),
            T.ColorJitter(0.3, 0.3, 0.3, 0.03),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ]
    )


class ImageList(Dataset):
    def __init__(self, root: Path, items: list[tuple[str, int]], transform):
        self.root, self.items, self.transform = Path(root), items, transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        path, label = self.items[i]
        with Image.open(self.root / path) as image:
            return self.transform(image.convert("RGB")), label
