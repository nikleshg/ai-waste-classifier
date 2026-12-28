"""Train on TrashNet with a head-only warmup followed by full fine-tuning.

python -m wastenet.train --split grouped --seed 0
python -m wastenet.train --split grouped --seed 0 --realwaste    # add RealWaste to training
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader
from torchvision.models import ResNet50_Weights, resnet50

from . import data, metrics
from .model import build_model, pick_device

DUPLICATE_THRESHOLD = 0.93
REALWASTE = Path("data/realwaste/realwaste-main/RealWaste")
REALWASTE_SPLIT = Path("splits/realwaste.json")
REALWASTE_BLOCK = 20
REALWASTE_THRESHOLD = 0.92


def embed(root: Path, items, device: str) -> torch.Tensor:
    """ImageNet features, used only to find near-duplicate photos."""
    weights = ResNet50_Weights.IMAGENET1K_V2
    net = resnet50(weights=weights)
    net.fc = nn.Identity()
    net.to(device).eval()
    loader = DataLoader(data.ImageList(root, items, weights.transforms()), batch_size=64)
    with torch.no_grad():
        return torch.cat([net(x.to(device)).cpu() for x, _ in loader])


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        probs.append(model(x.to(device)).softmax(1).cpu())
        labels.append(y)
    return torch.cat(labels).numpy(), torch.cat(probs).numpy()


def realwaste_split(root: Path, device: str) -> dict[str, list[tuple[str, int]]]:
    """The one fixed 60/10/30 RealWaste split. Read from splits/ once it exists."""
    items = data.list_images(root, data.REALWASTE_MAP)
    if not REALWASTE_SPLIT.exists():
        similar = data.group_near_duplicates(embed(root, items, device), REALWASTE_THRESHOLD)
        groups = data.group_by_shot_block(items, similar, REALWASTE_BLOCK)
        labels = [label for _, label in items]
        split = data.make_split(labels, 0, groups, test_folds=6, val_folds=2)
        data.save_split(REALWASTE_SPLIT, items, split)
    label_of = dict(items)
    saved = json.loads(REALWASTE_SPLIT.read_text())
    return {part: [(path, label_of[path]) for path in paths] for part, paths in saved.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/trashnet/images"))
    ap.add_argument("--realwaste", action="store_true", help="also train on part of RealWaste")
    ap.add_argument("--realwaste-data", type=Path, default=REALWASTE)
    ap.add_argument("--split", choices=["grouped", "random"], default="grouped")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=15, help="fine-tuning epochs after warmup")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=Path("runs"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device()
    name = f"{args.split}-seed{args.seed}" + ("-headonly" if args.epochs == 0 else "")
    if args.realwaste:
        name = f"mixed-{name}"
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)

    items = data.list_images(args.data)
    labels = [label for _, label in items]
    groups = None
    if args.split == "grouped":
        groups = data.group_near_duplicates(embed(args.data, items, device), DUPLICATE_THRESHOLD)
    split = data.make_split(labels, args.seed, groups)
    data.save_split(Path("splits") / f"{args.split}-seed{args.seed}.json", items, split)

    real = realwaste_split(args.realwaste_data, device) if args.realwaste else None

    def make_loader(dataset, shuffle: bool = False) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=args.workers,
            persistent_workers=args.workers > 0,
        )

    def subset(part: str, transform) -> data.ImageList:
        return data.ImageList(args.data, [items[i] for i in split[part]], transform)

    def with_realwaste(part: str, transform):
        dataset = subset(part, transform)
        if real is None:
            return dataset
        extra = data.ImageList(args.realwaste_data, real[part], transform)
        return ConcatDataset([dataset, extra])

    train_set = with_realwaste("train", data.train_transform())
    train = make_loader(train_set, shuffle=True)
    val = make_loader(with_realwaste("val", data.eval_transform()))
    test = make_loader(subset("test", data.eval_transform()))

    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    history, best = [], (-1.0, 0)
    started = time.time()

    for epoch in range(args.warmup_epochs + args.epochs):
        warmup = epoch < args.warmup_epochs
        if epoch == 0:
            for p_name, p in model.named_parameters():
                p.requires_grad = p_name.startswith("fc.")
            optimizer = torch.optim.AdamW(model.fc.parameters(), lr=3e-3)
            scheduler = None
        if epoch == args.warmup_epochs:
            for p in model.parameters():
                p.requires_grad = True
            backbone = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
            optimizer = torch.optim.AdamW(
                [{"params": backbone, "lr": 1e-4}, {"params": model.fc.parameters(), "lr": 5e-4}],
                weight_decay=0.05,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

        # Frozen batch-norm statistics must not drift while only the head is learning.
        model.train(not warmup)
        total = 0.0
        for x, y in train:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        if scheduler:
            scheduler.step()

        y_val, p_val = predict(model, val, device)
        acc = float((p_val.argmax(1) == y_val).mean())
        history.append(
            {"epoch": epoch + 1, "train_loss": total / len(train_set), "val_acc": acc}
        )
        print(
            f"[{name}] epoch {epoch + 1}: loss {history[-1]['train_loss']:.3f} val {acc:.4f}",
            flush=True,
        )
        if acc > best[0]:
            best = (acc, epoch + 1)
            torch.save(model.state_dict(), out / "model.pth")

    # The test split is read once, with the checkpoint chosen on validation accuracy.
    model.load_state_dict(torch.load(out / "model.pth", weights_only=True))
    y_test, p_test = predict(model, test, device)
    report = {
        "run": name,
        "split": args.split,
        "seed": args.seed,
        "sizes": {k: len(v) for k, v in split.items()},
        "realwaste_sizes": {k: len(v) for k, v in real.items()} if real else None,
        "best_epoch": best[1],
        "val_accuracy": best[0],
        "minutes": round((time.time() - started) / 60, 1),
        "device": device,
        "test": metrics.summarize(y_test, p_test),
        "history": history,
    }
    if real:
        extra = data.ImageList(args.realwaste_data, real["test"], data.eval_transform())
        report["realwaste_test"] = metrics.summarize(*predict(model, make_loader(extra), device))
    if groups is not None:
        report["near_duplicate_groups"] = {
            "threshold": DUPLICATE_THRESHOLD,
            "images_in_shared_groups": len(items) - sum(groups.count(g) == 1 for g in set(groups)),
        }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(f"[{name}] TEST accuracy {report['test']['accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    main()
