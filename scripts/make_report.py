"""Turn finished runs into reports/, the browser model and its example images."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from torch.utils.data import DataLoader

from wastenet import CLASSES, data, export, metrics
from wastenet.gradcam import grad_cam
from wastenet.model import load_checkpoint, pick_device
from wastenet.predict import overlay
from wastenet.train import embed, predict, realwaste_split

TRASHNET = Path("data/trashnet/images")
REALWASTE = Path("data/realwaste/realwaste-main/RealWaste")
SHIPPED = "mixed-grouped-seed0"  # fixed in advance, not the best-scoring seed
BEFORE = "grouped-seed0"  # the same seed and TrashNet split, without RealWaste in training
LOOKALIKE = 0.85  # ImageNet-feature similarity above which a training photo counts as close


def onnx_probs(path: Path, root: Path, items) -> tuple[np.ndarray, np.ndarray]:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    labels, probs = [], []
    for x, y in data.ImageList(root, items, data.eval_transform()):
        logits = session.run(["logits"], {"image": x[None].numpy()})[0]
        probs.append(torch.from_numpy(logits).softmax(1).numpy()[0])
        labels.append(y)
    return np.array(labels), np.array(probs)


def plot_confusion(matrix, path: Path, title: str) -> None:
    m = np.array(matrix)
    share = m / m.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6, 5.2), dpi=160)
    ax.imshow(share, cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(title, fontsize=11)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(
                j,
                i,
                m[i, j],
                ha="center",
                va="center",
                fontsize=9,
                color="white" if share[i, j] > 0.5 else "black",
            )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    reports = Path("reports")
    web = Path("web")
    runs = {p.parent.name: json.loads(p.read_text()) for p in Path("runs").glob("*/report.json")}
    device = pick_device()
    model = load_checkpoint(Path("runs") / SHIPPED / "model.pth", device)

    items = data.list_images(TRASHNET)
    index = {p: i for i, (p, _) in enumerate(items)}
    split = json.loads(Path(f"splits/{BEFORE}.json").read_text())
    test = [items[index[p]] for p in split["test"]]
    real_parts = realwaste_split(REALWASTE, device)
    real = real_parts["test"]

    def torch_eval(root, subset, net=model):
        loader = DataLoader(data.ImageList(root, subset, data.eval_transform()), batch_size=64)
        return predict(net, loader, device)

    # Every seed, before and after, on the same held-out RealWaste photos.
    real_by_run = {}
    for prefix in ("grouped", "mixed-grouped"):
        for seed in range(3):
            name = f"{prefix}-seed{seed}"
            net = load_checkpoint(Path("runs") / name / "model.pth", device)
            result = metrics.summarize(*torch_eval(REALWASTE, real, net))
            real_by_run[name] = result

    y_test, p_test = torch_eval(TRASHNET, test)
    y_real, p_real = torch_eval(REALWASTE, real)

    cpu_model = load_checkpoint(Path("runs") / SHIPPED / "model.pth")
    full = Path("runs") / SHIPPED / "model.onnx"
    small = web / "model" / "waste.onnx"
    small.parent.mkdir(parents=True, exist_ok=True)
    export.export_onnx(cpu_model, full)
    export.compress_weights(full, small)
    old_full = Path("runs") / BEFORE / "model.onnx"
    old_small = Path("runs") / BEFORE / "model-browser.onnx"
    export.export_onnx(load_checkpoint(Path("runs") / BEFORE / "model.pth"), old_full)
    export.compress_weights(old_full, old_small)
    rng = np.random.default_rng(0)
    q_test = metrics.summarize(*onnx_probs(small, TRASHNET, test))
    q_real = metrics.summarize(*onnx_probs(small, REALWASTE, real))
    before = {
        "trashnet_test": runs[BEFORE]["test"],
        "realwaste_test": real_by_run[BEFORE],
        "browser_trashnet_test": metrics.summarize(*onnx_probs(old_small, TRASHNET, test)),
        "browser_realwaste_test": metrics.summarize(*onnx_probs(old_small, REALWASTE, real)),
    }

    # Could repeat shots still be leaking? Score only test photos with no close training photo.
    def features(subset):
        return torch.nn.functional.normalize(embed(REALWASTE, subset, device), dim=1)

    nearest = (features(real) @ features(real_parts["train"]).T).max(1).values.numpy()
    apart = nearest < LOOKALIKE
    correct = p_real.argmax(1) == y_real

    def spread(prefix, results=None):
        names = [n for n in sorted(runs) if n.startswith(prefix) and not n.endswith("headonly")]
        chosen = [results[n] if results else runs[n]["test"] for n in names]
        acc = [r["accuracy"] for r in chosen]
        f1 = [r["macro_f1"] for r in chosen]
        return {
            "seeds": len(acc),
            "accuracy_mean": float(np.mean(acc)),
            "accuracy_std": float(np.std(acc, ddof=1)),
            "accuracy_min": float(min(acc)),
            "accuracy_max": float(max(acc)),
            "macro_f1_mean": float(np.mean(f1)),
        }

    summary = {
        "grouped_split": spread("grouped"),
        "random_split": spread("random"),
        "head_only_baseline": runs["grouped-seed0-headonly"]["test"]["accuracy"],
        "mixed_split": spread("mixed"),
        "realwaste_test_by_seed": {
            "trashnet_only": spread("grouped", real_by_run),
            "with_realwaste": spread("mixed", real_by_run),
        },
        "realwaste_split": {k: len(v) for k, v in real_parts.items()},
        "realwaste_without_lookalikes": {
            "similarity_below": LOOKALIKE,
            "n": int(apart.sum()),
            "accuracy": float(correct[apart].mean()),
        },
        "before": before,
        "shipped_run": SHIPPED,
        "shipped": {
            "trashnet_test": metrics.summarize(y_test, p_test),
            "realwaste_test": metrics.summarize(y_real, p_real),
            "browser_trashnet_test": q_test,
            "browser_realwaste_test": q_real,
            "browser_model_mb": round(small.stat().st_size / 1e6, 1),
        },
        "near_duplicates": runs[SHIPPED]["near_duplicate_groups"],
        "runs": {
            n: {k: r[k] for k in ("sizes", "best_epoch", "val_accuracy", "minutes", "device")}
            | {"test_accuracy": r["test"]["accuracy"], "test_macro_f1": r["test"]["macro_f1"]}
            for n, r in sorted(runs.items())
        },
    }
    reports.mkdir(exist_ok=True)
    (reports / "metrics.json").write_text(json.dumps(summary, indent=2))
    plot_confusion(
        summary["shipped"]["trashnet_test"]["confusion"],
        reports / "confusion-trashnet.png",
        "TrashNet held-out test",
    )
    plot_confusion(
        summary["shipped"]["realwaste_test"]["confusion"],
        reports / "confusion-realwaste.png",
        "RealWaste held-out test, after",
    )
    plot_confusion(
        before["realwaste_test"]["confusion"],
        reports / "confusion-realwaste-before.png",
        "RealWaste held-out test, before (TrashNet only)",
    )

    # Grad-CAM sheet: the first correct test image of each class, then the first mistakes.
    preds = p_test.argmax(1)
    picks = [
        next(i for i in range(len(test)) if y_test[i] == c and preds[i] == c)
        for c in range(len(CLASSES))
    ]
    picks += [i for i in range(len(test)) if preds[i] != y_test[i]][:6]
    rows = -(-len(picks) // 3)
    fig, axes = plt.subplots(rows, 6, figsize=(15, 2.4 * rows), dpi=130)
    for ax in axes.flat:
        ax.axis("off")
    cells = axes.reshape(-1, 2)
    for ax_pair, i in zip(cells, picks, strict=False):
        image = Image.open(TRASHNET / test[i][0]).convert("RGB")
        cam = grad_cam(cpu_model, data.eval_transform()(image)[None]).numpy()
        for ax, shown in zip(ax_pair, (image, overlay(image, cam)), strict=True):
            ax.imshow(shown)
        ok = preds[i] == y_test[i]
        ax_pair[0].set_title(
            f"true {CLASSES[y_test[i]]} / said {CLASSES[preds[i]]} {p_test[i].max():.0%}",
            fontsize=9,
            color="black" if ok else "crimson",
            loc="left",
        )
    fig.tight_layout()
    fig.savefig(reports / "gradcam.png")
    plt.close(fig)

    # Demo examples come from the test split: two per material, chosen without looking at results.
    shutil.rmtree(web / "examples", ignore_errors=True)
    (web / "examples").mkdir()
    examples = []
    for c, name in enumerate(CLASSES):
        for n, i in enumerate(rng.permutation(np.flatnonzero(y_test == c))[:2]):
            file = f"{name}-{n + 1}.jpg"
            shutil.copy(TRASHNET / test[i][0], web / "examples" / file)
            examples.append({"file": file, "label": name, "source": "TrashNet"})
    # One landfill photo per material from the held-out RealWaste test, also chosen blind.
    real_labels = np.array([label for _, label in real])
    for c, name in enumerate(CLASSES):
        i = rng.permutation(np.flatnonzero(real_labels == c))[0]
        file = f"landfill-{name}.jpg"
        with Image.open(REALWASTE / real[i][0]) as image:
            image.convert("RGB").save(web / "examples" / file, quality=85)
        examples.append({"file": file, "label": name, "source": "RealWaste"})
    (web / "model" / "meta.json").write_text(
        json.dumps(
            {
                "classes": CLASSES,
                "unsureBelow": q_test["confident"]["threshold"],
                "examples": examples,
                "metrics": {
                    "testAccuracy": q_test["accuracy"],
                    "testN": q_test["n"],
                    "realAccuracy": q_real["accuracy"],
                    "realN": q_real["n"],
                    "modelMb": summary["shipped"]["browser_model_mb"],
                },
            },
            indent=2,
        )
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=1)[:6000])


if __name__ == "__main__":
    main()
