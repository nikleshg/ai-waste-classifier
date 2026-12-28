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
from wastenet.train import predict

TRASHNET = Path("data/trashnet/images")
REALWASTE = Path("data/realwaste/realwaste-main/RealWaste")
SHIPPED = "grouped-seed0"  # fixed in advance, not the best-scoring seed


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
    split = json.loads(Path(f"splits/{SHIPPED}.json").read_text())
    test = [items[index[p]] for p in split["test"]]
    real = data.list_images(REALWASTE, data.REALWASTE_MAP)

    def torch_eval(root, subset):
        loader = DataLoader(data.ImageList(root, subset, data.eval_transform()), batch_size=64)
        return predict(model, loader, device)

    y_test, p_test = torch_eval(TRASHNET, test)
    y_real, p_real = torch_eval(REALWASTE, real)

    cpu_model = load_checkpoint(Path("runs") / SHIPPED / "model.pth")
    full = Path("runs") / SHIPPED / "model.onnx"
    small = web / "model" / "waste-int8.onnx"
    small.parent.mkdir(parents=True, exist_ok=True)
    export.export_onnx(cpu_model, full)
    rng = np.random.default_rng(0)
    calib_paths = rng.choice(split["train"], 200, replace=False)
    calib = data.ImageList(TRASHNET, [items[index[p]] for p in calib_paths], data.eval_transform())
    export.quantize(full, small, [x[None].numpy() for x, _ in calib])
    q_test = metrics.summarize(*onnx_probs(small, TRASHNET, test))
    q_real = metrics.summarize(*onnx_probs(small, REALWASTE, real))

    def spread(prefix):
        acc = [
            r["test"]["accuracy"]
            for n, r in runs.items()
            if n.startswith(prefix) and not n.endswith("headonly")
        ]
        f1 = [
            r["test"]["macro_f1"]
            for n, r in runs.items()
            if n.startswith(prefix) and not n.endswith("headonly")
        ]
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
        "shipped_run": SHIPPED,
        "shipped": {
            "trashnet_test": metrics.summarize(y_test, p_test),
            "realwaste": metrics.summarize(y_real, p_real),
            "browser_int8_trashnet_test": q_test,
            "browser_int8_realwaste": q_real,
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
        summary["shipped"]["realwaste"]["confusion"],
        reports / "confusion-realwaste.png",
        "RealWaste (never trained on)",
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
            examples.append({"file": file, "label": name})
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
