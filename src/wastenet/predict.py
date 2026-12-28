"""Classify one image and save its Grad-CAM overlay.

python -m wastenet.predict photo.jpg --checkpoint runs/grouped-seed0/model.pth --heatmap out.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import CLASSES
from .data import eval_transform
from .gradcam import grad_cam
from .model import load_checkpoint


def overlay(image: Image.Image, cam: np.ndarray, strength: float = 0.55) -> Image.Image:
    """Tint the image where the heatmap is high (blue -> yellow -> red)."""
    heat = Image.fromarray((cam * 255).astype(np.uint8)).resize(image.size, Image.BICUBIC)
    v = np.asarray(heat, dtype=np.float32) / 255
    color = np.stack([np.clip(1.5 - np.abs(4 * v - c), 0, 1) for c in (3, 2, 1)], axis=-1) * 255
    alpha = (strength * v)[..., None]
    mixed = np.asarray(image, dtype=np.float32) * (1 - alpha) + color * alpha
    return Image.fromarray(mixed.astype(np.uint8))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", type=Path)
    ap.add_argument("--checkpoint", type=Path, default=Path("runs/grouped-seed0/model.pth"))
    ap.add_argument("--heatmap", type=Path, help="write the Grad-CAM overlay here")
    args = ap.parse_args()

    image = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")
    model = load_checkpoint(args.checkpoint)
    x = eval_transform()(image).unsqueeze(0)
    probs = model(x).softmax(1)[0]
    for i in probs.argsort(descending=True).tolist():
        print(f"{CLASSES[i]:<10} {probs[i].item():6.1%}")
    if args.heatmap:
        overlay(image, grad_cam(model, x).numpy()).save(args.heatmap)
        print(f"Grad-CAM saved to {args.heatmap}")


if __name__ == "__main__":
    main()
