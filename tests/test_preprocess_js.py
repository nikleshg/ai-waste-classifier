"""The web demo preprocesses in JavaScript; it must agree with the Python used for metrics."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from wastenet.data import eval_transform

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = """
import {{ readFileSync }} from "node:fs";
import {{ toTensor }} from "{module}";
const rgba = readFileSync(process.argv[1]);
process.stdout.write(Buffer.from(toTensor(rgba, {width}, {height}).buffer));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
@pytest.mark.parametrize("size", [(512, 384), (100, 160), (1024, 768)])
def test_javascript_matches_torchvision(tmp_path, size):
    rng = np.random.default_rng(0)
    coarse = Image.fromarray(rng.integers(0, 256, (24, 32, 3), dtype=np.uint8))
    image = coarse.resize(size, Image.BICUBIC)
    (tmp_path / "rgba").write_bytes(image.convert("RGBA").tobytes())
    script = SCRIPT.format(
        module=(ROOT / "web" / "preprocess.js").as_uri(), width=size[0], height=size[1]
    )
    out = subprocess.run(
        ["node", "--input-type=module", "-e", script, str(tmp_path / "rgba")],
        capture_output=True,
        check=True,
    ).stdout
    ours = np.frombuffer(out, dtype=np.float32).reshape(3, 224, 224)
    expected = eval_transform()(image).numpy()
    # One 8-bit step after normalisation is about 0.018.
    assert np.abs(ours - expected).max() < 0.04
    assert np.abs(ours - expected).mean() < 0.005


def test_web_metadata_matches_the_report():
    meta_path = ROOT / "web" / "model" / "meta.json"
    if not meta_path.exists():
        pytest.skip("run scripts/make_report.py first")
    meta = json.loads(meta_path.read_text())
    report = json.loads((ROOT / "reports" / "metrics.json").read_text())["shipped"]
    assert meta["metrics"]["testAccuracy"] == report["browser_int8_trashnet_test"]["accuracy"]
    assert meta["metrics"]["realAccuracy"] == report["browser_int8_realwaste"]["accuracy"]
    for example in meta["examples"]:
        assert (ROOT / "web" / "examples" / example["file"]).exists()
