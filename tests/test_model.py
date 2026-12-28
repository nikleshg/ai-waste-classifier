import numpy as np
import pytest
import torch

from wastenet import CLASSES
from wastenet.export import WithHeatmaps, compress_weights, export_onnx
from wastenet.gradcam import grad_cam
from wastenet.model import build_model, load_checkpoint


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return build_model(pretrained=False).eval()


@pytest.fixture(scope="module")
def image():
    return torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(1))


def test_checkpoint_round_trip(model, image, tmp_path):
    torch.save(model.state_dict(), tmp_path / "m.pth")
    with torch.no_grad():
        assert torch.equal(load_checkpoint(tmp_path / "m.pth")(image), model(image))


def test_exported_heatmaps_equal_grad_cam(model, image):
    """The browser's shortcut must give the same map as backpropagating Grad-CAM."""
    with torch.no_grad():
        logits, cams = WithHeatmaps(model)(image)
        assert torch.allclose(logits, model(image), atol=1e-5)
    assert cams.shape == (1, len(CLASSES), 7, 7)
    for index in range(len(CLASSES)):
        expected = grad_cam(model, image.clone(), index)
        ours = cams[0, index]
        ours = ours / ours.max() if ours.max() > 0 else ours
        assert torch.allclose(expected, ours, atol=1e-4)


def test_onnx_matches_pytorch(model, image, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    export_onnx(model, tmp_path / "m.onnx")
    session = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"])
    logits, cams = session.run(None, {"image": image.numpy()})
    with torch.no_grad():
        expected_logits, expected_cams = WithHeatmaps(model)(image)
    np.testing.assert_allclose(logits, expected_logits.numpy(), rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(cams, expected_cams.numpy(), rtol=1e-3, atol=1e-3)


def test_compressed_weights_stay_close_and_small(model, image, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    export_onnx(model, tmp_path / "full.onnx")
    compress_weights(tmp_path / "full.onnx", tmp_path / "small.onnx")
    assert (tmp_path / "small.onnx").stat().st_size < 0.3 * (tmp_path / "full.onnx").stat().st_size

    def logits(name):
        session = ort.InferenceSession(str(tmp_path / name), providers=["CPUExecutionProvider"])
        return session.run(["logits"], {"image": image.numpy()})[0]

    full = logits("full.onnx")
    np.testing.assert_allclose(logits("small.onnx"), full, atol=0.02 * np.abs(full).max())
