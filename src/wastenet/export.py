"""Export a checkpoint to ONNX (logits plus class heatmaps) and quantize it for the browser.

With global average pooling followed by one linear layer, the Grad-CAM channel weights for a
class are that class's linear weights (up to a constant). So the graph can output every
class's heatmap without running a backward pass in the browser.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn


class WithHeatmaps(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        m = self.model
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        features = m.layer4(m.layer3(m.layer2(m.layer1(x))))
        logits = m.fc(torch.flatten(m.avgpool(features), 1))
        cams = torch.relu(nn.functional.conv2d(features, m.fc.weight[:, :, None, None]))
        return logits, cams


def export_onnx(model: nn.Module, path: Path) -> None:
    torch.onnx.export(
        WithHeatmaps(model).eval(),
        torch.zeros(1, 3, 224, 224),
        str(path),
        input_names=["image"],
        output_names=["logits", "cams"],
        opset_version=17,
        dynamo=False,
    )


def quantize(source: Path, target: Path, calibration: list[np.ndarray]) -> None:
    """Static int8 quantization, calibrated on training images only."""
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.feed = iter({"image": x} for x in calibration)

        def get_next(self):
            return next(self.feed, None)

    prepared = target.with_suffix(".prep.onnx")
    quant_pre_process(str(source), str(prepared))
    quantize_static(
        str(prepared),
        str(target),
        Reader(),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    prepared.unlink()
