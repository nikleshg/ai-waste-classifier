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


def compress_weights(source: Path, target: Path) -> None:
    """Store conv and linear weights as per-channel int8; arithmetic stays in float.

    About a quarter of the download. Full static int8 (quantized activations too) was tried
    first and dropped test accuracy by more than 20 points on this model.
    """
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(source))
    graph = model.graph
    weights = {init.name: init for init in graph.initializer if len(init.dims) >= 2}
    decoders = []
    for name, init in weights.items():
        array = numpy_helper.to_array(init)
        axes = tuple(range(1, array.ndim))
        scale = np.maximum(np.abs(array).max(axis=axes), 1e-12) / 127
        quantized = np.round(array / scale.reshape((-1,) + (1,) * len(axes))).astype(np.int8)
        zero = np.zeros(len(scale), dtype=np.int8)
        graph.initializer.remove(init)
        graph.initializer.extend(
            [
                numpy_helper.from_array(quantized, f"{name}_q"),
                numpy_helper.from_array(scale.astype(np.float32), f"{name}_scale"),
                numpy_helper.from_array(zero, f"{name}_zero"),
            ]
        )
        decoders.append(
            helper.make_node(
                "DequantizeLinear",
                [f"{name}_q", f"{name}_scale", f"{name}_zero"],
                [name],
                axis=0,
            )
        )
    nodes = decoders + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(target))
