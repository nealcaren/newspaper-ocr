"""Turn the published American Stories layout model (ONNX) back into a YOLOv8m checkpoint that can be fine-tuned.

    python onnx_to_pt.py layout_model_new.onnx as_layout.pt --calibrate pages/*.jpg

American Stories published only the ONNX file. Exporting folded each BatchNorm into the convolution before it, so the
file has every weight but no BatchNorm. That is fine for running it and bad for training it: the layers have to be
split again. Any split gives the same model in eval mode, but in training mode BatchNorm normalizes by the batch, so
the split has to use the statistics the layer really sees. This script measures them on --calibrate pages and sets
each BatchNorm so that it undoes its own normalization:

    running_mean = m, running_var = v, weight = sqrt(v + eps), bias = m + b        (b: the folded bias)

It then compares the result with the ONNX file on the calibration pages, and writes nothing if they differ.
Use 30 or more varied pages. The original weights are Ultralytics (AGPL-3.0, from the file's own metadata).
"""
from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import numpy_helper


def tensor(path, size: int) -> torch.Tensor:
    """A page as the detector feeds it to the model."""
    from newspaper_ocr.detectors.as_yolo import _letterbox
    im = cv2.imread(str(path))
    if im is None:
        raise SystemExit(f"can't read {path}")
    im = _letterbox(im, (size, size))[0].transpose((2, 0, 1))[::-1]
    return torch.from_numpy(np.ascontiguousarray(im)).float()[None] / 255


def convert(onnx_path, pages, cfg: str = "yolov8m.yaml", calibrate: bool = True):
    """The model (eval mode), its class names and its input size. Without *calibrate* the BatchNorms are identities:
    right in eval mode, wrong in training mode."""
    from ultralytics.nn.modules import Conv
    from ultralytics.nn.tasks import DetectionModel

    proto = onnx.load(str(onnx_path))
    meta = {p.key: p.value for p in proto.metadata_props}
    names = ast.literal_eval(meta["names"])
    size = proto.graph.input[0].type.tensor_type.shape.dim[-1].dim_value
    left = {i.name: torch.from_numpy(numpy_helper.to_array(i).copy()) for i in proto.graph.initializer
            if i.name.startswith("model.")}
    model = DetectionModel(cfg, nc=len(names), verbose=False).eval()
    model.names = names

    def take(key, like):
        if key not in left:
            raise SystemExit(f"the file has no {key}")
        t = left.pop(key)
        if t.shape != like.shape:
            raise SystemExit(f"{key}: the file has {tuple(t.shape)}, {cfg} has {tuple(like.shape)}")
        return t

    folded = {}
    with torch.no_grad():
        for name, m in model.named_modules():
            if isinstance(m, Conv):
                m.conv.weight.copy_(take(f"{name}.conv.weight", m.conv.weight))
                b = take(f"{name}.conv.bias", m.bn.bias)
                folded[name] = b
                m.bn.running_mean.zero_()
                m.bn.running_var.fill_(1 - m.bn.eps)
                m.bn.weight.fill_(1)
                m.bn.bias.copy_(b)
        inside = {id(m.conv) for m in model.modules() if isinstance(m, Conv)}
        for name, m in model.named_modules():
            if isinstance(m, torch.nn.Conv2d) and id(m) not in inside:
                m.weight.copy_(take(f"{name}.weight", m.weight))
                if m.bias is not None:
                    m.bias.copy_(take(f"{name}.bias", m.bias))
        if left:
            raise SystemExit(f"weights in the file with no place in {cfg}: {sorted(left)[:5]}")
        if not calibrate:
            return model, names, size

        sums = {}

        def see(name):
            def hook(_, __, out):
                x = out.double()
                n, s, q = sums.get(name, (0, 0, 0))
                sums[name] = (n + x.shape[0] * x.shape[2] * x.shape[3], s + x.sum((0, 2, 3)),
                              q + (x * x).sum((0, 2, 3)))
            return hook

        hooks = [m.conv.register_forward_hook(see(n)) for n, m in model.named_modules() if isinstance(m, Conv)]
        for p in pages:
            model(tensor(p, size))
        for h in hooks:
            h.remove()
        for name, m in model.named_modules():
            if isinstance(m, Conv):
                n, s, q = sums[name]
                mean, var = s / n, (q / n - (s / n) ** 2).clamp(min=0)
                m.bn.running_mean.copy_(mean)
                m.bn.running_var.copy_(var)
                m.bn.weight.copy_((var + m.bn.eps).sqrt())
                m.bn.bias.copy_(mean + folded[name])
    return model, names, size


def largest_difference(model, onnx_path, pages, size) -> tuple[float, float]:
    """Against the ONNX file: the largest difference in a box coordinate (px) and in a class score."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    box = score = 0.0
    for p in pages:
        x = tensor(p, size)
        a = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
        with torch.no_grad():
            b = model(x)[0].numpy()
        box = max(box, float(np.abs(a[:, :4] - b[:, :4]).max()))
        score = max(score, float(np.abs(a[:, 4:] - b[:, 4:]).max()))
    return box, score


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("onnx")
    ap.add_argument("out")
    ap.add_argument("--calibrate", nargs="+", required=True, metavar="PAGE")
    a = ap.parse_args(argv)
    model, names, size = convert(a.onnx, a.calibrate)
    box, score = largest_difference(model, a.onnx, a.calibrate[:5], size)
    print(f"against the ONNX file: boxes within {box:.4f} px, scores within {score:.6f}")
    if box > 0.5 or score > 1e-3:
        sys.exit("not the same model: nothing written")
    from ultralytics.cfg import get_cfg
    model.args = {**vars(get_cfg()), "imgsz": size, "task": "detect", "model": "yolov8m.yaml"}
    model.task = "detect"
    torch.save({"model": model.half(), "ema": None, "epoch": -1, "optimizer": None, "train_args": model.args},
               Path(a.out))
    print(f"wrote {a.out}: {len(names)} classes, {size} px, calibrated on {len(a.calibrate)} pages")


if __name__ == "__main__":
    main()
