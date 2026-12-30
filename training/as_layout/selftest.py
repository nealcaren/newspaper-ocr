"""Checks onnx_to_pt.py on a small random YOLOv8 (python selftest.py; needs ultralytics and onnx, no data, CPU)."""
import copy
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
from ultralytics.nn.tasks import DetectionModel

from onnx_to_pt import convert, largest_difference, tensor

CFG, SIZE = "yolov8n.yaml", 320


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        pages = []
        for i in range(4):
            im = cv2.resize(rng.integers(0, 255, (12, 9, 3), np.uint8), (240, 320), interpolation=cv2.INTER_NEAREST)
            pages.append(d / f"{i}.png")
            cv2.imwrite(str(pages[-1]), im)
        m = DetectionModel(CFG, nc=3, verbose=False).train()
        with torch.no_grad():
            for w in m.parameters():                                # equal tensors are stored once in an ONNX file
                w.add_(0.01 * torch.randn_like(w))
            for _ in range(20):                                     # BatchNorm statistics of its own
                m(torch.cat([tensor(p, SIZE) for p in pages]))
        m = copy.deepcopy(m).eval().fuse(verbose=False)
        m.model[-1].export, m.model[-1].format = True, "onnx"
        torch.onnx.export(m, torch.zeros(1, 3, SIZE, SIZE), str(d / "m.onnx"), opset_version=17, dynamo=False)
        proto = onnx.load(str(d / "m.onnx"))
        onnx.helper.set_model_props(proto, {"names": "{0: 'a', 1: 'b', 2: 'c'}"})
        onnx.save(proto, str(d / "m.onnx"))

        def shift(model):                                           # how far training mode moves its raw outputs
            x = torch.cat([tensor(p, SIZE) for p in pages])
            with torch.no_grad():
                a, b = copy.deepcopy(model).eval().model[0](x), copy.deepcopy(model).train().model[0](x)
            return float((a - b).abs().mean())

        plain, names, size = convert(d / "m.onnx", pages, CFG, calibrate=False)
        fitted, _, _ = convert(d / "m.onnx", pages, CFG)
        assert (len(names), size) == (3, SIZE)
        for model in (plain, fitted):
            box, score = largest_difference(model, d / "m.onnx", pages, SIZE)
            assert box < 0.05 and score < 1e-4, (box, score)
        assert shift(fitted) < 1e-3 < shift(plain), (shift(fitted), shift(plain))
        try:
            convert(d / "m.onnx", pages, "yolov8s.yaml")
        except SystemExit:
            pass
        else:
            raise AssertionError("a model of another size was accepted")
    print("ok")


if __name__ == "__main__":
    main()
