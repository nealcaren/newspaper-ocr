"""American Stories YOLO-based layout and line detector.

Uses YOLOv8 ONNX models from the American Stories pipeline to detect
layout regions and text lines in newspaper page images.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, floor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from torchvision.ops import nms

from newspaper_ocr.detectors.base import Detector
from newspaper_ocr.models import BBox, Line, PageLayout, Region

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LAYOUT_CLASSES: dict[int, str] = {
    0: "article",
    1: "author",
    2: "cartoon_or_advertisement",
    3: "headline",
    4: "image_caption",
    5: "masthead",
    6: "newspaper_header",
    7: "page_number",
    8: "photograph",
    9: "table",
}

LAYOUT_TYPES_FOR_LINES: set[str] = {
    "article",
    "headline",
    "author",
    "image_caption",
}

_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "newspaper-ocr" / "models"
#: Public Hugging Face model repo hosting the American Stories ONNX models,
#: downloaded on demand (and cached by huggingface_hub) when not found locally.
HF_MODEL_REPO = "NealCaren/american-stories-onnx"
#: The Hub commit the models are fetched at (unchanged since 2026-09-12; the Dangerous Press runs used it), so a
#: later upload can't change layouts under a pinned profile.
HF_MODEL_REVISION = "2558a02376901ad18afd296f88e5e4554fa1b36b"
_DROPBOX_FALLBACK = Path(
    "/Users/nealcaren/Dropbox/american-stories/american_stories_models"
)

LAYOUT_MODEL_FILENAME = "layout_model_new.onnx"
LINE_MODEL_FILENAME = "line_model_new.onnx"

#: Fallbacks for models exported with dynamic axes, which don't report a size.
#: The two models genuinely differ — the published layout model is 1280 and the
#: line model 640 — so these are per-model, not one shared constant.
LAYOUT_INPUT_SIZE = 1280
LINE_INPUT_SIZE = 640


# ---------------------------------------------------------------------------
# YOLO helpers
# ---------------------------------------------------------------------------


def _model_input_spec(
    session: ort.InferenceSession, default_size: int
) -> tuple[str, int]:
    """Return the input tensor's name and square side length for a model.

    The side length has to come from the model rather than a constant: the
    published layout model takes 1280x1280 while the line model takes 640x640,
    and feeding either the other's size is a hard InferenceSession failure.
    Models exported with dynamic axes report symbolic dimensions instead of
    integers, so *default_size* covers that case.
    """
    spec = session.get_inputs()[0]
    dims = [d for d in spec.shape[-2:] if isinstance(d, int) and d > 0]
    size = dims[0] if len(dims) == 2 and dims[0] == dims[1] else default_size
    return spec.name, size


def _letterbox(
    im: np.ndarray,
    new_shape: tuple[int, int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, tuple[float, float], tuple[float, float]]:
    """Resize and pad image while meeting stride-multiple constraints."""
    shape = im.shape[:2]  # (height, width)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    r = min(r, 1.0)

    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw = (new_shape[1] - new_unpad[0]) / 2
    dh = (new_shape[0] - new_unpad[1]) / 2

    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(
        im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return im, (r, r), (dw, dh)


def _letterboxed(width: int, height: int, size: int) -> tuple[float, float, float, float]:
    """Where :func:`_letterbox` puts a *width* x *height* image in a square of *size*: (its width and height there,
    its left and top).  An image smaller than the square is centred at its own size, not enlarged."""
    side = float(size)
    if width <= size and height <= size:
        return width, height, (side - width) / 2, (side - height) / 2
    if width > height:
        return side, (height / width) * side, 0.0, side * ((1 - (height / width)) / 2)
    return side * (width / height), side, side * ((1 - (width / height)) / 2), 0.0


def _xywh2xyxy(x: torch.Tensor) -> torch.Tensor:
    """Convert boxes from [x_center, y_center, w, h] to [x0, y0, x1, y1]."""
    y = x.clone()
    y[..., 0] = x[..., 0] - x[..., 2] / 2
    y[..., 1] = x[..., 1] - x[..., 3] / 2
    y[..., 2] = x[..., 0] + x[..., 2] / 2
    y[..., 3] = x[..., 1] + x[..., 3] / 2
    return y


def _nms_yolov8(
    prediction: torch.Tensor,
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    max_det: int = 300,
    agnostic: bool = False,
) -> list[torch.Tensor]:
    """YOLOv8-format NMS: prediction shape (batch, num_classes+4, num_boxes)."""
    if isinstance(prediction, (list, tuple)):
        prediction = prediction[0]

    bs = prediction.shape[0]
    nc = prediction.shape[1] - 4
    xc = prediction[:, 4 : 4 + nc].amax(1) > conf_thres

    max_wh = 7680
    max_nms = 30000
    output = [torch.zeros((0, 6), device=prediction.device)] * bs

    for xi, x in enumerate(prediction):
        x = x.transpose(0, -1)[xc[xi]]
        if not x.shape[0]:
            continue

        box, cls = x[:, :4], x[:, 4 : 4 + nc]
        box = _xywh2xyxy(box)
        conf, j = cls.max(1, keepdim=True)
        x = torch.cat((box, conf, j.float()), 1)[conf.view(-1) > conf_thres]

        n = x.shape[0]
        if not n:
            continue
        x = x[x[:, 4].argsort(descending=True)[:max_nms]]

        c = x[:, 5:6] * (0 if agnostic else max_wh)
        boxes, scores = x[:, :4] + c, x[:, 4]
        i = torch.ops.torchvision.nms(boxes, scores, iou_thres)
        i = i[:max_det]
        output[xi] = x[i]

    return output


# ---------------------------------------------------------------------------
# Layout detection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WeakBoxes:
    """Which of a layout model's boxes to keep when it is unsure of many: the sure ones, then unsure ones where little
    is covered yet, so that a column the model half saw is read and a doubtful box over a good one is not.

    The values are those fixed for the YOLOv8m tuned on agent-corrected American Stories boxes, on 25 development and
    38 coverage pages, before any page of its tests was laid out.  They mean nothing for another model."""

    #: Confidence from which a box of each label is sure...
    article: float = 0.52
    cartoon_or_advertisement: float = 0.42
    headline: float = 0.14
    #: ...and of any other label.
    other: float = 0.28
    #: Of two boxes that share more than this of their union, whatever their labels, the less confident goes.
    overlap: float = 0.7
    #: An unsure box is looked at from this confidence on...
    lowest: float = 0.03
    #: ...and kept if at most this share of it is inside boxes already kept...
    taken: float = 0.25
    #: ...none of which has more than this share of itself inside it.
    holds: float = 0.5

    def cutoff(self, label: str) -> float:
        return getattr(self, label) if label in ("article", "cartoon_or_advertisement", "headline") else self.other

    def pick(self, found: list) -> list:
        """*found* (label, box, confidence), the most confident first -> (label, box, whether it is weak): the sure
        boxes, then the weak ones kept."""
        kept = [(label, box, False) for label, box, conf in found if conf >= self.cutoff(label)]
        for label, box, conf in found:
            if conf >= self.cutoff(label):
                continue
            if conf < self.lowest:
                break
            inside = [(_inter(box, b), _area(b)) for _, b, _ in kept]
            if (sum(i for i, _ in inside) <= self.taken * _area(box)
                    and all(i <= self.holds * a for i, a in inside)):
                kept.append((label, box, True))
        return kept


class DroppedBoxes:
    """Boxes the model drew that lost to a surer box they share some of their area with (:func:`_scored_boxes`), kept
    where no box is left over their print: a column of classified ads that overlaps a small ad by a tenth would
    otherwise go unread whole.  Only the part no other box covers is kept, so nothing is read twice."""

    #: Boxes from this confidence on are looked at...
    lowest = 0.10
    #: ...those that share more than this of their union being one box.
    same = 0.7
    #: A row (then a column) of a box is free when this much of it is in no other box.
    free = 0.7
    #: The free part must be at least this much of the box...
    share = 0.3
    #: ...and as high and as wide as this share of the page's width.
    least = 0.02

    @classmethod
    def pick(cls, found: list, dropped: list, page: tuple[int, int]) -> list:
        """What to add to *found* (label, box) of *dropped* (label, box, confidence), the surest first, on a page of
        *page* (height, width) px: (label, box)."""
        K = 4                                              # px to a cell of the map
        taken = np.zeros((page[0] // K + 1, page[1] // K + 1), bool)

        def cells(b):
            return slice(b[1] // K, -(-b[3] // K)), slice(b[0] // K, -(-b[2] // K))

        for _, b in found:
            taken[cells(b)] = True
        least, out = max(1, round(cls.least * page[1] / K)), []
        for label, box, _ in sorted(dropped, key=lambda d: -d[2]):
            spot = ~taken[cells(box)]
            for top, end in cls._runs(spot.mean(axis=1) >= cls.free):
                for left, right in cls._runs(spot[top:end].mean(axis=0) >= cls.free):
                    if min(end - top, right - left) < least or (end - top) * (right - left) < cls.share * spot.size:
                        continue
                    x0, y0 = box[0] // K * K, box[1] // K * K
                    b = (max(box[0], x0 + left * K), max(box[1], y0 + top * K),
                         min(box[2], x0 + right * K), min(box[3], y0 + end * K))
                    out.append((label, b))
                    taken[cells(b)] = True
        return out

    @staticmethod
    def _runs(free) -> list[tuple[int, int]]:
        at = np.flatnonzero(np.diff(np.concatenate([[0], free.astype(np.int8), [0]])))
        return [(int(a), int(b)) for a, b in zip(at[::2], at[1::2])]


def _area(b) -> int:
    return (b[2] - b[0]) * (b[3] - b[1])


def _inter(a, b) -> int:
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _layout_boxes(
    session: ort.InferenceSession,
    input_name: str,
    ca_img: np.ndarray,
    size: int,
    inner: int | None = None,
    shape: tuple[int, int] | None = None,
) -> list[tuple[str, tuple[int, int, int, int]]]:
    """The model's regions, as (class label, box in *ca_img*'s px)."""
    return [(label, box) for label, box, _ in _scored_boxes(session, input_name, ca_img, size, inner, shape=shape)]


def _scored_boxes(
    session: ort.InferenceSession,
    input_name: str,
    ca_img: np.ndarray,
    size: int,
    inner: int | None = None,
    overlap: float = 0.1,
    shape: tuple[int, int] | None = None,
    dropped: list | None = None,
) -> list[tuple[str, tuple[int, int, int, int], float]]:
    """The model's regions, as (class label, box in *ca_img*'s px, confidence), the most confident first; of two that
    share more than *overlap* of their union the less confident goes.  With *inner* the page is drawn that big in the
    middle of the model's square of *size*, instead of filling it.  *shape* (height, width) is the model's input where
    it is that square with some of its grey border left off (:func:`_shape_for`).  *dropped*, a list, is given the boxes
    that lost to another, in the same form (for :class:`DroppedBoxes`)."""
    inner = inner or size
    im = _letterbox(ca_img, shape or (inner, inner))[0]
    edge = (size - inner) // 2
    if edge:
        im = cv2.copyMakeBorder(im, edge, edge, edge, edge, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    im = im.transpose((2, 0, 1))[::-1]  # HWC->CHW, BGR->RGB
    im = np.expand_dims(np.ascontiguousarray(im), axis=0).astype(np.float32) / 255.0

    predictions = session.run(None, {input_name: im})
    raw = torch.from_numpy(predictions[0])
    predictions = _nms_yolov8(raw, conf_thres=0.01, iou_thres=overlap, max_det=2000, agnostic=True)[0]

    im_height, im_width = ca_img.shape[:2]
    # Compute rescaling from the letterboxed square back to the original
    w_ratio, h_ratio, w_trans, h_trans = _letterboxed(im_width, im_height, inner)
    w_trans, h_trans = w_trans + edge, h_trans + edge
    if shape:
        w_trans, h_trans = w_trans - (size - shape[1]) / 2, h_trans - (size - shape[0]) / 2

    def on_page(predictions):
        found = []
        for bbox, conf, pred_class in zip(predictions[:, :4], predictions[:, 4], predictions[:, -1]):
            x0, y0, x1, y1 = torch.round(bbox)
            x0 = int(floor((x0.item() - w_trans) * im_width / w_ratio))
            y0 = int(floor((y0.item() - h_trans) * im_height / h_ratio))
            x1 = int(ceil((x1.item() - w_trans) * im_width / w_ratio))
            y1 = int(ceil((y1.item() - h_trans) * im_height / h_ratio))

            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(im_width, x1), min(im_height, y1)

            if x1 <= x0 or y1 <= y0:
                continue
            found.append((LAYOUT_CLASSES.get(int(pred_class.item()), "unknown"), (x0, y0, x1, y1), conf.item()))
        return found

    kept = on_page(predictions)
    if dropped is not None:
        more = _nms_yolov8(raw, conf_thres=DroppedBoxes.lowest, iou_thres=DroppedBoxes.same, max_det=2000, agnostic=True)[0]
        have = {(label, box) for label, box, _ in kept}
        dropped += [d for d in on_page(more) if d[:2] not in have]
    return kept


#: Most pages are far from square, and the grey beside them in the model's square is a quarter of its work.  For a
#: square of this many px, what its short side can be cut to: a page that leaves...
#: Only the second look (896), which can only lengthen boxes.  The first takes the full square: cut to 1024, other faint
#: boxes passed the 0.01 cut-off, many inside or around others, and 25% more words were in two crops (38 E15 pages).
SHORT_SIDE = {896: 768}
#: ...this much grey on either side there is looked at in that shape.
SHAPE_EDGE = 16


def _shape_for(width: int, height: int, size: int) -> tuple[int, int]:
    """The input (height, width) for a *width* x *height* page at the size a square of *size* draws it: the square,
    or with a shorter side where the page leaves room."""
    r, short = min(size / width, size / height, 1.0), SHORT_SIDE.get(size, size)
    if round(min(width, height) * r) + 2 * SHAPE_EDGE > short:
        return size, size
    return (size, short) if height >= width else (short, size)


def _grid(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """What a YOLOv8 export has fixed in it for an input this big: its cells' middles (1, 2, n) and strides (1, n)."""
    points, strides = [], []
    for s in (8, 16, 32):
        y, x = np.meshgrid(np.arange(height // s) + 0.5, np.arange(width // s) + 0.5, indexing="ij")
        points.append(np.stack([x.ravel(), y.ravel()]))
        strides.append(np.full(x.size, s))
    return np.concatenate(points, 1)[None].astype(np.float32), np.concatenate(strides)[None].astype(np.float32)


def _resized_model(path: str | Path, size: int, new: tuple[int, int]) -> bytes:
    """The YOLOv8 model at *path*, made for a square of *size*, for an input of *new* (height, width): the same
    weights, with the
    grid and the shapes the export fixed in it redone.  ValueError if it isn't laid out that way."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(path))
    graph = model.graph
    (points, strides), (new_points, new_strides) = _grid(size, size), _grid(*new)
    n, new_n = strides.size, new_strides.size
    tensors = list(graph.initializer) + [a.t for node in graph.node if node.op_type == "Constant"
                                         for a in node.attribute if a.name == "value"]
    done = {"points": 0, "strides": 0, "shapes": 0}
    for t in tensors:
        dims = tuple(t.dims)
        if dims not in (points.shape, strides.shape) and not (t.data_type == onnx.TensorProto.INT64 and len(dims) == 1):
            continue
        old = numpy_helper.to_array(t)
        if dims == points.shape and np.array_equal(old, points):
            value, kind = new_points, "points"
        elif dims == strides.shape and np.array_equal(old, strides):
            value, kind = new_strides, "strides"
        elif len(dims) == 1 and old.size > 1 and old[-1] == n:          # a Reshape's target
            value, kind = np.append(old[:-1], new_n).astype(np.int64), "shapes"
        else:
            continue
        t.CopyFrom(numpy_helper.from_array(value, t.name))
        done[kind] += 1
    if not all(done.values()):
        raise ValueError(f"not a YOLOv8 export for a {size}-px square: found {done}")
    for dim, value in zip(graph.input[0].type.tensor_type.shape.dim[2:], new):
        dim.dim_value = value
    graph.output[0].type.tensor_type.shape.dim[2].dim_value = new_n
    del graph.value_info[:]
    return model.SerializeToString()


#: The model can't draw a box taller than 75% of its square (its edges are at most 15 cells of 32 px from the box's
#: middle), so a longer column is cut.  Boxes from this share of the square on are looked at again...
TALL = 0.70
#: ...on the page drawn at this share of the square, where a column as tall as the page fits in a box.
TALL_INNER = 0.70
#: Kinds of region the two looks may tell apart differently: a column of classified ads can be either.
_COLUMN = {"article", "cartoon_or_advertisement"}


def _share(a0: int, a1: int, b0: int, b1: int) -> float:
    """How much of the shorter of two stretches they have in common."""
    return max(0, min(a1, b1) - max(a0, b0)) / max(1, min(a1 - a0, b1 - b0))


def _lengthen(found: list, again: list, tall: float) -> list:
    """*found* with each box at least *tall* px high as long as the box of the same column in *again*, up to the
    regions above and below it.  It keeps its own label."""
    out = []
    for i, (label, (x0, y0, x1, y1)) in enumerate(found):
        if y1 - y0 >= tall:
            same = [c for lab, c in again if (lab == label or {lab, label} <= _COLUMN) and c[3] - c[1] > y1 - y0
                    and min(x1, c[2]) - max(x0, c[0]) >= 0.7 * (max(x1, c[2]) - min(x0, c[0]))
                    and min(y1, c[3]) - max(y0, c[1]) >= 0.8 * (y1 - y0)]
            if same:
                best = max(same, key=lambda c: min(x1, c[2]) - max(x0, c[0]))
                over = [b for j, (_, b) in enumerate(found) if j != i and _share(x0, x1, b[0], b[2]) > 0.2]
                # a region across the box's old end is a neighbour too: the box doesn't grow over it
                top = max((b[3] for b in over if b[1] < y0 and b[3] < y1), default=0)
                bottom = min((b[1] for b in over if b[3] > y1 and b[1] > y0), default=best[3])
                y0, y1 = min(y0, max(best[1], top)), max(y1, min(best[3], bottom))
        out.append((label, (x0, y0, x1, y1)))
    return out


def _look_again(found: list, page: tuple[int, int], size: int, look) -> list:
    """*found*, (label, box) on a page of *page* (height, width) px, with its tall columns read to their end: if there
    is one, the page is looked at once more by *look*, which takes the side to draw it at and gives (label, box)."""
    tall = TALL * max(size, *page)                         # in page px: a smaller page isn't enlarged
    if not any(y1 - y0 >= tall for _, (_, y0, _, y1) in found):
        return found
    return _lengthen(found, look(int(size * TALL_INNER) // 32 * 32), tall)


def _run_layout_detection(
    session: ort.InferenceSession,
    input_name: str,
    ca_img: np.ndarray,
    size: int = LAYOUT_INPUT_SIZE,
    shaped=None,
    dropped: list | None = None,
) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Detect layout regions on a full page image (BGR numpy): a list of (class_label, (x0, y0, x1, y1)).

    *shaped*, if given, returns a session of the same model for another input (its height and width), or None.  The
    second look, for tall columns, is then taken without the grey around the page (:data:`SHORT_SIDE`); otherwise it
    takes the full square too, which gives nearly the same boxes, more slowly.  *dropped*: as in :func:`_scored_boxes`,
    from the first look.
    """
    height, width = ca_img.shape[:2]

    def look(side):                                        # the page at the size a square of *side* draws it
        shape = _shape_for(width, height, side)
        own = shaped(*shape) if shaped and shape != (size, size) else None
        if own is not None:
            return _layout_boxes(own, input_name, ca_img, side, shape=shape)
        return _layout_boxes(session, input_name, ca_img, size, side)

    first = [(label, box) for label, box, _ in _scored_boxes(session, input_name, ca_img, size, size, dropped=dropped)]
    return _look_again(first, (height, width), size, look)


# ---------------------------------------------------------------------------
# Line detection
# ---------------------------------------------------------------------------


def _get_crops_from_layout_image(
    image: Image.Image,
) -> list[Image.Image]:
    """Chunk tall layout regions into overlapping crops for line detection."""
    im_width, im_height = image.size
    if im_height <= im_width * 2:
        return [image]

    y0 = 0
    y1 = im_width * 2
    crops: list[Image.Image] = []
    while y1 <= im_height:
        crops.append(image.crop((0, y0, im_width, y1)))
        y0 += int(im_width * 1.5)
        y1 += int(im_width * 1.5)
    crops.append(image.crop((0, y0, im_width, im_height)))
    return crops


def _readjust_line_detections(
    line_preds: list[tuple[list[tuple[int, int, int, int]], torch.Tensor, torch.Tensor]],
    orig_img_width: int,
) -> list[tuple[float, float, float, float]]:
    """Merge line detections from overlapping crops back to layout coords."""
    y0 = 0
    dif = int(orig_img_width * 1.5)
    all_preds: list[tuple[float, ...]] = []

    for preds, probs, _labels in line_preds:
        for i, pred in enumerate(preds):
            all_preds.append(
                (pred[0], pred[1] + y0, pred[2], pred[3] + y0, probs[i].item())
            )
        y0 += dif

    all_preds_t = torch.tensor(all_preds)
    final: list[tuple[float, float, float, float]] = []
    if all_preds_t.dim() > 1 and all_preds_t.shape[0] > 0:
        keep = nms(all_preds_t[:, :4], all_preds_t[:, -1], iou_threshold=0.15)
        filtered = all_preds_t[keep, :4]
        filtered = filtered[filtered[:, 1].sort()[1]]  # sort by y
        for pred in filtered:
            px0, py0, px1, py1 = torch.round(pred)
            final.append((px0.item(), py0.item(), px1.item(), py1.item()))

    return final


def _run_line_detection(
    session: ort.InferenceSession,
    input_name: str,
    layout_crops: list[tuple[str, tuple[int, int, int, int], Image.Image]],
    size: int = LINE_INPUT_SIZE,
) -> list[tuple[int, str, tuple[int, int, int, int], tuple[int, int, int, int], Image.Image]]:
    """Run line detection on text-bearing layout regions.

    Returns list of (layout_idx, class_label, layout_bbox, page_bbox, pil_line_crop).
    """
    all_lines: list[tuple[int, str, tuple[int, int, int, int], tuple[int, int, int, int], Image.Image]] = []

    for layout_idx, (class_label, layout_bbox, layout_crop) in enumerate(layout_crops):
        if class_label not in LAYOUT_TYPES_FOR_LINES:
            continue

        im_width, im_height = layout_crop.size
        chunks = _get_crops_from_layout_image(layout_crop)

        chunk_preds: list[tuple[list[tuple[int, int, int, int]], torch.Tensor, torch.Tensor]] = []
        for chunk in chunks:
            chunk_cv = cv2.cvtColor(np.array(chunk), cv2.COLOR_RGB2BGR)
            im = _letterbox(chunk_cv, (size, size))[0]
            im = im.transpose((2, 0, 1))[::-1]
            im = (
                np.expand_dims(np.ascontiguousarray(im), axis=0).astype(np.float32)
                / 255.0
            )

            preds = session.run(None, {input_name: im})
            preds = torch.from_numpy(preds[0])
            preds = _nms_yolov8(
                preds, conf_thres=0.2, iou_thres=0.15, max_det=200
            )[0]

            preds = preds[preds[:, 1].sort()[1]]  # sort by y
            line_bboxes = preds[:, :4]
            line_confs = preds[:, -2]
            line_labels = preds[:, -1]

            chunk_w, chunk_h = chunk.size
            _, h_ratio, _, h_trans = _letterboxed(chunk_w, chunk_h, size)

            line_proj_crops: list[tuple[int, int, int, int]] = []
            for bbox in line_bboxes:
                bx0, by0, bx1, by1 = torch.round(bbox)
                lx0 = 0
                ly0 = int(floor((by0.item() - h_trans) * chunk_h / h_ratio))
                lx1 = chunk_w
                ly1 = int(ceil((by1.item() - h_trans) * chunk_h / h_ratio))
                line_proj_crops.append((lx0, ly0, lx1, ly1))

            chunk_preds.append((line_proj_crops, line_confs, line_labels))

        line_bboxes_in_layout = _readjust_line_detections(chunk_preds, im_width)

        lx0_page, ly0_page = layout_bbox[0], layout_bbox[1]
        for line_bbox in line_bboxes_in_layout:
            x0 = max(0, int(line_bbox[0]))
            y0 = max(0, int(line_bbox[1]))
            x1 = min(im_width, int(line_bbox[2]))
            y1 = min(im_height, int(line_bbox[3]))

            if x1 <= x0 or y1 <= y0:
                continue

            line_crop = layout_crop.crop((x0, y0, x1, y1))
            if line_crop.size[0] == 0 or line_crop.size[1] == 0:
                continue

            page_bbox = (
                lx0_page + x0,
                ly0_page + y0,
                lx0_page + x1,
                ly0_page + y1,
            )

            all_lines.append(
                (layout_idx, class_label, layout_bbox, page_bbox, line_crop)
            )

    return all_lines


# ---------------------------------------------------------------------------
# Detector class
# ---------------------------------------------------------------------------


def _resolve_model_path(
    explicit: str | Path | None,
    filename: str,
    model_dir: Path | None,
) -> Path:
    """Resolve a model path, checking explicit path, model_dir, cache, and fallback."""
    if explicit is not None:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Model file not found: {p}")

    # Check model_dir if given
    if model_dir is not None:
        p = Path(model_dir) / filename
        if p.is_file():
            return p

    # Check default cache
    p = _DEFAULT_CACHE_DIR / filename
    if p.is_file():
        return p

    # Download from the Hugging Face Hub (cached by huggingface_hub thereafter)
    try:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo_id=HF_MODEL_REPO, filename=filename, revision=HF_MODEL_REVISION))
    except Exception:
        pass

    # Local Dropbox fallback (maintainer machine only)
    p = _DROPBOX_FALLBACK / filename
    if p.is_file():
        return p

    raise FileNotFoundError(
        f"Could not find {filename}. Searched: {model_dir or '(none)'}, "
        f"{_DEFAULT_CACHE_DIR}, hf:{HF_MODEL_REPO}, {_DROPBOX_FALLBACK}"
    )


@lru_cache(maxsize=None)
def layout_model_id(path: str) -> str:
    """A layout model file by its name and content (``name.onnx@`` and the first 12 of its sha256): what outputs
    record, the same on every machine."""
    import hashlib

    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Model file not found: {p}")
    if p.suffix != ".onnx":
        raise ValueError(f"{p.name}: a layout model is an ONNX file (from a YOLO checkpoint: yolo export format=onnx imgsz=1280)")
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return f"{p.name}@{h.hexdigest()[:12]}"


def _check_labels(session, path) -> None:
    """Refuse a layout model whose own list of labels (which a YOLO export carries) isn't American Stories'."""
    import ast

    try:
        names = ast.literal_eval(session.get_modelmeta().custom_metadata_map["names"])
    except (AttributeError, KeyError, SyntaxError, ValueError):
        return                                             # a file without one: nothing to check
    if dict(names) != LAYOUT_CLASSES:
        raise ValueError(f"{Path(path).name} has other labels than American Stories' layout model: {names}")


#: ONNX Runtime errors that mean the model file itself is bad: retrying the
#: session on another provider can't help. Not exhaustive: an unsupported IR
#: version raises a plain Fail, which is retried on CPU and fails there too.
_MODEL_ERRORS = {"InvalidProtobuf", "InvalidGraph", "NoSuchFile", "NoModel", "NotImplemented",
                 "InvalidArgument", "ModelLoaded"}


class AsYoloDetector(Detector):
    """American Stories YOLO detector for newspaper layout and line detection.

    Uses YOLOv8 ONNX models to first detect layout regions (articles, headlines,
    etc.) then detect individual text lines within text-bearing regions.

    Parameters
    ----------
    model_dir : str or Path, optional
        Directory containing both layout and line ONNX models.
    layout_model : str or Path, optional
        Explicit path to the layout detection ONNX model.
    line_model : str or Path, optional
        Explicit path to the line detection ONNX model.
    threads : int, optional
        ONNX Runtime intra-op threads per session (default 1).  ONNX
        Runtime's own default is a thread per core of the whole machine,
        pinned; on a shared cluster node that is several times the job's
        CPUs (36 threads in a 10-CPU Longleaf job, with
        ``pthread_setaffinity_np`` errors); with 8 page workers each running
        a detector, that default made layout ~3x slower.  On a single page,
        one thread was no slower than two (3.49 s/page each; the default
        4.54).  ``None`` keeps ONNX Runtime's default.
    providers : list of str, optional
        ONNX Runtime execution providers.  Default: CUDA first when this
        ONNX Runtime build has it (``onnxruntime-gpu``), then CPU; if the CUDA
        session fails to start, the detector logs why and uses CPU.  A list
        given here is used as is.
    region_images : bool, optional
        Whether regions carry their part of the page (default).  Without it a caller that cuts its own crops saves
        the time; line detection needs the images and makes them either way.
    weak_boxes : WeakBoxes or bool, optional
        For a layout model that gives many unsure boxes (the YOLOv8m tuned on corrected boxes, given as
        *layout_model*): keep the sure ones, and unsure ones only where little is covered
        (:class:`WeakBoxes`; True for its values).  Default off: every box from confidence 0.01, as the
        American Stories model needs.  The second look at a tall column is picked the same way.  Unsure
        regions carry ``source="weak"``.
    keep_dropped : bool, optional
        Keep a box that lost to a surer one it overlaps where no other box covers its print
        (:class:`DroppedBoxes`).  Default off.  Such regions carry ``source="dropped"``.
    """

    # AS's boxes are already the units (articles, headlines, bylines, ads).
    # LayoutProcessor's dedup drops a headline inside an article box and its
    # merge fuses neighbouring articles: on 40 Chronicling America pages they
    # kept 33% of American Stories' own boxes and 19% of its headlines, against
    # 80% and 76% for the boxes as detected.
    layout_overlaps = "keep"

    def __init__(
        self,
        model_dir: str | Path | None = None,
        layout_model: str | Path | None = None,
        line_model: str | Path | None = None,
        skip_lines: bool = False,
        threads: int | None = 1,
        providers: list[str] | None = None,
        weak_boxes: WeakBoxes | bool | None = None,
        region_images: bool = True,
        keep_dropped: bool = False,
    ):
        if keep_dropped and weak_boxes:
            raise ValueError("keep_dropped is for a model used without weak_boxes")
        self._keep_dropped = keep_dropped
        self._region_images = region_images or not skip_lines
        self._weak_boxes = WeakBoxes() if weak_boxes is True else weak_boxes or None
        self._skip_lines = skip_lines
        opts = ort.SessionOptions()
        if threads is not None:
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
        auto = providers is None
        if auto:
            available = ort.get_available_providers()
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                         if p in available] or None

        def session(path, model=None, opts=opts):         # *model*: its bytes, when they aren't the file's
            model = str(path) if model is None else model
            # CUDA listed by the build doesn't mean it starts (missing CUDA/cuDNN
            # libraries, no device); some of those failures are a native Fail
            # that skips ORT's own CPU fallback. When CUDA was our pick, not the
            # caller's, retry on CPU; explicit providers are used as given, and a
            # broken model file is never retried (it would fail on CPU too and
            # hide the real error).
            try:
                return ort.InferenceSession(model, sess_options=opts, providers=providers)
            except Exception as e:  # noqa: BLE001  (ORT's native errors share no base class)
                if (not (auto and providers and providers[0] == "CUDAExecutionProvider")
                        or type(e).__name__ in _MODEL_ERRORS):
                    raise
                try:
                    cpu = ort.InferenceSession(model, sess_options=opts,
                                               providers=["CPUExecutionProvider"])
                except Exception as e2:  # noqa: BLE001
                    raise e2 from e
                logger.warning("AS-YOLO: CUDA session failed for %s (%s); using CPU",
                               Path(path).name, e)
                return cpu
        model_dir_path = Path(model_dir) if model_dir is not None else None

        layout_path = _resolve_model_path(
            layout_model, LAYOUT_MODEL_FILENAME, model_dir_path
        )

        logger.info("Loading layout model from %s", layout_path)
        self._layout_session = session(layout_path)
        if layout_model is not None:
            _check_labels(self._layout_session, layout_path)
        self._layout_input_name, self._layout_input_size = _model_input_spec(
            self._layout_session, LAYOUT_INPUT_SIZE
        )
        self._layout_path, self._session = layout_path, session
        self._small_opts = ort.SessionOptions()
        if threads is not None:
            self._small_opts.intra_op_num_threads = threads
            self._small_opts.inter_op_num_threads = 1
        self._small_opts.enable_cpu_mem_arena = False      # ~0.2 GB less in each layout worker, and no slower
        self._shaped_sessions: dict[tuple[int, int], ort.InferenceSession | None] = {}

        if not skip_lines:
            line_path = _resolve_model_path(
                line_model, LINE_MODEL_FILENAME, model_dir_path
            )
            logger.info("Loading line model from %s", line_path)
            self._line_session = session(line_path)
            self._line_input_name, self._line_input_size = _model_input_spec(
                self._line_session, LINE_INPUT_SIZE
            )

    def _shaped_layout_session(self, height: int, width: int) -> ort.InferenceSession | None:
        """The layout model for an input of this size, made when first needed; None if it can't be (the page then
        takes the full square: slower, and its boxes can differ by a few px)."""
        shape = height, width
        if shape not in self._shaped_sessions:
            try:
                made = self._session(self._layout_path, _resized_model(self._layout_path, self._layout_input_size, shape),
                                     self._small_opts)
            except Exception as e:  # noqa: BLE001 - no onnx, another kind of model: the full square always works
                logger.warning("AS-YOLO: no %d x %d copy of %s (%s); pages take the full square, more slowly",
                               height, width, Path(self._layout_path).name, e)
                made = None
            self._shaped_sessions[shape] = made
        return self._shaped_sessions[shape]

    def detect(self, image: Image.Image) -> PageLayout:
        """Detect layout regions and text lines in a newspaper page image.

        Parameters
        ----------
        image : PIL.Image.Image
            Full page image (RGB).

        Returns
        -------
        PageLayout
            Detected regions with nested lines containing cropped images.
        """
        # Convert PIL RGB to OpenCV BGR
        img_array = np.array(image)
        if img_array.ndim == 2:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)
        elif img_array.shape[2] == 4:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
        else:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

        # Layout detection
        weak: set[int] = set()
        spared = 0                                         # boxes of keep_dropped, the last ones
        if self._weak_boxes is None:
            dropped = [] if self._keep_dropped else None
            boxes = _run_layout_detection(
                self._layout_session,
                self._layout_input_name,
                img_array,
                self._layout_input_size,
                self._shaped_layout_session,
                dropped,
            )
            more = DroppedBoxes.pick(boxes, dropped, img_array.shape[:2]) if dropped else []
            boxes, spared = boxes + more, len(more)
        else:
            size, name = self._layout_input_size, self._layout_input_name

            def look(inner: int) -> list:
                small = self._shaped_layout_session(inner, inner)
                session, square = (self._layout_session, size) if small is None else (small, inner)
                again = _scored_boxes(session, name, img_array, square, inner, self._weak_boxes.overlap)
                return [(label, box) for label, box, _ in self._weak_boxes.pick(again)]

            picked = self._weak_boxes.pick(_scored_boxes(
                self._layout_session, name, img_array, size, overlap=self._weak_boxes.overlap))
            # as many boxes, in the same order: each stays weak or not
            boxes = _look_again([(label, box) for label, box, _ in picked], img_array.shape[:2], size, look)
            weak = {i for i, (_, _, w) in enumerate(picked) if w}
        page = Image.fromarray(cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)) if self._region_images else None
        layout_crops = [(label, box, page.crop(box) if page else None) for label, box in boxes]
        logger.info("Detected %d layout regions", len(layout_crops))

        # Line detection (skip for region-mode recognizers on CPU)
        lines_by_region: dict[int, list[tuple[tuple[int, int, int, int], Image.Image]]] = {}
        if not self._skip_lines:
            line_results = _run_line_detection(
                self._line_session,
                self._line_input_name,
                layout_crops,
                self._line_input_size,
            )
            logger.info("Detected %d lines", len(line_results))
            for layout_idx, _cls, _layout_bbox, page_bbox, line_crop in line_results:
                lines_by_region.setdefault(layout_idx, []).append((page_bbox, line_crop))
        else:
            logger.info("Skipping line detection (skip_lines=True)")

        regions: list[Region] = []
        for layout_idx, (class_label, layout_bbox, layout_crop) in enumerate(
            layout_crops
        ):
            lines: list[Line] = []
            for page_bbox, line_crop in lines_by_region.get(layout_idx, []):
                lines.append(
                    Line(
                        bbox=BBox(*page_bbox),
                        image=line_crop,
                    )
                )

            regions.append(
                Region(
                    bbox=BBox(*layout_bbox),
                    image=layout_crop,
                    label=class_label,
                    lines=lines,
                    confidence=1.0,  # Already passed NMS threshold
                    source="weak" if layout_idx in weak else "dropped" if layout_idx >= len(layout_crops) - spared else "",
                )
            )

        return PageLayout(
            image=image,
            regions=regions,
            width=image.width,
            height=image.height,
            lines_detected=not self._skip_lines,
        )
