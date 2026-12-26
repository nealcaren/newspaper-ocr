"""Fine-tune a docTR word detector (DBNet by default; FAST and LinkNet too) on newsprint tiles with ignore regions.

  python train_det.py --train DATA/train/det --val DATA/val/det --out runs/det1 [--arch fast_base]

Data: a folder with images/ and labels.json, as worddet_labels.py --materialize writes it:
  {"<name>.jpg": {"img_dimensions": [w, h], "polygons": {"words": [[[x, y] x4], ...], "ignore": [...]}}}
in tile pixels.  "polygons" are the word labels; "ignore" is ink that is text but not labelled (LoC boxes we
couldn't trust, our unplaced words, labels cut by the tile edge).  Ignore regions are taken out of the loss
(segmentation and threshold maps), except inside a word label, so unlabelled words are neither taught as
background nor as text.

Tiles are used at their own scale, padded with white to --size (as DoctrWords pads its tiles at inference),
with mild scale jitter (--scale-jitter, default ±15%) so the model doesn't learn a single text height.
Output: runs/det1/best and runs/det1/last in docTR's Hub format, loadable by DoctrWords(det_arch=...).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

from common import check_doctr, newsprint, save_hub, seed_all, to_tensor


def xyxy(polys) -> np.ndarray:
    a = np.asarray(polys, dtype=np.float32).reshape(-1, 4, 2)
    return np.concatenate([a.min(1), a.max(1)], 1) if len(a) else np.zeros((0, 4), np.float32)


class Tiles:
    """Detection tiles with word boxes and ignore boxes (absolute xyxy before transform, relative after)."""

    def __init__(self, root: Path, size: int, train: bool, scale_jitter: float):
        self.root, self.size, self.train, self.jitter = root, size, train, scale_jitter
        labels = json.loads((root / "labels.json").read_text())
        self.items = []
        for n, v in sorted(labels.items()):
            p = v["polygons"]                                 # {"words": [...], "ignore": [...]} or a plain list
            words, ign = (p.get("words", []), p.get("ignore", [])) if isinstance(p, dict) else (p, v.get("ignore", []))
            self.items.append((n, xyxy(words), xyxy(ign)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name, words, ign = self.items[i]
        rnd = random.Random(random.getrandbits(64))           # DataLoader seeds `random` per worker
        img = Image.open(self.root / "images" / name).convert("RGB")
        S = self.size
        s = 1.0
        if self.train and self.jitter:
            s = math.exp(rnd.uniform(math.log(1 - self.jitter), math.log(1 + self.jitter)))
        if s != 1.0:
            img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BILINEAR)
        words, ign = words * s, ign * s
        # a random window of S x S when the (scaled) tile is larger; white padding when smaller
        ox = rnd.randint(0, max(0, img.width - S)) if self.train else 0
        oy = rnd.randint(0, max(0, img.height - S)) if self.train else 0
        canvas = Image.new("RGB", (S, S), "white")
        canvas.paste(img.crop((ox, oy, ox + min(S, img.width), oy + min(S, img.height))), (0, 0))
        shift = np.array([ox, oy, ox, oy], np.float32)
        words, ign = words - shift, ign - shift
        lim = np.array([min(S, img.width - ox), min(S, img.height - oy)] * 2, np.float32)
        words, moved = clip_boxes(words, lim)
        ign = np.concatenate([*clip_boxes(ign, lim, keep=0.0), moved])   # any visible part of an ignore box,
                                                                        # and words mostly cut off by the window
        if self.train:
            canvas = newsprint(canvas, rnd)
        return canvas, {"words": (words / S).astype(np.float32), "ignore": (ign / S).astype(np.float32)}


class Collate:
    """Normalise and stack a batch (a class, so DataLoader workers can pickle it)."""

    def __init__(self, mean, std):
        self.mean, self.std = mean, std

    def __call__(self, batch):
        import torch
        return torch.stack([to_tensor(im, self.mean, self.std) for im, _ in batch]), [t for _, t in batch]


def clip_boxes(b: np.ndarray, lim: np.ndarray, keep: float = 0.6):
    """Clip boxes to [0, lim]; those with under *keep* of their area left go to the second array."""
    if not len(b):
        return b, b
    c = np.clip(b, 0, lim)
    area = lambda x: np.maximum(0, x[:, 2] - x[:, 0]) * np.maximum(0, x[:, 3] - x[:, 1])
    share = area(c) / np.maximum(1e-6, area(b))
    ok = (share >= keep) & (share > 0)
    gone = c[(~ok) & (share > 0)]
    return c[ok], gone


def with_ignore(model):
    """Patch *model*.build_target so a target's "ignore" boxes are left out of the loss (outside word boxes).
    Works for docTR's DBNet, FAST and LinkNet (each weights its loss by the seg_mask this edits)."""
    orig = model.build_target

    def build_target(target, output_shape):
        words = [{k: v for k, v in t.items() if k != "ignore"} for t in target]
        # DBNet: (seg_target, seg_mask, thresh_target, thresh_mask); FAST: (seg_target, seg_mask, kernel);
        # LinkNet: (seg_target, seg_mask).  Every loss term is weighted by seg_mask (and DBNet's L1 by thresh_mask).
        out = list(orig(words, output_shape))
        seg_mask = out[1]
        _, h, w = output_shape
        for i, t in enumerate(target):
            ign = t.get("ignore")
            if ign is None or not len(ign):
                continue
            m = np.zeros((h, w), bool)
            for x0, y0, x1, y1 in ign:
                m[int(y0 * h):math.ceil(y1 * h), int(x0 * w):math.ceil(x1 * w)] = True
            for wb in words[i].values():
                for x0, y0, x1, y1 in wb:
                    m[int(y0 * h):math.ceil(y1 * h), int(x0 * w):math.ceil(x1 * w)] = False
            m &= ~(out[0][i] > 0).any(0)                      # and every pixel the target drew as text
            seg_mask[i, :, m] = False
            if len(out) == 4:
                out[3][i, :, m] = False
            if len(out) == 3:
                # FAST picks its hard negatives (OHEM) among all pixels with target 0, masked or not, so ignored
                # text would use up the negative budget.  As masked positives they are left out of every count.
                out[0][i, :, m] = 1
        return tuple(out)

    model.build_target = build_target
    return model


def drop_in_ignore(pred: np.ndarray, ign: np.ndarray, words: np.ndarray, iou_thresh: float = 0.5) -> np.ndarray:
    """Predicted boxes whose centre is in an ignore box aren't counted (neither right nor wrong), unless they
    match a labelled word."""
    if not len(pred) or not len(ign):
        return pred
    cx, cy = (pred[:, 0] + pred[:, 2]) / 2, (pred[:, 1] + pred[:, 3]) / 2
    inside = ((cx[:, None] >= ign[None, :, 0]) & (cx[:, None] <= ign[None, :, 2])
              & (cy[:, None] >= ign[None, :, 1]) & (cy[:, None] <= ign[None, :, 3])).any(1)
    if len(words):
        ix = np.clip(np.minimum(pred[:, None, 2], words[None, :, 2]) - np.maximum(pred[:, None, 0], words[None, :, 0]), 0, None)
        iy = np.clip(np.minimum(pred[:, None, 3], words[None, :, 3]) - np.maximum(pred[:, None, 1], words[None, :, 1]), 0, None)
        area = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        inter = ix * iy
        iou = inter / np.maximum(1e-9, area(pred)[:, None] + area(words)[None, :] - inter)
        inside &= ~(iou >= iou_thresh).any(1)
    return pred[~inside]


def edge_offsets(pred: np.ndarray, words: np.ndarray, size: int, iou_thresh: float = 0.5) -> list:
    """For each label matched by a prediction (best IoU >= *iou_thresh*): how far out each predicted edge is
    from the label's, in pixels (left, top, right, bottom; positive = the prediction is bigger there)."""
    if not len(pred) or not len(words):
        return []
    ix = np.clip(np.minimum(words[:, None, 2], pred[None, :, 2]) - np.maximum(words[:, None, 0], pred[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(words[:, None, 3], pred[None, :, 3]) - np.maximum(words[:, None, 1], pred[None, :, 1]), 0, None)
    area = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    inter = ix * iy
    iou = inter / np.maximum(1e-9, area(words)[:, None] + area(pred)[None, :] - inter)
    out = []
    for i, j in enumerate(iou.argmax(1)):
        if iou[i, j] >= iou_thresh:
            w, p = words[i] * size, pred[j] * size
            out.append([w[0] - p[0], w[1] - p[1], p[2] - w[2], p[3] - w[3]])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, default=None)
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="where best/ and last/ go (not needed with --eval-only)")
    ap.add_argument("--arch", default="db_resnet50")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4, help="peak LR (one-cycle); fine-tuning, so low")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--scale-jitter", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--amp", action="store_true", help="bf16 autocast on CUDA")
    ap.add_argument("--freeze-backbone-epochs", type=int, default=1,
                    help="train only the FPN and heads for the first N epochs")
    ap.add_argument("--limit", type=int, default=0, help="use only N tiles of each split (smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true",
                    help="score the starting weights on --val and stop (a baseline on the same tiles; no training, "
                         "nothing saved)")
    ap.add_argument("--init", type=Path, default=None,
                    help="start from a model in docTR's Hub format (e.g. an earlier run's best/) instead of --arch's "
                         "pretrained weights")
    ap.add_argument("--bin-thresh", type=float, default=None, help="validation post-processing (docTR's default if unset)")
    ap.add_argument("--box-thresh", type=float, default=None)
    ap.add_argument("--unclip-ratio", type=float, default=None)
    a = ap.parse_args()
    if not a.eval_only and (a.out is None or a.train is None):
        ap.error("--train and --out are required unless --eval-only")

    check_doctr()
    import torch
    from torch.utils.data import DataLoader, Subset
    from doctr import models
    from doctr.utils.metrics import LocalizationConfusion

    seed_all(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.init:
        cfg = json.loads((a.init / "config.json").read_text())
        a.arch = cfg["arch"]
        base = models.detection.__dict__[a.arch](pretrained=False, pretrained_backbone=False)
        base.cfg = {**base.cfg, **{k: v for k, v in cfg.items() if k not in ("arch", "task")}}
        base.from_pretrained(str(a.init / "pytorch_model.bin"))   # unfused, so it can keep training
    else:
        base = models.detection.__dict__[a.arch](pretrained=True)
    pp = base.postprocessor
    for k in ("bin_thresh", "box_thresh", "unclip_ratio"):
        v = getattr(a, k)
        if v is None:
            continue
        if not hasattr(pp, k) or not math.isfinite(v) or (0 <= v <= 1 if k.endswith("thresh") else v > 0) is False:
            ap.error(f"--{k.replace('_', '-')} {v}: not a valid setting for {type(pp).__name__}")
        setattr(pp, k, v)
    model = with_ignore(base).to(dev)
    mean, std = model.cfg["mean"], model.cfg["std"]

    collate = Collate(mean, std)

    va = Tiles(a.val, a.size, False, 0.0)
    tr = va if a.eval_only else Tiles(a.train, a.size, True, a.scale_jitter)   # --eval-only reads no training data
    if not len(tr) or not len(va):
        raise SystemExit("no training or validation tiles")
    if a.limit:
        tr, va = Subset(tr, range(min(a.limit, len(tr)))), Subset(va, range(min(a.limit, len(va))))
    tl = DataLoader(tr, a.batch, shuffle=True, num_workers=a.workers, collate_fn=collate, drop_last=len(tr) > a.batch)
    vl = DataLoader(va, a.batch, shuffle=False, num_workers=a.workers, collate_fn=collate)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=max(20, a.epochs * len(tl)), pct_start=0.1)
    def evaluate():
        """Loss, recall/precision at IoU 0.5 against the labels (ignore regions not scored), and the box
        convention: the median offset of each predicted edge from its matched label's, in tile pixels
        (positive = the prediction is wider or taller on that side)."""
        model.eval()
        metric, vloss, vn = LocalizationConfusion(iou_thresh=0.5), 0.0, 0
        offs = []
        with torch.no_grad():
            for x, tgt in vl:
                out = model(x.to(dev), tgt, return_preds=True)
                vloss, vn = vloss + out["loss"].item(), vn + 1
                for t, p in zip(tgt, out["preds"]):
                    pred = np.asarray(p["words"])[:, :4] if len(p["words"]) else np.zeros((0, 4), np.float32)
                    metric.update(t["words"], drop_in_ignore(pred, t["ignore"], t["words"]))
                    offs += edge_offsets(pred, t["words"], a.size)
        rec, prec, miou = metric.summary()
        f1 = 2 * rec * prec / (rec + prec) if rec and prec else 0.0
        conv = {}
        if offs:
            o = np.asarray(offs)
            conv = dict(zip(("left_px", "top_px", "right_px", "bottom_px"), np.round(np.median(o, 0), 1).tolist()))
        return dict(val_loss=vloss / max(1, vn), recall=rec, precision=prec, mean_iou=miou, f1=f1, **conv)

    post = dict(bin_thresh=pp.bin_thresh, box_thresh=pp.box_thresh, unclip_ratio=getattr(pp, "unclip_ratio", None))
    if a.eval_only:
        print(json.dumps(dict(epoch=0, arch=a.arch, init=str(a.init or "pretrained"), **post, **evaluate())),
              flush=True)
        return

    best, log = -1.0, []
    for ep in range(a.epochs):
        frozen = ep < a.freeze_backbone_epochs
        for p in model.feat_extractor.parameters():
            p.requires_grad = not frozen
        model.train()
        if frozen:
            model.feat_extractor.eval()                       # frozen means its BatchNorm statistics too
        t0, tot, n = time.time(), 0.0, 0
        for x, tgt in tl:
            x = x.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp and dev == "cuda"):
                loss = model(x, tgt)["loss"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot, n = tot + loss.item(), n + 1
        row = dict(epoch=ep + 1, train_loss=tot / max(1, n), **evaluate(), seconds=round(time.time() - t0, 1))
        log.append(row)
        print(json.dumps(row), flush=True)
        meta = dict(args=vars(a), post=post, log=log)
        save_hub(model, a.arch, "detection", a.out / "last", **meta)
        if row["f1"] > best:
            best = row["f1"]
            save_hub(model, a.arch, "detection", a.out / "best", **meta)

if __name__ == "__main__":
    main()
