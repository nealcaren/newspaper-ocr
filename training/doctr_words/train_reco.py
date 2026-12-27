"""Fine-tune a docTR word recognizer (CRNN by default) on newsprint word crops labelled with GLM's text.

  python train_reco.py --train DATA/train/rec --val DATA/val/rec --out runs/reco1 [--arch crnn_vgg16_bn]

Data: a folder with images/ and labels.json ({"<name>.jpg": "<word as transcribed>"}), as
worddet_labels.py --materialize writes it.  If labels.json maps a name to {"text": ..., "box": [x0, y0, x1, y1]},
the image is a context crop and the box is the word inside it: training crops it with random padding
(--pad-jitter px on each side), validation with --pad px, so the model sees the looser crops docTR's detector
gives at inference rather than only ink-tight ones.

Crops are resized as docTR's recognition predictor does it at inference (its own Resize: aspect ratio kept,
zero padding right and bottom), and words longer than CTC can align (a frame per 4 px of width, plus a blank
between repeated characters) are dropped.

Vocab: docTR's pretrained vocab plus --extra-chars (default: the newsprint characters GLM writes and docTR lacks).
The new output rows are initialised from nothing; rows for characters already in the vocab keep their
pretrained weights.  Words with a character outside the vocab are dropped (and counted).
Output: runs/reco1/best and runs/reco1/last in docTR's Hub format (vocab in config.json), loadable by
DoctrWords(reco_arch=...).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from common import check_doctr, newsprint, save_hub, seed_all

EXTRA = "½¼¾⅓⅔⅛§¶†‡—–ſæœÆŒ£äöÄÖß“”„‘’áíóúñÁÍÓÚÑ¿¡"   # newsprint marks; German, curly quotes, Spanish


class Crops:
    def __init__(self, root: Path, vocab: str, train: bool, pad: int, pad_jitter: int, max_len: int,
                 keep_all: bool = False):
        """*keep_all* (scoring): every labelled word, whatever the vocab or length, so two models are compared
        on the same crops; a character a model can't write is simply an error."""
        self.root, self.train, self.pad, self.jitter = root, train, pad, pad_jitter
        labels = json.loads((root / "labels.json").read_text())
        ok = set(vocab)
        self.items, self.dropped = [], Counter()
        for name, v in sorted(labels.items()):
            text, box = (v["text"], v.get("box")) if isinstance(v, dict) else (v, None)
            src = v.get("src", "") if isinstance(v, dict) else ""
            bad = set(text) - ok
            if not text:
                self.dropped.update({"<empty>"})
                continue
            if not keep_all and bad:
                self.dropped.update(bad)
                continue
            if not keep_all and not ctc_fits(text, max_len):
                self.dropped.update({"<too long>"})
                continue
            self.items.append((name, text, box, src))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name, text, box, src = self.items[i]
        rnd = random.Random(random.getrandbits(64))
        img = Image.open(self.root / "images" / name).convert("RGB")
        if box is not None:
            p = [rnd.randint(0, self.jitter) for _ in range(4)] if self.train else [self.pad] * 4
            img = img.crop((max(0, box[0] - p[0]), max(0, box[1] - p[1]),
                            min(img.width, box[2] + p[2]), min(img.height, box[3] + p[3])))
        if self.train:
            img = newsprint(img, rnd)
        return img, text, src


class Collate:
    """Resize keeping the aspect ratio and pad (docTR's own transform), then normalise, as the recognition
    predictor does at inference.  A class, so DataLoader workers can pickle it."""

    def __init__(self, resize, mean, std):
        self.resize, self.mean, self.std = resize, mean, std

    def __call__(self, batch):
        import torch
        from doctr.utils import Sample
        m, s = torch.tensor(self.mean).view(3, 1, 1), torch.tensor(self.std).view(3, 1, 1)
        xs = []
        for im, *_ in batch:                                   # uint8 resize, then /255, as PreProcessor does
            t = torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1).contiguous()
            t = self.resize(Sample(image=t)).image.to(torch.float32).div(255)
            xs.append((t - m) / s)
        return torch.stack(xs), [b[1] for b in batch], [b[2] for b in batch]


def load_hub(spec: str, models):
    """A recognition model in docTR's Hub format from a directory or hf:user/repo[@revision], and its arch."""
    if spec.startswith("hf:"):
        from huggingface_hub import snapshot_download
        repo, _, rev = spec[3:].partition("@")
        path = Path(snapshot_download(repo, revision=rev or None, allow_patterns=["config.json", "pytorch_model.bin"]))
    else:
        path = Path(spec).expanduser()
    cfg = json.loads((path / "config.json").read_text())
    if cfg.get("task") != "recognition":
        raise SystemExit(f"{spec} is a docTR {cfg.get('task')} model, not recognition")
    m = models.recognition.__dict__[cfg["arch"]](pretrained=False, pretrained_backbone=False,
                                                 input_shape=cfg["input_shape"], vocab=cfg["vocab"])
    m.cfg = {**m.cfg, **{k: v for k, v in cfg.items() if k not in ("arch", "task")}}
    m.from_pretrained(str(path / "pytorch_model.bin"))
    return m, cfg["arch"]


def ctc_fits(text: str, steps: int) -> bool:
    """CTC needs a frame per character plus a blank between repeated ones."""
    return len(text) + sum(a == b for a, b in zip(text, text[1:])) <= steps


def warm_head(new, old_state: dict, old_vocab: str):
    """Copy the pretrained output rows of characters both vocabs share (and the CTC blank, the last row)."""
    import torch
    lin = new.linear
    W, b = old_state["linear.weight"], old_state["linear.bias"]
    with torch.no_grad():
        for j, ch in enumerate(new.vocab):
            k = old_vocab.find(ch)
            if k >= 0:
                lin.weight[j] = W[k]
                lin.bias[j] = b[k]
        lin.weight[len(new.vocab)] = W[len(old_vocab)]
        lin.bias[len(new.vocab)] = b[len(old_vocab)]


def cer(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, default=None)
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="where best/ and last/ go (not needed with --eval-only)")
    ap.add_argument("--arch", default="crnn_vgg16_bn")
    ap.add_argument("--extra-chars", default=EXTRA)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--pad", type=int, default=3, help="validation padding around a context crop's box (px)")
    ap.add_argument("--pad-jitter", type=int, default=6, help="training padding: 0..N px on each side")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true",
                    help="score the starting model on --val (every labelled crop, so models compare on the same "
                         "set) and stop; nothing is trained or saved")
    ap.add_argument("--init", default=None,
                    help="start from a model in docTR's Hub format: a directory or hf:user/repo[@revision] "
                         "(its vocab is used; --extra-chars is ignored)")
    a = ap.parse_args()
    if not a.eval_only and (a.train is None or a.out is None):
        ap.error("--train and --out are required unless --eval-only")

    check_doctr()
    import torch
    from torch.utils.data import DataLoader, Subset
    from doctr import models

    seed_all(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.init:
        model, a.arch = load_hub(a.init, models)
        vocab = model.vocab
    else:
        base = models.recognition.__dict__[a.arch](pretrained=True)
        old_vocab, old_state = base.vocab, base.state_dict()
        vocab = old_vocab if a.eval_only else old_vocab + "".join(
            dict.fromkeys(c for c in a.extra_chars if c not in old_vocab))
    if a.init:
        pass
    elif vocab == old_vocab:
        model = base
    elif "linear.weight" not in old_state:                     # not CRNN: docTR drops the pretrained head itself
        model = models.recognition.__dict__[a.arch](pretrained=True, vocab=vocab)
    else:
        model = models.recognition.__dict__[a.arch](pretrained=False, pretrained_backbone=False, vocab=vocab)
        miss, unexp = model.load_state_dict({k: v for k, v in old_state.items() if not k.startswith("linear.")},
                                            strict=False)
        assert not unexp and all(k.startswith("linear.") for k in miss), (miss, unexp)
        warm_head(model, old_state, old_vocab)
    model = model.to(dev)
    mean, std = model.cfg["mean"], model.cfg["std"]
    size = tuple(model.cfg["input_shape"][-2:])
    # as docTR's recognition predictor does it: resize keeping the aspect ratio, pad, then normalise
    import doctr.transforms as T
    resize = T.Resize(size, preserve_aspect_ratio=True)
    max_len = getattr(model, "max_length", None) or size[1] // 4     # CRNN: one frame per 4 px of width

    collate = Collate(resize, mean, std)

    def evaluate(loader):
        """Character error rate and exact words, overall and by the crop's src (anchor, misread, short)."""
        from collections import defaultdict
        model.eval()
        tally = defaultdict(lambda: [0, 0, 0, 0])            # errors, characters, exact, words
        with torch.no_grad():
            for x, y, srcs in loader:
                preds = model(x.to(dev), return_preds=True)["preds"]
                for (p, _), t, src in zip(preds, y, srcs):
                    for k in (None, src or "?"):          # None: every crop
                        e = tally[k]
                        e[0] += cer(p, t)
                        e[1] += len(t)
                        e[2] += p == t
                        e[3] += 1
        m = lambda v: dict(cer=v[0] / max(1, v[1]), word_acc=v[2] / max(1, v[3]), n=v[3])
        out = m(tally.pop(None))
        out["by_src"] = {k: m(v) for k, v in sorted(tally.items())}
        return out

    if a.eval_only:
        va = Crops(a.val, vocab, False, a.pad, a.pad_jitter, max_len, keep_all=True)
        if not len(va):
            raise SystemExit("no labelled crops to score")
        if a.limit:
            va = Subset(va, range(min(a.limit, len(va))))
        vl = DataLoader(va, a.batch, shuffle=False, num_workers=a.workers, collate_fn=collate)
        # every labelled crop (no vocab or length filter, unlike training's validation): the same set for any model
        print(json.dumps(dict(arch=a.arch, init=a.init or "pretrained", crops="all labelled", **evaluate(vl)),
                         ensure_ascii=False), flush=True)
        return

    tr = Crops(a.train, vocab, True, a.pad, a.pad_jitter, max_len)
    va = Crops(a.val, vocab, False, a.pad, a.pad_jitter, max_len)
    print(json.dumps(dict(train=len(tr), val=len(va), vocab_added=vocab[len(old_vocab):] if not a.init else "",
                          dropped=tr.dropped.most_common(20)), ensure_ascii=False), flush=True)
    if not len(tr) or not len(va):
        raise SystemExit("no usable training or validation crops")
    if a.limit:
        tr, va = Subset(tr, range(min(a.limit, len(tr)))), Subset(va, range(min(a.limit, len(va))))

    tl = DataLoader(tr, a.batch, shuffle=True, num_workers=a.workers, collate_fn=collate, drop_last=len(tr) > a.batch)
    vl = DataLoader(va, a.batch, shuffle=False, num_workers=a.workers, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=max(20, a.epochs * len(tl)), pct_start=0.1)
    best, log = float("inf"), []
    for ep in range(a.epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y, _ in tl:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp and dev == "cuda"):
                loss = model(x.to(dev), y)["loss"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot, n = tot + loss.item(), n + 1
        ev = evaluate(vl)                                     # crops the model can learn (vocab, CTC length)
        row = dict(epoch=ep + 1, train_loss=tot / max(1, n), val_cer=ev["cer"], val_word_acc=ev["word_acc"],
                   val_n=ev["n"], val_by_src=ev["by_src"], seconds=round(time.time() - t0, 1))
        log.append(row)
        print(json.dumps(row), flush=True)
        meta = dict(args=vars(a), log=log)
        save_hub(model, a.arch, "recognition", a.out / "last", **meta)
        if row["val_cer"] < best:
            best = row["val_cer"]
            save_hub(model, a.arch, "recognition", a.out / "best", **meta)


if __name__ == "__main__":
    main()
