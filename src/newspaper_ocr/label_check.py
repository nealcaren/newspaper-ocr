"""Article or ad, from the words in a box (``check_labels``, off in the named profiles).

A layout model sees the page shrunk to 1,280 px, where small print can't be read, so it takes ads set like news for
articles and the other way round.  This looks at the words docTR found in the box instead: a linear model on words and
letter groups, numpy only.  It swaps only the labels ``article`` and ``cartoon_or_advertisement``; boxes and text stay as
they are.

The model (``label_check.npz``, in the package) was trained on 632 Chronicling America pages from 1865 to 1919 whose boxes
AI agents labeled, with docTR's and the Library of Congress's words.  Its two cutoffs were chosen on 55 development pages.
The file holds its words as numbers (:func:`key`), not as text: those pages print slurs and people's names.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from newspaper_ocr.crops import AD

ARTICLE = "article"
MODEL = Path(__file__).with_name("label_check.npz")
_TOKEN = re.compile(r"\b\w+\b|\$")
_SPACES = re.compile(r"\s\s+")


def box_text(words, box) -> str:
    """The *words* (with ``x0``, ``y0``, ``x1``, ``y1`` and ``text``) whose middle lies in *box*, line by line."""
    inside = [(((w.x0 + w.x1) / 2, (w.y0 + w.y1) / 2), w) for w in words]
    inside = [(c, w) for c, w in inside if box[0] <= c[0] <= box[2] and box[1] <= c[1] <= box[3]]
    if not inside:
        return ""
    line = max(6, 0.9 * float(np.median([w.y1 - w.y0 for _, w in inside])))
    return " ".join(w.text for c, w in sorted(inside, key=lambda cw: (round(cw[0][1] / line), cw[0][0])))


def _word_terms(text: str) -> list[str]:
    t = _TOKEN.findall(text)
    return t + [f"{a} {b}" for a, b in zip(t, t[1:])]


def _letter_terms(text: str) -> list[str]:
    out = []
    for w in _SPACES.sub(" ", text).split():
        w = f" {w} "
        for n in (3, 4, 5):
            out += [w[k:k + n] for k in range(max(1, len(w) - n + 1))]
            if len(w) <= n:                                # the whole word is one group already
                break
    return out


def key(term: str) -> int:
    """The number a word, word pair or letter group has in the model's file."""
    return int.from_bytes(hashlib.blake2b(term.encode(), digest_size=8).digest(), "little")


class LabelCheck:
    """The model in the file *path*."""

    def __init__(self, path=MODEL):
        with np.load(path, allow_pickle=False) as z:
            self.settings = json.loads(bytes(z["settings"]).decode())
            self._bias = float(z["bias"])
            self._parts = [(terms, {k: i for i, k in enumerate(z[f"{name}_keys"].tolist())},
                            z[f"{name}_idf"].astype(float), z[f"{name}_weight"].astype(float))
                           for name, terms in (("word", _word_terms), ("letter", _letter_terms))]

    def score(self, text: str) -> float:
        """0 (article) to 1 (ad)."""
        s, text = self._bias, text.lower()
        for terms, vocab, idf, weight in self._parts:
            n = Counter()
            for t, times in Counter(terms(text)).items():
                i = vocab.get(key(t))
                if i is not None:
                    n[i] += times
            if n:
                i = np.fromiter(n, int)
                x = (1 + np.log(np.fromiter(n.values(), float))) * idf[i]
                s += float(x @ weight[i] / np.sqrt(x @ x))
        return float(1 / (1 + np.exp(-s)))

    def label(self, label: str, text: str) -> tuple[str, float | None]:
        """The label for a box that the layout model calls *label* and that holds *text*, and its score (None: not
        looked at, for another label or too few words)."""
        if label not in (ARTICLE, AD) or len(text.split()) < self.settings["min_words"]:
            return label, None
        p = self.score(text)
        if label == AD and p < self.settings["ad_to_article_below"]:
            return ARTICLE, p
        if label == ARTICLE and p > self.settings["article_to_ad_above"]:
            return AD, p
        return label, p


@lru_cache(maxsize=1)
def model() -> LabelCheck:
    """The model in the package, loaded once."""
    return LabelCheck(MODEL)


@lru_cache(maxsize=1)
def model_id() -> str:
    """The model by its file's name and content, as outputs record it."""
    return f"{MODEL.name}@{hashlib.sha256(MODEL.read_bytes()).hexdigest()[:12]}"


def check_labels(regions: list[dict], words) -> int:
    """Check the labels of the site JSON's *regions* that have text against the detected *words* in their boxes; returns
    how many changed.  Each one looked at gets ``ad_score``, and one that changes keeps the layout model's own label as
    ``model_label``."""
    changed = 0
    for r in regions:
        if not r["text"] or r["label"] not in (ARTICLE, AD):
            continue
        label, score = model().label(r["label"], box_text(words, r["bbox"]))
        if score is None:
            continue
        r["ad_score"] = round(score, 3)
        if label != r["label"]:
            r["label"], r["model_label"] = label, r["label"]
            changed += 1
    return changed
