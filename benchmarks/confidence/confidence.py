"""Does the model's own confidence tell badly read or invented text from good text?  An experiment, not part of a run.

    # on the GPU node, with the profile's server up: read the listed crops, keeping each token's log-probability
    python confidence.py read boxes.jsonl --out reads.jsonl.gz --server http://localhost:8000/v1
    python confidence.py speed boxes.jsonl --server http://localhost:8000/v1       # reading time without and with them
    # anywhere, no GPU
    python confidence.py boxes reads.jsonl.gz boxes.jsonl                          # whole boxes against their labels
    python confidence.py words reads.jsonl.gz boxes.jsonl --truth DIR              # single words against correct text

``boxes.jsonl`` has one box a line: ``id``, ``crop`` (an image file, cut as the reader sees it), and for scoring
``set``, ``label`` ("right", "misread", "partly invented", "invented"), ``current_text`` (the reading the label is about)
and ``page`` (whose correct text is ``DIR/<page>.txt``).  The reader is the package's own, with its bands, reply cap and
strips; only the request asks for more.  A label counts only where the new read is close to the one that was labelled.
"""
from __future__ import annotations

import argparse
import base64
import difflib
import gzip
import json
import math
import random
import re
import statistics
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from newspaper_ocr.recognizers.server import ServerReader

BAD = ("partly invented", "invented")
WINDOW = 10                 # words in a stretch
SAME = 0.8                  # how alike the new read and the labelled one must be for the label to count


class ConfidenceReader(ServerReader):
    """A :class:`ServerReader` that asks for log-probabilities (*top*: also this many alternatives; None: doesn't ask)
    and keeps every request's tokens.  One region at a time: ``calls`` belongs to the region being read."""

    def __init__(self, *a, top: int | None = 5, **kw):
        super().__init__(*a, **kw)
        self.top, self.calls, self._at, self._lock = top, [], threading.local(), threading.Lock()

    def _read_band(self, crop, span, scale):
        self._at.tag = ("band", span and span[0])
        return super()._read_band(crop, span, scale)

    def _reread_band(self, crop, span, scale):
        self._at.tag = ("strip", span and span[0])
        return super()._reread_band(crop, span, scale)

    def _request(self, jpeg, max_tokens):
        body = {"model": self.model, "temperature": 0.0, "max_tokens": max_tokens, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}},
            {"type": "text", "text": self.prompt}]}]}
        if self.top is not None:
            body.update(logprobs=True, top_logprobs=self.top)
        err = None
        for _ in range(2):
            try:
                c = self._post(body)["choices"][0]
                break
            except Exception as e:  # noqa: BLE001
                err = repr(e)[:200]
        else:
            return "", "error: " + str(err)
        toks = []
        for t in (c.get("logprobs") or {}).get("content") or []:
            alts = [a["logprob"] for a in t.get("top_logprobs") or []]
            toks.append([base64.b64encode(bytes(t["bytes"] or [])).decode() if t.get("bytes") is not None else None,
                         t["token"], round(t["logprob"], 4), [round(a, 3) for a in alts]])
        kind, at = self._at.tag
        with self._lock:
            self.calls.append(dict(kind=kind, at=at, cap=max_tokens, finish=c.get("finish_reason"),
                                   text=c["message"]["content"] or "", tokens=toks))
        return c["message"]["content"] or "", c.get("finish_reason")


def load(path) -> list[dict]:
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def read_boxes(boxes, server, scale, top, concurrency) -> list[dict]:
    def one(b):
        r = ConfidenceReader(server, scale=scale, top=top, concurrency=1, max_error_share=1)
        got = r.read_all([Path(b["crop"]).read_bytes()], max_error_share=1)[0]
        return dict(id=b["id"], text=got.text, flags=got.flags, calls=r.calls)
    with ThreadPoolExecutor(concurrency) as ex:
        return list(ex.map(one, boxes))


# --- from tokens to words and boxes -----------------------------------------------------------------------------------

def used(read: dict) -> list[dict]:
    """The requests whose text was kept: a band's last read, or its strips where it was read again in strips."""
    out, strips = {}, defaultdict(dict)
    n = 0
    for c in read["calls"]:
        if c["kind"] == "strip":
            strips[c["at"]][n] = c
            n += 1
        else:
            out[c["at"]] = [c]
    if any(f.startswith(("reread:", "repetition:")) for f in read["flags"]):
        for at, cs in strips.items():
            if any(c["text"].strip() for c in cs.values()):
                out[at] = list(cs.values())
    return [c for at in sorted(out, key=lambda a: a or 0) for c in out[at]]


def words(call: dict) -> list[tuple[str, float, float]]:
    """A reply's words: (word, its log-probability (the sum of its tokens'), its least sure token's gap to the runner-up).
    The tokens are joined as bytes, as one can hold part of a character."""
    data, owner = b"", []
    for i, (raw, tok, *_rest) in enumerate(call["tokens"]):
        b = base64.b64decode(raw) if raw is not None else tok.encode()
        if tok.startswith("<|") and tok.endswith("|>"):
            continue
        data += b
        owner += [i] * len(b)
    out = []
    for m in re.finditer(rb"\S+", data):
        ids = sorted(set(owner[m.start():m.end()]))
        gaps = []
        for i in ids:
            alts = sorted(call["tokens"][i][3], reverse=True)
            gaps.append(alts[0] - alts[1] if len(alts) > 1 else float("inf"))
        out.append((m.group().decode("utf-8", "replace"), sum(call["tokens"][i][2] for i in ids), min(gaps)))
    return out


def signs(calls: list[dict]) -> dict | None:
    """A box's signs, each larger the less sure the model was."""
    ws = [words(c) for c in calls]
    lp = [-w[1] for c in ws for w in c]
    if not lp:
        return None
    runs = [[-w[1] for w in c] for c in ws if c]
    worst = max(statistics.fmean(c[i:i + WINDOW]) for c in runs for i in range(max(1, len(c) - WINDOW + 1)))
    return {"mean per word": statistics.fmean(lp), "median per word": statistics.median(lp),
            "words under 50% sure": sum(x > math.log(2) for x in lp) / len(lp),
            "words under 90% sure": sum(x > -math.log(.9) for x in lp) / len(lp),
            f"worst {WINDOW} words": worst, "first 5 words": statistics.fmean(runs[0][:5])}


def auc(bad: list[float], good: list[float]) -> float:
    """The chance that a bad one scores above a good one (ties count half)."""
    if not bad or not good:
        return float("nan")
    order = sorted([(x, 1) for x in bad] + [(x, 0) for x in good])
    total, i = 0.0, 0
    while i < len(order):
        j = i
        while j < len(order) and order[j][0] == order[i][0]:
            j += 1
        total += sum(k for _, k in order[i:j]) * (i + j + 1) / 2
        i = j
    return (total - len(bad) * (len(bad) + 1) / 2) / (len(bad) * len(good))


def interval(bad, good, seed=1) -> tuple[float, float]:
    """A 95% bootstrap interval of :func:`auc` (fewer rounds the more there is, where it is narrow anyway)."""
    n = max(40, min(500, 1_000_000 // (len(bad) + len(good))))
    r = random.Random(seed)
    xs = sorted(auc(r.choices(bad, k=len(bad)), r.choices(good, k=len(good))) for _ in range(n))
    return xs[int(.025 * n)], xs[int(.975 * n)]


def caught(bad, good, false_alarms=.05) -> tuple[float, float]:
    """(share of the bad ones caught, the limit) at the lowest limit that flags at most *false_alarms* of the good."""
    limit = sorted(good)[max(0, math.ceil(len(good) * (1 - false_alarms)) - 1)]
    return sum(b > limit for b in bad) / len(bad), limit


def report(name, bad, good):
    if len(bad) < 5 or len(good) < 5:
        print(f"  {name}: too few ({len(bad)} bad, {len(good)} good)")
        return
    lo, hi = interval(bad, good)
    c, limit = caught(bad, good)
    print(f"  {name:24s} AUC {auc(bad, good):.3f} ({lo:.3f}-{hi:.3f}); at 5% false alarms {c:5.1%} caught (over {limit:.3f});"
          f"  {len(bad)} bad, {len(good)} good")


def _same(a, b) -> float:
    return difflib.SequenceMatcher(None, a.split(), b.split(), autojunk=False).ratio()


def score_boxes(reads, boxes, other=None):
    second = {r["id"]: r["text"] for r in other or ()}
    by, rows, changed = {b["id"]: b for b in boxes}, [], []
    for r in reads:
        b = by[r["id"]]
        s = signs(used(r))
        if s is None or b.get("label") is None:
            continue
        if "current_text" in b and _same(r["text"], b["current_text"] or "") < SAME:
            changed.append((b["id"], b["label"]))
            continue
        if other is not None:
            s["changed at the other size"] = 1 - _same(r["text"], second.get(b["id"], ""))
        rows.append((b, r, s))
    print(f"{len(rows)} boxes with a label that still holds; {len(changed)} read differently now, left out:",
          dict(Counter(k for _, k in changed)))
    print("ids to look at again:", [i for i, _ in changed])
    for title, bad in (("invented, wholly or partly, against the rest", BAD), ("wholly invented against the rest", BAD[1:]),
                       ("misread or invented against right", ("misread", *BAD))):
        for which in ("all", *sorted({b.get("set", "") for b, *_ in rows})):
            part = [(b, s) for b, _, s in rows if which in ("all", b.get("set", ""))]
            if title.startswith("wholly"):                         # half-invented ones are neither
                part = [(b, s) for b, s in part if b["label"] != BAD[0]]
            print(f"\n{title} [{which}]")
            for k in rows[0][2] if rows else ():
                report(k, [s[k] for b, s in part if b["label"] in bad], [s[k] for b, s in part if b["label"] not in bad])
    key = f"worst {WINDOW} words"
    print("\nmost sure of the invented boxes (what this sign would miss):")
    for b, r, s in sorted((x for x in rows if x[0]["label"] in BAD), key=lambda x: x[2][key])[:15]:
        print(f"  {b['id']} {s[key]:.3f} {b['label']} {r['flags']} {r['text'][:100]!r}")


def compare(one, two):
    """Two readings that should agree (the speed-up on and off): are the tokens the reply's text, one value each, and are
    the values the same where the text is?"""
    def joined(c):
        return b"".join(base64.b64decode(t[0]) if t[0] is not None else t[1].encode() for t in c["tokens"]
                        if not (t[1].startswith("<|") and t[1].endswith("|>"))).decode("utf-8", "replace").strip()
    for name, reads in (("first", one), ("second", two)):
        cs = [c for r in reads for c in r["calls"]]
        print(f"{name}: tokens spell the reply in {sum(joined(c) == c['text'].strip() for c in cs)} of {len(cs)} requests")
    other = {r["id"]: r for r in two}
    diffs, same, n = [], 0, 0
    for r in one:
        a, b = used(r), used(other[r["id"]]) if r["id"] in other else []
        n += bool(b)
        if [[t[1] for t in c["tokens"]] for c in a] == [[t[1] for t in c["tokens"]] for c in b]:
            same += 1
            diffs += [abs(x[2] - y[2]) for c, d in zip(a, b) for x, y in zip(c["tokens"], d["tokens"])]
    diffs.sort()
    if diffs:
        print(f"{same} of {n} boxes have the same tokens; the log-probabilities differ by {statistics.fmean(diffs):.4f} on average, "
              f"99% by under {diffs[int(.99 * (len(diffs) - 1))]:.4f}, at most {diffs[-1]:.4f} ({len(diffs)} tokens)")


def _norm(w):
    return re.sub(r"^\W+|\W+$", "", w).lower()


def score_words(reads, boxes, truth):
    """Every word against the page's correct text: right where the longest matching passages of box and page include it.
    A box is placed on its page by its own words, so words in boxes under half matched aren't judged."""
    by, rows, skipped = {b["id"]: b for b in boxes}, [], 0
    pages = {}
    for r in reads:
        b = by[r["id"]]
        f = Path(truth) / f"{b.get('page')}.txt"
        if not b.get("page") or not f.exists():
            continue
        page = pages.setdefault(b["page"], [w for w in map(_norm, f.read_text(encoding="utf-8").split()) if w])
        ws = [w for c in used(r) for w in words(c) if _norm(w[0])]
        mine = [_norm(w[0]) for w in ws]
        blocks = difflib.SequenceMatcher(None, mine, page, autojunk=False).get_matching_blocks()
        ok = {i for m in blocks if m.size >= 1 for i in range(m.a, m.a + m.size)}
        if len(mine) < 8 or len(ok) < .5 * len(mine):
            skipped += len(mine)
            continue
        # a misread word: between matched words whose places on the page are as far apart
        at = {m.a + k: m.b + k for m in blocks for k in range(m.size)}
        keys = sorted(at)
        for i, w in enumerate(ws):
            if i in ok:
                rows.append((w, True))
                continue
            lo = max((k for k in keys if k < i), default=None)
            hi = min((k for k in keys if k > i), default=None)
            if lo is not None and hi is not None and hi - lo <= 6 and at[hi] - at[lo] <= 8:
                rows.append((w, False))
    print(f"{len(rows)} words judged, {sum(not k for _, k in rows)} wrong; {skipped} in boxes that couldn't be placed")
    kinds = {"all words": lambda w: True, "with a digit": lambda w: bool(re.search(r"\d", w)),
             "capitalised": lambda w: w[:1].isupper(), "small letters only": lambda w: w.islower()}
    for name, f in kinds.items():
        print("\n" + name)
        part = [(w, k) for w, k in rows if f(w[0])]
        for sign, v in (("log-probability", lambda w: -w[1]), ("gap to the runner-up", lambda w: -w[2])):
            report(sign, [v(w) for w, k in part if not k], [v(w) for w, k in part if k])
        for p in (.5, .7, .9, .99):
            low = [k for w, k in part if w[1] < math.log(p)]
            if low:
                print(f"  under {p:.0%} sure: {len(low)} words ({len(low) / len(part):.1%}), {low.count(False) / len(low):.0%} of them wrong, "
                      f"{low.count(False) / max(1, sum(not k for _, k in part)):.0%} of all the wrong ones")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="do", required=True)
    for name in ("read", "speed"):
        p = sub.add_parser(name)
        p.add_argument("boxes")
        p.add_argument("--server", default="http://localhost:8000/v1")
        p.add_argument("--scale", type=int, default=1)
        p.add_argument("--concurrency", type=int, default=192)
        if name == "read":
            p.add_argument("--out", required=True)
            p.add_argument("--top", type=int, default=5)
    p = sub.add_parser("boxes")
    p.add_argument("reads")
    p.add_argument("boxes")
    p.add_argument("--other", help="the same boxes read at another size: how much the text changed, as one more sign")
    p = sub.add_parser("words")
    p.add_argument("reads")
    p.add_argument("boxes")
    p.add_argument("--truth", required=True)
    p = sub.add_parser("compare")
    p.add_argument("reads")
    p.add_argument("boxes", metavar="other_reads")
    a = ap.parse_args()
    boxes = load(a.boxes)
    if a.do == "read":
        t = time.time()
        reads = read_boxes(boxes, a.server, a.scale, a.top, a.concurrency)
        with gzip.open(a.out, "wt", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in reads)
        bare = sum(1 for r in reads for c in r["calls"] if c["text"] and not c["tokens"])
        print(f"{len(reads)} boxes, {sum(len(r['calls']) for r in reads)} requests, "
              f"{sum(len(c['tokens']) for r in reads for c in r['calls'])} tokens, {time.time() - t:.1f} s; "
              f"{bare} replies without log-probabilities; {sum(any(x.startswith('error') for x in r['flags']) for r in reads)} boxes failed")
    elif a.do == "speed":
        read_boxes(boxes, a.server, a.scale, None, a.concurrency)          # images and caches warm for every round
        times, texts = defaultdict(list), {}
        for top in (None, 0, 5, 5, 0, None):
            t = time.time()
            reads = read_boxes(boxes, a.server, a.scale, top, a.concurrency)
            times[top].append(time.time() - t)
            texts.setdefault(top, []).append([r["text"] for r in reads])
        for top, ts in times.items():
            same = [sum(x == y for x, y in zip(texts[None][0], t)) for t in texts[top]]
            print(f"{'without' if top is None else f'with, {top} alternatives'}: {[round(t, 1) for t in ts]} s; "
                  f"boxes read exactly as in the first round without: {same} of {len(boxes)}")
    elif a.do == "compare":
        compare(load(a.reads), boxes)
    elif a.do == "boxes":
        score_boxes(load(a.reads), boxes, load(a.other) if a.other else None)
    else:
        score_words(load(a.reads), boxes, a.truth)


if __name__ == "__main__":
    main()
