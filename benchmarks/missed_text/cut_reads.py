"""Why a read stops inside its box: every region of finished pages that was cut, read again step by step, then read in a
few other ways, each scored on the words docTR sees in the box.

    cut_reads.py collect PAIRS.tsv OUT --workers 12 [--judged judged-regions.tsv]   CPU
    cut_reads.py read OUT --url http://h:8000/v1                                    GPU
    cut_reads.py report OUT
    cut_reads.py offline OUT          --dot-leaders' rule on the reads already in cut.jsonl (no GPU) -> fixed.jsonl
    cut_reads.py fix OUT --url ...    the cases read by the package with --dot-leaders -> fixed.jsonl

Cut: flagged repetition or truncated, or a text that ends in two dots.  judged-regions.tsv: page key, x0, y0, x1, y1 of
boxes known to lack print (any reason).
"""
import argparse
import base64
import io
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from trial import PROFILE, key_of, pairs

from newspaper_ocr import repetition as rep
from newspaper_ocr import word_geometry as wg

DOTS = re.compile(r"(?:[.·•…_\-] ?){2}\Z")


def _collect(job):
    from newspaper_ocr.runner import prepare
    image, doc, judged = job
    d = json.loads(Path(doc).read_text())
    key = key_of(image)
    want = {}
    for i, r in enumerate(d["regions"]):
        why = [f for f in r.get("flags", []) if f.startswith(("repetition", "truncated", "reread"))]
        if DOTS.search(r["text"].rstrip()):
            why.append("ends in dots")
        b = r["bbox"]
        if any(abs(b[0] - j[0]) + abs(b[1] - j[1]) + abs(b[2] - j[2]) + abs(b[3] - j[3]) <= 8 for j in judged):
            why.append("judged")
        if why:
            want[tuple(b)] = dict(key=key, image=image, region=i, label=r["label"], bbox=b, why=why, text=r["text"])
    n = dict(key=key, regions=len(d["regions"]), words=sum(len(r["text"].split()) for r in d["regions"]))
    if not want:
        return n, []
    p = prepare(image, PROFILE)
    out = []
    for c in p.crops:
        b = c.region.bbox
        w = want.pop((round(b.x0), round(b.y0), round(b.x1), round(b.y1)), None)
        if w:
            out.append(dict(w, scale=d.get("pipeline", {}).get("crop_scale") or 1, jpeg=base64.b64encode(c.jpeg).decode()))
    return dict(n, unmatched=len(want), error=p.error), out


def collect(a):
    judged = defaultdict(list)
    if a.judged:
        for ln in a.judged.read_text().splitlines():
            k, *b = ln.split("\t")
            judged[k].append([float(v) for v in b[:4]])
    jobs = [(i, d, judged[key_of(i)]) for i, d in pairs(a.src)]
    with ProcessPoolExecutor(a.workers) as ex, open(a.out / "cases.jsonl", "w") as f, open(a.out / "case-pages.jsonl", "w") as g:
        for n, cases in ex.map(_collect, jobs):
            g.write(json.dumps(n) + "\n")
            for c in cases:
                f.write(json.dumps(c) + "\n")


def unit(text):
    """What a looping read repeats: "dots", "other", or None for a read that does not end in a loop."""
    loop = rep.tail_loop(rep.strip_html(text))
    if loop is None:
        return None
    u = rep.strip_html(text).rstrip()[loop[0]:loop[0] + loop[1]]
    return "dots" if not any(c.isalnum() for c in u) else "other"


def no_dots(img):
    """*img* (grey) with its leaders painted out: specks no bigger than a full stop, six or more in a row at even steps."""
    import cv2
    g = np.asarray(img.convert("L"))
    _, ink = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, _, st, mid = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    tall = [s[3] for s in st[1:] if s[3] >= 6]
    top = max(3, 0.45 * np.median(tall)) if tall else 5
    small = sorted((mid[i][0], mid[i][1], i) for i in range(1, n) if st[i][2] <= top and st[i][3] <= top)
    runs, out = [], g.copy()
    for x, y, i in small:                                  # left to right: each speck joins the run it goes on
        best = next((r for r in reversed(runs) if 0 < x - r[-1][0] <= 4 * top and abs(y - r[-1][1]) <= 0.5 * top), None)
        if best is None:
            runs.append([(x, y, i)])
        else:
            best.append((x, y, i))
    paper = int(np.percentile(g, 70))
    gone = 0
    for r in runs:
        if len(r) >= 6:
            gone += len(r)
            for _, _, i in r:
                x, y, w, h = st[i][:4]
                out[max(0, y - 1):y + h + 1, max(0, x - 1):x + w + 1] = paper
    return Image.fromarray(out), gone


def read(a):
    from newspaper_ocr.chunking import merge_chunk_texts
    from newspaper_ocr.crops import jpeg_bytes
    from newspaper_ocr.recognizers.server import SEAM_WINDOW, ServerReader
    cases = [json.loads(ln) for ln in open(a.out / "cases.jsonl")][:a.limit]
    server = ServerReader.of(PROFILE, a.url)
    extra = {}                                             # by thread: more of the request's body
    import threading
    me, post = threading.local(), server._post
    server._post = lambda body: post(dict(body, **getattr(me, "extra", extra)))
    words = wg.DoctrWords(det_arch=PROFILE.det_arch, reco_arch=PROFILE.reco_arch)
    for c in cases:
        im = Image.open(io.BytesIO(base64.b64decode(c["jpeg"]))).convert("RGB")
        c["seen"] = [w.text for w in words(im)]

    def once(jpeg, scale, **more):
        me.extra = more
        try:
            t, f = server.read(jpeg, scale)
        finally:
            me.extra = {}
        return server.clean(t), f

    def rows(im, k, high=70):
        """A band in strips of a few lines, cut between lines."""
        from newspaper_ocr import line_gaps
        return [server.band_jpeg(jpeg_bytes(im, 95), s, 1) for s in line_gaps.bands(np.asarray(im), high * k, 0)]

    def one(c):
        jpeg, k = base64.b64decode(c["jpeg"]), c["scale"]
        c["bands"] = []
        for span in server.spans(jpeg, k):
            bj = server.band_jpeg(jpeg, span, k)
            im = Image.open(io.BytesIO(bj)).convert("L")
            raw, f = once(bj, k)
            b = dict(size=im.size, finish=f, cap=server.max_tokens_for(bj, k), loop=unit(raw), raw=raw[:6000], raw_len=len(raw),
                     runaway=rep.is_runaway(raw, hit_limit=f == "length"))
            b["now"] = raw
            if b["runaway"]:
                again = server.strip_reread(bj, k)
                b["strips"] = None if again is None else again[1]
                b["now"] = rep.truncate_runaway(raw) if again is None or again[1] in ("error", "empty") else again[0]
            if b["runaway"] or f == "length":
                clean_im, b["dots_gone"] = no_dots(im)
                tries = {
                    "dots painted out": [(jpeg_bytes(clean_im, 92), {})],
                    "few lines at a time": [(j, {}) for j in rows(im, k)],
                    "both": [(j, {}) for j in rows(clean_im, k)],
                    "penalty 1.1": [(bj, dict(repetition_penalty=1.1))],
                }
                b["tries"] = {}
                for name, parts in tries.items():
                    got = [once(j, k, **m) for j, m in parts]
                    ts = [rep.truncate_runaway(t) if rep.is_runaway(t, hit_limit=f == "length") else t for t, f in got]
                    b["tries"][name] = dict(text="\n".join(t for t in ts if t), parts=len(parts),
                                            loops=sum(rep.is_runaway(t, hit_limit=f == "length") for t, f in got))
            c["bands"].append(b)
        names = ["now"] + sorted({n for b in c["bands"] for n in b.get("tries", {})})
        c["texts"] = {n: merge_chunk_texts([(b.get("tries", {}).get(n) or {}).get("text", b["now"]) if n != "now" else b["now"]
                                            for b in c["bands"]], strict_window=SEAM_WINDOW) for n in names}
        seen = Counter(t for t in map(wg.token_key, c["seen"]) if len(t) >= 2)
        c["score"] = {}
        for n, t in dict(c["texts"], kept=c["text"]).items():
            got = Counter(x for x in wg._tokens(t) if len(x) >= 2)
            both = sum((got & seen).values())
            c["score"][n] = dict(words=len(t.split()), seen=sum(seen.values()), found=both, unseen=sum(got.values()) - both)
        c.pop("jpeg")
        return c

    with ThreadPoolExecutor(24) as ex, open(a.out / "cut.jsonl", "w") as f:
        for c in ex.map(one, cases):
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def report(a):
    ps = [json.loads(ln) for ln in open(a.out / "case-pages.jsonl")]
    cs = [json.loads(ln) for ln in open(a.out / "cut.jsonl")]
    total = sum(p["words"] for p in ps)
    print(len(ps), "pages,", total, "words,", sum(p["regions"] for p in ps), "regions;", len(cs), "cases;",
          sum(p.get("unmatched", 0) for p in ps), "not matched")
    print("flags:", Counter(w.split(":")[0] for c in cs for w in set(x.split(":")[0] for x in c["why"])))
    groups = defaultdict(list)
    for c in cs:
        bad = [b for b in c["bands"] if b["runaway"] or b["finish"] == "length"]
        kinds = {b["loop"] or "hit the limit" for b in bad}
        cut = any(b["runaway"] and (b["strips"] in (None, "loop", "error", "empty")) for b in bad)
        groups["no loop this time" if not bad else "dots" if "dots" in kinds else "other loop" if "other" in kinds
               else "hit the limit", "cut" if cut else "recovered by strips" if bad else "-"].append(c)
    for g, xs in sorted(groups.items()):
        print("\n", g, len(xs), "regions on", len({c["key"] for c in xs}), "pages;",
              "too short for strips:", sum(any(b["runaway"] and b["strips"] is None for b in c["bands"]) for c in xs))
        for n in ("kept", "now", "dots painted out", "few lines at a time", "both", "penalty 1.1"):
            v = [c["score"][n] for c in xs if n in c["score"]]
            if v:
                s = {k: sum(x[k] for x in v) for k in v[0]}
                print(f"   {n:22} n {len(v):4} docTR words {s['seen']:6} found {s['found']:6} ({s['found'] / max(1, s['seen']):.0%})"
                      f"  other words {s['unseen']:6}  all {s['words']:6} ({s['words'] / total:.3%} of text)")


def offline(a):
    from newspaper_ocr import dot_leaders
    with open(a.out / "fixed.jsonl", "w") as f:
        for c in map(json.loads, open(a.out / "cut.jsonl")):
            for i, b in enumerate(c["bands"]):
                t = b.get("tries", {}).get("dots painted out")
                if not t or b["loop"] is None or not b["runaway"] or b["strips"] == "ok" or b["strips"] == "length":
                    continue
                if not dot_leaders.stuck(b["raw"]) or not b["dots_gone"] or t["loops"]:
                    continue
                text, n = dot_leaders.fill(b["now"], t["text"])
                f.write(json.dumps(dict(key=c["key"], region=c["region"], band=i, bbox=c["bbox"], before=b["now"],
                                        second=t["text"], after=text, added=n), ensure_ascii=False) + "\n")
    fixed(a)


def fix(a):
    from newspaper_ocr import dot_leaders
    from newspaper_ocr.recognizers.server import ServerReader
    server = ServerReader.of(PROFILE.with_(dot_leaders=True), a.url)
    fill, done = dot_leaders.fill, []

    def noted(first, second):
        out = fill(first, second)
        done.append((first, second, out))
        return out
    dot_leaders.fill = noted
    sent, post = [0], server._post
    server._post = lambda body: (sent.__setitem__(0, sent[0] + 1), post(body))[1]
    cases = [json.loads(ln) for ln in open(a.out / "cases.jsonl")][:a.limit]
    with open(a.out / "fixed.jsonl", "w") as f, open(a.out / "fixed-regions.jsonl", "w") as g:
        for c in cases:                                    # a region at a time, so a fill is known to be its
            done.clear()
            got = server.read_all([base64.b64decode(c["jpeg"])], scales=[c["scale"]], max_error_share=1)[0]
            g.write(json.dumps(dict({k: c[k] for k in ("key", "region", "bbox", "image", "text", "why")}, now=got.text,
                                    flags=got.flags), ensure_ascii=False) + "\n")
            for first, second, (after, n) in done:
                f.write(json.dumps(dict({k: c[k] for k in ("key", "region", "bbox", "image")}, before=first, second=second,
                                        after=after, added=n), ensure_ascii=False) + "\n")
    print(sent[0], "requests for", len(cases), "regions")
    fixed(a)


def fixed(a):
    rs = [json.loads(ln) for ln in open(a.out / "fixed.jsonl")]
    took = [r for r in rs if r["added"]]
    print(len(rs), "bands read without their dots;", len(took), "filled, on", len({r["key"] for r in took}), "pages;",
          sum(r["added"] for r in took), "words added")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="do", required=True)
    for name, fn in dict(collect=collect, read=read, report=report, offline=offline, fix=fix).items():
        s = sub.add_parser(name)
        s.set_defaults(fn=fn)
        if name == "collect":
            s.add_argument("src")
        s.add_argument("out", type=Path)
        s.add_argument("--workers", type=int, default=8)
        s.add_argument("--judged", type=Path)
        s.add_argument("--url", default="http://localhost:8000/v1")
        s.add_argument("--limit", type=int)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    a.fn(a)
