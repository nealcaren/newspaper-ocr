"""What whole-page docTR would add to pages `newspaper-ocr run` has read: census_repair (the one-page Pipeline's text
census) run on finished pages, with a record of every block of print docTR saw that no box's text holds, kept or not.

    trial.py layout PAIRS.tsv OUT --workers 16            CPU: every layout box, page furniture too
    trial.py find   PAIRS.tsv OUT --url http://h:8000/v1   GPU: docTR, the census and its reads
    trial.py sheets PAIRS.tsv OUT --n 200                  a picture per sampled block, for a check against the scan
    trial.py report OUT                                    counts
    trial.py compare PAIRS.tsv OUT --new DIR               the same pages read with --keep-dropped: what came and went

PAIRS.tsv: page image <tab> the page JSON `run` wrote.  Nothing it reads is changed.
"""
import argparse
import json
import random
import statistics
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

from newspaper_ocr import word_geometry as wg
from newspaper_ocr.models import BBox, PageLayout, Region
from newspaper_ocr.profiles import PROFILES

PROFILE = PROFILES["newsprint-2026"]


def key_of(image) -> str:
    p = Path(image)
    return "_".join(p.with_suffix("").parts[-5:]).strip("/_")


def pairs(path):
    out = [ln.split("\t")[:2] for ln in Path(path).read_text().splitlines() if ln.strip()]
    assert len({key_of(x) for x, _ in out}) == len(out), "two images share a key"
    return out


# --- layout: all boxes, furniture included -------------------------------------------------------------------------

def _layout(image):
    from newspaper_ocr import crops as A
    from newspaper_ocr.detectors.as_yolo import AsYoloDetector
    from newspaper_ocr.runner import load_page
    global _DET
    if "_DET" not in globals():
        _DET = AsYoloDetector(skip_lines=True, providers=["CPUExecutionProvider"], region_images=False)
    try:
        regs = A.layout(load_page(image, PROFILE), _DET)
        return dict(key=key_of(image), boxes=[[*g.bbox.to_tuple(), g.label] for g in regs])
    except Exception as e:  # noqa: BLE001
        return dict(key=key_of(image), error=repr(e))


def layout(a):
    images = [x for x, _ in pairs(a.pairs)]
    with ProcessPoolExecutor(a.workers) as ex, open(a.out / "layout.jsonl", "w") as f:
        for r in ex.map(_layout, images):
            f.write(json.dumps(r) + "\n")


# --- find ----------------------------------------------------------------------------------------------------------

class Reader:
    """A server reader as census_repair calls a recognizer, with its calls counted."""

    def __init__(self, server, pool, scale):
        self.server, self.pool, self.scale, self.calls, self.seconds = server, pool, scale, 0, 0.0

    def recognize(self, region):
        from newspaper_ocr.crops import jpeg_bytes
        t0 = time.perf_counter()
        got = self.server.read_all([jpeg_bytes(region.image.convert("L"), 90)], executor=self.pool,
                                   scales=[self.scale], max_error_share=1)[0]
        self.calls += 1
        self.seconds += time.perf_counter() - t0
        region.text, region.status = got.text, "error" if got.failed else "ok"
        region.flags = got.flags
        return region


def clean(text):
    from newspaper_ocr.markup import to_plain
    from newspaper_ocr.refusal_filter import drop_refusals
    r = Region(bbox=BBox(0, 0, 1, 1), image=None, label="text", text=to_plain(text), id="c")
    r = drop_refusals(PageLayout(image=None, regions=[r])).regions
    return (r[0].text or "") if r and r[0].status == "ok" else ""


def share_in(box, others):
    """The largest share of *box* in one of *others*, and which."""
    area = max(1, (box[2] - box[0]) * (box[3] - box[1]))
    best = (0.0, None)
    for o in others:
        w, h = min(box[2], o[2]) - max(box[0], o[0]), min(box[3], o[3]) - max(box[1], o[1])
        if w > 0 and h > 0 and w * h / area > best[0]:
            best = (w * h / area, o[4])
    return round(best[0], 2), best[1]


def outside_blocks(regions, detected, recognizer, rgb):
    """census_repair's step 2, every block noted with the test that stopped it ("added": none).  A block its own rule
    would not read is read here too, so what the rule costs can be seen."""
    W, H = rgb.size
    kept = [x for x in regions if (x.text or "").strip()]
    kb = [x.bbox.to_tuple() for x in kept]
    loose = [b for b in detected if len([c for c in b.text if c.isalnum()]) >= 2 and not any(wg._inside(b, k) for k in kb)]
    out = []
    for g in wg._blocks(loose):
        ts = [b.text for b in g]
        h = statistics.median([b.y1 - b.y0 for b in g])
        gb = [max(0, int(min(b.x0 for b in g) - h / 2)), max(0, int(min(b.y0 for b in g) - h / 3)),
              min(W, int(max(b.x1 for b in g) + h / 2)), min(H, int(max(b.y1 for b in g) + h / 3))]
        rec = dict(where="outside", bbox=gb, words=len(g), detected=" ".join(ts),
                   score=round(statistics.mean(b.score for b in g), 3))
        small = len(g) < 2 and sum(c.isalpha() for c in ts[0]) < 6
        wordy = wg._wordy(ts)
        if small and not wordy:
            out.append(dict(rec, stage="one short word"))
            continue
        got = recognizer.recognize(Region(bbox=BBox(*gb), image=rgb.crop(gb), label="text"))
        t = clean(got.text or "").strip() if got.status == "ok" else ""
        rec.update(read=t, rule_reads=not small and wordy)
        near = [x for x in kept if x.bbox.x0 - 3 * h < gb[2] and x.bbox.x1 + 3 * h > gb[0]
                and x.bbox.y0 - 3 * h < gb[3] and x.bbox.y1 + 3 * h > gb[1]]
        alike = SequenceMatcher(None, wg.norm(" ".join(ts)), wg.norm(t), autojunk=False).ratio()
        have = max((wg._kept_share(t, x.text or "") for x in near), default=0.0) if t else 0.0
        rec.update(alike=round(alike, 2), already=round(have, 2))
        rec["stage"] = ("one short word" if small else "detected words not text" if not wordy else
                        "read empty" if not t else "read not text" if not wg._wordy(t.split()) else
                        "read too long" if len(t) > 3 * sum(map(len, ts)) + 20 else
                        "reads disagree" if alike < 0.5 else "already read" if have >= 0.8 else "added")
        out.append(rec)
    return out


def find(a):
    from newspaper_ocr.recognizers.server import ServerReader
    from newspaper_ocr.runner import load_page
    boxes = {}
    for ln in open(a.out / "layout.jsonl"):
        r = json.loads(ln)
        boxes[r["key"]] = r.get("boxes")
    words = wg.DoctrWords(det_arch=PROFILE.det_arch, reco_arch=PROFILE.reco_arch, scope="regions")
    words._load()
    server = ServerReader.of(PROFILE, a.url)
    requests = ThreadPoolExecutor(128)
    lock, gpu = threading.Lock(), threading.Lock()
    fb, fp = open(a.out / "blocks.jsonl", "w"), open(a.out / "pages.jsonl", "w")

    def page(image, doc_path):
        key = key_of(image)
        doc = json.loads(Path(doc_path).read_text())
        img = load_page(image, PROFILE)
        if img.size != (doc["width"], doc["height"]):
            raise ValueError(f"{img.size} against {doc['width']}x{doc['height']}")
        scale = doc.get("pipeline", {}).get("crop_scale") or 1
        regs = [Region(bbox=BBox(*r["bbox"]), image=None, label=r["label"], text=r["text"], status=r["status"], id=f"r{i}")
                for i, r in enumerate(doc["regions"])]
        tb = [r.bbox.to_tuple() for r in regs if (r.text or "").strip()]
        with gpu:                                          # one page at a time, so the two times compare
            inside = words(img, regions=tb, outside=False) if tb else []
            t_in = words.timings["total"] if tb else 0.0
            # the pass `run` lacks: docTR on page tiles, the words outside the boxes kept as _call(outside=True) does
            t0 = time.perf_counter()
            whole = wg.DoctrWords._detect(words, words._load(), __import__("numpy").asarray(img), [(0, 0, *img.size)])[0]
            t_page = time.perf_counter() - t0
        whole = wg.dedup(whole)
        extra = [w for w in whole if not any(wg._centred_in(w, b) for b in tb)
                 and not any(wg._overlap(w, r) > 0.6 * min(wg._area(w), wg._area(r)) for r in inside)]
        detected = inside + extra
        blanked = [[*r["bbox"], r["status"]] for r in doc["regions"] if not r["text"].strip()]
        unread = [b for b in boxes.get(key) or [] if share_in(b[:4], [[*r["bbox"], 1] for r in doc["regions"]])[0] < 0.95]
        rgb = img.convert("RGB")
        mine, theirs = Reader(server, requests, scale), Reader(server, requests, scale)
        recs = outside_blocks(regs, detected, mine, rgb)
        # steps 1 and 3 by the package itself (step 2 too; its blocks are in recs)
        splits, ins = [], []
        t0 = time.perf_counter()
        lay, stats = wg.census_repair(PageLayout(image=None, regions=list(regs), width=img.width, height=img.height),
                                      detected, theirs, img, clean=clean, record=splits, inside_record=ins)
        t_census = time.perf_counter() - t0
        for r, reps, _ in splits:
            recs.append(dict(where="split", stage="added", bbox=list(r.bbox.to_tuple()), label=r.label, before=r.text,
                             read="\n\n".join(x.text or "" for x in reps), words=len((r.text or "").split())))
        for b in ins:
            recs.append(dict(b, where="inside", bbox=b.get("bbox") or b["region_bbox"],
                             detected=" ".join(b.get("sample") or []), words=b.get("words", b.get("detected", 0))))
        W, H = img.size
        for i, r in enumerate(recs):
            b = r["bbox"]
            r.update(id=f"{key}#{i}", key=key, image=str(image), size=[W, H],
                     edge=b[0] < 0.015 * W or b[1] < 0.01 * H or b[2] > 0.985 * W or b[3] > 0.99 * H,
                     blanked=share_in(b, blanked), unread=share_in(b, unread),
                     picture=share_in(b, [[*r_["bbox"], r_["label"]] for r_ in doc["regions"]
                                          if r_["label"] in ("photograph", "figure")]))
        rec = dict(key=key, image=str(image), json=str(doc_path), page_words=sum(len(r.text.split()) for r in regs if r.text),
                   detected_inside=len(inside), detected_outside=len(extra), t_inside=round(t_in, 3), t_page=round(t_page, 3),
                   t_census=round(t_census, 3), reads=theirs.calls, t_reads=round(theirs.seconds, 3), stats=stats,
                   unread_boxes=Counter(b[4] for b in unread))
        with lock:
            for r in recs:
                fb.write(json.dumps(r, ensure_ascii=False) + "\n")
            fp.write(json.dumps(rec) + "\n")
            fb.flush(), fp.flush()

    def safe(p):
        try:
            page(*p)
        except Exception as e:  # noqa: BLE001
            with lock:
                fp.write(json.dumps(dict(key=key_of(p[0]), error=repr(e)[:400])) + "\n")

    t0 = time.monotonic()
    with ThreadPoolExecutor(a.pages) as ex:
        list(ex.map(safe, pairs(a.pairs)[:a.limit]))
    print(f"{time.monotonic() - t0:.0f} s")


# --- what to look at ------------------------------------------------------------------------------------------------

def blocks(out):
    return [json.loads(ln) for ln in open(out / "blocks.jsonl")]


def place(b):
    """Where a block lies: boxes left unread on purpose, text blanked on purpose, the page's edge, or nowhere known."""
    if b["where"] != "outside":
        return b["where"]
    if b["unread"][0] >= 0.5:
        return f"in an unread {b['unread'][1]} box"
    if b["blanked"][0] >= 0.5:
        return f"in a box without text ({b['blanked'][1]})"
    return "page edge" if b["edge"] else "in no box"


def sheets(a):
    """Samples: of blocks added, and of those left out (4+ words docTR saw), each a crop with its surroundings."""
    from PIL import ImageDraw
    from newspaper_ocr.runner import load_page
    rng, all_ = random.Random(1), blocks(a.out)
    added = [b for b in all_ if b["stage"].startswith("added")]
    left = [b for b in all_ if not b["stage"].startswith("added") and b["words"] >= 4 and b["stage"] not in
            ("few detected words", "already read", "read already read")]
    pick = ([dict(b, group="added") for b in rng.sample(added, min(a.n, len(added)))]
            + [dict(b, group="left out") for b in rng.sample(left, min(a.n // 2, len(left)))])
    d = a.out / "sheets"
    d.mkdir(exist_ok=True)
    by = defaultdict(list)
    for i, b in enumerate(pick):
        by[b["image"]].append((i, b))
    for image, items in by.items():
        img = load_page(image, PROFILE)
        for i, b in items:
            x0, y0, x1, y1 = b["bbox"]
            m = max(120, (x1 - x0) // 3)
            box = (max(0, x0 - m), max(0, y0 - m), min(img.width, x1 + m), min(img.height, y1 + m))
            c = img.crop(box)
            ImageDraw.Draw(c).rectangle((x0 - box[0], y0 - box[1], x1 - box[0], y1 - box[1]), outline=(220, 0, 0), width=3)
            if max(c.size) > 1600:
                c.thumbnail((1600, 1600))
            c.save(d / f"{i:03d}.jpg", quality=88)
    (d / "key.jsonl").write_text("".join(json.dumps(dict(b, n=i, place=place(b)), ensure_ascii=False) + "\n"
                                         for i, b in enumerate(pick)))
    print(len(added), "added,", len(left), "left out with 4+ words;", len(pick), "drawn")


def report(a):
    ps = [json.loads(ln) for ln in open(a.out / "pages.jsonl")]
    bad = [p for p in ps if "error" in p]
    ps = [p for p in ps if "error" not in p]
    total = sum(p["page_words"] for p in ps)
    print(len(ps), "pages,", len(bad), "failed,", total, "words")
    for p in bad[:5]:
        print("  ", p)
    for k in ("t_inside", "t_page", "t_census", "t_reads", "reads", "detected_inside", "detected_outside"):
        v = [p[k] for p in ps]
        print(f"{k:18} mean {statistics.mean(v):.2f}  median {statistics.median(v):.2f}")
    t = defaultdict(lambda: [0, 0, 0, 0])
    per = Counter()
    for b in blocks(a.out):
        got = len((b.get("read") or "").split())
        if b["where"] == "split":
            got -= len(b["before"].split())
        r = t[b["where"], b["stage"].replace(" on a clean read", ""), place(b)]
        r[0] += 1
        r[1] += b["words"]
        r[2] += got
        if b["stage"].startswith("added"):
            per[b["key"]] += got
    print("\nwhere | stage | place | blocks | words docTR saw | words read | share of page text")
    for k, v in sorted(t.items(), key=lambda kv: -kv[1][1]):
        print(" | ".join(k), "|", v[0], "|", v[1], "|", v[2], f"| {v[2] / total:.3%}")
    for n in (1, 10, 25, 50, 100, 250):
        print(f"pages with {n}+ words added:", sum(v >= n for v in per.values()))
    for k, v in per.most_common(15):
        print("  ", v, k)


def compare(a):
    """Two runs over the same pages: the regions only the new one has (as blocks.jsonl, for `sheets`), and by page the
    words gained and lost (more or fewer of a word on the page), and the words in runs of 8 that the page has twice."""
    def twice(ts):
        runs = [tuple(ts[i:i + 8]) for i in range(len(ts) - 7)]
        c = Counter(runs)
        return len({k for i, r in enumerate(runs) if c[r] > 1 for k in range(i, i + 8)})

    def box(r):
        return r["label"], *r["bbox"]
    new = defaultdict(list)
    for p in a.new.rglob("*.json"):
        if not p.name.endswith(".words.json"):
            new[p.name].append(p)
    fb, rows = open(a.out / "blocks.jsonl", "w"), []
    for image, old in pairs(a.pairs):
        key, old = key_of(image), Path(old)
        found = new[old.name]
        if len(found) > 1:                                 # the same file name in several folders
            found = [p for p in found if p.parts[-4:] == old.parts[-4:]]
        if len(found) != 1:
            rows.append(dict(key=key, error=f"{len(found)} new pages"))
            continue
        o, n = json.loads(old.read_text()), json.loads(found[0].read_text())
        ot, nt = ([t for r in d["regions"] for t in wg._tokens(r["text"])] for d in (o, n))
        grams = {tuple(ot[i:i + 3]) for i in range(len(ot) - 2)}
        before, after = {box(r) for r in o["regions"]}, {box(r) for r in n["regions"]}
        added = [r for r in n["regions"] if box(r) not in before]
        for i, r in enumerate(added):
            ts, b = wg._tokens(r["text"]), r["bbox"]
            g = [tuple(ts[k:k + 3]) for k in range(len(ts) - 2)]
            fb.write(json.dumps(dict(
                id=f"{key}#{i}", key=key, image=image, where="kept box", label=r["label"], bbox=b, words=len(ts), detected="",
                stage="added" if r["text"].strip() else f"no text ({r['status']})", read=r["text"], flags=r.get("flags", []),
                already=round(sum(x in grams for x in g) / len(g), 2) if g else None,
                edge=b[0] < 0.015 * n["width"] or b[2] > 0.985 * n["width"]), ensure_ascii=False) + "\n")
        co, cn = Counter(ot), Counter(nt)
        rows.append(dict(key=key, old=len(ot), new=len(nt), boxes=len(added), gone=len(before - after),
                         gained=sum((cn - co).values()), lost=sum((co - cn).values()),
                         twice_old=twice(ot), twice_new=twice(nt)))
    fb.close()
    (a.out / "compare.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    ok = [r for r in rows if "error" not in r]
    print(len(ok), "pages,", len(rows) - len(ok), "without a new read")
    print({k: sum(r[k] for r in ok) for k in ("old", "new", "boxes", "gone", "gained", "lost", "twice_old", "twice_new")})
    for what in ("gained", "lost"):
        print("most", what)
        for r in sorted(ok, key=lambda r: -r[what])[:15]:
            print("  ", r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="do", required=True)
    for name, fn in dict(layout=layout, find=find, sheets=sheets, report=report, compare=compare).items():
        s = sub.add_parser(name)
        s.set_defaults(fn=fn)
        if name != "report":
            s.add_argument("pairs")
        s.add_argument("out", type=Path)
        s.add_argument("--workers", type=int, default=8)
        s.add_argument("--url", default="http://localhost:8000/v1")
        s.add_argument("--pages", type=int, default=8)
        s.add_argument("--limit", type=int)
        s.add_argument("--n", type=int, default=200)
        s.add_argument("--new", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    a.fn(a)
