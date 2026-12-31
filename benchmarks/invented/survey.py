"""Candidates for the two rules against invented text, from pages already read (reads only; no GPU).

    python3 -I survey.py SITE OUT.jsonl [--pages N] [--procs 4]

SITE holds ``*.json`` with ``*.words.json`` beside them.  Two kinds of line go to OUT.jsonl:

``count``  a run of 12 or more numbers that each go up by one, whatever stands between them being only punctuation
``size``   a region with more text than print of the page's size could fill: over 0.03 characters per px where the
           page's words are 15 px tall (Dangerous Press, where that limit was measured), less where they are taller

each with how much of it docTR read too (wc 100), and, for ``size``, the stretches docTR doesn't support.
"""
import argparse, json, random, re, statistics, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

NUM = re.compile(r"[(\[]?(\d{1,5})[.,)\]:;]*")
MARK = re.compile(r"[^\w]+")
WINDOW, SHARE, LONG = 12, 0.25, 15


def runs(toks):
    """(first, last + 1) of each run of 12+ numbers going up by one, marks between them ignored."""
    out, i = [], 0
    while i < len(toks):
        m = NUM.fullmatch(toks[i])
        if not m:
            i += 1
            continue
        n, last, j, k = int(m[1]), i, i + 1, 1
        while j < len(toks):
            if MARK.fullmatch(toks[j]):
                j += 1
                continue
            m = NUM.fullmatch(toks[j])
            if not m or int(m[1]) != n + 1:
                break
            n, last, k, j = n + 1, j, k + 1, j + 1
        if k >= 12:
            out.append((i, last + 1, k))
        i = last + 1
    return out


def unsupported(seen):
    """(first, last + 1) of the stretches of 15+ words in which docTR's share, over windows of 12, stays under a quarter."""
    n = len(seen)
    if n < WINDOW:
        return [(0, n)] if n and sum(seen) < SHARE * n else []
    ok = [False] * n
    for a in range(n - WINDOW + 1):
        if sum(seen[a:a + WINDOW]) >= SHARE * WINDOW:
            hits = [k for k in range(a, a + WINDOW) if seen[k]]
            for k in range(hits[0], hits[-1] + 1):
                ok[k] = True
    out, i = [], 0
    while i < n:
        j = i
        while j < n and not ok[j]:
            j += 1
        if j - i >= LONG:
            out.append((i, j))
        i = max(j, i + 1)
    return out


def page(jp):
    jp = Path(jp)
    try:
        doc = json.loads(jp.read_text())
        words = json.loads(jp.with_name(jp.stem + ".words.json").read_text())
    except (OSError, ValueError):
        return None
    per = {w["i"]: [x for ln in w["lines"] for x in ln] for w in words["regions"]}
    hs = [x[3] - x[1] for ws in per.values() for x in ws if x[5] == 100 and len(x[4]) >= 3]
    h = statistics.median(hs) if len(hs) >= 30 else None
    limit = 0.03 * min(1, (15 / h) ** 2) if h else 0.03
    out = []
    for i, r in enumerate(doc["regions"]):
        ws = per.get(i)
        t = (r.get("text") or "").strip()
        if not ws or len(t) < 20 or r.get("status") != "ok":
            continue
        toks, seen, b = [x[4] for x in ws], [x[5] == 100 for x in ws], r["bbox"]
        base = dict(page=str(jp), region=i, label=r["label"], bbox=b, h=h, flags=r.get("flags", []), words=len(toks))
        for a, z, k in runs(toks):
            out.append(dict(base, kind="count", at=[a, z], numbers=k, seen=sum(seen[a:z]),
                            before=" ".join(toks[max(0, a - 12):a]), text=" ".join(toks[a:min(z, a + 40)]),
                            after=" ".join(toks[z:z + 12])))
        d = len(t) / ((b[2] - b[0] + 24) * (b[3] - b[1] + 24))
        if d > limit:
            cut = unsupported(seen)
            gone = {k for a, z in cut for k in range(a, z)}
            out.append(dict(base, kind="size", density=round(d, 5), limit=round(limit, 5), seen=sum(seen), cut=cut,
                            keeps=" ".join(x for k, x in enumerate(toks) if k not in gone)[:900],
                            loses=" ... ".join(" ".join(toks[a:z]) for a, z in cut)[:900]))
    return out, h, len(doc["regions"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("site"); ap.add_argument("out")
    ap.add_argument("--pages", type=int); ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    files = sorted(str(p) for p in Path(a.site).rglob("*.json") if not p.name.endswith(".words.json"))
    if a.pages and a.pages < len(files):
        files = random.Random(1).sample(files, a.pages)
    n, heights, C = 0, [], Counter()
    with open(a.out, "w") as f, ProcessPoolExecutor(a.procs) as ex:
        for got in ex.map(page, files, chunksize=40):
            if got is None:
                C["pages without both files"] += 1
                continue
            n += 1
            C["regions"] += got[2]
            if got[1]:
                heights.append(got[1])
            for x in got[0]:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
                C[x["kind"]] += 1
                if x["kind"] == "count":
                    size = "12-19" if x["numbers"] < 20 else "20-31" if x["numbers"] < 32 else "32+"
                    share = x["seen"] / (x["at"][1] - x["at"][0])
                    C["count", size, "docTR read " + ("none" if not share else "under 10%" if share < .1 else
                                                     "10 to 30%" if share < .3 else "30%+")] += 1
                else:
                    C["size", "all goes" if not x["keeps"] else "part goes" if x["cut"] else "all stays"] += 1
    print(n, "pages; word height p10/p50/p90", [sorted(heights)[int(q * len(heights))] for q in (.1, .5, .9)] if heights else None)
    for k, v in sorted(C.items(), key=str):
        print(" ", k, v)


if __name__ == "__main__":
    main()
