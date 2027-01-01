"""What the long s fix (newspaper_ocr.long_s) does to pages read already.

    python score.py tune.jsonl.gz [--fixed out.jsonl.gz] [--skip ID ...]

Each line is a page: {"id", "date", "regions": [text, ...], "chandra": another reading or null}.  Every word with an f
that could be a long s is looked up in the other reading by its neighbours (f and s counted as one letter there), which
says whether it is a misread s or a real f; without another reading the changes are only listed.
"""
import argparse
import gzip
import json
from collections import Counter, defaultdict

from newspaper_ocr import long_s as L


def words(t):
    return L.words(t or "")


def fold(w):
    return w.lower().replace("f", "s")


def contexts(toks):
    f = [""] + [fold(w) for w in toks] + [""]
    return [(f[i], f[i + 1], f[i + 2]) for i in range(len(toks))]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("pages")
    a.add_argument("--fixed")
    a.add_argument("--skip", nargs="*", default=[])
    a.add_argument("--top", type=int, default=150)
    a = a.parse_args()
    pages = [json.loads(x) for x in gzip.open(a.pages, "rt", encoding="utf-8")]
    changed, unsure, odd, tally = Counter(), Counter(), Counter(), Counter()
    near_words = Counter()
    wrong_by, left_by = Counter(), Counter()
    on, near = [], []
    out = gzip.open(a.fixed, "wt", encoding="utf-8") if a.fixed else None
    for p in pages:
        regs = dict(enumerate(p["regions"]))
        new = {**regs, **L.fix_page(regs)}
        share = new != regs
        if out:
            out.write(json.dumps(dict(p, regions=[new[i] for i in regs]), ensure_ascii=False) + "\n")
        n = sum(len(words(t)) for t in regs.values())
        shown = L.shown_by("\n\n".join(t for t in regs.values() if t and L.in_english(t)))
        kinds = Counter(m[0].lower() for t in regs.values() for m in L._found(t or "")
                        if m[0].lower() in shown)
        ch = 0
        other = defaultdict(Counter)
        if p.get("chandra") and p["id"] not in a.skip:
            toks = words(p["chandra"])
            for w, (x, y, z) in zip(toks, contexts(toks)):
                for k in (("both", x, y, z), ("before", x, y), ("after", y, z)):
                    other[k][w.lower()] += 1
        for i, t in regs.items():
            if len(t or "") != len(new[i] or ""):
                raise ValueError(f"{p['id']}: the fix changed the length of a text")
            at = L._found(t or "")
            b, c = ([L._CUT.sub("", x[m.start():m.end()]) for m in at] for x in (t, new[i]))
            for w, v, (x, y, z) in zip(b, c, contexts(b)):
                if w != v:
                    changed[w.lower(), v.lower()] += 1
                    ch += 1
                s, zs, zw = L.with_s(w)
                if "f" in w[:-1] and zw < L.NO_WORD and w == v:
                    odd[w.lower()] += 1
                if not other or "f" not in w[:-1]:
                    continue
                seen = other.get(("both", x, y, z)) or other.get(("before", x, y)) or other.get(("after", y, z))
                if not seen or len(seen) > 1:
                    tally["not found in the other reading"] += 1
                    continue
                truth = next(iter(seen))
                misread = truth != w.lower()
                tally["misread s" if misread else "real f"] += 1
                if misread:
                    tally["misread, right now" if v.lower() == truth else "misread, left or wrong"] += 1
                    if v.lower() != truth:
                        left_by[w.lower(), v.lower(), truth] += 1
                elif v != w:
                    tally["real f, changed"] += 1
                    wrong_by[w.lower(), v.lower()] += 1
                if misread and zw >= L.NO_WORD:
                    near_words[w.lower(), truth, v != w, x, z] += 1
        (on if share else near).append((p["id"], p.get("date"), n, sum(kinds.values()), len(kinds), ch,
                                        kinds.most_common(5)))
    print("pages", len(pages), "with the long s", len(on), "changes", sum(changed.values()))
    print(dict(tally))
    fmt = lambda c: ", ".join(f"{'>'.join(k) if isinstance(k, tuple) else k} {n}" for k, n in c.most_common(a.top))
    print("\nREAL f CHANGED:", fmt(wrong_by))
    print("\nMISREAD, LEFT:", fmt(left_by))
    print("\nCHANGED:", fmt(changed))
    print("\nNO WORD, LEFT:", fmt(odd))
    print("\nWORDS EITHER WAY, misread (read, printed, changed, before, after):")
    print("; ".join(" ".join(map(str, k)) + f" {n}" for k, n in sorted(near_words.items())))
    print("\nPAGES ON (id, date, words, misread, kinds, changes)")
    for x in on[:60]:
        print(*x)
    print("\nPAGES OFF with the most misread words")
    for x in sorted(near, key=lambda x: -x[4])[:25]:
        print(*x)


if __name__ == "__main__":
    main()
