"""Which neighbours tell a misread s-word from the real f-word it looks like ("to be fold": sold; "fold of": either).

    python phrases.py corpus.jsonl.gz src/newspaper_ocr/long_s_phrases.json

*corpus.jsonl.gz*: a page per line, its text in "chandra", from a reader that seldom takes the long s for f.  For each
f-word that is an s-word with s for f, the words right before and right after that go with the s-word at least RATIO
times as often as with the f-word are kept, and those that the f-word has too often for that.  Neighbours are
compared with f and s as one letter.
"""
import gzip
import json
import sys
from collections import Counter, defaultdict

from newspaper_ocr import long_s as L

RATIO, SEEN, PAIR = 100, 30, 200
#: ...and a neighbour seen with the f-word this often, and less than DOUBT times as often with the s-word (the MOST
#: common ones).
REAL, DOUBT, MOST = 3, 20, 30


def main(corpus, dest):
    vocab, before, after = Counter(), defaultdict(Counter), defaultdict(Counter)
    for x in gzip.open(corpus, "rt", encoding="utf-8"):
        ws = [w.lower() for w in L.words(json.loads(x)["chandra"] or "")]
        vocab.update(ws)
        f = [w.replace("f", "s") for w in ws]
        for i, w in enumerate(ws):
            if "f" in w[:-1] or "s" in w[:-1]:
                if i:
                    before[w][f[i - 1]] += 1
                if i + 1 < len(ws):
                    after[w][f[i + 1]] += 1
    out = {}
    for w, n in vocab.items():
        s, zs, zw = L.with_s(w)
        if n < 3 or not s or zw < L.NO_WORD or vocab[s] < PAIR:
            continue
        sides = [[c for c, k in side[s].most_common() if k >= SEEN and k >= RATIO * (side[w][c] + 0.5)]
                 for side in (before, after)]
        if any(sides):
            real = [[c for c, k in side[w].most_common() if k >= REAL and side[s][c] < DOUBT * k][:MOST]
                    for side in (before, after)]
            out[w] = [s, *sides, *real]
            print(f"{w} {n} / {s} {vocab[s]}: before {len(sides[0])} ({sum(before[s][c] for c in sides[0]) / vocab[s]:.0%})"
                  f" {' '.join(sides[0][:12])} | after {len(sides[1])} ({sum(after[s][c] for c in sides[1]) / vocab[s]:.0%})"
                  f" {' '.join(sides[1][:12])} | real before {' '.join(real[0][:12])} | real after {' '.join(real[1][:12])}")
    with open(dest, "w", encoding="utf-8") as f:            # a word per line
        f.write("{\n" + ",\n".join(f"{json.dumps(w)}: {json.dumps(v, ensure_ascii=False)}"
                                   for w, v in sorted(out.items())) + "\n}\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
