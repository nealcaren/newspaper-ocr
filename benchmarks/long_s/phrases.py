"""Which neighbours tell a misread s-word from the real f-word it looks like ("to be fold": sold; "fold of": either).

    python phrases.py corpus.jsonl.gz src/newspaper_ocr/long_s_phrases.json

*corpus.jsonl.gz*: a page per line, its text in "chandra", from a reader that seldom takes the long s for f.  For each
f-word that is an s-word with s for f, the words right before and right after that go with the s-word at least RATIO
times as often as with the f-word are kept, and the pairs of both that do where neither does alone.  Neighbours are compared with f and s as one letter.
"""
import gzip
import json
import sys
from collections import Counter, defaultdict

from newspaper_ocr import long_s as L

RATIO, SEEN, PAIR = 100, 30, 200


def main(corpus, dest):
    vocab, before, after, both = Counter(), defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for x in gzip.open(corpus, "rt", encoding="utf-8"):
        ws = [w.lower() for w in L._WORD.findall(json.loads(x)["chandra"] or "")]
        vocab.update(ws)
        f = [w.replace("f", "s") for w in ws]
        for i, w in enumerate(ws):
            if "f" in w[:-1] or "s" in w[:-1]:
                if i:
                    before[w][f[i - 1]] += 1
                if i + 1 < len(ws):
                    after[w][f[i + 1]] += 1
                    if i:
                        both[w][f"{f[i - 1]} {f[i + 1]}"] += 1
    out = {}
    for w, n in vocab.items():
        s, zs, zw = L.with_s(w)
        if n < 3 or not s or zw < L.NO_WORD or vocab[s] < PAIR:
            continue
        sides = [[c for c, k in side[s].most_common() if k >= SEEN and k >= RATIO * (side[w][c] + 0.5)]
                 for side in (before, after, both)]
        sides[2] = [p for p in sides[2] if p.split()[0] not in sides[0] and p.split()[1] not in sides[1]]
        if any(sides):
            out[w] = [s, *sides]
            print(f"{w} {n} / {s} {vocab[s]}: before {len(sides[0])} ({sum(before[s][c] for c in sides[0]) / vocab[s]:.0%})"
                  f" {' '.join(sides[0][:12])} | after {len(sides[1])} ({sum(after[s][c] for c in sides[1]) / vocab[s]:.0%})"
                  f" {' '.join(sides[1][:12])} | both {len(sides[2])}"
                  f" ({sum(both[s][c] for c in sides[2]) / vocab[s]:.0%}) {', '.join(sides[2][:12])}")
    with open(dest, "w", encoding="utf-8") as f:            # a word per line
        f.write("{\n" + ",\n".join(f"{json.dumps(w)}: {json.dumps(v, ensure_ascii=False)}" for w, v in sorted(out.items())) + "\n}\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
