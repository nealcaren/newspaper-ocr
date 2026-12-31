"""What the rules change on pages already read (reads only): the counting cut by ``fix``'s own code, on copies in memory,
and which regions would be flagged ``overfull``.

    PYTHONPATH=src python benchmarks/invented/trial.py FILES.txt OUT.jsonl [--procs 8]

FILES.txt lists page JSON files, with ``.words.json`` and ``.alto.xml`` or ``.xml`` beside them."""
import argparse, json, statistics
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def _same(text, words, block):
    """Whether words.json (its *words*) and the region's *block* of the ALTO (none: no words) hold *text*'s words, hyphenated ones as one."""
    from newspaper_ocr.fixes import _word_tokens
    from newspaper_ocr.verdict import norm_word
    want = [norm_word(t) for t in text.split()]
    return want == [norm_word(t) for _, t in _word_tokens(words)] and want == block


def page(name):
    from newspaper_ocr import messages, verdict
    from newspaper_ocr.fixes import fix_page
    from newspaper_ocr.page_checks import parse_alto
    p = Path(name)
    stem = p.with_suffix("")
    try:
        doc, words = json.loads(p.read_text()), json.loads(Path(f"{stem}.words.json").read_text())
        alto = next(x for x in (Path(f"{stem}.alto.xml"), Path(f"{stem}.xml")) if x.exists()).read_text()
    except (OSError, ValueError, StopIteration) as e:
        return dict(page=name, error=repr(e)[:100])
    hs = [w[3] - w[1] for r in words["regions"] for ln in r["lines"] for w in ln if w[5] == 100 and len(w[4]) >= 3]
    h = statistics.median(hs) if len(hs) >= 30 else None
    was = [r["text"] for r in doc["regions"]]
    # as fix_page numbers them: a region blanked since the ALTO was written still has its number
    block_of = {i: f"TB.{n + 1}" for n, i in enumerate(i for i, r in enumerate(doc["regions"])
                                                       if r["text"].strip() or r.get("blanked_after"))}
    changes, runs = [], any(messages.counted(t.split()) for t in was)
    if runs:
        doc, words, alto, changes = fix_page(doc, words, alto, trim=False, messages=True)
    over = verdict.overfull_regions({i: (r["text"], r["bbox"]) for i, r in enumerate(doc["regions"]) if r["status"] == "ok"}, h)
    full = [dict(region=i, text=r["text"][:300]) for i, r in enumerate(doc["regions"])
            if r["status"] == "ok" and i in over]
    if not runs:
        return dict(page=name, overfull=full, cut=[], skipped=[])
    blocks = {b.id: [verdict.norm_word(t.words[0].full or t.words[0].text) for t in b.tokens] for b in parse_alto(alto)}
    per = {r["i"]: [w for ln in r["lines"] for w in ln] for r in words["regions"]}
    cut = [dict(region=c["region"], left=doc["regions"][c["region"]]["text"][:600], was=was[c["region"]][:600],
                gone=[len(was[c["region"]].split()), len(doc["regions"][c["region"]]["text"].split())],
                agrees=_same(doc["regions"][c["region"]]["text"], per.get(c["region"], []),
                             blocks.get(block_of[c["region"]], [])))
           for c in changes if "skipped" not in c and c["kind"] == "message"]
    return dict(page=name, overfull=full, cut=cut, skipped=[c for c in changes if "skipped" in c],
                counts_left=sum(bool(messages.counted(r["text"].split())) for r in doc["regions"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files"); ap.add_argument("out"); ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    C = Counter()
    with open(a.out, "w") as f, ProcessPoolExecutor(a.procs) as ex:
        for x in ex.map(page, Path(a.files).read_text().splitlines(), chunksize=40):
            C["pages"] += 1
            C["pages with errors"] += "error" in x
            for k in ("overfull", "cut", "skipped"):
                C[f"regions {k}"] += len(x.get(k, []))
            C["regions cut, print left"] += sum(bool(c["left"]) for c in x.get("cut", []))
            C["words cut"] += sum(c["gone"][0] - c["gone"][1] for c in x.get("cut", []))
            C["runs left"] += x.get("counts_left", 0)
            C["words and text differ"] += sum(not c["agrees"] for c in x.get("cut", []))
            if x.get("overfull") or x.get("cut") or x.get("skipped") or "error" in x:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    for k, v in C.items():
        print(k, v)
