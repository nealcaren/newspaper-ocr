"""The second reader on boxes whose print has been transcribed: what it takes out, right and wrong.

    python boxes.py read BOXES.jsonl OUT.jsonl --who glm --server URL         # GLM-OCR, with its doubt
    python boxes.py read BOXES.jsonl OUT.jsonl --who second --server URL [--prompt TEXT]
    python boxes.py read BOXES.jsonl OUT.jsonl --who doctr                    # the word detector run uses for placement
    python boxes.py score TRANSCRIPTIONS.jsonl GLM.jsonl NAME=SECOND.jsonl ... [--doctr DOCTR.jsonl]

BOXES.jsonl has ``id`` and ``crop`` (an image file).  A transcription marks doubtful print as ``word [?]`` and unreadable
print as ``[illegible]``.  Words are compared as the second reader compares them.  Counted, for GLM-OCR alone and after
each second reader, at several limits of doubt:

- plain words: of those the transcriber was sure of, how many GLM-OCR's text has, exactly
- nothing readable: words written for boxes where the transcriber could read nothing (none is right)
- elsewhere: words that fit neither a plain nor a doubtful word of the transcription (invented, or misread)
"""
import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LIMITS = (0, .5, .75, 1, 1.25, 1.5, 2, 1e9)


def load(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def jpeg(path):
    from PIL import Image
    from newspaper_ocr.crops import jpeg_bytes
    return jpeg_bytes(Image.open(path).convert("L"), 90)


def read(a):
    from newspaper_ocr.recognizers.server import ServerReader
    from newspaper_ocr.second_reader import SecondReader
    boxes = load(a.boxes)
    if a.who == "doctr":
        from PIL import Image
        from newspaper_ocr.profiles import get
        from newspaper_ocr.word_geometry import DoctrWords, lines_of
        p = get("newsprint-2026")
        words = DoctrWords(det_arch=p.det_arch, reco_arch=p.reco_arch, scope=p.word_scope)
        with open(a.out, "w", encoding="utf-8") as f:
            for b in boxes:
                im = Image.open(b["crop"]).convert("RGB")
                got = words(im, regions=[(0, 0, *im.size)], outside=False)
                f.write(json.dumps(dict(id=b["id"], text="\n".join(" ".join(w.text for w in ln) for ln in lines_of(got))),
                                   ensure_ascii=False) + "\n")
        return
    crops = [jpeg(b["crop"]) for b in boxes]
    r = (ServerReader(a.server, concurrency=a.concurrency, unsure=.75) if a.who == "glm" else
         SecondReader(a.server, prompt=a.prompt, concurrency=a.concurrency))
    t = time.monotonic()
    with ThreadPoolExecutor(a.concurrency) as ex:
        got = r.read_all(crops, ex, max_error_share=1)
    s = time.monotonic() - t
    with open(a.out, "w", encoding="utf-8") as f:
        for b, x in zip(boxes, got):
            f.write(json.dumps(dict(id=b["id"], text=x.text, flags=x.flags, doubt=x.doubt), ensure_ascii=False) + "\n")
    print(f"{a.who}: {len(boxes)} boxes in {s:.1f} s ({s / len(boxes):.3f} s each), {sum(x.failed for x in got)} failed")


def reference(text):
    """A transcription's words: [(word, sure of it)]."""
    out = []
    for m in re.finditer(r"\[illegible\]|\[\?\]|[^\s\[]+|\[", text):
        t = m.group()
        if t == "[?]" and out:
            out[-1] = (out[-1][0], False)
        elif t not in ("[?]", "[illegible]"):
            out.append((t, True))
    return out


def judge(words, ref):
    """For GLM-OCR's *words*: which plain reference word each is, exactly (or None), and whether it fits any at all."""
    from newspaper_ocr.second_reader import _parts, agree
    rp, wp = _parts([w for w, _ in ref]), _parts(words)
    fits = agree([p for _, p in wp], [p for _, p in rp])
    fit = {i for (at, _), ok in zip(wp, fits) if ok for i in at}
    from difflib import SequenceMatcher
    plain = {}
    for m in SequenceMatcher(None, [p for _, p in wp], [p for _, p in rp], autojunk=False).get_matching_blocks():
        for k in range(m.size):
            if ref[rp[m.b + k][0][0]][1]:
                plain.update((i, rp[m.b + k][0][0]) for i in wp[m.a + k][0])
    return plain, fit | set(plain), {i for at, _ in wp for i in at}


def score(a):
    from newspaper_ocr.second_reader import unread, usable
    refs = {r["id"]: r for r in load(a.transcriptions) if r.get("transcription") is not None and r["id"] not in a.skip}
    if a.set:
        refs = {k: r for k, r in refs.items() if r["set"] == a.set}
    glm = {r["id"]: r for r in load(a.glm)}
    seconds = {n: {r["id"]: r["text"] for r in load(p)} for n, p in (x.split("=", 1) for x in a.second)}
    doctr = {r["id"]: r["text"] for r in load(a.doctr)} if a.doctr else None
    ids = [i for i in refs if i in glm]
    n_plain = sum(ok for i in ids for _, ok in reference(refs[i]["transcription"]))
    empty = {i for i in ids if not reference(refs[i]["transcription"])}
    print(f"{len(ids)} boxes; {n_plain} plain words; {len(empty)} boxes with nothing readable")
    print(f"{'':28s} limit flagged | plain read | nothing readable: words, boxes with text | elsewhere: words that fit nothing")
    judged = {i: judge(glm[i]["text"].split(), reference(refs[i]["transcription"])) for i in ids}
    names = list(seconds) + ([f"{n} or docTR" for n in seconds] + ["docTR"] if doctr else [])
    gone = {}
    for n in names:
        for i in ids:
            w = glm[i]["text"].split()
            by = [seconds[n.split(" or ")[0]].get(i, "")] if n != "docTR" else []
            sets = [unread(w, usable(t)) for t in by]
            if "docTR" in n:                               # letters it read exactly: near misses prove little for it
                sets.append(unread(w, usable(doctr.get(i, ""))))
            gone[n, i] = set.intersection(*sets)
    rows = [("GLM-OCR alone", 1e9)] + [(n, x) for n in names for x in LIMITS[:-1]]
    for n, limit in rows:
        flagged = {i for i in ids if (glm[i]["doubt"] or 0) > limit}
        plain = bad = other = boxes = 0
        for i in ids:
            out = gone[n, i] if i in flagged else set()
            p, fit, real = judged[i]
            plain += len({r for k, r in p.items() if k not in out})
            left = [k for k in real if k not in out]
            if i in empty:
                bad, boxes = bad + len(left), boxes + bool(left)
            else:
                other += sum(k not in fit for k in left)
        print(f"{n:28s} {limit if limit < 1e9 else '-':>5} {len(flagged):7d} | {plain:5d} {plain / max(1, n_plain):6.1%} | {bad:6d} {boxes:3d} | {other:6d}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            for i in ids:
                w = glm[i]["text"].split()
                f.write(json.dumps(dict(id=i, doubt=glm[i]["doubt"], reference=refs[i]["transcription"], glm=glm[i]["text"], **{
                    n: " ".join(x if k not in gone[n, i] else f"~{x}~" for k, x in enumerate(w)) for n in names}), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="do", required=True)
    p = sub.add_parser("read")
    p.add_argument("boxes")
    p.add_argument("out")
    p.add_argument("--who", choices=["glm", "second", "doctr"], required=True)
    p.add_argument("--server")
    p.add_argument("--prompt", default="")
    p.add_argument("--concurrency", type=int, default=128)
    p = sub.add_parser("score")
    p.add_argument("transcriptions")
    p.add_argument("glm")
    p.add_argument("second", nargs="+")
    p.add_argument("--doctr")
    p.add_argument("--set")
    p.add_argument("--skip", nargs="*", default=[])
    p.add_argument("--out")
    a = ap.parse_args()
    (read if a.do == "read" else score)(a)
