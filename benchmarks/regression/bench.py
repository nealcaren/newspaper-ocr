#!/usr/bin/env python
"""Regression benchmark: run a pipeline config over NewsBench and compare runs.

Every PR that can change output reports its effect with this script, against a
baseline run of ``main``. Two subcommands:

    # run a config, writing pages + regions to runs/<config>/<label>/
    python bench.py run doclayout-tess --label main --newsbench ~/GitHub/newsbench

    # compare runs; the first is the baseline unless --base is given
    python bench.py score runs/doclayout-tess/main runs/doclayout-tess/my-branch \\
        --newsbench ~/GitHub/newsbench

Scores
------
``overall`` (1 - CER) and ``bowF1`` come from NewsBench's own ``score.py``, so the
numbers match the README. Three span measures say *what kind* of error moved,
in word tokens (lowercase alphanumeric, NewsBench's tokenizer):

* ``miss``  — gold tokens in a run of at least ``SPAN`` tokens that the output
  doesn't contain (no word pair through the token appears in the output): text
  dropped wholesale, e.g. a block the detector never proposed.
* ``extra`` — output tokens in such a run with no match in the gold: invented
  text, or real text the gold omits (the gold misses about 1% of the page).
* ``dup``   — repeats of an output 8-gram beyond the number of times the gold
  has it (at least once), as a share of output 8-grams: passages printed twice.

Coverage is tested with word pairs rather than longer n-grams so that misreads
don't count as missing text: with 4-grams, Tesseract's misreads showed up as
5.5% "missing"; with pairs, gpt-5.6-luna, GLM-OCR and Tesseract on the same
detector come out at 0.13%, 0.22% and 0.46%, close to the 0.27% hand-classified
true-miss rate in ``docs/error-analysis.md``.

Read cache
----------
Region reads are cached in ``cache/reads.sqlite``, keyed by the crop's pixels
and a hash of the recognizer's source files. A layout change re-reads only the
crops it changed; a change to recognizer code invalidates its reads. Pass
``--no-cache`` to read everything fresh.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import re
import sqlite3
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPAN = 8
DUP_N = 8


# --- configs -----------------------------------------------------------------

def build_pipeline(config: str, args):
    """Return the Pipeline for a named config."""
    from newspaper_ocr import Pipeline

    if config == "doclayout-tess":
        return Pipeline(detector="doclayout_yolo", recognizer="tesseract", output="text")
    if config == "doclayout-glm-mlx":
        from newspaper_ocr.recognizers.glm_ocr import GlmOcrRecognizer
        rec = GlmOcrRecognizer(mode="api", api_url=args.server
                               or "http://localhost:8080/v1/chat/completions")
        return Pipeline(detector="doclayout_yolo", recognizer=rec, output="text")
    if config == "doclayout-glm-vllm":
        # GLM-OCR behind `vllm serve`; --server is the API root (…/v1).
        from newspaper_ocr.recognizers.openai_compat import OpenAiCompatRecognizer
        rec = OpenAiCompatRecognizer(
            base_url=args.server or "http://127.0.0.1:8000/v1",
            model=args.served_name or "zai-org/GLM-OCR", api_key="none",
            prompt="Text Recognition:", max_tokens=4096,
            extra_body={"temperature": 0}, concurrency=args.concurrency)
        return Pipeline(detector="doclayout_yolo", recognizer=rec, output="text")
    if config == "mineru-dl":
        return Pipeline(detector="mineru-vllm", hole_fill_detector="doclayout_yolo",
                        recognizer="mineru-vllm", output="text")
    raise SystemExit(f"unknown config {config!r}; one of {', '.join(CONFIGS)}")


CONFIGS = ("doclayout-tess", "doclayout-glm-mlx", "doclayout-glm-vllm", "mineru-dl")


# --- read cache --------------------------------------------------------------

def _source_hash(recognizer) -> str:
    """Hash of the recognizer's module plus the shared post-processing it uses."""
    import newspaper_ocr.markup
    import newspaper_ocr.repetition
    h = hashlib.sha1(type(recognizer).__qualname__.encode())
    for mod in (inspect.getmodule(type(recognizer)), newspaper_ocr.repetition,
                newspaper_ocr.markup):
        h.update(Path(inspect.getfile(mod)).read_bytes())
    return h.hexdigest()[:16]


def install_cache(recognizer, path: Path, namespace: str) -> dict:
    """Patch *recognizer*'s read methods (on the instance) to go through a cache.

    The class is left alone, so the pipeline's isinstance checks still hold.
    Returns a dict of hit/miss counters.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, check_same_thread=False)
    db.execute("CREATE TABLE IF NOT EXISTS reads (k TEXT PRIMARY KEY, v TEXT)")
    lock = threading.Lock()
    stats = {"hit": 0, "miss": 0}
    ns = f"{namespace}:{_source_hash(recognizer)}"

    def key(region):
        im = region.image
        h = hashlib.sha1(f"{ns}|{im.mode}|{im.size}|{region.label}".encode())
        h.update(im.tobytes())
        return h.hexdigest()

    def get(region):
        if region.image is None:
            return None
        with lock:
            row = db.execute("SELECT v FROM reads WHERE k=?", (key(region),)).fetchone()
        if row is None:
            stats["miss"] += 1
            return None
        stats["hit"] += 1
        v = json.loads(row[0])
        region.text, region.status = v["text"], v["status"]
        region.text_primary = v.get("text_primary", "")
        return region

    def put(region):
        if region.image is None:
            return
        v = {"text": region.text, "status": region.status,
             "text_primary": region.text_primary}
        with lock:
            db.execute("INSERT OR REPLACE INTO reads VALUES (?, ?)",
                       (key(region), json.dumps(v)))
            db.commit()

    def wrap_one(fn):
        def cached(region):
            if get(region) is not None:
                return region
            out = fn(region)
            put(out)
            return out
        return cached

    for name in ("recognize", "recognize_region"):
        fn = getattr(recognizer, name, None)
        if fn is not None:
            setattr(recognizer, name, wrap_one(fn))

    batch = getattr(recognizer, "recognize_regions", None)
    if batch is not None:
        def cached_batch(page_image, regions):
            todo = [r for r in regions if get(r) is None]
            if todo:
                for r in batch(page_image, todo):
                    put(r)
            return regions
        recognizer.recognize_regions = cached_batch
    return stats


# --- run ---------------------------------------------------------------------

def _git_rev() -> str:
    """Revision of the newspaper_ocr code being run (it may come from PYTHONPATH)."""
    import newspaper_ocr
    where = Path(newspaper_ocr.__file__).resolve().parent
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=where,
                             capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=where,
                               capture_output=True, text=True).stdout.strip()
        return rev + ("+dirty" if dirty else "")
    except OSError:
        return "unknown"


def cmd_run(args):
    pipe = build_pipeline(args.config, args)
    stats = None
    if not args.no_cache:
        stats = install_cache(pipe.recognizer, Path(args.cache), args.config)
    out = Path(args.out or HERE / "runs" / args.config / args.label)
    out.mkdir(parents=True, exist_ok=True)
    imgs = sorted((Path(args.newsbench) / "images").glob("*.jpg"))
    if args.limit:
        imgs = imgs[: args.limit]
    seconds = {}
    for i, img in enumerate(imgs, 1):
        t = time.time()
        layout = pipe.analyze(img)
        text = pipe.formatter.format(layout)
        seconds[img.stem] = round(time.time() - t, 1)
        (out / f"{img.stem}.txt").write_text(text, encoding="utf-8")
        regions = [dict(id=r.id, bbox=list(r.bbox.to_tuple()), label=r.label,
                        status=r.status, source=r.source, engine=r.engine,
                        text=r.text, text_primary=r.text_primary)
                   for r in layout.regions]
        (out / f"{img.stem}.json").write_text(json.dumps(regions), encoding="utf-8")
        print(f"[{i}/{len(imgs)}] {img.stem} {seconds[img.stem]:.0f}s "
              f"{len(regions)} regions", flush=True)
    meta = dict(config=args.config, label=args.label, rev=_git_rev(),
                seconds=seconds, cache=stats)
    (out / "_run.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}  rev={meta['rev']}  cache={stats}")


# --- score -------------------------------------------------------------------

def _load_newsbench_score(root: Path):
    spec = importlib.util.spec_from_file_location("nb_score", root / "score.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _uncovered_runs(tokens: list[str], other: set, n: int = 2) -> int:
    """Tokens in runs of >= SPAN that no n-gram of *other* passes through."""
    covered = [False] * len(tokens)
    for i in range(len(tokens) - n + 1):
        if tuple(tokens[i:i + n]) in other:
            for j in range(i, i + n):
                covered[j] = True
    total = run = 0
    for c in covered + [True]:
        if c:
            if run >= SPAN:
                total += run
            run = 0
        else:
            run += 1
    return total


def _ngrams(tokens, n):
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def page_scores(nb, ref: str, hyp: str) -> dict:
    g, h = nb._tok.findall(ref.lower()), nb._tok.findall(hyp.lower())
    g2, h2 = set(_ngrams(g, 2)), set(_ngrams(h, 2))
    gd, hd = Counter(_ngrams(g, DUP_N)), Counter(_ngrams(h, DUP_N))
    return dict(cer=nb.cer(ref, hyp), bow=nb.bow_f1(ref, hyp),
                gold=len(g), hyp=len(h),
                miss=_uncovered_runs(g, h2), extra=_uncovered_runs(h, g2),
                dup=sum(c - max(gd[k], 1) for k, c in hd.items() if c > max(gd[k], 1)),
                hyp_ngrams=sum(hd.values()))


def summarize(nb, run: Path) -> dict:
    excludes = nb.load_excludes()
    pages, statuses, regions = {}, Counter(), 0
    for ref in sorted(nb.REF.glob("*.txt")):
        hyp = run / ref.name
        if ref.stem in excludes or not hyp.exists():
            continue
        pages[ref.stem] = page_scores(nb, nb.load_text(ref), nb.load_text(hyp))
        rj = run / f"{ref.stem}.json"
        if rj.exists():
            rs = json.loads(rj.read_text())
            regions += len(rs)
            statuses.update(r["status"] for r in rs)
    tot = lambda k: sum(p[k] for p in pages.values())
    n = len(pages)
    meta = json.loads((run / "_run.json").read_text()) if (run / "_run.json").exists() else {}
    overall = 1 - tot("cer") / n if n else float("nan")
    bow = tot("bow") / n if n else float("nan")
    return dict(run=str(run), rev=meta.get("rev", "?"), n=n, overall=overall, bowF1=bow,
                gap=bow - overall,
                miss=tot("miss") / max(1, tot("gold")),
                extra=tot("extra") / max(1, tot("hyp")),
                dup=tot("dup") / max(1, tot("hyp_ngrams")),
                regions=regions, statuses=dict(statuses),
                seconds=round(sum(meta.get("seconds", {}).values()), 1),
                pages={k: dict(overall=1 - v["cer"], bowF1=v["bow"]) for k, v in pages.items()})


COLS = [("overall", "{:.4f}", 1), ("bowF1", "{:.4f}", 1), ("gap", "{:.4f}", -1),
        ("miss", "{:.2%}", -1), ("extra", "{:.2%}", -1), ("dup", "{:.2%}", -1)]


def cmd_score(args):
    nb = _load_newsbench_score(Path(args.newsbench))
    runs = [summarize(nb, Path(r)) for r in args.runs]
    base = summarize(nb, Path(args.base)) if args.base else runs[0]
    if args.base:
        runs = [base] + runs
    hdr = "| run | rev | n | " + " | ".join(c for c, _, _ in COLS) + " | regions | sec |"
    print(hdr)
    print("|" + "---|" * (hdr.count("|") - 1))
    for s in runs:
        cells = []
        for c, fmt, _ in COLS:
            cell = fmt.format(s[c])
            if s is not base:
                d = s[c] - base[c]
                cell += f" ({'+' if d >= 0 else '−'}{fmt.format(abs(d))})"
            cells.append(cell)
        print(f"| {Path(s['run']).name} | {s['rev']} | {s['n']} | " + " | ".join(cells)
              + f" | {s['regions']} | {s['seconds']} |")
    for s in runs:
        if s is base:
            continue
        moved = sorted(((v["overall"] - base["pages"][k]["overall"], k)
                        for k, v in s["pages"].items() if k in base["pages"]))
        moved = [(d, k) for d, k in moved if abs(d) >= args.page_threshold]
        if moved:
            print(f"\n{Path(s['run']).name}: pages whose overall moved ≥ {args.page_threshold}")
            for d, k in moved:
                print(f"  {k}: {d:+.4f}")
    if args.json:
        Path(args.json).write_text(json.dumps(runs, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a config over NewsBench")
    r.add_argument("config", choices=CONFIGS)
    r.add_argument("--label", required=True, help="run name, e.g. main or a branch")
    r.add_argument("--newsbench", required=True, help="NewsBench checkout")
    r.add_argument("--out", help="output dir (default runs/<config>/<label>)")
    r.add_argument("--cache", default=str(HERE / "cache" / "reads.sqlite"))
    r.add_argument("--no-cache", action="store_true")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--server", help="recognizer endpoint (glm configs)")
    r.add_argument("--served-name", help="model name the server exposes")
    r.add_argument("--concurrency", type=int, default=8)
    s = sub.add_parser("score", help="compare runs (first = baseline)")
    s.add_argument("runs", nargs="+")
    s.add_argument("--newsbench", required=True)
    s.add_argument("--base", help="baseline run (default: the first run)")
    s.add_argument("--page-threshold", type=float, default=0.005)
    s.add_argument("--json", help="also write the summaries here")
    args = ap.parse_args()
    {"run": cmd_run, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
