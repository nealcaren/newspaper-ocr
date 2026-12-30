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
crops it changed; a change to recognizer code invalidates its reads. MinerU's
own page layouts are cached the same way (its vLLM layout isn't deterministic;
see :func:`install_layout_cache`). Pass ``--no-cache`` to read and detect
everything fresh.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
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
    import functools
    from newspaper_ocr import Pipeline
    # --pipeline-kw: extra Pipeline options to measure (e.g. an opt-in check).
    Pipeline = functools.partial(Pipeline, **json.loads(args.pipeline_kw or "{}"))
    if getattr(args, "recognizer_kw", None) and config not in VLLM_CONFIGS:
        raise SystemExit("--recognizer-kw / RECOGNIZER_KW only applies to "
                         + " and ".join(VLLM_CONFIGS))

    if config == "doclayout-tess":
        return Pipeline(detector="doclayout_yolo", recognizer="tesseract", output="text")
    if config == "doclayout-glm-mlx":
        from newspaper_ocr.recognizers.glm_ocr import GlmOcrRecognizer
        rec = GlmOcrRecognizer(mode="api", api_url=args.server
                               or "http://localhost:8080/v1/chat/completions")
        return Pipeline(detector="doclayout_yolo", recognizer=rec, output="text")
    if config == "doclayout-glm-vllm":
        # GLM-OCR behind `vllm serve`; --server is the API root (…/v1).
        rec = _vllm_recognizer(args, model="zai-org/GLM-OCR", prompt="Text Recognition:",
                               max_tokens=4096, sampling={"temperature": 0})
        return Pipeline(detector="doclayout_yolo", recognizer=rec, output="text")
    if config == "doclayout-chandra-vllm":
        # Chandra OCR 2 reading DocLayout's regions, behind `vllm serve`, with the
        # request chandra-ocr's own client makes: its plain "ocr" prompt, greedy
        # with top_p 0.1. Its HTML goes through the pipeline's markup="plain".
        rec = _vllm_recognizer(args, model="chandra", prompt=CHANDRA_OCR_PROMPT,
                               max_tokens=8192, sampling={"temperature": 0, "top_p": 0.1},
                               cls=_chandra_recognizer_cls())
        return Pipeline(detector="doclayout_yolo", recognizer=rec, output="text")
    if config == "mineru-dl":
        return Pipeline(detector="mineru-vllm", hole_fill_detector="doclayout_yolo",
                        recognizer="mineru-vllm", output="text")
    raise SystemExit(f"unknown config {config!r}; one of {', '.join(CONFIGS)}")


CONFIGS = ("doclayout-tess", "doclayout-glm-mlx", "doclayout-glm-vllm", "doclayout-chandra-vllm",
           "mineru-dl")
#: Configs reading through OpenAiCompatRecognizer against a local `vllm serve`.
VLLM_CONFIGS = ("doclayout-glm-vllm", "doclayout-chandra-vllm")


def _vllm_recognizer(args, *, model: str, prompt: str, max_tokens: int, sampling: dict,
                     cls=None):
    """OpenAiCompatRecognizer (or *cls*) for a local `vllm serve` (--server,
    --served-name), with --recognizer-kw / RECOGNIZER_KW applied."""
    from newspaper_ocr.recognizers.openai_compat import OpenAiCompatRecognizer
    cls = cls or OpenAiCompatRecognizer
    kw = dict(base_url=args.server or "http://127.0.0.1:8000/v1",
              model=args.served_name or model, api_key="none",
              prompt=prompt, max_tokens=max_tokens,
              extra_body=dict(sampling), concurrency=args.concurrency)
    user = json.loads(args.recognizer_kw or "{}")
    # The harness talks to a local `vllm serve` (--server); options that carry
    # credentials or endpoints would end up in _run.json, the cache key and
    # the job's command line, so they aren't accepted here.
    barred = sorted(set(user) & {"api_key", "api_key_env", "extra_headers",
                                 "base_url", "model"})
    if barred:
        raise SystemExit(f"--recognizer-kw can't set {', '.join(barred)}; "
                         "use --server / --served-name")
    # extra_body adds request fields (e.g. vLLM's repetition_detection)
    kw["extra_body"].update(user.pop("extra_body", {}))
    kw.update(user)
    return cls(**kw)


def chandra_scale(size: tuple[int, int], max_pixels: int = 3072 * 2048,
                  min_pixels: int = 1792 * 28, grid: int = 28) -> tuple[int, int]:
    """The size chandra-ocr's client resizes an image to before sending it.

    A port of ``scale_to_fit`` in chandra-ocr 0.3.0 (chandra/model/util.py,
    Apache-2.0): scale into [min_pixels, max_pixels], snap the width to the
    28 px grid, derive the height from it, then shave blocks until under the cap.
    """
    width, height = size
    if width <= 0 or height <= 0:
        return size
    ar = width / height
    pixels = width * height
    scale = 1.0
    if pixels > max_pixels:
        scale = (max_pixels / pixels) ** 0.5
    elif pixels < min_pixels:
        scale = (min_pixels / pixels) ** 0.5
    w = max(1, round(width * scale / grid))
    h = max(1, round(w * (height / width)))
    while w * h * grid * grid > max_pixels:
        if w == 1 and h == 1:
            break
        if w == 1:
            h -= 1
            continue
        if h == 1:
            w -= 1
            continue
        if abs((w - 1) / h - ar) < abs(w / (h - 1) - ar):
            w -= 1
        else:
            h -= 1
    return w * grid, h * grid


def _chandra_recognizer_cls():
    """OpenAiCompatRecognizer that resizes each crop as chandra-ocr's client does.

    The limits are plain attributes, so they're part of the read-cache key."""
    from PIL import Image
    from newspaper_ocr.recognizers.openai_compat import OpenAiCompatRecognizer

    class ChandraRegionRecognizer(OpenAiCompatRecognizer):
        scale_max_pixels = 3072 * 2048
        scale_min_pixels = 1792 * 28
        scale_grid = 28

        def __init__(self, **kw):
            super().__init__(**kw)
            # instance copies, so _settings() (vars(obj)) records them
            self.scale_max_pixels = type(self).scale_max_pixels
            self.scale_min_pixels = type(self).scale_min_pixels
            self.scale_grid = type(self).scale_grid

        def _recognize_api(self, image):
            size = chandra_scale(image.size, self.scale_max_pixels,
                                 self.scale_min_pixels, self.scale_grid)
            if size != image.size:
                image = image.resize(size, Image.Resampling.LANCZOS)
            return super()._recognize_api(image)

    return ChandraRegionRecognizer


# Chandra OCR 2's plain OCR prompt, verbatim from chandra-ocr 0.3.0
# (chandra/prompts.py: OCR_PROMPT = "OCR this image to HTML." + PROMPT_ENDING).
_CHANDRA_TAGS = ["math", "br", "i", "b", "u", "del", "sup", "sub", "table", "tr", "td", "p", "th",
                 "div", "pre", "h1", "h2", "h3", "h4", "h5", "ul", "ol", "li", "input", "a", "span",
                 "img", "hr", "tbody", "small", "caption", "strong", "thead", "big", "code", "chem"]
_CHANDRA_ATTRS = ["class", "colspan", "rowspan", "display", "checked", "type", "border", "value",
                  "style", "href", "alt", "align", "data-bbox", "data-label"]
CHANDRA_OCR_PROMPT = f"""OCR this image to HTML.

Only use these tags {_CHANDRA_TAGS}, and these attributes {_CHANDRA_ATTRS}.

Guidelines:
* Inline math: Surround math with <math>...</math> tags. Math expressions should be rendered in KaTeX-compatible LaTeX. Use display for block math.
* Tables: Use colspan and rowspan attributes to match table structure.
* Formatting: Maintain consistent formatting with the image, including spacing, indentation, subscripts/superscripts, and special characters.
* Images: Include a description of any images in the alt attribute of an <img> tag. Do not fill out the src property. Describe in detail inside the div tag. Also convert charts to high fidelity data, and convert diagrams to mermaid.
* Forms: Mark checkboxes and radio buttons properly.
* Text: join lines together properly into paragraphs using <p>...</p> tags.  Use <br> tags for line breaks within paragraphs, but only when absolutely necessary to maintain meaning.
* Chemistry: Use <chem>...</chem> tags for chemical formulas with reactive SMILES.
* Lists: Preserve indents and proper list markers.
* Use the simplest possible HTML structure that accurately represents the content of the block.
* Make sure the text is accurate and easy for a human to read and interpret.  Reading order should be correct and natural."""


# --- read cache --------------------------------------------------------------

#: Statuses worth caching; a timeout or error may not recur, so it's re-read.
_CACHEABLE = {"ok", "repetition"}


def _settings(obj) -> dict:
    """The recognizer's plain settings (model, prompt, server, limits, ...)."""
    out = {}
    for k, v in sorted(vars(obj).items()):
        if k.startswith("_") and k not in ("_token_param",):
            continue
        if isinstance(v, (str, int, float, bool, type(None))):
            out[k] = v
        elif isinstance(v, (list, tuple, dict)):
            try:
                out[k] = json.loads(json.dumps(v))
            except (TypeError, ValueError):
                pass
    for k in ("usage_totals", "last_usage"):   # running counters, not settings
        out.pop(k, None)
    # Where the server listens isn't what it reads with: Longleaf jobs pick a
    # port per job, and the served model name stays in the key.
    for k in ("base_url", "endpoint", "api_url", "api_key"):
        out.pop(k, None)
    # Headers can carry credentials (Authorization): keyed by a hash only.
    if out.get("extra_headers"):
        out["extra_headers"] = "sha256:" + hashlib.sha256(
            json.dumps(out["extra_headers"], sort_keys=True).encode()).hexdigest()[:12]
    return out


def fingerprint(recognizer) -> dict:
    """What a cached read depends on besides the crop: the recognizer's class,
    settings, and the source of the recognizer package and the shared text
    post-processing (plus Tesseract's version for the Tesseract recognizers).

    Settings the recognizer doesn't keep as plain attributes (MinerU's model,
    held inside its client) come from defaults in the hashed source, so they
    change the key when that source changes; a config that passes a different
    model explicitly must use a different config name."""
    import newspaper_ocr
    root = Path(newspaper_ocr.__file__).resolve().parent
    h = hashlib.sha1()
    files = sorted((root / "recognizers").glob("*.py")) + [
        root / name for name in ("_mineru.py", "repetition.py", "markup.py", "errors.py")]
    for f in files:
        if f.exists():
            h.update(f.name.encode() + f.read_bytes())
    fp = dict(cls=f"{type(recognizer).__module__}.{type(recognizer).__qualname__}",
              settings=_settings(recognizer), source=h.hexdigest()[:16])
    if "tess" in fp["cls"].lower():
        try:
            fp["tesseract"] = subprocess.run(["tesseract", "--version"], capture_output=True,
                                             text=True).stdout.split("\n")[0]
        except OSError:
            pass
    return fp


def install_cache(recognizer, path: Path, namespace: str) -> dict:
    """Patch *recognizer*'s read methods (on the instance) to go through a cache.

    The class is left alone, so the pipeline's isinstance checks still hold.
    Returns the fingerprint plus hit/miss counters (updated in place).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, check_same_thread=False)
    db.execute("CREATE TABLE IF NOT EXISTS reads (k TEXT PRIMARY KEY, v TEXT)")
    lock = threading.Lock()
    fp = fingerprint(recognizer)
    stats = {"hit": 0, "miss": 0, "fingerprint": fp}
    ns = namespace + "|" + json.dumps(fp, sort_keys=True)
    # Regions a cached call is already reading. When one entry point reads
    # through the other (OpenAiCompatRecognizer's batch calls recognize();
    # MineruRecognizer's recognize calls its batch), the inner call passes
    # through instead of counting and storing the read a second time.
    in_flight: set[int] = set()

    def key(region):
        im = region.image
        h = hashlib.sha1(f"{ns}|{im.mode}|{im.size}|{region.label}".encode())
        h.update(im.tobytes())
        return h.hexdigest()

    def get(region):
        if region.image is None:
            return None
        k = key(region)
        with lock:
            row = db.execute("SELECT v FROM reads WHERE k=?", (k,)).fetchone()
            stats["hit" if row else "miss"] += 1
        if row is None:
            return None
        v = json.loads(row[0])
        region.text, region.status = v["text"], v["status"]
        region.text_primary = v.get("text_primary", "")
        return region

    def put(region):
        if region.image is None or region.status not in _CACHEABLE:
            return
        v = {"text": region.text, "status": region.status,
             "text_primary": region.text_primary}
        k = key(region)
        with lock:
            db.execute("INSERT OR REPLACE INTO reads VALUES (?, ?)", (k, json.dumps(v)))
            db.commit()

    def wrap_one(fn):
        def cached(region):
            with lock:
                inner = id(region) in in_flight
            if inner:
                return fn(region)
            if get(region) is not None:
                return region
            with lock:
                in_flight.add(id(region))
            try:
                out = fn(region)
            finally:
                with lock:
                    in_flight.discard(id(region))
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
            with lock:
                inner = all(id(r) in in_flight for r in regions)
            if inner:
                return batch(page_image, regions)
            todo = [r for r in regions if get(r) is None]
            if todo:
                with lock:
                    in_flight.update(id(r) for r in todo)
                try:
                    for r in batch(page_image, todo):
                        put(r)
                finally:
                    with lock:
                        in_flight.difference_update(id(r) for r in todo)
            return regions
        recognizer.recognize_regions = cached_batch
    return stats


def install_layout_cache(detector, path: Path, namespace: str) -> dict | None:
    """Cache MinerU's own page layouts, the way reads are cached.

    MinerU's layout model runs on vLLM and isn't deterministic: on some pages
    it lands in one of two layouts from run to run, which moved the overall
    score by about 0.005 with no code change.  With the layout cached, a
    branch run reuses main's MinerU layout unless the MinerU detector code
    changed.  Only MinerU's own detector is cached, not the DocLayout hole
    fill wrapped around it, so changes there still take effect.  Returns the
    hit/miss counters, or None when the pipeline has no MinerU detector.
    """
    import inspect
    import newspaper_ocr
    from newspaper_ocr.detectors.mineru import MineruDetector
    from newspaper_ocr.layout_processor import insert_in_order
    from newspaper_ocr.models import BBox, PageLayout, Region
    target = getattr(detector, "primary", detector)
    if not isinstance(target, MineruDetector):
        return None
    root = Path(newspaper_ocr.__file__).resolve().parent
    h = hashlib.sha1(type(target).__qualname__.encode())
    for f in (root / "detectors" / "mineru.py", root / "_mineru.py"):
        h.update(f.read_bytes())
    # MinerU's tile join calls insert_in_order; hash that function alone, so a
    # branch changing other layout processing still reuses main's layouts.
    h.update(inspect.getsource(insert_in_order).encode())
    ns = f"{namespace}|layout|{h.hexdigest()[:16]}|{json.dumps(_settings(target), sort_keys=True)}"
    db = sqlite3.connect(path, check_same_thread=False)
    db.execute("CREATE TABLE IF NOT EXISTS layouts (k TEXT PRIMARY KEY, v TEXT)")
    stats = {"hit": 0, "miss": 0}
    detect = target.detect
    lock = threading.Lock()

    def load(v, image):
        regions = [Region(bbox=BBox(*r["bbox"]), image=image.crop(tuple(r["bbox"])),
                          label=r["label"], confidence=r["confidence"],
                          source=r.get("source", ""))
                   for r in v["regions"]]
        target.last_tiles = v.get("last_tiles", 1)
        return PageLayout(image=image, regions=regions, width=v["width"],
                          height=v["height"], lines_detected=v["lines_detected"],
                          ordered=v["ordered"])

    def cached(image):
        k = hashlib.sha1(f"{ns}|{image.mode}|{image.size}".encode() + image.tobytes()).hexdigest()
        with lock:
            row = db.execute("SELECT v FROM layouts WHERE k=?", (k,)).fetchone()
        if row:
            stats["hit"] += 1
            return load(json.loads(row[0]), image)
        stats["miss"] += 1
        layout = detect(image)
        v = dict(width=layout.width, height=layout.height, ordered=layout.ordered,
                 lines_detected=layout.lines_detected,
                 last_tiles=getattr(target, "last_tiles", 1),
                 regions=[dict(bbox=list(r.bbox.to_tuple()), label=r.label,
                               confidence=r.confidence, source=r.source)
                          for r in layout.regions])
        # First writer wins: if a concurrent job stored a layout for this page
        # meanwhile, use that one, so every run converges on the same layout.
        with lock:
            db.execute("INSERT OR IGNORE INTO layouts VALUES (?, ?)", (k, json.dumps(v)))
            db.commit()
            stored = db.execute("SELECT v FROM layouts WHERE k=?", (k,)).fetchone()[0]
        return layout if stored == json.dumps(v) else load(json.loads(stored), image)

    target.detect = cached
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


SECRET_KW = ("api_key", "extra_headers")


def public_kw(text: str | None) -> dict | None:
    """--recognizer-kw with credentials (api_key, extra_headers) replaced by a
    short hash, for _run.json and the cache namespace."""
    if not text:
        return None
    kw = json.loads(text)
    for k in SECRET_KW:
        if k in kw:
            kw[k] = "sha256:" + hashlib.sha256(
                json.dumps(kw[k], sort_keys=True).encode()).hexdigest()[:12]
    return kw


def cache_namespace(args) -> str:
    """The read cache's namespace: the config, plus anything that changes
    reads without changing the crop or the recognizer's code: the server's
    speculative tokens (``SPEC_N`` in longleaf.sbatch) and --recognizer-kw."""
    ns = args.config
    spec = os.environ.get("SPEC_N")
    if spec and spec != "1":
        ns += f"|spec{spec}"
    if args.recognizer_kw:
        ns += "|" + json.dumps(public_kw(args.recognizer_kw), sort_keys=True)
    return ns


def cmd_run(args):
    pipe = build_pipeline(args.config, args)
    stats = layout_stats = None
    if not args.no_cache:
        stats = install_cache(pipe.recognizer, Path(args.cache), cache_namespace(args))
        layout_stats = install_layout_cache(pipe.detector, Path(args.cache), args.config)
    out = Path(args.out or HERE / "runs" / args.config / args.label)
    old = [f for f in out.glob("*") if f.suffix in (".txt", ".json")] if out.exists() else []
    if old and not args.force:
        raise SystemExit(f"{out} already has a run; pick a new --label or pass --force")
    for f in old:
        f.unlink()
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
                pages=sorted(seconds), limit=args.limit, seconds=seconds, cache=stats,
                layout_cache=layout_stats, pipeline_kw=args.pipeline_kw,
                recognizer_kw=public_kw(args.recognizer_kw), spec_n=os.environ.get("SPEC_N"))
    (out / "_run.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}  rev={meta['rev']}  cache={stats}")


# --- score -------------------------------------------------------------------

def _load_newsbench_score(root: Path):
    spec = importlib.util.spec_from_file_location("nb_score", root / "score.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _uncovered_runs(tokens: list[str], other: Counter, n: int = 2) -> int:
    """Tokens in runs of >= SPAN that no n-gram of *other* passes through.

    *other* is a multiset: each of its n-grams covers one occurrence, so a
    passage the gold has twice and the output once leaves one copy uncovered.
    """
    covered = [False] * len(tokens)
    left = Counter(other)
    for i in range(len(tokens) - n + 1):
        gram = tuple(tokens[i:i + n])
        if left[gram] > 0:
            left[gram] -= 1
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
    g2, h2 = Counter(_ngrams(g, 2)), Counter(_ngrams(h, 2))
    gd, hd = Counter(_ngrams(g, DUP_N)), Counter(_ngrams(h, DUP_N))
    return dict(cer=nb.cer(ref, hyp), bow=nb.bow_f1(ref, hyp),
                gold=len(g), hyp=len(h),
                miss=_uncovered_runs(g, h2), extra=_uncovered_runs(h, g2),
                dup=sum(c - max(gd[k], 1) for k, c in hd.items() if c > max(gd[k], 1)),
                hyp_ngrams=sum(hd.values()))


def expected_pages(nb) -> set[str]:
    excludes = nb.load_excludes()
    return {r.stem for r in nb.REF.glob("*.txt") if r.stem not in excludes}


def summarize(nb, run: Path) -> dict:
    meta_file = run / "_run.json"
    if not meta_file.exists():   # written last, so a crashed run has none
        raise SystemExit(f"{run}: no _run.json; the run didn't finish")
    listed = json.loads(meta_file.read_text()).get("pages")
    pages, statuses, regions = {}, Counter(), 0
    for ref in sorted(nb.REF.glob("*.txt")):
        hyp = run / ref.name
        if ref.stem not in expected_pages(nb) or not hyp.exists():
            continue
        if listed is not None and ref.stem not in listed:
            continue   # left over from an earlier run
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
    want = expected_pages(nb)
    for s in runs:
        got = set(s["pages"])
        if got != set(base["pages"]) or (got != want and not args.allow_partial):
            missing = sorted(want - got)
            raise SystemExit(f"{s['run']}: scored {len(got)} of {len(want)} pages "
                             f"(missing {missing[:5]}{'...' if len(missing) > 5 else ''}); "
                             "runs must cover the same pages (--allow-partial to skip "
                             "the all-pages check)")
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
    r.add_argument("--force", action="store_true", help="overwrite an existing run")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--server", help="recognizer endpoint (glm configs)")
    r.add_argument("--served-name", help="model name the server exposes")
    r.add_argument("--concurrency", type=int, default=8)
    r.add_argument("--recognizer-kw", default=os.environ.get("RECOGNIZER_KW"), help='extra OpenAiCompatRecognizer options for doclayout-glm-vllm and doclayout-chandra-vllm as '
                   'JSON, e.g. \'{"max_retries": 0}\'; "extra_body" merges into the request fields')
    r.add_argument("--pipeline-kw", help='extra Pipeline options as JSON, e.g. \'{"short_read_check": true}\'')
    s = sub.add_parser("score", help="compare runs (first = baseline)")
    s.add_argument("runs", nargs="+")
    s.add_argument("--newsbench", required=True)
    s.add_argument("--base", help="baseline run (default: the first run)")
    s.add_argument("--page-threshold", type=float, default=0.005)
    s.add_argument("--allow-partial", action="store_true",
                   help="allow runs that don't cover every page (all must match)")
    s.add_argument("--json", help="also write the summaries here")
    args = ap.parse_args()
    {"run": cmd_run, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
