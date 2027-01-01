"""Read doubtful regions again with a second model, and keep only the words both models read.

GLM-OCR reads through damage: where a scan is torn, blotted or too faint, it can write fluent text that isn't
printed.  Another model invents other text there, so a word both read in the same place is very probably on the page.
This is a pass over finished pages, after a ``run`` that asked GLM-OCR how sure it was (the profile's ``unsure``):

    newspaper-ocr run ... --unsure 1.0
    newspaper-ocr reread SITE --images SCANS --server http://localhost:8001/v1

It runs when GLM-OCR's server is done, so the two models never share a GPU.  Each region flagged ``unsure`` is cut from
its page as the first reader saw it and read once more, and GLM-OCR's words that the second model doesn't have go from
the page's three files, unless the word detector read them too.  The second model never adds a word: its own reading is
only kept beside the region.

The second model is LightOnOCR-3 (Apache 2.0) unless told otherwise.  On 279 transcribed boxes, read again where doubt
was over 1.0, words that fit nothing printed fell from 24,540 to 3,592, and the plain words read from 85.6% to 84.9%.
On an L40S that adds 1.5 s to an ordinary page read in 3.1 s.

A region read again has ``second_read``: the model, how many of its words stayed, and the second model's text.  The text as
it was is ``raw_text``, as for every fix, and a region that kept nothing has the status ``unconfirmed``.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from newspaper_ocr.markup import to_plain
from newspaper_ocr.recognizers.server import MAX_TOKENS, ServerReader
from newspaper_ocr.repetition import strip_html, tail_loop
from newspaper_ocr.verdict import norm_word

MODEL_ID = "lightonai/LightOnOCR-3-4B"
#: How alike two words must be to count as the same reading: 1 less their edit distance over the longer one's length.
ALIKE = 0.6
#: The file beside a page that holds its new files while they are swapped in.
PENDING = ".reread-pending"

_PARTS = re.compile(r"[^\W_]+")
_LONG_S = re.compile(r"f(?=\w)")
_INSIDE = re.compile(r"['\u2019]")
#: What LightOnOCR writes for a picture, or for print it takes for one: a Markdown image, or a figure block, prose about
#: the picture that quotes the print it can read.
_PICTURE = re.compile(r"[!]\[[^\]]*\]\([^)]*\)")
_FIGURE = re.compile(r"<figure\b[^>]*>(.*?)(?:</figure>|\Z)", re.DOTALL | re.IGNORECASE)
_QUOTED = re.compile(r'"([^"]+)"|\u201c([^\u201d]+)\u201d')


class SecondReader(ServerReader):
    """The second model on its server.  A band that runs away is cut where it starts to and not read again: what matters
    here is which of GLM-OCR's words it has."""

    def __init__(self, url: str = "http://localhost:8001/v1", model: str = "second-reader", prompt: str = "", **kw):
        super().__init__(url, model, prompt, **kw)

    def read(self, jpeg, scale=None, stop=True):
        """One crop read; an answer cut off at the length limit is one only if it ends in a loop, and else left out (a
        list with the same words in every line isn't a loop).  So is a loop inside markup, which can't be cut off."""
        cap = self.max_tokens_for(jpeg, scale)
        for limit in dict.fromkeys((cap, MAX_TOKENS)):
            text, finish = self._request(jpeg, limit, stop)
            loops = tail_loop(self.clean(text)), tail_loop(strip_html(self.clean(text)))
            if loops[0] or finish != "length" and not loops[1]:
                return text, finish
        return "", "length"

    def _reread_band(self, crop, span, scale, stopped=False):
        return None

    def _post(self, body):
        reply = super()._post(body)
        if reply["choices"][0]["message"]["content"] is None:      # no answer: not the same as nothing to read
            raise ValueError("the reply has no content")
        return reply


def vllm_command(model_id: str = MODEL_ID, port: int = 8001) -> str:
    """The ``vllm serve`` command of the second model."""
    return (f"vllm serve {model_id} --served-model-name second-reader --port {port} --gpu-memory-utilization 0.85 "
            f"--max-model-len 16384 --max-num-seqs 128 --limit-mm-per-prompt '{{\"image\": 1}}'")


def _distance(a: str, b: str) -> int:
    """Edit distance."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        before, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            before, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, before + (x != y))
    return row[-1]


def _parts(words: list[str]) -> list[tuple[int, str]]:
    """The letters and figures of *words*, each run of them with its word's place: ``12:30`` gives ``12`` and ``30``."""
    return [(i, p) for i, w in enumerate(words) for p in _PARTS.findall(_INSIDE.sub("", w.lower()))]


def _joined(a: list[str], b: list[str]) -> dict[int, list[tuple[int, int, float]]]:
    """Where up to five of the words *b* are one of the words *a* ("New York" and "Newyork", "J. P." and "JP"): {index in
    *a* + 1: [(index in *b* after them, how many, how far from it)]}.  Two or three may differ a little, but by less than
    the shortest of them, or that one could be missing altogether."""
    exact: dict[str, list[tuple[int, int]]] = {}
    runs: dict[str, dict[str, list[tuple[int, int, int]]]] = {}          # by how they start, and by how they end
    known = set(a)
    for n in range(2, 6):
        for j in range(n, len(b) + 1):
            w = "".join(b[j - n:j])
            if w in known:
                exact.setdefault(w, []).append((j, n))
            elif n < 4 and len(w) >= 4 and w.isalpha():
                for key in {w[:2], "-" + w[-2:]}:
                    runs.setdefault(key, {}).setdefault(w, []).append((j, n, min(map(len, b[j - n:j]))))
    near: dict[str, list[tuple[int, int, float]]] = {}
    for x in known:
        found = [(j, n, 0.0) for j, n in exact.get(x, ())]
        for w, places in {**runs.get(x[:2], {}), **runs.get("-" + x[-2:], {})}.items() if x.isalpha() else ():
            k = max(len(x), len(w))
            if 4 * abs(len(x) - len(w)) <= k and 4 * (d := _distance(x, w)) <= k:
                found += [(j, n, d / k) for j, n, short in places if d < short]
        if found:
            near[x] = found
    return {i: near[x] for i, x in enumerate(a, 1) if x in near}


def agree(a: list[str], b: list[str]) -> list[bool]:
    """For each word of the reading *a*, whether *b* has it (or nearly: :data:`ALIKE`) in the same place.  The two are
    lined up whole, at the least cost: 1 for a word only one has, their distance for two that are at least half alike.
    Where words are divided doesn't count: one of either can be several of the other (:func:`_joined`)."""
    import numpy as np
    n, m = len(a), len(b)
    if not n or not m:
        return [False] * n
    va, ia = np.unique(np.array(a, object).astype(str), return_inverse=True)
    vb, ib = np.unique(np.array(b, object).astype(str), return_inverse=True)
    far = np.full((len(va), len(vb)), 1.7, np.float32)
    for i, x in enumerate(map(str, va)):
        for j, y in enumerate(map(str, vb)):
            k = max(len(x), len(y))
            if x == y:
                far[i, j] = 0
            elif 2 * abs(len(x) - len(y)) <= k and 2 * len(set(x) & set(y)) >= min(len(set(x)), len(set(y))):
                if 2 * (d := _distance(x, y)) <= k:
                    far[i, j] = d / k
    split = _joined(a, b)                                  # a word of a in parts in b
    whole: dict[int, list[tuple[int, int, float]]] = {}    # and one of b in parts in a
    for j, places in _joined(b, a).items():
        for i, k, d in places:
            whole.setdefault(i, []).append((j, k, d))
    cost = np.zeros((n + 1, m + 1), np.float32)
    steps = np.arange(m + 1, dtype=np.float32)
    cost[0] = steps
    for i in range(1, n + 1):
        row = cost[i - 1] + 1
        row[1:] = np.minimum(row[1:], cost[i - 1, :-1] + far[ia[i - 1], ib])
        for j, k, d in split.get(i, ()):
            row[j] = min(row[j], cost[i - 1, j - k] + d)
        for j, k, d in whole.get(i, ()):
            row[j] = min(row[j], cost[i - k, j - 1] + d)
        cost[i] = np.minimum.accumulate(row - steps) + steps         # words only *b* has
    out, i, j = [False] * n, n, m
    while i and j:
        d = far[ia[i - 1], ib[j - 1]]
        if abs(cost[i, j] - cost[i - 1, j - 1] - d) < 1e-3:
            i, j = i - 1, j - 1
            out[i] = bool(d <= 1 - ALIKE + 1e-6)
        elif step := next(((1, k) for to, k, d in split.get(i, ()) if to == j
                           and abs(cost[i, j] - cost[i - 1, j - k] - d) < 1e-3), None) or \
                next(((k, 1) for to, k, d in whole.get(i, ()) if to == j
                      and abs(cost[i, j] - cost[i - k, j - 1] - d) < 1e-3), None):
            i, j = i - step[0], j - step[1]
            out[i:i + step[0]] = [True] * step[0]
        elif abs(cost[i, j] - cost[i - 1, j] - 1) < 1e-3:
            i -= 1
        else:
            j -= 1
    return out


def unread(words: list[str], other: list[str]) -> set[int]:
    """Which of *words* the reading *other* doesn't have (:func:`agree`).  A word with marks inside stays if
    half its parts do, and a mark standing alone if the word before or after it does."""
    mine = _parts(words)
    got = {}
    for (i, _), ok in zip(mine, agree([p for _, p in mine], [p for _, p in _parts(other)])):
        got.setdefault(i, []).append(ok)
    keep = {i for i, oks in got.items() if 2 * sum(oks) >= len(oks)}
    keep |= {i for i in range(len(words)) if i not in got and (i - 1 in keep or i + 1 in keep)}
    return set(range(len(words))) - keep


def usable(text: str) -> list[str]:
    """A second reading's words, fit to compare with: of a picture described only what it quotes, and no markup."""
    text = _FIGURE.sub(lambda m: "\n" + "\n".join(a or b for a, b in _QUOTED.findall(m[1])) + "\n", text or "")
    return to_plain(_PICTURE.sub(" ", text)).split()


def _page_profile(doc: dict):
    """The profile a page was read with, as its JSON records it."""
    from dataclasses import fields
    from newspaper_ocr import profiles
    p = doc.get("pipeline") or {}
    for name in ("mask_owned", "mask_nested"):             # settings since removed
        if (p.get("settings") or {}).get(name):
            raise ValueError(f"pages read with {name} can't be read again: their crops can't be cut the same any more")
    known = {f.name for f in fields(profiles.Profile)} - {"name", "version", "layout_model"}
    return profiles.get(p.get("profile", "newsprint-2026"),
                        **{k: v for k, v in (p.get("settings") or {}).items() if k in known})


def region_crops(image, doc: dict, wanted: list[int], profile) -> dict[int, bytes]:
    """The crops of the regions *wanted* (JPEG), as the first reader saw them."""
    from newspaper_ocr.crops import crops
    from newspaper_ocr.models import BBox
    articles, last = [], object()
    for i, r in enumerate(doc["regions"]):
        if r.get("article") != last or last is None:
            articles.append([])
            last = r.get("article")
        articles[-1].append(SimpleNamespace(i=i, label=r.get("label") or "", bbox=BBox(*r["bbox"])))
    want = set(wanted)
    return {c.region.i: c.jpeg for c in crops(
        image, articles, pad=profile.pad, mask=profile.mask, mask_neighbours=profile.mask_neighbours,
        reach=profile.reach, only=lambda g: g.i in want)}


def to_read(doc: dict, unsure: float | None = None) -> list[int]:
    """The regions to read again: with text, flagged ``unsure`` (or over *unsure* in doubt), not read again before."""
    return [i for i, r in enumerate(doc.get("regions", []))
            if (r.get("text") or "").strip() and "second_read" not in r
            and ("unsure" in r.get("flags", []) if unsure is None else r.get("doubt", 0) > unsure)]


def _detected(region: dict, words: dict | None) -> set[int] | None:
    """Which words of *region*'s text the word detector read as well: those stay, whatever the second model has.  None
    if the page's words.json has other words."""
    from newspaper_ocr.fixes import _in_text, _word_tokens
    from newspaper_ocr.outputs import WC
    ws = [w for ln in (words or {}).get("lines", []) for w in ln]
    tokens = _word_tokens(ws)
    at = _in_text(tokens, [w[4] for w in ws], [norm_word(t) for t in region["text"].split()])
    return None if at is None else {x for (idx, _), span in zip(tokens, at) if any(ws[k][5] >= WC["anchor"] for k in idx) for x in span}


def reread_page(doc: dict, words: dict, alto: str, reads: dict, model: str) -> tuple[dict, dict, str, list]:
    """A page with its regions' second readings applied: *reads* gives region -> text (None: the read failed, and the
    region stays as it is, to be tried again)."""
    from newspaper_ocr.fixes import fix_page
    drop, placed, unlike = {}, {r["i"]: r for r in words["regions"]}, []
    for i, text in reads.items():
        if text is not None:
            r = doc["regions"][i]
            if (printed := _detected(r, placed.get(i))) is None:
                unlike.append(dict(region=i, kind="unconfirmed", skipped="words.json has other words"))
            else:
                mine, other = r["text"].split(), usable(text)
                drop[i] = unread(mine, other) - printed
                if "long_s" in r.get("fixes", []):         # put back in one reading, maybe still an f in the other
                    drop[i] &= unread(*([_LONG_S.sub("s", w.lower()) for w in ws] for ws in (mine, other)))
    n = {i: len(doc["regions"][i]["text"].split()) for i in drop}
    doc, words, alto, changes = fix_page(doc, words, alto, trim=False, unconfirmed=drop)
    changes = changes + unlike
    if any(c["kind"] == "page" for c in changes):
        return doc, words, alto, changes
    skipped = {c["region"] for c in changes if "skipped" in c}
    for i in drop:
        if i not in skipped:
            r = doc["regions"][i]
            r["second_read"] = dict(model=model, kept=len(r["text"].split()), of=n[i], text=reads[i])
    return doc, words, alto, changes


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_page(jp: Path, files: list) -> None:
    """Swap in a page's new *files* ([(path, text), ...]).  They are first written together in one file beside the page,
    so that a stop between two of them is made good by :func:`_finish` when the tree is read again."""
    from newspaper_ocr.fixes import _write_all
    pending = jp.with_suffix(PENDING)
    _write_all([(pending, json.dumps([[p.name, _hash(p.read_text(encoding="utf-8")), t] for p, t in files],
                                     ensure_ascii=False))])
    _write_all(files)
    pending.unlink()


def _finish(jp: Path) -> None:
    """Finish the swap a stopped run left halfway, unless one of the files was changed since."""
    from newspaper_ocr.fixes import _write_all
    pending = jp.with_suffix(PENDING)
    if pending.exists():
        files = [(jp.with_name(name), was, text) for name, was, text in json.loads(pending.read_text(encoding="utf-8"))]
        if any(_hash(p.read_text(encoding="utf-8")) not in (was, _hash(text)) for p, was, text in files):
            raise ValueError(f"{pending.name} is from a stopped run, and the page has changed since: compare them")
        _write_all([(p, text) for p, _, text in files])
        pending.unlink()


def reread_tree(site, images, reader, model: str = MODEL_ID, *, unsure: float | None = None, scale: int | None = None,
                shard=None, workers: int = 32, dry_run: bool = False, log_path=None) -> dict:
    """Read every doubtful region (:func:`to_read`) under *site* again with *reader* (a
    :class:`~.recognizers.server.CropReader`) and rewrite their pages.  *images* is the run's ``--input-root``.
    Returns counts; the log has each page's, with ``read_s``: seconds with its regions in hand."""
    from newspaper_ocr.batch import shard_inputs
    from newspaper_ocr.page_checks import parse_alto
    from newspaper_ocr.recognizers.server import RecentReads, ServerFailing
    from newspaper_ocr.runner import load_page
    from newspaper_ocr.verify import _alto, _same_words
    counts = dict(pages=0, pages_reread=0, regions=0, reread=0, failed=0, skipped=0, words=0, words_kept=0, blanked=0,
                  errors=0, unanswered=0)
    recent = RecentReads(reader.max_error_share)
    paths = shard_inputs([p for p in sorted(Path(site).rglob("*.json")) if not p.name.endswith(".words.json")], shard)
    ex = ThreadPoolExecutor(reader.concurrency)

    def one(jp: Path):
        if not dry_run:
            _finish(jp)
        doc = json.loads(jp.read_text(encoding="utf-8"))
        if "regions" not in doc:
            return None
        rec = dict(page=str(jp), regions=sum(bool((r.get("text") or "").strip()) for r in doc["regions"]))
        want = to_read(doc, unsure)
        if not want:
            return rec
        stem = jp.with_suffix("")
        wp = stem.with_name(stem.name + ".words.json")
        found = _alto(stem)
        if not wp.exists() or not found:
            return dict(rec, error="no words.json or newspaper-ocr pixel ALTO")
        (ap, alto), words = found, json.loads(wp.read_text(encoding="utf-8"))
        if differ := _same_words(doc, words, parse_alto(alto)):
            return dict(rec, error="; ".join(differ))
        placed = {r["i"]: r for r in words["regions"]}
        if all(_detected(doc["regions"][i], placed.get(i)) is None for i in want):      # don't read what can't be used
            return dict(rec, error="words.json has no word positions for these regions (a --no-words run?)")
        profile = _page_profile(doc)
        image = load_page(Path(images) / doc["page_path"], profile)
        if image.size != (doc["width"], doc["height"]):
            return dict(rec, error=f"the image is {image.size}, the page {doc['width'], doc['height']}")
        jpegs = region_crops(image, doc, want, profile)
        t = time.monotonic()
        k = scale or (doc["pipeline"].get("crop_scale", 1) if profile.scale == "auto" else profile.scale)
        got = reader.read_all([jpegs[i] for i in want], ex, [k] * len(want), max_error_share=1.0)
        rec["read_s"] = round(time.monotonic() - t, 2)
        bad = [r.failed or any(f.startswith("truncated") for f in r.flags) for r in got]       # cut off is no reading
        reads = {i: None if b else r.text for i, b, r in zip(want, bad, got)}
        doc, words, alto, changes = reread_page(doc, words, alto, reads, model)
        done = [doc["regions"][i] for i in want if "second_read" in doc["regions"][i]]
        rec.update(reread=len(done), failed=sum(bad), skipped=sum("skipped" in c for c in changes),
                   words=sum(r["second_read"]["of"] for r in done),
                   words_kept=sum(r["second_read"]["kept"] for r in done),
                   blanked=sum(r["status"] == "unconfirmed" for r in done), unanswered=sum(r.failed for r in got), _failed=[r.failed for r in got])
        if done and not dry_run:                           # words and ALTO first, the page JSON last
            _write_page(jp, [(wp, json.dumps(words, ensure_ascii=False, separators=(",", ":"))), (ap, alto),
                             (jp, json.dumps(doc, ensure_ascii=False))])
        return rec

    def safely(jp):
        try:
            return one(jp)
        except Exception as e:  # noqa: BLE001 - one bad page must not end the run
            return dict(page=str(jp), regions=0, error=f"{type(e).__name__}: {e}")

    t0 = time.monotonic()
    log = open(log_path, "a", encoding="utf-8") if log_path else None
    pages = ThreadPoolExecutor(workers)
    try:
        for a in range(0, len(paths), 50 * workers):       # so that a server that stops ends the run soon
            for rec in pages.map(safely, map(Path, paths[a:a + 50 * workers])):
                if rec is None:
                    continue
                counts["pages"] += 1
                counts["errors"] += "error" in rec
                counts["pages_reread"] += rec.get("reread", 0) > 0
                for k in ("regions", "reread", "failed", "skipped", "words", "words_kept", "blanked", "unanswered"):
                    counts[k] += rec.get(k, 0)
                for f in rec.pop("_failed", ()):
                    if recent.add(f):
                        raise ServerFailing(f"{recent.failed} of the last {len(recent)} regions' reads failed")
                if log:
                    log.write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        pages.shutdown(cancel_futures=True)
        ex.shutdown(cancel_futures=True)
        if log:
            log.close()
    counts["seconds"] = round(time.monotonic() - t0, 1)
    return counts
