"""The scheme's profile and batch runner (newspaper_ocr.profiles, .runner)."""
import base64
import io
import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from newspaper_ocr.models import BBox, PageLayout, Region
from newspaper_ocr import profiles as P
from newspaper_ocr import runner
from newspaper_ocr.recognizers.server import ServerReader
from newspaper_ocr.word_geometry import DetWord

BODY = "The council met last night and voted bonds for the new bridge"


class Det:
    """AS YOLO stand-in: a headline over an article box, plus a masthead."""

    def detect(self, image):
        regs = [Region(bbox=BBox(0, 0, 600, 20), image=None, label="masthead"),
                Region(bbox=BBox(20, 40, 580, 80), image=image.crop((20, 40, 580, 80)), label="headline", text="x"),
                Region(bbox=BBox(20, 90, 580, 300), image=image.crop((20, 90, 580, 300)), label="article", text="x")]
        for r in regs:
            r.confidence = 0.9
        return PageLayout(image=image, regions=regs, width=image.width, height=image.height)


class Server(ServerReader):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.sizes = []

    def _post(self, body):
        url = body["messages"][0]["content"][0]["image_url"]["url"]
        w, h = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).size
        self.sizes.append((w, h))
        text = "BRIDGE BONDS" if h < 100 * self.scale else BODY
        return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}


class Words:
    def __call__(self, image, regions=None, outside=False):
        out, x = [], 30
        for t in BODY.split():
            out.append(DetWord(x, 100, x + 40, 115, 0.9, t))
            x += 45
        return out


def _r(label, x0, y0, x1, y1):
    return Region(bbox=BBox(x0, y0, x1, y1), image=None, label=label)


def _pages(tmp_path, n=3):
    d = tmp_path / "pages" / "sn1" / "1870"
    d.mkdir(parents=True)
    out = []
    for i in range(n):
        p = d / f"{i:04d}.png"
        im = Image.new("RGB", (600, 400), "white")
        ImageDraw.Draw(im).rectangle((30, 100, 300, 115), fill="black")
        im.save(p)
        out.append(p)
    return out


def test_profile():
    p = P.get("newsprint-2026")
    assert (p.scale, p.band, p.small, p.concurrency, p.mtp_tokens, p.max_num_seqs) == (1, 1000, 250, 384, 2, 512)
    assert p.settings()["changed"] == {}
    q = P.get("newsprint-2026", scale=2)
    assert q.settings()["changed"] == {"scale": 2} and "changed: scale=2" in q.alto_settings()
    assert "num_speculative_tokens\": 2" in p.vllm_command() and "--max-num-seqs 512" in p.vllm_command()
    assert p.pipeline()["profile"] == "newsprint-2026" and "doctr-crnn-chronam" in p.pipeline()["word_model"]
    with pytest.raises(ValueError):
        P.get("nope")
    with pytest.raises(ValueError):
        P.get("newsprint-2026", colour="red")


def test_run_writes_three_files_per_page(tmp_path):
    pages = _pages(tmp_path)
    out = tmp_path / "out"
    log = tmp_path / "log.jsonl"
    prof = P.get("newsprint-2026", concurrency=4)
    server = Server(concurrency=4)
    s = runner.run(pages, out, prof, input_root=tmp_path / "pages", log_path=log, workers=0, detector=Det(),
                   reader=server, words=Words(), pages_per_batch=2)
    assert s.counts == {"ok": 3} and s.regions == 6
    stem = out / "sn1" / "1870" / "0000"
    doc = json.loads(stem.with_suffix(".json").read_text())
    assert [(r["label"], r["text"], r["article"]) for r in doc["regions"]] == [
        ("headline", "BRIDGE BONDS", "sn1/1870/0000/a0"), ("article", BODY, "sn1/1870/0000/a0")]
    assert doc["page_path"] == "sn1/1870/0000.png" and doc["pipeline"]["profile"] == "newsprint-2026"
    assert doc["pipeline"]["settings"]["changed"] == {"concurrency": 4}
    words = json.loads(stem.with_suffix(".words.json").read_text())
    assert words["regions"][1]["lines"][0][0][4] == "The"
    alto = stem.with_suffix(".alto.xml").read_text()
    assert "Profile newsprint-2026" in alto and "<fileName>0000.png</fileName>" in alto
    assert len(server.sizes) == 6 and (584, 64) in server.sizes      # 12 px of page around each box; no masthead
    recs = [json.loads(x) for x in log.read_text().splitlines()]
    assert [r["status"] for r in recs] == ["ok"] * 3 and recs[0]["articles"] == 1
    # rerun: nothing to do
    s = runner.run(pages, out, prof, input_root=tmp_path / "pages", skip_existing=True, workers=0, detector=Det(),
                   reader=server, words=None)
    assert s.counts == {"skipped": 3} and len(server.sizes) == 6


def test_scale_and_layout_errors(tmp_path):
    pages = _pages(tmp_path, 2)
    (pages[1]).write_bytes(b"not an image")
    server = Server(scale=2, concurrency=2)
    s = runner.run(pages, tmp_path / "out", P.get("newsprint-2026", scale=2), workers=0, detector=Det(),
                   reader=server, words=None)
    assert s.counts == {"ok": 1, "error": 1}
    assert (1168, 128) in server.sizes                                # enlarged twice


def test_server_failure_stops_the_run(tmp_path):
    from newspaper_ocr.recognizers.server import ServerFailing
    pages = _pages(tmp_path, 12)                                      # 24 regions: past the guard's first 20

    class Dead(Server):
        def _post(self, body):
            raise OSError("down")
    with pytest.raises(ServerFailing):
        runner.run(pages, tmp_path / "out", P.get("newsprint-2026"), workers=0, detector=Det(),
                   reader=Dead(concurrency=2), words=None)
    assert not list((tmp_path / "out").glob("*.json")) if (tmp_path / "out").exists() else True


def test_loc_duplicates(tmp_path):
    pages = _pages(tmp_path, 1)
    # LoC ALTO beside the image: the article box also reads the headline's line (overlapping kept boxes)

    class Overlap(Det):
        def detect(self, image):
            lay = super().detect(image)
            lay.regions[2] = Region(bbox=BBox(20, 40, 580, 300), image=image.crop((20, 40, 580, 300)), label="table",
                                    text="x", confidence=0.9)
            return lay
    words = "BRIDGE BONDS TODAY".split()
    strings = "".join(f'<String CONTENT="{w}" HPOS="{40 + 100 * i}" VPOS="50" WIDTH="90" HEIGHT="20"/>'
                      for i, w in enumerate(words))
    pages[0].with_suffix(".xml").write_text(f'<alto><Layout><Page WIDTH="600" HEIGHT="400"><PrintSpace><TextBlock>'
                                            f'<TextLine>{strings}</TextLine></TextBlock></PrintSpace></Page></Layout></alto>')

    class S(Server):
        def _post(self, body):
            url = body["messages"][0]["content"][0]["image_url"]["url"]
            h = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).height
            text = "BRIDGE BONDS TODAY" if h < 100 else "BRIDGE BONDS TODAY\nmore text below"
            return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
    out = tmp_path / "out"
    s = runner.run(pages, out, P.get("newsprint-2026"), workers=0, detector=Overlap(), reader=S(concurrency=2),
                   words=None)
    doc = json.loads((out / "0000.json").read_text())
    assert s.dup_tokens == 3 and doc["regions"][1]["text"].strip() == "more text below"
    assert doc["regions"][1]["raw_text"] == "BRIDGE BONDS TODAY\nmore text below"
    assert doc["regions"][1]["fixes"] == ["duplicates:n=3"] and "raw_text" not in doc["regions"][0]


def test_cli(tmp_path, monkeypatch):
    from click.testing import CliRunner
    from newspaper_ocr import cli
    res = CliRunner().invoke(cli.run_profile, ["--outdir", str(tmp_path), "--print-vllm-command", "--scale", "2"])
    assert res.exit_code == 0 and res.output.startswith("vllm serve zai-org/GLM-OCR")
    seen = {}

    def fake_run(pages, outdir, prof, server, **kw):
        seen.update(pages=pages, scale=prof.scale, server=server, **kw)
        return runner.Summary()
    monkeypatch.setattr(runner, "run", fake_run)
    pages = _pages(tmp_path, 2)
    res = CliRunner().invoke(cli.run_profile, [str(pages[0]), str(pages[1]), "--outdir", str(tmp_path / "o"), "--scale", "2",
                                          "--shard", "1/2", "--no-words", "--server", "http://gpu:9000/v1"])
    assert res.exit_code == 0, res.output
    assert seen["scale"] == 2 and seen["shard"] == (1, 2) and seen["words"] is None and seen["server"] == "http://gpu:9000/v1"
    assert CliRunner().invoke(cli.run_profile, ["--outdir", str(tmp_path)]).exit_code != 0     # no pages


def test_names_collisions_and_reduce(tmp_path):
    a, b = tmp_path / "x", tmp_path / "y"
    a.mkdir(), b.mkdir()
    for d in (a, b):
        im = Image.new("RGB", (600, 400), "white")
        im.save(d / "page.001.png")
    im.save(a / "page.002.png")
    prof = P.get("newsprint-2026")
    # same name in two folders without --input-root: refused before anything runs
    with pytest.raises(ValueError):
        runner.run([a / "page.001.png", b / "page.001.png"], tmp_path / "o", prof, workers=0, detector=Det(),
                   reader=Server(concurrency=2), words=None)
    # dotted names keep their stems apart
    assert runner.out_stem(a / "page.001.png", tmp_path, None) != runner.out_stem(a / "page.002.png", tmp_path, None)
    s = runner.run([a / "page.001.png", a / "page.002.png"], tmp_path / "o", prof, workers=0, detector=Det(),
                   reader=Server(concurrency=2), words=None, log_path=tmp_path / "new" / "log.jsonl")
    assert s.counts == {"ok": 2} and (tmp_path / "o" / "page.001.json").exists() and (tmp_path / "o" / "page.002.json").exists()
    assert (tmp_path / "new" / "log.jsonl").exists()                  # its folder made
    with pytest.raises(ValueError):                                   # detected duplicates need the word detector
        runner.run([a / "page.001.png"], tmp_path / "o", P.get("newsprint-2026", duplicates="detected"), workers=0,
                   detector=Det(), reader=Server(concurrency=2), words=None)
    # JPEG 2000 at the profile's reduce level
    Image.new("RGB", (800, 600), "white").save(tmp_path / "p.jp2", "JPEG2000")
    assert runner.load_page(tmp_path / "p.jp2", prof).size == (400, 300)
    assert runner.load_page(tmp_path / "p.jp2", prof.with_(jp2_reduce=0)).size == (800, 600)
    assert runner.load_page(a / "page.001.png", prof).size == (600, 400)


def test_rewrite_replaces_marker_last(tmp_path):
    pages = _pages(tmp_path, 1)
    out = tmp_path / "out"
    prof = P.get("newsprint-2026")
    runner.run(pages, out, prof, workers=0, detector=Det(), reader=Server(concurrency=2), words=None,
               image_source="hf://NealCaren/pages/")
    doc = json.loads((out / "0000.json").read_text())
    assert doc["image_source"] == "hf://NealCaren/pages/0000.png"

    class Boom(Server):
        def _post(self, body):
            return {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]}
    import newspaper_ocr.outputs as O
    orig = O.page_outputs
    try:
        def broken(*a, **k):
            out_ = orig(*a, **k)
            out_["alto"] = None                                       # writing the ALTO fails
            return out_
        O.page_outputs = broken
        s = runner.run(pages, out, prof, workers=0, detector=Det(), reader=Boom(concurrency=2), words=None)
    finally:
        O.page_outputs = orig
    assert s.counts == {"error": 1} and not (out / "0000.json").exists()   # the old marker is gone: not taken as done


def test_worker_window_keeps_order_and_bounds(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    pages = _pages(tmp_path, 9)
    live, peak = [0], [0]
    real = runner.prepare

    def counted(s, profile, detector=None):
        live[0] += 1
        peak[0] = max(peak[0], live[0])
        return real(s, profile, Det())
    monkeypatch.setattr(runner, "ProcessPoolExecutor", lambda n, mp_context=None, **kw: ThreadPoolExecutor(n))
    monkeypatch.setattr(runner, "prepare", counted)
    seen = []

    def on_page(rec):
        live[0] -= 1                                                  # a page leaves the buffer when it's written
        seen.append(rec["source"])
    s = runner.run(pages, tmp_path / "o", P.get("newsprint-2026"), workers=2, reader=Server(concurrency=2), words=None,
                   pages_in_flight=3, on_page=on_page)
    assert s.counts == {"ok": 9} and sorted(seen) == [str(p) for p in pages]
    assert peak[0] <= 8 + 3 + 1                                       # pages in layout ahead, plus those in flight


def test_name_clashes_across_shards_and_types(tmp_path):
    for n in ("page.png", "page.words.png"):
        Image.new("RGB", (60, 40), "white").save(tmp_path / n)
    with pytest.raises(ValueError):
        runner.run([tmp_path / "page.png", tmp_path / "page.words.png"], tmp_path / "o", P.get("newsprint-2026"),
                   workers=0, detector=Det(), reader=Server(concurrency=2), words=None)
    d = tmp_path / "d"
    d.mkdir()
    Image.new("RGB", (60, 40), "white").save(d / "page.png")
    with pytest.raises(ValueError):                                   # the clash is in another shard: still refused
        runner.run([tmp_path / "page.png", d / "page.png"], tmp_path / "o", P.get("newsprint-2026"), shard=(0, 2),
                   workers=0, detector=Det(), reader=Server(concurrency=2), words=None)


def test_auto_scale(tmp_path, monkeypatch):
    p = P.get("newsprint-2026", scale="auto", measure_per="page")    # two pages of one folder, measured apart
    assert p.scale_for([15, 15, 16]) == 2 and p.scale_for([19, 18, 20]) == 1 and p.scale_for([]) == 1
    assert P.get("newsprint-2026").scale_for([10]) == 1
    with pytest.raises(ValueError):
        P.get("newsprint-2026", scale="big")
    pages = _pages(tmp_path, 2)

    class Small(Words):                                               # 15-px words on page 0, 20-px on page 1
        def __call__(self, image, regions=None, outside=False):
            h = 15 if image.getpixel((5, 5))[0] > 128 else 20
            return [DetWord(30 + 45 * i, 100, 70 + 45 * i, 100 + h, 0.9, t) for i, t in enumerate(BODY.split())]
    im = Image.open(pages[1]).convert("RGB")
    ImageDraw.Draw(im).rectangle((0, 0, 10, 10), fill="black")
    im.save(pages[1])
    server = Server(concurrency=2)
    log = tmp_path / "log.jsonl"
    monkeypatch.setattr(runner, "_MEASURE", Small())                  # the layout's measurement
    with pytest.raises(ValueError):
        runner.run(pages, tmp_path / "o", p, workers=0, detector=Det(), reader=server, words=None)
    s = runner.run(pages, tmp_path / "o", p, workers=0, detector=Det(), reader=server, words=Small(), log_path=log)
    assert s.counts == {"ok": 2}
    scales = {json.loads(x)["source"]: json.loads(x)["scale"] for x in log.read_text().splitlines()}
    assert [scales[str(q)] for q in pages] == [2, 1]
    assert (1168, 128) in server.sizes and (584, 64) in server.sizes  # page 0's crops enlarged, page 1's not
    doc = json.loads((tmp_path / "o" / "0000.json").read_text())
    assert doc["pipeline"]["crop_scale"] == 2 and "auto (2x on this page)" in (tmp_path / "o" / "0000.alto.xml").read_text()
    assert json.loads((tmp_path / "o" / "0000.words.json").read_text())["regions"][1]["lines"]   # words reused


def test_auto_scale_median_and_errors(tmp_path, monkeypatch):
    p = P.get("newsprint-2026", scale="auto")
    assert p.scale_for([16, 17]) == 2                                  # the median, 16.5
    pages = _pages(tmp_path, 2)

    class Flaky(Words):
        n = 0

        def __call__(self, image, regions=None, outside=False):
            Flaky.n += 1
            if Flaky.n == 1:
                raise RuntimeError("detector failed")         # (out-of-memory errors are retried)
            return super().__call__(image, regions, outside)
    monkeypatch.setattr(runner, "_MEASURE", Flaky())                  # a failed measurement: height unknown, and the
    s = runner.run(pages, tmp_path / "o", p, workers=0, detector=Det(), reader=Server(concurrency=2), words=Words())
    assert s.counts == {"ok": 2}                                       # GPU side measures that page before reading
    doc = json.loads((tmp_path / "o" / "0001.json").read_text())
    s = runner.run(pages[:1], tmp_path / "o2", P.get("newsprint-2026"), workers=0, detector=Det(),
                   reader=Server(concurrency=2), words=None)
    assert "crop_scale" not in json.loads((tmp_path / "o2" / "0000.json").read_text())["pipeline"]
    assert doc["pipeline"]["crop_scale"] == 2                         # Words are 15 px tall


def test_streaming_no_barrier_and_unread_pages(tmp_path):
    import threading
    import time as _t
    pages = _pages(tmp_path, 6)
    slow = threading.Event()

    class Slow(Server):                                               # page 0's crops take long; the rest are quick
        def _post(self, body):
            url = body["messages"][0]["content"][0]["image_url"]["url"]
            im = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
            if im.getpixel((2, 2)) < 128:
                slow.wait(5)
            return super()._post(body)
    im = Image.open(pages[0]).convert("RGB")
    ImageDraw.Draw(im).rectangle((0, 30, 600, 400), fill=(60, 60, 60))   # dark crops mark page 0
    im.save(pages[0])
    seen = []

    def on_page(rec):
        seen.append(rec["source"])
        if len(seen) == 5:
            slow.set()                                                # the others finished while page 0 was out
    t0 = _t.monotonic()
    s = runner.run(pages, tmp_path / "o", P.get("newsprint-2026"), workers=0, detector=Det(),
                   reader=Slow(concurrency=8), words=None, pages_in_flight=6, on_page=on_page)
    assert s.counts == {"ok": 6} and seen[-1] == str(pages[0]) and _t.monotonic() - t0 < 4

    class Half(Server):                                               # page 1's reads all fail; the rest succeed
        def _post(self, body):
            url = body["messages"][0]["content"][0]["image_url"]["url"]
            if Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).getpixel((2, 2)) < 128:
                raise OSError("bad crop")
            return super()._post(body)
    s = runner.run(pages, tmp_path / "o2", P.get("newsprint-2026"), workers=0, detector=Det(),
                   reader=Half(concurrency=4), words=None)
    assert s.counts == {"ok": 5, "error": 1} and not (tmp_path / "o2" / "0000.json").exists()


def test_a_broken_callback_stops_the_run_instead_of_hanging(tmp_path):
    import time as _t
    pages = _pages(tmp_path, 4)

    def boom(rec):
        raise OSError("disk full")
    t0 = _t.monotonic()
    with pytest.raises(OSError):
        runner.run(pages, tmp_path / "o", P.get("newsprint-2026"), workers=0, detector=Det(),
                   reader=Server(concurrency=2), words=None, on_page=boom)
    assert _t.monotonic() - t0 < 10


def test_stage_times_and_finish_processes(tmp_path, monkeypatch):
    pages = _pages(tmp_path, 3)
    log = tmp_path / "log.jsonl"
    monkeypatch.setattr(runner, "_MEASURE", Words())
    runner.run(pages, tmp_path / "o", P.get("newsprint-2026", scale="auto"), workers=0, detector=Det(),
               reader=Server(concurrency=2), words=Words(), log_path=log)
    rec = json.loads(log.read_text().splitlines()[0])
    for k in ("layout_s", "read_wait_s", "read_s", "finish_wait_s", "finish_s"):   # (no detection before reading)
        assert rec[k] >= 0, k
    assert rec["requests_in_flight"] >= 0
    # placement and files in a (spawned) process: the same files
    log2 = tmp_path / "log2.jsonl"
    s = runner.run(pages, tmp_path / "o2", P.get("newsprint-2026"), workers=0, detector=Det(),
                   reader=Server(concurrency=2), words=Words(), log_path=log2, finish_workers=1)
    assert s.counts == {"ok": 3} and s.regions == 6
    runner.run(pages, tmp_path / "o3", P.get("newsprint-2026"), workers=0, detector=Det(), reader=Server(concurrency=2),
               words=Words())                                         # the same in threads
    a = json.loads((tmp_path / "o3" / "0000.words.json").read_text())
    b = json.loads((tmp_path / "o2" / "0000.words.json").read_text())
    assert a == b and "detect_s" not in json.loads(log2.read_text().splitlines()[0])


def test_doctr_processes(tmp_path, monkeypatch):
    pages = _pages(tmp_path, 4)
    log = tmp_path / "log.jsonl"
    # each docTR process gets its own copy of the word detector; pages finish whole there, the same files
    s = runner.run(pages, tmp_path / "o", P.get("newsprint-2026"), workers=0, detector=Det(),
                   reader=Server(concurrency=2), words=Words(), log_path=log, doctr_workers=2)
    assert s.counts == {"ok": 4} and s.regions == 8
    runner.run(pages, tmp_path / "t", P.get("newsprint-2026"), workers=0, detector=Det(), reader=Server(concurrency=2),
               words=Words())
    assert json.loads((tmp_path / "o" / "0000.words.json").read_text()) == \
        json.loads((tmp_path / "t" / "0000.words.json").read_text())
    rec = json.loads(log.read_text().splitlines()[0])
    assert rec["finish_s"] >= 0 and rec["finish_wait_s"] >= 0
    # with auto scale: measured at layout, then read; docTR processes place the words
    monkeypatch.setattr(runner, "_MEASURE", Words())
    s = runner.run(pages, tmp_path / "a", P.get("newsprint-2026", scale="auto"), workers=0, detector=Det(),
                   reader=Server(concurrency=2), words=Words(), doctr_workers=1, detect_workers=1)
    assert s.counts == {"ok": 4}
    assert json.loads((tmp_path / "a" / "0000.json").read_text())["pipeline"]["crop_scale"] == 2
    with pytest.raises(ValueError):
        runner.run(pages, tmp_path / "x", P.get("newsprint-2026"), workers=0, detector=Det(),
                   reader=Server(concurrency=2), words=Words(), doctr_workers=1, finish_workers=1)


def test_finishing_backlog_does_not_block_reading(tmp_path):
    import threading
    pages = _pages(tmp_path, 6)
    gate = threading.Event()
    read = []

    class SlowWords(Words):                                           # finishing is stuck until all 6 pages are read
        def __call__(self, image, regions=None, outside=False):
            if not gate.wait(10):                                     # reading stopped behind finishing: fail
                raise RuntimeError("finishing blocked reading")
            return super().__call__(image, regions, outside)

    class Counting(Server):
        def _post(self, body):
            out = super()._post(body)
            read.append(1)
            if len(read) == 12:                                       # 6 pages x 2 regions read
                gate.set()
            return out
    s = runner.run(pages, tmp_path / "o", P.get("newsprint-2026"), workers=0, detector=Det(),
                   reader=Counting(concurrency=4), words=SlowWords(), pages_in_flight=2, gpu_threads=1)
    assert s.counts == {"ok": 6} and gate.is_set()                    # reading went on past 2 pages in flight


def test_split_layout_then_gpu(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    pages = _pages(tmp_path, 5)
    root = tmp_path / "pages"
    shard = tmp_path / "crops" / "shard_0000.parquet"
    counts = runner.write_crops(pages, shard, P.get("newsprint-2026"), input_root=root, workers=0, detector=Det())
    assert counts == {"ok": 5} and shard.exists()
    assert runner.write_crops(pages, shard, P.get("newsprint-2026"), workers=0, detector=Det()) == {"skipped": 1}
    # the GPU half from the shard: the same files as all in one
    s = runner.run([], tmp_path / "split", P.get("newsprint-2026"), crops=[shard], input_root=root,
                   reader=Server(concurrency=2), words=Words())
    runner.run(pages, tmp_path / "one", P.get("newsprint-2026"), input_root=root, workers=0, detector=Det(),
               reader=Server(concurrency=2), words=Words())
    assert s.counts == {"ok": 5}
    for name in ("0000.json", "0003.words.json", "0004.alto.xml"):
        a, b = (tmp_path / "split" / "sn1" / "1870" / name), (tmp_path / "one" / "sn1" / "1870" / name)
        if name.endswith(".json") and not name.endswith("words.json"):
            da, db = json.loads(a.read_text()), json.loads(b.read_text())
            da.pop("processed_at"), db.pop("processed_at")
            assert da == db
        else:
            assert a.read_text() == b.read_text()
    # skip-existing over shard pages; images rebased on another root
    moved = tmp_path / "elsewhere"
    import shutil
    shutil.copytree(root, moved)
    shutil.rmtree(root)
    s = runner.run([], tmp_path / "split", P.get("newsprint-2026"), crops=[shard], input_root=moved,
                   reader=Server(concurrency=2), words=Words(), skip_existing=True)
    assert s.counts == {"skipped": 5}
    s = runner.run([], tmp_path / "split2", P.get("newsprint-2026"), crops=[shard], input_root=moved,
                   reader=Server(concurrency=2), words=Words())
    assert s.counts == {"ok": 5}
    # a shard laid out with other settings is refused
    with pytest.raises(ValueError):
        runner.run([], tmp_path / "x", P.get("newsprint-2026", mask=False), crops=[shard], input_root=moved,
                   reader=Server(concurrency=2), words=None)


def test_cli_split(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    from click.testing import CliRunner
    from newspaper_ocr import cli
    pages = _pages(tmp_path, 2)
    seen = {}
    monkeypatch.setattr(runner, "write_crops", lambda pages, dest, prof, **kw: seen.update(dest=dest, **kw) or {"ok": 2})
    res = CliRunner().invoke(cli.run_profile, [str(pages[0]), str(pages[1]), "--layout-only", "--crops-out",
                                          str(tmp_path / "c.parquet"), "--workers", "3"])
    assert res.exit_code == 0, res.output
    assert seen["workers"] == 3
    assert CliRunner().invoke(cli.run_profile, [str(pages[0]), "--layout-only"]).exit_code != 0       # no --crops-out
    assert CliRunner().invoke(cli.run_profile, [str(pages[0])]).exit_code != 0                         # no --outdir


def test_split_keeps_rel_paths_and_checks(tmp_path):
    pytest.importorskip("pyarrow")
    pages = _pages(tmp_path, 2)
    root = tmp_path / "pages"
    shard = tmp_path / "c.parquet"
    runner.write_crops(pages, shard, P.get("newsprint-2026"), input_root=root, workers=0, detector=Det())
    # no --input-root on the GPU side: the stored path below the layout's root names the files
    s = runner.run([], tmp_path / "o", P.get("newsprint-2026"), crops=[shard], reader=Server(concurrency=2), words=None)
    assert s.counts == {"ok": 2} and (tmp_path / "o" / "sn1" / "1870" / "0001.json").exists()
    assert json.loads((tmp_path / "o" / "sn1" / "1870" / "0001.json").read_text())["page_path"] == "sn1/1870/0001.png"
    # two shards naming the same page: refused even when this job takes only one of them
    shard2 = tmp_path / "c2.parquet"
    runner.write_crops(pages[:1], shard2, P.get("newsprint-2026"), input_root=root, workers=0, detector=Det())
    with pytest.raises(ValueError):
        runner.run([], tmp_path / "o2", P.get("newsprint-2026"), crops=[shard, shard2], shard=(0, 2),
                   reader=Server(concurrency=2), words=None)
    # a layout job where pages fail writes no shard
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(RuntimeError):
        runner.write_crops([bad], tmp_path / "b.parquet", P.get("newsprint-2026"), workers=0, detector=Det())
    assert not (tmp_path / "b.parquet").exists()


def _image_shard(tmp_path, n=3, name="src.parquet"):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    rows = []
    for i in range(n):
        im = Image.new("RGB", (600, 400), "white")
        ImageDraw.Draw(im).rectangle((30, 100, 300, 115), fill="black")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        rows.append({"key": f"k{i}", "image": {"bytes": buf.getvalue(), "path": f"muskogee-cimeter/1904/1904-05-0{i + 1}/page_01.jpg"}})
    t = pa.Table.from_pylist(rows, schema=pa.schema([("key", pa.string()), ("image", pa.struct(
        [("bytes", pa.binary()), ("path", pa.string())]))]))
    p = tmp_path / name
    pq.write_table(t, p)
    return p


def test_dangerous_press_parquet_pages(tmp_path):
    src = _image_shard(tmp_path)
    out = tmp_path / "site"
    log = tmp_path / "log.jsonl"
    s = runner.run([], out, P.get("newsprint-2026", scale=2, duplicates="off"), parquet=[src], workers=0, detector=Det(),
                   reader=Server(scale=2, concurrency=2), words=Words(), alto_suffix=".xml", log_path=log,
                   image_source="hf://NealCaren/newspaper-pages/")
    assert s.counts == {"ok": 3}
    stem = out / "muskogee-cimeter" / "1904" / "1904-05-01" / "page_01"
    doc = json.loads(stem.with_suffix(".json").read_text())
    assert doc["page_path"] == "muskogee-cimeter/1904/1904-05-01/page_01.jpg"
    assert doc["image_source"] == "hf://NealCaren/newspaper-pages/muskogee-cimeter/1904/1904-05-01/page_01.jpg"
    assert (stem.parent / "page_01.words.json").exists() and (stem.parent / "page_01.xml").exists()
    assert "<fileName>page_01.jpg</fileName>" in (stem.parent / "page_01.xml").read_text()
    assert not list(out.rglob("*.alto.xml"))
    assert json.loads(log.read_text().splitlines()[0])["source"].startswith("muskogee-cimeter/")
    s = runner.run([], out, P.get("newsprint-2026", scale=2, duplicates="off"), parquet=[src], workers=0, detector=Det(),
                   reader=Server(scale=2, concurrency=2), words=Words(), alto_suffix=".xml", skip_existing=True)
    assert s.counts == {"skipped": 3}


def test_parquet_split_and_doctr_processes(tmp_path):
    src = _image_shard(tmp_path)
    shard = tmp_path / "crops.parquet"
    prof = P.get("newsprint-2026", duplicates="off")
    assert runner.write_crops([], shard, prof, parquet=[src], workers=0, detector=Det()) == {"ok": 3}
    # the GPU half needs no image files: the shard carries them
    s = runner.run([], tmp_path / "a", prof, crops=[shard], reader=Server(concurrency=2), words=Words(),
                   alto_suffix=".xml")
    s2 = runner.run([], tmp_path / "b", prof, parquet=[src], workers=0, detector=Det(), reader=Server(concurrency=2),
                    words=Words(), alto_suffix=".xml", doctr_workers=1)
    assert s.counts == {"ok": 3} == s2.counts
    rel = Path("muskogee-cimeter/1904/1904-05-02/page_01.words.json")
    assert (tmp_path / "a" / rel).read_text() == (tmp_path / "b" / rel).read_text()


def test_unsafe_paths_and_own_alto(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    t = pa.Table.from_pylist([{"image": {"bytes": b"x", "path": "../../etc/page.jpg"}}],
                             schema=pa.schema([("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())]))]))
    pq.write_table(t, tmp_path / "evil.parquet")
    with pytest.raises(ValueError):
        runner.run([], tmp_path / "o", P.get("newsprint-2026"), parquet=[tmp_path / "evil.parquet"], workers=0,
                   detector=Det(), reader=Server(concurrency=2), words=None)
    pages = _pages(tmp_path, 1)
    pages[0].with_suffix(".xml").write_text("<alto/>")                # LoC's ALTO beside the image
    with pytest.raises(ValueError):
        runner.run(pages, pages[0].parent, P.get("newsprint-2026"), workers=0, detector=Det(),
                   reader=Server(concurrency=2), words=None, alto_suffix=".xml")
    assert pages[0].with_suffix(".xml").read_text() == "<alto/>"


def test_rel_stem_stays_inside(tmp_path):
    for bad in ("../x.jpg", "/x.jpg", "..jpg", ".", "a/../../b.jpg", ""):
        with pytest.raises(ValueError):
            runner.rel_stem(bad, tmp_path / "out")
    assert runner.rel_stem("a/b/page_01.jpg", tmp_path / "out") == str(tmp_path / "out" / "a" / "b" / "page_01")


def test_out_of_memory_retries_at_half_batch():
    from types import SimpleNamespace as NS
    calls = []

    class Tight:
        def __init__(self):
            self._model = NS(det_predictor=NS(pre_processor=NS(batch_size=16)),
                             reco_predictor=NS(pre_processor=NS(batch_size=512)))

        def __call__(self, image, regions=None, outside=False):
            calls.append(self._model.det_predictor.pre_processor.batch_size)
            if self._model.det_predictor.pre_processor.batch_size > 4:
                raise RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB")
            return ["words"]
    w = runner._OomRetry(Tight())
    assert w(None, regions=[]) == ["words"] and calls == [16, 8, 4]
    assert w._model.reco_predictor.pre_processor.batch_size == 128      # halved twice, kept for later pages

    class Broken(Tight):
        def __call__(self, image, regions=None, outside=False):
            raise ValueError("not memory")
    with pytest.raises(ValueError):
        runner._OomRetry(Broken())(None)
    import pickle
    assert pickle.loads(pickle.dumps(runner._OomRetry(Words()))).words is not None


def test_regions_only_shards(tmp_path):
    pytest.importorskip("pyarrow")
    pages = _pages(tmp_path, 3)
    root = tmp_path / "pages"
    full, slim = tmp_path / "full.parquet", tmp_path / "slim.parquet"
    prof = P.get("newsprint-2026")
    runner.write_crops(pages, full, prof, input_root=root, workers=0, detector=Det())
    runner.write_crops(pages, slim, prof, input_root=root, workers=0, detector=Det(), crop_images=False)
    assert slim.stat().st_size < full.stat().st_size
    runner.run([], tmp_path / "a", prof, crops=[full], input_root=root, workers=0, reader=Server(concurrency=2),
               words=Words())
    s = runner.run([], tmp_path / "b", prof, crops=[slim], input_root=root, workers=0, reader=Server(concurrency=2),
                   words=Words())
    assert s.counts == {"ok": 3}
    rel = Path("sn1/1870/0002.words.json")
    assert (tmp_path / "a" / rel).read_text() == (tmp_path / "b" / rel).read_text()


def test_out_of_memory_waits_for_other_callers():
    import threading
    from types import SimpleNamespace as NS
    inside, release = threading.Event(), threading.Event()

    class Shared:
        def __init__(self):
            self._model = NS(det_predictor=NS(pre_processor=NS(batch_size=16)),
                             reco_predictor=NS(pre_processor=NS(batch_size=512)))
            self.sizes = []

        def __call__(self, image, regions=None, outside=False):
            if image == "long":                                      # another page, still being read
                inside.set()
                release.wait(5)
                self.sizes.append(self._model.reco_predictor.pre_processor.batch_size)
                return ["long"]
            if self._model.reco_predictor.pre_processor.batch_size > 256:
                raise RuntimeError("CUDA out of memory")
            return ["short"]
    w = runner._OomRetry(Shared())
    t = threading.Thread(target=lambda: w("long"))
    t.start()
    inside.wait(5)
    threading.Timer(0.3, release.set).start()
    assert w("short") == ["short"]                                    # halved only once the other call finished
    t.join()
    assert w.words.sizes == [512]                                     # the long page kept its size throughout


def test_out_of_memory_in_two_threads_at_once():
    import threading
    import time as _t
    from types import SimpleNamespace as NS
    both = threading.Barrier(2)

    class Shared:
        def __init__(self):
            self._model = NS(det_predictor=NS(pre_processor=NS(batch_size=16)),
                             reco_predictor=NS(pre_processor=NS(batch_size=512)))

        def __call__(self, image, regions=None, outside=False):
            if self._model.reco_predictor.pre_processor.batch_size > 128:
                try:
                    both.wait(2)                                      # both fail together
                except threading.BrokenBarrierError:
                    pass
                raise RuntimeError("CUDA out of memory")
            return [image]
    w = runner._OomRetry(Shared())
    out = {}
    t0 = _t.monotonic()
    ts = [threading.Thread(target=lambda k=k: out.__setitem__(k, w(k))) for k in ("a", "b")]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert out == {"a": ["a"], "b": ["b"]} and _t.monotonic() - t0 < 10     # no 30-s standoff


def test_pad_frac_profile_and_cli(tmp_path):
    p = P.get("newsprint-2026", pad_frac=0.5)
    for bad in (-0.1, float("nan"), float("inf"), "half"):
        with pytest.raises(ValueError):
            P.get("newsprint-2026", pad_frac=bad)
    assert P.get("newsprint-2026").pad_frac is None and p.settings()["changed"] == {"pad_frac": 0.5}
    pages = _pages(tmp_path, 1)
    server = Server(concurrency=2)
    runner.run(pages, tmp_path / "o", p, workers=0, detector=Det(), reader=server, words=None)
    assert (584, 64) in server.sizes                                  # 40 px tall: half is over 12, so 12 px stays
    doc = json.loads((tmp_path / "o" / "0000.json").read_text())
    assert doc["pipeline"]["settings"]["changed"] == {"pad_frac": 0.5}
    pytest.importorskip("pyarrow")
    shard = tmp_path / "c.parquet"
    runner.write_crops(pages, shard, P.get("newsprint-2026"), workers=0, detector=Det())
    with pytest.raises(ValueError):                                   # crops cut with another pad: refused
        runner.run([], tmp_path / "x", p, crops=[shard], reader=server, words=None)


def test_auto_scale_measured_at_layout(tmp_path, monkeypatch):
    pages = _pages(tmp_path, 2)

    class Small(Words):                                               # 15-px words: 2x
        def __call__(self, image, regions=None, outside=False):
            return [DetWord(30 + 45 * i, 100, 70 + 45 * i, 115, 0.9, t) for i, t in enumerate(BODY.split())]

    class Never(Words):                                               # the GPU side must not be asked before reading
        def __call__(self, image, regions=None, outside=False):
            raise AssertionError("pre-read detection on the GPU side")
    monkeypatch.setattr(runner, "_MEASURE", Small())
    prof = P.get("newsprint-2026", scale="auto")
    server = Server(concurrency=2)
    log = tmp_path / "log.jsonl"

    class Placing(Words):
        n = 0

        def __call__(self, image, regions=None, outside=False):     # placement after reading is fine
            return super().__call__(image, regions, outside)
    s = runner.run(pages, tmp_path / "o", prof, workers=0, detector=Det(), reader=server, words=Placing(), log_path=log)
    assert s.counts == {"ok": 2} and (1168, 128) in server.sizes      # read 2x, from the layout's measurement
    assert all("detect_s" not in json.loads(x) for x in log.read_text().splitlines())
    # crop shards carry the height
    pytest.importorskip("pyarrow")
    shard = tmp_path / "c.parquet"
    runner.write_crops(pages, shard, prof, workers=0, detector=Det())
    server2 = Server(concurrency=2)
    s = runner.run([], tmp_path / "o2", prof, crops=[shard], reader=server2, words=Placing())
    assert s.counts == {"ok": 2} and (1168, 128) in server2.sizes
    assert runner.measure_height(None, [], Small()) is None


def test_auto_scale_on_shards_without_heights(tmp_path):
    pytest.importorskip("pyarrow")
    pages = _pages(tmp_path, 2)
    shard = tmp_path / "old.parquet"
    runner.write_crops(pages, shard, P.get("newsprint-2026"), workers=0, detector=Det())   # scale 1: no heights
    server = Server(concurrency=2)
    log = tmp_path / "log.jsonl"
    s = runner.run([], tmp_path / "o", P.get("newsprint-2026", scale="auto"), crops=[shard], reader=server,
                   words=Words(), log_path=log)
    assert s.counts == {"ok": 2} and (1168, 128) in server.sizes      # detected on the GPU side, as before
    assert all("detect_s" in json.loads(x) for x in log.read_text().splitlines())


def test_heights_measured_otherwise_are_not_reused(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    pages = _pages(tmp_path, 1)
    monkeypatch.setattr(runner, "_MEASURE", Words())
    shard = tmp_path / "c.parquet"
    runner.write_crops(pages, shard, P.get("newsprint-2026", scale="auto"), workers=0, detector=Det())
    same = list(runner._shard_pages([shard], P.get("newsprint-2026", scale="auto")))
    other = list(runner._shard_pages([shard], P.get("newsprint-2026", scale="auto", measure_regions=5)))
    assert same[0].text_height == 15 and other[0].text_height is None


def test_pad_frac_none_on_cli_and_measure_regions(tmp_path, monkeypatch):
    from click.testing import CliRunner
    from newspaper_ocr import cli
    seen = {}
    monkeypatch.setattr(runner, "run", lambda pages, outdir, prof, server, **kw: seen.update(prof=prof) or runner.Summary())
    pages = _pages(tmp_path, 1)
    res = CliRunner().invoke(cli.run_profile, [str(pages[0]), "--outdir", str(tmp_path / "o"), "--pad-frac", "none"])
    assert res.exit_code == 0, res.output and seen["prof"].pad_frac is None
    assert seen["prof"].pad_frac is None
    assert CliRunner().invoke(cli.run_profile, [str(pages[0]), "--outdir", str(tmp_path / "o"), "--pad-frac", "x"]).exit_code != 0
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError):
            P.get("newsprint-2026", measure_regions=bad)


def test_measurement_in_its_own_pool(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    pages = _pages(tmp_path, 7)
    made = []

    def pool(n, mp_context=None, initializer=None, initargs=()):
        made.append((n, getattr(initializer, "__name__", None)))
        return ThreadPoolExecutor(n)                                  # (threads stand in for processes here)
    real = runner.prepare
    monkeypatch.setattr(runner, "ProcessPoolExecutor", pool)
    monkeypatch.setattr(runner, "prepare", lambda s, profile, detector=None: real(s, profile, Det()))

    class Small(Words):
        def __call__(self, image, regions=None, outside=False):
            return [DetWord(30 + 45 * i, 100, 70 + 45 * i, 115, 0.9, t) for i, t in enumerate(BODY.split())]
    monkeypatch.setattr(runner, "_MEASURE", Small())
    stats = {}
    got = list(runner._layout_pages(pages, P.get("newsprint-2026", scale="auto"), 3, None,
                                    __import__("threading").Event(), measure_workers=2, stats=stats))
    assert [p.source for p in got] == pages and all(p.text_height == 15 for p in got)
    assert stats["measurements"] == 1 and stats["wait_layout_s"] >= 0          # one issue folder: measured once
    assert (3, "_init_layout") in made and (2, "_init_measure") in made
    made.clear()
    list(runner._layout_pages(pages[:2], P.get("newsprint-2026"), 2, None, __import__("threading").Event()))
    assert made == [(2, "_init_layout")]                              # no measurement pool without "auto"


def test_limit_threads_sets_loaded_pools():
    import subprocess
    import sys
    code = ("import torch; from newspaper_ocr import runner; runner._limit_threads(1); import os; "
            "print(torch.get_num_threads(), os.environ['OMP_NUM_THREADS'])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.stdout.split()[-2:] == ["1", "1"], out.stderr[-500:]   # in its own process: nothing leaks here


def test_cheap_measurement_detection_and_per_issue(tmp_path, monkeypatch):
    import numpy as np

    class Det2:                                                      # a docTR detection predictor stand-in
        calls = 0

        def __call__(self, images):
            Det2.calls += 1
            assert images[0].shape == (1024, 1024, 3)                # a white-padded square window
            # two word boxes 60x15 px and one 10x15 px (too narrow: not a 3+ char word), relative to the window
            return [{"words": np.array([[0, 0, 60 / 1024, 15 / 1024, .9], [0.1, 0.1, 0.1 + 60 / 1024, 0.1 + 15 / 1024, .9],
                                        [0.2, 0.2, 0.2 + 10 / 1024, 0.2 + 15 / 1024, .9]])}]
    assert runner._box_height([(60, 15), (60, 15), (10, 15)]) == 15
    pages = _pages(tmp_path, 4)                                       # one folder: one issue
    monkeypatch.setattr(runner, "_MEASURE", Det2())
    got = list(runner._layout_pages(pages, P.get("newsprint-2026", scale="auto"), 0, Det(),
                                    __import__("threading").Event()))
    assert [round(p.text_height) for p in got] == [15] * 4 and Det2.calls == 1   # measured once for the issue
    Det2.calls = 0
    list(runner._layout_pages(pages, P.get("newsprint-2026", scale="auto", measure_per="page"), 0, Det(),
                              __import__("threading").Event()))
    assert Det2.calls == 4
    with pytest.raises(ValueError):
        P.get("newsprint-2026", measure_per="decade")


def test_measurement_uses_detection_only_and_failures_leave_height_unknown(tmp_path, monkeypatch):
    import inspect
    assert "detection_predictor" in inspect.getsource(runner._new_measurer)        # the recognizer isn't loaded
    pages = _pages(tmp_path, 2)

    class Broken:
        def __call__(self, images):
            raise RuntimeError("detector broke")
    monkeypatch.setattr(runner, "_MEASURE", Broken())
    got = list(runner._layout_pages(pages, P.get("newsprint-2026", scale="auto"), 0, Det(),
                                    __import__("threading").Event()))
    assert all(p.error is None and p.text_height is None for p in got)            # not errors: unknown heights
    assert runner._issue_key(None, "page.jpg") is None and runner._issue_key(None, "a/b/p.jpg") == "a/b"


def test_measure_boxes_prefer_articles():
    big_ad = _r("cartoon_or_advertisement", 0, 0, 900, 900)
    arts = [[_r("article", 0, 0, 100, 100)], [big_ad], [_r("article", 0, 0, 300, 300)], [_r("headline", 0, 0, 999, 50)]]
    assert runner._measure_boxes(arts, 3) == [(0, 0, 300, 300), (0, 0, 100, 100)]     # the ad isn't used
    assert runner._measure_boxes([[big_ad]], 3) == [(0, 0, 900, 900)]                 # unless there's no article


def test_trim_spill_step(tmp_path):
    pages = _pages(tmp_path, 1)

    class Spill(Server):
        def _post(self, body):
            url = body["messages"][0]["content"][0]["image_url"]["url"]
            h = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).height
            text = "BRIDGE BONDS\nThe council met last" if h < 100 else BODY
            return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
    for on, want in ((False, "BRIDGE BONDS\nThe council met last"), (True, "BRIDGE BONDS")):
        out = tmp_path / f"o{on}"
        runner.run(pages, out, P.get("newsprint-2026", trim_spill=on), workers=0, detector=Det(),
                   reader=Spill(concurrency=2), words=Words())
        doc = json.loads((out / "0000.json").read_text())
        assert doc["regions"][0]["text"] == want and doc["regions"][1]["text"] == BODY
        if on:
            assert doc["regions"][0]["raw_text"] == "BRIDGE BONDS\nThe council met last"
            assert doc["regions"][0]["fixes"] == ["spill_trim:k=4"]
        else:
            assert "raw_text" not in doc["regions"][0]


def test_older_shards_read_with_new_defaults(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    pages = _pages(tmp_path, 1)
    shard = tmp_path / "c.parquet"
    runner.write_crops(pages, shard, P.get("newsprint-2026", mask_neighbours=False), workers=0, detector=Det())
    t = pq.read_table(shard)
    meta = dict(t.schema.metadata)
    prof = json.loads(meta[b"profile"])
    prof.pop("mask_neighbours")                                       # a shard from before the setting existed
    meta[b"profile"] = json.dumps(prof).encode()
    pq.write_table(t.replace_schema_metadata(meta), shard)
    # cut before the setting existed: unmasked, whatever today's default is
    assert len(list(runner._shard_pages([shard], P.get("newsprint-2026", mask_neighbours=False)))) == 1
    with pytest.raises(ValueError):
        list(runner._shard_pages([shard], P.get("newsprint-2026", mask_neighbours=True)))


@pytest.mark.parametrize("name", ["span_headlines", "mask_nested"])
def test_new_layout_settings_are_off_and_last(tmp_path, name):
    pytest.importorskip("pyarrow")
    assert getattr(P.get("newsprint-2026"), name) is False
    # added last: arguments given by position keep their meaning
    assert P.Profile("p", "1", 1, True, True, 150, 12, None, True, "my-model").model == "my-model"
    pages = _pages(tmp_path, 1)
    shard = tmp_path / "c.parquet"
    runner.write_crops(pages, shard, P.get("newsprint-2026"), workers=0, detector=Det())
    assert len(list(runner._shard_pages([shard], P.get("newsprint-2026")))) == 1
    with pytest.raises(ValueError, match=name):
        list(runner._shard_pages([shard], P.get("newsprint-2026", **{name: True})))


def test_foreign_script_step(tmp_path):
    pages = _pages(tmp_path, 1)

    class Cjk(Server):
        def _post(self, body):
            url = body["messages"][0]["content"][0]["image_url"]["url"]
            h = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).height
            text = "什么是区块链 区块链是什么" if h < 100 else BODY
            return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
    for policy, want in (("none", "什么是区块链 区块链是什么"), ("all", "")):
        out = tmp_path / policy
        runner.run(pages, out, P.get("newsprint-2026", foreign_scripts=policy), workers=0, detector=Det(),
                   reader=Cjk(concurrency=2), words=Words())
        r = json.loads((out / "0000.json").read_text())["regions"][0]
        assert r["text"] == want
        if policy == "all":
            assert r["status"] == "foreign_script" and r["fixes"] == ["foreign_script"]
    with pytest.raises(ValueError):
        P.get("newsprint-2026", foreign_scripts="latin")


def test_markup_step(tmp_path):
    pages = _pages(tmp_path, 1)

    class Md(Server):
        def _post(self, body):
            return {"choices": [{"message": {"content": "**Bold** news of the $\\frac{1}{2}$ day"},
                                 "finish_reason": "stop"}]}
    for markup, want in (("keep", "**Bold** news of the $\\frac{1}{2}$ day"), ("plain", "Bold news of the ½ day")):
        out = tmp_path / markup
        runner.run(pages, out, P.get("newsprint-2026", markup=markup), workers=0, detector=Det(),
                   reader=Md(concurrency=2), words=Words())
        r = json.loads((out / "0000.json").read_text())["regions"][1]
        assert r["text"] == want
        if markup == "plain":
            assert r["raw_text"] == "**Bold** news of the $\\frac{1}{2}$ day" and r["fixes"] == ["plain"]
    with pytest.raises(ValueError):
        P.get("newsprint-2026", markup="html")
