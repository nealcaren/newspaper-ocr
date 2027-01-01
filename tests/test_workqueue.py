"""The shared work queue (newspaper_ocr.workqueue, ``newspaper-ocr queue``): real worker processes, a stand-in ``run``."""
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from click.testing import CliRunner
from PIL import Image

from newspaper_ocr import workqueue as W
from newspaper_ocr.models import BBox, Region
from newspaper_ocr.outputs import page_outputs
from newspaper_ocr.queue_cli import queue
from newspaper_ocr.recognizers.server import Read
from newspaper_ocr.verify import verify

PROFILE = dict(name="newsprint-2026", version="x", layout_model="")

#: ``newspaper-ocr run`` without its models: writes each page's three files, notes who wrote it, and misbehaves on cue.
FAKE = textwrap.dedent('''
    import json, os, sys, time
    from pathlib import Path
    a = sys.argv[1:]
    opt = lambda k: a[a.index(k) + 1]
    if os.environ.get("POOL"):                             # as docTR's processes: they outlive a killed `run`
        import subprocess
        p = subprocess.Popen(["sleep", "300"])
        Path(os.environ["POOL"]).write_text(str(p.pid))
    root, wrote = Path(opt("--input-root")), Path(os.environ["WROTE"])
    if "--layout-only" in a:
        import pyarrow as pa, pyarrow.parquet as pq
        rels = [str(Path(p).relative_to(root)) for p in Path(opt("--files-from")).read_text().split()]
        pq.write_table(pa.table({"rel": rels}), opt("--crops-out"))
        sys.exit()
    if "--from-crops" in a:
        import pyarrow.parquet as pq
        rels = pq.read_table(opt("--from-crops"))["rel"].to_pylist()
    else:
        rels = [str(Path(p).relative_to(root)) for p in Path(opt("--files-from")).read_text().split()]
    out, bad = Path(opt("--outdir")), False
    for rel in rels:
        stem = out / rel.rsplit(".", 1)[0]
        if Path(f"{stem}.json").exists():
            continue
        time.sleep(float(os.environ.get("PAGE_S", 0)))
        if "never" in rel:
            bad = True
            continue
        stem.parent.mkdir(parents=True, exist_ok=True)
        for ext in (".words.json", ".alto.xml", ".json"):
            Path(f"{stem}{ext}").write_text(Path(__file__).with_name("a" + ext).read_text().replace("PAGE", rel))
        with open(wrote, "a") as f:
            f.write(rel + "\\n")
        with open(opt("--log"), "a") as f:
            f.write(json.dumps(dict(source=rel, status="ok")) + "\\n")
    sys.exit(bad)
''')

WORKER = textwrap.dedent('''
    import signal, sys
    from newspaper_ocr import workqueue as W
    q, out, root, fake, crops = sys.argv[1:]
    w = W.Worker(W.Queue(q), "read", outdir=out, input_root=root, crops=crops or None, poll=.1,
                 command=[sys.executable, fake])
    signal.signal(signal.SIGTERM, w.stop)
    print(dict(w.work()))
''')


class Job:
    """A queue over small pages, and worker processes on it."""

    def __init__(self, tmp, pages, per=5, **kw):
        self.tmp, self.pages, self.root, self.out = tmp, pages, tmp / "in", tmp / "out"
        for p in pages:
            (self.root / p).parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (10, 10)).save(self.root / p)
        shards = {f"s{i // per:02d}": pages[i:i + per] for i in range(0, len(pages), per)}
        self.q, = W.create(tmp / "q", shards, settings=[], profile=PROFILE, **kw)
        for name, text in (("fake.py", FAKE), ("worker.py", WORKER)):
            (tmp / name).write_text(text)
        art = [[Region(bbox=BBox(10, 10, 90, 60), image=None, label="article")]]
        o = page_outputs(Image.new("RGB", (100, 100)), art, {(0, 0): Read("the council met")}, page_path="PAGE")
        for ext, text in ((".words.json", json.dumps(o["words"])), (".alto.xml", o["alto"]), (".json", json.dumps(o["json"]))):
            (tmp / f"a{ext}").write_text(text)
        self.wrote = tmp / "wrote"
        self.wrote.touch()

    def env(self, **e):
        return dict(os.environ, WROTE=str(self.wrote), **{k: str(v) for k, v in e.items()})

    def start(self, crops="", **e):
        return subprocess.Popen([sys.executable, self.tmp / "worker.py", self.q.path, self.out, self.root,
                                 self.tmp / "fake.py", crops], env=self.env(**e), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)

    def worker(self, stage="read", **kw):
        kw = dict(dict(outdir=self.out, input_root=self.root, poll=.05, say=lambda t: None,
                       command=[sys.executable, str(self.tmp / "fake.py")]), **kw)
        return W.Worker(self.q, stage, **kw)

    def lines(self):
        return self.wrote.read_text().split()


def _until(f, seconds=30):
    end = time.monotonic() + seconds
    while not f():
        assert time.monotonic() < end, "timed out"
        time.sleep(.05)


def test_several_workers_write_every_page_once(tmp_path):
    job = Job(tmp_path, [f"sn1/{i:03d}.png" for i in range(40)])
    ws = [job.start(PAGE_S=.02) for _ in range(4)]
    said = [w.communicate(timeout=100)[0] for w in ws]
    assert all(w.returncode == 0 for w in ws), said
    assert sorted(job.lines()) == job.pages                              # once each, no more
    assert verify(job.out, job.pages, images=job.root)["ok"] == 40
    s = job.q.status("read")
    assert s["shards"] == dict(done=8, failed=0, running=0, waiting=0) and s["pages_per_hour"] > 0
    assert sum("done" in x for x in said) > 1                             # shared, not all one worker's


def test_only_one_of_many_gets_a_claim(tmp_path):
    job, got = Job(tmp_path, ["a.png"]), []
    gate = threading.Barrier(16)

    def take():
        gate.wait()
        got.append(job.q.claim("read", "s00", "me"))
    ts = [threading.Thread(target=take) for _ in range(16)]
    [t.start() for t in ts], [t.join() for t in ts]
    assert sum(c is not None for c in got) == 1


def test_killed_worker_is_reported_reclaimed_by_hand_and_its_shard_finished(tmp_path):
    job = Job(tmp_path, [f"{i}.png" for i in range(10)], per=10)
    w = job.start(PAGE_S=.2)
    _until(lambda: len(job.lines()) >= 3)
    w.kill()
    w.wait()
    time.sleep(.3)
    n = len(job.lines())
    time.sleep(.7)
    assert 3 <= len(job.lines()) == n < 10                                # its `run` died with it
    assert job.start().wait(timeout=60) == 0
    assert len(job.lines()) == n                                          # nobody takes the shard on their own
    r = job.q.status("read")["running"]["s00"]
    assert r["owner"].endswith(f":{w.pid}") and r["pages_done"] == n and r["pages"] == 10
    (stage, c, how), = job.q.reclaim(owner=r["owner"])
    assert (stage, c["shard"], how) == ("read", "s00", "retry")
    assert job.start().wait(timeout=60) == 0
    assert sorted(job.lines()) == sorted(job.pages)                       # the rest only: no page read twice
    assert verify(job.out, job.pages)["ok"] == 10


def _alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):        # gone, or gone between opening and reading
        return False


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs Linux's parent-death signal")
@pytest.mark.parametrize("sig", [signal.SIGKILL, signal.SIGTERM])
def test_nothing_of_a_dead_worker_lives_on(tmp_path, sig):
    job, pool = Job(tmp_path, [f"{i}.png" for i in range(10)], per=10), tmp_path / "pool"
    w = job.start(PAGE_S=.2, POOL=pool)
    _until(lambda: job.lines())
    pid = int(pool.read_text())
    assert _alive(pid)
    w.send_signal(sig)
    w.communicate(timeout=30)
    _until(lambda: not _alive(pid), 5)


def test_stopped_worker_lets_go_without_counting_a_try(tmp_path):
    job = Job(tmp_path, [f"{i}.png" for i in range(10)], per=10)
    w = job.start(PAGE_S=.2)
    _until(lambda: job.lines())
    w.send_signal(signal.SIGTERM)
    w.communicate(timeout=30)
    assert job.q.waiting("read") == ["s00"] and not job.q.tries("read")


def test_failing_shard_stops_after_its_tries_and_holds_up_nothing(tmp_path, monkeypatch):
    pages = [f"{i:02d}.png" for i in range(9)] + ["00-never.png"]
    job = Job(tmp_path, sorted(pages), per=2)                              # the first shard has the bad page
    monkeypatch.setenv("WROTE", str(job.wrote))
    assert job.worker().work() == dict(done=4, retry=2, failed=1)
    s = job.q.status("read")
    assert s["shards"] == dict(done=4, failed=1, running=0, waiting=0)
    assert s["failed"] == {"s00": "1 of 2 pages have problems (run exited 1)"}
    assert len(job.lines()) == 9 and not job.worker().work()               # its sound page read once; nothing to take
    assert job.q.retry() == [("read", "s00")]
    assert job.q.waiting("read") == ["s00"] and not job.q.tries("read")


def test_unsound_page_is_read_again(tmp_path, monkeypatch):
    job = Job(tmp_path, ["a.png", "b.png"])
    monkeypatch.setenv("WROTE", str(job.wrote))
    job.worker().work()
    (job.q.path / "read/done/s00").unlink()
    (job.q.path / "read/claims/s00").unlink()
    (job.out / "a.words.json").write_text("{")
    assert job.worker().work() == dict(done=1)
    assert job.lines() == ["a.png", "b.png", "a.png"]


def test_undecodable_image_does_not_fail_its_shard(tmp_path, monkeypatch):
    job = Job(tmp_path, ["a.png", "never.png"])
    monkeypatch.setenv("WROTE", str(job.wrote))
    (job.root / "never.png").write_bytes(b"not an image")
    assert job.worker().work() == dict(done=1)
    assert W._read(job.q.path / "read/done/s00")["totals"]["unreadable"] == 1


def test_worker_that_lost_its_claim_marks_nothing(tmp_path):
    job = Job(tmp_path, ["a.png"])
    old = job.q.claim("read", "s00", "old")
    job.q.reclaim(["s00"])
    assert not job.q.finish("read", old) and not job.q.release("read", old) and job.q.fail_try("read", old, "") == "lost"
    new = job.q.claim("read", "s00", "new")
    assert not job.q.finish("read", old) and job.q.holds("read", new)
    assert job.q.finish("read", new) and job.q.claim("read", "s00", "late") is None      # a done shard keeps its claim


def test_claim_cut_short_can_be_reclaimed(tmp_path):
    job = Job(tmp_path, ["a.png"], max_tries=1)
    (job.q.path / "read/claims/s00").touch()                               # died before writing its name
    assert job.q.running("read")["s00"]["owner"] == "unknown"
    assert job.q.reclaim(["s00"])[0][2] == "failed"
    with pytest.raises(ValueError, match="not being worked on"):
        job.q.reclaim(["s00"])


def test_dead_server_costs_no_try_and_a_bad_worker_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(W.time, "sleep", lambda s: None)
    job = Job(tmp_path, [f"{i}-never.png" for i in range(6)], per=1)
    monkeypatch.setenv("WROTE", str(job.wrote))
    with pytest.raises(RuntimeError, match="doesn't answer"):
        job.worker(server="http://127.0.0.1:9/v1").work()
    assert not job.q.running("read") and not job.q.tries("read")
    up = iter([True, False])
    monkeypatch.setattr(W, "server_up", lambda url: next(up))
    with pytest.raises(RuntimeError, match="stopped answering"):
        job.worker(server="x").work()
    assert not job.q.running("read") and not job.q.tries("read")
    with pytest.raises(RuntimeError, match="3 shards in a row"):
        job.worker().work()
    assert len(job.q.tries("read")) == 3


def test_server_up():
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/v1/models" else 500)
            self.end_headers()

        def log_message(self, *a):
            pass
    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{s.server_port}"
    assert W.server_up(url + "/v1") and not W.server_up(url + "/other", pause=0)
    s.shutdown()


def test_layout_and_reading_drawn_separately(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    job = Job(tmp_path, [f"{i}.png" for i in range(6)], per=2)
    monkeypatch.setenv("WROTE", str(job.wrote))
    crops = tmp_path / "crops"
    said = []
    assert not job.worker(crops=crops, wait=.2, say=said.append).work() and "No crops" in said[-1]   # gives the GPU up
    reader = job.start(crops=str(crops))                                   # waits for crops, and takes them as they come
    crops.mkdir()
    assert job.worker("layout", crops=crops).work() == dict(done=3)
    assert reader.wait(timeout=60) == 0
    assert job.q.status("read")["shards"]["done"] == 3 and len(job.lines()) == 6


def test_reader_does_not_wait_for_a_shard_whose_layout_failed(tmp_path):
    job = Job(tmp_path, ["a.png"], max_tries=1)
    job.q.fail_try("layout", job.q.claim("layout", "s00", "x"), "no")
    t = time.monotonic()
    assert not job.worker(crops=tmp_path / "crops", wait=60).work() and time.monotonic() - t < 5


def test_sites_share_by_weight(tmp_path):
    names = {f"s{i}": [f"{i}.png"] for i in range(9)}
    a, b = W.create(tmp_path / "q", names, settings=[], profile=PROFILE, sites=dict(longleaf=2, azure=1))
    assert (len(a.shards), len(b.shards)) == (6, 3) and not set(a.shards) & set(b.shards)
    assert sorted((a.path / "pages.txt").read_text().split() + (b.path / "pages.txt").read_text().split()) \
        == sorted((tmp_path / "q/pages.txt").read_text().split())


def test_sites_share_pages_not_shards():
    """Parquet shards come in their own sizes: 2 to 1 is of pages, wherever in the list the large ones are."""
    from itertools import combinations
    names, sites = [f"s{i}" for i in range(9)], dict(longleaf=2, azure=1)
    for large in combinations(names, 3):
        size = {n: 2000 if n in large else 1000 for n in names}
        got = W.split_sites(size, sites)
        assert sorted(got["longleaf"] + got["azure"]) == names
        assert [sum(size[n] for n in got[s]) for s in sites] == [8000, 4000]
    assert W.split_sites(dict.fromkeys(names, 5), sites)["azure"] == ["s1", "s4", "s7"]       # spread, as they come


def test_sites_share_uneven_shards(tmp_path):
    import random
    rng = random.Random(1)
    for _ in range(400):
        size = {f"s{i}": rng.choice([1, 10, 500, 3000]) + rng.randrange(9) for i in range(rng.randint(3, 40))}
        sites = rng.choice([dict(a=2, b=1), dict(a=2, b=2, c=1), dict(a=9, b=1, c=1)])
        got = W.split_sites(size, sites)
        assert sorted(n for ns in got.values() for n in ns) == sorted(size)                  # each to one site
        assert all(ns and ns == [n for n in size if n in ns] for ns in got.values())         # none empty, in order
    assert W.split_sites(dict(x=1000, y=10, z=10), dict(a=2, b=2, c=1)) == dict(a=["x"], b=["y"], c=["z"])
    assert all(W.split_sites(dict(x=5, y=5), dict(a=4, b=1)).values())
    shards = dict(x=["1"], y=["2", "3", "4", "5"], z=["6"], w=["7", "8"])                    # and through create
    a, b = W.create(tmp_path / "q", shards, settings=[], profile=PROFILE, sites=dict(a=1, b=1))
    assert sorted([a.shards, b.shards], key=len) == [dict(y=4), dict(x=1, z=1, w=2)]      # 4 pages each


@pytest.mark.parametrize("sizes, weights, pages", [
    ([2, 3, 2, 2], [2, 1], [6, 3]),                                       # largest first alone gives 7 and 2
    ([3, 4, 5, 3, 6, 4], [2, 2, 1], [10, 10, 5]),
    ([100, 10, 10, 100, 15, 15], [2, 2, 1], [100, 100, 50]),
    ([2000, 3000, 2000, 2000] + [10] * 6, [2, 1], [6040, 3020]),
    ([2000, 3000, 2000, 2000] + [1] * 54, [2, 1], [6036, 3018]),
    ([2, 2, 3, 3, 2], [2, 1], [8, 4]),                                    # as they come beats largest first
    ([2, 1, 3, 2, 5, 2], [2, 2, 1], [6, 6, 3]),
    ([2000, 2000, 3000, 3000, 2000] + [1] * 54, [2, 1], [8036, 4018]),
    ([53328] * 3 + [66660] + [1] * 19996, [2, 1], [164427, 82213]),       # took 40 s, moving the small ones singly
    ([54043195528445952, 4, 1], [1, 1, 1], [54043195528445952, 4, 1]),    # swapped two for ever: a float's rounding
    ([5] * 9, [1e9, 5e8], [30, 15])])
def test_sites_get_the_pages_they_should(sizes, weights, pages):
    size = {f"s{i}": n for i, n in enumerate(sizes)}
    got = W.split_sites(size, dict(enumerate(weights)))
    assert [sum(size[n] for n in ns) for ns in got.values()] == pages


def _by_number(names, sites):
    """The split before there was a better one (0.15.0)."""
    out, total = {s: [] for s in sites}, sum(sites.values())
    for i, n in enumerate(names, 1):
        out[max(sites, key=lambda s: sites[s] / total * i - len(out[s]))].append(n)
    return out


def _off(given, size, sites):
    """The sum of the sites' squared misses, in pages, exactly."""
    from fractions import Fraction as F
    total = sum(map(F, sites.values()))
    return sum((sum(size[n] for n in ns) - F(sites[s]) / total * sum(size.values())) ** 2 for s, ns in given.items())


def _never_worse(sizes, weights):
    size, sites = {f"s{i}": n for i, n in enumerate(sizes)}, dict(enumerate(weights))
    plain = _by_number(size, sites)
    assert not all(plain.values()) or _off(W.split_sites(size, sites), size, sites) <= _off(plain, size, sites)


@pytest.mark.parametrize("sizes, weights", [                              # ties and rounding that went the other way
    ([2, 10, 3, 3, 5, 10, 3, 10, 10, 20, 5, 3, 20], [3, 5]),
    ([4, 20, 5, 2, 20, 7, 3, 1, 10, 4], [1, 3, 10]),
    ([2, 20, 3, 2, 3, 2, 3, 1, 20], [2, 1, 9, 2]),
    ([5, 20, 20, 20, 3, 3, 4, 10], [2.9999999999999996, 6, 8]),
    ([18 * 10**15 + 1, 18 * 10**15 + 2, 7, 18 * 10**15 + 4], [2, 1])])
def test_split_is_never_worse_than_by_number(sizes, weights):
    _never_worse(sizes, weights)


def test_split_is_never_worse_than_by_number_at_random():
    import random
    rng = random.Random(3)
    for _ in range(1500):
        weights = [rng.choice([rng.randint(1, 10), rng.uniform(.1, 10)]) for _ in range(rng.randint(2, 6))]
        _never_worse([rng.choice([1, 2, 3, 5, 10, 20, 3000]) for _ in range(rng.randint(1, 40))], weights)


@pytest.mark.parametrize("weight", [0, -1, 1.1e9, 1.2e308, float("inf"), float("nan")])
def test_a_senseless_share_is_refused_before_anything_is_made(tmp_path, weight):
    with pytest.raises(ValueError, match="share"):
        W.create(tmp_path / "q", dict(a=["1"], b=["2"]), settings=[], profile=PROFILE, sites=dict(x=weight, y=1))
    assert not (tmp_path / "q").exists()


def test_split_of_absurd_sizes_and_many_sites():
    assert W.split_sites(dict(a=10**155, b=1), dict(x=1, y=1)) == dict(x=["a"], y=["b"])
    size = {f"s{i}": 1 + i % 7 for i in range(600)}                       # listing every pair of sites took seconds
    assert all(W.split_sites(size, dict.fromkeys(range(600), 1)).values())


def test_no_move_or_swap_would_even_the_sites_out():
    import random
    rng, sites = random.Random(2), dict(a=2, b=2, c=1)
    for _ in range(60):
        size = {f"s{i}": rng.choice([1, 10, 500, 3000]) + rng.randrange(9) for i in range(rng.randint(3, 15))}
        got, total = W.split_sites(size, sites), sum(size.values())
        over = {s: sum(size[n] for n in ns) - total * sites[s] / 5 for s, ns in got.items()}
        for s in sites:
            for t in sites:
                gone = [size[x] - size[y] for x in got[s] for y in got[t]] + [size[x] for x in got[s] if len(got[s]) > 1]
                now = over[s] ** 2 + over[t] ** 2
                assert s == t or all((over[s] - d) ** 2 + (over[t] + d) ** 2 > now - 0.1 * max(1, abs(d)) for d in gone)


def test_object_store_mounts_are_refused(tmp_path):
    m = tmp_path / "mounts"
    m.write_text(f"/dev/sda / ext4 rw 0 0\nblobfuse2 {tmp_path} fuse.blobfuse2 rw 0 0\n")
    with pytest.raises(ValueError, match="object store"):
        W.check_storage(tmp_path / "q", mounts=m)
    W.check_storage("/", mounts=m)


def _cli(*a):
    return CliRunner().invoke(queue, [str(x) for x in a])


def test_cli(tmp_path):
    (tmp_path / "in").mkdir()
    (tmp_path / "pages.txt").write_text("a/1.png\na/2.png\n\nb/1.png\n")
    q = tmp_path / "q"
    r = _cli("init", q, "--files-from", tmp_path / "pages.txt", "--pages-per-shard", 2, "--", "--scale", "2")
    assert r.exit_code == 0 and "2 shards, 3 pages" in r.output
    assert W.Queue(q).settings == ["--scale", "2"] and W.Queue(q).pages("s00001") == ["b/1.png"]
    assert "isn't empty" in _cli("init", q, "--files-from", tmp_path / "pages.txt").output
    for bad in (["--outdir", "x"], ["--workers", "2"]):
        assert "can't be given here" in _cli("init", tmp_path / "r", "--files-from", tmp_path / "pages.txt", "--", *bad).output
    work = ("work", q, "--input-root", tmp_path / "in", "--outdir", tmp_path / "out")
    assert "--scale can't be given here" in _cli(*work, "--", "--scale", "1").output
    assert "pages go to" in _cli(*work[:-1], tmp_path / "elsewhere").output
    conf = json.loads((q / "queue.json").read_text())
    conf["profile"]["version"] = "older"
    (q / "queue.json").write_text(json.dumps(conf))
    assert "install the same newspaper-ocr" in _cli(*work).output
    W.Queue(q).claim("read", "s00000", "123")
    assert "1 running (2 pages)" in _cli("status", q).output
    assert json.loads(_cli("status", q, "--json").output)["read"]["running"]["s00000"]["owner"] == "123"
    assert "held by 123" in _cli("reclaim", q).output and W.Queue(q).running("read")
    assert "waiting again" in _cli("reclaim", q, "--owner", "123").output
    assert _cli("reclaim", q, "--owner", "123").exit_code == 1
    assert "Name the shards" in _cli("retry", q).output


def test_same_output_name_twice_is_refused(tmp_path):
    (tmp_path / "p.txt").write_text("a.png\na.jp2\n")
    assert "overwrite" in _cli("init", tmp_path / "q", "--files-from", tmp_path / "p.txt").output


def test_with_the_real_run(tmp_path):
    """``queue work`` as a worker calls it, ``newspaper-ocr run`` and all: crops laid out before, a stand-in server."""
    pytest.importorskip("pyarrow")
    from newspaper_ocr import profiles as P
    from newspaper_ocr.runner import write_crops
    from test_runner import Det, _pages

    class H(BaseHTTPRequestHandler):
        def _send(self, d):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(d).encode())

        def do_GET(self):
            self._send({})

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self._send({"choices": [{"message": {"content": "The council met"}, "finish_reason": "stop"}]})

        def log_message(self, *a):
            pass
    pages, root = _pages(tmp_path, 4), tmp_path / "pages"
    rels = [str(p.relative_to(root)) for p in pages]
    (tmp_path / "pages.txt").write_text("\n".join(rels))
    r = _cli("init", tmp_path / "q", "--files-from", tmp_path / "pages.txt", "--pages-per-shard", 2, "--", "--no-words")
    assert r.exit_code == 0, r.output
    q = W.Queue(tmp_path / "q")
    for n in q.shards:
        write_crops([root / p for p in q.pages(n)], tmp_path / f"crops/{n}.parquet", P.get("newsprint-2026"),
                    input_root=root, workers=0, detector=Det())
    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    entry = [sys.executable, "-c", "from newspaper_ocr.cli import entry; entry()", "queue"]
    p = subprocess.run([*entry, "work", q.path, "--input-root", root, "--outdir", tmp_path / "out", "--crops",
                        tmp_path / "crops", "--", "--server", f"http://127.0.0.1:{s.server_port}/v1"],
                       capture_output=True, text=True, timeout=110)
    s.shutdown()
    assert p.returncode == 0 and "2 done" in p.stderr, p.stderr
    assert verify(tmp_path / "out", rels)["ok"] == 4 and q.status("read")["pages"]["done"] == 4


@pytest.mark.parametrize("bad", [["--stop-loops", "15"], ["--stop-loops", "-2"], ["--reader", "local", "--stop-loops", "32"]])
def test_init_refuses_loop_settings_run_would(tmp_path, bad):
    (tmp_path / "pages.txt").write_text("a/0001.jpg\n")
    r = _cli("init", tmp_path / "q", "--files-from", tmp_path / "pages.txt", "--", *bad)
    assert r.exit_code and "stop_loops" in r.output and not (tmp_path / "q").exists()
