"""A list of shards that any number of GPU workers draw from (``newspaper-ocr queue``, #170).

``run --shard I/N`` gives each job a fixed share, so a slow or dead job leaves its share undone.  Here a worker takes
the next shard nobody has, runs ``newspaper-ocr run`` on it in a process of its own, checks every page with
:mod:`.verify`, and only then marks it done.  The queue is a folder, with no server and nothing of Slurm's::

    queue.json  pages.txt  shards/<name>.txt       what there is to do, written once by :func:`create`
    layout/  read/                                 the two stages, each with
        claims/<name>  tries/<name>.*  done/<name>  failed/<name>  logs/<name>.jsonl

**Claims.**  A claim is a file made with O_EXCL, which a local disk, NFS and Lustre give to one worker only; object
stores mounted as folders (blobfuse and the like) don't, and are refused.  A finished or failed shard keeps its claim:
another machine may see an old listing for a while, and must not be able to take the shard again.  A claim is never
taken from a worker automatically, however long it is silent: :meth:`Queue.reclaim` is for a person who knows it is dead.

**Tries.**  A shard that ends without every page sound is let go and tried again, last in line, up to ``max_tries``
times in all; then it is failed, and left for a person (:meth:`Queue.retry`).  A reclaim counts as a try, so a shard that
kills its workers stops too.  A worker told to stop (SIGTERM), or whose OCR server is gone, lets go without one.

**Two stages.**  Layout needs CPUs and reading a GPU, in proportions few machines have, so they can be drawn separately:
``layout`` workers write ``<crops>/<name>.parquet`` and ``read`` workers take the shards whose crops are there.

**Two sites.**  Machines that share no storage each need a queue: *sites* splits the shards between them up front.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from collections import Counter
from pathlib import Path

STAGES = ("layout", "read")
STATES = ("claims", "tries", "done", "failed", "logs")
#: Distinct shards in a row that may fail before a worker stops: by then it is likely the worker, not the shards.
FAILS_IN_A_ROW = 3
#: File systems whose exclusive create isn't exclusive between machines.
NOT_EXCLUSIVE = ("blobfuse", "s3fs", "gcsfuse", "goofys", "rclone", "mountpoint-s3")


def _now() -> float:
    return time.time()


def _write(path: Path, data) -> None:
    """The whole file or none of it."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    tmp.write_text(data if isinstance(data, str) else json.dumps(data, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read(path: Path) -> dict:
    """A record, or {} for one that is missing or cut short (its writer died)."""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _there(path: Path) -> bool:
    """Whether a file exists, asked of the server: NFS may answer ``exists()`` from what it knew a minute ago."""
    try:
        with open(path, "rb"):
            return True
    except OSError:
        return False


def _names(folder: Path) -> set[str]:
    return {n for n in os.listdir(folder) if not n.startswith(".")}


def filesystem(path, mounts="/proc/mounts") -> str:
    """The type and source of the file system *path* is on (Linux; "" elsewhere)."""
    path, best = Path(path).resolve(), ("", "")
    try:
        lines = Path(mounts).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    for ln in lines:
        source, at, kind = (ln.split() + ["", "", ""])[:3]
        at = at.replace("\\040", " ")
        if (path == Path(at) or Path(at) in path.parents) and len(at) >= len(best[0]):
            best = (at, f"{kind} {source}")
    return best[1]


def check_storage(path, mounts="/proc/mounts") -> None:
    kind = filesystem(path, mounts)
    if any(k in kind.lower() for k in NOT_EXCLUSIVE):
        raise ValueError(f"{path} is on an object store mounted as a folder ({kind}), where two workers could claim the "
                         "same shard. Keep the queue on a local disk or an NFS share; the page files can stay there.")


def split_sites(shards: dict[str, int], sites: dict[str, float]) -> dict[str, list[str]]:
    """*shards* (name: its pages) shared out whole, aiming at pages in proportion to the sites' weights.  Not always the
    best split there is, and with few or very uneven shards a rough one, but no site is left without a shard while there
    are enough.  Shards of one size are spread over the whole list."""
    from fractions import Fraction
    if not all(0 < w <= 1e9 for w in sites.values()):      # (weights near a float's limit add up to infinity)
        raise ValueError("a site's share must be a number above 0, and at most a billion")
    total = sum(sites.values())
    share = {s: w / total for s, w in sites.items()}
    whole = sum(map(Fraction, sites.values()))
    want = {s: Fraction(w) / whole * sum(shards.values()) for s, w in sites.items()}       # exact, to compare by
    tries = []
    for size, order in ((dict.fromkeys(shards, 1), list(shards)), (shards, sorted(shards, key=lambda n: -shards[n]))):
        given = _deal(order, size, share)
        tries.append(given)
        given = {s: list(ns) for s, ns in given.items()}
        _even_out(given, shards, want)
        tries.append(given)
    # the first of equals: shards by number, as they came
    given = min(tries, key=lambda g: sum((sum(shards[n] for n in ns) - want[s]) ** 2 for s, ns in g.items()))
    where = {n: s for s, ns in given.items() for n in ns}
    return {s: [n for n in shards if where[n] == s] for s in sites}


def _deal(order: list[str], size: dict[str, int], share: dict[str, float]) -> dict[str, list[str]]:
    """Each shard in turn to the site furthest behind its share; the last are kept for the sites that have none."""
    given, got, dealt, without = {s: [] for s in share}, dict.fromkeys(share, 0), 0, list(share)
    for i, n in enumerate(order):
        dealt += size[n]
        site = max(without if len(order) - i <= len(without) else share, key=lambda s: share[s] * dealt - got[s])
        if not given[site]:
            without.remove(site)
        given[site].append(n)
        got[site] += size[n]
    return given


def _even_out(given: dict[str, list[str]], size: dict[str, int], want: dict, looks: int = 300) -> None:
    """Move shards of one size from a site to another, or swap two shards, while that brings the two nearer the pages
    they should have; at most *looks* pairs of sites are looked at.  Never takes a site's last shard."""
    from bisect import bisect_left
    over = {s: float(sum(size[n] for n in ns) - want[s]) for s, ns in given.items()}
    again = True
    while again:
        again = False
        order = sorted(given, key=over.get)
        for a, b in ((a, b) for a in reversed(order) for b in order if over[a] > over[b]):     # the furthest over first
            if not looks:
                return
            looks -= 1
            best = (over[a] - over[b]) / 2                 # pages that should go from a to b, exactly
            theirs = sorted(given[b], key=size.get)
            sizes = [size[n] for n in theirs]
            miss, mine, back = best, None, None            # how far from that, if nothing goes
            for x in given[a]:
                if len(given[a]) > 1 and abs(size[x] - best) < miss:
                    miss, mine, back = abs(size[x] - best), x, None
                k = bisect_left(sizes, size[x] - best)     # the shards nearest the size that should come back
                for y in range(max(0, k - 1), min(len(sizes), k + 1)):
                    if abs(size[x] - sizes[y] - best) < miss:
                        miss, mine, back = abs(size[x] - sizes[y] - best), x, theirs[y]
            if mine is None or best - miss < 1e-6 * max(1, best):                  # no more than rounding
                continue
            go = {mine}
            if back is None:                               # as many of that size as fit
                alike = [n for n in given[a] if size[n] == size[mine]]
                go = set(alike[:max(1, min(int(best / size[mine]), len(given[a]) - 1))])
            given[a] = [n for n in given[a] if n not in go] + ([back] if back is not None else [])
            given[b] = [n for n in given[b] if n != back] + sorted(go)
            gone = sum(size[n] for n in go) - (size[back] if back is not None else 0)
            over[a], over[b], again = over[a] - gone, over[b] + gone, True
            break


def create(path, shards: dict[str, list[str]], *, settings: list[str], profile: dict, max_tries: int = 3,
           source: str = "pages", sites: dict[str, float] | None = None) -> list["Queue"]:
    """A new queue at *path* (or, with *sites*, one per site below it): *shards* maps each name to its pages (paths
    below the input root), *settings* are the ``run`` options every worker uses, *profile* what they must resolve to."""
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"{path} exists and isn't empty")
    if max_tries < 1 or not shards or not all(shards.values()):
        raise ValueError("a queue needs shards with pages, and at least one try")
    parts = split_sites({n: len(ps) for n, ps in shards.items()}, sites) if sites else {"": list(shards)}
    empty = [s for s, ns in parts.items() if not ns]
    if empty:
        raise ValueError(f"no shards left for {', '.join(empty)}: use smaller shards")
    path.mkdir(parents=True, exist_ok=True)
    check_storage(path)
    out = []
    for site, names in parts.items():
        q = path / site
        for d in ["shards"] + [f"{st}/{x}" for st in STAGES for x in STATES]:
            (q / d).mkdir(parents=True)
        for n in names:
            (q / "shards" / f"{n}.txt").write_text("".join(p + "\n" for p in shards[n]), encoding="utf-8")
        (q / "pages.txt").write_text("".join(p + "\n" for n in names for p in shards[n]), encoding="utf-8")
        _write(q / "queue.json", dict(source=source, settings=list(settings), profile=profile, max_tries=max_tries,
                                      shards={n: len(shards[n]) for n in names}))      # last: now it is a queue
        out.append(Queue(q))
    if sites:                                              # for the last check, once every site's pages are together
        (path / "pages.txt").write_text("".join(p + "\n" for ps in shards.values() for p in ps), encoding="utf-8")
    return out


class Queue:
    def __init__(self, path):
        self.path = Path(path)
        conf = _read(self.path / "queue.json")
        if not conf:
            raise ValueError(f"{path} isn't a queue (no queue.json)")
        self.source, self.settings, self.profile = conf["source"], conf["settings"], conf["profile"]
        self.max_tries, self.shards = conf["max_tries"], conf["shards"]

    def _at(self, stage: str, state: str, name: str = "") -> Path:
        return self.path / stage / state / name

    def pages(self, name: str) -> list[str]:
        return (self.path / "shards" / f"{name}.txt").read_text(encoding="utf-8").splitlines()

    def tries(self, stage: str) -> Counter:
        return Counter(n.rsplit(".", 1)[0] for n in _names(self._at(stage, "tries")))

    def waiting(self, stage: str) -> list[str]:
        """Shards nobody has, least tried first."""
        gone = set().union(*(_names(self._at(stage, s)) for s in ("claims", "done", "failed")))
        tried = self.tries(stage)
        return sorted((n for n in self.shards if n not in gone), key=lambda n: (tried[n], n))

    def claim(self, stage: str, name: str, owner: str) -> dict | None:
        """The claim, or None when another worker has the shard or it is finished."""
        c = dict(shard=name, owner=owner, host=socket.gethostname(), pid=os.getpid(), started=_now(),
                 token=uuid.uuid4().hex)
        try:
            fd = os.open(self._at(stage, "claims", name), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o664)
        except FileExistsError:
            return None
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(c) + "\n")
            f.flush()
            os.fsync(f.fileno())
        # it may have been finished, and let go by a person, since the list was read: the claim then stays
        if any(_there(self._at(stage, s, name)) for s in ("done", "failed")):
            return None
        return c

    def holds(self, stage: str, c: dict) -> bool:
        return _read(self._at(stage, "claims", c["shard"])).get("token") == c["token"]

    def release(self, stage: str, c: dict) -> bool:
        """Let go of a shard without counting a try; False when the claim was taken away meanwhile."""
        if not self.holds(stage, c):
            return False
        self._at(stage, "claims", c["shard"]).unlink(missing_ok=True)
        return True

    def finish(self, stage: str, c: dict, **rec) -> bool:
        if not self.holds(stage, c):
            return False
        _write(self._at(stage, "done", c["shard"]), dict(c, finished=_now(), **rec))
        return True

    def fail_try(self, stage: str, c: dict, why: str) -> str:
        """Count a try: "retry" (let go), "failed" (that was the last one) or "lost" (no longer ours)."""
        if not self.holds(stage, c):
            return "lost"
        name = c["shard"]
        _write(self._at(stage, "tries", f"{name}.{c['token']}"), dict(c, finished=_now(), why=why))
        n = self.tries(stage)[name]
        if n >= self.max_tries:
            _write(self._at(stage, "failed", name), dict(shard=name, tries=n, why=why, finished=_now()))
            return "failed"                                # its claim stays, as a finished shard's does
        self._at(stage, "claims", name).unlink(missing_ok=True)
        return "retry"

    def running(self, stage: str) -> dict[str, dict]:
        """The shards being worked on, as far as the files say, and their claims."""
        out = {}
        over = _names(self._at(stage, "done")) | _names(self._at(stage, "failed"))
        for n in sorted(_names(self._at(stage, "claims")) - over):
            p = self._at(stage, "claims", n)
            try:
                made = p.stat().st_mtime
            except FileNotFoundError:                      # let go this moment
                continue
            out[n] = dict(dict(shard=n, owner="unknown", host="?", started=made, token=None), **_read(p))
        return out

    def reclaim(self, names=(), owner: str | None = None) -> list[tuple[str, dict, str]]:
        """Take shards from workers a person knows are dead: those *names*, or all that *owner* has.  Counts as a try.
        Returns (stage, claim, "retry" or "failed") for each."""
        out, left = [], set(names)
        for stage in STAGES:
            for n, c in self.running(stage).items():
                if n not in left and (owner is None or c["owner"] != owner):
                    continue
                left.discard(n)
                if c["token"] is None:                     # it died before it had written its name
                    c["token"] = uuid.uuid4().hex
                    _write(self._at(stage, "claims", n), c)
                out.append((stage, c, self.fail_try(stage, c, f"reclaimed from {c['owner']} on {c['host']}")))
        if left:
            raise ValueError(f"not being worked on: {', '.join(sorted(left))}")
        return out

    def retry(self, names=None) -> list[tuple[str, str]]:
        """Give failed shards (*names*, or all) their tries back.  Returns (stage, name) for each."""
        out, left = [], set(names or ())
        for stage in STAGES:
            for n in sorted(_names(self._at(stage, "failed"))):
                if names is not None and n not in left:
                    continue
                left.discard(n)
                for t in self._at(stage, "tries").glob(f"{n}.*"):
                    t.unlink(missing_ok=True)
                self._at(stage, "failed", n).unlink(missing_ok=True)
                self._at(stage, "claims", n).unlink(missing_ok=True)      # last: only now can it be taken
                out.append((stage, n))
        if left:
            raise ValueError(f"not failed: {', '.join(sorted(left))}")
        return out

    def status(self, stage: str) -> dict:
        """Shards and pages by state, pages an hour over the last six hours of work, and who holds what."""
        done = {n: _read(self._at(stage, "done", n)) for n in _names(self._at(stage, "done"))}
        failed = {n: _read(self._at(stage, "failed", n)) for n in _names(self._at(stage, "failed"))}
        running = {}
        for n, c in self.running(stage).items():
            log = self._at(stage, "logs", f"{n}.jsonl")
            ok, last = set(), None
            if log.exists():
                last = log.stat().st_mtime
                for ln in log.read_text(encoding="utf-8", errors="replace").splitlines():
                    try:
                        r = json.loads(ln)
                    except ValueError:                     # being written
                        continue
                    if r.get("status") == "ok":
                        ok.add(r.get("source"))
            running[n] = dict(owner=c["owner"], host=c["host"], started=c["started"], pages=self.shards.get(n, 0),
                              pages_done=len(ok), last_page=last)
        states = dict(done=done, failed=failed, running=running)
        states["waiting"] = [n for n in self.shards if not any(n in s for s in states.values())]
        out = dict(stage=stage, shards={k: len(v) for k, v in states.items()},
                   pages={k: sum(self.shards.get(n, 0) for n in v) for k, v in states.items()},
                   running=running, failed={n: r.get("why", "") for n, r in sorted(failed.items())}, pages_per_hour=None)
        recs = [r for r in done.values() if r.get("finished")]
        if recs:
            end = max(r["finished"] for r in recs)
            recs = [r for r in recs if r["finished"] > end - 6 * 3600]
            took = end - max(min(r["started"] for r in recs), end - 6 * 3600)
            if took > 0:
                out["pages_per_hour"] = round(sum(r.get("read", 0) for r in recs) / took * 3600)
        return out


def owner_name() -> str:
    """The Slurm job (and array task), else this host and process."""
    e = os.environ
    if e.get("SLURM_ARRAY_JOB_ID") and e.get("SLURM_ARRAY_TASK_ID"):
        return f"{e['SLURM_ARRAY_JOB_ID']}_{e['SLURM_ARRAY_TASK_ID']}"
    return e.get("SLURM_JOB_ID") or f"{socket.gethostname()}:{os.getpid()}"


def _cpus() -> int:
    """The CPUs this process may use, 16 at most."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:                                 # not Linux
        n = os.cpu_count() or 1
    return max(1, min(16, int(os.environ.get("SLURM_CPUS_PER_TASK") or n)))


def server_up(url: str, asks: int = 3, pause: float = 5) -> bool:
    """Whether the OCR server answers at all (any answer but a server error)."""
    import urllib.error
    import urllib.request
    for i in range(asks):
        if i:
            time.sleep(pause)
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/models", timeout=20):
                return True
        except urllib.error.HTTPError as e:
            if e.code < 500:
                return True
        except (OSError, ValueError):
            pass
    return False


#: What starts ``run``: a shell that leads its process group and, told to end, ends all of it at once.  ``run``'s own
#: processes (docTR's hold GPU memory) wouldn't notice that it died.
GUARD = ["/bin/sh", "-c", 'trap "kill -9 0" TERM; "$@" & wait $!', "sh"]


def _die_with_parent():
    """In the guard: told to end when the worker dies, even by SIGKILL (Linux)."""
    try:
        import ctypes
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)
    except Exception:  # noqa: BLE001 - not Linux
        pass


class Worker:
    """Takes shards of one stage until none is left (:meth:`work`)."""

    def __init__(self, queue: Queue, stage: str, *, outdir=None, input_root=None, crops=None, parquet=None,
                 options=(), server: str | None = None, stop_after: float | None = None, wait: float = 1800,
                 poll: float = 30, command=None, say=print):
        self.q, self.stage, self.outdir, self.root = queue, stage, outdir and Path(outdir), input_root
        self.crops, self.parquet = crops and Path(crops), parquet and Path(parquet)
        self.options, self.server, self.wait, self.poll, self.say = list(options), server, wait, poll, say
        self.deadline = None if stop_after is None else time.monotonic() + stop_after
        self.command = command or [sys.executable, "-c", "from newspaper_ocr.cli import entry; entry()", "run"]
        self.owner, self.stopping = owner_name(), False

    def stop(self, *_):
        """A signal handler: lets go of the shard in hand within seconds."""
        self.stopping = True

    # -- one shard -------------------------------------------------------------------------------------------------
    def _unsound(self, name: str) -> list[str]:
        """The shard's pages not written yet; one that is there but unsound loses its .json, so it is read again."""
        from newspaper_ocr.verify import _stem, check_page
        out = []
        for rel in self.q.pages(name):
            stem = _stem(rel)
            done = self.outdir / (stem + ".json")
            if done.exists():
                if not check_page(self.outdir, stem, rel)["problems"]:
                    continue
                done.unlink(missing_ok=True)
            out.append(rel)
        return out

    def _run(self, args: list[str]) -> int | None:
        """``newspaper-ocr run`` in a process group of its own; None when told to stop."""
        p = subprocess.Popen(GUARD + self.command + args, stdin=subprocess.DEVNULL, start_new_session=True,
                             preexec_fn=_die_with_parent)
        try:
            while not self.stopping:
                try:
                    return p.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
            return None
        finally:                                           # nothing of it may go on writing once the shard is let go
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(p.pid, sig)
                except (ProcessLookupError, PermissionError):
                    break
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass

    def _args(self, name: str, listing: Path) -> list[str]:
        a = [*self.q.settings, *self.options]
        if self.root is not None:
            a += ["--input-root", str(self.root)]
        if self.stage == "read" and self.crops:
            a += ["--from-crops", str(self.crops / f"{name}.parquet")]
        elif self.q.source == "parquet":
            a += ["--from-parquet", str(self.parquet / f"{name}.parquet")]
        else:
            listing.write_text("".join(f"{Path(self.root) / p}\n" for p in self.q.pages(name)), encoding="utf-8")
            a += ["--files-from", str(listing)]
        if self.stage == "layout":
            return a + ["--layout-only", "--crops-out", str(self.crops / f"{name}.parquet")]
        return a + ["--outdir", str(self.outdir), "--skip-existing",
                    "--log", str(self.q._at("read", "logs", f"{name}.jsonl"))]

    def _check(self, name: str) -> tuple[str | None, dict]:
        """What is wrong with the finished shard (None: nothing), and its totals."""
        pages = self.q.pages(name)
        if self.stage == "layout":
            import pyarrow.parquet as pq
            try:
                n = pq.ParquetFile(self.crops / f"{name}.parquet").metadata.num_rows
            except Exception as e:  # noqa: BLE001 - missing or broken
                return f"no crops: {type(e).__name__}", {}
            return (None if n == len(pages) else f"crops of {n} pages, not {len(pages)}"), {}
        from newspaper_ocr.verify import verify_jobs
        self.outdir.mkdir(parents=True, exist_ok=True)
        with open(self.q._at("read", "logs", f"{name}.verify.jsonl"), "w", encoding="utf-8") as report:
            t = verify_jobs(self.outdir, pages, report=report, jobs=_cpus(),       # the GPU waits for this
                            images=self.root if self.q.source == "pages" else None)
        return (f"{t['problems']} of {t['pages']} pages have problems" if t["problems"] else None), t

    def shard(self, c: dict) -> str:
        """Work on a claimed shard: "done", "retry", "failed", "lost", "stopped" or "server" (it is gone)."""
        name, code = c["shard"], 0
        if self.stage == "layout":
            todo = [] if (self.crops / f"{name}.parquet").exists() else self.q.pages(name)
        else:
            todo = self._unsound(name)
        if todo:
            with tempfile.TemporaryDirectory(prefix="nocr-queue-") as tmp:
                code = self._run(self._args(name, Path(tmp) / "pages.txt"))
        if code is None:
            return "stopped" if self.q.release(self.stage, c) else "lost"
        wrong, totals = self._check(name)
        if wrong is None:
            return "done" if self.q.finish(self.stage, c, pages=self.q.shards[name], read=len(todo),
                                           totals=totals) else "lost"
        if self.server and not server_up(self.server):
            self.q.release(self.stage, c)
            return "server"
        return self.q.fail_try(self.stage, c, f"{wrong} (run exited {code})")

    # -- all of them -----------------------------------------------------------------------------------------------
    def _take(self) -> tuple[dict | None, bool]:
        """The next shard, claimed, and whether some that can't be read yet may come from the layout workers."""
        waiting = self.q.waiting(self.stage)
        coming = False
        if self.stage == "read" and self.crops:
            ready = {n.removesuffix(".parquet") for n in _names(self.crops)} if self.crops.is_dir() else set()
            coming = bool(set(waiting) - ready - _names(self.q._at("layout", "failed")))
            waiting = [n for n in waiting if n in ready]
        for n in waiting:
            c = self.q.claim(self.stage, n, self.owner)
            if c is not None:
                return c, coming
        return None, coming

    def work(self) -> Counter:
        """Shards by how they ended here.  Raises RuntimeError when the worker, not a shard, is what fails."""
        ended, row, idle = Counter(), set(), None
        while not self.stopping:
            if self.deadline is not None and time.monotonic() > self.deadline:
                self.say("Time is up: taking no more shards.")
                break
            if self.server and not server_up(self.server):
                raise RuntimeError(f"the OCR server at {self.server} doesn't answer")
            c, coming = self._take()
            if c is None:
                if not coming:
                    break
                idle = idle or time.monotonic()
                if time.monotonic() - idle > self.wait:
                    self.say(f"No crops for {self.wait / 60:.0f} minutes: stopping. Are layout workers running?")
                    break
                time.sleep(self.poll)
                continue
            idle = None
            self.say(f"{time.strftime('%F %T')} {self.stage} {c['shard']} ({self.q.shards[c['shard']]} pages)")
            how = self.shard(c)
            ended[how] += 1
            self.say(f"{time.strftime('%F %T')} {self.stage} {c['shard']}: {how}, {_now() - c['started']:.0f} s")
            if how == "server":
                raise RuntimeError(f"the OCR server at {self.server} stopped answering")
            row = row | {c["shard"]} if how in ("retry", "failed") else set()
            if len(row) >= FAILS_IN_A_ROW:
                raise RuntimeError(f"{len(row)} shards in a row failed here: check this worker's output before another")
        return ended
