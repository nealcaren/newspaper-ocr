"""``newspaper-ocr queue``: share a large ``run`` out to many GPUs (:mod:`.workqueue`)."""
from __future__ import annotations

import json
import signal
import sys
import time
from pathlib import Path, PurePosixPath

import click

from newspaper_ocr import workqueue as W

#: ``run`` options the queue gives itself.
OWN = {"pages", "outdir", "input_root", "files_from", "shard", "skip_existing", "log_path", "layout_only", "crops_out",
       "from_crops", "from_parquet", "print_vllm_command", "vllm_memory", "vllm_servers"}
#: ``run`` options that say how a machine works, not what it writes: each worker's own, never the queue's.
MACHINE = {"server", "concurrency", "workers", "measure_workers", "pages_in_flight", "gpu_threads", "finish_workers",
           "doctr_workers", "detect_workers", "finish_queue", "doctr_gpu_fraction", "no_crop_images"}


def _run_options(args, allowed=None, refused=(), hint="") -> dict:
    """The ``run`` options in *args*, by name, checked as ``run`` would."""
    from newspaper_ocr.cli import _given, run_profile
    ctx = run_profile.make_context("run", list(args))
    typed = [p for p in _given(ctx) if ctx.params.get(p.name) not in (None, ())]
    bad = [p.opts[0] for p in typed if p.name in OWN or p.name in refused
           or allowed is not None and p.name not in allowed]
    if bad:
        raise click.UsageError(f"{', '.join(bad)} can't be given here{hint}.")
    return {p.name: ctx.params[p.name] for p in typed}


def _profile_id(opts: dict) -> dict:
    """What makes two machines write the same: the profile, its version and the layout model's content."""
    from newspaper_ocr import profiles as P
    prof = P.get(opts.get("profile_name", "newsprint-2026"),
                 **({"layout_model": opts["layout_model"]} if opts.get("layout_model") else {}))
    return dict(name=prof.name, version=prof.version, layout_model=prof.layout_model_id())


def _open(path) -> W.Queue:
    try:
        return W.Queue(path)
    except ValueError as e:
        raise click.UsageError(str(e)) from e


@click.group(name="queue")
def queue():
    """Share a large run out to many GPUs, each worker taking the next shard nobody has.

    \b
      newspaper-ocr queue init Q --files-from pages.txt -- --scale 2
      newspaper-ocr queue layout Q --input-root pages/ --crops crops/ -- --workers 8       # CPU jobs, as many as you like
      newspaper-ocr queue work Q --input-root pages/ --crops crops/ --outdir out/ -- --doctr-workers 4     # one per GPU
      newspaper-ocr queue status Q

    What follows -- is given to `newspaper-ocr run`: at init what every worker must do the same, at layout and work
    how that machine does it. A shard is done only when `verify` finds all its pages sound.
    """


@queue.command()
@click.argument("path", type=click.Path(file_okay=False))
@click.argument("settings", nargs=-1, type=click.UNPROCESSED)
@click.option("--files-from", type=click.File("r"), default=None,
              help="The pages, one image path per line, below the workers' --input-root (as verify --expected)")
@click.option("--from-parquet", multiple=True, type=click.Path(exists=True, dir_okay=False),
              help="Image shards instead (as run --from-parquet; repeat): each is a shard of the queue")
@click.option("--pages-per-shard", type=click.IntRange(min=1), default=2000, show_default=True,
              help="Each shard starts `run` anew (a minute or more before its first page), so not too few; a dead "
                   "worker's shard waits for a person, so not too many")
@click.option("--max-tries", type=click.IntRange(min=1), default=3, show_default=True,
              help="Then a shard is failed, and left for a person")
@click.option("--site", "sites", multiple=True, metavar="NAME=SHARE",
              help="Split the shards between machines that share no storage, a queue for each in PATH/NAME, "
                   "with about this share of the pages (repeat: "
                   "--site longleaf=2 --site azure=1)")
def init(path, settings, files_from, from_parquet, pages_per_shard, max_tries, sites):
    """Make the queue PATH from a list of pages. SETTINGS (after --) are `run` options for every worker."""
    from newspaper_ocr import profiles as P
    from newspaper_ocr.runner import _clashes, parquet_rels, rel_stem
    opts = _run_options(settings, refused=MACHINE, hint=" at init (the queue gives it itself, or each worker does)")
    if (files_from is None) == (not from_parquet):
        raise click.UsageError("Give --files-from or --from-parquet.")
    if from_parquet:
        shards = {Path(p).stem: parquet_rels([p]) for p in from_parquet}
        if len(shards) < len(from_parquet):
            raise click.UsageError("Two parquet shards have the same name.")
    else:
        pages = [str(PurePosixPath(ln.strip())) for ln in files_from if ln.strip()]
        size = max(5, len(str(len(pages) // pages_per_shard)))
        shards = {f"s{i // pages_per_shard:0{size}d}": pages[i:i + pages_per_shard]
                  for i in range(0, len(pages), pages_per_shard)}
    share = {}
    for s in sites:
        name, _, w = s.partition("=")
        try:
            share[name] = float(w or 1)
            if not 0 < share[name] < float("inf") or not name.replace("-", "").replace("_", "").isalnum() \
                    or name == "shards":
                raise ValueError
        except ValueError:
            raise click.BadParameter(f"{s!r}: use NAME=SHARE, a plain name and a number", param_hint="--site") from None
    try:
        clash = _clashes([rel_stem(p, ".") for ps in shards.values() for p in ps],
                         opts.get("alto_suffix", ".alto.xml"))
        if clash:
            raise ValueError(f"{len(clash)} pages' output files would overwrite another's (e.g. {clash[0]})")
        P.get(opts.get("profile_name", "newsprint-2026"),   # settings `run` would refuse, before there is a queue
              **{k: opts[k] for k in ("reader", "unsure", "stop_loops") if opts.get(k) is not None})
        made = W.create(path, shards, settings=list(settings), profile=_profile_id(opts), max_tries=max_tries,
                        source="parquet" if from_parquet else "pages", sites=share or None)
    except ValueError as e:
        raise click.UsageError(str(e)) from e
    for q in made:
        click.echo(f"{q.path}: {len(q.shards)} shards, {sum(q.shards.values())} pages", err=True)


def _worker(stage, path, options, input_root, parquet, stop_after, **kw):
    q = _open(path)
    given = _run_options(options, allowed=MACHINE | {"layout_model"},
                         hint=": it belongs in the queue's settings, the same for every worker")
    opts = dict(_run_options(q.settings), **given)
    mine = _profile_id(opts)
    if mine != q.profile:
        raise click.UsageError(f"this machine would read with {mine}, the queue was made for {q.profile}: install the "
                               "same newspaper-ocr (and give the same --layout-model)")
    if q.source == "pages" and input_root is None:
        raise click.UsageError("--input-root is needed: the queue's pages are paths below it.")
    if q.source == "parquet" and parquet is None and not (stage == "read" and kw.get("crops")):
        raise click.UsageError("--parquet is needed: the folder with this queue's image shards.")
    try:
        W.check_storage(q.path)
    except ValueError as e:
        raise click.UsageError(str(e)) from e
    server = None
    if stage == "read" and opts.get("reader") != "local":
        server = opts.get("server", "http://localhost:8000/v1")
    w = W.Worker(q, stage, input_root=input_root, parquet=parquet, options=options, server=server,
                 stop_after=None if stop_after is None else stop_after * 3600,
                 say=lambda t: click.echo(t, err=True), **kw)
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, w.stop)
    try:
        ended = w.work()
    except RuntimeError as e:
        raise click.ClickException(str(e)) from e
    click.echo("Worker finished: " + (", ".join(f"{n} {k}" for k, n in sorted(ended.items())) or "nothing to take"),
               err=True)
    if w.stopping:
        sys.exit(143)


_COMMON = [
    click.argument("path", type=click.Path(exists=True, file_okay=False)),
    click.argument("options", nargs=-1, type=click.UNPROCESSED),
    click.option("--input-root", type=click.Path(exists=True, file_okay=False), default=None,
                 help="Where this machine keeps the page images"),
    click.option("--parquet", type=click.Path(exists=True, file_okay=False), default=None,
                 help="Where this machine keeps the image shards (a queue made with --from-parquet)"),
    click.option("--stop-after", type=float, default=None, metavar="HOURS",
                 help="Take no new shard after this long (the job's time limit less the time a shard takes)")]


def _common(f):
    for d in reversed(_COMMON):
        f = d(f)
    return f


@queue.command()
@_common
@click.option("--crops", type=click.Path(file_okay=False), required=True, help="Where the crop shards go")
def layout(path, options, input_root, parquet, stop_after, crops):
    """Lay out pages (CPU only) until no shard is left. OPTIONS (after --) are this machine's: --workers 8."""
    Path(crops).mkdir(parents=True, exist_ok=True)
    _worker("layout", path, options, input_root, parquet, stop_after, crops=crops)


@queue.command()
@_common
@click.option("--outdir", type=click.Path(file_okay=False), required=True, help="Where the page files go")
@click.option("--crops", type=click.Path(file_okay=False), default=None,
              help="Read only shards whose crops the layout workers have put here (default: lay pages out here too, "
                   "which takes about 32 CPUs a GPU)")
@click.option("--wait", type=float, default=30, show_default=True, metavar="MINUTES",
              help="With --crops: give up the GPU after this long without crops to read")
def work(path, options, input_root, parquet, stop_after, outdir, crops, wait):
    """Read shards until none is left: one worker, beside its own OCR server, per GPU. OPTIONS (after --) are this
    machine's: --server http://localhost:8001/v1 --doctr-workers 4 --doctr-gpu-fraction 0.07."""
    q = _open(path)
    note, here = q.path / "read" / "outdir", str(Path(outdir).resolve())
    if not note.exists():
        W._write(note, here + "\n")
    elif note.read_text(encoding="utf-8").strip() != here:
        raise click.UsageError(f"this queue's pages go to {note.read_text(encoding='utf-8').strip()} (if that is the "
                               f"same folder under another name, change {note})")
    _worker("read", path, options, input_root, parquet, stop_after, outdir=outdir, crops=crops, wait=wait * 60)


def _ago(t) -> str:
    if t is None:
        return "never"
    m = max(0, time.time() - t) / 60
    return f"{m:.0f} min ago" if m < 120 else f"{m / 60:.1f} h ago"


def _held(name, r) -> str:
    return (f"  {name}  held by {r['owner']} on {r['host']} since "
            f"{time.strftime('%F %H:%M', time.localtime(r['started']))} ({_ago(r['started'])})")


@queue.command()
@click.argument("path", type=click.Path(exists=True, file_okay=False))
@click.option("--json", "as_json", is_flag=True, help="Everything, as JSON on stdout")
def status(path, as_json):
    """What is done, running, failed and waiting, how fast it goes, and who holds each running shard."""
    q = _open(path)
    both = {s: q.status(s) for s in W.STAGES}
    if as_json:
        click.echo(json.dumps(both))
        return
    for stage, t in both.items():
        if stage == "layout" and not (t["shards"]["done"] or t["shards"]["running"] or t["shards"]["failed"]):
            continue                                       # laid out where it is read
        rate, left = t["pages_per_hour"], t["pages"]["waiting"] + t["pages"]["running"]
        click.echo(f"{stage}: " + ", ".join(f"{t['shards'][k]} {k} ({t['pages'][k]} pages)"
                                            for k in ("done", "running", "failed", "waiting"))
                   + (f"; {rate} pages an hour" if rate else "")
                   + (f", about {left / rate:.1f} h left" if rate and left else ""))
        for n, r in t["running"].items():
            click.echo(_held(n, r) + ("" if stage == "layout" else f", {r['pages_done']} of {r['pages']} pages read, "
                                                                   f"last {_ago(r['last_page'])}"))
        for n, why in t["failed"].items():
            click.echo(f"  {n}  FAILED: {why}")
    a, b = both["layout"], both["read"]
    if a["shards"]["waiting"] and a["shards"]["done"]:
        ready = a["shards"]["done"] - b["shards"]["done"] - b["shards"]["running"] - b["shards"]["failed"]
        click.echo(f"{max(0, ready)} shards laid out and not yet read"
                   + (": the GPUs may be waiting on layout, so more layout workers would help" if ready <= 0 else ""))


@queue.command()
@click.argument("path", type=click.Path(exists=True, file_okay=False))
@click.argument("shards", nargs=-1)
@click.option("--owner", default=None, help="Every shard this worker holds (a Slurm job id, or host:pid)")
def reclaim(path, shards, owner):
    """Take shards from a worker you know is dead, so another can have them. With neither SHARDS nor --owner, lists
    who holds what.

    Check first that it is dead (`sacct -j ID`, or the machine itself): nothing here can tell, and two workers on one
    shard waste a GPU. It counts as one of the shard's tries.
    """
    q = _open(path)
    if not shards and owner is None:
        for stage in W.STAGES:
            for n, c in q.running(stage).items():
                click.echo(f"{stage}{_held(n, c)}")
        return
    try:
        out = q.reclaim(shards, owner)
    except ValueError as e:
        raise click.UsageError(str(e)) from e
    for stage, c, how in out:
        click.echo(f"{stage} {c['shard']}: taken from {c['owner']} on {c['host']}, "
                   + {"retry": "waiting again", "failed": "failed (that was its last try)",
                      "lost": "let go by the worker itself meanwhile"}[how])
    if not out:
        raise click.ClickException(f"{owner} holds nothing")


@queue.command()
@click.argument("path", type=click.Path(exists=True, file_okay=False))
@click.argument("shards", nargs=-1)
@click.option("--all", "every", is_flag=True, help="Every failed shard")
def retry(path, shards, every):
    """Give failed shards their tries back, once what was wrong is put right. Sound pages aren't read again."""
    if bool(shards) == every:
        raise click.UsageError("Name the shards, or give --all.")
    try:
        for stage, n in _open(path).retry(None if every else shards):
            click.echo(f"{stage} {n}: waiting again")
    except ValueError as e:
        raise click.UsageError(str(e)) from e
