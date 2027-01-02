"""CLI entry point for newspaper-ocr."""
from __future__ import annotations
import sys
from pathlib import Path
import click


def _word_geometry(name, det_model, reco_model):
    """The Pipeline's word_geometry for the CLI options."""
    if name == "none":
        if det_model or reco_model:
            raise click.UsageError("--word-det-model and --word-reco-model need --word-geometry doctr "
                                   "or doctr-regions")
        return None
    if not (det_model or reco_model):
        return name
    from newspaper_ocr.word_geometry import DoctrWords
    kw = {k: v for k, v in (("det_arch", det_model), ("reco_arch", reco_model)) if v}
    return DoctrWords(scope="regions" if name == "doctr-regions" else "page", **kw)


def _build_pipeline(**options):
    """:func:`_make_pipeline`, with a missing package said without a traceback."""
    try:
        return _make_pipeline(**options)
    except ImportError as e:
        raise click.ClickException(str(e)) from e


def _make_pipeline(backend, detector, hole_fill_detector, output, model, model_dir, mode,
                    no_layout_processing, no_text_cleaning, spell_check, fallback, fallback_threshold,
                    no_residual, no_short_read_check, markup, foreign_scripts, word_geometry, no_long_s=False):
    """The Pipeline the CLI's options describe (shared by the page command and ``ndnp``)."""
    from newspaper_ocr import Pipeline

    # Build recognizer with mode
    from newspaper_ocr.recognizers import RECOGNIZERS
    import inspect
    rec_cls = RECOGNIZERS.get(backend)
    rec_kwargs = {}
    params = inspect.signature(rec_cls.__init__).parameters
    # --mode is line/region. Only Tesseract-style recognizers take it that
    # way; GLM-OCR's own `mode` picks api/local, so leave its default alone.
    if "mode" in params and params["mode"].default in ("line", "region"):
        rec_kwargs["mode"] = mode
    if model:
        # Route model arg to the right param
        if "model" in params:
            rec_kwargs["model"] = model
        elif "model_dir" in params:
            rec_kwargs["model_dir"] = model

    recognizer = rec_cls(**rec_kwargs)
    return Pipeline(
        detector=detector,
        hole_fill_detector=hole_fill_detector,
        recognizer=recognizer,
        output=output,
        model_cache_dir=model_dir,
        layout_processing=not no_layout_processing,
        text_cleaning=not no_text_cleaning,
        spell_check=spell_check,
        fallback=fallback,
        fallback_threshold=fallback_threshold,
        residual_ocr=False if no_residual else "auto",
        short_read_check=False if no_short_read_check else "auto",
        markup=markup,
        foreign_scripts=foreign_scripts,
        word_geometry=word_geometry,
        long_s=not no_long_s,
    )


#: Options that work beside --profile (in the page command and ``ndnp``); the profile settles the others.
_WITH_PROFILE = {"images", "profile_name", "server", "model", "output", "outdir", "rotate", "page_spec", "dpi", "files_from",
                 "shard", "skip_existing", "log_path", "input_root", "foreign_scripts", "no_long_s",
                 "batch_dir", "no_merge", "copy_rest"}


def _given(ctx) -> list:
    """The options typed on the command line."""
    typed = click.core.ParameterSource.COMMANDLINE
    return [p for p in ctx.command.params if ctx.get_parameter_source(p.name) is typed]


#: The way ``--backend glm-ocr`` read up to 0.16: DocLayout and the steps in pipeline.py.  Goes in the release after.
OLD_GLM = "glm-ocr-old"


def _route(profile_name, backend, server, glm_profile) -> tuple:
    """(profile or None, backend): ``--backend glm-ocr`` is the profile *glm_profile*, and :data:`OLD_GLM` what it was.
    Refuses the options a profile settles, and --server without one."""
    glm = profile_name is None and backend == "glm-ocr"
    if profile_name is not None or glm:
        clash = [p.opts[0] for p in _given(click.get_current_context())
                 if p.name not in _WITH_PROFILE and not (glm and p.name == "backend")]
        if clash and glm:
            raise click.UsageError(f"{', '.join(clash)} can't be used with --backend glm-ocr, which now reads as "
                                   f"--profile {glm_profile} does. In this release --backend {OLD_GLM} still reads "
                                   "the old way, with all its options.")
        if clash:
            raise click.UsageError(f"{', '.join(clash)} can't be used with --profile, which settles it.")
        if glm and server is None:
            click.echo(f"--backend glm-ocr now reads as --profile {glm_profile} does, with the model in this process; "
                       "it no longer looks for a server at localhost:8080 (give one with --server). "
                       f"The old way: --backend {OLD_GLM}.", err=True)
        return glm_profile if glm else profile_name, backend
    if server is not None:
        raise click.UsageError("--server needs --profile or --backend glm-ocr.")
    return None, "glm-ocr" if backend == OLD_GLM else backend


def _profile_pipeline(name, server, output="text", dpi=300):
    """The Pipeline for --profile (or --backend glm-ocr), its models loaded."""
    from newspaper_ocr import Pipeline, profiles
    if name not in profiles.PROFILES:
        raise click.BadParameter(f"unknown profile {name!r}; known: {', '.join(sorted(profiles.PROFILES))}",
                                 param_hint="--profile")
    if server is not None and not server.strip():
        raise click.BadParameter("it is empty", param_hint="--server")
    typed = [p.name for p in _given(click.get_current_context())]
    over = {k: click.get_current_context().params[k] for k in ("foreign_scripts", "model") if k in typed}
    if "model" in over and not server:                     # a Hub name or a folder here, the served name on a server
        over["model_id"] = over.pop("model")
    if "no_long_s" in typed:
        over["long_s"] = False
    pipe = Pipeline.from_profile(name, server=server, output=output, **over)
    if output == "alto":
        from newspaper_ocr.formatters.alto import AltoFormatter
        pipe.formatter = AltoFormatter(dpi=dpi, settings=pipe.profile.alto_settings())
    try:
        pipe.load()
    except ImportError as e:
        raise click.ClickException(str(e)) from e
    if not server:
        import torch
        if not torch.cuda.is_available():
            click.echo("Reading with GLM-OCR on the CPU: a page takes minutes. --server uses a GPU server.", err=True)
    return pipe


@click.command()
@click.argument("images", nargs=-1, type=click.Path(exists=True))
@click.option("--profile", "profile_name", default=None,
              help="Read pages with a named profile, as `newspaper-ocr run` does (newsprint-2026), instead of "
                   "--backend and --detector: GLM-OCR in this process, or on --server. Needs newspaper-ocr[run,glm-ocr]")
@click.option("--server", default=None,
              help="With --profile or --backend glm-ocr: the OCR server's OpenAI-compatible base URL (http://localhost:8000/v1)")
@click.option("--backend", "-b", default="tesseract",
              help="Recognition backend: tesseract, tesserocr, effocr, glm-ocr, "
                   "paddleocr-vl, mineru, mineru-vllm, mineru-http, openai, openrouter "
                   "(use --model to name the hosted model). glm-ocr reads as --profile newsprint-2026 does; "
                   "glm-ocr-old is how it read up to 0.16, for this release only")
@click.option("--detector", "-d", default="auto",
              help="Detection backend: auto (prefers doclayout_yolo, then paddlex, "
                   "then as_yolo), doclayout_yolo, paddlex, mineru, mineru-vllm, "
                   "mineru-http, as_yolo")
@click.option("--hole-fill-detector", default=None,
              help="Second detector whose boxes fill inked holes the main "
                   "detector missed (e.g. doclayout_yolo)")
@click.option("--output", "-o", default="text",
              help="Output format: text, json, hocr, alto (NDNP ALTO v2), html")
@click.option("--model", "-m", default=None,
              help="Custom model path (e.g., traineddata for Tesseract). With --profile or --backend glm-ocr: the "
                   "name the --server gives the model, or without one a Hugging Face name or a folder")
@click.option("--model-dir", default=None,
              help="Model cache directory")
@click.option("--mode", default="region",
              help="Recognition mode: line or region (default: region)")
@click.option("--no-layout-processing", is_flag=True,
              help="Disable reading order post-processing")
@click.option("--no-text-cleaning", is_flag=True,
              help="Disable dehyphenation and line-joining post-processing")
@click.option("--spell-check", is_flag=True, default=False,
              help="Enable SymSpell spell correction post-processing (off by default)")
@click.option("--fallback", default=None,
              help="Fallback recognizer for low-confidence lines (e.g. glm-ocr)")
@click.option("--fallback-threshold", default=70, type=float,
              help="Confidence threshold (0-100) below which fallback is used (default: 70)")
@click.option("--no-residual", is_flag=True,
              help="Disable the residual second pass (on by default for region recognizers)")
@click.option("--no-short-read-check", is_flag=True,
              help="Don't re-read boxes a region recognizer read short (on by default "
                   "when Tesseract is installed; extra reads on hosted APIs are billed)")
@click.option("--markup", default="plain", type=click.Choice(["plain", "raw"]),
              help="plain (default): strip HTML tables, LaTeX and Markdown from "
                   "VLM output; raw: keep the model's markup")
@click.option("--foreign-scripts", default="all", type=click.Choice(["all", "cjk", "none"]),
              help="Scripts treated as invented text on a Latin-script page. all "
                   "(default): CJK, Cyrillic, Hebrew, Arabic, Indic, Thai, Tibetan; "
                   "cjk: CJK only, for papers that print Hebrew/Yiddish, Cyrillic, "
                   "Arabic or Indic script; none: no script filtering (Greek is "
                   "never treated as foreign)")
@click.option("--no-long-s", is_flag=True,
              help="Leave the old long s as a region recognizer read it (\"fuch\"). By default it is put back "
                   "(\"such\") on pages that show it, before about 1810 (needs the [words] extra)")
@click.option("--word-geometry", default="none", type=click.Choice(["none", "doctr", "doctr-regions"]),
              help="Word boxes for region recognizers: doctr detects every word on the "
                   "page and lays the recognizer's words on them, and recovers text the "
                   "layout lost (needs the [words] extra); doctr-regions reads each layout "
                   "region on its own crop. Use with -o alto")
@click.option("--word-det-model", default=None,
              help="With --word-geometry doctr: docTR detection model, as an architecture "
                   "name, or a model in docTR's Hub format: a local directory or "
                   "hf:user/repo[@revision] "
                   "(default: db_resnet50)")
@click.option("--word-reco-model", default=None,
              help="With --word-geometry doctr: docTR recognition model, as for "
                   "--word-det-model (default: crnn_vgg16_bn)")
@click.option("--outdir", default=None,
              help="Output directory (default: stdout)")
@click.option("--rotate", default=0, type=click.Choice(["0", "90", "180", "270"]),
              help="PDF input: rotate each page clockwise before layout detection")
@click.option("--pages", "page_spec", default=None,
              help="PDF input: 1-based pages to read, e.g. 1-3,7 (default: all)")
@click.option("--dpi", default=300, type=int,
              help="PDF input: render resolution for pages with no embedded scan; with "
                   "-o alto, the page images' resolution for ALTO's 1/1200-inch units")
@click.option("--files-from", type=click.File("r"), default=None,
              help="Read input paths from this file, one per line ('-' for stdin)")
@click.option("--shard", default=None,
              help="Process only shard I of N inputs, as I/N (0-based), e.g. "
                   "$SLURM_ARRAY_TASK_ID/50")
@click.option("--skip-existing", is_flag=True,
              help="With --outdir: skip pages whose output file already exists")
@click.option("--log", "log_path", default=None, type=click.Path(),
              help="With --outdir: append one JSON line per page (status, seconds, "
                   "regions, chars, error) to this file")
@click.option("--input-root", default=None, type=click.Path(exists=True, file_okay=False),
              help="With --outdir: mirror input folders below this root under --outdir")
def main(images, profile_name, server, backend, detector, hole_fill_detector, output, model, model_dir, mode, no_layout_processing, no_text_cleaning, spell_check, fallback, fallback_threshold, no_residual, no_short_read_check, markup, foreign_scripts, no_long_s, word_geometry, word_det_model, word_reco_model, outdir, rotate, page_spec, dpi, files_from, shard, skip_existing, log_path, input_root):
    """OCR historical newspaper scans.

    Examples:
      newspaper-ocr page.jp2
      newspaper-ocr page.jp2 --backend tesserocr --output json
      newspaper-ocr *.jp2 --outdir results/ --output text
      newspaper-ocr page.jp2 --model news_gold_v2.traineddata
      newspaper-ocr issue.pdf --outdir results/   # one file per page
      newspaper-ocr --files-from pdfs.txt --shard 3/50 --outdir out/ \\
          --skip-existing --log out/log-3.jsonl     # one task of a job array
      newspaper-ocr ndnp BATCH_DIR --outdir NEW/   # re-OCR an NDNP batch
      newspaper-ocr --profile newsprint-2026 page.jp2   # with GLM-OCR and the newsprint settings
      newspaper-ocr run PAGES --outdir OUT/     # a named profile on a GPU server
                                                   # (newspaper-ocr ndnp --help)

    PDF inputs (needs newspaper-ocr[pdf]) are read page by page; with --outdir
    each page is saved as <stem>_p001.txt, <stem>_p002.txt, ...

    With --outdir the run is batch-safe: each page is written atomically, a
    failing page is logged and skipped rather than ending the run, and the exit
    status is 1 if any page failed.
    """
    profile_name, backend = _route(profile_name, backend, server, "newsprint-2026")
    pages = _parse_pages(page_spec) if page_spec else None
    images = list(images)
    if files_from is not None:
        images += [ln.strip() for ln in files_from if ln.strip()]
    if not images:
        raise click.UsageError("Give input files or --files-from.")
    if shard is not None:
        from newspaper_ocr.batch import shard_inputs
        images = shard_inputs(images, _parse_shard(shard))
    if (skip_existing or log_path or input_root) and not outdir:
        raise click.UsageError("--skip-existing, --log and --input-root need --outdir.")

    formatter = output
    if output == "alto" and profile_name is None:
        # ALTO measures in 1/1200 inch from the page image's resolution: a PDF page
        # rendered at --dpi is at that resolution; scans are taken as 300 dpi.
        from newspaper_ocr.formatters.alto import AltoFormatter
        formatter = AltoFormatter(dpi=dpi)
    pipe = _profile_pipeline(profile_name, server, output, dpi) if profile_name is not None else _build_pipeline(
        backend=backend, detector=detector, hole_fill_detector=hole_fill_detector, output=formatter,
        model=model, model_dir=model_dir, mode=mode, no_layout_processing=no_layout_processing,
        no_text_cleaning=no_text_cleaning, spell_check=spell_check, fallback=fallback,
        fallback_threshold=fallback_threshold, no_residual=no_residual, no_short_read_check=no_short_read_check,
        markup=markup, foreign_scripts=foreign_scripts, no_long_s=no_long_s,
        word_geometry=_word_geometry(word_geometry, word_det_model, word_reco_model))

    if outdir:
        from newspaper_ocr.batch import run_batch
        from newspaper_ocr.recognizers.server import ServerFailing

        def progress(record):
            page = f" p{record['page']}" if record["page"] else ""
            line = f"{record['status']:7} {record['seconds']:7.1f}s {record['source']}{page}"
            if record.get("error"):
                line += f"  {record['error']}"
            click.echo(line, err=True)

        try:
            summary = run_batch(
                pipe, images, outdir, output, pages=pages, rotate=int(rotate), dpi=dpi,
                skip_existing=skip_existing, log_path=log_path, input_root=input_root,
                on_page=progress,
            )
        except ServerFailing as e:
            raise click.ClickException(f"stopped: {e} (the pages written so far stay; --skip-existing goes on from them)") from e
        counts = ", ".join(f"{n} {k}" for k, n in sorted(summary.counts.items()))
        click.echo(f"Done in {summary.seconds:.0f}s: {counts or 'nothing to do'}", err=True)
        if summary.errors:
            sys.exit(1)
        return

    try:
        _print_pages(pipe, images, pages, int(rotate), dpi)
    except RuntimeError as e:                              # a page a profile couldn't read: said without a traceback
        from newspaper_ocr.recognizers.server import ServerFailing
        if profile_name is None and not isinstance(e, ServerFailing):
            raise
        raise click.ClickException(str(e)) from e


def _print_pages(pipe, images, pages, rotate: int, dpi: int) -> None:
    """Every page's output, printed."""
    for image_path in images:
        if Path(image_path).suffix.lower() == ".pdf":
            from newspaper_ocr.pdf import page_images

            count = _pdf_page_count(image_path)
            numbers = range(count) if pages is None else pages
            if any(n >= count for n in numbers):
                raise click.BadParameter(
                    f"{Path(image_path).name} has only {count} pages",
                    param_hint="--pages")
            images_iter = page_images(image_path, dpi=dpi, rotate=rotate,
                                      pages=numbers)
            for number, image in zip(numbers, images_iter):
                click.echo(f"=== {Path(image_path).name} page {number + 1} ===",
                           err=True)
                click.echo(pipe.run(image))
        else:
            click.echo(pipe.ocr(image_path))


def _parse_shard(spec: str) -> tuple[int, int]:
    """Turn ``I/N`` into ``(I, N)``, checking 0 <= I < N."""
    try:
        index, count = (int(x) for x in spec.split("/"))
        if not 0 <= index < count:
            raise ValueError
    except ValueError:
        raise click.BadParameter(f"invalid shard {spec!r}; use I/N with 0 <= I < N",
                                 param_hint="--shard")
    return index, count


def _pdf_page_count(path: str) -> int:
    from newspaper_ocr.pdf import _require_pymupdf

    with _require_pymupdf().open(path) as doc:
        return doc.page_count


def _parse_pages(spec: str) -> list[int]:
    """Turn a 1-based spec like ``1-3,7`` into zero-based page numbers."""
    numbers: list[int] = []
    try:
        for part in spec.split(","):
            first, dash, last = part.strip().partition("-")
            start = int(first)
            end = int(last) if dash else start
            if start < 1 or end < start:
                raise ValueError
            numbers.extend(range(start - 1, end))
    except ValueError:
        raise click.BadParameter(f"invalid page spec {spec!r}; use e.g. 1-3,7",
                                 param_hint="--pages")
    return numbers


@click.command(name="ndnp")
@click.argument("batch_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--outdir", required=True, type=click.Path(file_okay=False),
              help="Where the new batch goes (each new ALTO at its old relative path)")
@click.option("--profile", "profile_name", default=None,
              help="Read pages with a named profile (ndnp-2026) instead of --backend and --detector: GLM-OCR in this "
                   "process, or on --server. Needs newspaper-ocr[run,glm-ocr]")
@click.option("--server", default=None,
              help="With --profile or --backend glm-ocr: the OCR server's OpenAI-compatible base URL (http://localhost:8000/v1)")
@click.option("--backend", "-b", default="tesseract",
              help="Recognition backend, as for the page command (glm-ocr, which reads as --profile ndnp-2026 does, "
                   "reads best)")
@click.option("--detector", "-d", default="auto", help="Layout detector, as for the page command")
@click.option("--hole-fill-detector", default=None, help="Second detector filling inked holes")
@click.option("--model", "-m", default=None, help="Custom recognizer model")
@click.option("--model-dir", default=None, help="Model cache directory")
@click.option("--mode", default="region", help="Recognition mode: line or region")
@click.option("--markup", default="plain", type=click.Choice(["plain", "raw"]))
@click.option("--foreign-scripts", default="all", type=click.Choice(["all", "cjk", "none"]),
              help="Scripts treated as invented text (cjk or none for papers printing other scripts)")
@click.option("--no-long-s", is_flag=True, help="Leave the old long s as it was read (\"fuch\")")
@click.option("--word-geometry", default="doctr-regions", type=click.Choice(["doctr", "doctr-regions"]),
              help="How word boxes are found (needs the [words] extra)")
@click.option("--word-det-model", default=None, help="docTR detection model (name, directory or hf:repo)")
@click.option("--word-reco-model", default=None, help="docTR recognition model (name, directory or hf:repo)")
@click.option("--no-merge", is_flag=True,
              help="Don't add the old ALTO's dictionary words that have nothing of ours nearby")
@click.option("--copy-rest", is_flag=True,
              help="Copy the rest of the batch too and update its BagIt manifests and METS PREMIS, "
                   "so the output is a complete batch")
@click.option("--skip-existing", is_flag=True, help="Leave pages whose new ALTO already exists")
@click.option("--log", "log_path", default=None, type=click.Path(),
              help="Append one JSON line per page (status, seconds, words, merged, dpi)")
@click.option("--shard", default=None, help="Only shard I of N pages, as I/N (0-based)")
@click.option("--files-from", type=click.File("r"), default=None,
              help="Only the page images listed in this file (one path per line)")
@click.option("--dpi", type=float, default=None,
              help="The scans' resolution, used only for an old ALTO that gives no page size")
def ndnp(batch_dir, outdir, profile_name, server, backend, detector, hole_fill_detector, model, model_dir, mode, markup, foreign_scripts, no_long_s,
         word_geometry, word_det_model, word_reco_model, no_merge, copy_rest, skip_existing, log_path, shard,
         files_from, dpi):
    """Re-OCR an NDNP batch: a new ALTO file for every page, ready to reload.

    Each page image (*.jp2) with an ALTO file beside it is read again; the new
    ALTO keeps the old file's name, PHYSICAL_IMG_NR, units and page size
    (the resolution comes from the image and the old page size), and the old
    file's words we lack are added back. Pages without ALTO are skipped.

      newspaper-ocr ndnp batch_nc_foo_ver01/ --outdir new/ --backend glm-ocr --copy-rest
      newspaper-ocr ndnp batch_nc_foo_ver01/ --outdir new/ --profile ndnp-2026 --server http://localhost:8000/v1

    To reload into Open ONI: purge_batch, then load_batch.
    """
    from newspaper_ocr.ndnp import check_outdir, reocr_batch
    from newspaper_ocr.recognizers.server import ServerFailing
    profile_name, backend = _route(profile_name, backend, server, "ndnp-2026")
    part = _parse_shard(shard) if shard else None
    try:
        check_outdir(batch_dir, outdir)                    # before the models load
    except ValueError as e:
        raise click.UsageError(str(e)) from e
    pipe = _profile_pipeline(profile_name, server) if profile_name is not None else _build_pipeline(
        backend=backend, detector=detector, hole_fill_detector=hole_fill_detector, output="text",
        model=model, model_dir=model_dir, mode=mode, no_layout_processing=False, no_text_cleaning=False,
        spell_check=False, fallback=None, fallback_threshold=70, no_residual=False, no_short_read_check=False,
        markup=markup, foreign_scripts=foreign_scripts, no_long_s=no_long_s,
        word_geometry=_word_geometry(word_geometry, word_det_model, word_reco_model))

    def progress(rec):
        line = f"{rec['status']:16} {rec['seconds']:7.1f}s {rec['source']}"
        if rec.get("words") is not None:
            line += f"  {rec['words']} words, {rec['merged']} merged"
        if rec.get("error"):
            line += f"  {rec['error']}"
        click.echo(line, err=True)

    try:
        summary = reocr_batch(pipe, batch_dir, outdir, merge=not no_merge, skip_existing=skip_existing,
                              log_path=log_path, shard=part,
                              copy_rest=copy_rest, on_page=progress, dpi=dpi,
                              files=[ln.strip() for ln in files_from if ln.strip()] if files_from else None)
    except ServerFailing as e:
        raise click.ClickException(f"stopped: {e} (the pages written so far stay; --skip-existing goes on from them)") from e
    counts = ", ".join(f"{n} {k}" for k, n in sorted(summary.counts.items()))
    click.echo(f"Done in {summary.seconds:.0f}s: {counts or 'no pages'}; {summary.words} words written, "
               f"{summary.merged} merged from the old ALTO", err=True)
    for note in summary.notes:
        click.echo(f"Note: {note}", err=True)
    if summary.errors:
        sys.exit(1)


@click.command(name="check-alto")
@click.argument("src", type=click.Path(exists=True, file_okay=False))
@click.option("--outdir", required=True, type=click.Path(file_okay=False),
              help="Where the cleaned files go (each at its old relative path)")
@click.option("--log", "log_path", required=True, type=click.Path(dir_okay=False),
              help="Append one JSON line per page: the repeats removed and the suspect passages")
@click.option("--pattern", default="page_*.xml", show_default=True, help="Which files to check, by name")
@click.option("--min-run", default=None, type=click.IntRange(min=1),
              help="Flag this many words in a row with no detector match  [default: 12]")
@click.option("--shard", default=None, help="Only shard I of N files, as I/N (0-based)")
@click.option("--skip-existing", is_flag=True, help="Leave files already in the output folder")
def check_alto(src, outdir, log_path, pattern, min_run, shard, skip_existing):
    """Clean finished ALTO files: drop the model's messages and repeated text, list suspect lines.

    Works on files newspaper-ocr wrote, without the page images, a model or a
    GPU. What goes is what the model wrote about the image ("The image provided
    is too blurry ...") and text that overlapping blocks repeat; the log has
    every passage. The files under SRC are not changed, and suspect lines stay
    in the text: they are only listed in the log.

      newspaper-ocr check-alto site/ --outdir site-clean/ --log checks.jsonl
    """
    from newspaper_ocr.batch import shard_inputs
    from newspaper_ocr.page_checks import SUSPECT_RUN, check_files
    files = shard_inputs(sorted(Path(src).rglob(pattern)), _parse_shard(shard) if shard else None)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        try:
            t = check_files(files, src, outdir, min_run=min_run or SUSPECT_RUN, skip_existing=skip_existing, log=log)
        except ValueError as e:
            raise click.BadParameter(str(e), param_hint="--outdir")
    click.echo(f"{t['pages']} pages written, {t['skipped']} skipped, {t['errors']} errors; {t['messages']} words of "
               f"model messages and {t['repeated']} repeated words removed, {t['words']} words kept, {t['suspects']} suspect passages", err=True)
    if t["errors"]:
        sys.exit(1)


def _layout_model(ctx, param, value):
    """--layout-model: a published model's name, or a file that is there."""
    from newspaper_ocr.detectors.as_yolo import AMERICAN_STORIES, PUBLISHED_LAYOUT_MODELS
    if value is None or value == AMERICAN_STORIES or value in PUBLISHED_LAYOUT_MODELS:
        return value
    return click.Path(exists=True, dir_okay=False).convert(value, param, ctx)


@click.command(name="run")
@click.argument("pages", nargs=-1, type=click.Path(exists=True, dir_okay=False))
@click.option("--outdir", default=None, type=click.Path(file_okay=False),
              help="Where the page files go (not needed with --layout-only)")
@click.option("--profile", "profile_name", default="newsprint-2026", help="Named settings (newsprint-2026)")
@click.option("--server", default="http://localhost:8000/v1", help="The OCR server's OpenAI-compatible base URL")
@click.option("--reader", type=click.Choice(["server", "local"]), default=None,
              help="Where GLM-OCR runs: server (vLLM at --server, the default), or local (in this process, one crop at "
                   "a time: for a few pages on a machine without a server; needs newspaper-ocr[run,glm-ocr])")
@click.option("--scale", default=None,
              help='Enlarge crops this many times, or "auto" (2x when the page\'s words are under 17 px; overrides '
                   'the profile)')
@click.option("--concurrency", type=int, default=None, help="Requests in flight (overrides the profile)")
@click.option("--mask-neighbours/--no-mask-neighbours", default=None,
              help="White out other regions inside a crop's pad (not its own box), so a heading can't take in the "
                   "line below (newsprint-2026: on; overrides the profile)")
@click.option("--span-headlines/--no-span-headlines", default=None,
              help="A headline closes the stories above every column that starts right below it, even columns it "
                   "covers little of: for pages of stacked stories under centred headlines (overrides the profile)")
@click.option("--unsure", type=click.FloatRange(min=0), default=None,
              help="Flag a region \"unsure\" where GLM-OCR was guessing: over this much doubt in its least sure 10 words "
                   "(0: off; for `newspaper-ocr reread`)")
@click.option("--page-order/--no-page-order", default=None,
              help="Read the page's heading (name, date, and page number if read) before its columns, not between two of them "
                   "(newsprint-2026: on; overrides the profile)")
@click.option("--join-boxes/--no-join-boxes", default=None,
              help="Put together boxes that show the same print before the layout is made (off in the named profiles)")
@click.option("--read-mastheads/--no-read-mastheads", default=None,
              help="Read mastheads and running headers too, but not page numbers (newsprint-2026: on; overrides the profile)")
@click.option("--long-s/--no-long-s", default=None,
              help="Put back the old long s that was read as f (\"fuch\"), on pages that show it "
                   "(on in the named profiles)")
@click.option("--layout-model", callback=_layout_model, default=None,
              help="Another layout model: newsprint-layout (downloaded when first used), american-stories (the default), "
                   "or an ONNX file with American Stories' labels")
@click.option("--weak-boxes/--no-weak-boxes", default=None,
              help="Keep a layout model's unsure boxes only where little is covered: for newsprint-layout (on with it, "
                   "off with any other --layout-model)")
@click.option("--enlarge-stuck/--no-enlarge-stuck", default=None,
              help="Where the model got stuck writing a table's dots, read that part again at twice the size and take it if "
                   "it is clearly fuller (off in the named profiles)")
@click.option("--input-root", type=click.Path(exists=True, file_okay=False), default=None,
              help="Mirror the pages' folders below this one under --outdir")
@click.option("--files-from", type=click.File("r"), default=None, help="Page images listed in this file")
@click.option("--shard", default=None, help="Only shard I of N pages, as I/N (0-based)")
@click.option("--skip-existing", is_flag=True, help="Leave pages whose .json exists")
@click.option("--log", "log_path", default=None, type=click.Path(), help="Append one JSON line per page")
@click.option("--workers", type=int, default=None,
              help="Layout processes (default: the job's CPUs, SLURM_CPUS_PER_TASK or all, less 4)")
@click.option("--measure-workers", type=int, default=2,
              help="With --scale auto: processes measuring pages' text height (docTR on the CPU, ~3 GB each)")
@click.option("--pages-in-flight", "--pages-per-batch", "pages_in_flight", type=int, default=64,
              help="Pages between layout and written files at once (their crops stream to the server)")
@click.option("--gpu-threads", type=int, default=2, help="Threads for docTR work (word detection, placement, files)")
@click.option("--finish-workers", type=int, default=0,
              help="Processes for word placement and files (their Python work off this process; docTR stays here)")
@click.option("--doctr-workers", type=int, default=0,
              help="docTR processes, each with its own model, finishing pages whole (detection, placement, files); "
                   "about 4 per L40S beside vLLM, each capped by --doctr-gpu-fraction")
@click.option("--detect-workers", type=int, default=1,
              help="With --doctr-workers and --scale auto: docTR processes detecting words before reading")
@click.option("--finish-queue", type=int, default=128,
              help="Read pages waiting to be finished, at most (beyond --pages-in-flight being read; each holds its "
                   "page image and crops in memory)")
@click.option("--doctr-gpu-fraction", type=float, default=None,
              help="Cap docTR's share of the GPU's memory (sharing it with vLLM: about 0.2, vLLM at 0.7)")
@click.option("--vllm-memory", type=float, default=None,
              help="With --print-vllm-command: the server's GPU memory share (0.7 beside docTR)")
@click.option("--vllm-servers", type=click.IntRange(min=1), default=1,
              help="With --print-vllm-command: server processes that take in the requests (2 read 12% more pages an hour "
                   "on an L40S)")
@click.option("--no-words", is_flag=True, help="No docTR word positions (no GPU needed besides the server)")
@click.option("--image-source", default="", help="Prefix of each page's image_source in the site JSON (hf://user/repo/)")
@click.option("--layout-only", is_flag=True,
              help="CPU half only: layout and crops of the pages into --crops-out (no server, no GPU)")
@click.option("--crops-out", type=click.Path(dir_okay=False), default=None,
              help="With --layout-only: the crop shard to write (parquet; left alone if it exists)")
@click.option("--no-crop-images", is_flag=True,
              help="With --layout-only: store only the regions (not the crops, ~1.5 MB a page); the GPU job cuts the "
                   "crops from the page image")
@click.option("--from-crops", "from_crops", multiple=True, type=click.Path(exists=True, dir_okay=False),
              help="GPU half: read and finish the pages of these crop shards (repeat; --shard picks among them)")
@click.option("--from-parquet", "from_parquet", multiple=True, type=click.Path(exists=True, dir_okay=False),
              help="Read pages from Hugging Face image shards (an 'image' column of bytes and path; repeat; --shard "
                   "picks among them)")
@click.option("--alto-suffix", default=".alto.xml", help="ALTO file names: <page><suffix> (.xml for the DP site)")
@click.option("--print-vllm-command", is_flag=True, help="Print the profile's vllm serve command and exit")
def run_profile(pages, outdir, profile_name, server, reader, scale, concurrency, mask_neighbours, span_headlines, join_boxes, read_mastheads, long_s, layout_model, weak_boxes, enlarge_stuck, page_order, input_root,
           files_from, shard,
           skip_existing, log_path, workers, measure_workers, pages_in_flight, gpu_threads, finish_workers, doctr_workers,
           detect_workers, finish_queue, doctr_gpu_fraction, vllm_memory, vllm_servers, no_words,
           image_source, layout_only, crops_out, no_crop_images, from_crops, from_parquet, alto_suffix,
           print_vllm_command, unsure):
    """Read pages with a named profile against a GPU OCR server: site JSON, viewer word boxes and ALTO per page.

      vllm serve ...   # newspaper-ocr run --outdir x --print-vllm-command
      newspaper-ocr run pages/*.jp2 --outdir out/ --input-root pages/ --skip-existing --log out/log.jsonl
    """
    from newspaper_ocr import profiles as P
    if scale is not None and scale != "auto":
        try:
            scale = int(scale)
        except ValueError:
            raise click.BadParameter('a whole number or "auto"', param_hint="--scale") from None
    over = {k: v for k, v in dict(reader=reader, scale=scale, concurrency=concurrency,
                                  mask_neighbours=mask_neighbours,
                                  span_headlines=span_headlines,
                                  join_boxes=join_boxes, read_mastheads=read_mastheads, long_s=long_s,
                                  layout_model=layout_model, weak_boxes=weak_boxes, enlarge_stuck=enlarge_stuck,
                                  page_order=page_order, unsure=unsure).items() if v is not None}
    try:
        prof = P.get(profile_name, **over)
    except ValueError as e:                                # settings that don't go together
        raise click.UsageError(str(e)) from e
    if prof.reader == "local":                             # options that would be left unused without a word
        no = {"server", "concurrency", "print_vllm_command", "vllm_memory", "vllm_servers"}
        if not doctr_workers:                              # it would hold GLM-OCR, in this process, to the cap too
            no.add("doctr_gpu_fraction")
        clash = [p.opts[0] for p in _given(click.get_current_context()) if p.name in no]
        if clash:
            raise click.UsageError(f"{', '.join(clash)} can't be used with --reader local: there is no server"
                                   + (" (and --doctr-gpu-fraction needs --doctr-workers)."
                                      if "--doctr-gpu-fraction" in clash else "."))
    if print_vllm_command:
        click.echo(prof.vllm_command(gpu_memory=vllm_memory, servers=vllm_servers))
        return
    from newspaper_ocr.detectors import as_yolo
    if not from_crops and prof.layout_model in as_yolo.PUBLISHED_LAYOUT_MODELS:
        try:                                               # once, here: each layout worker finds it in the cache
            as_yolo._published_layout_model(prof.layout_model)
        except FileNotFoundError as e:
            raise click.ClickException(str(e)) from e
    import os
    if workers is None:
        cpus = int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 8)
        workers = max(1, cpus - 4)
    if not from_crops and workers:                         # layout runs here: will it fit the job's memory?
        from newspaper_ocr.runner import LAYOUT_WORKER_GB, MEASURE_WORKER_GB
        need = workers * LAYOUT_WORKER_GB + (max(1, measure_workers) * MEASURE_WORKER_GB if prof.scale == "auto" else 0)
        limit = os.environ.get("SLURM_MEM_PER_NODE")       # MB
        if limit and need > 0.9 * int(limit) / 1024:
            click.echo(f"Warning: {workers} layout workers (~{LAYOUT_WORKER_GB:g} GB each)"
                       + (f" and {max(1, measure_workers)} measurement workers (~{MEASURE_WORKER_GB:g} GB each)"
                          if prof.scale == "auto" else "")
                       + f" need ~{need:.0f} GB; the job has {int(limit) / 1024:.0f} GB. Use fewer --workers.",
                       err=True)
    if doctr_gpu_fraction is not None and not doctr_workers:      # docTR in this process
        import torch
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(doctr_gpu_fraction)
    from newspaper_ocr.runner import run, write_crops
    pages = list(pages) + ([ln.strip() for ln in files_from if ln.strip()] if files_from else [])
    if layout_only:
        if not crops_out or bool(pages) == bool(from_parquet):
            raise click.UsageError("--layout-only needs --crops-out and either page images or --from-parquet.")
        stats = {}
        try:
            counts = write_crops(pages, crops_out, prof, input_root=input_root,
                                 shard=_parse_shard(shard) if shard else None, workers=workers,
                                 parquet=list(from_parquet) or None, crop_images=not no_crop_images,
                                 measure_workers=measure_workers, stats=stats)
        except RuntimeError as e:
            click.echo(f"Layout failed: {e}", err=True)
            sys.exit(1)
        click.echo(f"Layout done: " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items()))
                   + (f"; waited {stats.get('wait_layout_s', 0):.0f}s for layout, "
                      f"{stats.get('wait_measure_s', 0):.0f}s for {stats.get('measurements', 0)} measurements"
                      if stats else ""), err=True)
        return
    if not outdir:
        raise click.UsageError("--outdir is needed (except with --layout-only).")
    if sum(map(bool, (pages, from_crops, from_parquet))) != 1:
        raise click.UsageError("Give one of: page images (or --files-from), --from-crops, --from-parquet.")

    def progress(rec):
        line = f"{rec['status']:6} {rec.get('seconds', 0):6.1f}s {rec['source']}"
        if rec.get("error"):
            line += f"  {rec['error']}"
        click.echo(line, err=True)

    summary = run(pages, outdir, prof, server, input_root=input_root, skip_existing=skip_existing, log_path=log_path,
                  shard=_parse_shard(shard) if shard else None, pages_in_flight=pages_in_flight, workers=workers,
                  gpu_threads=gpu_threads, finish_workers=finish_workers, doctr_workers=doctr_workers,
                  detect_workers=detect_workers, finish_queue=finish_queue, doctr_gpu_fraction=doctr_gpu_fraction,
                  crops=list(from_crops) or None, parquet=list(from_parquet) or None, alto_suffix=alto_suffix,
                  measure_workers=measure_workers,
                  words=None if no_words else "auto", on_page=progress, image_source=image_source)
    counts = ", ".join(f"{n} {k}" for k, n in sorted(summary.counts.items()))
    click.echo(f"Done in {summary.seconds:.0f}s: {counts or 'nothing to do'}; {summary.regions} regions, "
               f"{summary.dup_tokens} duplicate words removed", err=True)
    if summary.errors:
        sys.exit(1)


@click.command(name="fix")
@click.argument("site", type=click.Path(exists=True, file_okay=False))
@click.option("--trim-spill/--no-trim-spill", default=True,
              help="Cut a heading's tail that is the first line of the region below (default on)")
@click.option("--descriptions", is_flag=True, help="Blank picture descriptions (status 'described')")
@click.option("--messages", is_flag=True,
              help="Remove the model's messages (\"The image provided is too blurry...\") and photographs it described, from "
                   "all three files: a region that was only a message is blanked (status 'message')")
@click.option("--plain", "--markup", "markup", is_flag=True,
              help="Convert GLM's markdown and LaTeX to plain text (raw read kept); regions whose word and ALTO "
                   "tokens can't be aligned to the plain text are reported, not rewritten")
@click.option("--foreign-scripts", "foreign", is_flag=True,
              help="Blank regions mostly in a non-Latin script on a Latin-script page (status 'foreign_script'); "
                   "regions with a few stray characters are reported, not rewritten")
@click.option("--dry-run", is_flag=True, help="Count and report, write nothing")
@click.option("--report", type=click.Path(dir_okay=False), default=None, help="Append one JSON line per change")
@click.option("--shard", default=None, help="Only shard I of N pages, as I/N (0-based): shards can run at once, "
                                            "each with its own --report and --summary-json")
@click.option("--summary-json", type=click.Path(dir_okay=False), default=None,
              help="Write the counts here as JSON, once every page is done (the summary line goes to stderr)")
def fix_site(site, trim_spill, descriptions, messages, markup, foreign, dry_run, report, shard, summary_json):
    """Fix pages already written (site JSON, words.json and pixel ALTO, kept consistent): heading spill and picture
    descriptions, as the profile's trim_spill and blank_descriptions do while reading."""
    import json
    from newspaper_ocr.fixes import fix_tree
    for name, f in (("--summary-json", summary_json), ("--report", report)):
        if f and Path(f).suffix == ".json" and Path(site).resolve() in Path(f).resolve().parents:
            raise click.UsageError(f"{name} can't be a .json file inside SITE: shards running at once would count it "
                                   "as a page and miss others.")
        if f:
            Path(f).resolve().parent.mkdir(parents=True, exist_ok=True)
    if summary_json:                                       # an earlier run's must not pass for this one's
        Path(summary_json).unlink(missing_ok=True)
    counts = fix_tree(Path(site), trim=trim_spill, describe=descriptions, dry_run=dry_run, report=report,
                      foreign=foreign, markup=markup, messages=messages,
                      shard=_parse_shard(shard) if shard else None)
    if summary_json:
        Path(summary_json).write_text(json.dumps(dict(counts, site=str(site), shard=shard, dry_run=dry_run)) + "\n",
                                      encoding="utf-8")
    click.echo(", ".join(f"{v} {k}" for k, v in counts.items()) + (" (dry run)" if dry_run else ""), err=True)


@click.command(name="reread")
@click.argument("site", type=click.Path(exists=True, file_okay=False), required=False)
@click.option("--images", type=click.Path(exists=True, file_okay=False), default=None,
              help="The run's --input-root: the page images")
@click.option("--server", default="http://localhost:8001/v1", show_default=True, help="The second model's server")
@click.option("--model-id", default=None, help="The model it serves, for the record and --print-vllm-command (default: "
                                               "LightOnOCR-3-4B)")
@click.option("--prompt", default="", help="Text sent with each image (LightOnOCR takes none)")
@click.option("--unsure", type=click.FloatRange(min=0), default=None,
              help="Read regions with more doubt than this again (default: those `run --unsure` flagged)")
@click.option("--concurrency", type=click.IntRange(min=1), default=128, show_default=True, help="Requests in flight")
@click.option("--workers", type=click.IntRange(min=1), default=32, show_default=True, help="Pages in hand at once")
@click.option("--shard", default=None, help="Only shard I of N pages, as I/N (0-based)")
@click.option("--dry-run", is_flag=True, help="Read and count, change no page")
@click.option("--log", "log_path", type=click.Path(dir_okay=False), default=None, help="Append one JSON line per page")
@click.option("--print-vllm-command", is_flag=True, help="Print the second model's vllm serve command and exit")
def reread(site, images, server, model_id, prompt, unsure, concurrency, workers, shard, dry_run, log_path, print_vllm_command):
    """Read the regions GLM-OCR was unsure of again with a second model, and keep only the words it or the word detector read too."""
    from newspaper_ocr import second_reader as S
    from newspaper_ocr.recognizers.server import ServerFailing
    model_id = model_id or S.MODEL_ID
    if print_vllm_command:
        click.echo(S.vllm_command(model_id))
        return
    if not site or not images:
        raise click.UsageError("give SITE and --images")
    reader = S.SecondReader(server, prompt=prompt, concurrency=concurrency)
    try:
        counts = S.reread_tree(site, images, reader, model_id, unsure=unsure, workers=workers, dry_run=dry_run,
                               shard=_parse_shard(shard) if shard else None, log_path=log_path)
    except ServerFailing as e:
        raise click.ClickException(f"stopped: {e} (the pages done so far stay; run it again to go on)") from e
    click.echo(", ".join(f"{v} {k}" for k, v in counts.items()) + (" (dry run)" if dry_run else ""), err=True)
    if counts["unanswered"]:
        click.echo(f"{server} didn't answer for {counts['unanswered']} regions; run it again to try those", err=True)
    if counts["errors"] or counts["unanswered"]:              # an answer cut off only leaves its region as it was
        sys.exit(1)


@click.command(name="verify")
@click.argument("site", type=click.Path(exists=True, file_okay=False))
@click.option("--expected", type=click.File("r"), default=None,
              help="The pages that should be there, one image path per line, relative to the run's --input-root "
                   "(default: the pages found, which can't show a page with no files)")
@click.option("--images", type=click.Path(exists=True, file_okay=False), default=None,
              help="The run's --input-root: a page without files whose image can't be decoded is counted as "
                   "unreadable, not as a problem")
@click.option("--unreadable", type=click.File("r"), default=None, help="Pages known to have no usable image, listed "
                                                                       "as in --expected")
@click.option("--against", type=click.Path(exists=True, file_okay=False), default=None,
              help="Compare with this tree instead: the same pages' regions, words, flags and late dates in each")
@click.option("--shard", default=None, help="Only shard I of N pages, as I/N (0-based)")
@click.option("--jobs", type=click.IntRange(min=1), default=1, show_default=True,
              help="Check in this many processes (a page takes about a quarter of a second)")
@click.option("--report", type=click.Path(dir_okay=False), default=None,
              help="Write one JSON line per page (with --against: per page whose late dates differ)")
def verify_tree(site, expected, images, unreadable, against, shard, jobs, report):
    """Check the pages the scheme wrote under SITE; print the totals as JSON. Exits 1 if any page has a problem.

    Each page needs its site JSON, words.json and ALTO, all parsing, with one page size and every word inside the
    page. Late dates are counted, not judged: most are real, so compare two readings of the same pages (--against).

      newspaper-ocr verify out/ --expected pages.txt --images pages/ --report verify.jsonl
    """
    import json
    from newspaper_ocr.verify import compare, verify, verify_jobs
    if images and expected is None:
        raise click.UsageError("--images needs --expected.")
    if against and (images or unreadable):
        raise click.UsageError("--against takes neither --images nor --unreadable.")
    if jobs > 1 and (against or shard):
        raise click.UsageError("--jobs can't be used with --against or --shard.")
    lines = lambda f: [ln.strip() for ln in f if ln.strip()]
    pages = lines(expected) if expected is not None else None
    part = _parse_shard(shard) if shard else None
    if report:
        Path(report).resolve().parent.mkdir(parents=True, exist_ok=True)
    out = open(report, "w", encoding="utf-8") if report else None
    try:
        t = (compare(site, against, pages, part, out) if against else
             verify_jobs(site, pages, images=images, unreadable=lines(unreadable) if unreadable else (), report=out,
                         jobs=jobs) if jobs > 1 else
             verify(site, pages, images=images, unreadable=lines(unreadable) if unreadable else (), shard=part,
                    report=out))
    except ValueError as e:
        raise click.UsageError(str(e))
    finally:
        if out:
            out.close()
    click.echo(json.dumps(t))
    if t["of"] and not t["pages"] and not t.get("unsound"):
        click.echo("No pages in this shard.", err=True)    # more shards than pages: nothing wrong
        return
    if against:
        if not t["pages"]:
            click.echo("No sound page is in both trees.", err=True)
            sys.exit(1)
    elif t["problems"] or not t["pages"]:
        click.echo(f"{t['problems']} of {t['pages']} pages have problems" if t["pages"] else "No pages to check.",
                   err=True)
        sys.exit(1)


#: Their names before #140.
scheme, scheme_fix = run_profile, fix_site


def entry():
    """The ``newspaper-ocr`` command: ``ndnp`` re-OCRs a batch, ``run`` reads pages with a profile on a GPU server,
    ``queue`` shares a large run out to many GPUs, ``fix`` and ``check-alto`` clean finished files, ``reread`` checks
    doubtful regions with a second model, ``verify`` checks a finished tree; anything else OCRs pages."""
    from newspaper_ocr.queue_cli import queue
    # a page image literally named like a subcommand in the current folder is still a page
    sub = {"ndnp": ndnp, "check-alto": check_alto, "run": run_profile, "fix": fix_site, "verify": verify_tree,
           "queue": queue, "reread": reread}
    old = {"scheme": "run", "scheme-fix": "fix"}           # their names before #140
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name in old and not Path(name).is_file():
        click.echo(f"newspaper-ocr {name} is now newspaper-ocr {old[name]}; the old name still works for now.",
                   err=True)
        name = old[name]
    if name in sub and not Path(sys.argv[1]).is_file():
        sub[name](args=sys.argv[2:], prog_name=f"newspaper-ocr {name}")
    else:
        main()
