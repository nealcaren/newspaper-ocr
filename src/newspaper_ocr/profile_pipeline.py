"""A named profile behind the :class:`~newspaper_ocr.pipeline.Pipeline` interface: ``Pipeline.from_profile(...)`` and
``newspaper-ocr --profile NAME PAGES``.

A page goes through the same steps as in ``newspaper-ocr run`` (:mod:`newspaper_ocr.runner`), one page at a time in this
process, and comes out as a :class:`~newspaper_ocr.models.PageLayout` for any of the formatters.
"""
from __future__ import annotations

import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from newspaper_ocr.pipeline import Pipeline

INSTALL = 'pip install "newspaper-ocr[run,glm-ocr]"'


class ProfilePipeline(Pipeline):
    """Reads pages with the profile *name*.  GLM-OCR runs in this process, or on *server* (a base URL).

    ``detector``, ``words`` and ``reader`` may be set before the first page to use other ones; what is None is made
    from the profile by :meth:`load`.  Only :class:`Pipeline`'s page methods work here (``run``, ``ocr``,
    ``ocr_batch``, ``ocr_pdf``, ``analyze``): it has no recognizer, fallback or cleaning steps of its own.
    """

    def __init__(self, name: str = "newsprint-2026", *, server: str | None = None, output="text", **settings):
        from newspaper_ocr import profiles
        from newspaper_ocr.formatters import FORMATTERS
        if "reader" in settings:
            raise ValueError("give server=URL to read on a server; without it the model runs in this process")
        if server is not None and not server.strip():
            raise ValueError("server is empty: give its base URL, or None to read in this process")
        unused = [k for k in profiles.SERVER_SETTINGS if k in settings]
        if server is None and unused:
            raise ValueError(f"{', '.join(unused)} need a server")
        self.profile = profiles.get(name, reader="server" if server else "local", **settings)
        self.server = server
        self.formatter = FORMATTERS.get(output)() if isinstance(output, str) else output
        self.detector = self.words = self.reader = None
        self._made = set()                                 # which of them load() made
        self._recent = deque(maxlen=500)                   # the last regions' reads: failed or not

    def __getstate__(self):                                # loaded models stay here: a copy loads its own
        return {**self.__dict__, **dict.fromkeys(self._made), "_made": set(), "_recent": deque(maxlen=500)}

    def __setstate__(self, state):
        self.__dict__.update(state)

    def load(self) -> None:
        """Make and load the models now (the first page does it otherwise), so that a missing one shows at once."""
        from newspaper_ocr.runner import _OomRetry
        if self.reader is None:
            if self.profile.reader == "local":
                from newspaper_ocr.recognizers.local import LocalReader
                try:
                    reader = LocalReader.of(self.profile)
                except ImportError as e:
                    raise ImportError(f"{self.profile.name} without a server needs GLM-OCR: {INSTALL}") from e
                reader._load()
            else:
                from newspaper_ocr.recognizers.server import ServerReader
                reader = ServerReader.of(self.profile, self.server)
            self.reader = reader
            self._made.add("reader")
        if self.words is None:
            from newspaper_ocr.word_geometry import DoctrWords
            p = self.profile
            words = DoctrWords(det_arch=p.det_arch, reco_arch=p.reco_arch, scope=p.word_scope)
            try:
                words._load()
            except ImportError as e:
                raise ImportError(f"{p.name} needs docTR: {INSTALL}") from e
            self.words = _OomRetry(words)
            self._made.add("words")

    def analyze(self, image):
        """A page (a path, or an open image) read, in the pixels of the image given.  Raises RuntimeError when its
        layout failed, or more than one of its regions and the reader's ``max_error_share`` (5%) of them could not be
        read; up to that, failed regions have status ``error``.  Raises :class:`~.recognizers.server.ServerFailing`,
        which stops a batch, when over that share of the last 500 regions failed (from 20 on), as ``run`` does."""
        from newspaper_ocr import runner
        self.load()
        full = self._load_image(image)
        source = Path(image) if isinstance(image, (str, Path)) else full
        p = runner.prepare(source, self.profile, self.detector)
        if p.error:
            raise RuntimeError(f"layout failed: {p.error}")
        name = source.name if isinstance(source, Path) else "page"
        reads = self._read(p, name)
        out, _ = runner.finish(p, reads, self.profile, self.words, name=Path(name).stem, page_path=name, file_name=name)
        return _at_size(out["layout"], full)

    def _read(self, p, name: str) -> list:
        from newspaper_ocr import runner
        from newspaper_ocr.recognizers.server import ServerFailing
        auto = self.profile.scale == "auto"
        p.scale = self.profile.scale
        if auto:                                           # as run does: measured, or else from the page's words
            runner._measure_here(p, self.profile, {})
            if p.text_height is None:
                boxes = [g.bbox.to_tuple() for a in p.articles for g in a]
                p.words = (self.words(runner.load_page(p.source, self.profile), regions=boxes, outside=False)
                           if boxes else [])
                p.scale = self.profile.scale_for([d.y1 - d.y0 for d in p.words if len(d.text) >= 3])
            else:
                h = p.text_height
                p.scale = self.profile.scale_for([] if h != h else [h])
        with ThreadPoolExecutor(max(1, self.reader.concurrency)) as ex:
            reads = self.reader.read_all([c.jpeg for c in p.crops], ex, [p.scale] * len(p.crops) if auto else None,
                                         max_error_share=1.0)
        failed, share = sum(r.failed for r in reads), self.reader.max_error_share
        self._recent.extend(r.failed for r in reads)
        up = f": is the server at {self.server} up?" if self.server else ""
        if len(self._recent) >= 20 and sum(self._recent) > share * len(self._recent):
            n, bad = len(self._recent), sum(self._recent)
            self._recent.clear()                           # a later try, with the server back, starts afresh
            raise ServerFailing(f"{bad} of the last {n} regions could not be read{up}")
        if failed == len(reads) or failed > max(1, share * len(reads)):
            if failed:
                raise RuntimeError(f"{'no region' if failed == len(reads) else f'{failed} of {len(reads)} regions'} "
                                   f"could {'' if failed == len(reads) else 'not '}be read{up}")
        if failed:
            logging.getLogger(__name__).warning("%s: %d of %d regions could not be read", name, failed, len(reads))
        return reads


def _at_size(layout, image):
    """*layout* moved to *image*'s pixels: a JPEG 2000 is read at a reduced size (the profile's ``jp2_reduce``)."""
    fx, fy = image.width / layout.width, image.height / layout.height
    layout.image, layout.width, layout.height = image, image.width, image.height
    if (fx, fy) != (1, 1):
        seen = set()
        for b in (x.bbox for r in layout.regions for x in (r, *r.lines, *(w for ln in r.lines for w in ln.words))):
            if id(b) not in seen:                          # a box may be shared
                seen.add(id(b))
                b.x0, b.x1 = min(image.width, round(b.x0 * fx)), min(image.width, round(b.x1 * fx))
                b.y0, b.y1 = min(image.height, round(b.y0 * fy)), min(image.height, round(b.y1 * fy))
    return layout
