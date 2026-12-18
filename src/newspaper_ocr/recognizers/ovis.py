from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from newspaper_ocr import _ovis, repetition
from newspaper_ocr.labels import PICTURE_LABELS
from newspaper_ocr.models import Region
from newspaper_ocr.recognizers.base import RegionRecognizer


class OvisOcr3Recognizer(RegionRecognizer):
    """OvisOCR3 region reading, companion to
    :class:`~newspaper_ocr.detectors.ovis.OvisOcr3Detector`.

    Regions the detector already read (``engine == "ovis"``) keep their text,
    checked for runaway repetition like any read (a looped block is truncated,
    ``status="repetition"``, so the recovery ladder can re-read it).
    Everything else with an image is read with OvisOCR3's plain-OCR prompt:
    hole-fill boxes from a second detector, and picture or short-read re-reads
    when those are turned on.  Picture regions are left empty here.

    Both of those passes are **off by default** for OvisOCR3 (``picture_reads``
    and ``short_reads`` are False, so the pipeline's ``"auto"`` skips them).  On
    NewsBench (19 pages) each lowered the score: given a photo, OvisOCR3's
    plain-OCR prompt describes it ("The image contains a black and white
    photograph of a house...") instead of returning nothing, and the short-read
    re-reads added text on the dense broadsheets.  ``Pipeline(read_pictures=True,
    short_read_check=True)`` still turns them on.

    Needs only an OpenAI-compatible OvisOCR3 server (``OVIS_SERVER_URL``); see
    :mod:`newspaper_ocr._ovis`.
    """

    mode = "region"
    #: Pictures aren't read by default: OvisOCR3 describes a photo instead of
    #: returning nothing.
    picture_reads = False
    #: The page call already read each block in context; the pipeline's
    #: automatic short-read re-reads cost accuracy on NewsBench.
    short_reads = False

    def __init__(self, server_url: str | None = None, model: str = _ovis.DEFAULT_MODEL,
                 max_tokens: int = 8192, workers: int = 8, timeout: float = 1800.0,
                 repetition_min_len: int = repetition.MIN_LEN,
                 repetition_min_reps: int = repetition.MIN_REPS,
                 client: _ovis.OvisClient | None = None, **kwargs):
        self.client = client or _ovis.OvisClient(server_url, model, timeout)
        self.model = getattr(self.client, "model", model)   # plain attribute: part of cache keys
        self.max_tokens = max_tokens
        self.workers = workers
        self.repetition_min_len = repetition_min_len
        self.repetition_min_reps = repetition_min_reps

    def recognize(self, region: Region) -> Region:
        return self.recognize_regions(None, [region])[0]

    def recognize_regions(self, page_image: Image.Image | None,
                          regions: list[Region]) -> list[Region]:
        """Keep the detector's reads; read the rest of *regions* concurrently."""
        todo = []
        for r in regions:
            if r.engine == "ovis" and (r.text or "").strip():
                # The page call's read gets the same loop check as a crop read; a
                # flag from the detector (chunked_partial: the read was cut off) stays.
                if repetition.is_runaway(r.text, self.repetition_min_len, self.repetition_min_reps):
                    r.text_primary = r.text
                    r.text = repetition.truncate_runaway(r.text, self.repetition_min_len)
                    r.status = "repetition"
                elif r.status not in ("chunked_partial",):
                    r.status = "ok"
            elif r.label in PICTURE_LABELS or r.image is None:
                r.text, r.status = r.text or "", "ok"
            else:
                todo.append(r)
        if todo:
            with ThreadPoolExecutor(self.workers) as pool:
                list(pool.map(self._read, todo))
        return regions

    def _read(self, region: Region) -> None:
        try:
            reply = self.client.chat(region.image, _ovis.PLAIN_OCR_PROMPT, self.max_tokens)
        except Exception:
            region.text, region.status = "", "error"
            return
        text = reply.text.strip()
        if reply.truncated or repetition.is_runaway(text, self.repetition_min_len,
                                                    self.repetition_min_reps):
            region.text_primary = text
            region.text = repetition.truncate_runaway(text, self.repetition_min_len)
            region.status = "repetition"
        else:
            region.text, region.status = text, "ok"
