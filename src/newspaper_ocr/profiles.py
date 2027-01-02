"""Named, versioned settings for the scheme: one name sets every value, and each output records it.

``newsprint-2026`` is as-reocr's production scheme (``gated/METHODS_hfocr.md``): AS YOLO with boxes kept, ads read,
American Stories articles with their own headlines masked, 12-px grey crops, GLM-OCR on vLLM (MTP 2,
``--max-num-seqs 512``, 384 requests in flight), 1000-px bands, 250-px strip re-reads, the reply capped by crop area,
implausible text left out, print two boxes read left in one of them, docTR word positions
(fast_base inside the regions, the 1865-1870 reader pinned).  ``scale`` is the one value set per collection until
``auto`` is calibrated: 1 for Chronicling America's JP2s (words ~19 px tall), 2 for Dangerous Press (~15 px; type F1
against silver 0.803 -> 0.829).
"""
from __future__ import annotations

from dataclasses import KW_ONLY, asdict, dataclass, replace

RECO3 = "hf:NealCaren/doctr-crnn-chronam-1865-1870@46a36f39efc60db82d1a820b2bd68c86176e6946"


#: Settings that mean nothing without a server (not recorded with ``reader="local"``).
SERVER_SETTINGS = ("model", "concurrency", "mtp_tokens", "max_num_seqs", "gpu_memory_utilization")

#: Settings recorded only where they are on, or changed.
ADDED = ("furniture", "page_order", "join_boxes", "read_mastheads", "layout_model", "weak_boxes", "unsure", "long_s",
         "enlarge_stuck", "check_labels")


@dataclass(frozen=True)
class Profile:
    name: str
    version: str
    # the page image: a JPEG 2000 read at this reduce level (LoC JP2s at 1: ~3,850 px tall, as as-reocr read them)
    jp2_reduce: int = 1
    # layout and articles
    ads: bool = True
    mask: bool = True
    reach: float = 150
    pad: int = 12
    mask_neighbours: bool = True                # other regions whited out in a crop's pad (not its own box)
    # reading
    model: str = "glm-ocr"                      # the server's --served-model-name
    model_id: str = "zai-org/GLM-OCR"
    prompt: str = "Text Recognition:"
    scale: int | str = 1                        # or "auto": 2 when the page's words are under upscale_below_px tall
    upscale_below_px: float = 17
    measure_regions: int = 3                    # "auto": text height from docTR detection on the largest articles
    measure_per: str = "issue"                  # "issue": once per folder (a page's parent path), or "page"
    measure_method: str = "detection:articles"  # article regions only; word boxes >= 1.5x as wide as tall
    band: int = 1000
    overlap: int = 60
    small: int = 250
    small_overlap: int = 30
    concurrency: int = 384
    # serving (vllm serve)
    mtp_tokens: int = 2
    max_num_seqs: int = 512
    gpu_memory_utilization: float = 0.85
    # after reading
    markup: str = "plain"                       # "plain": GLM's markdown/LaTeX to plain text (raw read kept); "keep"
    foreign_scripts: str = "all"                # the page command's policy: "all", "cjk" or "none"
    trim_spill: bool = True                     # a heading's tail that is the first line of the region below: cut
    blank_descriptions: bool = False            # a picture described instead of transcribed: blanked ("described")
    _: KW_ONLY                                  # by name only from here: a setting before these was removed
    det_arch: str = "fast_base"
    reco_arch: str = RECO3
    word_scope: str = "regions"
    # added later
    span_headlines: bool = False                # a headline spans every column that starts right below it
    messages: bool = True                       # the model's messages ("The image provided is...") out, as check-alto
    reader: str = "server"                      # "server", or "local": the model in this process (recorded if local)

    furniture: bool = False                     # mastheads, running headers and page numbers read (recorded if so)
    page_order: bool = False                    # the page's heading first; a wide caption doesn't break the columns
    join_boxes: bool = False                    # boxes on the same print put together before the layout is made
    read_mastheads: bool = False                # mastheads and running headers read, not page numbers
    # another layout model with American Stories' labels; each recorded only where it is set
    layout_model: str = ""                      # its published name or its ONNX file ("": American Stories'; recorded with its sha256)
    weak_boxes: bool = False                    # its unsure boxes kept only where little is covered (as_yolo.WeakBoxes)
    repeats: bool = True                        # print two regions read left in one of them, as check-alto
    margins: bool = True                        # text read off a blank margin or a strip of the next page blanked
    # how unsure of its least sure 10 words GLM-OCR may be before a region is flagged "unsure" (0: not asked for; recorded
    # only where it is set), for `newspaper-ocr reread`
    unsure: float = 0.0
    long_s: bool = False                        # the old long s read as f ("fuch") back to s, on pages that show it
    enlarge_stuck: bool = False                 # where the model stuck on a table's dots, a second read at twice the size
    check_labels: bool = False                  # article or ad checked by the words in the box (label_check)

    def __post_init__(self):
        if self.reader not in ("server", "local"):
            raise ValueError(f'reader must be "server" or "local"; got {self.reader!r}')
        if not 0 <= self.unsure < float("inf") or (self.unsure and self.reader == "local"):
            raise ValueError(f'unsure must be a number, 0 or more, and needs reader="server"; got {self.unsure!r}')
        if not (self.scale == "auto" or (isinstance(self.scale, int) and not isinstance(self.scale, bool)
                                         and self.scale >= 1)):
            raise ValueError(f'scale must be a whole number >= 1 or "auto"; got {self.scale!r}')
        if self.measure_per not in ("issue", "page"):
            raise ValueError(f'measure_per must be "issue" or "page"; got {self.measure_per!r}')
        if isinstance(self.measure_regions, bool) or not isinstance(self.measure_regions, int) or self.measure_regions < 1:
            raise ValueError(f"measure_regions must be a whole number >= 1; got {self.measure_regions!r}")
        if self.markup not in ("plain", "keep"):
            raise ValueError(f'markup must be "plain" or "keep"; got {self.markup!r}')
        if self.foreign_scripts not in ("all", "cjk", "none"):
            raise ValueError(f'foreign_scripts must be "all", "cjk" or "none"; got {self.foreign_scripts!r}')

    def scale_for(self, word_heights) -> int:
        """The crop enlargement for a page: the profile's *scale*, or with ``"auto"`` 2 when the median height of the
        page's detected words (3+ characters) is under *upscale_below_px*, else 1.

        Provisional, from one collection on each side: Dangerous Press words are ~15 px (p90 20) and 2x crops gain
        2.6 points of type F1 for 24% more reading time; E15's 1865-1890 Chronicling America words are ~19 px (p10 18)
        and 2x gains 0.2 points of LoC dictionary words found for 2.2x the time.  17 px is the midpoint."""
        if self.scale != "auto":
            return self.scale
        import statistics
        hs = list(word_heights)
        return 2 if hs and statistics.median(hs) < self.upscale_below_px else 1

    def with_(self, **kw) -> "Profile":
        """The profile with some values changed (recorded as such: see :meth:`settings`)."""
        bad = set(kw) - set(asdict(self))
        if bad:
            raise ValueError(f"unknown profile settings {sorted(bad)}")
        return replace(self, **kw)

    def layout_model_id(self) -> str:
        """*layout_model* by name and content, or "" for the American Stories one."""
        if not self.layout_model:
            return ""
        from newspaper_ocr.detectors.as_yolo import layout_model_id
        return layout_model_id(self.layout_model)

    def settings(self) -> dict:
        """Every value, and which differ from the named profile's."""
        base = PROFILES.get(self.name)
        changed = {k: v for k, v in asdict(self).items() if base is not None and getattr(base, k) != v}
        out = dict(asdict(self), changed=changed)
        if self.layout_model:                              # not where it lies on this machine
            out["layout_model"] = self.layout_model_id()
            if "layout_model" in changed:
                changed["layout_model"] = out["layout_model"]
        # "reader" as it was before there was another; a server's own settings only where there is one
        for k in ("reader",) if self.reader == "server" else SERVER_SETTINGS:
            del out[k]
            changed.pop(k, None)
        for k in ADDED:                                    # nor these where they are off: every output would change
            if not out[k] and k not in changed:
                del out[k]
        return out

    def pipeline(self) -> dict:
        """The ``pipeline`` block of the site JSON."""
        extra = {}
        if self.check_labels:
            from newspaper_ocr import label_check
            extra = dict(label_check=dict(label_check.model().settings, model=label_check.model_id()))
        return dict(profile=self.name, version=self.version,
                    layout_model=(self.layout_model_id() or "American Stories YOLO") + " (newspaper-ocr AsYoloDetector)", ocr_model=self.model_id,
                    word_model=f"docTR {self.det_arch} + {self.reco_arch.split('@')[0].removeprefix('hf:')}",
                    settings=self.settings(), **extra)

    def alto_settings(self, scale: int | None = None) -> str:
        """One line for ALTO's ``processingStepSettings`` (*scale*: the page's, with ``"auto"``)."""
        s = self.settings()
        changed = ", ".join(f"{k}={v}" for k, v in s["changed"].items())
        used = f"{self.scale}x" if self.scale != "auto" else f"auto ({scale}x on this page)" if scale else "auto"
        return (f"Profile {self.name} ({self.version}): crops scaled {used}, {self.band}-px bands, "
                f"{self.small}-px strip re-reads, reply capped by crop area" + (f"; changed: {changed}" if changed else ""))

    def vllm_command(self, port: int = 8000, gpu_memory: float | None = None, servers: int = 1) -> str:
        """The ``vllm serve`` command the profile was measured with (vLLM 0.31+).  *gpu_memory* overrides its GPU
        memory share: with docTR on the same GPU, about 0.7 (and docTR capped near 0.2).  *servers*: processes that take in the
        requests and prepare the images; with one, an L40S waited for it."""
        return (f"vllm serve {self.model_id} --served-model-name {self.model} --port {port} "
                f"--speculative-config '{{\"method\": \"mtp\", \"num_speculative_tokens\": {self.mtp_tokens}}}' "
                f"--gpu-memory-utilization {gpu_memory or self.gpu_memory_utilization} --max-model-len 16384 "
                f"--max-num-seqs {self.max_num_seqs} --limit-mm-per-prompt '{{\"image\": 1}}'"
                + (f" --api-server-count {servers}" if servers > 1 else ""))


PROFILES = {
    # 2026-12-29: pad_frac 0.5, a tighter pad above and below low boxes, since removed (DP 47 silver pages: type F1
    # 0.8290 -> 0.8292, headlines doubling a neighbour's line 12.0% -> 8.5%); text heights for "auto" measured at layout.
    # 2026-12-29b: pad_frac off again: on chicago-defender-003 (447 pages) tight pads cut datelines mid-line and GLM
    # finished them with invented years ("March 21, 2014"): 31 dates later than the issue against 10.  Heights for
    # "auto" from docTR detection on the 3 largest articles, once per issue.
    # 2026-12-29c: mask_neighbours on: other regions whited out in a crop's 12-px pad.  DP 47 silver pages (2x):
    # type F1 0.8290 -> 0.8297, heading spills 42 -> 1; chicago-defender-003: spills 4,106 -> 44, dates later than
    # the issue 18 -> 14; E15 (1x): neutral (LoC dictionary words 0.8421 -> 0.8422, spills 5 -> 1).
    # 2026-12-30: foreign scripts handled as the page command does ("all": on a Latin-script page a region mostly in
    # a non-Latin script is blanked, stray characters are stripped), never ported from as-reocr before; on DP a
    # near-blank page read "1. 什么是区块链?" twenty times.
    # 2026-12-30b: markup "plain": GLM's markdown and LaTeX (**bold**, # headings, \frac, tables) converted as the
    # page command does; the scheme never had it (DP sample: **bold** on 1.9% of pages, LaTeX 0.9%).
    # 2026-12-30c: the model's messages removed while reading (check-alto's detection, after word placement; DP had
    # 7,903 such regions), and the heading-spill trim on (neighbour masking leaves ~1% of spill; the trim, with its
    # last-line guard, took 30 of 30 right).  Default output is now what the DP final pass makes.
    # 2026-12-30d: more kinds of message: "[Image of ...]" lines and invented reading exercises ("1. What is the purpose
    # of the image?"), rare on DP (~0.6 regions per 1,000 pages have the exercise).  The DP final pass
    # (5e1a980) is without them.
    # 2026-12-30e: layout boxes put right on images wider than tall, or under 1280 px both ways (#157); on other pages
    # nothing changes.
    # 2026-12-30g: a column too tall for the layout model to draw (75% of the page) is read to its end.  E15: 2.7%
    # of LoC's dictionary words were missed on 4 of 38 pages, whose columns stop three quarters of the way down.
    # 2026-12-30i: fewer lines read twice where a tall region's bands join (3 of 19 joins on Herald columns).
    # 2026-12-30j: a mostly foreign region with 5 or more different Latin-script words keeps them (on DP, 34 of 2,650
    # blanked regions had real words), and taking bold out no longer glues two words ("**Sunday**Rev.", 58 of 10,487).
    # 2026-12-30k: the "@" between two prices, which GLM reads as \textcircled ("$4.80@7.10", not "$4.807.10"); one more message of the model's.
    # 2026-12-30l: no "@" in lines of futures or beside "9 11-16"; more of the real ones ("63% @ 64%").
    # 2026-12-30m: nested heading marks ("# # News") go at once; "again**Hon.**John" and "us.***Miss" keep a space (704
    # joins on DP); a picture note the model wrote twice in a row goes whole.
    # 2026-12-30n: the second look at tall columns runs on a 896-px copy of the layout model, in half the time (boxes
    # move by a few px); a passage of 15+ words read twice goes though one word, not a number, was misread.
    # 2026-12-30o: a space also where "***" stood after an initial or before a one-letter word, an initial, a number or
    # a small letter ("N. J.***Mrs.", "Alexander.***I", "church.***11 a. m.").
    # 2026-12-30p: a price and the fraction that starts the next line stay apart ("$100 ½ Carats", not "$100½ Carats").
    # 2026-12-30q: the layout model looks at pages without most of the grey beside them (1280 x 1024, and 896 x 768 for
    # the second look), an eighth less work; boxes move by a few px.
    # 2026-12-30r: the model's line "I will not disclose the identity of the person ..." goes where docTR didn't see it.
    # 2026-12-30s: only the second look leaves the grey out; the first takes the full square again (more print was read
    # twice on pages of small ads).
    # 2026-12-30t: printed stars all stay where the model escaped them ("\*") or read an asterism as "*,*".
    # 2026-12-30u: a photograph described instead of read ("The image shows a street view ...") goes where docTR didn't
    # see it.
    # 2026-12-31: print that two regions read is left in one of them, in all three files, as check-alto does for the ALTO;
    # a heading keeps its words where they are lines of their own in the other region.  LoC's words aren't used for it.
    # 2026-12-31b: 80 numbers or more counting up by one ("1. 2. 3. ...") go where docTR didn't see them; a region with
    # more text than print of the page's size could fill is flagged "overfull".
    # 2026-12-31c: a tall region's bands are cut between two lines of print where there is a gap, so that no line is read
    # twice; elsewhere they overlap as before.
    # 2026-12-31d: mastheads and running headers are read (not page numbers), and stand before the page's columns
    # (NewsBench 0.979 -> 0.984); a read that is only a rule ("---") is no text.
    # 2026-12-31e: text read off a blank margin or a cut-off strip of the next page is blanked ("margin"); a headline
    # joins the leftmost of the columns level under it, and the page's heading is no column's headline.
    # 2027-01-01: the old long s read as f ("fuch") is s again, on pages that show it (before about 1810).
    # 2027-01-01b: a margin isn't blanked right under a heading that gave up its copy of the line below, nor a strip where
    # the long s was put back.
    # 2027-01-02: a printed "<" beside the model's HTML ("Children < 12 free") no longer cuts off the text after it.
    "newsprint-2026": Profile("newsprint-2026", "2027-01-02", read_mastheads=True, page_order=True, long_s=True),
    # newsprint-2026 for replacing the OCR of an NDNP batch (`newspaper-ocr ndnp`): the whole page is searched there,
    # so its masthead, headers and page numbers are read too.
    "ndnp-2026": Profile("ndnp-2026", "2027-01-02", furniture=True, long_s=True),
}


def get(name: str, **overrides) -> Profile:
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r}; known: {sorted(PROFILES)}")
    if "layout_model" in overrides:
        from newspaper_ocr.detectors.as_yolo import AMERICAN_STORIES, PUBLISHED_LAYOUT_MODELS
        model = str(overrides["layout_model"] or "")
        model = overrides["layout_model"] = "" if model == AMERICAN_STORIES else model
        # the published models need their weak boxes picked; another one gives every box unless that is asked for
        overrides.setdefault("weak_boxes", model in PUBLISHED_LAYOUT_MODELS)
    return PROFILES[name].with_(**overrides) if overrides else PROFILES[name]
