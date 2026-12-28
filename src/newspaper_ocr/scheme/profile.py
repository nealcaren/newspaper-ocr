"""Named, versioned settings for the scheme: one name sets every value, and each output records it.

``newsprint-2026`` is as-reocr's production scheme (``gated/METHODS_hfocr.md``): AS YOLO with boxes kept, ads read,
American Stories articles with their own headlines masked, 12-px grey crops, GLM-OCR on vLLM (MTP 2,
``--max-num-seqs 512``, 384 requests in flight), 1000-px bands, 250-px strip re-reads, the reply capped by crop area,
implausible text left out, duplicates removed against LoC's words where a page has them, docTR word positions
(fast_base inside the regions, the 1865-1870 reader pinned).  ``scale`` is the one value set per collection until
``auto`` is calibrated: 1 for Chronicling America's JP2s (words ~19 px tall), 2 for Dangerous Press (~15 px; type F1
against silver 0.803 -> 0.829).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

RECO3 = "hf:NealCaren/doctr-crnn-chronam-1865-1870@46a36f39efc60db82d1a820b2bd68c86176e6946"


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
    # reading
    model: str = "glm-ocr"                      # the server's --served-model-name
    model_id: str = "zai-org/GLM-OCR"
    prompt: str = "Text Recognition:"
    scale: int = 1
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
    duplicates: str = "loc"                     # "loc" (pages with LoC ALTO), "detected" (docTR words) or "off"
    det_arch: str = "fast_base"
    reco_arch: str = RECO3
    word_scope: str = "regions"

    def with_(self, **kw) -> "Profile":
        """The profile with some values changed (recorded as such: see :meth:`settings`)."""
        bad = set(kw) - set(asdict(self))
        if bad:
            raise ValueError(f"unknown profile settings {sorted(bad)}")
        return replace(self, **kw)

    def settings(self) -> dict:
        """Every value, and which differ from the named profile's."""
        base = PROFILES.get(self.name)
        changed = {k: v for k, v in asdict(self).items() if base is not None and getattr(base, k) != v}
        return dict(asdict(self), changed=changed)

    def pipeline(self) -> dict:
        """The ``pipeline`` block of the site JSON."""
        return dict(profile=self.name, version=self.version,
                    layout_model="American Stories YOLO (newspaper-ocr AsYoloDetector)", ocr_model=self.model_id,
                    word_model=f"docTR {self.det_arch} + {self.reco_arch.split('@')[0].removeprefix('hf:')}",
                    settings=self.settings())

    def alto_settings(self) -> str:
        """One line for ALTO's ``processingStepSettings``."""
        s = self.settings()
        changed = ", ".join(f"{k}={v}" for k, v in s["changed"].items())
        return (f"Profile {self.name} ({self.version}): crops scaled {self.scale}x, {self.band}-px bands, "
                f"{self.small}-px strip re-reads, reply capped by crop area" + (f"; changed: {changed}" if changed else ""))

    def vllm_command(self, port: int = 8000) -> str:
        """The ``vllm serve`` command the profile was measured with (vLLM 0.31+)."""
        return (f"vllm serve {self.model_id} --served-model-name {self.model} --port {port} "
                f"--speculative-config '{{\"method\": \"mtp\", \"num_speculative_tokens\": {self.mtp_tokens}}}' "
                f"--gpu-memory-utilization {self.gpu_memory_utilization} --max-model-len 16384 "
                f"--max-num-seqs {self.max_num_seqs} --limit-mm-per-prompt '{{\"image\": 1}}'")


PROFILES = {
    "newsprint-2026": Profile("newsprint-2026", "2026-12-28"),
}


def get(name: str, **overrides) -> Profile:
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r}; known: {sorted(PROFILES)}")
    return PROFILES[name].with_(**overrides) if overrides else PROFILES[name]
