"""Read region crops with GLM-OCR in this process, for machines without an OCR server (``newspaper-ocr run --reader
local``).

:class:`LocalReader` reads as :class:`~newspaper_ocr.recognizers.server.ServerReader` does (the same crops, bands, reply
caps and strip re-reads), but calls the model itself, with transformers.  It reads one crop at a time, so it is far
slower than a server, which batches hundreds: for a few pages, not a collection.  Its text can differ slightly from a
server's, as any two ways of running the model can.
"""
from __future__ import annotations

import io
import threading

from PIL import Image

from newspaper_ocr.recognizers.server import CropReader


class LocalReader(CropReader):
    """A :class:`~newspaper_ocr.recognizers.server.CropReader` whose model (*model_id*, a Hub name or a folder) runs
    here: on CUDA when there is one, else the CPU.  The settings are :class:`CropReader`'s."""

    def __init__(self, model_id: str = "zai-org/GLM-OCR", *, concurrency: int = 2, **settings):
        # two threads: one crop is prepared while another is read
        super().__init__(concurrency=concurrency, **settings)
        from newspaper_ocr.recognizers.glm_ocr import GlmOcrRecognizer
        self.glm = GlmOcrRecognizer(mode="local", model_id=model_id)     # says what to install, if it's missing
        self._one = threading.Lock()

    @classmethod
    def of(cls, profile) -> "LocalReader":
        """The reader with *profile*'s model and settings."""
        return cls(profile.model_id, **cls.settings_of(profile))

    def _load(self) -> None:
        """Load the model now, so that a model that can't be loaded stops the run instead of failing every read."""
        with self._one:
            self.glm._load_model()
        if getattr(self.glm._processor, "image_processor", None) is None:      # it would read every crop as empty
            raise RuntimeError(f"{self.glm.model_id}'s processor takes no images: is its processor config there?")

    def _generate(self, image: Image.Image, max_tokens: int) -> tuple[str, bool]:
        """(text, whether it stopped at *max_tokens*)."""
        import torch
        self.glm._load_model()
        proc, model = self.glm._processor, self.glm._model
        inputs = proc.apply_chat_template(
            [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": self.prompt}]}],
            add_generation_prompt=True, return_dict=True, return_tensors="pt", tokenize=True)
        if "pixel_values" not in inputs:
            raise RuntimeError("the processor left the image out")
        inputs.pop("token_type_ids", None)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)[0]
        new = out[inputs["input_ids"].shape[1]:]
        ends = model.generation_config.eos_token_id
        ends = set(ends if isinstance(ends, (list, tuple)) else [ends])
        return proc.decode(new, skip_special_tokens=True), len(new) >= max_tokens and int(new[-1]) not in ends

    def _request(self, jpeg: bytes, max_tokens: int, stop: bool = True) -> tuple[str, str | None]:
        try:
            image = Image.open(io.BytesIO(jpeg)).convert("RGB")
            with self._one:
                text, cut = self._generate(image, max_tokens)
            return text, "length" if cut else "stop"
        except Exception as e:  # noqa: BLE001 - as a failed request: the region is flagged, the run goes on
            return "", "error: " + repr(e)[:200]
