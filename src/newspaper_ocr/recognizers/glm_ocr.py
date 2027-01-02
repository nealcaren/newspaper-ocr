from __future__ import annotations

import contextlib
import re
import signal
import threading
import time

from PIL import Image

from newspaper_ocr import repetition
from newspaper_ocr.errors import OcrTimeout, is_timeout, is_unreachable
from newspaper_ocr.markup import strip_code_fences
from newspaper_ocr.models import Region
from newspaper_ocr.recognizers.base import RegionRecognizer

#: Placeholder text written when a region exhausts its retries on a timeout.
#: Matches the production pipeline so downstream reports can grep for it.
TIMEOUT_TEXT = "[OCR timeout]"

#: Seconds to wait before each new try at a server that can't be reached (it may be restarting).
RECONNECT_WAITS = (1, 4)


@contextlib.contextmanager
def _wall_clock_alarm(seconds: float):
    """Raise :class:`OcrTimeout` if the wrapped block runs longer than *seconds*.

    Uses ``SIGALRM``, which interrupts even a single blocking forward pass, but
    is only available on Unix from the main thread.  Yields True when the alarm
    is armed, and False when it could not be — in which case the caller's
    between-token deadline is the only guard, and a call hung inside a single
    forward pass will run to completion before being reported as a timeout.
    """
    armed = (
        seconds
        and hasattr(signal, "setitimer")
        and threading.current_thread() is threading.main_thread()
    )
    if not armed:
        yield False
        return

    def _on_alarm(signum, frame):
        raise OcrTimeout(f"OCR exceeded {seconds}s")

    previous = signal.signal(signal.SIGALRM, _on_alarm)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class GlmOcrRecognizer(RegionRecognizer):
    """GLM-OCR vision-language model. Requires GPU or MLX server.

    Two modes:
    - mode="api": Connect to running MLX/vLLM server (default)
    - mode="local": Load model directly via transformers (GPU required)

    ``timeout`` is a per-region wall-clock budget and applies in both modes: it
    configures the HTTP client in API mode and guards ``generate()`` in local
    mode, so a pathological region can't hang a whole batch.  A region that
    exhausts its retries is left with :data:`TIMEOUT_TEXT` and
    ``status="timeout"`` rather than silently empty text.

    When no connection to the server can be made, the region gets
    ``status="error"`` and :attr:`unreachable` says so until a request gets
    through.  :class:`~newspaper_ocr.pipeline.Pipeline` then stops, unless a
    fallback recognizer read what this one couldn't.

    The strength of that guard depends on where it runs.  On the main thread of
    a Unix process ``SIGALRM`` interrupts ``generate()`` mid-call, so even a
    genuinely hung forward pass is cut off at the budget.  Off the main thread
    (or on Windows) the alarm can't be armed and only the between-token deadline
    applies: generation still stops early, but a call that hangs *inside* one
    forward pass is only reported as a timeout once it returns.  Run batches on
    the main thread if you need hangs bounded rather than merely detected.

    ``repetition_min_len`` / ``repetition_min_reps`` tune the loop detector; the
    defaults match the production pipeline (tag ``2025-03-07-col-fix``).
    """

    #: What to tell the user while the server can't be reached; "" once it answers.
    unreachable = ""
    #: How many regions came back empty because of that.
    missed = 0

    def __init__(
        self,
        mode: str = "api",
        api_url: str = "http://localhost:8080/v1/chat/completions",
        model_id: str = "zai-org/GLM-OCR",
        mlx_model_id: str = "mlx-community/GLM-OCR-bf16",
        timeout: float = 120,
        max_retries: int = 2,
        max_new_tokens: int = 4096,
        repetition_min_len: int = repetition.MIN_LEN,
        repetition_min_reps: int = repetition.MIN_REPS,
    ):
        self.mode = mode
        self.api_url = api_url
        self.model_id = model_id
        self.mlx_model_id = mlx_model_id
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_new_tokens = max_new_tokens
        self.repetition_min_len = repetition_min_len
        self.repetition_min_reps = repetition_min_reps

        # Lazy-loaded for local mode
        self._model = None
        self._processor = None

        # Lazy-loaded for API mode
        self._client = None

        if mode == "api":
            try:
                import httpx
            except ImportError:
                raise ImportError(
                    "httpx is not installed. Install with:\n"
                    "  pip install httpx\n"
                    "It is for reading on a server. To read in this process, use\n"
                    "  Pipeline.from_profile(\"newsprint-2026\")"
                )
            self._client = httpx.Client(timeout=timeout)
        elif mode == "local":
            # Validate that transformers is available but don't load model yet
            try:
                import transformers  # noqa: F401
            except ImportError:
                raise ImportError(
                    "transformers is not installed. Install with:\n"
                    "  pip install 'transformers>=5.1' torch\n"
                    "Note: GLM-OCR requires transformers>=5.1"
                )
        else:
            raise ValueError(f"Unknown mode: {mode!r}. Use 'api' or 'local'.")

    @property
    def _flags(self) -> threading.local:
        """Per thread: did the last API response stop at max_tokens
        (``hit_limit``), or because the server's repetition_detection saw a
        loop (``server_loop``)? Made on first use."""
        flags = self.__dict__.get("_flags_local")
        if flags is None:
            flags = self.__dict__.setdefault("_flags_local", threading.local())
        return flags

    def _recognize_api(self, image: Image.Image) -> str:
        """Call MLX/vLLM server. Returns text."""
        import base64
        import io

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()

        resp = self._client.post(
            self.api_url,
            json={
                "model": self.mlx_model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{b64}"
                                },
                            },
                            {"type": "text", "text": "Text Recognition:"},
                        ],
                    }
                ],
                "max_tokens": self.max_new_tokens,
            },
        )
        resp.raise_for_status()
        choice = resp.json()["choices"][0]
        self._flags.hit_limit = choice.get("finish_reason") == "length"
        # a vLLM server with repetition_detection ended the read on a loop
        self._flags.server_loop = choice.get("finish_reason") == "repetition"
        content = choice["message"].get("content")
        if content is None:
            raise ValueError("GLM-OCR server returned no content")  # retried, as before
        return content.strip()

    def _load_model(self):
        """Lazy-load the transformers model."""
        if self._model is not None:
            return
        try:
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError:
            raise ImportError(
                "transformers is not installed. Install with:\n"
                "  pip install 'transformers>=5.1' torch\n"
                "Note: GLM-OCR requires transformers>=5.1"
            )
        import torch

        self._processor = AutoProcessor.from_pretrained(self.model_id)
        # MPS has known issues with GLM-OCR vision position ids;
        # use CUDA when available, otherwise fall back to CPU.
        #
        # Load onto the device with an explicit ``.to(...)`` rather than
        # ``device_map="auto"``: the latter needs the optional ``accelerate``
        # package, and without it ``from_pretrained`` raises — which the per-region
        # try/except in :meth:`recognize` swallows into ``status="error"`` with
        # empty text, so every region silently comes back blank. These models are
        # small (single-GPU), so a plain ``.to("cuda")`` is correct and dependency-free.
        if torch.cuda.is_available():
            self._model = AutoModelForImageTextToText.from_pretrained(
                self.model_id, dtype=torch.bfloat16
            ).to("cuda")
        else:
            self._model = AutoModelForImageTextToText.from_pretrained(
                self.model_id, dtype=torch.float32
            )

    def _recognize_local(self, image: Image.Image) -> str:
        """Run model directly. Returns text."""
        import base64
        import io

        import torch

        self._load_model()

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        buf.seek(0)
        b64 = base64.b64encode(buf.getvalue()).decode()

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": f"data:image/png;base64,{b64}"},
                    {"type": "text", "text": "Text Recognition:"},
                ],
            }
        ]

        inputs = self._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            tokenize=True,
        )
        inputs.pop("token_type_ids", None)
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}

        gen_kwargs = {"max_new_tokens": self.max_new_tokens}
        deadline = time.monotonic() + self.timeout if self.timeout else None
        if deadline is not None:
            gen_kwargs["stopping_criteria"] = self._deadline_criteria(deadline)

        with torch.no_grad(), _wall_clock_alarm(self.timeout):
            outputs = self._model.generate(**inputs, **gen_kwargs)

        # The stopping criteria halts between tokens, so generate() can return
        # normally after the budget is spent; treat that as a timeout too.
        if deadline is not None and time.monotonic() >= deadline:
            raise OcrTimeout(f"OCR exceeded {self.timeout}s")

        return self._processor.decode(
            outputs[0][inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        ).strip()

    @staticmethod
    def _deadline_criteria(deadline: float):
        """Stop generation once *deadline* passes.

        Backstop for platforms where ``SIGALRM`` isn't available (Windows, worker
        threads).  It only fires between tokens, so it complements rather than
        replaces the alarm.
        """
        from transformers import StoppingCriteria, StoppingCriteriaList

        class _Deadline(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs) -> bool:
                return time.monotonic() >= deadline

        return StoppingCriteriaList([_Deadline()])

    # Aliases onto the shared implementation in newspaper_ocr.repetition, so
    # every VLM recognizer detects loops the same way.  Note the thresholds moved
    # to the production values (20 chars / 5 reps) when the algorithm was aligned.
    _has_repetition = staticmethod(repetition.has_repetition)
    _truncate_repetition = staticmethod(repetition.truncate_repetition)

    def recognize(self, region: Region) -> Region:
        looped = None  # the last read that looped: (text, stopped by the server)
        for attempt in range(self.max_retries + 1):
            self._flags.hit_limit = False
            self._flags.server_loop = False
            try:
                if self.mode == "api":
                    text = self._recognize_api(region.image)
                else:
                    text = self._recognize_local(region.image)
                text = strip_code_fences(text).strip()
                self.unreachable = ""
            except Exception as exc:
                down = self.mode == "api" and is_unreachable(exc)
                if attempt < self.max_retries and not (down and self.unreachable):   # known to be down: one try a region
                    if down:
                        time.sleep(RECONNECT_WAITS[min(attempt, len(RECONNECT_WAITS) - 1)])
                    continue
                if down:
                    url = re.sub(r"//[^/@]*@", "//", self.api_url)                  # no password in a message
                    self.unreachable = (f"no GLM-OCR server answers at {url}. Start one, or read in this process with "
                                        'Pipeline.from_profile("newsprint-2026") (--backend glm-ocr on the command line)')
                if looped is not None:
                    break  # a looped read beats none
                self.missed += down
                timed_out = is_timeout(exc)
                region.text = TIMEOUT_TEXT if timed_out else ""
                region.status = "timeout" if timed_out else "error"
                return region

            server_loop = getattr(self._flags, "server_loop", False)
            if not server_loop and not repetition.is_runaway(
                text, self.repetition_min_len, self.repetition_min_reps,
                hit_limit=getattr(self._flags, "hit_limit", False),
            ):
                if text.strip() or looped is None:
                    region.text = text
                    region.status = "ok"
                    return region
                # an empty read is no better than the earlier looped one
                if attempt < self.max_retries:
                    continue
                break
            if text.strip() or looped is None:
                looped = (text, server_loop)  # an empty loop doesn't replace a real one
            if attempt < self.max_retries:
                continue
        text, server_loop = looped
        region.text_primary = text  # the untruncated read, for auditing
        region.text = (repetition.truncate_server_loop(text) if server_loop
                       else repetition.truncate_runaway(text, self.repetition_min_len))
        region.status = "repetition"
        return region
