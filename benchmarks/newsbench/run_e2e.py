"""Run an end-to-end document OCR model whole-page on the NewsBench corpus.

No newspaper-ocr harness here: each model gets the raw full page and does
whatever layout handling it has built in. This is the "End-to-end document
models, whole-page" table in the newspaper-ocr README, the baseline the
detect -> region -> reading-order harness is compared against.

Models (``--model``):

  ovisocr2          ATH-MaaS/OvisOCR2 (0.8B)           bare page VLM, vLLM server
  ovisocr3          ATH-MaaS/OvisOCR3 (0.8B)           bare page VLM, vLLM server
  dots-mocr         rednote-hilab/dots.mocr (3B)       page VLM -> layout JSON in reading order, vLLM server
  chandra2          datalab-to/chandra-ocr-2 (5B)      page VLM -> layout HTML, vLLM server + chandra-ocr
  glm-ocr           zai-org/GLM-OCR (0.9B)             bare page VLM, "Text Recognition:", vLLM server
  glm-ocr-8k        the same, capped at 8192 tokens    as run by "Reading the Archive by Machine" (2026)
  paddleocr-vl-1.8  PaddleOCR-VL-1.8 pipeline (0.9B)   PP-DocLayoutV4 + region VLM, paddleocr
  minicpm-ocr       openbmb/MiniCPM-OCR-1.0 (1.3B)     PP-DocLayoutV4 + region VLM, minicpm-ocr SDK + vLLM server

The vLLM-backed models expect a server already listening on ``--server``
(newsbench_e2e.sbatch starts it). Each page is written as plain text to
``results/<name>/<page-id>.txt``; score with NewsBench:

    python /path/to/newsbench/score.py --results benchmarks/newsbench/results
"""
import argparse
import base64
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent

# --- prompts (verbatim from the model cards) --------------------------------

OVIS_PROMPT = (
    "Extract all readable content from the image in natural human reading order and "
    "output the result as a single Markdown document. For charts or images, represent "
    'them using an HTML image tag: <img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />, '
    "where left, top, right, bottom are bounding box coordinates scaled to [0, 1000). "
    "Format formulas as LaTeX. Format tables as HTML: <table>...</table>. Transcribe all "
    "other text as standard Markdown. Preserve the original text without translation or "
    "paraphrasing."
)

DOTS_LAYOUT_PROMPT = """Please output the layout information from the PDF image, including each layout element's bbox, its category, and the corresponding text content within the bbox.

1. Bbox format: [x1, y1, x2, y2]

2. Layout Categories: The possible categories are ['Caption', 'Footnote', 'Formula', 'List-item', 'Page-footer', 'Page-header', 'Picture', 'Section-header', 'Table', 'Text', 'Title'].

3. Text Extraction & Formatting Rules:
    - Picture: For the 'Picture' category, the text field should be omitted.
    - Formula: Format its text as LaTeX.
    - Table: Format its text as HTML.
    - All Others (Text, Title, etc.): Format their text as Markdown.

4. Constraints:
    - The output text must be the original text from the image, with no translation.
    - All layout elements must be sorted according to human reading order.

5. Final Output: The entire output must be a single JSON object.
"""

MODELS = {
    # The cards cap generation at 16384 (Ovis) / 24000 (dots) / 12384 (Chandra)
    # tokens. A dense broadsheet runs ~15-25k tokens of plain text, so we raise
    # the caps to 32768 to keep truncation from being what gets measured.
    "ovisocr2": dict(kind="chat", hf="ATH-MaaS/OvisOCR2",
                     prompt="\n" + OVIS_PROMPT, max_tokens=32768, post="ovis"),
    "ovisocr3": dict(kind="chat", hf="ATH-MaaS/OvisOCR3",
                     prompt=OVIS_PROMPT, max_tokens=32768, post="ovis"),
    "dots-mocr": dict(kind="chat", hf="rednote-hilab/dots.mocr",
                      prompt=DOTS_LAYOUT_PROMPT, max_tokens=32768, post="dots"),
    "chandra2": dict(kind="chandra", hf="datalab-to/chandra-ocr-2", max_tokens=28000),
    # GLM-OCR is a region reader in the harness; these run it on the whole page.
    # glm-ocr-8k copies the full-page run in "Reading the Archive by Machine"
    # (paper-004-ocr-benchmark, benchmark/run_glmocr.py: one request per page,
    # "Text Recognition:", max_tokens 8192), where it covered 52% of the text.
    "glm-ocr": dict(kind="chat", hf="zai-org/GLM-OCR", prompt="Text Recognition:",
                    max_tokens=32768, post="plain"),
    "glm-ocr-8k": dict(kind="chat", hf="zai-org/GLM-OCR", prompt="Text Recognition:",
                       max_tokens=8192, post="plain"),
    "paddleocr-vl-1.8": dict(kind="paddle", hf="PaddlePaddle/PaddleOCR-VL-1.8"),
    "minicpm-ocr": dict(kind="minicpm", hf="openbmb/MiniCPM-OCR-1.0"),
}

# --- markdown/HTML -> plain text --------------------------------------------


def clean_truncated_repeats(text, min_text_len=8000, max_period=200, min_period=1,
                            min_repeat_chars=100, min_repeat_times=5):
    """OvisOCR card's post-processing: cut a degenerate repeat loop at the end."""
    n = len(text)
    if n < min_text_len:
        return text
    max_period = min(max_period, n - 1)
    for unit_len in range(min_period, max_period + 1):
        if text[n - 1] != text[n - 1 - unit_len]:
            continue
        match_len = 1
        idx = n - 2
        while idx >= unit_len and text[idx] == text[idx - unit_len]:
            match_len += 1
            idx -= 1
        total_len = match_len + unit_len
        repeat_times = total_len // unit_len
        tail_len = total_len % unit_len
        if repeat_times >= min_repeat_times and total_len >= min_repeat_chars:
            return text[: n - total_len + unit_len] + text[n - tail_len:]
    return text


def to_plain(md: str) -> str:
    """Markdown/HTML -> plain text, keeping line structure."""
    s = re.sub(r"<img[^>]*>", " ", md)
    s = re.sub(r"(?i)<br\s*/?>|</(p|div|tr|li|h\d)>", "\n", s)
    s = re.sub(r"(?i)</t[dh]>", " ", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"`{3}.*?`{3}", " ", s, flags=re.S)
    s = re.sub(r"(?m)^\s*\|?[\s:|-]*-{3,}[\s:|-]*$", " ", s)   # table rules
    s = re.sub(r"[#*_>|`$\\]+", " ", s)
    s = s.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&nbsp;", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n\n", s)
    return s.strip()


def ovis_post(raw: str) -> str:
    text = raw.strip()
    text = "\n\n".join(b for b in text.split("\n\n")
                       if not b.strip().startswith('<img src="images/bbox_'))
    return to_plain(clean_truncated_repeats(text))


def dots_post(raw: str) -> str:
    """dots.mocr layout JSON -> text in its reading order, Pictures dropped.

    Truncated or malformed JSON (common when a dense page hits the token cap)
    falls back to pulling every "text" field out with a regex.
    """
    body = re.sub(r"^```(?:json)?|```$", "", raw.strip()).strip()
    try:
        cells = json.loads(body)
        if isinstance(cells, dict):
            cells = next((v for v in cells.values() if isinstance(v, list)), [cells])
        texts = [c.get("text", "") for c in cells
                 if isinstance(c, dict) and c.get("category") != "Picture"]
    except json.JSONDecodeError:
        texts = [json.loads(f'"{m}"') for m in
                 re.findall(r'"text"\s*:\s*"((?:[^"\\]|\\.)*)"', body)]
    return to_plain("\n\n".join(t for t in texts if t))


CHAT_POST = {"ovis": ovis_post, "dots": dots_post, "plain": to_plain}


# --- backends ----------------------------------------------------------------


def chat_page(img: Path, cfg: dict, server: str, model_name: str) -> str:
    b64 = base64.b64encode(img.read_bytes()).decode()
    body = {
        "model": model_name,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            {"type": "text", "text": cfg["prompt"]},
        ]}],
        "max_tokens": cfg["max_tokens"],
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(f"{server}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.load(r)
    return out["choices"][0]["message"]["content"] or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--newsbench", required=True, type=Path, help="NewsBench checkout")
    ap.add_argument("--name", default=None, help="results folder (default: e2e-<model>)")
    ap.add_argument("--server", default="http://127.0.0.1:8000", help="vLLM server")
    ap.add_argument("--served-name", default="model", help="vLLM --served-model-name")
    ap.add_argument("--device", default="gpu:0", help="paddle/minicpm layout device")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4, help="concurrent pages (vLLM models)")
    args = ap.parse_args()
    cfg = MODELS[args.model]

    out = HERE / "results" / (args.name or f"e2e-{args.model}")
    out.mkdir(parents=True, exist_ok=True)
    raw_dir = out / "_raw"                      # model output before to_plain()
    raw_dir.mkdir(exist_ok=True)
    imgs = sorted((args.newsbench / "images").glob("*.jpg"))
    if args.limit:
        imgs = imgs[: args.limit]

    kind = cfg["kind"]
    if kind == "chandra":
        from chandra.model import InferenceManager
        from chandra.model.schema import BatchInputItem
        from PIL import Image
        chandra = InferenceManager(method="vllm")
    elif kind == "paddle":
        from paddleocr import PaddleOCRVL
        paddle = PaddleOCRVL(pipeline_version="v1.8", device=args.device)

    timing = {}

    def page(i, img):
        t = time.time()
        try:
            if kind == "chat":
                raw = chat_page(img, cfg, args.server, args.served_name)
                txt = CHAT_POST[cfg["post"]](raw)
            elif kind == "chandra":
                res = chandra.generate(
                    [BatchInputItem(image=Image.open(img).convert("RGB"),
                                    prompt_type="ocr_layout")],
                    max_output_tokens=cfg["max_tokens"],
                    include_headers_footers=True,
                    vllm_api_base=f"{args.server}/v1",
                    vllm_model_name=args.served_name)[0]
                raw = res.markdown
                txt = to_plain(raw)
            elif kind == "paddle":
                parts = []
                for r in paddle.predict(str(img)):
                    md = getattr(r, "markdown", None) or {}
                    t_ = md.get("markdown_texts") if isinstance(md, dict) else None
                    parts.append("\n\n".join(map(str, t_)) if isinstance(t_, list) else str(t_ or ""))
                raw = "\n\n".join(p for p in parts if p)
                txt = to_plain(raw)
            elif kind == "minicpm":
                with tempfile.TemporaryDirectory() as td:
                    md_path = Path(td) / "page.md"
                    subprocess.run(
                        ["minicpmvocr", "parse", str(img), "-o", str(md_path),
                         "--device", args.device.replace("gpu", "cuda"),
                         "--backend", "vllm", "--server-url", args.server,
                         "--model", args.served_name,
                         "--set", f"run.run_root={td}/run"],
                        check=True, timeout=3600)
                    raw = md_path.read_text(encoding="utf-8")
                txt = to_plain(raw)
        except Exception as e:
            raw = txt = ""
            print(f"ERROR {img.name}: {type(e).__name__}: {e}", flush=True)
        (raw_dir / f"{img.stem}.md").write_text(raw, encoding="utf-8")
        if txt:   # leave failed pages missing so a rerun retries them
            # write-then-rename: a job killed mid-write must not leave a partial
            # page that the resume check would count as done
            tmp = out / f".{img.stem}.{os.getpid()}.txt.tmp"
            tmp.write_text(txt, encoding="utf-8")
            tmp.replace(out / f"{img.stem}.txt")
        timing[img.stem] = round(time.time() - t, 1)
        print(f"[{i}/{len(imgs)}] {img.name} {timing[img.stem]:.0f}s {len(txt)}c "
              f"head={txt[:70]!r}", flush=True)

    todo = [(i, img) for i, img in enumerate(imgs, 1)
            if not (out / f"{img.stem}.txt").exists()]
    print(f"{len(imgs) - len(todo)} pages already done, {len(todo)} to run", flush=True)
    t0 = time.time()
    # vLLM batches concurrent requests; the paddle/minicpm pipelines run one page at a time
    workers = args.workers if kind in ("chat", "chandra") else 1
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda a: page(*a), todo))
    elapsed = round(time.time() - t0, 1)

    run_file = out / "_run.json"
    prev = json.loads(run_file.read_text()) if run_file.exists() else {}
    prev.update(model=args.model, hf=cfg["hf"], workers=workers,
                seconds={**prev.get("seconds", {}), **timing})
    if todo:
        prev.setdefault("elapsed_s", []).append(elapsed)   # wall clock per invocation
    run_file.write_text(json.dumps(prev, indent=2))
    missing = [img.name for _, img in todo if not (out / f"{img.stem}.txt").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} pages failed: {' '.join(missing)}")


if __name__ == "__main__":
    main()
