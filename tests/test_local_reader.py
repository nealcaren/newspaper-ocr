"""Reading crops with the model in this process (newspaper_ocr.recognizers.local)."""
import json
import sys
import types

import pytest
import test_verdict_golden as G
from test_server_reader import LOOP, Fake, _crop

from newspaper_ocr import profiles as P
from newspaper_ocr import runner
from newspaper_ocr.recognizers import local
from newspaper_ocr.recognizers.server import ServerReader


@pytest.fixture(autouse=True)
def transformers(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", types.ModuleType("transformers"))     # only its presence counts


class Local(local.LocalReader):
    """The model answers by the image's size, as test_server_reader's server does."""

    def __init__(self, answer, **kw):
        super().__init__(**kw)
        self.answer, self.calls = answer, []

    def _generate(self, image, max_tokens):
        self.calls.append((*image.size, max_tokens))
        text, finish = self.answer(*image.size, max_tokens)
        if text is None:
            raise MemoryError("CUDA out of memory")
        return text, finish == "length"


@pytest.mark.parametrize("answer", [
    lambda w, h, m: ("short text", "stop"),
    lambda w, h, m: ("a long honest list of prices and goods", "length" if m < 4096 else "stop"),
    lambda w, h, m: (LOOP, "length") if h > 260 else (f"strip {h} of honest text", "stop"),
    lambda w, h, m: (LOOP, "length"),
    lambda w, h, m: (f"```markdown\nband {h}\n```", "stop"),
    lambda w, h, m: (None, None) if h == 900 else ("read", "stop"),
])
@pytest.mark.parametrize("scale", [1, 2])
def test_reads_as_the_server_reader_does(answer, scale):
    crops = [_crop(100, 100), _crop(200, 900), _crop(200, 2000)]
    kw = dict(scale=scale, max_error_share=1)
    here, there = Local(answer, **kw), Fake(answer, **kw)
    a, b = here.read_all(crops), there.read_all(crops)
    assert [(r.text, [f.split(" ")[0] for f in r.flags]) for r in a] == [(r.text, r.flags) for r in b]
    assert sorted(set(here.calls)) == sorted(set(there.calls))          # a failed request is sent twice, a read isn't


class Ids(list):
    shape = property(lambda s: (1, len(s[0])))

    def to(self, device):
        return self


@pytest.mark.parametrize("new, eos, cut", [([5, 6, 2], 2, False), ([5, 6, 7], [2, 3], True), ([5, 6, 3], [2, 3], False),
                                           ([5, 2], 2, False)])
def test_generate_says_when_the_reply_was_cut(new, eos, cut, monkeypatch):
    image = {"pixel_values": Ids([[0]])}
    r, asked = local.LocalReader(prompt="Read this:"), {}
    model = types.SimpleNamespace(device="cpu", generation_config=types.SimpleNamespace(eos_token_id=eos),
                                  generate=lambda **kw: asked.update(kw) or [[1, 1] + new])

    class Processor:
        def apply_chat_template(self, messages, **kw):
            asked["text"] = messages[0]["content"][1]["text"]
            return {"input_ids": Ids([[1, 1]]), "token_type_ids": 0, **image}

        def decode(self, ids, skip_special_tokens):
            return " ".join(map(str, ids))
    r.glm._model, r.glm._processor = model, Processor()
    text, was_cut = r._generate(None, 3)
    assert (text, was_cut) == (" ".join(map(str, new)), cut)
    image.clear()                                                       # a processor without images: an error, not ""
    monkeypatch.setattr(r.glm, "_load_model", lambda: None)
    assert r._request(_crop(10, 10), 3)[1].startswith("error")
    with pytest.raises(RuntimeError, match="takes no images"):
        r._load()
    r.glm._processor.image_processor = object()
    r._load()
    assert asked["text"] == "Read this:" and asked["max_new_tokens"] == 3 and asked["do_sample"] is False


def test_settings_come_from_the_profile():
    prof = P.get("newsprint-2026", scale=2, reader="local", band=900)
    a, b = local.LocalReader.of(prof), ServerReader.of(prof, "http://h:1/v1")
    for k in ("prompt", "scale", "band", "overlap", "small", "small_overlap", "max_error_share"):
        assert getattr(a, k) == getattr(b, k), k
    assert (a.scale, a.band, a.glm.model_id, b.url) == (2, 900, prof.model_id, "http://h:1/v1/chat/completions")
    assert ServerReader.of(P.get("newsprint-2026", scale="auto")).scale == 1       # each page brings its own
    with pytest.raises(ValueError):
        P.get("newsprint-2026", reader="somewhere")
    # recorded when it is local; a server's outputs stay as they were
    assert "reader" not in P.get("newsprint-2026").settings()
    assert prof.settings()["changed"]["reader"] == "local" and "reader=local" in prof.alto_settings()


@G.needs_wordfreq
def test_a_run_with_the_local_reader(tmp_path, monkeypatch):
    from newspaper_ocr import crops
    G.write_source(tmp_path)
    layout, words = crops.layout, G.Words()
    monkeypatch.setattr(crops, "layout", lambda image, detector=None, processor=None, **kw:
                        layout(image, detector, G.Processor(), **kw))
    loaded = []
    monkeypatch.setattr(local.LocalReader, "_load", lambda self: loaded.append(1))

    def answer(self, image, max_tokens):
        text = G.Server.REPLIES[image.width]
        if text is None:
            raise OSError("no answer")
        return text, False
    monkeypatch.setattr(local.LocalReader, "_generate", answer)

    def read(name, **kw):
        prof = P.get("newsprint-2026", **({"reader": "local"} if name == "local" else {}))
        runner.run([tmp_path / "page_01.png"], tmp_path / name, prof, workers=0, detector=G.Layout(), words=words, **kw)
        return json.loads((tmp_path / name / "page_01.json").read_text(encoding="utf-8"))
    a, b = read("local"), read("server", reader=G.Server(concurrency=2))
    assert loaded == [1] and a["regions"] == b["regions"]
    assert a["pipeline"]["settings"]["changed"] == {"reader": "local"} and "reader" not in b["pipeline"]["settings"]

    def no_model(self):
        raise OSError("zai-org/GLM-OCR isn't here")
    monkeypatch.setattr(local.LocalReader, "_load", no_model)           # stops the run at once
    with pytest.raises(OSError):
        read("local")
