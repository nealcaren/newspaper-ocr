"""A named profile behind Pipeline and the page command (newspaper_ocr.profile_pipeline)."""
import json
import sys
from xml.etree import ElementTree

import click
import pytest
import test_verdict_golden as G
from click.testing import CliRunner
from PIL import Image

from newspaper_ocr import Pipeline, profiles
from newspaper_ocr.cli import main, run_profile
from newspaper_ocr.formatters.alto import AltoFormatter
from newspaper_ocr.profile_pipeline import ProfilePipeline
from newspaper_ocr.recognizers.server import ServerFailing
from newspaper_ocr.word_geometry import has_wordfreq


def _pipe(output="text", **settings):
    pipe = ProfilePipeline("newsprint-2026", server="http://h:1/v1", output=output, **settings)
    pipe.detector, pipe.words, pipe.reader = G.Layout(), G.Words(), G.Server(concurrency=2)
    return pipe


@pytest.fixture
def run_out(tmp_path, monkeypatch):
    """The golden page as ``run`` writes it (this also puts the test's layout in place)."""
    if not has_wordfreq():
        pytest.skip("needs wordfreq")
    return G._read(tmp_path, monkeypatch)


def _strings(alto):
    return [(e.tag.split("}")[-1], {k: v for k, v in e.attrib.items() if k in ("CONTENT", "HPOS", "VPOS", "WIDTH", "HEIGHT",
                                                                               "SUBS_CONTENT", "WC")})
            for e in ElementTree.fromstring(alto).iter() if e.tag.split("}")[-1] in ("TextBlock", "TextLine", "String")]


def test_reads_a_page_as_run_does(run_out, tmp_path):
    page = tmp_path / "src" / "page_01.png"
    layout = _pipe().analyze(page)
    doc = json.loads((run_out / "page_01.json").read_text(encoding="utf-8"))
    assert [(list(r.bbox.to_tuple()), r.label, r.text, r.status) for r in layout.regions] \
        == [(r["bbox"], r["label"], r["text"], r["status"]) for r in doc["regions"]]
    assert {"message", "implausible", "error"} <= {r.status for r in layout.regions}
    assert _strings(_pipe(AltoFormatter(units="pixel")).run(page)) \
        == _strings((run_out / "page_01.alto.xml").read_text(encoding="utf-8"))
    assert _pipe().ocr(page) == "\n\n".join(r["text"] for r in doc["regions"] if r["text"])


def test_an_open_image_with_repeats_off(run_out, tmp_path):
    with Image.open(tmp_path / "src" / "page_01.png") as im:
        layout = _pipe(repeats=False).analyze(im.convert("L"))
    assert sum(G.DOUBLED in r.text for r in layout.regions) == 2            # the double stays
    assert (layout.width, layout.height) == G.SIZE and layout.image.mode == "RGB"


def test_a_jp2_is_read_small_and_measured_large(run_out, tmp_path):
    Image.new("RGB", (2 * G.SIZE[0], 2 * G.SIZE[1]), "white").save(tmp_path / "big.jp2")
    small = _pipe().analyze(tmp_path / "src" / "page_01.png")
    big = _pipe().analyze(tmp_path / "big.jp2")
    assert (big.width, big.height) == big.image.size == (2 * G.SIZE[0], 2 * G.SIZE[1])
    assert [r.text for r in big.regions] == [r.text for r in small.regions]

    def boxes(layout, k):
        return [tuple(k * v for v in b.to_tuple()) for r in layout.regions
                for b in [r.bbox] + [w.bbox for ln in r.lines for w in ln.words]]
    assert all(abs(a - b) <= 1 for x, y in zip(boxes(big, 1), boxes(small, 2), strict=True) for a, b in zip(x, y))


def test_failures(run_out, tmp_path, caplog):
    page = tmp_path / "src" / "page_01.png"
    _pipe().analyze(page)
    assert "1 of 11 regions could not be read" in caplog.text
    pipe = _pipe()
    real, sent = pipe.reader._post, []

    def dies(body):                                                         # after three regions (a failure is sent twice)
        sent.append(1)
        return real(body) if len(sent) <= 3 else 1 / 0
    pipe.reader._post = dies
    with pytest.raises(RuntimeError, match="of 11 regions could not be read: is the server at http://h:1/v1 up"):
        pipe.analyze(page)
    with pytest.raises(ServerFailing, match="of the last 22 regions"):      # the next page: down for good
        pipe.analyze(page)
    pipe.reader._post = real
    pipe.analyze(page)                                                      # back up: read again
    (tmp_path / "bad.png").write_bytes(b"not an image")
    with pytest.raises(OSError):
        _pipe().analyze(tmp_path / "bad.png")


def test_scale_auto_measures_the_page(run_out, tmp_path, monkeypatch):
    from newspaper_ocr import runner
    page = tmp_path / "src" / "page_01.png"
    for height, scale in ((12.0, 2), (30.0, 1), (float("nan"), 1), (None, 1)):        # None: from the page's words
        monkeypatch.setattr(runner, "_measure_here", lambda p, *a, h=height: setattr(p, "text_height", h))
        pipe, seen = _pipe(scale="auto"), []
        read_all = pipe.reader.read_all
        monkeypatch.setattr(pipe.reader, "read_all",
                            lambda crops, ex, scales, **kw: seen.extend(scales) or read_all(crops, ex, None, **kw))
        pipe.analyze(page)
        assert set(seen) == {scale}


def test_settings_and_defaults():
    assert ProfilePipeline().profile.reader == "local" and _pipe(scale=2).profile.scale == 2
    assert _pipe().profile == profiles.get("newsprint-2026")
    with pytest.raises(ValueError, match="server=URL"):
        Pipeline.from_profile("newsprint-2026", reader="local")
    with pytest.raises(ValueError, match="unknown profile"):
        Pipeline.from_profile("nope")
    with pytest.raises(ValueError, match="concurrency need a server"):
        Pipeline.from_profile("newsprint-2026", concurrency=3)
    with pytest.raises(ValueError, match="empty"):
        Pipeline.from_profile("newsprint-2026", server="")
    local = profiles.get("newsprint-2026", reader="local", concurrency=3).settings()       # it never sends requests
    assert "concurrency" not in local and local["changed"] == {"reader": "local"}


def test_pickles_without_its_loaded_models():
    import pickle
    pipe = ProfilePipeline(server="http://h:1/v1")
    pipe.words = "mine"                                                      # load() makes only the reader
    pipe.load()
    copy = pickle.loads(pickle.dumps(pipe))
    assert pipe.reader is not None and copy.reader is None and copy.words == "mine" and copy.profile == pipe.profile


def test_missing_extras_say_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    got = CliRunner().invoke(main, ["--profile", "newsprint-2026", __file__])
    assert got.exit_code == 1 and 'pip install "newspaper-ocr[run,glm-ocr]"' in got.output
    monkeypatch.setitem(sys.modules, "doctr", None)
    monkeypatch.setitem(sys.modules, "doctr.models", None)
    got = CliRunner().invoke(main, ["--profile", "newsprint-2026", "--server", "http://h:1/v1", __file__])
    assert got.exit_code == 1 and "needs docTR" in got.output


def test_page_command(run_out, tmp_path, monkeypatch):
    made = []

    def fake(name, server=None, output="text", **over):
        made.append((name, server, *over.values()))
        return _pipe(output)
    monkeypatch.setattr(Pipeline, "from_profile", fake)
    page, base = str(tmp_path / "src" / "page_01.png"), ["--profile", "newsprint-2026", "--server", "http://h:1/v1"]
    got = CliRunner().invoke(main, [*base, page])
    assert got.exit_code == 0 and G.COUNCIL in got.output and made == [("newsprint-2026", "http://h:1/v1")]
    CliRunner().invoke(main, [*base, page, "--foreign-scripts", "none"])
    assert made[-1] == ("newsprint-2026", "http://h:1/v1", "none")
    got = CliRunner().invoke(main, [*base, page, "--outdir", str(tmp_path / "o"), "-o", "alto", "--dpi", "150"])
    assert got.exit_code == 0, got.output
    monkeypatch.setattr(G.Server, "_post", lambda self, body: 1 / 0)
    got = CliRunner().invoke(main, [*base, page])                                  # one line, no traceback
    assert got.exit_code == 1 and "Error: no region could be read: is the server" in got.output
    alto = (tmp_path / "o" / "page_01.xml").read_text(encoding="utf-8")
    assert "Profile newsprint-2026" in alto and 'WIDTH="8000"' in alto             # 1000 px at 150 dpi, in 1/1200 inch


@pytest.mark.parametrize("args, says", [
    (["--profile", "newsprint-2026", "--backend", "tesseract"], "--backend can't be used with --profile"),
    (["--profile", "newsprint-2026", "--no-residual", "--markup", "raw"], "--no-residual"),
    (["--server", "http://h:1/v1"], "--server needs --profile"),
    (["--profile", "newsprint-2026", "--server", ""], "it is empty"),
    (["--profile", ""], "unknown profile ''"),
    (["--profile", "nope"], "known: ndnp-2026, newsprint-2026"),
])
def test_options_that_do_not_go_together(args, says):
    got = CliRunner().invoke(main, [*args, __file__])
    assert got.exit_code == 2 and says in got.output


@pytest.mark.parametrize("option", [["--concurrency", "4"], ["--server", "http://h:1/v1"], ["--print-vllm-command"],
                                    ["--doctr-gpu-fraction", "0.2"]])
def test_run_refuses_server_options_with_the_local_reader(option, tmp_path):
    got = CliRunner().invoke(run_profile, ["--reader", "local", "--outdir", str(tmp_path), *option, __file__])
    assert got.exit_code == 2 and f"{option[0]} can't be used with --reader local" in got.output


def test_a_dead_server_stops_a_batch(run_out, tmp_path, monkeypatch):
    monkeypatch.setattr(G.Server, "_post", lambda self, body: 1 / 0)
    monkeypatch.setattr(Pipeline, "from_profile", lambda name, server=None, output="text", **kw: _pipe(output))
    pages = [str(tmp_path / f"p{i}.png") for i in range(4)]
    for p in pages:
        Image.new("RGB", G.SIZE, "white").save(p)
    log = tmp_path / "log.jsonl"
    got = CliRunner().invoke(main, ["--profile", "newsprint-2026", "--server", "http://h:1/v1", *pages, "--outdir",
                                    str(tmp_path / "o"), "--log", str(log)])
    assert got.exit_code == 1 and "Error: stopped: 22 of the last 22 regions" in got.output
    recs = [json.loads(x) for x in log.read_text().splitlines()]
    assert [r["status"] for r in recs] == ["error", "error"] and "_stop" not in recs[1]      # not the other two


@pytest.mark.parametrize("command, profile", [("page", "newsprint-2026"), ("ndnp", "ndnp-2026")])
def test_backend_glm_ocr_is_the_profile(command, profile, tmp_path, monkeypatch):
    """One way to read with GLM-OCR: the backend's name gives the profile, and the old way has a name of its own."""
    from newspaper_ocr import cli
    made, cmd = [], main if command == "page" else cli.ndnp
    base = [__file__] if command == "page" else [str(tmp_path / "batch"), "--outdir", str(tmp_path / "new")]
    (tmp_path / "batch").mkdir()

    def profiled(name, server, *a):
        made.append((name, server))
        raise click.ClickException("made")

    def old(**kw):
        made.append((kw["backend"], kw["markup"]))
        raise click.ClickException("made")
    monkeypatch.setattr(cli, "_profile_pipeline", profiled)
    monkeypatch.setattr(cli, "_build_pipeline", old)
    got = CliRunner().invoke(cmd, [*base, "--backend", "glm-ocr", "--server", "http://h:1/v1"])
    assert made.pop() == (profile, "http://h:1/v1") and "now reads" not in got.output
    got = CliRunner().invoke(cmd, [*base, "--backend", "glm-ocr"])
    assert made.pop() == (profile, None) and f"now reads as --profile {profile}" in got.output
    got = CliRunner().invoke(cmd, [*base, "--backend", "glm-ocr", "--detector", "paddlex", "--markup", "raw"])
    assert got.exit_code == 2 and not made and "--detector, --markup can't be used with --backend glm-ocr" in " ".join(
        got.output.split())
    CliRunner().invoke(cmd, [*base, "--backend", "glm-ocr-old", "--markup", "raw"])
    assert made.pop() == ("glm-ocr", "raw")
    got = CliRunner().invoke(cmd, [*base, "--backend", "glm-ocr-old", "--server", "http://h:1/v1"])
    assert got.exit_code == 2 and not made and "--server needs" in got.output


def test_model_names_the_model(monkeypatch):
    made = []
    monkeypatch.setattr(Pipeline, "from_profile", lambda name, server=None, output="text", **kw: made.append(kw) or 1 / 0)
    for server in ([], ["--server", "http://h:1/v1"]):
        CliRunner().invoke(main, [__file__, "--backend", "glm-ocr", "--model", "some/glm", *server])
    assert made == [{"model_id": "some/glm"}, {"model": "some/glm"}]
