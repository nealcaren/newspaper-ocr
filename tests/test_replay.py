"""Recording pages and replaying them (benchmarks/replay/replay.py), on the made-up page of test_verdict_golden."""
import importlib.util
import json
import shutil
from pathlib import Path

import pytest
import test_verdict_golden as G

from newspaper_ocr.scheme import articles, fixes, outputs
from newspaper_ocr.word_geometry import has_wordfreq

pytest.importorskip("pyarrow")
if not has_wordfreq():
    pytest.skip("needs wordfreq", allow_module_level=True)

_spec = importlib.util.spec_from_file_location(
    "replay", Path(__file__).parents[1] / "benchmarks" / "replay" / "replay.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


@pytest.fixture
def rec(tmp_path, monkeypatch):
    src = tmp_path / "src" / "sn1"
    src.mkdir(parents=True)
    G.write_source(src)
    layout = articles.layout
    monkeypatch.setattr(articles, "layout", lambda image, detector=None, processor=None, **kw:
                        layout(image, detector, G.Processor(), **kw))
    meta = R.record(tmp_path / "rec", [src / "page_01.png"], input_root=tmp_path / "src", workers=0,
                    detector=G.Layout(), reader=G.Server(concurrency=2), words=G.Words())
    assert (meta["pages"], meta["regions"], meta["failed_reads"]) == (1, len(G.REGIONS), 1)
    shutil.rmtree(tmp_path / "src")                            # a replay needs neither the images nor their ALTO
    return tmp_path / "rec"


def test_replay_is_the_same_until_a_rule_changes(rec, monkeypatch):
    assert R.check(rec) == []
    doc = json.loads((rec / "expected" / "default" / "sn1" / "page_01.json").read_text(encoding="utf-8"))
    assert any("duplicates:n=3" in r.get("fixes", []) for r in doc["regions"])       # the LoC ALTO came along
    (rec / "full.parquet").rename(rec / "away")                # not needed without --requests
    assert R.main(["check", str(rec)]) == 0
    monkeypatch.setattr(outputs, "implausible", lambda *a: False)
    diff = R.check(rec)
    assert diff and all("page_01" in f for f in diff)
    assert R.main(["check", str(rec)]) == 1


def test_replay_notices_a_changed_fixer_rule(rec, monkeypatch):
    monkeypatch.setattr(fixes, "is_description", lambda *a: False)
    assert {f.split("/")[0] for f in R.check(rec)} == {"all_rules", "fixed"}


def test_replaying_the_servers_replies(rec, monkeypatch):
    assert R.check(rec, requests=True) == []
    monkeypatch.setattr(G.ServerReader, "max_tokens_for", lambda self, jpeg, scale=None: 7)
    assert R.check(rec, requests=True)                                  # other requests than were recorded


def test_recordings_are_never_overwritten(rec):
    with pytest.raises(FileExistsError):
        R.record(rec, [])
