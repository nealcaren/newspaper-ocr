"""Recording pages and replaying them (benchmarks/replay/replay.py), on the made-up page of test_verdict_golden."""
import importlib.util
import json
import shutil
from pathlib import Path

import pytest
import test_verdict_golden as G

from newspaper_ocr import verdict
from newspaper_ocr import crops as articles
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
    shutil.rmtree(tmp_path / "src")                            # a replay needs no images
    return tmp_path / "rec"


def test_replay_is_the_same_until_a_rule_changes(rec, monkeypatch):
    assert R.check(rec) == []
    doc = json.loads((rec / "expected" / "default" / "sn1" / "page_01.json").read_text(encoding="utf-8"))
    assert any("repeat" in r.get("fixes", []) for r in doc["regions"])
    (rec / "full.parquet").rename(rec / "away")                # not needed without --requests
    assert R.main(["check", str(rec)]) == 0
    monkeypatch.setattr(verdict, "implausible", lambda *a: False)
    diff = R.check(rec)
    assert diff and all("page_01" in f for f in diff)
    assert R.main(["check", str(rec)]) == 1


def test_an_older_recording_with_a_setting_since_removed(rec):
    meta = json.loads((rec / "meta.json").read_text(encoding="utf-8"))
    meta["settings"] |= dict(duplicates="off", mask_nested=False, join_boxes=False, gaps_first=False, mask_owned=False)
    (rec / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert R.check(rec) == []
    meta["settings"]["mask_owned"] = True                               # its crops were cut otherwise
    (rec / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="mask_owned"):
        R.check(rec)


def test_words_when_a_rule_blanks_more_or_less(rec, monkeypatch, capsys):
    calls = R._load(rec / "calls.json.gz")
    (rec / "calls.json.gz").unlink()                                    # as recorded at first: worked out again
    monkeypatch.setattr(verdict, "implausible", lambda t, box: "council" in t or len(t) > 50 and box[2] - box[0] < 20)
    assert R.check(rec) and "page failed" not in capsys.readouterr().out
    assert R._load(rec / "calls.json.gz") == calls
    monkeypatch.setattr(verdict, "implausible", lambda t, box: False)   # the speck has text now: no words for it
    assert R.check(rec) and "had no text when recorded" in capsys.readouterr().out


def test_expected_files_can_be_updated(rec, monkeypatch):
    monkeypatch.setattr(verdict, "implausible", lambda t, box: "council" in t or box[2] - box[0] < 20)  # another region blanked
    diff = R.check(rec, update=True)
    assert diff and R.check(rec) == []
    monkeypatch.undo()
    assert R.check(rec) == diff


def test_replay_notices_a_changed_fixer_rule(rec, monkeypatch):
    monkeypatch.setattr(verdict, "is_description", lambda *a: False)
    assert {f.split("/")[0] for f in R.check(rec)} == {"all_rules", "fixed"}


def test_replaying_the_servers_replies(rec, monkeypatch):
    assert R.check(rec, requests=True) == []
    monkeypatch.setattr(G.ServerReader, "max_tokens_for", lambda self, jpeg, scale=None: 7)
    diff = R.check(rec, requests=True)                                  # other requests than were recorded
    assert "requests that weren't recorded" in diff[-1]
    with pytest.raises(RuntimeError):
        R.check(rec, requests=True, update=True)


def test_a_missing_reply_is_reported_but_a_recorded_failure_is_not(rec):
    replies = R._load(rec / "replies.json.gz")
    assert None in replies.values()                                     # the failed read, which fails again
    del replies[next(k for k, r in replies.items() if r is None)]       # not recorded: the same files, but reported
    R._save(rec / "replies.json.gz", replies)
    assert R.check(rec, requests=True) == ["(1 requests that weren't recorded)"]


def test_recordings_are_never_overwritten(rec):
    with pytest.raises(FileExistsError):
        R.record(rec, [])
