"""The names from before #140 (newspaper_ocr.scheme, ``scheme``, ``scheme-fix``) still work."""
import importlib
import subprocess
import sys

import pytest

from newspaper_ocr import cli

MOVED = dict(runner="runner", profile="profiles", articles="crops", reader="recognizers.server",
             duplicates="duplicates", outputs="outputs", fixes="fixes")


@pytest.mark.parametrize("old, new", MOVED.items())
def test_an_old_module_is_the_new_one(old, new):
    assert importlib.import_module("newspaper_ocr.scheme." + old) is importlib.import_module("newspaper_ocr." + new)


def _fresh(code):
    r = subprocess.run([sys.executable, "-W", "always", "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stderr


def test_old_imports_in_a_fresh_process():
    old = "; ".join(f"import newspaper_ocr.scheme.{o} as m{i}" for i, o in enumerate(MOVED))      # before the new ones
    same = "; ".join(f"assert m{i} is importlib.import_module('newspaper_ocr.{n}')"
                     for i, n in enumerate(MOVED.values()))
    err = _fresh(f"import importlib; {old}; {same}")
    assert err.count("DeprecationWarning: newspaper_ocr.scheme has moved") == 1


def test_names_that_scripts_import():
    _fresh("from newspaper_ocr.scheme.reader import CROP_PAD, PAD, Read, ServerReader, crop_jpeg; "
           "from newspaper_ocr.scheme.duplicates import alto_census, detected_census, remove_duplicates; "
           "from newspaper_ocr.scheme.fixes import PICTURES, find_spills, is_description; "
           "from newspaper_ocr.scheme.profile import PROFILES; from newspaper_ocr.scheme import runner, articles; "
           "from newspaper_ocr.cli import scheme, scheme_fix")


@pytest.mark.parametrize("old, new", [("scheme", "run"), ("scheme-fix", "fix")])
def test_old_commands(old, new, monkeypatch, capsys, tmp_path):
    out = {}
    monkeypatch.chdir(tmp_path)
    for name in (old, new):
        monkeypatch.setattr(sys, "argv", ["newspaper-ocr", name, "--help"])
        with pytest.raises(SystemExit) as e:
            cli.entry()
        assert e.value.code == 0
        out[name] = capsys.readouterr()
    assert out[old].out == out[new].out and f"Usage: newspaper-ocr {new} " in out[new].out
    assert f"now newspaper-ocr {new}" in out[old].err and not out[new].err     # said on stderr, never in the output


def test_an_old_command_runs_and_keeps_its_exit_code(monkeypatch, tmp_path):
    ran = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("newspaper_ocr.fixes.fix_tree", lambda *a, **kw: ran.append(a) or dict(pages=0))
    (tmp_path / "scheme").mkdir()                                       # a folder with the command's name isn't a page
    for args, code in ((["scheme-fix", "."], 0), (["scheme-fix", "nowhere"], 2), (["scheme"], 2)):
        monkeypatch.setattr(sys, "argv", ["newspaper-ocr", *args])
        with pytest.raises(SystemExit) as e:
            cli.entry()
        assert e.value.code == code, args
    assert len(ran) == 1
    (tmp_path / "scheme-fix").write_bytes(b"")                          # but a file is
    monkeypatch.setattr(cli, "main", lambda: ran.append("page"))
    monkeypatch.setattr(sys, "argv", ["newspaper-ocr", "scheme-fix"])
    cli.entry()
    assert ran[-1] == "page"
