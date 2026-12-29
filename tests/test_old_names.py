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


def test_old_imports_in_a_fresh_process():
    code = ("from newspaper_ocr.scheme import profile as P, runner; from newspaper_ocr.scheme.reader import crop_jpeg; "
            "import newspaper_ocr.scheme.fixes as F, newspaper_ocr.crops, newspaper_ocr.profiles; "
            "assert P is newspaper_ocr.profiles and crop_jpeg is newspaper_ocr.crops.crop_jpeg; "
            "assert F.__name__ == 'newspaper_ocr.fixes' and runner.Profile is P.Profile")
    r = subprocess.run([sys.executable, "-W", "always", "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stderr.count("DeprecationWarning: newspaper_ocr.scheme has moved") == 1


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
