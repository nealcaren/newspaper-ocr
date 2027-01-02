"""The scripts of the Library of Congress run (examples/loc_run)."""
import io, os, subprocess, sys
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq, pytest
from PIL import Image
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "examples/loc_run")]
import prepare_images as P, pack_text as K
from test_verify import _write
from newspaper_ocr import workqueue as W
from newspaper_ocr.runner import parquet_rels

SCHEMA = pa.schema([("key", pa.string()), ("lccn", pa.string()), ("date", pa.string()), ("batch", pa.string()), ("width", pa.int32()), ("height", pa.int32()),
                    ("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())]))], metadata={"huggingface": "{}"})

def jpg(shade, size=(40, 60)):
    b = io.BytesIO(); Image.new("L", size, shade).save(b, "JPEG"); return b.getvalue()

def put(src, year, state, batch, keys, n=0, data=None, size=(40, 60)):
    p = src / f"data/year={year}/state={state}/{batch}-{n:05d}.parquet"; p.parent.mkdir(parents=True, exist_ok=True)
    rows = [dict(key=k, lccn="sn1", date=f"{year}-01-02", batch=batch, width=size[0], height=size[1],
                 image=dict(bytes=data if data is not None else jpg(i * 7 % 255, size), path=f"{k}.jpg")) for i, k in enumerate(keys)]
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), p, row_group_size=7)
    return p

def manifest(out, name="t"):
    return pq.read_table(out / f"{name}.manifest.parquet").to_pylist()

def test_prepare(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    put(src, 1880, "Texas", "dlc_a_ver01", [f"a{i}" for i in range(50)])
    put(src, 1880, "Texas", "dlc_a_ver02", [f"a{i}" for i in range(40)])
    put(src, 1880, "North%20Carolina", "ncu_b_ver01", [f"b{i}" for i in range(30)])
    put(src, 1880, "Ohio", "ohi_ver01", ["o1"])
    put(src, 1881, "Texas", "dlc_a_ver02", ["later"])
    put(src, 1880, "Texas", "bad_ver02", ["x1", "x2"], data=jpg(3)[:200])
    put(src, 1880, "Texas", "bad_ver01", ["x1"])
    before = {p: p.read_bytes() for p in src.rglob("*.parquet")}
    args = [str(src), str(out), "--name", "t", "--year", "1880", "--region", "south", "--pages", "30", "--jobs", "2"]
    P.main(args)
    shards = sorted(out.glob("t-*.parquet"))
    rels = parquet_rels(shards)
    assert sorted(rels) == sorted(f"sn1/1880-01-02/{k}.jpg" for k in [f"a{i}" for i in range(50)] + [f"b{i}" for i in range(30)] + ["x1"])
    assert [pq.ParquetFile(s).metadata.num_rows for s in shards] == [27, 27, 27]
    m = manifest(out)
    by = lambda k: {(r["batch"], r["status"]) for r in m if r["key"] == k}
    assert by("a1") == {("dlc_a_ver01", "repeat"), ("dlc_a_ver02", "kept")} and by("a45") == {("dlc_a_ver01", "kept")}
    assert by("x1") == {("bad_ver02", "unreadable"), ("bad_ver01", "kept")} and by("x2") == {("bad_ver02", "unreadable")}
    assert {r["state"] for r in m} == {"Texas", "North Carolina"} and len(m) == 123
    assert pq.ParquetFile(shards[0]).schema_arrow.metadata[b"huggingface"] == b"{}"
    assert before == {p: p.read_bytes() for p in src.rglob("*.parquet")}
    # again: goes on; a lost shard is made again the same; a damaged one is refused
    old = shards[1].read_bytes(); shards[1].unlink(); P.main(args); assert shards[1].read_bytes() == old
    shards[1].write_bytes(old[:-400])
    with pytest.raises(SystemExit, match="1 of 3"): P.main(args)
    with pytest.raises(SystemExit, match="isn't what these"): P.main(args[:-4] + ["--pages", "20"])
    assert not list(out.glob(".*"))

def test_prepare_refuses_a_row_it_cannot_name(tmp_path):
    p = put(tmp_path / "s", 1880, "Texas", "b_ver01", ["k1", "k2"])
    t = pq.read_table(p).to_pylist()
    t[1]["key"], t[1]["lccn"] = "k1", "../up"
    pq.write_table(pa.Table.from_pylist(t, schema=SCHEMA), p)
    with pytest.raises(SystemExit, match="no usable"): P.main([str(tmp_path / "s"), str(tmp_path / "o"), "--name", "t"])

def test_prepare_goes_on_after_a_broken_file_and_leaves_out_what_another_run_kept(tmp_path):
    src, out = tmp_path / "s", tmp_path / "o"
    good = put(src, 1880, "Texas", "a_ver01", ["k1", "k2"])
    bad = put(src, 1880, "Ohio", "b_ver01", ["k2", "k3"])
    whole = bad.read_bytes(); bad.write_bytes(whole[:-50])
    args = [str(src), str(out), "--name", "t", "--jobs", "1"]
    with pytest.raises(SystemExit, match="b_ver01"): P.main(args)
    assert len(list((out / "t.checked").glob("*.json"))) == 1 and not list(out.glob("*.parquet"))   # the good one's
    bad.write_bytes(whole)
    P.main([str(src), str(out), "--name", "south", "--region", "south", "--jobs", "1"])
    P.main([str(src), str(out), "--name", "other", "--region", "other", "--jobs", "1", "--not-in", str(out / "south.manifest.parquet")])
    assert parquet_rels([out / "other-0001.parquet"]) == ["sn1/1880-01-02/k3.jpg"]
    assert [r["status"] for r in manifest(out, "other")] == ["elsewhere", "kept"]
    # a manifest cut short isn't believed
    m = out / "south.manifest.parquet"; pq.write_table(pq.read_table(m).slice(0, 1), m)
    with pytest.raises(SystemExit, match="isn't what these"): P.main([str(src), str(out), "--name", "south", "--region", "south", "--jobs", "1"])

def test_prepare_says_so_when_something_is_wrong(tmp_path, monkeypatch):
    src, out = tmp_path / "s", tmp_path / "o"
    p = put(src, 1880, "Texas", "a_ver01", ["k1", "k2", "k3"])
    good = p.read_bytes()
    args = [str(src), str(out), "--name", "t", "--jobs", "1"]
    t = pq.read_table(p).to_pylist(); t[0]["key"] = "k2"                    # another page's key: not a repeat
    pq.write_table(pa.Table.from_pylist(t, schema=SCHEMA), p)
    with pytest.raises(SystemExit, match="isn't its key"): P.main(args)
    p.write_bytes(good)
    (tmp_path / "want").write_text("data/year=1880/state=Ohio/x-00000.parquet\n")
    with pytest.raises(SystemExit, match="Ohio"): P.main(args + ["--expected", str(tmp_path / "want")])
    def walk(top, onerror): onerror(PermissionError("no"))
    with monkeypatch.context() as m:
        m.setattr(P.os, "walk", walk)
        with pytest.raises(PermissionError): P.main(args)
    P.main(args + ["--plan"])
    assert not (out / "t.done").exists()
    other = [str(src), str(out), "--name", "u", "--jobs", "1", "--not-in", str(out / "t.manifest.parquet")]
    with pytest.raises(SystemExit, match="isn't finished"): P.main(other)
    (out / ".t.lock").write_text("")
    with pytest.raises(SystemExit, match="another run"): P.main(args)
    (out / ".t.lock").unlink(); (out / ".t-0001.parquet.ab.tmp").write_text("")
    P.main(args)
    assert (out / "t.done").exists() and not list(out.glob(".*"))
    with pytest.raises(SystemExit, match="no page is left"): P.main(other)
    (out / "t.manifest.parquet").unlink(); (out / "t-0001.parquet").unlink()  # moved away, and only planned again
    P.main(args + ["--plan"])
    with pytest.raises(SystemExit, match="isn't finished"): P.main(other)
    (src / "data/year=1880/state=Iowa").write_text("")
    with pytest.raises(OSError, match="should be a folder"): P.main(args)
    (src / "data/year=1880/state=Iowa").unlink()
    q = put(src, 1880, "Ohio", "b_ver01", ["z"])
    pq.write_table(pq.read_table(q).drop_columns(["width"]), q)
    with pytest.raises(SystemExit, match="same columns"): P.main([str(src), str(tmp_path / "o2"), "--name", "t", "--jobs", "1"])

def setup(tmp_path, n=4):
    site, pages = tmp_path / "site", [f"sn1/1880-01-0{i}/p1" for i in range(1, n + 1)]
    for p in pages: _write(site, p)
    W.create(tmp_path / "q", {"s-1": [p + ".jpg" for p in pages[:2]], "s-2": [p + ".jpg" for p in pages[2:]]}, settings=[], profile={})
    q = W.Queue(tmp_path / "q")
    c = q.claim("read", "s-1", "me"); q.finish("read", c)
    man = tmp_path / "m.parquet"
    pq.write_table(pa.Table.from_pylist([dict(page_path=p + ".jpg", key=f"k{i}", lccn="sn1", status="kept", file="f", row=i, error="", shard="s-1", place=i) for i, p in enumerate(pages)]), man)
    return site, pages, q, man, ["pack", str(tmp_path / "q"), str(site), str(tmp_path / "packed"), "--manifest", str(man), "--jobs", "2"]

def tree(site): return {p.relative_to(site).as_posix(): p.read_bytes() for p in site.rglob("*") if p.is_file()}

def test_pack_remove_unpack(tmp_path):
    site, pages, q, man, args = setup(tmp_path)
    before = tree(site)
    assert K.main(args) == 0 and tree(site) == before                        # nothing goes without --remove
    f = tmp_path / "packed/s-1.parquet"
    assert sorted(p.name for p in (tmp_path / "packed").iterdir()) == ["s-1.parquet", "s-1.parquet.sha256"]
    rows = pq.read_table(f).to_pylist()
    assert [r["key"] for r in rows] == ["k0", "k1"] and rows[0]["site"] == before[pages[0] + ".json"] and "status" not in rows[0]
    assert K.main(args + ["--remove"]) == 0
    assert set(tree(site)) == {k for k in before if "01-03" in k or "01-04" in k} and not (site / "sn1/1880-01-01").exists()
    assert K.main(args + ["--remove"]) == 0                                 # again: nothing to do
    assert K.main(["unpack", str(f), str(site)]) == 0 and tree(site) == before
    (site / (pages[0] + ".json")).write_text("{}"); (site / (pages[1] + ".json")).unlink()
    assert K.main(["unpack", str(f), str(site)]) == 1 and not (site / (pages[1] + ".json")).exists()

def test_a_pack_made_without_the_manifest_is_not_taken_for_one_with_it(tmp_path):
    site, pages, q, man, args = setup(tmp_path)
    assert K.main([x for x in args if x not in ("--manifest", str(man))]) == 0
    before = tree(site)
    assert K.main(args + ["--remove"]) == 1 and tree(site) == before

def test_a_changed_file_is_not_removed(tmp_path):
    site, pages, q, man, args = setup(tmp_path)
    K.main(args)
    p = site / (pages[1] + ".words.json"); p.write_text(p.read_text() + " ")
    before = tree(site)
    assert K.main(args + ["--remove"]) == 1 and tree(site) == before
    # cut short: one page gone, the other changed -> stays; changed back -> goes
    for x in (site / "sn1/1880-01-01").iterdir(): x.unlink()
    before = tree(site)
    assert K.main(args + ["--remove"]) == 1 and tree(site) == before
    p.write_text(p.read_text()[:-1]); (site / (pages[1] + ".json")).unlink()
    assert K.main(args + ["--remove"]) == 0 and not (site / "sn1/1880-01-02").exists()

def test_an_unsound_page_keeps_its_shard_unpacked(tmp_path):
    site, pages, q, man, args = setup(tmp_path)
    (site / (pages[0] + ".json")).write_text("{")
    assert K.main(args + ["--remove"]) == 1 and not list((tmp_path / "packed").iterdir()) and len(tree(site)) == 12

def test_only_a_sound_pack_of_all_the_pages_lets_files_go(tmp_path):
    site, pages, q, man, args = setup(tmp_path)
    K.main(args)
    f = tmp_path / "packed/s-1.parquet"
    good, before = f.read_bytes(), tree(site)
    for at in range(4, len(good), 97):                                      # one flipped bit, anywhere
        bad = bytearray(good); bad[at] ^= 4
        f.write_bytes(bad)
        assert K.main(["check", str(f)]) == 1, at
    assert K.main(["check", str(f)]) == 1 and K.main(args) == 1 and K.main(args + ["--remove"]) == 1 and tree(site) == before
    f.write_bytes(good)
    assert K.main(["check", str(f)]) == 0
    for x in (site / "sn1/1880-01-01").iterdir(): x.unlink()                # some are gone, and the pack is another shard's
    pq.write_table(pa.Table.from_pylist([dict(r, page_path="else/" + r["page_path"]) if i == 0 else r for i, r in enumerate(pq.read_table(f).to_pylist())]), f)
    (tmp_path / "packed/s-1.parquet.sha256").write_text(K.file_sha(f) + "  s-1.parquet\n")
    before = tree(site)
    assert K.main(args + ["--remove"]) == 1 and tree(site) == before
    f.write_bytes(good); (tmp_path / "packed/s-1.parquet.sha256").write_text(K.file_sha(f) + "  s-1.parquet\n")
    (tmp_path / "packed/.s-1.lock").write_text("")
    assert K.main(args + ["--remove"]) == 1 and tree(site) == before
    (tmp_path / "packed/.s-1.lock").unlink()
    assert K.main(args + ["--remove"]) == 0 and not (site / "sn1/1880-01-02").exists()
