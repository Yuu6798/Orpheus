"""check.rebuild: フォルダーを控え、作り直した物が同じか・違うならどの配列がどれだけかを答える。"""
import shutil
import struct
import zipfile
import zlib

import numpy as np
import pytest
from m3d_parameters import validator
from model3d import executor, ledger
from model3d.io import ToolError, atomic_json, atomic_npz, read_json
from PIL import Image

GROUPS = {"形": ["parts/*.npz"], "絵と表": ["*.png", "*.json"], "シーン": ["*.blend"]}


def build(folder, shift=0.0, level=6, stamp=b"first"):
    """作り直しの代わり: 中身の同じファイルを、圧縮のしかただけ変えて書ける。"""
    (folder / "parts").mkdir(parents=True)
    points = np.arange(30, dtype=np.float32).reshape(10, 3)
    points[4, 1] += shift
    save = np.savez if level else np.savez_compressed
    save(folder / "parts/body.npz", co=points, tris=np.arange(9).reshape(3, 3), names=np.array(["a", "b"]))
    np.savez(folder / "parts/scratch.npz", noise=np.random.default_rng().random(3))
    y, x = np.mgrid[0:20, 0:30]
    Image.fromarray(np.stack([x * 8, y * 12, x + y], axis=2).astype(np.uint8)).save(folder / "face.png", compress_level=level)
    (folder / "table.json").write_text('{"a": 1}', encoding="utf-8")
    (folder / "scene.blend").write_bytes(stamp)
    return folder


def step(tmp_path, parameters, ledger_path=None, outputs=("report",)):
    """工程として 1 回通し、(結果, 報告, 台帳のパス) を返す。"""
    made = {"id": "same", "operation": "check.rebuild", "parameters": parameters, "outputs": {name: f"{name}.json" for name in outputs}}
    recipe = {"schema_version": "model3d-recipe/0.1", "name": "rebuild", "inputs": {}, "steps": [made]}
    if ledger_path:
        recipe["inputs"]["ledger"], made["inputs"] = {"path": str(ledger_path)}, {"ledger": "$inputs.ledger"}
    atomic_json(tmp_path / "recipe.json", recipe)
    out = tmp_path / f"runs{len(list(tmp_path.glob('runs*')))}"
    result = executor.run_recipe(tmp_path / "recipe.json", out)
    found = {name: next(iter(out.rglob(f"{name}.json")), None) for name in outputs}
    return result, read_json(found["report"]) if found.get("report") else None, found.get("ledger")


@pytest.fixture
def frozen(tmp_path):
    build(tmp_path / "first")
    result, report, path = step(tmp_path, {"folder": "first", "groups": GROUPS, "skip": ["parts/scratch.npz"], "size_only": ["*.blend"]},
                                outputs=("ledger", "report"))
    assert result["status"] == "succeeded" and report["pass"] is None and report["groups"]["形"] == {"files": 1, "arrays": 3}
    return path


def test_the_same_contents_match_even_when_compressed_differently(tmp_path, frozen):
    build(tmp_path / "again", level=0, stamp=b"another run")
    assert (tmp_path / "first/parts/body.npz").read_bytes() != (tmp_path / "again/parts/body.npz").read_bytes()
    assert (tmp_path / "first/face.png").read_bytes() != (tmp_path / "again/face.png").read_bytes()
    result, report, _ = step(tmp_path, {"folder": "again"}, frozen)
    assert result["status"] == "succeeded" and report["pass"] is True
    assert (report["files"], report["same"], report["arrays"]) == (3, 3, 3)
    assert report["groups"]["シーン"]["size_only"] == {"scene.blend": [5, 11]}       # .blend は大きさを並べるだけ


def test_a_changed_array_is_named_with_its_size(tmp_path, frozen):
    build(tmp_path / "moved", shift=0.25)
    result, report, _ = step(tmp_path, {"folder": "moved", "original": "first"}, frozen)
    assert result["status"] == "needs_review" and "形: parts/body.npz が違います（配列 co）" in result["steps"]["same"]["unresolved"][0]
    apart = report["groups"]["形"]["different"][0]
    assert apart["changed"] == ["co"] and apart["difference"]["co"] == {"changed": 1, "values": 30, "largest": 0.25}
    for more in ({}, {"original": "moved"}):                                         # 元のファイルが無いか、台帳の控えと変わっていれば、差は出さない
        without = step(tmp_path, {"folder": "moved", "report_only": True, **more}, frozen)
        assert without[0]["status"] == "succeeded" and "difference" not in without[1]["groups"]["形"]["different"][0]
    with pytest.raises(ToolError, match="不合格"):
        executor_error(tmp_path, {"folder": "moved", "strict": True}, frozen)


def executor_error(tmp_path, parameters, ledger_path):
    from model3d.ops import get

    class Context:
        tools, step_dir, recipe_dir = {}, tmp_path, tmp_path
    return get("check.rebuild").function({"ledger": ledger_path}, parameters, {}, Context())


def test_missing_and_new_files_and_other_kinds(tmp_path, frozen):
    folder = build(tmp_path / "part")
    (folder / "table.json").write_text('{"a": 2}', encoding="utf-8")
    pixels = np.asarray(Image.open(folder / "face.png")).copy()
    pixels[3, 4, 1] ^= 1
    Image.fromarray(pixels).save(folder / "face.png")
    shutil.copy(folder / "face.png", folder / "new.png")
    (folder / "parts/body.npz").unlink()
    report = step(tmp_path, {"folder": "part", "original": "first"}, frozen)[1]
    rows = report["groups"]
    assert rows["形"]["missing"] == ["parts/body.npz"] and rows["絵と表"]["extra"] == ["new.png"]
    different = {row["file"]: row for row in rows["絵と表"]["different"]}
    assert different["face.png"]["difference"] == {"changed": 1, "values": 1800, "largest": 1.0}
    assert different["table.json"]["kind"] == "bytes" and "difference" not in different["table.json"]
    assert report["failures"] == ["形: parts/body.npz がありません", "絵と表: face.png が違います", "絵と表: table.json が違います"]


def test_arrays_that_appear_vanish_or_change_shape(tmp_path):
    for name, arrays in (("a", {"co": np.zeros((4, 3)), "gone": np.ones(2), "same": np.array([np.nan, 1.0])}),
                         ("b", {"co": np.zeros((5, 3)), "came": np.ones(2), "same": np.array([np.nan, 1.0])})):
        atomic_npz(tmp_path / name / "p.npz", **arrays)
    book = {"schema_version": ledger.LEDGER, "groups": {"g": ["*.npz"]}, "files": ledger.collect(tmp_path / "a", {"g": ["*.npz"]})}
    row = ledger.compare(ledger.check_ledger(book), tmp_path / "b", tmp_path / "a")["g"]["different"][0]
    assert (row["changed"], row["removed"], row["added"]) == (["co"], ["gone"], ["came"])
    assert row["difference"]["co"] == {"shape": [[4, 3], [5, 3]]}
    assert ledger.gap(np.array([1.0, np.inf]), np.array([1.0, 2.0])) == {"changed": 1, "values": 2, "largest": None}   # 無限の差は数にしない
    assert ledger.gap(np.ones(1, np.float32), np.ones(1)) == {"dtype": ["<f4", "<f8"], "changed": 0, "values": 1, "largest": None}


def test_arrays_with_named_fields_keep_their_field_names_and_types(tmp_path):
    """欄のある型は、欄の名前や型だけが変わっても違うと分かる（大きさとバイトは同じ）。"""
    for name, dtype in (("a", [("x", "<f8")]), ("b", [("id", "<i8")])):
        atomic_npz(tmp_path / name / "p.npz", row=np.zeros(3, dtype))
        atomic_json(tmp_path / f"{name}.json", {"schema_version": ledger.LEDGER, "groups": {"g": ["*.npz"]},
                                                "files": ledger.collect(tmp_path / name, {"g": ["*.npz"]})})
    book = ledger.check_ledger(read_json(tmp_path / "a.json"))
    assert ledger.compare(book, tmp_path / "a")["g"]["different"] == []
    row = ledger.compare(book, tmp_path / "b", tmp_path / "a")["g"]["different"][0]
    assert row["changed"] == ["row"]
    assert row["difference"]["row"] == {"dtype": ["[('x', '<f8')]", "[('id', '<i8')]"], "changed": 3, "values": 3}


@pytest.mark.parametrize(("old", "new", "changed", "largest"), [
    (np.array([2 ** 53, 7], np.int64), np.array([2 ** 53 + 1, 7], np.int64), 1, 1.0),                      # 小数に直すと同じ値になる
    (np.array([-2 ** 63], np.int64), np.array([2 ** 63 - 1], np.int64), 1, float(2 ** 64 - 1)),            # 差が 64 ビットに収まらない
    (np.array([2 ** 63 + 1], np.uint64), np.array([-1], np.int64), 1, float(2 ** 63 + 2)),
    (np.array([0, 255], np.uint8), np.array([255, 255], np.uint8), 1, 255.0),
    (np.array([True, False]), np.array([True, True]), 1, 1.0),
    (np.array([2 ** 53 + 1, 3]), np.array([2.0 ** 53, 3.0]), 1, 0.0),                                      # 整数と小数。違う数は数え、差は小数で出す
    (np.array(4), np.array(4.5), 1, 0.5),
    (np.array([np.nan, 1.0]), np.array([np.nan, 1.5]), 1, 0.5),                                            # NaN どうしは同じ
    (np.ones(1, np.longdouble), np.ones(1, np.longdouble) + np.finfo(np.longdouble).eps, 1, float(np.finfo(np.longdouble).eps)),
])
def test_numbers_are_compared_without_rounding(old, new, changed, largest):
    row = ledger.gap(old, new)
    assert (row["changed"], row["largest"]) == (changed, largest)


def test_a_grey_16_bit_picture_keeps_its_values(tmp_path):
    Image.fromarray(np.arange(12, dtype=np.uint16).reshape(3, 4) * 5000).save(tmp_path / "deep.png")
    assert ledger.describe(tmp_path / "deep.png")["dtype"] == "<u2"                  # 灰色の 16 ビットは、丸めずに画素で控えられる


def test_pictures_that_pixels_cannot_tell_apart_are_compared_by_bytes(tmp_path):
    """読むと同じ画素になってしまう 2 枚（透ける色を決めた 16 ビットと 4 ビットの灰色、2 コマ目だけが違う動く PNG）を、違うと言う。"""
    def grey(value, path):
        Image.fromarray(np.array([[300 + value, 7]], np.uint16)).save(path, transparency=7)

    def coarse_grey(value, path):                                                                          # Pillow では書けないので、塊を並べる
        chunks = {b"IHDR": struct.pack(">IIBBBBB", 2, 1, 4, 0, 0, 0, 0), b"tRNS": struct.pack(">H", 5 + value), b"IDAT": zlib.compress(b"\0\x56"), b"IEND": b""}
        path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"".join(struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
                                                         for kind, data in chunks.items()))

    def moving(value, path):
        Image.new("RGB", (4, 4)).save(path, save_all=True, append_images=[Image.new("RGB", (4, 4), (9 + value, 0, 0))], duration=50)

    for save in (grey, coarse_grey, moving):
        rows = []
        for value in (0, 1):
            save(value, tmp_path / "picture.png")
            Image.open(tmp_path / "picture.png").load()                                                    # 壊れた絵ではない
            rows.append(ledger.describe(tmp_path / "picture.png"))
        assert [row["kind"] for row in rows] == ["bytes", "bytes"] and rows[0]["sha256"] != rows[1]["sha256"], save.__name__


def test_an_archive_with_a_note_beside_the_arrays(tmp_path):
    """npz に配列でないファイルが混ざっていても、控えて比べられる。中身のバイトが同じでも、配列とは区別する。"""
    def mixed(name, data, **arrays):
        np.savez(tmp_path / "mixed.npz", co=np.arange(3), **arrays)
        with zipfile.ZipFile(tmp_path / "mixed.npz", "a") as file:
            file.writestr(name, data)
        return ledger.describe(tmp_path / "mixed.npz")

    rows = [mixed("note", note)["arrays"] for note in (b"", b"first", b"other")]
    assert [row["note"]["shape"] for row in rows] == [[0], [5], [5]] and rows[1]["co"] == rows[2]["co"] and rows[1]["note"] != rows[2]["note"]
    np.savez(tmp_path / "mixed.npz", co=np.arange(3), note=np.frombuffer(b"first", np.uint8))
    assert ledger.describe(tmp_path / "mixed.npz")["arrays"]["note"] != rows[1]["note"]
    assert mixed("note", b"first", note=np.arange(2))["kind"] == "bytes"                                  # 同じ名前の配列があると、片方しか読めない


def spoiled(good, at, data):
    """at バイト目からを data に書き換えた中身。"""
    return good[:at] + data + good[at + len(data):]


@pytest.mark.parametrize("name, damage", [
    pytest.param("parts/body.npz", lambda good: b"", id="empty"),
    pytest.param("parts/body.npz", lambda good: good[:len(good) // 2], id="half_written"),
    pytest.param("parts/body.npz", lambda good: b"not a zip", id="not_a_zip"),
    pytest.param("parts/body.npz", lambda good: spoiled(good, 60, b"\xff" * 30), id="packed_data"),              # 圧縮した中身の途中
    pytest.param("parts/body.npz", lambda good: spoiled(good, good.index(b"PK\x01\x02") + 8, b"\1"), id="locked"),     # 目次の、鍵つきの印
    pytest.param("face.png", lambda good: spoiled(good, 33, b"\0\0\0\n"), id="picture_length"),                # 1 つ目の IDAT の長さ
])
def test_a_broken_file_is_different_instead_of_stopping(tmp_path, frozen, name, damage):
    """書きかけや壊れたファイルがあっても、照合は止まらず、バイトで比べて「違う」と言う。"""
    path = build(tmp_path / "again", level=0) / name
    good = path.read_bytes()
    path.write_bytes(damage(good))
    assert path.read_bytes() != good and ledger.describe(path)["kind"] == "bytes"
    report = step(tmp_path, {"folder": "again", "original": "first"}, frozen)[1]
    assert report["pass"] is False and report["same"] == report["files"] - 1
    assert [line for line in report["failures"] if name in line and "違います" in line]


def test_bad_settings_stop(tmp_path, frozen):
    for parameters, message in (({"folder": "nowhere"}, "フォルダーがありません"), ({"folder": "first", "groups": GROUPS}, "台帳に書いてある物"),
                                ({"folder": "first", "wobble": 1}, "知らないパラメーター")):
        with pytest.raises(ToolError, match=message):
            executor_error(tmp_path, parameters, frozen)
    broken = tmp_path / "book.json"
    atomic_json(broken, {**read_json(frozen), "files": {}})
    with pytest.raises(ToolError, match="groups と files"):
        executor_error(tmp_path, {"folder": "first"}, broken)
    atomic_json(broken, {"schema_version": "model3d-frames/0.1"})
    with pytest.raises(ToolError, match="check.rebuild が書いた台帳"):
        executor_error(tmp_path, {"folder": "first"}, broken)
    for pattern in ("../*.npz", "/etc/*", "C:/x/*", "a\\b", ""):
        with pytest.raises(ToolError, match="folder の中を"):
            ledger.check_patterns([pattern], "groups.g")
    from model3d.ops import get

    class Context:
        tools, step_dir, recipe_dir = {}, tmp_path, tmp_path
    run = get("check.rebuild").function
    for parameters, outputs, message in (({"folder": "first", "groups": {"g": ["*.exr"]}}, {"ledger": tmp_path / "l.json"}, "1 つも無い"),
                                         ({"folder": "first"}, {"ledger": tmp_path / "l.json"}, "groups"),
                                         ({"folder": "first", "groups": GROUPS}, {}, "出力 ledger"),
                                         ({"folder": "first", "groups": GROUPS, "original": "first"}, {"ledger": tmp_path / "l.json"}, "original")):
        with pytest.raises(ToolError, match=message):
            run({}, parameters, outputs, Context())


def test_the_published_settings(tmp_path):
    check = validator("check.rebuild")
    check.validate({"folder": "parts", "groups": GROUPS, "skip": ["x/*"], "size_only": ["*.blend"]})
    check.validate({"folder": "parts", "original": None, "report_only": True})
    for bad in ({}, {"folder": ""}, {"folder": "a", "groups": {}}, {"folder": "a", "groups": {"g": []}}, {"folder": "a", "skip": "x"}):
        assert not check.is_valid(bad), bad
