"""JSON の形式の登録簿と、古い版から今の版への写し。"""
import json
import os
from pathlib import Path

import pytest

from mv_pipeline import format_id, format_migrate
from mv_pipeline.io import PipelineError, atomic_json, read_json, sha256
from orpheus_catalog import capabilities_cli, formats
from orpheus_catalog._capability_catalog_impl import CatalogError
from orpheus_catalog.format_scan import scan

ROOT = Path(__file__).parents[1]
REGISTRY = ROOT / "src/orpheus_catalog/formats.json"


@pytest.fixture(scope="module")
def found():
    return scan(ROOT)


def test_every_format_in_the_source_is_registered(found):
    """新しい版付きの形式を書いて、登録し忘れると落ちる。役割と説明だけは人が書く。"""
    if os.environ.get("ORPHEUS_UPDATE_GOLDEN"):
        document = json.loads(REGISTRY.read_text(encoding="utf-8"))
        skipped = {row["name"] for row in document["not_formats"]}
        actual = formats.derive({name: seen for name, seen in found.items() if name not in skipped})
        written = {row["name"]: row for row in document["formats"]}
        assert not set(actual) - set(written), f"formats.json に name・role・summary を足してください: {sorted(set(actual) - set(written))}"
        document["formats"] = [{**written[name], **row} for name, row in actual.items()]
        REGISTRY.write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        formats._document.cache_clear()
    assert formats.compare(found) == [], "ORPHEUS_UPDATE_GOLDEN=1 で、読む側・書く側の欄を書き直せます"
    assert formats.shape_errors() == []


def test_missing_stale_and_dead_entries_are_reported(found):
    document = formats.load()
    row = next(row for row in document["formats"] if row["name"] == "fx-shot")
    row["versions"] = row["versions"][:-1]
    document["formats"] = [row for row in document["formats"] if row["name"] != "story-board"]
    document["formats"].append({**row, "name": "zz-gone"})
    codes = {(error["code"], error["name"]) for error in formats.compare(found, document)}
    assert codes == {("UNREGISTERED_FORMAT", "story-board"), ("STALE_FORMAT", "fx-shot"), ("UNKNOWN_FORMAT", "zz-gone")}


def test_scan_sees_names_built_from_constants(tmp_path):
    package = tmp_path / "src/mv_pipeline"
    package.mkdir(parents=True)
    (package / "a.py").write_text('KIND = "sample-kind/0.2"\ndef save():\n    return {"schema_version": KIND}\n', encoding="utf-8")
    (package / "b.py").write_text('from .a import KIND\ndef read(data):\n    if data.get("schema_version") != KIND:\n        raise ValueError\n',
                                  encoding="utf-8")
    seen = scan(tmp_path)["sample-kind/0.2"]
    assert seen["writers"] == {"src/mv_pipeline/a.py"} and seen["readers"] == {"src/mv_pipeline/b.py"} and seen["keys"] == {"schema_version"}


def test_every_registered_json_schema_opens_and_names_its_version():
    from jsonschema.validators import validator_for
    seen = 0
    for row in formats.load()["formats"]:
        for version, place in row["schemas"].items():
            schema = formats.schema(f"{row['name']}/{version}")["schema"]
            validator_for(schema).check_schema(schema)
            assert f"{row['name']}/{version}" in json.dumps(schema), place
            seen += 1
    assert seen >= 48


def test_listing_and_lookup(capsys):
    full = formats.listing()
    assert full["total"] == full["count"] and {row["name"] for row in full["unversioned"]} >= {"analysis", "gate-config"}
    assert all(not row["schema"] for row in formats.listing(without_schema=True)["formats"])
    assert formats.show("fx-shot/0.1")["compatibility"] == "reads-older"
    with pytest.raises(CatalogError):
        formats.show("fx-shot/9.9")
    with pytest.raises(CatalogError):
        formats.schema("story-tick")
    assert capabilities_cli.main(["--compact", "formats", "--key", "format"]) == 0
    assert json.loads(capsys.readouterr().out)["result"]["count"] == full["by_key"]["format"]


def test_one_reader_accepts_the_three_keys_and_refuses_two_answers():
    for key in format_id.KEYS:
        assert format_id.format_name({key: "sample/1"}) == "sample/1"
    assert format_id.identify({"schema": "sample/1", "schema_version": "sample/1"}) == ("schema_version", "sample/1")
    assert format_id.identify({"format": "wav"}) is None and format_id.identify([]) is None
    with pytest.raises(PipelineError):
        format_id.identify({"schema": "sample/1", "schema_version": "sample/2"})


def _shot(tmp_path, name, **changes):
    from PIL import Image
    Image.new("RGB", (64, 48), (30, 40, 50)).save(tmp_path / "base.png")
    path = tmp_path / name
    atomic_json(path, {"schema_version": "fx-shot/0.1", "output": {"width": 64, "height": 48, "fps": 10}, "duration_s": 1.0,
                       "assets": {"base": "base.png"}, **changes})
    return path


def test_an_old_shot_is_copied_without_touching_the_original(tmp_path):
    from mv_pipeline.fx import spec
    source = _shot(tmp_path, "old.json", x_memo="残す")
    before = source.read_bytes()
    report = format_migrate.migrate(source, tmp_path / "new.json")
    assert source.read_bytes() == before and report["source_sha256"] == sha256(source)
    new = read_json(tmp_path / "new.json")
    assert new["schema_version"] == spec.SCHEMA_VERSION == report["to"] and new["x_memo"] == "残す"
    assert spec.load_spec(tmp_path / "new.json").data["duration_s"] == 1.0
    with pytest.raises(PipelineError, match="既にあります"):
        format_migrate.migrate(source, tmp_path / "new.json")
    with pytest.raises(PipelineError, match="すでに今の版"):
        format_migrate.migrate(tmp_path / "new.json", tmp_path / "again.json")
    (tmp_path / "sub").mkdir()
    with pytest.raises(PipelineError, match="同じフォルダー"):
        format_migrate.migrate(source, tmp_path / "sub/new.json")


def test_a_value_that_would_change_stops_the_copy(tmp_path, monkeypatch):
    source = _shot(tmp_path, "old.json")
    current, known, read, _ = format_migrate.LADDERS["fx-shot"]()
    careless = {"fx-shot/0.1": lambda data, target: {**data, "schema_version": target, "duration_s": 2.0}}
    monkeypatch.setitem(format_migrate.LADDERS, "fx-shot", lambda: (current, known, read, careless))
    with pytest.raises(PipelineError, match="duration_s"):
        format_migrate.migrate(source, tmp_path / "new.json")
    assert not (tmp_path / "new.json").exists()


def test_a_dance_shot_keeps_its_old_defaults(tmp_path):
    from mv_pipeline.dance import spec
    old = {"schema_version": spec.SCHEMA_V01, "output": {"width": 180, "height": 320, "fps": 12}, "duration_s": 2.0,
           "stage": {"path": "s.png"}, "performer": {"clips": [{"path": "p.mp4", "start": 0, "end": 2}]},
           "lyrics": {"back": {"size_px": 100}, "lines": [{"layer": "back", "text": "A", "start": 0, "end": 1}]}}
    before = spec.parse_spec(old, tmp_path).data
    new, name, _, _ = format_migrate.convert(old, tmp_path)
    assert name == spec.SCHEMA_VERSION and new["camera"]["cover_rotation"] is False and "back" not in new["lyrics"]
    after = spec.parse_spec(new, tmp_path).data
    assert after["lyrics"] == before["lyrics"] and after["camera"] == before["camera"]


def test_a_renamed_record_is_resealed_and_says_what_it_loses(tmp_path):
    from mv_pipeline.story.common import intact, seal
    source = tmp_path / "ticks.json"
    atomic_json(source, seal({"schema": "story-ticks/0.1", "x": 1}))
    report = format_migrate.migrate(source, tmp_path / "out/ticks.json")
    new = read_json(tmp_path / "out/ticks.json")
    assert intact(new) and "schema" not in new and format_id.format_name(new) == "story-ticks/0.1"
    assert report["not_round_trippable"] and [row["field"] for row in report["changes"]] == ["schema", "digest"]
    atomic_json(source, {**read_json(source), "x": 2})
    with pytest.raises(PipelineError, match="digest"):
        format_migrate.migrate(source, tmp_path / "bad.json")


@pytest.mark.parametrize("data, reason", [
    ({"schema_version": "terpsichore-job/0.1"}, "動きが変わる"), ({"schema_version": "fx-run/0.1"}, "移す先の版がありません"),
    ({"schema_version": "fx-shot/9.9"}, "知らない版"), ({"video": "a.mp4"}, "形式の名前"), ({"schema": "story-check/0.1"}, "証拠でなくなる")])
def test_records_and_unknown_versions_are_refused(tmp_path, data, reason, capsys):
    from mv_pipeline import cli
    path = tmp_path / "x.json"
    atomic_json(path, data)
    with pytest.raises(PipelineError, match=reason):
        format_migrate.migrate(path, tmp_path / "new.json")
    assert cli.main(["--response-json", "formats", "identify", str(path)]) == 0
    row = json.loads(capsys.readouterr().out)["result"]["files"][0]
    assert row["migration"] is None and reason in row["reason"]
