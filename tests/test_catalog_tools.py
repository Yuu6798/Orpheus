"""`mv`・`model3d` の外の入口が、実物の引数・ファイル・宣言と食い違わないこと。"""
import argparse
import importlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import pytest

from orpheus_catalog import capability_catalog, catalog_tools, docs_reader, resources
from orpheus_catalog._capability_catalog_impl import _argument, _walk_parser
from orpheus_catalog.capability_validation import validate_catalog

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "src/orpheus_catalog/tool_parameters.json"


class _Captured(Exception):
    pass


def _capture(patch):
    """引数を読む直前で止め、構文解析器を入れるリストを返す。"""
    found = []

    def capture(self, *args, **kwargs):
        found.append(self)
        raise _Captured

    patch.setattr(argparse.ArgumentParser, "parse_args", capture)
    patch.setattr(argparse.ArgumentParser, "parse_known_args", capture)
    return found


def _parser(source, monkeypatch):
    """入口の main() を動かし、引数を読む直前で構文解析器だけを取り出す。処理は始めない。"""
    path = ROOT / source
    monkeypatch.syspath_prepend(str(ROOT))
    if "terpsichore" in source:
        monkeypatch.syspath_prepend(str(ROOT / "tools/terpsichore/src"))
        module = importlib.import_module("terpsichore.cli")
    elif source.startswith("tools/aether/"):
        monkeypatch.syspath_prepend(str(ROOT / "tools/aether/src"))
        module = importlib.import_module("aether.cli")
    elif source.startswith("tools/athena/"):
        monkeypatch.syspath_prepend(str(ROOT / "tools/athena/src"))
        module = importlib.import_module("athena.cli")
    elif source.startswith("tools/preview/"):
        module = importlib.import_module("tools.preview.__main__")
    else:
        monkeypatch.syspath_prepend(str(path.parent))
        spec = importlib.util.spec_from_file_location("_entry_" + path.stem, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    with monkeypatch.context() as patch:
        found = _capture(patch)
        patch.setattr(sys, "argv", [path.name])
        with pytest.raises(_Captured):
            module.main()
    return found[0]


def _arguments(parser):
    skipped = argparse._HelpAction | argparse._SubParsersAction | argparse._VersionAction
    return [{**_argument(a), "default": None if isinstance(a.default, Path) else _argument(a)["default"]}
            for a in parser._actions if not isinstance(a, skipped)]


def _actual(monkeypatch):
    result, parsers = {}, {}
    for item in catalog_tools.ITEMS:
        source = item["source"] or "app"
        if source not in parsers:
            if source == "app":
                from mv_pipeline import start
                with monkeypatch.context() as patch:
                    held = _capture(patch)
                    with pytest.raises(_Captured):
                        start.main([])
                parsers[source] = held[0]
            else:
                parsers[source] = _parser(source, monkeypatch)
        root = parsers[source]
        commands = {path: parser for path, parser, _ in _walk_parser(root)
                    if not any(isinstance(action, argparse._SubParsersAction) for action in parser._actions)}      # 見出しだけの命令は除く
        if not commands:
            result[item["id"]] = _arguments(root)
            continue
        path = _command(item["argv"], commands)
        assert path, item["id"]
        result[item["id"]] = _arguments(commands[path])
        registered = {_command(row["argv"], commands) for row in catalog_tools.ITEMS if (row["source"] or "app") == source}
        assert registered == set(commands), f"{source} の副命令と登録が違います"
    return result


def _command(argv, commands):
    """argv の末尾と一致する、いちばん長い副命令。`demo` と `dance demo` のように、最後の語が同じものを取り違えない。"""
    return max((path for path in commands if tuple(argv[-len(path):]) == path), key=len, default=None)


@pytest.mark.parametrize("recorded", [True, False])
def test_a_positional_that_may_be_left_out_is_not_required(recorded):
    """argparse の required は、Python の版によって "*" でも True になる。"""
    parser = argparse.ArgumentParser()
    many, some = parser.add_argument("many", nargs="*"), parser.add_argument("some", nargs="+")
    many.required = recorded
    assert (_argument(many)["required"], _argument(some)["required"]) == (False, True)


def test_recorded_arguments_match_the_real_parsers(monkeypatch):
    pytest.importorskip("cv2")
    pytest.importorskip("scipy")
    actual = _actual(monkeypatch)
    if os.environ.get("ORPHEUS_UPDATE_GOLDEN") == "1":
        rows = [f"  {json.dumps(key)}: [" + ("\n" + ",\n".join("    " + json.dumps(a, ensure_ascii=False) for a in value) + "\n  "
                                             if value else "") + "]" for key, value in sorted(actual.items())]
        RECORD.write_text("{\n" + ",\n".join(rows) + "\n}\n", encoding="utf-8", newline="\n")
        catalog_tools.recorded_parameters.cache_clear()
    recorded = catalog_tools.recorded_parameters()
    assert set(recorded) == set(actual)
    for key, value in actual.items():
        assert recorded[key] == value, f"{key} の引数が変わりました。ORPHEUS_UPDATE_GOLDEN=1 で作り直してください"


def test_every_entry_file_is_registered_or_explained():
    """scripts と tools に入口を足して、カタログへ載せ忘れると落ちる。"""
    entries = {path.relative_to(ROOT).as_posix()
               for pattern in ("scripts/*.py", "tools/*.py", "tools/gpu_job/*.py", "tools/preview/*.py")
               for path in ROOT.glob(pattern)
               if re.search(r'^if __name__ == ["\']__main__["\']', path.read_text(encoding="utf-8"), re.M)
               or path.parent == ROOT / "tools"}
    registered = {item["source"] for item in catalog_tools.ITEMS if item["source"]}
    explained = set(catalog_tools.NOT_ENTRYPOINTS)
    assert entries - registered - explained == set()
    assert not registered & explained and all((ROOT / path).is_file() for path in registered | explained)


def test_declared_console_scripts_are_all_in_the_catalog():
    import tomllib
    scripts = set(tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"])
    catalog = capability_catalog.build_catalog(runtime=False)
    names = {item["entrypoint"]["argv"][0] for item in catalog["capabilities"]}
    assert scripts - names == {"orpheus-mv"}, "orpheus-mv は mv と同じ入口"


def test_orpheus_lists_its_own_commands_and_declares_every_effect():
    from orpheus_catalog.capabilities_cli import parser
    commands = {".".join(path) for path, _, _ in _walk_parser(parser())}
    assert commands == set(catalog_tools.ORPHEUS_RUNTIME)
    items = {item["id"]: item for item in capability_catalog.build_catalog(runtime=False)["capabilities"]}
    assert {id.removeprefix("orpheus.") for id in items if id.startswith("orpheus.")} == commands
    assert "query" in items["orpheus.search"]["inputs"]


def test_programs_that_send_data_say_so():
    items = {item["id"]: item for item in capability_catalog.build_catalog(runtime=False)["capabilities"]}
    for item in catalog_tools.ITEMS:
        if item["source"] in (None, "tools/gpu_job/job.py") or item["id"] == "script.external_api":  # job.py は下の試験。後者は台帳の集計だけ
            continue
        text = (ROOT / item["source"]).read_text(encoding="utf-8")
        sends = bool(re.search(r"urllib\.request|http\.client|import anthropic|import (gemini|vlm)_common", text))
        mode = items[item["id"]]["requires"]["network"]["mode"]
        if sends:
            assert mode in ("always", "opt-in"), item["id"]
            options = {o for a in catalog_tools.recorded_parameters()[item["id"]] for o in a["options"]}
            assert (mode == "opt-in") == bool(options & {"--allow-send", "--allow-remote"}), item["id"]
        else:
            assert mode in ("never", "environment-dependent"), item["id"]


def test_gpu_commands_declared_offline_neither_connect_nor_start_a_program(monkeypatch, tmp_path):
    """実際の GPU ジョブの入口は中身が別のフォルダーにあるので、通信も起動もしないと書いた命令を、どちらも禁じて動かす。"""
    items = {i["id"].rpartition(".")[2]: i["requires"] for i in capability_catalog.build_catalog(runtime=False)["capabilities"]
             if i["id"].startswith("tool.gpu_launch.")}
    offline = {name for name, needs in items.items() if needs["network"]["mode"] == needs["external_process"]["mode"] == "never"}
    assert set(items) - offline == {"plan", "run", "recover", "stop", "reconcile"}
    assert all(items[name]["network"]["mode"] == "recipe-defined" and "課金" in items[name]["network"]["note"] for name in set(items) - offline)
    monkeypatch.syspath_prepend(str(ROOT / "tools/gpu_job"))
    cli = importlib.import_module("gpujob.cli")

    def refuse(*args, **kwargs):
        raise AssertionError("通信か外部プログラムの起動")

    monkeypatch.setattr("subprocess.Popen", refuse)
    monkeypatch.setattr("socket.socket", refuse)
    monkeypatch.setenv("GPU_JOB_LEDGER", str(tmp_path / "ledger.sqlite3"))
    contract, job = str(ROOT / "tools/gpu_job/example_job/job.json"), str(tmp_path / "job")
    for argv in (["check", contract], ["pack", contract, job], ["verify", job], ["list"], ["colab-export", job, str(tmp_path / "colab")]):
        assert argv[0] in offline and cli.main(argv) == 0


def test_aether_is_discoverable_without_loading_its_python_environment(monkeypatch):
    monkeypatch.setitem(sys.modules, "aether", None)
    monkeypatch.setitem(sys.modules, "aether.cli", None)
    index = capability_catalog.build_catalog(runtime=False)
    commands = ("demo", "bake", "stage", "render", "shot", "laplace", "storm", "keyflow", "preview", "verify", "replay", "freeze")
    assert index["components"]["aether"]["commands"] == len(commands)
    for command in commands:
        item = capability_catalog.get_item(index, f"aether.{command}")
        hit = capability_catalog.search_catalog(index, f"aether {command}", limit=1)["results"][0]
        assert hit["item"]["id"] == item["id"]
        argv = ["uv", "run", "--no-sync", "--project", "tools/aether", "aether", command]
        assert item["entrypoint"] == {"argv": argv, "docs": "docs/aether.md"}
        assert item["maturity"] == "experimental"
        assert item["requires"]["tools"] == ["separate-python"]
        assert all(item["requires"][key]["mode"] == "never" for key in ("network", "external_process"))
        section, = docs_reader.excerpt_for_item(item)["sections"]
        assert " ".join(argv) in section["text"]
    assert capability_catalog.get_item(index, "aether.verify")["inputs"] == ["ref"]
    assert "cameras.json" in capability_catalog.get_item(index, "aether.shot")["outputs"]
    assert "preview_sheet.png" in capability_catalog.get_item(index, "aether.preview")["outputs"]
    stage = capability_catalog.search_catalog(index, "深度オクルージョン", limit=1)["results"][0]["item"]
    assert stage["id"] == "aether.stage" and "room_depth" in stage["outputs"]
    assert capability_catalog.search_catalog(index, "mv dance passes", limit=1)["results"][0]["item"]["id"] == "mv.dance.passes"
    for query, wanted in {"ラプラス予測描写": "aether.laplace", "順逆の検算で中割り": "aether.laplace",
                          "譜面から動画までを計算だけで": "workflow.laplace_film", "数式だけでダンス動画": "workflow.laplace_film"}.items():
        assert capability_catalog.search_catalog(index, query, limit=1)["results"][0]["item"]["id"] == wanted, query


def test_athena_is_discoverable_without_loading_its_python_environment(monkeypatch):
    monkeypatch.setitem(sys.modules, "athena", None)
    monkeypatch.setitem(sys.modules, "athena.cli", None)
    index = capability_catalog.build_catalog(runtime=False)
    commands = ("demo", "build", "verify", "replay", "freeze", "preview")
    assert index["components"]["athena"]["commands"] == len(commands)
    for command in commands:
        item = capability_catalog.get_item(index, f"athena.{command}")
        hit = capability_catalog.search_catalog(index, f"athena {command}", limit=1)["results"][0]
        assert hit["item"]["id"] == item["id"]
        argv = ["uv", "run", "--no-sync", "--project", "tools/athena", "athena", command]
        assert item["entrypoint"] == {"argv": argv, "docs": "docs/athena.md"}
        assert item["maturity"] == "experimental"
        assert item["requires"]["tools"] == ["separate-python"]
        assert all(item["requires"][key]["mode"] == "never" for key in ("network", "external_process"))
        assert any(" ".join(argv) in section["text"] for section in docs_reader.excerpt_for_item(item)["sections"])
    assert capability_catalog.get_item(index, "athena.verify")["inputs"] == ["take"]
    for query in ("刀で斬り合う殺陣の動き", "居合", "槍を投げる", "アクションの振付", "攻撃が当たった瞬間に止める ヒットストップ"):
        found = [hit["item"]["id"] for hit in capability_catalog.search_catalog(index, query, limit=3)["results"]]
        assert "athena.build" in found, (query, found)


def test_source_only_entries_are_not_offered_by_a_wheel(monkeypatch):
    monkeypatch.setattr(resources, "SOURCE_TREE", False)
    components, items = catalog_tools.capabilities()
    ids = {item["id"] for item in items}
    assert {"orpheus.search", "app.start"} <= ids
    assert not any(id.startswith(("script.", "tool.", "terpsichore.", "aether.", "athena.")) for id in ids)
    assert components["aether"]["state"] == "missing" and components["aether"]["commands"] == 0
    assert components["script"]["state"] == "missing" and components["orpheus"]["state"] == "available"


def test_a_new_script_without_an_assessment_fails_validation(monkeypatch):
    extra = catalog_tools._script("example", "例", "docs/adapters.md")
    monkeypatch.setattr(catalog_tools, "ITEMS", [*catalog_tools.ITEMS, extra])
    errors = validate_catalog(capability_catalog.build_catalog(runtime=False))["errors"]
    assert {"code": "UNASSESSED_CAPABILITY", "id": "script.example", "maturity": "experimental"} in errors
