"""Tests for non-redundant upgrades:
- ContentAddressedStore bounded LRU & SHA-256 integrity
- Canonical `--brief` search folding of superseded `frozen` routes and `*_standin` scripts
"""
from __future__ import annotations

import hashlib
import json

import pytest

from orpheus_catalog import capabilities_cli, capability_catalog, mcp_server
from orpheus_catalog.foundation import ContentAddressedStore


def test_content_addressed_store_roundtrip_size_guard_and_lru_eviction(tmp_path):
    store = ContentAddressedStore(tmp_path / "cas", max_entries=2, namespace="frames")
    k1 = hashlib.sha256(b"frame-1").hexdigest()
    k2 = hashlib.sha256(b"frame-2").hexdigest()
    k3 = hashlib.sha256(b"frame-3").hexdigest()

    assert store.get_bytes(k1) is None
    store.put_bytes(k1, b"RGB111")
    assert store.get_bytes(k1, expected_size=6) == b"RGB111"
    # Wrong expected_size fails closed as a cache miss
    assert store.get_bytes(k1, expected_size=99) is None

    store.put_bytes(k2, b"RGB222")
    # Touch k1 so k2 is older, or add k3 to enforce max_entries=2 cap
    store.put_bytes(k3, b"RGB333")
    present = sum(store.get_bytes(k) is not None for k in (k1, k2, k3))
    assert present == 2


def test_brief_search_folds_superseded_frozen_routes_and_standins_unless_requested(capsys):
    # Generic lyric MV brief search should not waste top-3 slots on frozen `workflow.lyric_mv`
    # once active `workflow.lyric_mv_fx` is already ranked #1
    assert capabilities_cli.main(["search", "歌詞付きMV", "--kind", "workflow", "--limit", "3", "--brief"]) == 0
    wf_results = json.loads(capsys.readouterr().out)["result"]["results"]
    wf_ids = [row["id"] for row in wf_results]
    assert wf_ids[0] == "workflow.lyric_mv_fx"
    assert "workflow.lyric_mv" not in wf_ids

    # Explicit Remotion or exact ID query still returns frozen `workflow.lyric_mv`
    assert capabilities_cli.main(["search", "Remotionで歌詞MV", "--limit", "2", "--brief"]) == 0
    rem_ids = [row["id"] for row in json.loads(capsys.readouterr().out)["result"]["results"]]
    assert rem_ids[0] == "workflow.lyric_mv"

    # Generic adapter search folds out synthetic `*_standin` scripts in --brief mode
    assert capabilities_cli.main(["search", "画像アダプタ", "--limit", "5", "--brief"]) == 0
    img_ids = [row["id"] for row in json.loads(capsys.readouterr().out)["result"]["results"]]
    assert not any(cid.endswith("_standin") for cid in img_ids)

    # Explicit stand-in query ("代役") still surfaces stand-in scripts immediately
    assert capabilities_cli.main(["search", "画像アダプタの代役", "--limit", "3", "--brief"]) == 0
    standin_ids = [row["id"] for row in json.loads(capsys.readouterr().out)["result"]["results"]]
    assert "script.image_standin" in standin_ids


def test_brief_folds_only_a_named_runnable_active_route_already_shown():
    def row(name, status=None, *, available=True, runnable=True):
        return {"item": {"id": name, "route_status": status,
                         "availability": {"available": available, "runnable": runnable}}}

    old = row("workflow.old", "frozen")
    old["item"]["alternatives"] = [{"id": "workflow.new"}]
    new = row("workflow.new", "active")
    fold = capabilities_cli._fold_non_canonical_brief_rows
    assert fold([old, new], "create", 2) == [old, new]
    assert fold([new, old], "create", 2) == [new]
    for query in ("workflow.old", "Ｒｅｍｏｔｉｏｎ", "凍結"):
        assert fold([new, old], query, 2) == [new, old]
    for other in (row("workflow.new"), row("workflow.other", "active"),
                  row("workflow.new", "active", available=False),
                  row("workflow.new", "active", runnable=None), row("workflow.new", "active", runnable=False)):
        assert fold([other, old], "create", 2) == [other, old]
    standin = row("script.image_standin")
    normal = row("tool.image_standin")
    assert fold([standin, normal], "画像", 2) == [normal]
    for query in ("ＳＣＲＩＰＴ．ＩＭＡＧＥ＿ＳＴＡＮＤＩＮ", "stand-in", "代役"):
        assert fold([standin, normal], query, 2) == [standin, normal]


def test_brief_selects_before_limit_without_changing_public_search():
    def candidate(cid):
        return {"id": cid, "kind": "script", "summary": "adapter",
                "availability": {"available": True, "runnable": True, "runtime_check": "discovery"}}

    items = [candidate(f"script.a{i:02}_standin") for i in range(12)]
    items.extend(candidate(f"script.b{i:03}") for i in range(103))
    catalog = {"capabilities": items, "workflows": []}
    full = capability_catalog.search_catalog(catalog, "adapter", limit=100)
    brief = capabilities_cli._search_with_runtime(catalog, "adapter", limit=100, brief=True)
    assert full["results"][0]["item"]["id"] == "script.a00_standin"
    assert [r["item"]["id"] for r in brief["results"]] == [f"script.b{i:03}" for i in range(100)]
    assert brief["searched"] == full["searched"] == 115
    assert full == capabilities_cli._search_with_runtime(catalog, "adapter", limit=100)
    for invalid in (0, 101):
        with pytest.raises(capability_catalog.CatalogError, match="limit"):
            capabilities_cli._search_with_runtime(catalog, "adapter", limit=invalid, brief=True)


def test_mcp_and_workflow_views_agree_and_allow_explicit_routes(monkeypatch, capsys):
    server = mcp_server.OrpheusMcpServer()
    catalog = server._catalog()
    monkeypatch.setattr(capabilities_cli, "_build_static_catalog", lambda: catalog)
    active = capability_catalog.get_item(catalog, "workflow.lyric_mv_fx")["availability"]
    active.update(available=True, runnable=True, runtime_check="discovery")

    def search(query, **options):
        request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                   "params": {"name": "orpheus_search", "arguments": {"query": query, **options}}}
        result = server.handle_message(request)["result"]
        assert not result["isError"]
        return result["structuredContent"]["results"]

    def listing(*args):
        assert capabilities_cli.main(["workflows", "--brief", *args]) == 0
        output = json.loads(capsys.readouterr().out)["result"]
        if "count" in output:
            assert output["count"] == len(output["results"])
        return output["results"]

    old = "workflow.lyric_mv"
    rows = search("歌詞付きMV", kind="workflow", limit=3)
    assert rows == listing("--query", "歌詞付きMV", "--limit", "3")
    assert rows[0]["id"] == "workflow.lyric_mv_fx" and old not in {r["id"] for r in rows}
    assert old not in {r["id"] for r in listing()}
    assert search(old)[0]["id"] == old
    assert old in {r["item"]["id"] for r in search("歌詞付きMV", kind="workflow", brief=False)}
    assert search("画像アダプタ", limit=1)[0]["id"] != "script.image_standin"
    assert search("script.image_standin", limit=1)[0]["id"] == "script.image_standin"
    active["runnable"] = False
    assert old in {r["id"] for r in listing()}
    assert old in {r["id"] for r in search("歌詞付きMV", kind="workflow")}
