"""Tests for non-redundant upgrades:
- ContentAddressedStore bounded LRU & SHA-256 integrity
- Canonical `--brief` search folding of superseded `frozen` routes and `*_standin` scripts
"""
from __future__ import annotations

import hashlib
import json

from orpheus_catalog import capabilities_cli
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
