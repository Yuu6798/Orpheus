"""Local registry regressions: stale decisions, snapshots and dependencies."""

import pytest
from PIL import Image

from mv_pipeline.io import PipelineError, atomic_json, sha256
from mv_pipeline.story import world
from mv_pipeline.story.common import load


def input_world(root):
    Image.new("RGB", (64, 36), "navy").save(root / "story.png")
    return {
        "id": "sample",
        "title": "試験",
        "source": "構成ノート",
        "entities": [
            {
                "id": "person",
                "kind": "character",
                "name": "旅人",
                "status": "confirmed",
                "description": "木の仮面を使う",
                "source": "人物設定1",
            }
        ],
        "rules": [
            {
                "id": "before",
                "subject": "person",
                "era": "before",
                "field": "mask",
                "op": "is",
                "value": False,
                "source": "人物設定1",
            }
        ],
        "assets": [
            {
                "id": "face",
                "kind": "image",
                "path": "story.png",
                "source": "図1",
                "subjects": ["person"],
                "eras": ["before"],
                "features": {"person": {"mask": False}},
                "verified": True,
            }
        ],
    }


def proposal(root, data):
    atomic_json(root / "world.json", data)
    return world.propose(root / "ledger", root / "world.json", "初稿")["event"]


def test_decisions_diff_restore_and_portable_export(tmp_path):
    root = tmp_path / "ledger"
    w = input_world(tmp_path)
    original = sha256(tmp_path / "story.png")
    first = proposal(tmp_path, w)
    w["title"] = "修正案"
    stale = proposal(tmp_path, w)
    assert not world.Ledger(root).head
    pin = world.decide(root, first, "accept", "確認済み")["head"]
    with pytest.raises(PipelineError, match="更新"):
        world.decide(root, stale, "accept", "競合")
    world.decide(root, stale, "reject", "再提案")
    with pytest.raises(PipelineError, match="未決"):
        world.decide(root, stale, "accept", "再採用不可")
    Image.new("RGB", (64, 36), "teal").save(tmp_path / "story.png")
    second = proposal(tmp_path, w)
    world.decide(root, second, "accept", "訂正")
    ledger = world.Ledger(root)
    assert ledger.head == 2
    assert {x["key"] for x in world.changes(ledger.world(1), ledger.world(2))} == {"title", "assets/face"}
    assert ledger.snapshot(pin)["title"] == "試験"
    world.restore(root, 1, "戻す")
    ledger = world.Ledger(root)
    assert ledger.head == 3 and ledger.world() == ledger.world(1) and ledger.world(2)["title"] == "修正案"
    out = tmp_path / "export"
    world.export_world(root, 3, out)
    assert sha256(out / ledger.world()["assets"][0]["path"]) == original
    world.propose(tmp_path / "fresh", out / "world.json", "復元")
    assert world.decide(tmp_path / "fresh", 1, "accept", "照合")["head"] == pin
    with pytest.raises(PipelineError):
        world.export_world(root, 2, out)
    assert load(out / "world.json") == ledger.world(1)
    event = root / "events/000000001.json"
    row = load(event)
    row["note"] = "改変"
    atomic_json(event, row)
    with pytest.raises(PipelineError, match="不連続"):
        world.Ledger(root)


@pytest.mark.parametrize(
    "problem", ["cycle", "outside", "duplicate", "unknown", "depends", "rule", "missing", "traversal"]
)
def test_dangerous_or_inconsistent_world_is_not_admitted(tmp_path, problem):
    w = input_world(tmp_path)
    asset = w["assets"][0]
    if problem == "cycle":
        asset["depends"] = ["face"]
    elif problem == "outside":
        asset["path"] = "../story.png"
    elif problem == "duplicate":
        w["entities"] *= 2
    elif problem == "unknown":
        w["entities"][0]["status"] = "open"
    elif problem == "depends":
        asset["depends"] = ["lost"]
    elif problem == "rule":
        w["rules"].append({**w["rules"][0], "id": "second", "era": "*", "value": True})
    elif problem == "missing":
        asset["path"] = "nothing.png"
    else:
        asset["id"] = "../face"
    with pytest.raises(PipelineError):
        proposal(tmp_path, w)
    assert not world.Ledger(tmp_path / "ledger").entries


def test_lost_asset_and_rewritten_fingerprint(tmp_path):
    w = input_world(tmp_path)
    root = tmp_path / "ledger"
    event = proposal(tmp_path, w)
    asset = world.Ledger(root).pending[event]["world"]["assets"][0]
    world.blob_path(root, asset).write_bytes(b"x")
    with pytest.raises(PipelineError):
        world.decide(root, event, "accept", "保管内容が違う")
    assert world.Ledger(root).head == 0
