"""Ledger format 2: migration, checkpoints, branches, three-way merges and verification."""

import json
import random

import pytest
from test_story_ledger import input_world

from mv_pipeline import cli
from mv_pipeline.io import PipelineError, atomic_json
from mv_pipeline.story import compact, merge, world
from mv_pipeline.story.common import digest, load, seal


def save(root, data, note="変更", **options):
    atomic_json(root / "world.json", data)
    return world.propose(root / "ledger", root / "world.json", note, **options)["event"]


def add(data, key, text="説明"):
    row = {"id": key, "kind": "item", "name": key, "source": "合成", "status": "confirmed", "description": text}
    data["entities"].append(row)
    return data


def start(root, form=2):
    data = input_world(root)
    world.decide(root / "ledger", save(root, data, ledger_format=form), "accept", "確認")
    return data


def grow(root, rounds):
    """Accepts, rejections, removals, reordering and restores with a reproducible order."""
    rng, data = random.Random(5), input_world(root)
    for i in range(rounds):
        event = save(root, add(data, f"e{i}"))
        world.decide(root / "ledger", event, "reject" if rng.random() < 0.2 else "accept", "確認")
        if i % 5 == 4:
            data["entities"].remove(rng.choice([e for e in data["entities"] if e["id"] != "person"]))
            rng.shuffle(data["entities"])
        if i % 7 == 6:
            world.restore(root / "ledger", rng.randint(1, world.Ledger(root / "ledger").head), "復元")
    save(root, add(data, "last"))
    return world.Ledger(root / "ledger")


def test_migration_keeps_pins_notes_and_pending_work(tmp_path):
    old = grow(tmp_path, 40)
    old.append("usage", "作品", work="w", board="b" * 64, pin=old.pin(2))
    old = world.Ledger(tmp_path / "ledger")
    before = {p: p.read_bytes() for p in (tmp_path / "ledger/events").iterdir()}
    result = compact.migrate(tmp_path / "ledger", tmp_path / "new")
    assert {p: p.read_bytes() for p in (tmp_path / "ledger/events").iterdir()} == before
    new = world.Ledger(tmp_path / "new")
    assert isinstance(new, compact.CompactLedger) and new.head == old.head and list(new.pending) == list(old.pending)
    for revision in old.revisions:
        assert new.pin(revision) == old.pin(revision) and new.snapshot(old.pin(revision)) == old.world(revision)
    assert [(e["time"], e["note"], e["action"]) for e in new.log()] == [(e["time"], e["note"], e["action"]) for e in old.log()]
    assert [e.get("world") for e in new.entries] == [e.get("world") for e in old.entries]
    assert new.recorded("b" * 64) and not new.recorded("c" * 64)
    assert [e.get("revision") for e in new.log()] == [e.get("revision") for e in old.log()]
    assert result["history_bytes"]["after"] * 3 < result["history_bytes"]["before"]
    assert compact.verify(tmp_path / "new")["ok"] and compact.verify(tmp_path / "ledger")["ok"]
    with pytest.raises(PipelineError, match="既に"):
        compact.migrate(tmp_path / "new", tmp_path / "again")
    pending = next(iter(new.pending))
    world.decide(tmp_path / "new", pending, "accept", "移した後の採用")
    assert world.Ledger(tmp_path / "new").pin()["sha256"] == digest(old.proposal(pending)["world"])


def test_resume_reads_only_the_tail_and_ignores_bad_checkpoints(tmp_path, monkeypatch):
    grow(tmp_path, 60)
    compact.migrate(tmp_path / "ledger", tmp_path / "new")
    root = tmp_path / "new"
    full = compact.CompactLedger(root, resume=False)
    seen = []
    original = compact.CompactLedger._event
    monkeypatch.setattr(compact.CompactLedger, "_event", lambda self, n, **k: seen.append(n) or original(self, n, **k))
    quick = world.Ledger(root)
    assert len(seen) <= 2 and full.count > 100
    assert quick._state() == full._state() and quick.world(3) == full.world(3)
    path = sorted((root / "checkpoints").iterdir())[-1]
    row = {k: v for k, v in load(path).items() if k != "digest"}
    row["branches"] = {"main": 1}
    path.write_text(json.dumps(seal(row)), encoding="utf-8")
    assert [p["kind"] for p in compact.verify(root)["problems"]] == ["checkpoint"]
    path.write_text("{", encoding="utf-8")
    assert world.Ledger(root)._state() == full._state()


def test_differences_stay_bounded_and_whole_worlds_return(tmp_path, monkeypatch):
    monkeypatch.setattr(compact, "CHAIN", 4)
    data = start(tmp_path)
    for i in range(30):
        add(data, f"base{i}")
    world.decide(tmp_path / "ledger", save(tmp_path, data), "accept", "土台")
    for i in range(12):
        world.decide(tmp_path / "ledger", save(tmp_path, add(data, f"e{i}")), "accept", "確認")
    ledger = world.Ledger(tmp_path / "ledger")
    kinds = ["world" in ledger._event(r["event"]) for r in ledger.revisions.values()]
    assert kinds[1:] == [True, False, False, False] * 3 + [True]
    assert all(row["depth"] < 4 for row in ledger.revisions.values())
    assert ledger.world() == ledger.proposal(ledger.revisions[ledger.head]["event"])["world"]
    ledger.world()["entities"].clear()
    assert ledger.world()["entities"]


@pytest.mark.parametrize("damage", ["event", "missing", "object", "marker"])
def test_verify_names_the_damage(tmp_path, damage, capsys):
    data = start(tmp_path)
    for i in range(3):
        world.decide(tmp_path / "ledger", save(tmp_path, add(data, f"e{i}")), "accept", "確認")
    root = tmp_path / "ledger"
    assert cli.main(["story", "verify", str(root)]) == 0
    path = root / "log/000000003.json"
    if damage == "event":
        path.write_text(path.read_text("utf-8").replace("説明", "改変"), encoding="utf-8")
    elif damage == "missing":
        path.unlink()
    elif damage == "object":
        next((root / "objects").iterdir()).write_bytes(b"x")
    else:
        (root / "ledger.json").write_text('{"schema": "story-ledger/9"}', encoding="utf-8")
    capsys.readouterr()
    assert cli.main(["story", "verify", str(root)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert {p["kind"] for p in result["problems"]} == {"object" if damage == "object" else "history"}


def edit(data, key, **values):
    next(row for section in ("entities", "assets", "rules") for row in data[section] if row["id"] == key).update(values)


def test_branches_merge_only_what_does_not_overlap(tmp_path, capsys):
    data = start(tmp_path)
    root = tmp_path / "ledger"
    assert cli.main(["story", "branch", str(root), "alt", "--note", "別案"]) == 0
    main, alt = json.loads(json.dumps(data)), json.loads(json.dumps(data))
    edit(main, "person", description="赤い仮面")
    add(main, "lamp")
    edit(alt, "person", description="青い仮面", name="旅の人")
    add(alt, "boat")
    edit(alt, "face", source="図2")
    world.decide(root, save(tmp_path, main), "accept", "本線")
    world.decide(root, save(tmp_path, alt, branch="alt"), "accept", "別案")
    ledger = world.Ledger(root)
    assert ledger.branches == {"main": 2, "alt": 3} and ledger.head == 2 and ledger.revisions[3]["parents"] == [1]
    count = ledger.count
    args = ["story", "merge", str(root), "--branch", "alt", "--note", "合流"]
    capsys.readouterr()
    assert cli.main([*args, "--out", str(tmp_path / "pick.json")]) == 1
    shown = json.loads(capsys.readouterr().out)
    assert [c["key"] for c in shown["conflicts"]] == ["entities/person/description"] and shown["event"] is None
    assert set(shown["merged"]) == {"entities/person/name", "entities/boat", "assets/face/source"}
    assert world.Ledger(root).count == count
    picks = load(tmp_path / "pick.json")
    picks["choices"]["entities/person/description"] = {"value": "赤と青の仮面"}
    atomic_json(tmp_path / "pick.json", picks)
    assert cli.main([*args, "--choices", str(tmp_path / "pick.json")]) == 0
    event = json.loads(capsys.readouterr().out)["event"]
    # A merge is an ordinary proposal. Nothing is adopted before review.
    assert world.Ledger(root).head == 2
    world.decide(root, event, "accept", "確認")
    ledger = world.Ledger(root)
    person = ledger.world()["entities"][0]
    assert (person["description"], person["name"]) == ("赤と青の仮面", "旅の人")
    assert [e["id"] for e in ledger.world()["entities"]] == ["person", "lamp", "boat"]
    assert ledger.revisions[4]["parents"] == [2, 3] and ledger.ancestor(4, 3) == 3
    with pytest.raises(PipelineError, match="取り込む変更"):
        merge.merge(root, "もう一度", branch="alt")
    assert compact.verify(root)["ok"]


@pytest.mark.parametrize("form", [1, 2])
def test_stale_proposal_can_be_merged_in_both_formats(tmp_path, form):
    data = start(tmp_path, form)
    root = tmp_path / "ledger"
    late = save(tmp_path, add(json.loads(json.dumps(data)), "late"), branch="main")
    world.decide(root, save(tmp_path, add(json.loads(json.dumps(data)), "early")), "accept", "先に採用")
    with pytest.raises(PipelineError, match="merge --proposal"):
        world.decide(root, late, "accept", "遅れて採用")
    result = merge.merge(root, "合わせる", proposal=late)
    world.decide(root, result["event"], "accept", "確認")
    assert [e["id"] for e in world.Ledger(root).world()["entities"]] == ["person", "early", "late"]
    if form == 1:
        with pytest.raises(PipelineError, match="形式 2"):
            merge.merge(root, "分岐", branch="alt")
        with pytest.raises(PipelineError, match="形式 2"):
            save(tmp_path, data, branch="alt")
    with pytest.raises(PipelineError, match="形式は変えられません"):
        save(tmp_path, data, ledger_format=3 - form)


def three(change_ours, change_theirs, tmp_path):
    base = input_world(tmp_path)
    base["assets"][0]["sha256"] = "0" * 64
    ours, theirs = json.loads(json.dumps(base)), json.loads(json.dumps(base))
    change_ours(ours)
    change_theirs(theirs)
    return base, ours, theirs


def test_traits_never_move_to_a_different_picture(tmp_path):
    worlds = three(lambda w: edit(w, "face", sha256="1" * 64), lambda w: edit(w, "face", features={"person": {"mask": True}}), tmp_path)
    _, conflicts, merged, _ = merge.combine(*worlds)
    assert [c["key"] for c in conflicts] == ["assets/face/content"] and not merged
    world_, conflicts, _, _ = merge.combine(*worlds, {"assets/face/content": "theirs"})
    assert not conflicts and world_["assets"][0]["sha256"] == "0" * 64


def test_delete_against_edit_and_rules_need_a_choice(tmp_path):
    worlds = three(lambda w: w["rules"].clear(), lambda w: edit(w, "before", value=True), tmp_path)
    merged, conflicts, _, _ = merge.combine(*worlds)
    assert [c["key"] for c in conflicts] == ["rules/before"] and "ours" not in conflicts[0]
    merged, conflicts, _, _ = merge.combine(*worlds, {"rules/before": "ours"})
    assert not conflicts and merged["rules"] == []
    with pytest.raises(PipelineError, match="差のない欄"):
        merge.combine(*worlds, {"entities/person/name": "ours"})
    with pytest.raises(PipelineError, match="どれか"):
        merge.combine(*worlds, {"rules/before": "both"})
    same = three(lambda w: add(w, "x"), lambda w: add(w, "x"), tmp_path)
    assert not merge.combine(*same)[1]


def test_contradicting_rules_from_both_sides_are_refused_until_one_is_dropped(tmp_path):
    data = start(tmp_path)
    root = tmp_path / "ledger"
    world.Ledger(root).branch("alt", None, "別案")

    def rule(key, value):
        copy = json.loads(json.dumps(data))
        copy["rules"].append({"id": key, "subject": "person", "era": "after", "field": "mask", "op": "is", "value": value, "source": "x"})
        return copy

    world.decide(root, save(tmp_path, rule("a", True)), "accept", "本線")
    world.decide(root, save(tmp_path, rule("b", False), branch="alt"), "accept", "別案")
    with pytest.raises(PipelineError, match="規則が矛盾"):
        merge.merge(root, "合流", branch="alt")
    ledger = world.Ledger(root)
    identity = merge.combine(ledger.world(1), ledger.world(2), ledger.world(3))[3]
    atomic_json(tmp_path / "pick.json", {"merge": identity, "choices": {"rules/a": "theirs"}})
    result = merge.merge(root, "合流", branch="alt", choices=tmp_path / "pick.json")
    assert result["changes"] == ["rules/a", "rules/b"]
    atomic_json(tmp_path / "pick.json", {"merge": "0" * 64, "choices": {}})
    with pytest.raises(PipelineError, match="別の組み合わせ"):
        merge.merge(root, "合流", branch="alt", choices=tmp_path / "pick.json")
