"""Cut planning, evidence, shot-level changes and the draft handoff."""

import importlib.util
import itertools
import json
import random
import wave
from copy import deepcopy
from fractions import Fraction
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFont

from mv_pipeline import cli
from mv_pipeline.audio import grid
from mv_pipeline.io import PipelineError, atomic_json, sha256
from mv_pipeline.story import (
    boards,
    brief,
    compare,
    connector,
    delivery,
    music,
    pacing,
    planner,
    replan,
    structure,
    world,
)
from mv_pipeline.story import timing as external
from mv_pipeline.story.common import digest, load, seal


def timing(samples=48000 * 8, rate=48000, fps=30):
    clock = music.clock(samples, rate, fps)
    n = clock["frames"]
    return seal(
        {
            "schema": music.SCHEMA,
            "audio_sha256": "a" * 64,
            "channels": 1,
            **clock,
            "beat_source": "unavailable",
            "grid": None,
            "beat_frames": [],
            "downbeat_frames": [],
            "onset": [0.0] * n,
            "rms": [0.0] * n,
        }
    )


def reseal(record, **patch):
    return seal({**{k: v for k, v in record.items() if k != "digest"}, **patch})


def scene():
    return {
        "id": "moon",
        "title": "夜道</script><script>bad()</script>",
        "world_id": "town",
        "size": [320, 180],
        "cadence_s": 2,
        "panels": [
            {
                "id": "A",
                "intent": "雲を見る",
                "era": "past",
                "subjects": ["m"],
                "required": ["m"],
                "assets": ["past"],
            },
            {
                "id": "B",
                "intent": "灯りを見る",
                "start": 120,
                "era": "now",
                "subjects": ["m"],
                "assets": ["now"],
                "tags": ["寄り", "発光"],
            },
        ],
        "anchors": [
            {
                "id": "turn",
                "frame": 120,
                "panel": "B",
                "intent": "点灯",
                "asset": "now",
                "expect": {"m": {"lit": True}},
            }
        ],
        "ranges": [{"id": "stop", "kind": "still", "start": 90, "end": 120, "panel": "A", "intent": "間を置く"}],
        "lyrics": [
            {"id": "first", "text": "Look", "start_s": 0.1, "end_s": 2.0},
            {"id": "second", "text": "The light", "start_s": 4, "end_s": 6},
        ],
    }


@pytest.fixture
def ledger(tmp_path):
    items: list[dict] = []
    for name, era, lit, color in [
        ("past", "past", False, "navy"),
        ("now", "now", True, "gold"),
        ("crop", "past", None, "teal"),
        ("untested", "past", False, "plum"),
    ]:
        Image.new("RGB", (160, 90), color).save(tmp_path / f"{name}.png")
        items.append(
            {
                "id": name,
                "kind": "image",
                "source": "R" + name,
                "path": name + ".png",
                "eras": [era],
                "subjects": ["m"],
                "verified": name != "untested",
                "features": {"m": {"lit": lit}} if lit is not None else {},
            }
        )
    for name, kind in (("rig", "rig"), ("model", "model"), ("sheet", "sheet")):
        (tmp_path / name).write_text("test placeholder", encoding="utf-8")
        items.append(
            {
                "id": name,
                "kind": kind,
                "path": name,
                "source": "test",
                "eras": ["*"],
                "subjects": ["m"],
                "verified": True,
            }
        )
    items[-2].update(depends=["rig"], features={"m": {"lit": True}})
    items[-1].update(features={"m": {"lit": False}})
    w = {
        "id": "town",
        "title": "街",
        "source": "設定集",
        "entities": [
            {
                "id": "m",
                "kind": "item",
                "name": "街灯",
                "status": "confirmed",
                "description": "古い灯り",
                "source": "X",
            },
            {
                "id": "r",
                "kind": "thread",
                "name": "謎",
                "status": "open",
                "description": "未確定の話",
                "source": "Y",
                "knowledge": ["m"],
            },
        ],
        "rules": [
            {
                "id": "past-off",
                "era": "past",
                "subject": "m",
                "field": "lit",
                "op": "is",
                "value": False,
                "source": "設定集 p.3",
            },
            {
                "id": "present-on",
                "era": "now",
                "subject": "m",
                "field": "lit",
                "op": "not",
                "value": False,
                "source": "設定集 p.4",
            },
        ],
        "assets": items,
    }
    root = tmp_path / "ledger"
    atomic_json(tmp_path / "world.json", w)
    world.propose(root, tmp_path / "world.json", "人物と原画を登録")
    world.decide(root, 1, "accept", "原典確認")
    return world.Ledger(root)


def build(ledger, path, data=None, analysis=None, keep=None):
    boards.plan(ledger, data or scene(), analysis or timing(), path, keep=keep)
    return boards.read_board(path)


def test_refine_preserves_pin_and_protected_material(ledger, tmp_path):
    from mv_pipeline.story import changes, refine

    data = scene()
    data["panels"][0]["intent"] = "「Look」の語尾で静止"
    board = build(ledger, tmp_path / "p", data)
    original = boards.read_board(tmp_path / "p")
    dest = tmp_path / "improved"
    result = refine.refine(ledger, board, dest, end=120)
    child = boards.read_board(dest)
    assert load(dest / "before.json") == original
    assert not result["errors"] and child["parent"] == original["digest"] and board == original
    assert child["music"] == original["music"] and child["world"] == original["world"]
    assert changes.restore(changes.projection(original), load(dest / "changes.json")) == changes.projection(child)
    assert child["change"]["cues"][0]["frame"] == 59
    for before, after in zip(original["shots"], child["shots"]):
        if before["ranges"] or before["anchors"] or before["start"] >= 120:
            assert before == after
    boards.plan(ledger, data, timing(), tmp_path / "inline", refine="both")
    full, _ = refine.prepare(ledger, original)
    assert full == boards.read_board(tmp_path / "inline")
    assert refine.prepare(ledger, full)[0]["shots"] == full["shots"]
    with pytest.raises(PipelineError):
        refine.prepare(ledger, {**original, "parent": "bad"})
    with pytest.raises(PipelineError):
        refine.prepare(ledger, original, start=240)


def patch(ledger, board, out, *changes):
    return boards.revise(ledger, board, {"base": board["digest"], "changes": list(changes)}, out, "test review")


def test_round_trip_exact_audio_and_html_is_data(ledger, tmp_path):
    source = scene()
    analysis = timing(44100 * 10 + 41, 44100, 29)
    a = build(ledger, tmp_path / "a", source, analysis)
    b = build(ledger, tmp_path / "b", source, analysis)
    assert a == b and a["brief"] == source
    assert analysis["tail_error_samples"] == "-41"
    assert a["shots"][-1]["end_sample"] == analysis["samples"]
    for x, y in itertools.pairwise(a["shots"]):
        assert x["end"] == y["start"] and x["end_sample"] == y["start_sample"]
    assert all(x["start_sample"] == round(Fraction(x["start"] * 44100, 29)) for x in a["shots"])
    assert boards.check(ledger, a)["errors"] == 0
    page = (tmp_path / "a/index.html").read_text("utf-8")
    assert "</script><script>bad()" not in page and "\\u003c/script>" in page and "data:image/jpeg" in page
    assert "default-src 'none'" in page
    with pytest.raises(PipelineError, match="新しい"):
        build(ledger, tmp_path / "a")
    assert boards.read_board(tmp_path / "a") == a


def test_musical_choices_have_causes_and_hard_positions_win(ledger, tmp_path):
    m = timing()
    onset = m["onset"][:]
    onset[66] = 1
    data = scene()
    data["panels"] = [data["panels"][0]]
    data["anchors"] = []
    data["ranges"] = []
    data["lyrics"] = []
    regular = build(ledger, tmp_path / "quiet", data, m)
    # At RMS .5 and nominal 60 frames the first soft target is 62.
    m = reseal(m, rms=[0.5] * 84 + [0.22] * 156, onset=onset, beat_frames=[66, 126], downbeat_frames=[66])
    accented = build(ledger, tmp_path / "loud", data, m)
    cut = accented["shots"][1]
    assert cut["target_frame"] == 62 and cut["start"] == 66 and cut["cues"]["downbeat"]
    assert regular["shots"][1]["start"] != cut["start"]
    assert regular["shots"][0]["move"] == "hold" and cut["move"] == "pull_out"
    assert cut["fx"] == "accent"
    data["ranges"] = [{"id": "hold", "start": 55, "end": 76, "intent": "止める", "kind": "still"}]
    protected = build(ledger, tmp_path / "hold", data, m)
    x = next(x for x in protected["shots"] if x["start"] == 55)
    assert (x["end"], x["move"], x["fx"]) == (76, "hold", "none")


def test_boundaries_protect_the_intended_panel_art_camera_and_state(ledger, tmp_path):
    data = scene()
    del data["panels"][1]["start"]
    data["panels"][1]["weight"] = 20
    data["ranges"] = []
    data["anchors"] = [
        {"id": "entry", "frame": 152, "panel": "A", "asset": "past", "move": "hold", "intent": "まだ消えている"}
    ]
    b = build(ledger, tmp_path / "proposal", data)
    x = next(x for x in b["shots"] if x["start"] == 152)
    assert (x["panel"], x["asset"], x["move"]) == ("A", "past", "hold")
    assert b["panels"][0]["end"] > 152
    stats = patch(ledger, b, tmp_path / "bad", {"id": x["id"], "move": "pan_left", "asset": "now"})
    assert stats["errors"] >= 4
    failures = [f for f in load(tmp_path / "bad/check.json")["findings"] if f["status"] == "error"]
    assert {f["code"] for f in failures} == {"attribute", "directive", "asset_era"}
    assert {f["field"] for f in failures if f["code"] == "directive"} == {"move", "asset"}
    data["panels"][1]["start"] = 140
    with pytest.raises(PipelineError, match="指定パネル"):
        build(ledger, tmp_path / "blocked", data)
    assert not (tmp_path / "blocked").exists()


@pytest.mark.parametrize(
    "problem",
    ["paused", "state", "misplaced", "fps", "tags", "first", "unknown", "lyric", "outside", "duration", "field"],
)
def test_conflicting_or_meaningless_inputs_do_not_produce_a_board(ledger, tmp_path, problem):
    data = scene()
    m = timing()
    if problem == "paused":
        data["anchors"][0].update(frame=94, panel="A")
    elif problem == "state":
        data["ranges"][0]["move"] = "pan_right"
    elif problem == "misplaced":
        data["ranges"][0]["panel"] = "B"
    elif problem == "fps":
        m["fps"] = 0
    elif problem == "tags":
        data["panels"][0]["tags"] = ["静止", "寄り"]
    elif problem == "first":
        data["panels"][0]["start"] = 1
    elif problem == "unknown":
        data["panels"][0]["refs"] = ["missing"]
    elif problem == "lyric":
        data["lyrics"][1]["start_s"] = 1.9
    elif problem == "outside":
        data["ranges"][0]["end"] = 241
    elif problem == "duration":
        data["ranges"][0]["start"] = 120
    else:
        data["panels"][0]["asset"] = "typo"
    with pytest.raises(PipelineError):
        build(ledger, tmp_path / "bad", data, m)
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("profile", [None, "balanced"])
def test_possible_panel_allocations_match_exhaustive_search(profile):
    rng = random.Random(1989)
    for _ in range(220):
        n = rng.randint(4, 15)
        count = rng.randint(2, min(n, 5))
        panels = [{"id": str(i), "weight": rng.randint(1, 20)} for i in range(count)]
        lo = rng.randrange(n - 1)
        hi = rng.randint(lo + 1, n)
        r = {"kind": "lock", "start": lo, "end": hi, "panel": str(rng.randrange(count))}
        anchors = [{"frame": rng.randrange(n), "panel": str(rng.randrange(count))} for _ in range(2)]
        data = {"panels": panels, "anchors": anchors, "ranges": [r]}

        def valid(cuts, anchors=anchors, r=r, lo=lo, hi=hi):
            return (
                all(cuts[int(a["panel"])] <= a["frame"] < cuts[int(a["panel"]) + 1] for a in anchors)
                and cuts[int(r["panel"])] <= lo
                and hi <= cuts[int(r["panel"]) + 1]
            )

        feasible = any(valid([0, *inner, n]) for inner in itertools.combinations(range(1, n), count - 1))
        analysis = timing(n * 1600)
        if profile:
            analysis = reseal(analysis, structure=structure.measure(np.zeros(n * 1600), 48000, 30, n))
        beat = planner.Rhythm(data, analysis, profile)
        if feasible:
            spans = planner.panel_spans(data, beat)
            assert valid([s["start"] for s in spans] + [n])
        else:
            with pytest.raises(PipelineError):
                planner.panel_spans(data, beat)


def test_unknown_trait_cannot_be_supplied_by_a_reference(ledger, tmp_path):
    data = scene()
    data["panels"][0].update(assets=["crop"], refs=["sheet"], tags=["ごくゆっくり"])
    b = build(ledger, tmp_path / "p", data)
    r = boards.check(ledger, b)
    assert not r["ready"] and not r["errors"]
    unknown = [f for f in r["findings"] if f["status"] == "unknown"]
    assert {f["code"] for f in unknown} == {"attribute", "unsupported_tag"}
    assert any(f.get("asset") == "crop" and f["actual"] is None for f in unknown)
    good = b["shots"][-1]["id"]
    crop = b["shots"][0]["id"]
    stats = patch(
        ledger,
        b,
        tmp_path / "mixed",
        {"id": crop, "status": "accepted", "take": "x"},
        {"id": good, "status": "accepted", "take": "ok"},
    )
    assert set(stats["deferred"]) == {crop} and stats["statuses"]["accepted"] == 1
    u = boards.read_board(tmp_path / "mixed")
    assert u["shots"][0]["status"] == "proposed" and u["shots"][-1]["status"] == "accepted"
    assert u["change"]["edits"][0]["after"] == digest(u["shots"][0])
    with pytest.raises(PipelineError, match="採用済み"):
        boards.record(ledger, u, "採用不可")


def test_unselected_still_checks_model_rig_and_intent(ledger, tmp_path):
    data = scene()
    data["panels"][0].update(assets=[], refs=["model"], expect={"m": {"lit": True}})
    b = build(ledger, tmp_path / "p", data)
    r = boards.check(ledger, b)
    assert not r["ready"] and r["errors"]
    assert r["dependencies"][b["shots"][0]["id"]] == ["rig", "model"]
    assert {i["code"] for i in r["findings"] if i["status"] == "error"} == {"intent_conflict", "attribute"}
    assert {i["code"] for i in r["findings"] if i["status"] == "unknown"} >= {
        "missing_image",
        "subject_unconfirmed",
    }
    world.blob_path(ledger.root, next(x for x in ledger.world()["assets"] if x["id"] == "rig")).write_bytes(
        b"changed"
    )
    assert any(i["code"] == "asset_digest" for i in boards.check(ledger, b)["findings"])


def test_keep_preserves_only_accepted_and_refuses_changed_context(ledger, tmp_path):
    original = build(ledger, tmp_path / "p")
    shot = original["shots"][0]
    patch(
        ledger, original, tmp_path / "v1", {"id": shot["id"], "status": "accepted", "take": "a", "move": "pan_left"}
    )
    v1 = boards.read_board(tmp_path / "v1")
    assert v1["shots"][1:] == original["shots"][1:] and v1["parent"] == original["digest"]
    data = scene()
    data["cadence_s"] = 0.6
    data["lyrics"][1]["text"] = "New ending"
    b = build(ledger, tmp_path / "again", data, keep=tmp_path / "v1")
    assert b["shots"][0] == v1["shots"][0] and len(b["shots"]) > len(v1["shots"])
    assert b["change"]["kept"] == [shot["id"]]
    for problem in ["lyrics", "size", "anchor", "music", "notes"]:
        changed = deepcopy(data)
        m = timing()
        if problem == "lyrics":
            changed["lyrics"][0]["text"] = "new"
        elif problem == "size":
            changed["size"] = [1280, 720]
        elif problem == "anchor":
            changed["anchors"].append({"id": "conflict", "frame": 1, "intent": "変える"})
        elif problem == "music":
            m = reseal(m, rms=[0.3] * 240)
        else:
            changed["panels"][0]["intent"] = "別の意図"
        with pytest.raises(PipelineError):
            build(ledger, tmp_path / problem, changed, m, keep=tmp_path / "v1")
    stats = patch(ledger, b, tmp_path / "v2", {"id": shot["id"], "asset": "untested"})
    assert stats["unknown"] and not stats["statuses"].get("accepted")
    assert boards.read_board(tmp_path / "v2")["shots"][0]["take"] is None
    with pytest.raises(PipelineError, match="変更元"):
        boards.revise(ledger, b, {"base": original["digest"], "changes": []}, tmp_path / "unused", "古い変更")


def test_manual_adoption_usage_is_separate_from_world_revision(ledger, tmp_path):
    b = build(ledger, tmp_path / "p")
    with pytest.raises(PipelineError, match="take"):
        patch(ledger, b, tmp_path / "missing", {"id": b["shots"][0]["id"], "status": "accepted"})
    ops = [{"id": x["id"], "take": "T01", "status": "accepted"} for x in b["shots"]]
    assert patch(ledger, b, tmp_path / "accepted", *ops)["ready"]
    accepted = boards.read_board(tmp_path / "accepted")
    boards.record(ledger, accepted, "決定")
    fresh = world.Ledger(ledger.root)
    assert fresh.head == 1 and fresh.pin() == ledger.pin()
    event = fresh.entries[-1]
    assert event["action"] == "usage" and event["board"] == accepted["digest"]
    assert event["shots"][0]["dependencies"]["past"] == sha256(tmp_path / "past.png")
    with pytest.raises(PipelineError, match="記録済み"):
        boards.record(ledger, accepted, "再登録")


@pytest.mark.parametrize(
    "field,value,code",
    [
        ("start", 1, "coverage"),
        ("end_sample", 2, "sample_position"),
        ("panel", "B", "panel_binding"),
        ("ranges", ["unknown"], "range_binding"),
        ("move", "free", "invalid_move"),
        ("fx", "new", "invalid_fx"),
        ("status", "accepted", "acceptance_record"),
        ("asset", "???", "invalid_id"),
    ],
)
def test_recheck_does_not_trust_file_edits(ledger, tmp_path, field, value, code):
    b = build(ledger, tmp_path / "p")
    b["shots"][0][field] = value
    if code == "invalid_id":
        with pytest.raises(PipelineError):
            boards.check(ledger, b)
    else:
        assert {i["code"] for i in boards.check(ledger, b)["findings"] if i["status"] == "error"} >= {
            "board_digest",
            code,
        }
    with pytest.raises(PipelineError):
        patch(ledger, b, tmp_path / "v", {"id": "s00000000", "move": "hold"})


def audio(path, silent=False):
    rate = 24000
    x = np.arange(rate * 8)
    samples = (
        np.zeros_like(x) if silent else np.sin(2 * np.pi * 110 * x / rate) * 6000 * np.exp(-10 * (x / rate % 0.5))
    )
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        out.writeframes(samples.astype("<i2").tobytes())


def test_analysis_grid_identity_silence_and_fingerprints(tmp_path):
    pytest.importorskip("soundfile")
    wav = tmp_path / "song.wav"
    audio(wav)
    g = {
        "schema_version": grid.SCHEMA,
        "audio": {"sha256": sha256(wav)},
        "beats_s": [0.5, 1, 1.5, 2],
        "downbeats": [1],
        "bpm": 120,
    }
    atomic_json(tmp_path / "g.json", g)
    out = tmp_path / "music.json"
    result = music.analyze(wav, out, grid_path=tmp_path / "g.json")
    assert (result["beat_source"], result["beats"], result["bpm"]) == ("grid", 4, 120)
    m = load(out)
    assert m["beat_frames"] == [15, 30, 45, 60] and m["downbeat_frames"] == [30]
    assert max(m["onset"]) > 0 and len(m["rms"]) == 240
    m["onset"][10] = 0.111111
    with pytest.raises(PipelineError, match="指紋"):
        music.validate(m)
    audio(wav, silent=True)
    with pytest.raises(PipelineError, match="SHA-256"):
        music.analyze(wav, tmp_path / "wrong.json", grid_path=tmp_path / "g.json")
    assert music.analyze(wav, tmp_path / "silent.json")["beat_source"] == "unavailable"
    assert set(load(tmp_path / "silent.json")["rms"]) == {0}
    with pytest.raises(FileExistsError):
        music.analyze(wav, out)
    assert load(out)["beat_source"] == "grid"


def test_story_parsers_are_only_built_when_used(monkeypatch, capsys):
    seen = []
    original = cli._story_parser

    def observe(commands, *, expand=True):
        seen.append(expand)
        return original(commands, expand=expand)

    monkeypatch.setattr(cli, "_story_parser", observe)
    assert cli.main(["--response-json", "--version"]) == 0
    assert cli.main(["--response-json", "fx", "draft", "--help"]) == 0
    assert cli.main(["--response-json", "story", "prepare", "--help"]) == 0
    cli.parser()
    assert seen == [False, False, True, True]
    assert "--analysis" in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["locked", "busy", "blocked", "occupied", "unrelated"])
def test_story_publish_rechecks_destination_and_bounds_windows_retries(tmp_path, monkeypatch, mode):
    from mv_pipeline.story import common

    out = tmp_path / "result"
    original = common.os.rename
    delays = []

    def rename(src, dest):
        if mode in ("locked", "busy") and delays:
            return original(src, dest)
        if mode == "occupied":
            out.mkdir()
            (out / "keep").write_bytes(b"existing")
        error = PermissionError("locked")
        error.winerror = {"busy": 32, "unrelated": 87}.get(mode, 5)
        raise error

    def write():
        with common.new_directory(out) as path:
            (path / "done").write_bytes(b"verified")

    monkeypatch.setattr(common, "sleep", delays.append)
    monkeypatch.setattr(common.os, "rename", rename)
    if mode in ("locked", "busy"):
        write()
        assert len(delays) == 1 and (out / "done").read_bytes() == b"verified"
    elif mode == "occupied":
        with pytest.raises(PipelineError, match="既に"):
            write()
        assert (out / "keep").read_bytes() == b"existing" and not (out / "done").exists()
    else:
        with pytest.raises(PermissionError):
            write()
        assert not out.exists()
        if mode == "blocked":
            assert 0 < sum(delays) < 2
        else:
            assert not delays
    assert not list(tmp_path.glob(".story-*"))


def test_story_asset_workers_preserve_order_and_errors(ledger, tmp_path, monkeypatch):
    from mv_pipeline.story import common, viewer

    data = scene()
    data["panels"][0]["assets"].extend(["crop", "untested"])
    board = build(ledger, tmp_path / "board", data)
    report = boards.check(ledger, board)
    monkeypatch.setattr(common.os, "cpu_count", lambda: 1)
    viewer.render(ledger, board, report, tmp_path)
    expected = (tmp_path / "index.html").read_bytes()
    monkeypatch.setattr(common.os, "cpu_count", lambda: 4)
    cache = {}
    viewer.render(ledger, board, report, tmp_path, thumbnails=cache)
    assert len(cache) == 4 and (tmp_path / "index.html").read_bytes() == expected
    (ledger.root / "objects" / next(iter(cache))).write_bytes(b"changed")
    viewer.render(ledger, board, report, tmp_path, thumbnails=cache)
    assert b'"thumbnail":null' in (tmp_path / "index.html").read_bytes()
    with pytest.raises(ValueError):
        common.map_assets(int, ["1", "2", "bad", "4"])


def test_story_batch_checks_find_later_damage_in_shot_order(ledger, tmp_path, monkeypatch):
    from mv_pipeline.story import common

    board = build(ledger, tmp_path / "board")
    names = ["past", "untested", "crop", "now"]
    assert len(board["shots"]) >= len(names)
    for shot, name in zip(board["shots"][:len(names)], names, strict=True):
        shot["asset"] = name
    board = reseal(board)
    monkeypatch.setattr(common.os, "cpu_count", lambda: 4)
    good = boards.check(ledger, board)
    assert not any(r["code"] == "asset_digest" for r in good["findings"])
    for name in ("crop", "past"):
        (ledger.root / "objects" / sha256(tmp_path / f"{name}.png")).write_bytes(b"changed")
    parallel = boards.check(ledger, board)
    monkeypatch.setattr(common.os, "cpu_count", lambda: 1)
    assert parallel == boards.check(ledger, board)
    errors = [r["asset"] for r in parallel["findings"] if r["code"] == "asset_digest"]
    assert errors[:2] == ["past", "crop"]


@pytest.fixture
def rehearsal(tmp_path, ledger):
    pytest.importorskip("cv2")
    font = ImageFont.load_default()
    assert isinstance(font, ImageFont.FreeTypeFont) and isinstance(font.path, BytesIO)
    (tmp_path / "font.ttf").write_bytes(font.path.getvalue())
    audio(tmp_path / "song.wav")
    atomic_json(tmp_path / "brief.json", scene())
    track = reseal(timing(8 * 24000, 24000), audio_sha256=sha256(tmp_path / "song.wav"))
    atomic_json(tmp_path / "track.json", track)

    def args(out, *flags):
        return list(map(str, [
            "--response-json", "story", "prepare", ledger.root, tmp_path / "brief.json",
            tmp_path / "song.wav", tmp_path / out, "--font", tmp_path / "font.ttf", *flags,
        ]))

    return args


def test_reuse_across_works_and_replay_pinned_edit_after_restore(ledger, rehearsal, tmp_path):
    """別の作品で使用記録を読み、設定の復元後も元の版で同じ素材とコマを出す。"""
    from mv_pipeline.story.compiler import compile_board

    wav, font = tmp_path / "song.wav", tmp_path / "font.ttf"
    track = load(tmp_path / "track.json")
    first = build(ledger, tmp_path / "first", analysis=track)
    edits = [{"id": s["id"], "take": f"T{i}", "status": "accepted"} for i, s in enumerate(first["shots"])]
    assert patch(ledger, first, tmp_path / "locked", *edits)["ready"]
    boards.record(ledger, boards.read_board(tmp_path / "locked"), "初回")
    usage = world.Ledger(ledger.root).entries[-1]
    assert usage["action"] == "usage"

    source = tmp_path / "world.json"
    updated = load(source)
    updated["entities"][0]["source"] = "R2"
    atomic_json(source, updated)
    proposal = world.propose(ledger.root, source, "出典の改訂")
    world.decide(ledger.root, proposal["event"], "accept", "確認済み")
    current = world.Ledger(ledger.root)
    second = build(current, tmp_path / "second", {**scene(), "id": "next"}, track)
    assert second["world"]["revision"] == 2
    wrong = {"id": second["shots"][0]["id"], "asset": "now"}
    patch(current, second, tmp_path / "wrong", wrong)
    with pytest.raises(PipelineError, match="矛盾"):
        delivery.draft(current, boards.read_board(tmp_path / "wrong"), wav, tmp_path / "blocked", font, True)
    assert not (tmp_path / "blocked").exists()

    reuse = [
        {"id": shot["id"], "asset": prev["asset"], "take": prev["take"], "status": "accepted"}
        for shot, prev in zip(second["shots"], usage["shots"], strict=True)
    ]
    assert patch(current, second, tmp_path / "reused", *reuse)["ready"]
    board = boards.read_board(tmp_path / "reused")
    boards.record(current, board, "再使用")
    compile_board(current, board, wav, tmp_path / "before", font=font, render_seed=7)

    world.restore(ledger.root, 1, "元の設定へ")
    restored = world.Ledger(ledger.root)
    assert restored.head == 3 and restored.world() == restored.world(1)
    uses = [entry for entry in restored.entries if entry["action"] == "usage"]
    assert [(v["work"], v["pin"]["revision"]) for v in uses] == [(first["brief"]["id"], 1), ("next", 2)]
    compile_board(restored, boards.read_board(tmp_path / "reused"), wav, tmp_path / "after", font=font, render_seed=7)
    manifest = load(tmp_path / "after" / "compile.json")
    assert manifest == load(tmp_path / "before" / "compile.json")
    assert manifest["world"] == restored.pin(2)
    for path, expected in manifest["files"].items():
        assert sha256(tmp_path / "after" / path) == expected == sha256(tmp_path / "before" / path)
    cuts = load(tmp_path / "after" / "material" / "cuts.json")["cuts"]
    for cut, used in zip(cuts, usage["shots"], strict=True):
        assert round(cut["start_s"] * track["fps"]) == used["start"]
        assert sha256(tmp_path / "after" / "material" / cut["image"]) == used["dependencies"][used["asset"]]


def test_json_preserves_story_script_path(ledger, tmp_path, capsys):
    atomic_json(tmp_path / "brief.json", scene())
    atomic_json(tmp_path / "track.json", timing())
    args = [ledger.root, tmp_path / "brief.json", tmp_path / "track.json", tmp_path / "board"]
    assert cli.main(["--response-json", "story", "plan", *map(str, args)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] and payload["result"]["board"] == boards.read_board(args[-1])["digest"]


def test_prepare_matches_separate_commands_and_can_reuse_analysis(rehearsal, tmp_path, ledger, capsys, monkeypatch):
    from mv_pipeline.fx import draft

    pytest.importorskip("soundfile")
    wav = tmp_path / "song.wav"
    beats = tmp_path / "grid.json"
    atomic_json(beats, {"schema_version": grid.SCHEMA, "audio": {"sha256": sha256(wav)},
                        "beats_s": [0.5, 1, 1.5, 2], "downbeats": [1], "bpm": 120})
    opts = ["--refine", "both", "--provisional", "--place-lines", "top", "first"]
    assert cli.main(rehearsal("fresh", "--grid", beats, *opts)) == 0
    view = json.loads(capsys.readouterr().out)["result"]
    assert view["provisional"] and not view["encoded"] and not view["ready"]
    assert view["round_trip"] and not view["effects_applied"]
    assert view["errors"] == 0 and view["lines"] == 2 and "line_layouts" not in view
    out = tmp_path / "fresh"
    assert all((out / name).is_file() for name in view["review"])
    assert load(out / "layout.json") == {"line_placements": {"first": "top"}}
    assert load(out / "sheet.json")["sheet"] == "sheet/layout.jpg"
    assert len(load(out / "sheet.json")["line_layouts"]) == 2
    detail = (out / "sheet.txt").read_text(encoding="utf-8")
    assert "first [" in detail and "second [" in detail and ".story-" not in detail
    music.analyze(wav, tmp_path / "music.json", grid_path=beats)
    separate = tmp_path / "standalone"
    boards.plan(ledger, scene(), load(tmp_path / "music.json"), separate / "board", refine="both")
    delivery.draft(ledger, boards.read_board(separate / "board"), wav, separate / "material",
                   tmp_path / "font.ttf", True)
    draft.render(separate / "material", separate / "sheet", sheet_only=True, placement_pages=True,
                 place_lines=[["top", "first"]])
    monkeypatch.setattr(music, "analyze", lambda *_a, **_kw: pytest.fail("unexpected reanalysis"))
    assert cli.main(rehearsal("reuse", "--analysis", out / "music.json", *opts)) == 0
    for folder in ["board", "material", "sheet"]:
        for file in (separate / folder).rglob("*"):
            if file.is_file() and file.name != ".lock":
                rel = file.relative_to(separate)
                assert sha256(file) == sha256(out / rel) == sha256(tmp_path / "reuse" / rel)


def test_prepare_preserves_approved_shots_without_recording_usage(rehearsal, tmp_path, ledger, capsys):
    track = tmp_path / "track.json"
    original = build(ledger, tmp_path / "original", analysis=load(track))
    keep = tmp_path / "accepted"
    changes = [{"id": shot["id"], "take": "v2", "status": "accepted"} for shot in original["shots"]]
    assert patch(ledger, original, keep, *changes)["ready"]
    assert cli.main(rehearsal("again", "--analysis", track, "--keep", keep)) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    assert result["ready"] and not result["provisional"] and not result["encoded"]
    assert boards.read_board(tmp_path / "again/board")["shots"] == boards.read_board(keep)["shots"]
    assert world.Ledger(ledger.root).entries == ledger.entries


@pytest.mark.parametrize(
    "reason", ["approval", "track", "audio", "missing", "placement", "fps", "existing", "conflict", "asset", "profile"]
)
def test_prepare_never_publishes_incomplete_draft(rehearsal, tmp_path, ledger, reason, capsys):
    track = tmp_path / "track.json"
    out = tmp_path / "draft"
    args = ["--analysis", track]
    if reason != "approval":
        args.append("--provisional")
    if reason == "track":
        atomic_json(track, {**load(track), "fps": 60})
    if reason == "audio":
        audio(tmp_path / "song.wav", silent=True)
    if reason == "missing":
        (tmp_path / "font.ttf").unlink()
    if reason == "placement":
        args.extend(["--place-lines", "bottom", "unknown_line"])
    if reason == "fps":
        args.extend(["--fps", "25"])
    if reason == "conflict":
        data = scene()
        data["anchors"][0]["expect"]["m"]["lit"] = False
        atomic_json(tmp_path / "brief.json", data)
    if reason == "asset":
        (ledger.root / "objects" / sha256(tmp_path / "now.png")).write_bytes(b"wrong")
    if reason == "profile":
        args.extend(["--profile", "balanced"])
    if reason == "existing":
        out.mkdir()
        (out / "keep").write_bytes(b"keep")
    assert cli.main(rehearsal("draft", *args)) == 1
    payload = json.loads(capsys.readouterr().out)
    assert not payload["ok"] and payload["error"]["code"] != "INTERNAL_ERROR"
    assert not list(tmp_path.glob(".story-*"))
    if reason == "existing":
        assert (out / "keep").read_bytes() == b"keep"
    else:
        assert not out.exists()


def test_draft_is_gated_verified_and_roundtripped(ledger, tmp_path):
    wav = tmp_path / "song.wav"
    font = tmp_path / "font.ttf"
    default_font = ImageFont.load_default()
    assert isinstance(default_font, ImageFont.FreeTypeFont) and isinstance(default_font.path, BytesIO)
    font.write_bytes(default_font.path.getvalue())
    audio(wav)
    m = reseal(timing(8 * 24000, 24000), audio_sha256=sha256(wav))
    b = build(ledger, tmp_path / "p", analysis=m)
    out = tmp_path / "material"
    with pytest.raises(PipelineError, match="provisional"):
        delivery.draft(ledger, b, wav, out, font)
    assert not out.exists()
    ok = delivery.draft(ledger, b, wav, out, font, True)
    assert ok["round_trip"] and ok["provisional"] and not ok["effects_applied"]
    receipt = load(out / "story-receipt.json")
    assert receipt["effect_suggestions"] and receipt["board"] == b["digest"]
    assert all(sha256(out / p) == h for p, h in receipt["files"].items())
    assert load(out / "lyrics.json")["lines"] == b["brief"]["lyrics"]
    assert [(x["id"], round(x["start_s"] * 30), x["move"]) for x in load(out / "cuts.json")["cuts"]] == [
        (s["id"], s["start"], s["move"]) for s in b["shots"]
    ]
    changes = [{"id": x["id"], "status": "accepted", "take": "v1"} for x in b["shots"]]
    assert patch(ledger, b, tmp_path / "approved", *changes)["ready"]
    assert not delivery.draft(ledger, boards.read_board(tmp_path / "approved"), wav, tmp_path / "agreed", font)[
        "provisional"
    ]
    for key in ["now", None]:
        dst = tmp_path / str(key)
        patch(ledger, b, dst, {"id": "s00000000", "asset": key})
        with pytest.raises(PipelineError):
            delivery.draft(ledger, boards.read_board(dst), wav, dst / "blocked", font, True)
        assert not (dst / "blocked").exists()
    audio(wav, silent=True)
    with pytest.raises(PipelineError, match="原音"):
        delivery.draft(ledger, b, wav, tmp_path / "wrong", font, True)


def test_locked_assets_constrain_both_sides_and_allow_explicit_returns(ledger, tmp_path):
    data = scene()
    data["panels"] = [data["panels"][0]]
    data["panels"][0]["assets"] = ["past", "crop", "untested"]
    data["ranges"] = []
    data["cadence_s"] = 0.6
    data["anchors"] = [
        {"id": "left", "frame": 13, "intent": "切替", "asset": "crop"},
        {"id": "right", "frame": 210, "intent": "切替", "asset": "untested"},
        {"id": "return", "frame": 229, "intent": "冒頭へ戻る", "asset": "past"},
    ]
    b = build(ledger, tmp_path / "art", data)
    assert all(x["asset"] != "past" for x in b["shots"] if 13 <= x["start"] < 229)
    assert next(s for s in b["shots"] if s["start"] == 229)["asset"] == "past"
    data["anchors"] = [{"id": "last", "frame": 200, "intent": "切替", "asset": "past"}]
    b = build(ledger, tmp_path / "art2", data)
    assert {s["asset"] for s in b["shots"] if s["start"] <= 200} == {"past"}


def test_forced_one_frame_camera_move_is_rejected(ledger, tmp_path):
    data = scene()
    data["anchors"].append({"id": "bad", "frame": 121, "intent": "直後に切替"})
    with pytest.raises(PipelineError, match="1コマ"):
        build(ledger, tmp_path / "p", data)


def test_exact_japanese_tag_and_lyric_quantization():
    assert brief.direction({"id": "art", "intent": "静止"}) == ("hold", "none")
    assert brief.direction({"id": "art", "intent": "静止とは限らない"}) == (None, None)
    assert brief.direction({"id": "art", "intent": "窓へ", "tags": ["右へ", "余韻"]}) == ("pan_right", "fade")
    source = {"lyrics": [{"id": "a", "start_s": 0.029, "end_s": 0.06}]}
    assert not brief.lyrics_in(source, 0, 1, 30)
    assert brief.lyrics_in(source, 1, 2, 30) == source["lyrics"]
    assert not brief.lyrics_in(source, 2, 3, 30)


def test_cli_ledger_and_strict_inspection(tmp_path, ledger, capsys):
    def run(*args, code=0):
        assert cli.main(["story", *map(str, args)]) == code
        capture = capsys.readouterr()
        assert not capture.err
        return json.loads(capture.out)

    assert run("history", ledger.root)["events"][-1]["revision"] == 1
    assert run("diff", ledger.root, "--proposal", 1)["base"] == 0
    assert run("export", ledger.root, tmp_path / "exported")["world"] == ledger.pin()
    root = tmp_path / "copy"
    event = run("propose", root, tmp_path / "exported/world.json", "--note", "写し")["event"]
    assert run("review", root, event, "accept", "--note", "照合")["head"] == ledger.pin()
    assert run("restore", root, 1, "--note", "試験")["head"]["revision"] == 2
    atomic_json(tmp_path / "input.json", scene())
    atomic_json(tmp_path / "music.json", timing())
    d = tmp_path / "v"
    result = run("plan", root, tmp_path / "input.json", tmp_path / "music.json", d, "--revision", 1)
    assert result["errors"] == 0 and result["world"] == ledger.pin()
    assert run("check", root, d, "--strict", code=1)["unknown"] == 0
    assert not run("check", root, d, "--out", tmp_path / "audit.json")["ready"]
    assert load(tmp_path / "audit.json") == load(d / "check.json")
    scoped = tmp_path / "scoped.json"
    assert cli.main(["story", "check", str(root), str(d), "--window", "2", "2", "--out", str(scoped)]) != 0
    capsys.readouterr()
    assert not scoped.exists()
    result = run("check", root, d, "--window", 0, 1, "--out", scoped)
    assert result["window"] == [0, 1] and len(result["cuts"]) == 1 and result["report"] == str(scoped)
    assert load(scoped) == load(d / "check.json")
    assert run("check", root, d, "--brief") == boards.summary(load(scoped))
    base = boards.read_board(d)
    change = {
        "base": base["digest"],
        "changes": [{"id": "s00000000", "status": "accepted", "asset": "crop", "take": "V1"}],
    }
    atomic_json(tmp_path / "edits.json", change)
    result = run("revise", root, d, tmp_path / "edits.json", tmp_path / "v2", "--note", "見切れ", code=1)
    assert result["deferred"] == {"s00000000": ["attribute"]}
    assert cli.main(["--response-json", "story", "check", str(root), str(d), "--strict"]) == 1
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["ok"] is True and envelope["exit_code"] == 1
    assert envelope["result"]["ready"] is False
    assert cli.main(["--response-json", "story", "check", str(root), str(d)]) == 0
    assert json.loads(capsys.readouterr().out)["result"]["ready"] is False


def test_measuring_separate_stills_never_counts_a_cut(ledger, tmp_path, monkeypatch):
    from mv_pipeline.story import evidence

    path = tmp_path / "stub.mp4"
    path.write_bytes(b"stub")
    data = scene()
    data["ranges"].extend(
        [
            {"id": "near", "kind": "still", "start": 86, "end": 90, "intent": "直前に止める"},
            {"id": "one", "kind": "still", "start": 0, "end": 1, "intent": "冒頭1コマ"},
        ]
    )
    b = build(ledger, tmp_path / "p", data)
    monkeypatch.setattr(evidence.video, "describe", lambda _: {"fps": 30.0})
    monkeypatch.setattr(evidence.probe, "decode", lambda *_: {"ok": True, "frames": 240, "error": None})

    def frames(path, selected, info, count):
        for f in sorted(selected):
            yield f, np.full((4, 6, 3), 200 if f < 90 else 3 if f == 101 else 0, dtype=np.uint8)

    monkeypatch.setattr(evidence.video, "selected_frames", frames)
    out = tmp_path / "evidence.json"
    assert evidence.measure(ledger, b, path, out, "reference")["stills"] == 3
    report = load(out)
    assert report["scope"] == "reference" and report["board"] == b["digest"]
    assert [s["max_mean_absolute_delta"] for s in report["stills"]] == [3, 0, None]
    assert [s["adjacent_pairs"] for s in report["stills"]] == [29, 3, 0]
    monkeypatch.setattr(evidence.probe, "decode", lambda *_: {"ok": True, "frames": 241, "error": None})
    with pytest.raises(PipelineError, match="総コマ"):
        evidence.measure(ledger, b, path, tmp_path / "bad.json", "render")


def test_reference_notes_index_intersections_without_cutting_or_claiming_a_pass(ledger, tmp_path):
    data = scene()
    baseline = build(ledger, tmp_path / "initial", data)
    data["notes"] = [
        {"id": "a", "text": "人物の目線を確認", "start": 119, "end": 121, "source": "原稿"},
        {"id": "b", "text": "切替位置", "start": 120, "source": "原稿"},
        {"id": "c", "text": "前のカット", "start": 119, "source": "原稿"},
    ]
    board = build(ledger, tmp_path / "with_notes", data)
    assert board["digest"] != baseline["digest"] and board["shots"] == baseline["shots"]
    a, b, c = boards.check(ledger, board)["notes"]
    assert a["status"] == "manual_review" and a["shots"] == ["s00000090", "s00000120"]
    assert a["ranges"] == ["stop"] and not a["starts_on_cut"]
    assert b["anchors"] == ["turn"] and b["starts_on_cut"] and b["shots"] == ["s00000120"]
    assert c["shots"] == ["s00000090"] and c["ranges"] == ["stop"]
    patch(ledger, board, tmp_path / "chosen", {"id": "s00000120", "take": "v1", "status": "accepted"})
    data["notes"][0]["text"] = "目線を逆にする"
    with pytest.raises(PipelineError, match="採用済み"):
        build(ledger, tmp_path / "retry", data, keep=tmp_path / "chosen")
    data["notes"][0]["end"] = 241
    with pytest.raises(PipelineError, match="メモ"):
        build(ledger, tmp_path / "out", data)


def test_onset_in_the_middle_is_not_an_accent_at_the_cut(ledger, tmp_path):
    data = scene()
    levels = [0.48] * 240
    beats = [0, 60, 120, 180]
    late = [0] * 240
    late[25] = 1
    m = reseal(timing(), beat_frames=beats, rms=levels, onset=late)
    start = build(ledger, tmp_path / "late", data, m)["shots"][0]
    assert start["fx"] == "none" and start["onset_peak"] == 1 and start["onset_at_cut"] == 0
    assert start["move"] == "hold" and start["camera_reason"] == "steady"
    late[1] = 1
    levels[25:70] = [0.94] * 45
    m = reseal(m, rms=levels, onset=late)
    first = build(ledger, tmp_path / "early", data, m)["shots"][0]
    assert first["move"] == "push_in" and first["camera_reason"] == "rising"
    assert first["fx"] == "accent" and first["onset_at_cut"] == 1
    data["panels"][0]["tags"] = ["静止"]
    kept = build(ledger, tmp_path / "still", data, m)["shots"][0]
    assert kept["move"] == "hold" and kept["fx"] == "none" and kept["effect_reason"] == "instruction"


@pytest.fixture
def timing_example():
    path = Path(__file__).resolve().parents[1] / "examples" / "story" / "mondo_timing.py"
    spec = importlib.util.spec_from_file_location("timing_example", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def preview_for_scene():
    """Two padded 24 fps segments, four trimmed shots spanning eight seconds."""
    panels = [{"direction": p["intent"]} for p in scene()["panels"]]
    board = {"panels": panels, "passages": {}}
    segments = []
    for i, panel in enumerate(panels):
        shots: list[dict] = [
            {"n": 1, "start_frame": 0, "frames": 63, "camera": "Do not apply"},
            {"n": 2, "start_frame": 63, "frames": 33},
        ]
        segments.append(
            {"index": i, "song_start_frame": 96 * i, "trim_frames": 96, "gen_frames": 104, "shots": shots}
        )
        board["passages"][f"seg{i:03d}"] = [
            {
                "shot": s["n"],
                "panel": i + 1,
                "direction": panel["direction"],
                "start_seconds": round((i * 96 + s["start_frame"]) / 24, 3),
            }
            for s in shots
        ]
    return {"id": "discard", "segments": segments, "storyboard": board}


def test_external_timing_optional_bounded_and_same_panel(timing_example, ledger, tmp_path):
    tool = timing_example
    data = scene()
    data.pop("ranges")
    m = timing()
    raw = tool.source(preview_for_scene(), m["audio_sha256"])
    assert "id" not in raw
    lines, shots = tool.unpack(raw)
    assert lines == [p["intent"] for p in data["panels"]]
    assert [s["start"] for s in shots] == [0, 63, 96, 159] and shots[-1]["end"] == 192
    base = build(ledger, tmp_path / "solo", data)
    hints = tool.Advice(raw, 0)
    boards.plan(ledger, data, m, tmp_path / "disabled", advice=hints)
    assert boards.read_board(tmp_path / "disabled") == base
    hints = tool.Advice(raw)
    boards.plan(ledger, data, m, tmp_path / "advised", advice=hints)
    other = boards.read_board(tmp_path / "advised")
    assert other["panels"] == base["panels"]
    assert [s["start"] for s in base["shots"]] == [0, 77, 120, 197]
    assert [s["start"] for s in other["shots"]] == [0, 79, 120, 199]
    assert all(s["move"] != "Do not apply" for s in other["shots"])
    assert other["timing_advice"] == hints.receipt()
    assert other["timing_advice"]["source_sha256"] == digest(raw)
    assert hints.near("A", 77, range(240)) == {79: ["seg000.2"]}
    assert not hints.near("B", 77, range(240))
    assert not hints.near("A", 71, range(240))
    assert not hints.near("A", 77, range(70, 79))
    # Reusing an instance must never keep a previous plan's event log.
    boards.plan(ledger, scene(), m, tmp_path / "stop", advice=hints)
    stopped = boards.read_board(tmp_path / "stop")
    assert [(s["start"], s["end"]) for s in stopped["shots"] if s["ranges"]] == [(90, 120)]
    assert all(x["panel"] == "B" for x in hints.events)
    assert not boards.check(ledger, stopped)["errors"]


def test_external_timing_respects_kept_take_and_source_clock(timing_example, ledger, tmp_path):
    tool = timing_example
    data = scene()
    data.pop("ranges")
    old = build(ledger, tmp_path / "old", data)
    patch(ledger, old, tmp_path / "pin", {"id": old["shots"][0]["id"], "status": "accepted", "take": "test"})
    prev = boards.read_board(tmp_path / "pin")
    raw = tool.source(preview_for_scene(), timing()["audio_sha256"])
    hints = tool.Advice(raw, 0.46)
    boards.plan(ledger, data, timing(), tmp_path / "kept", keep=tmp_path / "pin", advice=hints)
    new = boards.read_board(tmp_path / "kept")
    assert new["shots"][0] == prev["shots"][0] and new["parent"] == prev["digest"]
    assert new["shots"][-1]["start"] == 199
    assert hints.near("A", 72, range(240)) == {79: ["seg000.2"]}
    assert not hints.near("A", 87, range(240))
    assert hints.near("A", 86, range(240)) == {79: ["seg000.2"]}
    # At 28 fps, 63/24 maps from 73.5 to 74. At frame 81 a rounded gap of 7 hides a gap over 0.25 s.
    hints.bind(data, timing(fps=28))
    assert hints.near("A", 80, range(240)) == {74: ["seg000.2"]}
    assert not hints.near("A", 81, range(240))
    assert not boards.check(ledger, new)["errors"]


@pytest.mark.parametrize("gain", [-0.1, 0.461, True, float("nan"), float("inf"), "0.23"])
def test_external_timing_rejects_bad_weight(timing_example, gain):
    with pytest.raises(PipelineError):
        timing_example.Advice({}, gain)


@pytest.mark.parametrize(
    "fault",
    [
        "song",
        "clock",
        "gap",
        "overlap",
        "phrase",
        "order",
        "trim",
        "start",
        "schema",
        "empty",
        "tail",
        "bool",
        "text",
    ],
)
def test_inconsistent_preview_cannot_produce_a_board(fault, timing_example, ledger, tmp_path):
    tool = timing_example
    raw = tool.source(preview_for_scene(), timing()["audio_sha256"])
    seg = raw["segments"][1]
    pair = raw["storyboard"]["passages"]["seg001"][0]
    music_record = timing()
    if fault == "song":
        raw["audio_sha256"] = "b" * 64
    elif fault == "clock":
        raw["fps"] = 30
    elif fault == "gap":
        seg["song_start_frame"] += 1
    elif fault == "overlap":
        seg["shots"][1]["start_frame"] -= 1
    elif fault == "phrase":
        pair["direction"] = "改訂"
    elif fault == "order":
        pair["shot"] = 2
    elif fault == "trim":
        seg["gen_frames"] = 95
    elif fault == "start":
        pair["start_seconds"] = 4.005
    elif fault == "schema":
        raw.pop("schema")
    elif fault == "empty":
        raw["storyboard"]["panels"] = []
    elif fault == "tail":
        music_record = timing(9 * 48000)
    elif fault == "bool":
        seg["index"] = True
    else:
        raw["storyboard"]["panels"][1]["direction"] = "改訂"
        for entry in raw["storyboard"]["passages"]["seg001"]:
            entry["direction"] = "改訂"
    with pytest.raises(PipelineError):
        boards.plan(ledger, scene(), music_record, tmp_path / "invalid", advice=tool.Advice(raw))
    assert not (tmp_path / "invalid").exists()


def test_external_timing_example_command(timing_example, ledger, tmp_path, capsys):
    tool = timing_example
    for name, data in [("brief", scene()), ("music", timing()), ("quote", preview_for_scene())]:
        atomic_json(tmp_path / name, data)
    record = tmp_path / "timing"
    out = tmp_path / "result"
    args = ["--pack", str(tmp_path / "quote"), "a" * 64, str(record)]
    assert tool.main(args) == 0
    assert json.loads(capsys.readouterr().out)["shots"] == 4
    assert tool.main(args) == 1
    assert tool.main([str(x) for x in (ledger.root, tmp_path / "brief", tmp_path / "music", record, out)]) == 0
    assert boards.read_board(out)["timing_advice"]["source_sha256"] == digest(load(record))
    assert tool.main([str(x) for x in (ledger.root, tmp_path / "brief", tmp_path / "music", out, record)]) == 1


def _tones(notes, seconds=6, rate=8000):
    return sum(0.17 * np.sin(2 * np.pi * np.arange(rate * seconds) * f / rate) for f in notes)


def detailed():
    mono = np.r_[_tones([261.63, 329.63, 392], 4), _tones([196, 246.94, 293.67], 4)]
    return reseal(timing(rate=8000, samples=len(mono)), structure=structure.measure(mono, 8000, 30, 240))


def unlocked():
    d = scene()
    for k in ("ranges", "anchors", "lyrics"):
        d.pop(k)
    d["panels"][1].pop("start")
    return d


def test_sections_recurrence_and_chord_margin():
    c = _tones([261.63, 329.63, 392])
    a = _tones([220, 261.63, 329.63])
    g = _tones([196, 246.94, 293.67])
    y = np.r_[c, a, g, c]
    st = structure.measure(y, 8000, 30, 720)
    assert [s["start"] for s in st["sections"]] == [0, 180, 360, 540]
    assert st["sections"][-1]["repeat_of"] == 0
    assert [r["chord"] for r in st["bins"][::24]] == ["C", "Am", "G", "C"]
    assert st == structure.measure(y, 8000, 30, 720)
    low = structure.measure(_tones([110], 2), 8000, 30, 60)["bins"][2]
    high = structure.measure(_tones([2400], 2), 8000, 30, 60)["bins"][2]
    assert low["bands"][0] > 0.99 and high["bands"][2] > 0.99 and low["centroid_hz"] < high["centroid_hz"]
    assert low["chord"] == high["chord"] == "N"


@pytest.mark.parametrize("fps", [1, 3, 4, 5, 6, 12, 23, 24, 25, 30, 59, 120])
def test_no_false_chords_and_lengths(fps):
    for mono in (np.zeros(8064), np.random.default_rng(34).normal(0, 0.02, 43013), np.zeros(round(8000 / fps))):
        n = round(len(mono) * fps / 8000)
        st = structure.measure(mono, 8000, fps, n)
        structure.validate(st, dict(frames=n, fps=fps, rate=8000))
        assert set(r["chord"] for r in st["bins"]) == {"N"}
        assert not st["transitions"] and len(st["sections"]) == 1


@pytest.mark.parametrize(
    "fault", ["confidence", "flatness", "bands", "centroid", "chain", "repeat", "short", "chord", "frame"]
)
def test_structure_input_is_validated_before_planning(fault):
    song = detailed()
    st = song["structure"]
    row = st["bins"][0]
    if fault in ("confidence", "flatness"):
        row[fault] = -0.1
    if fault == "bands":
        row["bands"] = [1, 2]
    if fault == "centroid":
        row["centroid_hz"] = 4001
    if fault == "chain":
        st["sections"][0]["end"] += 1
    if fault == "repeat":
        st["sections"][0]["repeat_of"] = 0
    if fault == "short":
        st["bins"].pop()
    if fault == "chord":
        row["chord"] = "claimed-key"
    if fault == "frame":
        st["bins"][1]["frame"] = 1
    with pytest.raises(PipelineError):
        music.validate(reseal(song))


def test_importance_hard_positions_and_legal_alignment(ledger):
    d = unlocked()
    song = detailed()
    d["panels"][0].update(importance=1, role="climax")
    d["panels"][1].update(importance=3)
    board = boards.prepare(ledger, d, song, profile="balanced")
    assert abs(board["panels"][0]["end"] - 60) < 6
    assert board["panels"][0]["allocation"]["source"] == "importance"
    d["panels"][0].update(weight=3)
    assert boards.prepare(ledger, d, song, profile="balanced")["panels"][0]["end"] == 120
    d["panels"][1].update(start=37)
    assert boards.prepare(ledger, d, song, profile="balanced")["panels"][0]["end"] == 37
    with pytest.raises(PipelineError):
        boards.prepare(ledger, d, song)
    with pytest.raises(PipelineError):
        boards.prepare(ledger, d, timing(), profile="pulse")
    assert pacing.priority({"intent": "転機"})["units"] > pacing.priority({"intent": "導入"})["units"]
    assert pacing.priority({"intent": "止まる。立つ。"})["units"] > pacing.priority({"intent": "空"})["units"]


@pytest.mark.parametrize(
    "bad", [{"role": "foo"}, {"importance": 6}, {"importance": 0}, {"importance": True}, {"importance": 1.1}]
)
def test_bad_importance(ledger, bad):
    d = unlocked()
    d["panels"][0].update(bad)
    with pytest.raises(PipelineError):
        boards.prepare(ledger, d, detailed(), profile="balanced")


def test_ranking_validates_all_candidates_uses_no_reference(ledger, tmp_path):
    out = tmp_path / "choices"
    result = compare.compare(ledger, scene(), detailed(), out)
    assert result["unique_valid"] >= 2
    assert result["recommended"] in pacing.PROFILES
    for p in pacing.PROFILES:
        child = boards.read_board(out / p)
        assert not boards.check(ledger, child)["errors"]
        assert all(s["status"] != "accepted" for s in child["shots"])
        assert child["profile"] == p
        assert any((s["start"], s["end"], s["move"], s["fx"]) == (90, 120, "hold", "none") for s in child["shots"])
    assert not load(out / "comparison.json")["accepted"]
    assert "<script>bad()" not in (out / "index.html").read_text("utf-8")
    broken = scene()
    broken["panels"][0]["assets"] = ["now"]
    result = compare.compare(ledger, broken, detailed(), tmp_path / "none")
    assert result["recommended"] is None and all(r["errors"] for r in result["candidates"])


def test_fully_fixed_duplicates_cannot_inflate_choices(ledger, tmp_path):
    data = scene()
    data["ranges"].extend(
        [dict(kind="still", start=a, end=b, intent="止め", id=str(a)) for a, b in ((0, 90), (120, 240))]
    )
    r = compare.compare(ledger, data, detailed(), tmp_path / "same")
    assert r["unique_valid"] == 1 and sum("duplicate_of" in u for u in r["candidates"]) == 2


def test_local_expands_only_intersected_shots_keeps_origin(ledger, tmp_path):
    data = unlocked()
    original = boards.prepare(ledger, data, detailed(), profile="balanced")
    d = deepcopy(data)
    d["ranges"] = [dict(id="later", panel="A", kind="still", start=130, end=142, intent="止め")]
    old_hash = digest(original)
    with pytest.raises(PipelineError):
        replan.replan(ledger, original, d, tmp_path / "fail", 130, 142, "narrow")
    assert not (tmp_path / "fail").exists()
    output = replan.replan(ledger, original, d, tmp_path / "partial", 105, 148, "visual cue")
    child = boards.read_board(tmp_path / "partial")
    assert child["parent"] == original["digest"] and old_hash == digest(original)
    assert child["change"]["requested"] == [105, 148]
    assert output["expanded"][0] < 105 and output["expanded"][1] > 148
    assert child["shots"][0] == original["shots"][0] and child["shots"][-1] == original["shots"][-1]
    assert child["panels"][0]["end"] >= 142 and child["change"]["shifted_panels"]
    assert [(r["start"], r["end"], r["move"]) for r in child["shots"] if r["ranges"]] == [(130, 142, "hold")]
    assert output["outside"] == 2 and not output["errors"]


@pytest.mark.parametrize("mode", ["accepted", "manual", "proposed_with_take"])
def test_replan_respects_protected_work_in_window(ledger, tmp_path, mode):
    d = unlocked()
    original = boards.prepare(ledger, d, detailed(), profile="balanced")
    key = original["shots"][0]["id"]
    edit = {
        "accepted": {"status": "accepted", "take": "302"},
        "manual": {"move": "pull_out"},
        "proposed_with_take": {"take": "unfinished"},
    }[mode]
    patch(ledger, original, tmp_path / "hand", {"id": key, **edit})
    old = boards.read_board(tmp_path / "hand")
    next_board, _ = replan.prepare(ledger, old, d, 0, 240, "try pulse", profile="pulse")
    assert next_board["shots"][0] == old["shots"][0]
    assert next_board["change"]["retained"] == [key]
    d["anchors"] = [dict(id="new", intent="late", frame=30)]
    with pytest.raises(PipelineError):
        replan.prepare(ledger, old, d, 0, 240, "conflict")


@pytest.mark.parametrize(
    "bad", ["lyric", "camera", "remove", "range", "other", "base", "era", "new-outside", "reorder", "anchor"]
)
def test_local_rejects_modified_instructions(ledger, bad):
    data = scene()
    original = boards.prepare(ledger, data, detailed(), profile="balanced")
    d = deepcopy(data)
    if bad == "lyric":
        d["lyrics"][0]["text"] += "!"
    if bad == "camera":
        d["panels"][0]["move"] = "pull_out"
    if bad == "remove":
        d.pop("anchors")
    if bad == "range":
        d["ranges"][0]["start"] += 1
    if bad == "other":
        d["panels"][1]["intent"] += " next"
    if bad == "base":
        original["shots"][0]["move"] = "pull_out"
    if bad == "era":
        d["anchors"].append(dict(id="conflict", frame=30, intent="cue", asset="now"))
    if bad == "new-outside":
        d["notes"] = [dict(id="note", text="wrong place", start=100, source="director")]
    if bad == "reorder":
        d["panels"].reverse()
    if bad == "anchor":
        d["anchors"][0].pop("expect")
    with pytest.raises(PipelineError):
        replan.prepare(ledger, original, d, 0, 61, "conflict")


def params(tmp_path):
    return dict(
        cache=tmp_path / "cache",
        audio_sha256="a" * 64,
        request={"storyboard": {"panels": preview_for_scene()["storyboard"]["panels"]}, "seed": 0},
        engine={"version": "test", "commit": "123", "settings_sha256": "d" * 64, "models_sha256": "b" * 64},
        preview=lambda _: preview_for_scene(),
    )


def test_timing_compaction_does_not_modify_board_or_leak_prompt(ledger):
    raw = external.source(preview_for_scene(), "a" * 64)
    small = external.compact(raw)
    assert not any(part in str(small) for part in ("雲", "Do not apply", "灯り"))
    for fps in (12, 24, 25, 28, 30, 48, 59, 120):
        m = timing(fps=fps)
        d = unlocked()
        for gain in (0, 0.23, 0.46):
            left = boards.prepare(ledger, d, m, advice=external.Advice(raw, gain))
            right = boards.prepare(ledger, d, m, advice=external.Advice(small, gain))
            assert left == right
    small["runs"][0][0][1] -= 1
    with pytest.raises(PipelineError):
        external.validate(small)


@pytest.mark.parametrize(
    "key", ["seed", "fps", "audio", "commit", "settings_sha256", "models_sha256", "version", "directions"]
)
def test_connector_fingerprints_the_complete_request(tmp_path, key):
    kw = params(tmp_path)
    packet, first = connector.obtain(**kw)
    kw["preview"] = None
    assert connector.obtain(**kw)[1]["calls"] == 0
    if key == "seed":
        kw["request"]["seed"] = 1
    elif key == "directions":
        kw["request"]["storyboard"]["panels"][0]["direction"] = "edit"
    elif key == "fps":
        kw["fps"] = 30
    elif key == "audio":
        kw["audio_sha256"] = "1" * 64
    else:
        kw["engine"][key] = "e" * 64
    with pytest.raises(PipelineError):
        connector.obtain(**kw)
    assert packet and first["calls"] == 1


def test_a_worker_may_return_a_packet_with_the_common_format_field(tmp_path):
    """mv formats migrate で欄をそろえた記録も、縮めた記録として受け取る。"""
    from mv_pipeline import format_migrate

    kw = params(tmp_path)
    small = external.compact(external.source(preview_for_scene(), "a" * 64))
    moved = format_migrate.convert(small, tmp_path)[0]
    assert "schema" not in moved
    kw["preview"] = lambda _: moved
    assert connector.obtain(**kw)[0] == moved
    kw["preview"] = None
    assert connector.obtain(**kw)[0] == moved


def test_parallel_requests_coalesce_and_corruption_fails_closed(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    kw = params(tmp_path)
    with ThreadPoolExecutor(max_workers=5) as pool:
        result = list(pool.map(lambda _: connector.obtain(**kw), range(10)))
    assert sum(r[1]["calls"] for r in result) == 1 and all(r[0] == result[0][0] for r in result)
    path = kw["cache"] / result[0][1]["key"] / "timing.json"
    info = load(path)
    info["timing"]["fps"] = 25
    atomic_json(path, info)
    with pytest.raises(PipelineError):
        connector.obtain(**kw)
    assert connector.obtain(**kw, refresh=True)[0] == result[0][0]


def test_connector_probe_skip_explicit_fallback_and_cache(ledger, tmp_path):
    kw = params(tmp_path)
    data = unlocked()
    song = detailed()

    def run(name, **opts):
        return connector.connect(ledger, data, lambda: song, tmp_path / name, **kw, **opts)["connection"]

    live = run("live")
    assert live["calls"] == 1
    assert run("second")["status"] == "hit"
    assert boards.read_board(tmp_path / "live") == boards.read_board(tmp_path / "second")
    assert run("disabled", gain=0)["calls"] == 0
    assert "timing_advice" not in boards.read_board(tmp_path / "disabled")
    kw["preview"] = None
    kw["request"]["seed"] = 5
    with pytest.raises(PipelineError):
        run("must_raise")
    assert not (tmp_path / "must_raise").exists()
    assert run("explicit", fallback=True)["status"] == "fallback"
    assert boards.read_board(tmp_path / "explicit") == boards.read_board(tmp_path / "disabled")
    data["cadence_s"] = 45
    assert run("skip", probe=True)["status"] == "proven_no_change"


def test_no_effect_proof_is_conservative_on_both_clocks(ledger):
    d = unlocked()
    packet = external.compact(external.source(preview_for_scene(), "a" * 64))
    counts = set()
    for fps in (12, 24, 30, 60):
        for gain in (0.001, 0.23, 0.46):
            for cadence in (1, 1.92, 2.1, 3, 6):
                d["cadence_s"] = cadence
                m = timing(fps=fps)
                proof = connector.Potential(gain)
                native = boards.prepare(ledger, d, m, advice=proof)
                other = boards.prepare(ledger, d, m, advice=external.Advice(packet, gain))
                counts.add(bool(proof.possible))
                if not proof.possible:
                    assert native["shots"] == other["shots"]
    assert counts == {False, True}


def test_literal_lyrics_unique_and_ambiguous_evidence(ledger):
    d = unlocked()
    d.update(
        link_lyrics=True,
        lyrics=[
            dict(id="l1", start_s=0, end_s=1, text="橋　のうえ"),
            dict(id="l2", start_s=3, end_s=4.9, text="赤い花"),
            dict(id="l3", start_s=6, end_s=7, text="橋のうえ"),
        ],
    )
    d["panels"][0]["intent"] = "「赤い花」と「橋のうえ」と「任意」の語"
    # A strong, conflicting chord change can win over the soft line hint.
    conflict = boards.prepare(ledger, d, detailed(), profile="balanced")
    assert conflict["panels"][0]["lyric_links"][0]["status"] == "outside"
    assert any(r["code"] == "lyric_outside" for r in boards.check(ledger, conflict)["findings"])
    # In a neutral bed with a pulse at the end of the line the hint itself
    # should change the result relative to the same recording without quotes.
    neutral = reseal(
        detailed(),
        structure=structure.measure(np.zeros(64000), 8000, 30, 240),
        beat_frames=[147],
        downbeat_frames=[147],
    )
    unlinked = boards.prepare(ledger, dict(d, link_lyrics=False), neutral, profile="balanced")
    assert unlinked["panels"][0]["end"] < 147
    bd = boards.prepare(ledger, d, neutral, profile="balanced")
    values = bd["panels"][0]["lyric_links"]
    assert [r["status"] for r in values] == ["covered", "ambiguous", "unmatched"]
    assert bd["panels"][0]["end"] >= 147
    d["panels"][1]["start"] = 120
    forced = boards.prepare(ledger, d, neutral, profile="balanced")
    assert forced["panels"][0]["end"] == 120
    assert any(
        f["code"] == "lyric_outside" and f["status"] == "unknown" for f in boards.check(ledger, forced)["findings"]
    )
    forced["panels"][0]["lyric_links"][0]["status"] = "covered"
    assert boards.check(ledger, reseal(forced))["errors"]
    d["panels"][1]["intent"] = "「赤い花」によせる"
    tie = boards.prepare(ledger, d, detailed(), profile="balanced")
    assert tie["panels"][1]["lyric_links"][0]["status"] == "ambiguous"
    d["lyrics"] = []
    with pytest.raises(PipelineError):
        boards.prepare(ledger, d, detailed(), profile="balanced")


def test_soft_priority_is_explicit_and_preserves_relative_weight(ledger):
    d = unlocked()
    d["panels"][0]["importance"] = 1
    d["panels"][1]["importance"] = 5
    m = detailed()
    ratio = boards.prepare(ledger, d, m, profile="balanced")
    d["importance_mode"] = "soft"
    soft = boards.prepare(ledger, d, m, profile="balanced")
    assert ratio["panels"][0]["allocation"]["ideal_frames"] == 40
    assert soft["panels"][0]["allocation"]["ideal_frames"] == 96
    d["panels"][0]["weight"] = 2
    d["panels"][1]["weight"] = 1
    assert boards.prepare(ledger, d, m, profile="balanced")["panels"][0]["allocation"]["ideal_frames"] == 160
    d["importance_mode"] = "missing"
    with pytest.raises(PipelineError):
        boards.prepare(ledger, d, m, profile="balanced")


def test_restoring_delta_and_no_implicit_acceptance(ledger, tmp_path):
    from mv_pipeline.story import changes

    d = unlocked()
    board = boards.prepare(ledger, d, detailed(), profile="balanced")
    out = tmp_path / "replan"
    replan.replan(ledger, board, d, out, 0, 120, "tempo", profile="pulse")
    projection = changes.projection(board)
    patchfile = load(out / "changes.json")
    actual = changes.restore(projection, patchfile)
    assert actual == changes.projection(boards.read_board(out))
    assert all(x["status"] != "accepted" for x in actual)
    with pytest.raises(PipelineError):
        changes.restore(projection[:-1], patchfile)
    patchfile["write"][0]["end"] += 1
    with pytest.raises(PipelineError):
        changes.restore(projection, patchfile)
    with pytest.raises(PipelineError):
        changes.restore(projection, reseal(patchfile))


@pytest.mark.parametrize("fault", ["board", "check", "html", "asset"])
def test_session_rechecks_before_referencing_results(ledger, tmp_path, fault):
    from mv_pipeline.story.session import Session

    cache = Session(ledger.root)
    data = unlocked()
    music_data = detailed()
    out = tmp_path / "out"

    def lookup():
        return cache.lookup(data, music_data, profile="balanced")

    assert lookup() is None
    response = cache.plan(data, music_data, out, profile="balanced")
    assert lookup()["board"] == response["board"] and lookup()["reference_only"]
    assert cache.lookup(data, music_data, profile="pulse") is None
    assert cache.lookup(dict(data, title="edit"), music_data, profile="balanced") is None
    if fault == "asset":
        first = ledger.world()["assets"][0]
        (ledger.root / "objects" / first["sha256"]).write_bytes(b"modified")
    elif fault == "html":
        (out / "index.html").write_text("modified", encoding="utf-8")
    else:
        atomic_json(out / (fault + ".json"), {})
    with pytest.raises(PipelineError):
        lookup()


def test_studio_is_lazy_for_disabled_and_proven_no_effect(ledger, tmp_path):
    params0 = params(tmp_path)

    def unavailable():
        raise AssertionError("No studio is needed")

    params0.update(engine=unavailable, preview=unavailable)
    request = dict(unlocked(), cadence_s=120)
    for i, gain in enumerate((0, 0.23)):
        info = connector.connect(ledger, request, detailed(), tmp_path / str(i), gain=gain, probe=True, **params0)
        assert info["connection"]["calls"] == 0


def test_verified_cache_envelope_and_scoped_readout(ledger, tmp_path):
    from mv_pipeline.story.changes import excerpt

    kw = params(tmp_path)
    _, hit = connector.obtain(**kw)
    payload = load(kw["cache"] / hit["key"] / "timing.json")
    bd = boards.prepare(ledger, scene(), detailed(), advice=external.Advice(payload), profile="balanced")
    view = excerpt(bd, boards.check(ledger, bd), 90, 120)
    assert [(r["start"], r["end"]) for r in view["cuts"]] == [(90, 120)]
    assert view["issues"] == []
    with pytest.raises(PipelineError):
        excerpt(bd, boards.check(ledger, bd), 120, 120)
    payload["key"] = "a" * 64
    with pytest.raises(PipelineError):
        external.Advice(payload)


def test_independent_beat_recurrence_abstains_on_drone_and_detects_progression():
    a = _tones([261.63, 329.63, 392], 1)
    b = _tones([196, 246.94, 293.67], 1)
    c = _tones([220, 261.63, 329.63], 1)
    phrase = np.concatenate([a, b, c, b, a, c, b, a])
    seq = np.r_[phrase, phrase * 0.65, a]
    m = {"rate": 8000, "beat_frames": list(range(0, 510, 15)), "structure": structure.measure(seq, 8000, 30, 510)}
    rows = structure.similar_passages(m)
    assert rows and rows[0]["first"] == [0, 240] and rows[0]["second"] == [240, 480]
    assert rows[0]["distance"] < rows[0]["shift_median"]
    assert not structure.similar_passages({**m, "structure": structure.measure(_tones([440], 17), 8000, 30, 510)})
    assert not structure.similar_passages(detailed())


def test_real_worker_envelope_guards_mode_changes_before_reuse():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "examples/story/mondo_rebind.py"
    spec = importlib.util.spec_from_file_location("_rebind_test", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    r: dict = dict(
        kind="video",
        title="test",
        song="song.wav",
        direction="",
        seed=0,
        render_seed=0,
        backend="local_h3",
        aspect="16:9",
        beats_per_bar=4,
        bars_per_phrase=8,
        analysis_driver="mix",
        vocab_selection="legacy",
        style_id="daylight",
        storyboard=dict(enabled=True, mode="narrative", panels=[dict(direction="one"), dict(direction="two")]),
    )
    assert module.eligible(r)
    for bad in (
        dict(strict_director_mode=True),
        dict(direction="global"),
        dict(seed=1),
        dict(vocab_selection="contextual"),
        dict(actors=[]),
    ):
        assert not module.eligible({**r, **bad})
    for count in (1, 2, 5, 24):
        q = deepcopy(r)
        q["storyboard"]["panels"] = [dict(direction=str(i)) for i in range(count)]
        delta = module.direction_delta(r, q)
        assert module.apply_delta(r, delta) == q
        delta["target"] = "b" * 64
        with pytest.raises(PipelineError):
            module.apply_delta(r, delta)
    q["storyboard"]["panels"].append(dict(direction="extra"))
    assert not module.eligible(q)
