"""Small, unrelated counterexamples for the optional suggestion pass."""

from copy import deepcopy

import pytest

from mv_pipeline.io import PipelineError
from mv_pipeline.story import continuity, intent, refine


def shot(i, asset="a", move="hold", **kw):
    return dict(
        id=f"s{i}",
        start=30 * i,
        end=30 * (i + 1),
        panel="p",
        status="proposed",
        asset=asset,
        move=move,
        ranges=[],
        anchors=[],
        **kw,
    )


def image(key, subjects=("t",), *, flag=None, verified=True):
    return {
        "sha256": key,
        "id": key,
        "features": {} if flag is None else {"t": {"wings": flag}},
        "verified": verified,
        "subjects": list(subjects),
    }


def directions(script, assets, *, second=False, hints=None, gate=None):
    people = {
        "t": {"id": "t", "name": "トキ", "kind": "character"},
        "n": {"id": "n", "name": "ナギ", "kind": "character"},
    }
    panel = {"id": "p", "intent": script, "subjects": ["t", "n"], "assets": list(assets)}
    lines = [{"id": "x", "text": "白い夜", "start_s": 1, "end_s": 2}]
    if second:
        lines.append({"id": "y", "text": "白い夜さえ", "start_s": 2, "end_s": 3})
    data = {"lyrics": lines, "panels": [panel]}
    hints = hints or {}
    links = intent.evidence(data, {"fps": 30, "frames": 90}, hints)
    return list(
        intent.requests(
            panel,
            {"start": 0, "end": 90},
            people,
            hints.get("labels", {}),
            assets if gate is None else gate,
            links[0],
            90,
        )
    )


def test_role_order_and_evidence_required():
    art = {"a": image("a"), "b": image("b", ["n", "t"]), "c": image("c", ["n"])}
    intent_text = "「白い夜」で二人を同じ画面へ。"
    (request,) = directions(intent_text, art)
    assert request["assets"] == ["b"] and request["frame"] == 30
    assert "defer" in directions(intent_text, art, gate={"a": art["a"]})[0]
    assert "defer" in directions(intent_text, {**art, "other": image("d", ["t", "n"])})[0]
    assert "defer" in directions(intent_text, art, second=True)[0]
    link = {"panel": "p", "quote": "白い夜", "line": "y"}
    (chosen,) = directions(intent_text, art, second=True, hints={"links": [link]})
    assert chosen["hint"] and chosen["frame"] == 60
    with pytest.raises(PipelineError):
        directions(intent_text, art, second=True, hints={"links": [{**link, "line": "z"}]})
    with pytest.raises(PipelineError):
        directions(intent_text, art, hints={"labels": {"z": ["森"]}})


@pytest.mark.parametrize(
    "clause",
    [
        "で足を止める",
        "で静止しない",
        "でカメラを止める？",
        "で固定するなら",
        "のあとに寄る",
        "で二人を映さない",
        "で寄る、または引く",
        "で音が止まる",
    ],
)
def test_no_guesses_for_negation_ambiguity_and_actor_movement(clause):
    assert "defer" in directions("「白い夜」" + clause, {"a": image("a")})[0]


def test_unique_tag_and_reveal_refuse_unproved_or_reverse_order():
    assets = {"a": image("a", flag=False), "b": image("b", flag=True)}
    cue = "「白い夜」で翼を見せる"
    assert directions(cue, assets)[0]["assets"] == ["a", "b"]
    assert "defer" in directions(cue, dict(reversed(list(assets.items()))))[0]
    labels = {"a": ["草原"]}
    tag = directions("「白い夜」で草原に寄る", assets, hints={"labels": labels})[0]
    assert tag["assets"] == ["a"] and tag["move"] == "push_in"
    assert "defer" in directions("「白い夜」で草原に寄る", assets, hints={"labels": labels}, gate={})[0]
    assert "defer" in directions("「白い夜」で草原を映す", assets, hints={"labels": {**labels, "b": ["草原"]}})[0]
    assert directions("「白い夜」の語尾で動きを止める", assets)[0]["frame"] == 59


def test_no_guess_on_interior_word_or_unrelated_feature_compound():
    art = {"a": image("a", flag=False), "b": image("b", flag=True)}
    assert "defer" in directions("「い夜」で翼を見せる", art)[0]
    assert "defer" in directions("「白い」の語尾で止める", art)[0]
    assert "defer" in directions("「白い夜」で両翼を見せる", art)[0]


def test_locked_boundaries_and_conflicting_requests():
    art = {"a": image("a"), "b": image("b")}
    panel = {"id": "p", "intent": "場面", "assets": ["a", "b"]}
    rows = [shot(i) for i in range(3)]
    before = deepcopy(rows)
    first = {"frame": 30, "assets": ["b"], "move": "push_in"}
    second = {"frame": 33, "assets": [], "move": "hold"}
    refine._scene(panel, rows, art, art, [first, second], (0, 90), False)
    assert rows == before and "defer" in first and "defer" in second
    for key, value in [
        ("status", "accepted"),
        ("anchors", ["a"]),
        ("ranges", ["b"]),
        ("take", "r"),
        ("note", "確認"),
        ("direction_basis", "manual"),
        ("camera_reason", "manual"),
        ("effect_reason", "manual"),
    ]:
        row = shot(1)
        row[key] = value
        assert continuity.protected(row, (0, 90))
    assert continuity.protected(shot(1), (31, 60))
    req = {"assets": ["a", "b"], "frame": 31}
    assert "defer" in refine._target(req, rows, (0, 90), None)[1]


def test_equal_hash_different_ids_and_avoid_repetitive_zoom():
    assets = {"a": image("one"), "b": image("one")}
    for n in (2, 3, 6):
        rows = [shot(i, "a" if i % 2 else "b") for i in range(n)]
        assert continuity.counts(rows, assets)["static"] == n - 1
        continuity.join(rows, assets, lambda s: True, 30)
        assert continuity.counts(rows, assets) == {"repeats": n - 1, "static": max(n - 3, 0), "zoom_jumps": 0}
        assert sum(r["move"] != "hold" for r in rows) <= 2
        prior = deepcopy(rows)
        continuity.join(rows, assets, lambda s: True, 30)
        assert prior == rows
    rows = [shot(0), shot(1)]
    continuity.join(rows, assets, lambda s: False, 30)
    continuity.join(rows, assets, lambda s: True, 60)
    assert rows == [shot(0), shot(1)]
    continuity.join(rows, assets, lambda s: s["id"] == "s1", 30)
    assert [r["move"] for r in rows] == ["hold", "push_in"]


@pytest.mark.parametrize("b", [image("b", flag=True), image("b", verified=False), image("b", ["n"])])
def test_alternates_must_match_cast_and_state(b):
    rows = [shot(0), shot(1)]
    assets = {"a": image("a"), "b": b}
    assert continuity.align(rows, list(assets), assets, {}, lambda *_: True, continuity=True) == ["a", "a"]


@pytest.mark.parametrize(
    "clause",
    [
        "二人を別々に映す",
        "二人を交互に映す",
        "二人が一人ずつ同じ画面に現れる",
        "二人を別の画面で見せる",
        "二人を映すか迷う",
        "二人を映すとしたら",
        "二人を映すな",
        "引くな",
        "寄るなよ",
        "カメラを引くかも",
        "トキが立ち止まる",
        "トキが近寄る",
        "トキが寄り道をする",
        "二人が寄り添う",
        "最寄りの駅へ",
        "ナギが弓を引く",
        "ナギがトキに寄る",
        "画面に線を引く",
        "ナギに寄ってから引く",
        "二人を見せてから静止し、さらに寄る",
        "遠景へ引くか二人を映す",
        "カメラを固定するのは禁止",
    ],
)
def test_no_camera_from_actor_motion_or_ambiguous_montage(clause):
    art = {"a": image("a"), "b": image("b", ["t", "n"]), "c": image("c", ["n"])}
    (request,) = directions("「白い夜」で" + clause, art)
    assert "defer" in request and "assets" not in request


def test_label_never_overrides_the_named_subject_or_only_looks_at_available_images():
    art = {"a": image("a"), "b": image("b", ["n", "t"]), "c": image("c", ["n"])}
    hints = {"labels": {"a": ["草原"]}}
    for phrase in ("草原に二人を一緒に映す", "ナギを草原に映す", "草原で翼を見せる"):
        (request,) = directions("「白い夜」で" + phrase, art, hints=hints)
        assert "defer" in request
    (missing,) = directions("「白い夜」で草原のナギを映す", art, hints=hints, gate={"c": art["c"]})
    assert "defer" in missing
    (positive,) = directions("「白い夜」で草原のトキを映す", art, hints=hints)
    assert positive["assets"] == ["a"]
    (not_first,) = directions("冒頭で二人を一緒に映す。", art)
    assert "defer" in not_first
    (not_last,) = directions("最後に草原を見せる。", art, hints=hints)
    assert "defer" in not_last


def test_labels_cannot_skip_a_feature_change_or_invent_a_second_attribute():
    art = {"a": image("a", flag=False), "b": image("b", flag=True)}
    cue = "「白い夜」で草原のトキの翼を見せる"
    (no,) = directions(cue, art, hints={"labels": {"a": ["草原"]}})
    assert "defer" in no
    (yes,) = directions(cue, art, hints={"labels": {"b": ["草原"]}})
    assert yes["assets"] == ["a", "b"]
    (two,) = directions("「白い夜」で翼と仮面を見せる", art, hints={"labels": {"b": ["仮面"]}})
    assert "defer" in two
    (wrong_person,) = directions("「白い夜」でナギの翼を見せる", art)
    assert "defer" in wrong_person


@pytest.mark.parametrize(
    ("clause", "expected"),
    [
        ("でカメラを動かさない", "hold"),
        ("で画面を固定する", "hold"),
        ("でカメラを引く", "pull_out"),
        ("でカメラがゆっくり寄る", "push_in"),
        ("でトキに寄る", "push_in"),
        ("で寄り、", "push_in"),
        ("でゆっくりズームアウト", "pull_out"),
        ("の最後で動きを止める", "hold"),
    ],
)
def test_clear_camera_language_still_produces_usable_instructions(clause, expected):
    (request,) = directions("「白い夜」" + clause, {"a": image("a")})
    assert request.get("move") == expected


def test_lyric_limits_are_not_song_limits_or_a_direction_for_the_entire_scene():
    art = {"a": image("a"), "b": image("b")}
    for phrase, frame in (("の冒頭で", 30), ("の最後で", 59)):
        script = "「白い夜」" + phrase + "カメラを動かさない。"
        (req,) = directions(script, art)
        assert req["frame"] == frame and req["move"] == "hold" and req["assets"] == []
        panel = {"id": "p", "intent": script, "assets": ["a", "b"]}
        rows = [shot(i, move="push_in") for i in range(3)]
        refine._scene(panel, rows, art, art, [req], (0, 90), False)
        assert [s["move"] for s in rows] == ["push_in", "hold", "push_in"]
    assert not intent.fixed_camera("「カメラは静止」で寄る。")
    assert intent.fixed_camera("「白い夜」で二人を映す。画面は固定。")


def test_scene_description_and_direction_use_different_evidence():
    art = {"a": image("a"), "b": image("b")}
    descriptive = "鳥が最後に飛び立つ。最後は全景へ戻らない。"
    imperative = "最後の音が途切れるまでカメラを寄りにする。"
    for script in (descriptive + imperative, imperative + descriptive):
        (req,) = directions(script, art)
        assert req["assets"] == ["b"] and req["frame"] == 89 and req["move"] == "push_in"
    (final,) = directions("最後にゆっくり引く。", art)
    assert final["move"] == "pull_out" and final["frame"] == 89
    for suffix in (
        "最後は引く。",
        "最後は寄らない。",
        "最後は寄るな。",
        "最後は静止。",
        "終幕でトキを映さない。",
    ):
        for script in (imperative + suffix, suffix + imperative):
            (req,) = directions(script, art)
            assert "defer" in req and "assets" not in req
