"""JSON Schema が、実際の検証器と同じものを断り、通るものを通すこと。"""
import copy

import jsonschema
import pytest
from test_story import build, ledger, patch  # noqa: F401
from test_workflow_fx import production, productions  # noqa: F401

from mv_pipeline import workflow, workflow_chain, workflow_fx
from mv_pipeline.io import PipelineError, atomic_json, read_json
from mv_pipeline.story import audit, boards
from mv_pipeline.story.common import seal
from orpheus_catalog import formats

DROP = object()


def validator(name):
    return jsonschema.Draft202012Validator(formats.schema(name)["schema"])


def change(data, path, value):
    data = copy.deepcopy(data)
    *parents, last = path
    at = data
    for key in parents:
        at = at[key]
    if value is DROP:
        del at[last]
    else:
        at[last] = value
    return data


# --- 絵コンテ ---

SHOT = ("shots", 0)
BROKEN_BOARDS = [
    (("schema",), DROP), (("schema",), "story-board/0.2"), (("world",), DROP), (("music",), DROP), (("music", "fps"), DROP),
    (("brief",), []), (("panels",), []), (("panels", 0, "id"), "a b"), (("panels", 0, "start"), -1), (("panels", 0, "end"), 1.5),
    (("shots",), []), ((*SHOT, "id"), ""), ((*SHOT, "start"), "0"), ((*SHOT, "end"), DROP), ((*SHOT, "panel"), 3),
    ((*SHOT, "panel_digest"), "x"), ((*SHOT, "start_sample"), DROP), ((*SHOT, "ranges"), DROP), ((*SHOT, "anchors"), "a"),
    ((*SHOT, "asset"), None), ((*SHOT, "asset"), 5), ((*SHOT, "move"), "spin"), ((*SHOT, "fx"), "blur"), ((*SHOT, "status"), "done"),
    ((*SHOT, "status"), "unselected"), ((*SHOT, "status"), "accepted"),
]


def test_real_boards_match_the_schema(ledger, tmp_path):  # noqa: F811
    board = build(ledger, tmp_path / "p")
    check = validator("story-board")
    check.validate(board)
    renamed = seal({"schema_version": board["schema"], **{k: v for k, v in board.items() if k not in ("schema", "digest")}})
    check.validate(renamed)
    assert not audit.check(ledger, renamed)["errors"]
    edits = [{"id": shot["id"], "take": "T", "status": "accepted"} for shot in board["shots"]]
    patch(ledger, board, tmp_path / "locked", *edits)
    check.validate(boards.read_board(tmp_path / "locked"))
    first = board["shots"][0]["id"]
    patch(ledger, board, tmp_path / "empty", {"id": first, "asset": None, "status": "unselected"})
    check.validate(boards.read_board(tmp_path / "empty"))


@pytest.mark.parametrize("path, value", BROKEN_BOARDS)
def test_what_the_board_schema_refuses_the_checker_refuses(ledger, tmp_path, path, value):  # noqa: F811
    board = change(build(ledger, tmp_path / "p"), path, value)
    board = seal({key: item for key, item in board.items() if key != "digest"})          # 指紋の食い違いだけで落ちないようにする
    assert not validator("story-board").is_valid(board)
    try:
        errors = audit.check(ledger, board)["errors"]
    except (PipelineError, KeyError, TypeError, AttributeError):
        return
    assert errors


# --- 制作計画 ---

PLAN = {"schema_version": workflow.SCHEMA, "purpose": "lyric-mv", "target": "work", "lyrics": True}
PLANS = [({}, True), ({"omissions": {"beats": "手で置く"}}, True), ({"inspection": "required"}, True), ({"inspection": None}, True),
         ({"purpose": "dance-edit", "lyrics": None}, True), ({"purpose": "fx-timeline", "lyrics": False, "fx_evidence": "e.json"}, True),
         ({"purpose": "story", "lyrics": False, "chain": "c.json", "prepare_state": "prepare-state.json"}, True), ({"x_note": 1}, True),
         ({"schema_version": "orpheus-workflow/9"}, False), ({"purpose": "movie"}, False), ({"target": " "}, False), ({"target": 3}, False),
         ({"lyrics": "yes"}, False), ({"lyrics": False}, False), ({"lyrics": DROP}, False), ({"inspection": "maybe"}, False),
         ({"fx_evidence": ""}, False), ({"chain": 1}, False), ({"prepare_state": "other.json"}, False), ({"omissions": []}, False),
         ({"omissions": {"audio": "無音"}}, False), ({"purpose": "story", "lyrics": False, "omissions": {"audio": "無音"}}, True),
         ({"omissions": {"render": "急ぐ"}}, False), ({"omissions": {"beats": " "}}, False)]


@pytest.mark.parametrize("changes, valid", PLANS)
def test_the_plan_schema_agrees_with_the_loader(tmp_path, changes, valid):
    plan = {key: value for key, value in {**PLAN, **changes}.items() if value is not DROP}
    atomic_json(tmp_path / "plan.json", plan)
    assert validator("orpheus-workflow").is_valid(plan) is valid
    if valid:
        workflow._load(tmp_path / "plan.json")
        return
    with pytest.raises(PipelineError):
        workflow._load(tmp_path / "plan.json")


def test_purposes_and_modes_in_the_plan_schema_follow_the_code():
    rules = formats.schema("orpheus-workflow")["schema"]["properties"]
    assert set(rules["purpose"]["enum"]) == set(workflow.PURPOSES) >= set(workflow_chain.PURPOSES)
    assert set(rules["omissions"]["propertyNames"]["enum"]) == workflow.CHAIN_OMITTABLE
    plain = formats.schema("orpheus-workflow")["schema"]["allOf"][0]
    assert set(plain["if"]["properties"]["purpose"]["enum"]) == set(workflow.PURPOSES) - set(workflow_chain.PURPOSES)
    assert set(plain["then"]["properties"]["omissions"]["propertyNames"]["enum"]) == workflow.OMITTABLE
    assert set(rules["inspection"]["enum"]) == {None, *workflow.INSPECTION_MODES}


# --- fx-timeline の工程記録 ---

@pytest.mark.parametrize("changes", [
    {}, {"schema_version": "x/1"}, {"audio": DROP}, {"audio": 1}, {"timeline_run": DROP}, {"timeline_run": 2}, {"deliver": DROP}, {"deliver": " "},
    {"audio_start_s": "0"}, {"audio_start_s": -1}, {"gate_config": 3}, {"record_base": 5}, {"face_inputs": []}])
def test_the_evidence_schema_agrees_with_the_check(production, changes):  # noqa: F811
    path = production / "fx-evidence.json"
    evidence = {key: value for key, value in {**read_json(path), **changes}.items() if value is not DROP}
    assert evidence["schema_version"] == workflow_fx.SCHEMA or "schema_version" in changes
    atomic_json(path, evidence)
    assert validator("orpheus-fx-evidence").is_valid(evidence) is (not changes)
    try:
        overall = workflow.check(production / "workflow.json")["overall"]
    except PipelineError as error:
        overall = str(error)
    assert (overall == "complete") is (not changes)


