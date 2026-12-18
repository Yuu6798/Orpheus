"""An instruction may be documented without asserting that a hidden trait is visible."""

from copy import deepcopy

import pytest
from test_story import ledger as ledger
from test_story import scene, timing

from mv_pipeline.io import PipelineError, atomic_json, sha256
from mv_pipeline.story import boards, depictions, world


def _record(ledger, tmp_path, approved=False):
    w = deepcopy(ledger.world())
    assets = {a["id"]: a for a in w["assets"]}
    for key, asset in assets.items():
        asset["path"] = key + (".png" if asset["kind"] == "image" else "")
    for key in ("past", "crop"):
        target = assets[key]
        target.pop("features", None)
        record = tmp_path / (key + ".json")
        prompt = "Lamp is off." if key == "past" else "Change only the background."
        atomic_json(record, dict(id=key, prompt=prompt, refs=["~past"] if key == "crop" else []))
        ref = dict(
            id="guide-" + key,
            source="layout notes",
            path=record.name,
            sha256=sha256(record),
            verified=True,
            kind="reference",
            eras=["past"],
            subjects=["m"],
        )
        w["assets"].append(ref)
        claim = dict(
            subject="m",
            era="past",
            field="lit",
            value=False,
            image_sha256=target["sha256"],
            record=ref["id"],
            record_sha256=ref["sha256"],
            quote=prompt,
            visibility="partial",
            observation="consistent",
            reviewer="reviewer",
            note="Only the rim is visible.",
        )
        if key == "crop":
            other = assets["past"]
            claim["parent"] = dict(
                id="past", image_sha256=other["sha256"], claim_sha256=depictions.claim_hash(other["depictions"][0])
            )
        if approved:
            claim["approval"] = dict(
                by="director", note="reviewed for this scene", claim_sha256=depictions.claim_hash(claim)
            )
        target["depictions"] = [claim]
    return w, claim


def _admit(ledger, tmp_path, w):
    proposal = tmp_path / "new.json"
    atomic_json(proposal, w)
    result = world.propose(ledger.root, proposal, "check")
    world.decide(ledger.root, result["event"], "accept", "test")
    return world.Ledger(ledger.root)


@pytest.mark.parametrize("approved", [False, True])
def test_review_does_not_invent_hidden_anatomy(ledger, tmp_path, approved):
    w, claim = _record(ledger, tmp_path, approved)
    active = _admit(ledger, tmp_path, w)
    d = scene()
    d["panels"][0]["assets"] = ["crop"]
    plan = boards.prepare(active, d, timing())
    report = boards.check(active, plan)
    assert not report["errors"] and bool(report["unknown"]) != approved
    evidence = [r for r in report["findings"] if r["code"] == "attribute_direction"]
    assert evidence and all(
        r["actual"] is None and r["specified"] is False and r["parent"] == "past" for r in evidence
    )
    assert all(r["claim_sha256"] == depictions.claim_hash(claim) for r in evidence)
    assert any(r["code"] == ("depiction_approved" if approved else "depiction_review") for r in report["findings"])
    if not approved:
        change = dict(base=plan["digest"], changes=[dict(id=plan["shots"][0]["id"], status="accepted", take="try")])
        boards.revise(active, plan, change, tmp_path / "out", "check")
        assert boards.read_board(tmp_path / "out" / "board.json")["change"]["deferred"]
    # A nested instruction counts as evidence, never as visible art.
    (active.root / "objects" / sha256(tmp_path / "past.json")).write_bytes(b"altered")
    assert any(
        row["code"] == "asset_digest" and row["asset"] == "guide-past"
        for row in boards.check(active, plan)["findings"]
    )


@pytest.mark.parametrize(
    "fault",
    [
        "review",
        "quote",
        "wrong_id",
        "parent_id",
        "value",
        "parent_sha",
        "self",
        "mixed",
        "hidden",
        "bad_approval",
        "overlap",
        "duplicate",
        "era",
        "observation",
    ],
)
def test_no_unbound_or_ambiguous_depiction_evidence(ledger, tmp_path, fault):
    w, claim = _record(ledger, tmp_path, fault == "review")
    assets = {a["id"]: a for a in w["assets"]}
    if fault == "quote":
        claim["quote"] = "fabricated"
    if fault == "review":
        claim["reviewer"] = "other"
    if fault in ("wrong_id", "parent_id"):
        record = tmp_path / "crop.json"
        atomic_json(
            record,
            dict(
                id="crop1" if fault == "wrong_id" else "crop",
                prompt=claim["quote"] + " Name past.",
                refs=["~past2"] if fault == "parent_id" else ["past"],
            ),
        )
        assets["guide-crop"]["sha256"] = claim["record_sha256"] = sha256(record)
    if fault == "parent_sha":
        claim["parent"]["claim_sha256"] = "1" * 64
    if fault == "self":
        claim["parent"]["id"] = "crop"
    if fault == "mixed":
        claim["record_sha256"] = assets["guide-past"]["sha256"]
    if fault == "hidden":
        claim["visibility"] = "hidden"
    if fault == "bad_approval":
        claim["approval"] = dict(by="a", note="x", claim_sha256="0" * 64)
    if fault == "overlap":
        assets["crop"]["features"] = {"m": {"lit": False}}
    if fault == "duplicate":
        assets["crop"]["depictions"].append(deepcopy(claim))
    if fault == "era":
        claim["era"] = "now"
    if fault == "value":
        claim["value"] = True
    if fault == "observation":
        assets["past"]["depictions"][0]["observation"] = "conflict"
    with pytest.raises(PipelineError):
        _admit(ledger, tmp_path, w)


def test_visible_contradiction_cannot_be_approved(ledger, tmp_path):
    w, claim = _record(ledger, tmp_path)
    claim["observation"] = "conflict"
    claim["approval"] = dict(by="r", note="x", claim_sha256=depictions.claim_hash(claim))
    with pytest.raises(PipelineError):
        world.validate_world(w)
    del claim["approval"]
    active = _admit(ledger, tmp_path, w)
    d = scene()
    d["panels"][0]["assets"] = ["crop"]
    p = boards.prepare(active, d, timing())
    assert any(
        r["code"] == "depiction_conflict" and r["status"] == "error" for r in boards.check(active, p)["findings"]
    )


def test_ambiguous_instruction_cannot_hide_an_opposing_prompt(ledger, tmp_path):
    w, claim = _record(ledger, tmp_path)
    record = tmp_path / "crop.json"
    record.write_text(
        '{"id":"crop","prompt":"Turn on","prompt":"Change only the background.","refs":["past"]}', encoding="utf8"
    )
    description = next(r for r in w["assets"] if r["id"] == "guide-crop")
    description["sha256"] = claim["record_sha256"] = sha256(record)
    with pytest.raises(PipelineError, match="同じキー"):
        _admit(ledger, tmp_path, w)
