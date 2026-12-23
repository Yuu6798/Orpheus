"""盲検の一式。作り手が配るフォルダーから分からず、入れ替えを戻して正しく数えること。"""
import importlib.util
import json
from pathlib import Path

import jsonschema
import pytest

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location("blind_review", ROOT / "tools/blind_review.py")
assert SPEC is not None and SPEC.loader is not None
blind = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(blind)
SCHEMA = json.loads((ROOT / "tools/blind_review.schema.json").read_text(encoding="utf-8"))


@pytest.fixture
def review(tmp_path):
    pairs = []
    for index in range(5):
        for side in ("with", "without"):
            (tmp_path / f"{side}-{index}.png").write_bytes(f"{side} {index}".encode())
        pairs.append({"id": f"cut-{index}", "with": f"with-{index}.png", "without": f"without-{index}.png"})
    path = tmp_path / "review.json"
    path.write_text(json.dumps({"schema_version": blind.REVIEW, "title": "<b>", "question": "どちらが見やすいか", "pairs": pairs,
                                "questions": [{"id": "read", "text": "字が読みやすいのは"}, {"id": "motion", "text": "動きが自然なのは"}]}), encoding="utf-8")
    return path


def fill(kit, out, reviewer, choose):
    """choose(組の番号, 問い) が選んだ中身（with / without / same / unclear）を、鍵を見て左右に直した回答。"""
    key = json.loads((kit / "key.json").read_text(encoding="utf-8"))
    sides = {pair["number"]: {origin: side for side, origin in pair["sides"].items()} for pair in key["pairs"]}
    data = json.loads((kit / "out/answers.json").read_text(encoding="utf-8"))
    data["reviewer"] = reviewer
    for row in data["answers"]:
        picked = choose(row["pair"], row["question"])
        row["choice"] = sides[row["pair"]].get(picked, picked)
    out.write_text(json.dumps(data), encoding="utf-8")
    return out


def test_the_kit_does_not_tell_who_made_which(review, tmp_path):
    before = {path.name: path.read_bytes() for path in tmp_path.glob("*.png")}
    result = blind.make(review, tmp_path / "out", tmp_path / "key.json", seed=3)
    names = sorted(path.name for path in (tmp_path / "out").iterdir())
    assert names == sorted([*(f"{n:03d}-{side}.png" for n in range(1, 6) for side in "AB"), "answers.json", "review.html"])
    text = "".join((tmp_path / "out" / name).read_text(encoding="utf-8") for name in ("answers.json", "review.html"))
    assert "with-" not in text and "cut-" not in text and str(tmp_path) not in text and "<b>" not in text and "&lt;b&gt;" in text
    assert result["pairs"] == 5 and before == {path.name: path.read_bytes() for path in tmp_path.glob("*.png")}
    key = json.loads((tmp_path / "key.json").read_text(encoding="utf-8"))
    left = [pair["sides"]["A"] for pair in key["pairs"]]
    assert sorted((left.count("with"), left.count("without"))) == [2, 3] and [pair["id"] for pair in key["pairs"]] != [f"cut-{i}" for i in range(5)]
    for pair in key["pairs"]:
        for side, origin in pair["sides"].items():
            assert (tmp_path / "out" / f"{pair['number']}-{side}.png").read_bytes() == before[f"{origin}-{pair['id'][-1]}.png"]


def test_either_treatment_can_come_first(review, tmp_path):
    """1 組だけ・奇数の組でも、どちらが A に多く来るかを決め打ちにしない。"""
    data = json.loads(review.read_text(encoding="utf-8"))
    for count in (1, 5):
        review.write_text(json.dumps({**data, "pairs": data["pairs"][:count]}), encoding="utf-8")
        seen = set()
        for seed in range(20):
            blind.make(review, tmp_path / f"o{count}-{seed}", tmp_path / f"k{count}-{seed}.json", seed=seed)
            pairs = json.loads((tmp_path / f"k{count}-{seed}.json").read_text(encoding="utf-8"))["pairs"]
            seen.add([pair["sides"]["A"] for pair in pairs].count("with"))
        assert seen == {count // 2, count // 2 + 1}


def test_votes_are_counted_by_origin_not_by_side(review, tmp_path):
    blind.make(review, tmp_path / "out", tmp_path / "key.json", seed=3)
    one = fill(tmp_path, tmp_path / "1.json", "一", lambda pair, question: "with" if question == "read" else "same")
    two = fill(tmp_path, tmp_path / "2.json", "二", lambda pair, question: "without" if pair == "001" else "with" if question == "read" else "unclear")
    result = blind.score(tmp_path / "key.json", [one, two])
    read, motion = result["results"]
    assert (read["with"], read["without"], read["decided"], read["pairs_agreed"]) == (9, 1, 10, 4)
    assert read["with_share_ci95"] == [0.596, 0.982]
    assert (motion["same"], motion["unclear"], motion["without"], motion["pairs_agreed"]) == (5, 4, 1, 0)
    assert result["placement"]["votes_decided"] == 11 and "winner" not in json.dumps(result)


def test_wrong_or_unfinished_answers_are_refused(review, tmp_path):
    blind.make(review, tmp_path / "out", tmp_path / "key.json", seed=3)
    good = fill(tmp_path, tmp_path / "1.json", "一", lambda pair, question: "with")
    data = json.loads(good.read_text(encoding="utf-8"))
    for change, reason in (({"reviewer": " "}, "reviewer"), ({"key_sha256": "0" * 64}, "別の一式"), ({"answers": data["answers"][1:]}, "一覧が一式と違います"),
                           ({"answers": [{**data["answers"][0], "choice": None}, *data["answers"][1:]]}, "未回答")):
        (tmp_path / "bad.json").write_text(json.dumps({**data, **change}), encoding="utf-8")
        with pytest.raises(blind.ReviewError, match=reason):
            blind.score(tmp_path / "key.json", [tmp_path / "bad.json"])
    with pytest.raises(blind.ReviewError, match="ほかの回答と同じ"):
        blind.score(tmp_path / "key.json", [good, good])
    key = json.loads((tmp_path / "key.json").read_text(encoding="utf-8"))
    first = key["pairs"][0]["sides"]
    first["A"], first["B"] = first["B"], first["A"]
    (tmp_path / "key.json").write_text(json.dumps(key), encoding="utf-8")
    with pytest.raises(blind.ReviewError, match="作ったときのものと違います"):
        blind.score(tmp_path / "key.json", [good])


@pytest.mark.parametrize("change, by_schema", [
    ({"question": " "}, True), ({"questions": []}, True), ({"pairs": [{"id": "x", "with": "with-0.png"}]}, True), ({"schema_version": "x/1"}, True),
    ({"winner": "with"}, True), ({"pairs": [{"id": "x", "with": "with-0.png", "without": "none.png"}]}, False),
    ({"pairs": [{"id": "x", "with": "with-0.png", "without": "with-0.png"}]}, False),
    ({"pairs": [{"id": "x", "with": "with-0.png", "without": "note.jpg"}]}, False)])
def test_bad_reviews_leave_nothing_behind(review, tmp_path, capsys, change, by_schema):
    (tmp_path / "note.jpg").write_bytes(b"jpg")
    data = {**json.loads(review.read_text(encoding="utf-8")), **change}
    review.write_text(json.dumps(data), encoding="utf-8")
    assert jsonschema.Draft202012Validator(SCHEMA).is_valid(data) is not by_schema
    assert blind.main(["make", str(review), "--out", str(tmp_path / "out"), "--key", str(tmp_path / "key.json")]) == 1
    assert "error:" in capsys.readouterr().err and not (tmp_path / "out").exists() and not (tmp_path / "key.json").exists()


def test_the_key_never_goes_into_the_folder_to_hand_out(review, tmp_path):
    with pytest.raises(blind.ReviewError, match="外に置いて"):
        blind.make(review, tmp_path / "out", tmp_path / "out/key.json")
    blind.make(review, tmp_path / "out", tmp_path / "key.json")
    with pytest.raises(blind.ReviewError, match="空のフォルダー"):
        blind.make(review, tmp_path / "out", tmp_path / "key-2.json")
