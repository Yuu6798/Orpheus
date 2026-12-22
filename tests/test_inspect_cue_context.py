"""演出と重なる出来事の別欄・dance_spec と cues の併用・時刻の不均一な動画の検品。合成素材だけの確認。"""
import json
import subprocess

import numpy as np
import pytest

pytest.importorskip("cv2")

from PIL import Image

from mv_pipeline import media
from mv_pipeline.inspection import cues, demo, run


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    folder = tmp_path_factory.mktemp("cue_context")
    demo.create(folder)
    Image.fromarray(np.full((384, 216, 3), (30, 20, 50), np.uint8)).save(folder / "stage.png")
    return folder


def _signal(check, frames, value=0.2, kind="pair"):
    return {"check": check, "category": "continuity", "label": check, "kind": kind, "frames": frames, "peak": frames[0], "value": value,
            "threshold": 0.05, "detail": "", "region": None}


def test_concerns_name_what_a_cue_does_not_explain():
    loaded = cues.load({"cuts": [1.0, 2.0, 3.0, 4.0, 5.0], "beats": {"period": 0.5, "k0_time": 0.04}}, ".")
    events = [{"clip": "a", "signals": [_signal("jump", [30 * k, 30 * k + 1], 0.9 if k == 5 else 0.1, "step")]} for k in range(1, 6)]
    events += [{"clip": "a", "signals": [_signal("glitch", [30, 32])]}, {"clip": "a", "signals": [_signal("flicker", [46, 47], kind="step")]},
               {"clip": "a", "signals": [_signal("jump", [30, 31], kind="step"), _signal("fragment", [30, 32])]},
               {"clip": "a", "signals": [_signal("fragment", [200, 202])]}]
    for event in events:
        event["cues"], event["cue_context"] = cues.match(event, loaded, 30.0), cues.context(event, loaded, 30.0)
    cues.add_concerns(events, {"a": 30.0})
    notes = ["。".join(e["cue_context"].get("concerns", [])) for e in events]
    assert notes[0] == "" and "9.0 倍" in notes[4]                                # ふつうのカット / 同じ種類の中で飛び抜けて強い
    assert "元の絵へ戻る" in notes[5] and "拍だけ" in notes[6] and "説明できない信号もある: fragment" in notes[7]
    assert "concerns" not in events[8]["cue_context"]                             # 演出と重ならないものは別欄に入れない


def test_the_report_lists_events_at_cues_apart_with_what_is_still_odd(root, tmp_path):
    config = json.loads((root / "inspect.json").read_text(encoding="utf-8"))
    config["clips"][0]["path"], config["reference"] = str(root / "clip.mp4"), []
    config["cues"] = {"cuts": [30 / 24], "beats": {"period": 50 / 24, "k0_time": 0.0}}
    result, out = run.run(_write(tmp_path / "c.json", config), tmp_path / "out")
    glitch = next(e for e in result["events"] if e["frames"] == [30, 31])
    assert glitch["cue_context"]["status"] == "expected" and any("元の絵へ戻る" in c for c in glitch["cue_context"]["concerns"])
    assert result["summary"]["cue_concerns"] == 1
    text = (out / "inspect_report.md").read_text(encoding="utf-8")
    section = text.split("## 演出と重なる出来事（別欄）")[1].split("\n## ")[0]
    assert glitch["id"] in section and "元の絵へ戻る" in section
    assert glitch["id"] not in text.split("## 先に見る出来事")[1].split("## 演出と重なる")[0]
    assert "別欄" in run.brief(result, out)


def test_cues_with_a_dance_spec_are_noted_at_output_time_but_explain_nothing(root, tmp_path):
    spec = {"schema_version": "dance-shot/0.2", "output": {"width": 216, "height": 384, "fps": 24}, "duration_s": 3.0,
            "stage": {"path": "stage.png"}, "performer": {"clips": [{"path": "clip.mp4", "start": 0.0, "end": 3.0, "source_start": 1.0}],
                                                          "key": {"color": [0, 255, 0]}}}
    _write(root / "spec.json", spec)
    # 素材のコマ 30 の乱れは、出力ではコマ 6（0.25 秒）に出る。素材の時刻 1.25 秒のカットとは重ならない
    for name, cuts, matched in (("output", [0.25], 1), ("source", [1.25], 0)):
        config = {"schema_version": "inspect/0.1", "dance_spec": str(root / "spec.json"), "checks": ["continuity"], "cues": {"cuts": cuts}}
        result, out = run.run(_write(tmp_path / f"{name}.json", config), tmp_path / name)
        glitch = next(e for e in result["events"] if e["frames"] == [30, 31])
        assert len(glitch["cues"]) == matched and glitch["cue_context"]["status"] == "unexplained"
        if matched:
            assert glitch["cues"][0]["basis"] == "output_time" and glitch["cues"][0]["pointer"] == "/performer/clips/0"
            assert "出力の /performer/clips/0 で カット 0.25 秒" in (out / "inspect_report.md").read_text(encoding="utf-8")
        assert any("出力の秒" in note for note in result["notes"])


def test_seconds_and_cues_follow_the_real_clock_of_an_uneven_video(root, tmp_path):
    """前半は 24 fps、コマ 24 からは 12 fps の動画では、コマ 30 の乱れは 1.25 秒でなく 1.5 秒に出る。"""
    path = tmp_path / "uneven.mp4"
    subprocess.run([media.ffmpeg(), "-v", "error", "-i", str(root / "clip.mp4"), "-vf", "setpts='if(lt(N,24),N,24+(N-24)*2)/24/TB'",
                    "-fps_mode", "passthrough", "-enc_time_base", "1:24000", "-qp", "8", str(path)], check=True)
    config = {"schema_version": "inspect/0.1", "clips": [{"id": "v", "path": "uneven.mp4"}], "checks": ["continuity"], "cues": {"cuts": [1.5]}}
    result, out = run.run(_write(tmp_path / "v.json", config), tmp_path / "out")
    glitch = next(e for e in result["events"] if e["frames"] == [30, 31])
    assert glitch["t"][0] == pytest.approx(1.5, abs=2e-3) and glitch["target"]["source_t"][0] == glitch["t"][0]
    assert [c["kind"] for c in glitch["cues"]] == ["cut"]
    clip = result["clips"][0]
    assert clip["frames_total"] == 96 and clip["variable_rate"]["average_fps"] == pytest.approx(clip["fps"], abs=1e-3) and 12 < clip["fps"] < 24
    assert any("不均一" in note for note in clip["notes"])
    row = (out / "metrics" / "v.csv").read_text(encoding="utf-8").splitlines()[31].split(",")
    assert row[0] == "30" and float(row[1]) == pytest.approx(1.5, abs=2e-3)
