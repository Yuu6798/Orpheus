"""mv inspect repair: 計画を見てから、部分だけ直した写しを作る。元は変えない。"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from fx_synth import run_cli  # noqa: E402
from PIL import Image  # noqa: E402

from mv_pipeline import encode  # noqa: E402
from mv_pipeline.fx import probe  # noqa: E402
from mv_pipeline.inspection import demo, repair, repair_frames, run, video  # noqa: E402
from mv_pipeline.io import PipelineError, atomic_json, read_json, sha256  # noqa: E402

STANDIN = Path(__file__).parents[1] / "scripts" / "repair_standin.py"


@pytest.fixture(scope="module")
def inspected(tmp_path_factory):
    root = tmp_path_factory.mktemp("repair")
    demo.create(root)
    run.run(root / "inspect.json")
    return root


@pytest.fixture
def work(inspected, tmp_path):
    """検品済みのフォルダーの写し（設定の場所だけ書き直す）。"""
    root = tmp_path / "work"
    shutil.copytree(inspected, root)
    report = read_json(root / "inspect_report" / "inspect_report.json")
    report["config"] = str(root / "inspect.json")
    atomic_json(root / "inspect_report" / "inspect_report.json", report)
    return root


def _frames(path, indices):
    return video.grab(path, indices, video.describe(path))


def _adapter(tmp_path, *extra, sends=False):
    path = tmp_path / "program.json"
    path.write_text(json.dumps({"tool": "standin", "version": "1", "sends_data": sends, "argv": [
        str(Path(sys.executable)), str(STANDIN), "--request", "{request}", "--output", "{output}", *extra]}), encoding="utf-8")
    return path


def test_the_plan_is_only_shown_until_apply(work):
    before = {p: p.stat().st_mtime_ns for p in work.rglob("*")}
    code, summary, _ = run_cli("inspect", "repair", str(work / "inspect_report"))
    assert code == 0 and summary["status"] == "preview" and summary["changed"] == ["demo"] and summary["not_done"]
    assert {p: p.stat().st_mtime_ns for p in work.rglob("*")} == before                               # 1 つも書かない
    assert {s["method"] for s in summary["steps"]} == {"hold", "none"}                                # 長い異常は、選ぶまで直さない


def test_apply_replaces_only_the_planned_frames_and_keeps_the_source(work):
    source, config = work / "clip.mp4", work / "inspect.json"
    digests = sha256(source), sha256(config)
    code, summary, _ = run_cli("inspect", "repair", str(work / "inspect_report" / "fix_plan.json"), "--apply")
    assert code == 0 and (sha256(source), sha256(config)) == digests
    out = Path(summary["out"])
    record = summary["clips"]["demo"]
    assert record["frames"] == 96 and record["untouched_max_difference"] < 0.01 and record["sha256"] == sha256(out / "demo.mp4")
    held = next(s for s in summary["steps"] if s["frames"] == [[30, 31]])
    old, new = _frames(source, [29, 30, 31]), _frames(out / "demo.mp4", [30])
    kept = old[held["sides"]["30-31"][0]].astype(int)
    assert np.abs(new[30] - kept).mean() < 3 < np.abs(old[30] - kept).mean()
    again, _ = run.run(summary["config"]["path"], out / "check", previous_report=work / "inspect_report" / "inspect_report.json")
    assert set(held["events"]) <= set(again["comparison"]["no_longer_reported"])                      # 直した所は、検品し直すと出ない
    with pytest.raises(PipelineError, match="空のフォルダー"):
        repair.run(work / "inspect_report", apply=True)                                               # 前の結果も上書きしない
    second = repair.run(work / "inspect_report", work / "second", apply=True)
    assert Path(second["config"]["path"]).name == "inspect.repaired2.json"


def test_given_frames_and_an_external_program_fill_the_segment(work, tmp_path):
    plan = read_json(work / "inspect_report" / "fix_plan.json")
    long = next(s for s in plan["segments"] if "interpolate" in {a["kind"] for a in s["actions"]})
    a, b = long["source_frames"]
    folder = tmp_path / "fixed"
    folder.mkdir()
    for n in range(b - a):
        Image.new("RGB", (216, 384), (200, 30, 30)).save(folder / f"{n}.png")                         # 桁をそろえない連番
    done = repair.run(work / "inspect_report", work / "given", files=[f"{long['id']}={folder}"], only=[long["id"]], apply=True)
    new = _frames(Path(done["out"]) / "demo.mp4", [a - 1, a, b - 1, b])
    assert all(np.abs(new[f] - (200, 30, 30)).mean() < 4 for f in (a, b - 1)) and all(np.abs(new[f] - (200, 30, 30)).mean() > 20 for f in (a - 1, b))
    (folder / "0.png").unlink()
    with pytest.raises(PipelineError, match="枚"):
        repair.run(work / "inspect_report", work / "short", files=[f"{long['id']}={folder}"], apply=True)
    assert not (work / "short").exists() and not list(work.glob(".inspect-repair-*"))                 # 失敗したら何も残さない

    program = _adapter(tmp_path, "--ends")                                                            # 始点と終点も返す生成器
    done = repair.run(work / "inspect_report", work / "program", program=program, sets=[f"{long['id']}=program"], only=[long["id"]], apply=True)
    request = read_json(work / "program" / "program" / long["id"] / "request.json")
    assert request["frames"] == [a, b] and request["references"][0]["file"] == "reference/00.png" and len(request["source_frames"]) == b - a
    ends, middle = _frames(work / "clip.mp4", [a - 1, b]), _frames(Path(done["out"]) / "demo.mp4", [a])[a]
    share = 1 / (b - a + 1)
    assert np.abs(middle - (ends[a - 1] * (1 - share) + ends[b] * share)).mean() < 3
    with pytest.raises(PipelineError, match="--allow-send"):
        repair.run(work / "inspect_report", work / "sent", program=_adapter(tmp_path, sends=True), sets=[f"{long['id']}=program"], apply=True)


def test_bad_choices_and_a_changed_source_stop_before_writing(work):
    for options, message in (({"sets": ["R01=program"]}, "--program"), ({"sets": ["R01=file"]}, "--with"), ({"sets": ["R01=decimate"]}, "周期"),
                             ({"sets": ["R99=hold"]}, "計画に無い"), ({"sets": ["R01"]}, "区間=値"), ({"sets": ["R01=magic"]}, "どれか"),
                             ({"render": True}, "dance"), ({"only": ["R03"], "apply": True}, "手当てがありません")):
        with pytest.raises(PipelineError, match=message):
            repair.run(work / "inspect_report", work / "x", **options)
    with open(work / "clip.mp4", "ab") as stream:
        stream.write(b"\0" * 8)
    with pytest.raises(PipelineError, match="検品した時と違います"):
        repair.run(work / "inspect_report")


def _plan(root, frames, actions, fps, segments=None):
    """手で書いた、1 本のクリップの計画と報告。"""
    (root / "report").mkdir()
    atomic_json(root / "inspect.json", {"schema_version": "inspect/0.1", "clips": [{"path": "a.mp4"}]})
    clip = {"id": "a", "path": "a.mp4", "sha256": sha256(root / "a.mp4"), "kind": "video", "size": [64, 48], "fps": fps, "frames_total": frames}
    atomic_json(root / "report" / "inspect_report.json", {"config": str(root / "inspect.json"), "config_sha256": sha256(root / "inspect.json"), "clips": [clip],
                                                          "events": [], "run": {"inputs": [{"role": "clip", "id": "a", "path": "a.mp4", "sha256": clip["sha256"]}]}})
    atomic_json(root / "report" / "fix_plan.json", {"schema_version": "inspect-fix-plan/0.1", "segments": [
        {"id": "R01", "clip": "a", "source_frames": [0, frames], "event_frames": [0, frames], "events": [], "anchors": {"before": None, "after": None}, "actions": actions}]})
    return root / "report"


def _moving(n):
    image = np.full((48, 64, 3), 40, np.uint8)
    image[10:30, 2 + 3 * n:12 + 3 * n] = (220, 180, 60)
    return image


def test_decimate_drops_the_repeats_and_keeps_the_length_and_sound(tmp_path):
    import wave

    with wave.open(str(tmp_path / "a.wav"), "wb") as sound:
        sound.setparams((1, 2, 48000, 0, "NONE", ""))
        sound.writeframes((np.sin(np.arange(48000) / 20) * 9000).astype("<i2").tobytes())
    shown = [n - (n + 1) // 4 for n in range(20)]                                                            # 4 コマに 1 コマ、前と同じ絵
    encode.write_video(tmp_path / "a.mp4", (_moving(n) for n in shown), (64, 48), 20, 10, 20, {"path": tmp_path / "a.wav", "start": 0.0, "duration": 1.0})
    done = repair.run(_plan(tmp_path, 20, [{"kind": "decimate", "cycle": 4}], 20.0), apply=True)
    record, info = done["clips"]["a"], probe.inspect(Path(done["out"]) / "a.mp4")
    assert record["dropped"] == [n for n in range(1, 20) if shown[n] == shown[n - 1]]
    assert record["frames"] == 15 and info["video"]["fps"] == 15 and info["audio"] and "init" in done["next"]
    assert probe.media_seconds(Path(done["out"]) / "a.mp4") == pytest.approx(1.0, abs=0.07)


def test_trim_keeps_the_named_range(tmp_path):
    encode.write_video(tmp_path / "a.mp4", (_moving(n) for n in range(12)), (64, 48), 24, 10, 12)
    done = repair.run(_plan(tmp_path, 12, [{"kind": "trim", "keep": [3, 12]}], 24.0), sets=["R01=trim"], apply=True)
    assert done["clips"]["a"]["kept"] == [3, 12]
    first = _frames(Path(done["out"]) / "a.mp4", [0])[0].astype(int)
    assert np.abs(first - _moving(3)).mean() < 3 < np.abs(first - _moving(0)).mean()


def test_flow_moves_the_picture_where_blend_leaves_two(tmp_path):
    rng = np.random.default_rng(0)
    texture = cv2.GaussianBlur(rng.integers(0, 256, (200, 260, 3), np.uint8), (0, 0), 4)
    texture = cv2.normalize(texture, None, 0, 255, cv2.NORM_MINMAX)

    def shifted(n):
        return texture[20:180, 20 + 4 * n:220 + 4 * n]

    sides = {0: shifted(0), 4: shifted(4)}
    inside = np.s_[20:-20, 20:-20]
    error = {m: float(np.abs(repair_frames.fill(m, (2, 3), (0, 4), sides)[2][inside].astype(int) - shifted(2)[inside]).mean()) for m in ("hold", "blend", "flow")}
    assert error["flow"] < 0.5 * error["blend"] < 0.5 * error["hold"]
    assert np.array_equal(repair_frames.fill("flow", (0, 2), (None, 2), {2: shifted(2)})[0], shifted(2))   # 片側しか無ければ保つ


def test_a_dance_spec_gets_a_copy_with_replaced_frames(tmp_path):
    demo.create(tmp_path)
    Image.new("RGB", (216, 384), (30, 20, 50)).save(tmp_path / "stage.png")
    spec = {"schema_version": "dance-shot/0.2", "output": {"width": 216, "height": 384, "fps": 24}, "duration_s": 3.5, "stage": {"path": "stage.png"},
            "performer": {"clips": [{"path": "clip.mp4", "start": 0.0, "end": 3.5}], "key": {"color": [0, 255, 0]}}}
    atomic_json(tmp_path / "spec.json", spec)
    (tmp_path / "check").mkdir()                                                                      # 設定が spec と別のフォルダーでも読む
    atomic_json(tmp_path / "check" / "dance.json", {"schema_version": "inspect/0.1", "dance_spec": "../spec.json"})
    run.run(tmp_path / "check" / "dance.json", tmp_path / "report")
    digest = sha256(tmp_path / "spec.json")
    shown = repair.run(tmp_path / "report")
    second = next(s["segment"] for s in shown["steps"] if s["frames"] == [[30, 31]])
    with pytest.raises(PipelineError, match="spec のフォルダーの中"):
        repair.run(tmp_path / "report", tmp_path.parent / "elsewhere", sets=[f"{second}=blend"], apply=True)
    code, done, _ = run_cli("inspect", "repair", str(tmp_path / "report"), "--apply", "--set", f"{second}=blend", "--render")
    assert code == 0 and sha256(tmp_path / "spec.json") == digest and done["clips"] == {}
    copy = read_json(done["spec"]["path"])
    entries = {tuple(e["frames"]): e["with"] for e in copy["performer"]["replace_frames"]}
    assert entries[(24, 25)] == 23 and (tmp_path / entries[(30, 31)]["image"]).is_file() and copy["performer"]["clips"] == spec["performer"]["clips"]
    assert done["renders"] and all(r["technical_pass"] for r in done["renders"])
    assert read_json(done["config"]["path"])["dance_spec"] == "../spec.repaired.json"
    again, _ = run.run(done["config"]["path"], tmp_path / "again")
    assert not any(e["frames"][0] <= 24 < e["frames"][1] and e["frames"][1] - e["frames"][0] == 1 for e in again["events"])
