"""mv inspect repair: 計画を見てから、部分だけ直した写しを作る。元は変えない。"""
import json
import shlex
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
    Image.new("RGB", (64, 96), (0, 0, 200)).save(work / "sheet.png")                                  # 検品した後に差し替えた設定画は渡さない
    with pytest.raises(PipelineError, match="設定画 sheet.png"):
        repair.run(work / "inspect_report", program=program, sets=[f"{long['id']}=program"])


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


def _plan(root, frames, actions, fps, segments=None, events=()):
    """手で書いた、1 本のクリップの計画と報告。"""
    (root / "report").mkdir()
    atomic_json(root / "inspect.json", {"schema_version": "inspect/0.1", "clips": [{"path": "a.mp4"}]})
    clip = {"id": "a", "path": "a.mp4", "sha256": sha256(root / "a.mp4"), "kind": "video", "size": [64, 48], "fps": fps, "frames_total": frames}
    atomic_json(root / "report" / "inspect_report.json", {"config": str(root / "inspect.json"), "config_sha256": sha256(root / "inspect.json"), "clips": [clip],
                                                          "events": list(events), "run": {"inputs": [{"role": "clip", "id": "a", "path": "a.mp4", "sha256": clip["sha256"]}]}})
    atomic_json(root / "report" / "fix_plan.json", {"schema_version": "inspect-fix-plan/0.1", "segments": segments or [
        {"id": "R01", "clip": "a", "source_frames": [0, frames], "event_frames": [0, frames], "events": [], "anchors": {"before": None, "after": None}, "actions": actions}]})
    return root / "report"


def _moving(n):
    image = np.full((48, 64, 3), 40, np.uint8)
    image[10:30, 2 + 3 * n:12 + 3 * n] = (220, 180, 60)
    return image


def _repeats(root, frames, duplicates, fps, **clip):
    """4 コマごとの重複の周期だけの計画（duplicates は検品が記録した重複コマ）。"""
    span = [duplicates[0] - 1, duplicates[-1] + 1]
    event = {"id": "a-F01", "clip": "a", "frames": span, "category": "continuity", "label": "", "evidence": "measured",
             "signals": [{"check": "duplicate_cadence", "category": "continuity", "kind": "segment", "frames": span, "period": 4, "duplicates": duplicates}]}
    plan = _plan(root, frames, [{"kind": "decimate", "cycle": 4}], fps, events=[event])
    data = read_json(plan / "fix_plan.json")
    data["segments"][0].update(events=["a-F01"], event_frames=span)
    atomic_json(plan / "fix_plan.json", data)
    report = read_json(plan / "inspect_report.json")
    report["clips"][0].update(clip)
    atomic_json(plan / "inspect_report.json", report)
    return plan


@pytest.mark.parametrize(("shown", "duplicates", "inspected"), [
    ([n - min((n + 1) // 4, 4) for n in range(32)], [3, 7, 11, 15], [0, 32]),                              # 後ろの半分は、どのコマも違う絵
    ([n - min((n + 1) // 4, 3) - max(0, (n - 19) // 4) for n in range(32)], [3, 7, 11, 23, 27, 31], [0, 32]),   # 途中に重複の無い所
    ([n - (n + 1) // 4 for n in range(32)], [11, 15, 19], [8, 22])])                                       # 検品したのは一部だけ
def test_a_cadence_in_only_part_of_the_clip_is_not_decimated(tmp_path, shown, duplicates, inspected):
    def picture(n):
        image = np.full((48, 64, 3), 40, np.uint8)
        image[10:30, 1 + 2 * n:7 + 2 * n] = (220, 180, 60)
        return image
    encode.write_video(tmp_path / "a.mp4", (picture(n) for n in shown), (64, 48), 24, 8, 32)
    plan = _repeats(tmp_path, 32, duplicates, 24.0, inspected=inspected)
    step = repair.run(plan)["steps"][0]
    assert step["method"] == "none" and "重複" in step["why"]
    with pytest.raises(PipelineError, match="手当てがありません"):
        repair.run(plan, apply=True)
    with pytest.raises(PipelineError, match="間引けません"):
        repair.run(plan, sets=["R01=decimate"], apply=True)


def test_decimate_drops_the_repeats_and_keeps_the_length_and_sound(tmp_path):
    import wave

    with wave.open(str(tmp_path / "a.wav"), "wb") as sound:
        sound.setparams((1, 2, 48000, 0, "NONE", ""))
        sound.writeframes((np.sin(np.arange(48000) / 20) * 9000).astype("<i2").tobytes())
    shown = [n - (n + 1) // 4 for n in range(20)]                                                            # 4 コマに 1 コマ、前と同じ絵
    encode.write_video(tmp_path / "a.mp4", (_moving(n) for n in shown), (64, 48), 20, 10, 20, {"path": tmp_path / "a.wav", "start": 0.0, "duration": 1.0})
    done = repair.run(_repeats(tmp_path, 20, [3, 7, 11, 15, 19], 20.0), apply=True)
    record, info = done["clips"]["a"], probe.inspect(Path(done["out"]) / "a.mp4")
    assert done["steps"][0]["drop"] == record["dropped"] == [n for n in range(1, 20) if shown[n] == shown[n - 1]]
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


def _event(name, frames, category, check):
    return {"id": name, "clip": "a", "frames": frames, "category": category, "label": check, "evidence": "measured",
            "signals": [{"check": check, "category": category, "kind": "pair" if frames[1] - frames[0] <= 2 else "segment", "frames": frames}]}


def _planned(root, frames, events):
    """出来事から、本物の計画の作り方（targets）で書いた計画と報告。"""
    from mv_pipeline.inspection import targets
    from mv_pipeline.inspection.config import THRESHOLDS

    clip = {"id": "a", "rel": "a.mp4", "sha256": sha256(root / "a.mp4"), "fps": 24.0, "frames_total": frames, "inspected": [0, frames], "origin": None}
    for event in events:
        event["actions"] = targets.actions(event, clip, THRESHOLDS)
    return _plan(root, frames, [], 24.0, targets.plan([clip], events, THRESHOLDS)["segments"], events)


def _shown(path, count):
    """書いた動画のコマごとに、いちばん近い元の絵の番号（_moving の番号）。"""
    found = _frames(path, range(count))
    return [min(range(count), key=lambda n: float(np.abs(found[i].astype(int) - _moving(n)).mean())) for i in range(count)]


def test_hold_never_takes_its_picture_from_inside_another_event(tmp_path):
    encode.write_video(tmp_path / "a.mp4", (_moving(n) for n in range(18)), (64, 48), 24, 8, 18)
    plan = _planned(tmp_path, 18, [_event("a-F01", [6, 8], "shape", "area_pop"), _event("a-F02", [8, 15], "costume", "costume_drift")])
    done = repair.run(plan, apply=True)
    assert _shown(Path(done["out"]) / "a.mp4", 18) == [0, 1, 2, 3, 4, 5, 5, 5, *range(8, 18)]                 # 7 コマ目を、衣装の異常の中の 8 コマ目にしない
    step = done["steps"][0]
    assert step["method"] == "hold" and step["frames"] == [[6, 8]] and step["sides"] == {"6-8": (5, 15)} and step["events_left"] == ["a-F02"]


def test_a_short_event_without_a_clean_frame_nearby_is_left_and_recorded(tmp_path):
    encode.write_video(tmp_path / "a.mp4", (_moving(n) for n in range(18)), (64, 48), 24, 8, 18)
    around = [_event("a-F01", [8, 9], "shape", "area_pop"), _event("a-F02", [0, 18], "costume", "costume_drift")]
    plan = _planned(tmp_path, 18, around)
    shown = repair.run(plan)
    assert shown["steps"][0]["method"] == "none" and "きれいなコマ" in shown["steps"][0]["why"] and shown["not_done"] == ["R01"] and shown["changed"] == []
    with pytest.raises(PipelineError, match="手当てがありません"):
        repair.run(plan, apply=True)
    with pytest.raises(PipelineError, match="きれいなコマ"):
        repair.run(plan, sets=["R01=hold"])                                                                    # 名指しでも、異常の中のコマでは作らない
    report = read_json(plan / "inspect_report.json")
    report["events"][1]["frames"] = [1, 17]
    atomic_json(plan / "inspect_report.json", report)
    far = repair.run(plan)["steps"][0]
    assert far["method"] == "none" and "離れて" in far["why"]                                                 # 遠いコマで自動では止め絵にしない
    assert "片側" not in repair.brief(repair.run(plan, sets=["R01=blend"]))
    report["events"][1]["frames"] = [1, 18]
    atomic_json(plan / "inspect_report.json", report)
    assert "片側" in repair.brief(repair.run(plan, sets=["R01=blend"]))                                       # 混ぜられず、前のコマを保つことを知らせる
    report["events"][1]["frames"] = [1, 17]
    atomic_json(plan / "inspect_report.json", report)
    chosen = repair.run(plan, sets=["R01=hold"], apply=True)
    assert chosen["steps"][0]["distance"] == 8 and _shown(Path(chosen["out"]) / "a.mp4", 18)[8] == 0
    report["events"][1]["signals"][0]["check"] = "duplicate_cadence"                                          # 重複の周期だけの出来事は、絵はきれい
    atomic_json(plan / "inspect_report.json", report)
    assert repair.run(plan)["steps"][0]["sides"] == {"8-9": (7, 9)}


def test_events_a_method_does_not_fix_are_listed(tmp_path):
    encode.write_video(tmp_path / "a.mp4", (_moving(n) for n in range(18)), (64, 48), 24, 8, 18)
    plan = _planned(tmp_path, 18, [_event("a-F01", [0, 4], "motion", "jitter"), _event("a-F02", [3, 5], "shape", "area_pop"), _event("a-F03", [9, 12], "shape", "fragment")])
    step = repair.run(plan)["steps"][0]
    assert step["frames"] == [[3, 5]] and step["events_left"] == ["a-F01", "a-F03"]                            # 一部のコマにだけ触れた出来事も、残るものに数える
    trimmed = repair.run(plan, sets=["R01=trim"])["steps"][0]
    assert trimmed["keep"] == [4, 18] and trimmed["events_left"] == ["a-F02", "a-F03"]
    segments = read_json(plan / "fix_plan.json")
    events = read_json(plan / "inspect_report.json")
    events["events"].append(_event("a-F04", [0, 18], "continuity", "duplicate_cadence"))
    thinned = {"method": "decimate", "events": ["a-F01", "a-F02", "a-F03", "a-F04"]}
    assert repair.untouched(thinned, events) == ["a-F01", "a-F02", "a-F03"]                                    # 間引きは、重複の周期のほかを直さない
    segments["segments"][0]["events"] = ["a-F09"]
    atomic_json(plan / "fix_plan.json", segments)
    with pytest.raises(PipelineError, match="報告に無い出来事"):
        repair.run(plan)


SEGMENTER = Path(__file__).parents[1] / "scripts" / "segment_standin.py"


def _segmented(root, folder, *, sends=False):
    """切り抜きのプログラムを使って検品したフォルダー。設定は (検品の設定, 切り抜きの設定)。"""
    raw = read_json(root / "inspect.json")
    raw["foreground"] = "program"
    for clip in raw["clips"]:
        clip.pop("foreground", None)
    config, segmenter = root / "inspect.json", folder / "切り抜き 1.json"
    atomic_json(config, raw)
    atomic_json(segmenter, {"tool": "segment-standin", "version": "1", "sends_data": sends, "argv": [
        str(Path(sys.executable)), str(SEGMENTER), "--request", "{request}", "--output", "{output}"]})
    run.run(config, root / "inspect_report", segmenter_config=segmenter, allow_send=sends)
    return segmenter


def _options(command):
    return shlex.split(command.replace("\\", "/"))[1:]


def test_the_recheck_command_runs_with_the_same_segmenter(work, tmp_path):
    segmenter = _segmented(work, tmp_path)
    code, summary, err = run_cli("inspect", "repair", str(work / "inspect_report"), "--apply")
    assert code == 0, err
    options = _options(summary["next"])
    assert Path(options[options.index("--segmenter") + 1]) == segmenter and "next_notes" not in summary
    code, _, err = run_cli(*options)                                              # 出たコマンドを、そのまま実行できる
    assert code == 0, err
    report = read_json(Path(options[options.index("--out") + 1]) / "inspect_report.json")
    assert report["clips"][0]["mask"]["tool"] == "segment-standin"


def test_the_recheck_command_asks_again_before_sending_frames(work, tmp_path):
    segmenter = _segmented(work, tmp_path, sends=True)
    _, summary, _ = run_cli("inspect", "repair", str(work / "inspect_report"), "--apply")
    assert "--segmenter" in summary["next"] and "--allow-send" not in summary["next"]
    assert len(summary["next_notes"]) == 1 and "--allow-send" in summary["next_notes"][0]
    code, _, err = run_cli(*_options(summary["next"]))
    assert code == 1 and "--allow-send" in err                                    # 許可を足すまでは送らない
    report = read_json(work / "inspect_report" / "inspect_report.json")
    segmenter.write_text(segmenter.read_text(encoding="utf-8") + " ", encoding="utf-8")
    assert any("変わっています" in note for note in repair._programs(report)[1])
    segmenter.unlink()
    assert [note for note in repair._programs(report)[1] if "ありません" in note]


def test_the_recheck_command_says_when_the_vlm_is_left_out(work):
    path = work / "inspect_report" / "inspect_report.json"
    report = read_json(path)
    report["run"]["inputs"].append({"role": "vlm_adapter", "path": "vlm.json", "sha256": "0" * 64})
    atomic_json(path, report)
    _, summary, _ = run_cli("inspect", "repair", str(work / "inspect_report"), "--apply")
    assert "--vlm" not in summary["next"] and any("VLM" in note for note in summary["next_notes"])
