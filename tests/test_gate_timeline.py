"""`mv gate timeline`: 透過の連番から、字が見えているコマと箱を α で実測して timeline を書く。合成の連番（numpy の箱）で確かめる。"""
import json

import numpy as np
import pytest
from fx_synth import run_cli
from PIL import Image

from mv_pipeline.gate import checks as gate
from mv_pipeline.gate import frames_timeline
from mv_pipeline.io import PipelineError, atomic_json, read_json, sha256

W, H, FPS, N = 64, 96, 24, 48
LINE_A = {"id": "lyric-001", "text": "one", "display": "one", "sung": True, "start_frame": 6, "end_frame": 18, "timing_source": "manual",
          "review_status": "confirmed", "confidence": None}
LINE_B = {"id": "lyric-002", "text": "two", "display": "two", "sung": True, "start_frame": 20, "end_frame": 40, "timing_source": "manual",
          "review_status": "confirmed", "confidence": None}
BOX_A, BOX_B = (8, 10, 40, 20), (8, 60, 56, 80)      # 画素 [x0, y0, x1, y1)


def _props(path, lines=(LINE_A, LINE_B), **extra):
    atomic_json(path, {"schema_version": "remotion-props/0.1", "fps": FPS, "width": W, "height": H, "duration_frames": N, "lines": list(lines),
                       "untimed": [], "beats": {"frames": [0, 12, 24, 36], "downbeat_frames": [0, 24], "bpm": 120, "source": {"kind": "beats_per_bar"}},
                       "scenes": None, "show_lyrics": True, "sources": {"analysis_sha256": "0" * 64, "audio_sha256": "0" * 64}, **extra})


def _sequence(folder, drawings, count=N, alpha=200):
    """drawings: [(最初のコマ, 最後のコマ + 1, 画素の箱)]。箱の外は α 0 の黒。"""
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        rgba = np.zeros((H, W, 4), np.uint8)
        for first, last, (x0, y0, x1, y1) in drawings:
            if first <= i < last:
                rgba[y0:y1, x0:x1] = (255, 255, 255, alpha)
        Image.fromarray(rgba, "RGBA").save(folder / f"f_{i:04d}.png")


def test_separate_sequences_per_line_measure_boxes_and_frames_exactly(tmp_path):
    _props(tmp_path / "props.json")
    _sequence(tmp_path / "a", [(6, 18, BOX_A)])
    _sequence(tmp_path / "b", [(21, 40, BOX_B)])          # 1 コマ遅く出る
    timeline, measured = frames_timeline.build([f"{tmp_path / 'a'}:lyric-001", f"{tmp_path / 'b'}:lyric-002"], tmp_path / "props.json", "band")
    assert timeline["schema_version"] == "dance-timeline/0.1" and timeline["fps"] == FPS and timeline["duration_s"] == N / FPS
    assert timeline["lyric_fade"] == "inside" and timeline["interval"]["frames"] == N
    one, two = timeline["lyrics"]
    assert one["box_px"] == list(BOX_A) and one["box"] == [round(v, 5) for v in (8 / W, 10 / H, 40 / W, 20 / H)]
    assert (one["start"], one["end"]) == (6 / FPS, 18 / FPS) and (two["start"], two["end"]) == (21 / FPS, 40 / FPS)
    assert one["layer"] == "band" and one["exclusive"] is True and one["fade_out_s"] == 0.0 and one["lyric_id"] == "lyric-001"
    assert timeline["beats"] == {"beats": [0.0, 0.5, 1.0, 1.5], "downbeats": [0.0, 1.0]} and timeline["flashes"] == []
    rows = {row["id"]: row for row in measured["lines"]}
    assert rows["lyric-001"]["diff_frames"] == {"start": 0, "end": 0} and rows["lyric-001"]["note"] == "宣言と一致"
    assert rows["lyric-002"]["diff_frames"] == {"start": 1, "end": 0} and rows["lyric-002"]["note"] == "開始が 1 コマ遅い"
    assert rows["lyric-002"]["measured"] == [21, 40] and rows["lyric-002"]["visible_frames"] == 19
    assert len(timeline["measured"]["sources"]["frames"][0]["sha256"]) == N
    gate._validate_timeline(timeline)       # mv gate check が読める形


def test_one_sequence_with_hints_and_a_line_that_never_appears(tmp_path):
    _props(tmp_path / "props.json")
    _sequence(tmp_path / "all", [(6, 18, BOX_A), (20, 42, BOX_B)])   # 2 行目は 2 コマ長い
    hints = tmp_path / "hints.json"
    atomic_json(hints, {"lyric-001": [0, 0, 1, 0.5], "lyric-002": [0, 0.5, 1, 1]})
    timeline, measured = frames_timeline.build([str(tmp_path / "all")], tmp_path / "props.json", "band", hints_path=hints, flashes=[0.5, 1.5])
    rows = {row["id"]: row for row in measured["lines"]}
    assert rows["lyric-001"]["note"] == "宣言と一致" and rows["lyric-002"]["note"] == "終了が 2 コマ遅い"
    assert timeline["lyrics"][1]["box_px"] == list(BOX_B) and timeline["flashes"] == [0.5, 1.5]
    assert timeline["measured"]["sources"]["hints"]["path"] == str(hints)
    with pytest.raises(PipelineError, match="--hints"):
        frames_timeline.build([str(tmp_path / "all")], tmp_path / "props.json", "band")
    with pytest.raises(PipelineError, match="使われません"):      # 全部の連番に id が付いているのに hints
        frames_timeline.build([f"{tmp_path / 'all'}:lyric-001"], tmp_path / "props.json", "band", hints_path=hints)
    _props(tmp_path / "three.json", lines=(LINE_A, LINE_B, {**LINE_B, "id": "lyric-003", "text": "three", "start_frame": 42, "end_frame": 46}))
    atomic_json(hints, {"lyric-001": [0, 0, 1, 0.5], "lyric-002": [0, 0.5, 1, 1], "lyric-003": [0, 0.9, 1, 1]})
    timeline, measured = frames_timeline.build([str(tmp_path / "all")], tmp_path / "three.json", "band", hints_path=hints)
    rows = {row["id"]: row for row in measured["lines"]}
    assert rows["lyric-003"]["measured"] is None and "見えているコマがありません" in rows["lyric-003"]["note"]
    assert measured["unseen_lines"] == ["lyric-003"] and len(timeline["lyrics"]) == 3     # 行数は props と揃える
    unseen = timeline["lyrics"][2]
    assert unseen["measured"] is False and (unseen["start"], unseen["end"]) == (42 / FPS, 46 / FPS)
    assert unseen["box"] == [0.0, round(round(0.9 * H) / H, 5), 1.0, 1.0]      # hints の箱（画素に丸めてから正規化）
    gate._validate_timeline(timeline)
    # 見えなかった行は、歌詞の時刻の検査で実測として照合されず（要確認）、重なりの検査にも出ない
    measured_lines = [{"text": "one", "start": 6 / FPS + 0.05, "method": "vocals_onset"}, {"text": "two", "start": 20 / FPS + 0.05, "method": "vocals_onset"},
                      {"text": "three", "start": 42 / FPS + 0.05, "method": "vocals_onset"}]
    check = gate.check_lyric_time(timeline, measured_lines, "band", gate.THRESHOLDS)
    assert check["status"] == "warn" and "字が見えなかった行 1" in check["summary"] and check["problems"] == []
    timeline["lyrics"][2]["start"], timeline["lyrics"][2]["end"] = 20 / FPS, 44 / FPS      # 宣言では 2 行目と重なるが、見えていない
    assert gate.check_hook_overlap(gate._scoped(timeline), gate.THRESHOLDS)["status"] == "pass"


def test_split_on_gaps_measures_the_pixels_and_reports_one_frame_drift(tmp_path, monkeypatch):
    props, folder, out = tmp_path / "props.json", tmp_path / "all", tmp_path / "timeline.json"
    _props(props)
    _sequence(folder, [(5, 18, BOX_A), (20, 40, BOX_A), (25, 26, BOX_B), (40, 41, BOX_A)])
    code, summary, err = run_cli("gate", "timeline", "--frames", folder, "--split-on-gaps", "--lyrics", props,
                                 "--layer", "band", "--out", out)
    assert code == 0, err
    assert summary["differing"] == [{"id": "lyric-001", "note": "開始が 1 コマ早い"},
                                     {"id": "lyric-002", "note": "終了が 1 コマ遅い"}]
    record = read_json(out)
    assert record["measured"]["split_on_gaps"] is True
    sources = record["measured"]["sources"]["frames"]
    assert len(sources) == 1 and sources[0]["sha256"] == [sha256(p) for p in sorted(folder.glob("*.png"))]
    assert [line["box_px"] for line in record["lyrics"]] == [list(BOX_A), [8, 10, 56, 80]]
    assert [row["measured"] for row in read_json(summary["measured"])["lines"]] == [[5, 18], [20, 41]]
    gate._validate_timeline(record)
    decoded = []
    original = frames_timeline._frame_alpha

    def counting(data, path, size):
        decoded.append(path)
        return original(data, path, size)

    monkeypatch.setattr(frames_timeline, "_frame_alpha", counting)
    rebuilt, _ = frames_timeline.build([folder], props, "band", split_on_gaps=True)
    assert rebuilt == record and len(decoded) == len(set(sources[0]["sha256"])) == 3


@pytest.mark.parametrize("runs", [
    [(6, 18), (18, 40)],                # two lines joined with no blank frame
    [(6, 18), (20, 22), (23, 40)],      # extra clear frame in a line
    [(6, 10), (11, 18)],                # two runs but the second line is missing
    [(6, 22), (23, 40)],                # first run covers parts of two declared lines
    [],
])
def test_split_on_gaps_does_not_guess_ambiguous_boundaries(tmp_path, runs):
    _props(tmp_path / "props.json")
    _sequence(tmp_path / "all", [(a, b, BOX_A) for a, b in runs])
    with pytest.raises(PipelineError, match="--split-on-gaps"):
        frames_timeline.build([tmp_path / "all"], tmp_path / "props.json", "band", split_on_gaps=True)


def test_split_on_gaps_requires_one_unbound_sequence_and_ordered_unique_lines(tmp_path):
    props, folder = tmp_path / "props.json", tmp_path / "all"
    _props(props)
    _sequence(folder, [(6, 18, BOX_A), (19, 40, BOX_A)], alpha=65)
    # A single blank frame suffices. Do not treat alpha == threshold as visible.
    _, report = frames_timeline.build([folder], props, "band", split_on_gaps=True)
    assert report["lines"][1]["diff_frames"]["start"] == -1
    with pytest.raises(PipelineError, match="可視区間 0"):
        frames_timeline.build([folder], props, "band", split_on_gaps=True, threshold=65)
    for args, hints in [([folder], "hints.json"), ([folder, folder], None), ([f"{folder}:lyric-001"], None)]:
        with pytest.raises(PipelineError, match="--split-on-gaps"):
            frames_timeline.build(args, props, "band", hints, split_on_gaps=True)
    for lines in [(LINE_A, LINE_A), (LINE_B, LINE_A), (LINE_A, {**LINE_B, "start_frame": 17})]:
        _props(props, lines)
        with pytest.raises(PipelineError, match="--split-on-gaps"):
            frames_timeline.build([folder], props, "band", split_on_gaps=True)


def test_alpha_threshold_gaps_and_mismatches(tmp_path):
    _props(tmp_path / "props.json", lines=(LINE_A,))
    _sequence(tmp_path / "faint", [(6, 10, BOX_A), (12, 18, BOX_A)], alpha=40)   # 薄い字。途中 2 コマ抜け
    timeline, measured = frames_timeline.build([str(tmp_path / "faint")], tmp_path / "props.json", "band", threshold=30)
    assert measured["lines"][0]["measured"] == [6, 18] and measured["lines"][0]["gap_frames"] == 2
    assert "途中で見えないコマ 2" in measured["lines"][0]["note"]
    _, measured = frames_timeline.build([str(tmp_path / "faint")], tmp_path / "props.json", "band")      # 既定 64 では見えない
    assert measured["lines"][0]["measured"] is None
    _sequence(tmp_path / "short", [(6, 18, BOX_A)], count=N - 1)
    _props(tmp_path / "two.json")
    with pytest.raises(PipelineError, match="duration_frames"):
        frames_timeline.build([f"{tmp_path / 'faint'}:lyric-001", f"{tmp_path / 'short'}:lyric-002"], tmp_path / "two.json", "band")
    with pytest.raises(PipelineError, match="2 つの連番に付けて"):
        frames_timeline.build([f"{tmp_path / 'faint'}:lyric-001", f"{tmp_path / 'faint'}:lyric-001"], tmp_path / "two.json", "band")
    with pytest.raises(PipelineError, match="--frames のフォルダが見つかりません"):   # props に無い id は id と見なさない
        frames_timeline.build([f"{tmp_path / 'faint'}:lyric-009"], tmp_path / "props.json", "band")
    opaque = tmp_path / "opaque"
    opaque.mkdir()
    for i in range(N):
        Image.new("RGB", (W, H), (1, 2, 3)).save(opaque / f"f_{i:04d}.png")
    with pytest.raises(PipelineError, match="アルファがありません"):
        frames_timeline.build([str(opaque)], tmp_path / "props.json", "band")
    (tmp_path / "bad.json").write_text(json.dumps({"schema_version": "other"}), encoding="utf-8")
    with pytest.raises(PipelineError, match="remotion-props/0.1"):
        frames_timeline.build([str(tmp_path / "faint")], tmp_path / "bad.json", "band")


def test_a_single_line_still_honours_a_supplied_hint(tmp_path):
    """1 行だけの props でも hints があればその箱の中だけを見る（字以外の不透明な要素が混ざった連番）。"""
    _props(tmp_path / "props.json", lines=(LINE_A,))
    _sequence(tmp_path / "all", [(6, 18, BOX_A), (0, N, (0, 80, 64, 96))])      # 下に常時出ている飾り
    atomic_json(tmp_path / "hints.json", {"lyric-001": [0, 0, 1, 0.5]})
    _, measured = frames_timeline.build([str(tmp_path / "all")], tmp_path / "props.json", "band")
    assert measured["lines"][0]["measured"] == [0, N]                                            # hints 無しでは飾りも数える
    timeline, measured = frames_timeline.build([str(tmp_path / "all")], tmp_path / "props.json", "band", hints_path=tmp_path / "hints.json")
    assert measured["lines"][0]["measured"] == [6, 18] and measured["lines"][0]["box_px"] == list(BOX_A)
    assert timeline["measured"]["sources"]["hints"] is not None


def test_frames_argument_parsing_uses_the_known_line_ids():
    ids = {"lyric-001", "lyric-002"}
    assert frames_timeline.parse_frames_arg("out/frames:lyric-001", ids) == (frames_timeline.Path("out/frames"), "lyric-001")
    assert frames_timeline.parse_frames_arg("out/frames", ids) == (frames_timeline.Path("out/frames"), None)
    assert frames_timeline.parse_frames_arg("a:lyric-002", ids) == (frames_timeline.Path("a"), "lyric-002")           # 1 文字のフォルダも可
    assert frames_timeline.parse_frames_arg("C:\\work\\frames", ids) == (frames_timeline.Path("C:\\work\\frames"), None)
    assert frames_timeline.parse_frames_arg("out/2026-11-08T12:30", ids) == (frames_timeline.Path("out/2026-11-08T12:30"), None)
    assert frames_timeline.natural_key("frame10.png") > frames_timeline.natural_key("frame2.png")


def test_frames_rendered_from_a_real_props_export_measure_back_to_the_declared_frames(tmp_path):
    """mv export remotion-props の出力をそのまま --lyrics に渡し、宣言どおりに描いた連番が宣言と一致する。"""
    from mv_pipeline import remotion_props
    from mv_pipeline.demo import create
    project = create(tmp_path / "song", 64, 36)
    props = remotion_props.build(project, storyboard=False)
    atomic_json(tmp_path / "props.json", props)
    folder = tmp_path / "frames"
    folder.mkdir()
    for i in range(props["duration_frames"]):
        rgba = np.zeros((36, 64, 4), np.uint8)
        for k, line in enumerate(props["lines"]):
            if line["start_frame"] <= i < line["end_frame"]:
                rgba[4 + 14 * k:12 + 14 * k, 8:56] = (255, 255, 255, 255)
        Image.fromarray(rgba, "RGBA").save(folder / f"element-{i:04d}.png")
    hints = tmp_path / "hints.json"
    atomic_json(hints, {props["lines"][0]["id"]: [0, 0, 1, 0.5], props["lines"][1]["id"]: [0, 0.5, 1, 1]})
    timeline, measured = frames_timeline.build([str(folder)], tmp_path / "props.json", "band", hints_path=hints)
    assert all(row["note"] == "宣言と一致" for row in measured["lines"]) and measured["unseen_lines"] == []
    assert [(ln["start"], ln["end"]) for ln in timeline["lyrics"]] == [(ln["start_frame"] / 30, ln["end_frame"] / 30) for ln in props["lines"]]


def test_cli_writes_the_timeline_and_the_measured_report_and_gate_check_reads_it(tmp_path):
    _props(tmp_path / "props.json")
    _sequence(tmp_path / "a", [(6, 18, BOX_A)])
    _sequence(tmp_path / "b", [(20, 40, BOX_B)])
    out = tmp_path / "timeline.json"
    code, result, err = run_cli("gate", "timeline", "--frames", f"{tmp_path / 'a'}:lyric-001", "--frames", f"{tmp_path / 'b'}:lyric-002",
                                "--lyrics", tmp_path / "props.json", "--layer", "band", "--out", out, "--flashes", "0.5,1.0")
    assert code == 0, err
    assert result["differing"] == [] and result["lines"] == 2 and result["measured"] == str(tmp_path / "timeline_measured.json")
    assert result["flashes"] == 2 and result["unseen_lines"] == []
    assert run_cli("gate", "timeline", "--frames", str(tmp_path / "a"), "--lyrics", tmp_path / "props.json", "--layer", "band", "--out", out,
                   "--flashes", "x")[0] == 1
    atomic_json(tmp_path / "gate.json", {"timeline": "timeline.json"})
    report, _ = gate.run(tmp_path / "gate.json")
    by_name = {c["check"]: c for c in report["checks"]}
    assert by_name["字の重なり"]["status"] == "pass" and by_name["UI 枠"]["status"] == "pass" and by_name["拍"]["status"] == "pass"
    assert read_json(out)["measured"]["tool"] == "mv gate timeline"
