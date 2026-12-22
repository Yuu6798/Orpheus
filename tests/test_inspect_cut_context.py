"""カット検出の文脈つきの方式（mv inspect cuts --method context）と正解との照合。素材はすべて合成で、実際の編集での精度は保証しない。"""
import subprocess

import numpy as np
import pytest
from fx_synth import run_cli

from mv_pipeline import media
from mv_pipeline.inspection import cut_context, cuts, video
from mv_pipeline.io import PipelineError, atomic_json, read_json

FPS = 24


def _scene(seed):
    pytest.importorskip("cv2")
    from mv_pipeline.inspection import cut_demo
    rng = np.random.default_rng(seed)
    return cut_demo._picture(rng, (96, 54), rng.integers(60, 190, 3).astype(np.float32))


def _find(images, **options):
    return cut_context.find([cut_context.thumbnail(np.clip(i, 0, 255).astype(np.uint8)) for i in images], FPS, **options)


def test_short_flashes_glows_and_a_light_switch_are_not_cuts_but_a_short_shot_is():
    a, b = _scene(1), _scene(2)
    base = [a] * 60
    flash = list(base)
    flash[20] = flash[21] = a * 0.2 + 204
    glow = [a + 200 * np.exp(-(i - 20) / 4) if i >= 20 else a for i in range(60)]
    switch = [a * (0.6 if i >= 30 else 1.0) for i in range(60)]
    assert _find(flash) == _find(glow) == _find(switch) == []
    inserted = [a] * 24 + [b] * 8 + [a] * 24                  # 短いショットをはさむ編集は 2 か所の切り替わり
    assert [(c["frame"], c["kind"]) for c in _find(inserted)] == [(24, "cut"), (32, "cut")]
    stray = [a] * 24 + [b] * 2 + [a] * 24                     # 2 コマだけの別の画は切り替わりにしない（check が乱れとして出す）
    assert _find(stray) == []


def test_a_split_screen_change_is_found_and_marked_as_a_part():
    a, b = _scene(3), _scene(4)
    half = a.copy()
    half[:, :8] = b[:, :8]
    found = _find([a] * 30 + [half] * 30)
    assert [c["frame"] for c in found] == [30] and found[0]["part"] is True and found[0]["difference"] < cut_context.CUT_MIN


@pytest.mark.parametrize("length", [4, 12, 30])
def test_a_crossfade_reports_its_span_and_the_frame_past_the_middle(length):
    a, b = _scene(5), _scene(6)
    mixed = [a + (b - a) * (i + 1) / (length + 1) for i in range(length)]
    found = _find([a] * 30 + mixed + [b] * 30)
    assert len(found) == 1 and found[0]["kind"] == "crossfade"
    start, end = found[0]["span"]
    assert start >= 30 and end <= 30 + length and abs(found[0]["frame"] - (30 + length / 2)) <= 1
    assert _find([a] * 30 + mixed + [b] * 30, max_fade_s=2 / FPS) == [] or length == 4


def test_a_camera_move_and_a_dip_that_returns_are_not_transitions():
    wide = np.concatenate([_scene(7), _scene(8)], axis=1)
    move = [wide[:, :96]] * 20 + [wide[:, x:x + 96] for x in np.linspace(0, 90, 20).astype(int)] + [wide[:, 90:186]] * 20
    assert _find(move) == []
    a, b = _scene(9), _scene(10)
    down, up = np.linspace(1, 0, 8), np.linspace(0, 1, 8)
    blink = [a] * 20 + [a * g for g in down] + [a * g for g in up] + [a] * 20
    assert [c["kind"] for c in _find(blink)] == []
    dip = [a] * 20 + [a * g for g in down] + [b * g for g in up] + [b] * 20
    found = _find(dip)
    assert [c["kind"] for c in found] == ["fade"] and abs(found[0]["frame"] - 28) <= 1


def test_on_a_synthetic_edit_context_finds_more_and_adds_fewer_than_the_difference(tmp_path):
    pytest.importorskip("cv2")
    code, made, err = run_cli("inspect", "demo", tmp_path / "edit", "--cuts", "--seed", "20")
    assert code == 0, err
    scores = {}
    for name, options in (("difference", []), ("context", ["--method", "context"])):
        code, result, err = run_cli("inspect", "cuts", made["clip"], "--out", tmp_path / f"{name}.json", "--truth", made["truth"], *options)
        assert code == 0, err
        scores[name] = result["score"]
        data = read_json(tmp_path / f"{name}.json")
        assert "score" not in data and cuts.load(tmp_path / f"{name}.json", made["clip"])["cuts"] == data["cuts"]
    assert read_json(tmp_path / "difference.json")["method"]["metric"] == "rgb_mean_absolute_difference"   # 既定は従来の方式のまま
    old, new = scores["difference"], scores["context"]
    assert new["found"] >= 0.9 * new["boundaries"] and len(new["extra"]) <= 1, new
    assert old["found"] < 0.7 * old["boundaries"] and len(old["extra"]) > len(new["extra"]), old
    assert old["by_kind"]["crossfade"]["found"] == 0 < new["by_kind"]["crossfade"]["found"]


def test_score_uses_each_candidate_once_and_checks_the_truth_file(tmp_path):
    result = {"video": {"frames": 100}, "cuts": [{"frame": 20}, {"frame": 50, "kind": "crossfade"}, {"frame": 90}]}
    path = tmp_path / "truth.json"
    truth = {"schema_version": cuts.TRUTH_SCHEMA, "boundaries": [{"frame": 21}, {"frame": 22}, {"frame": 48, "frames": [44, 53], "kind": "crossfade"}]}
    atomic_json(path, truth)
    strict, loose = cuts.score(result, path), cuts.score(result, path, 2)
    assert strict["found"] == 1 and [m["frame"] for m in strict["missed"]] == [21, 22]
    assert loose["found"] == 2 and [m["frame"] for m in loose["missed"]] == [22] and [e["frame"] for e in loose["extra"]] == [90]
    for change in ({"schema_version": "x"}, {"boundaries": [{"frame": "3"}]}, {"boundaries": [{"frame": 3, "frames": [5, 5]}]},
                   {"video": {"frames": 99}}):
        atomic_json(path, {**truth, **change})
        with pytest.raises(PipelineError, match="--truth"):
            cuts.score(result, path)


def test_options_of_the_other_method_are_refused(tmp_path):
    path = tmp_path / "a.mp4"
    path.write_bytes(b"x")
    for options, message in (({"method": "context", "threshold": 0.1}, "--threshold"), ({"max_fade_s": 1}, "--max-fade"),
                             ({"method": "context", "max_fade_s": 0}, "--max-fade"), ({"method": "other"}, "--method")):
        with pytest.raises(PipelineError, match=message):
            cuts.detect(path, **options)


@pytest.fixture(scope="module")
def uneven(tmp_path_factory):
    """前半 24 fps・後半 12 fps の、時刻の不均一な動画（12 コマ目で画が替わる）。"""
    from mv_pipeline import encode
    folder = tmp_path_factory.mktemp("vfr")
    encode.write_video(folder / "even.mp4", (np.full((64, 96, 3), 40 if i < 12 else 200, np.uint8) for i in range(36)), (96, 64), 24, 12, 36)
    path = folder / "uneven.mp4"
    subprocess.run([media.ffmpeg(), "-v", "error", "-i", str(folder / "even.mp4"), "-vf", "setpts='if(lt(N,18),N,18+(N-18)*2)/24/TB'",
                    "-fps_mode", "passthrough", "-enc_time_base", "1:24000", str(path)], check=True)
    return path


def test_an_uneven_clock_is_refused_by_default_and_kept_when_asked(uneven, tmp_path):
    with pytest.raises(PipelineError, match="一定 fps"):
        cuts.detect(uneven)
    constant, times = video.frame_times(uneven)
    assert not constant and len(times) == 37 and times[17] == pytest.approx(17 / 24, abs=2e-3) and times[20] == pytest.approx(22 / 24, abs=2e-3)
    out = tmp_path / "cuts.json"
    cuts.run(uneven, out, variable=True)
    data = cuts.load(out, uneven)
    assert data["video"]["variable_rate"] is True and [c["frame"] for c in data["cuts"]] == [12]
    assert data["cuts"][0]["time_s"] == pytest.approx(0.5, abs=2e-3)
    last = data["shots"][-1]
    assert last["center_s"] == pytest.approx(times[last["center_frame"]]) and last["end_s"] == pytest.approx(times[-1])
    code, result, err = run_cli("sheet", uneven, "--cuts", out, "--out", tmp_path / "s.png")
    assert code == 0 and result["cells"] == 2, err
