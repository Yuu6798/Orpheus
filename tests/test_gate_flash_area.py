"""画面の一部・赤・暗い側の条件（`mv gate flashes --area`）を、置いた場所と回数の分かっている合成の動画で確かめる。"""
import numpy as np
import pytest
from fx_synth import run_cli
from test_gate import timeline

from mv_pipeline import encode
from mv_pipeline.gate import checks, flash_area, flashes
from mv_pipeline.io import PipelineError

FPS, W, H = 30, 144, 144


def write(path, count, paint, base=(40, 40, 40)):
    def frames():
        for index in range(count):
            image = np.full((H, W, 3), base, np.uint8)
            paint(index, image)
            yield image
    encode.write_video(path, frames(), (W, H), FPS, 8, count)
    return path


def blink(at, box, color, hold=2):
    x0, y0, x1, y1 = box
    return lambda i, image: image.__setitem__((slice(y0, y1), slice(x0, x1)), color) if any(a <= i < a + hold for a in at) else None


def test_a_flash_in_one_corner_is_diluted_on_the_whole_frame_but_counted_in_its_field(tmp_path):
    # 画面の 1/4 × 1/4（面積 6%）の白い光が 1 秒に 5 回。全画面の平均では delta 0.10 に届かない
    path = write(tmp_path / "v.mp4", 45, blink([5, 10, 15, 20, 25], (0, 0, 36, 36), 255))
    plain = flashes.measure(path)
    assert plain["status"] == "pass" and plain["max_per_window"] == 0 and "area" not in plain
    report = flashes.measure(path, area=True)
    area = report["area"]
    assert report["status"] == "fail" and report["max_per_window"] == 0
    assert area["brightness"]["max_per_window"] == 5 and area["red"]["max_per_window"] == 0
    assert area["brightness"]["busiest"]["start_frame"] == 5 and area["brightness"]["busiest"]["box"] == [0.0, 0.0, 0.3333, 0.3333]
    # 測り方の追加だけで、全画面の数は変わらない
    assert {k: report[k] for k in ("changes", "flashes", "counts", "busiest_window")} == {k: plain[k] for k in ("changes", "flashes", "counts", "busiest_window")}


def test_the_area_must_exceed_a_quarter_of_the_field(tmp_path):
    # 枠は 48 × 48 画素。24 × 24 の光はちょうど 25% で数えず、28 × 28 は数える
    small = write(tmp_path / "small.mp4", 45, blink([5, 10, 15, 20, 25], (48, 48, 72, 72), 255))
    large = write(tmp_path / "large.mp4", 45, blink([5, 10, 15, 20, 25], (48, 48, 76, 76), 255))
    assert flashes.measure(small, area=True)["area"]["brightness"]["max_per_window"] == 0
    assert flashes.measure(large, area=True)["area"]["brightness"]["max_per_window"] == 5


def test_two_places_flashing_at_different_times_are_not_added_up(tmp_path):
    left, right = blink([5, 15, 25], (0, 0, 36, 36), 255), blink([10, 20, 30], (108, 108, 144, 144), 255)
    path = write(tmp_path / "v.mp4", 45, lambda i, image: (left(i, image), right(i, image)))
    assert flashes.measure(path, area=True)["area"]["brightness"]["max_per_window"] == 3


def test_changes_between_bright_states_are_not_flashes(tmp_path):
    # 相対輝度 0.83 と 1.0 の往復。暗い側が 0.80 以上なので、暗い側の条件では数えない
    path = write(tmp_path / "v.mp4", 45, blink([5, 10, 15, 20, 25], (0, 0, W, H), 255), base=(235, 235, 235))
    report = flashes.measure(path, area=True)
    assert report["max_per_window"] == 5 and report["area"]["brightness"]["max_per_window"] == 0
    assert flashes.measure(path, area=True, dark_below=1.0)["area"]["brightness"]["max_per_window"] == 5


def test_saturated_red_is_counted_without_a_brightness_change(tmp_path):
    # 赤 (255, 0, 0) の相対輝度は 0.2126。同じ明るさの灰色 (127, 127, 127) との往復は、明るさの明滅ではない
    path = write(tmp_path / "v.mp4", 45, blink([5, 10, 15, 20, 25], (0, 0, W, H), (255, 0, 0)), base=(127, 127, 127))
    report = flashes.measure(path, area=True)
    assert report["max_per_window"] == 0 and report["area"]["brightness"]["max_per_window"] == 0
    assert report["area"]["red"]["max_per_window"] == 5 and report["status"] == "fail"
    # 赤でない色（青）どうしの往復は赤の明滅にしない
    blue = write(tmp_path / "b.mp4", 45, blink([5, 10, 15, 20, 25], (0, 0, W, H), (0, 0, 255)), base=(127, 127, 127))
    assert flashes.measure(blue, area=True)["area"]["red"]["max_per_window"] == 0


def test_a_cut_and_a_slow_fade_are_not_flashes(tmp_path):
    cut = write(tmp_path / "cut.mp4", 40, lambda i, image: image.__setitem__(slice(None), 220) if i >= 20 else None)
    assert flashes.measure(cut, area=True)["area"]["brightness"]["max_per_window"] == 0


def test_the_counts_equal_a_plain_per_field_reference():
    # 乱数の明るさで、ます目の変化の取り方と枠ごとの数え方を、素直に書いた式と比べる
    rng = np.random.default_rng(3)
    values = np.clip(np.repeat(rng.random((20, 9, 9)), 3, axis=0), 0, 1)
    up, down = flash_area.brightness_steps(values, 0.3, 0.8)
    for y in range(9):
        for x in range(9):
            series, low, high, state = values[:, y, x], values[0, y, x], values[0, y, x], 0
            for t in range(1, len(series)):
                v = series[t]
                low, high = min(low, v), max(high, v)
                rise = state <= 0 and v - low >= 0.3 - flash_area.EPS and low < 0.8
                fall = not rise and state >= 0 and high - v >= 0.3 - flash_area.EPS and v < 0.8
                assert (bool(up[t, y, x]), bool(down[t, y, x])) == (rise, fall)
                if rise or fall:
                    state, low, high = (1 if rise else -1), v, v
    share = flash_area._field_share(up, (3, 3))
    assert share.shape == (60, 7, 7) and share[7, 2, 4] == pytest.approx(up[7, 2:5, 4:7].mean())


def flicker(changes, cells=(9, 9)):
    """(上がり, 下がり)。changes は {コマ: (上がるますの数, 下がるますの数)}。上がるますは前から、下がるますは後ろから。"""
    up, down = np.zeros((90, *cells), bool), np.zeros((90, *cells), bool)
    for t, (rise, fall) in changes.items():
        up[t].flat[:rise], down[t].flat[cells[0] * cells[1] - fall:] = True, True
    return up, down


def test_short_flashes_at_a_high_frame_rate_are_counted_once_each():
    # 60 fps で 1 コマだけの点滅 3 回。上がりと下がりは 1 回ずつ
    once = {t: pair for at in (10, 30, 50) for t, pair in ((at, (81, 0)), (at + 1, (0, 81)))}
    result = flash_area.count(*flicker(once), 60, 3)
    assert result["max_per_window"] == 3 and result["status"] == "pass"
    assert result["busiest"]["pairs"] == [[10, 11], [30, 31], [50, 51]]
    for fps in (24, 30, 60, 120, 240):              # 2 コマごとの点滅は、どの fps でも続きの 1 回にまとめない
        fast = {t: ((81, 0) if t % 2 else (0, 81)) for t in range(1, 21)}
        assert flash_area.count(*flicker(fast), fps, 3)["max_per_window"] == 10


def test_a_change_spread_over_a_few_frames_is_one_change():
    # 枠 3 × 3 の 9 ます。1 コマに 3 ますずつ上がり、下がる。25% を超えた所で 1 回、残りは同じ変化の続き
    up, down = np.zeros((60, 9, 9), bool), np.zeros((60, 9, 9), bool)
    for k in range(3):
        up[10 + k, k::3], down[12 + k, k::3] = True, True
    result = flash_area.count(up, down, 60, 3)
    assert result["max_per_window"] == 1 and result["busiest"]["pairs"] == [[10, 12]]
    # 2 か所が逆向きに入れ替わる光は、入れ替わり 1 回が 1 つの変化
    up, down = np.zeros((60, 3, 9), bool), np.zeros((60, 3, 9), bool)
    for k, t in enumerate((10, 20, 30, 40)):
        up[t, :, k % 2::2], down[t, :, 1 - k % 2::2] = True, True
    assert flash_area.count(up, down, 60, 3)["max_per_window"] == 2


def test_native_read_linearizes_before_averaging(tmp_path):
    # 1 画素ごとの白黒の市松は、線形では 0.5。表示の値のまま縮めると灰色 128 付近（0.21）になる
    def checker(i, image):
        image[(np.add.outer(np.arange(H * 4), np.arange(W * 4)) % 2).astype(bool)] = 255
    frames = []
    for i in range(6):
        image = np.zeros((H * 4, W * 4, 3), np.uint8)
        checker(i, image)
        frames.append(image)
    encode.write_video(tmp_path / "v.mp4", iter(frames), (W * 4, H * 4), FPS, 1, 6)
    small, _, size = flashes.read_levels(tmp_path / "v.mp4")
    native, _, full = flashes.read_levels(tmp_path / "v.mp4", native=True)
    assert size == (320, 320) and full == (576, 576)
    assert native[3] == pytest.approx(0.5, abs=0.02) and small[3] < 0.35


def test_the_gate_and_the_cli_carry_the_area_measurement(tmp_path):
    import json
    write(tmp_path / "v.mp4", 45, blink([5, 10, 15, 20, 25], (0, 0, 36, 36), 255))
    (tmp_path / "timeline.json").write_text(json.dumps(timeline(fps=30, duration_s=1.5, lyrics=[], seams=[], flashes=[])), encoding="utf-8")
    config = tmp_path / "gate.json"
    config.write_text(json.dumps({"timeline": "timeline.json", "video": "v.mp4", "flash": {"area": True}}), encoding="utf-8")
    report, _ = checks.run(config)
    row = next(c for c in report["checks"] if c["check"] == "明滅")
    assert row["status"] == "fail" and "画面の一部の明滅 5 回" in row["problems"][0]["detail"] and row["problems"][0]["still"]
    assert run_cli("gate", "flashes", tmp_path / "v.mp4", "--out", tmp_path / "a")[0] == 0
    code, out, _ = run_cli("gate", "flashes", tmp_path / "v.mp4", "--area", "--out", tmp_path / "b")
    assert code == 1 and out["area"]["brightness"]["max_per_window"] == 5


@pytest.mark.parametrize("value", [{"area": 1}, {"dark_below": 0.5}, {"area": True, "dark_below": 0}, {"read": "big"}, {"matrix": 709}])
def test_wrong_settings_stop(value):
    with pytest.raises(PipelineError):
        flashes.settings(value)
    assert flashes.settings({"area": False, "read": "shrunk"}) == {"delta": 0.1, "max_per_s": 3}
