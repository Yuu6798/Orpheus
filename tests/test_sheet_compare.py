"""mv sheet の版どうしの見比べ: 同じ時刻のコマを動画ごとに 1 段ずつ並べたシート（--with）と、左右に並べた動画（.mp4 の --out）を、
色でコマ番号の分かる合成の動画で確かめる（閲覧の道具。合否は出さない）。"""
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fx_synth import run_cli
from PIL import Image

from mv_pipeline import encode, media, sheet
from mv_pipeline.inspection import video
from mv_pipeline.io import PipelineError


def _clip(path, frames, fps, size, base, audio=True, audio_s=None, step=10):
    """コマ i の色が (base, step·i, 0) の動画（BT.709）。"""
    width, height = size

    def images():
        for i in range(frames):
            image = np.zeros((height, width, 3), np.uint8)
            image[:] = (base, min(255, step * i), 0)
            yield image
    plan = {"silent": True, "duration": audio_s or frames / fps} if audio else None
    encode.write_video(path, images(), size, fps, 10, frames, plan)
    return path


def test_comparison_does_not_replace_the_input_or_lose_the_previous_video(tmp_path, monkeypatch):
    a = _clip(tmp_path / "a.mp4", 4, 4, (64, 48), 100, audio=False)
    b = _clip(tmp_path / "b.mp4", 4, 4, (64, 48), 50, audio=False)
    output = tmp_path / "previous.mp4"
    record = tmp_path / "previous.json"
    previous = b.read_bytes()
    with pytest.raises(PipelineError, match="--out"):
        sheet.side_by_side([a, b], b, audio=0)
    assert b.read_bytes() == previous
    for option in ("fps", "height"):
        with pytest.raises(PipelineError, match="--" + option):
            sheet.side_by_side([a, b], output, audio=0, **{option: 0})
    output.write_bytes(previous)
    record.write_bytes(b"old")
    original = os.replace

    def locked(src, dst):
        if Path(dst) == record:
            raise PermissionError("locked")
        original(src, dst)

    monkeypatch.setattr(os, "replace", locked)
    with pytest.raises(PermissionError, match="locked"):
        sheet.side_by_side([a, b], output, audio=0)
    assert output.read_bytes() == previous and record.read_bytes() == b"old"
    assert not list(tmp_path.glob(".sheet-*"))


def test_video_pair_reports_errors_in_input_order(tmp_path, monkeypatch):
    paths = [tmp_path / name for name in ("a.mp4", "b.mp4")]
    for path in paths:
        path.touch()
    out = tmp_path / "rows.png"
    out.write_bytes(b"previous")

    def reject(path, fps):
        raise PipelineError(f"cannot read {path.name}")

    monkeypatch.setattr(sheet, "describe_source", reject)
    for first, second in (paths, paths[::-1]):
        with pytest.raises(PipelineError, match=f"cannot read {first.name}"):
            sheet.build_rows([first, second], out, at=[0])
        assert out.read_bytes() == b"previous"
        assert not out.with_suffix(".json").exists()


def test_rows_put_each_video_on_its_own_row(tmp_path):
    a = _clip(tmp_path / "before.mp4", 12, 12, (64, 48), 200)
    b = _clip(tmp_path / "after.mp4", 12, 12, (64, 48), 40)
    result = sheet.build_rows([a, b], tmp_path / "rows.png", at=[0.25, 0.5], labels=["before", "after"], cell_width=64)
    assert result["rows"] == 2 and result["columns"] == 2 and result["missing"] == 0
    record = json.loads((tmp_path / "rows.json").read_text(encoding="utf-8"))
    assert [(c["row"], c["label"], c["frame"]) for c in record["cells"]] == [(0, "before", 3), (0, "before", 6), (1, "after", 3), (1, "after", 6)]
    from PIL import Image
    image = np.asarray(Image.open(tmp_path / "rows.png"))
    assert image.shape[1] == 2 * 64
    top, bottom = image[image.shape[0] // 4 + 8, 10], image[3 * image.shape[0] // 4 + 8, 10]
    assert top[0] > 150 and bottom[0] < 90                       # 上の段は 1 本目、下の段は 2 本目
    every = sheet.build_rows([a, b], tmp_path / "every.png", every=0.5, cell_width=64)
    assert every["columns"] == 2                                  # 1 本目の長さ（1 秒）で 0・0.5 秒
    with pytest.raises(PipelineError, match="--labels の数"):
        sheet.build_rows([a, b], tmp_path / "bad.png", at=[0.1], labels=["one"])
    with pytest.raises(PipelineError, match="時刻"):
        sheet.build_rows([a, b], tmp_path / "bad.png")


def test_side_by_side_video_lines_up_the_times(tmp_path):
    a = _clip(tmp_path / "a.mp4", 24, 24, (64, 48), 200)
    b = _clip(tmp_path / "b.mp4", 9, 12, (32, 24), 40, audio=False)     # 12 fps・0.75 秒・半分の大きさ
    result = sheet.side_by_side([a, b], tmp_path / "side.mp4", labels=None, audio=1, crf=10)
    assert result["size"] == [32 + 32, 24] and result["fps"] == 24 and result["frames"] == 18 and result["audio"] == 1
    info = video.describe(tmp_path / "side.mp4")
    decoded = list(video.frames(tmp_path / "side.mp4", None, info))
    assert len(decoded) == 18
    _, frame = decoded[10]
    left, right = frame[12, 16].astype(int), frame[12, 32 + 16].astype(int)
    assert abs(left[0] - 200) < 12 and abs(left[1] - 100) < 12     # 1 本目のコマ 10
    assert abs(right[0] - 40) < 12 and abs(right[1] - 50) < 12     # 2 本目の時刻 10/24 秒 → コマ 5
    record = json.loads((tmp_path / "side.json").read_text(encoding="utf-8"))
    assert record["frames"] == 18 and [p["size"] for p in record["panels"]] == [[32, 24], [32, 24]]   # 低い方の高さにそろえる
    quiet = sheet.side_by_side([b, a], tmp_path / "quiet.mp4", audio=0, labels=["b", "a"])
    assert quiet["audio"] == 0
    with pytest.raises(PipelineError, match="音がありません"):
        sheet.side_by_side([b, a], tmp_path / "noaudio.mp4", audio=1)
    with pytest.raises(PipelineError, match="2 本以上"):
        sheet.side_by_side([a], tmp_path / "one.mp4")
    with pytest.raises(PipelineError, match=".mp4"):
        sheet.side_by_side([a, b], tmp_path / "side.png")


def test_a_short_audio_track_is_padded_to_the_video(tmp_path):
    from mv_pipeline.fx import probe
    a = _clip(tmp_path / "a.mp4", 24, 24, (32, 24), 200, audio_s=0.5)     # 1 秒の絵に 0.5 秒の音
    b = _clip(tmp_path / "b.mp4", 24, 24, (32, 24), 40, audio=False)
    result = sheet.side_by_side([a, b], tmp_path / "side.mp4", audio=1)
    checks = probe.check_video(tmp_path / "side.mp4", frames=24, fps=24, audio=True, audio_s=1.0, bt709=True)
    assert result["frames"] == 24 and checks["pass"], checks["failures"]


def test_rows_keep_the_last_half_frame_inside_each_video(tmp_path):
    a = _clip(tmp_path / "a.mp4", 12, 12, (32, 24), 200)
    b = _clip(tmp_path / "b.mp4", 12, 12, (32, 24), 40)
    result = sheet.build_rows([a, b], tmp_path / "rows.png", at=[0.99], cell_width=32)        # 最後のコマ（11）の後半
    record = json.loads((tmp_path / "rows.json").read_text(encoding="utf-8"))
    assert result["missing"] == 0 and [c["frame"] for c in record["cells"]] == [11, 11]
    late = sheet.build_rows([a, b], tmp_path / "late.png", at=[0.5, 1.2], cell_width=32)     # 動画の外の時刻は今までどおり黒いセル
    assert late["missing"] == 2


def test_side_by_side_keeps_the_audio_without_fades(tmp_path, monkeypatch):
    a = _clip(tmp_path / "a.mp4", 12, 12, (32, 24), 200)
    b = _clip(tmp_path / "b.mp4", 12, 12, (32, 24), 40, audio=False)
    seen = {}
    real = encode.write_video

    def spy(out, frames, size, fps, crf, n_frames, audio=None, log_path=None):
        seen["filter"] = encode.audio_filter(audio)
        return real(out, frames, size, fps, crf, n_frames, audio, log_path)
    monkeypatch.setattr(encode, "write_video", spy)
    sheet.side_by_side([a, b], tmp_path / "side.mp4", audio=1)
    assert seen["filter"] == "anull"                                  # 選んだ動画の音に、明けも暗転も掛けない


def _variable_rate(tmp_path):
    """コマ i の色が (40, 6·i, 0) の 40 コマ・2 秒の可変フレームレートの動画。0〜0.9 秒は 10 fps（コマ 0〜9）、1 秒からは 30 fps（コマ 10〜39）。
    平均の fps（ffmpeg の情報）では、コマ番号 = 時刻 × fps にならない。"""
    even = _clip(tmp_path / "even.mp4", 40, 30, (32, 24), 40, audio=False, step=6)
    path = tmp_path / "variable.mp4"
    subprocess.run([media.ffmpeg(), "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(even),
                    "-vf", "setpts='if(lt(N,10),N/10,1+(N-10)/30)/TB'", "-fps_mode", "vfr", "-c:v", "libx264", "-crf", "10",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    info = video.describe(path)
    assert not 29 < info["fps"] < 31 and not 9 < info["fps"] < 11       # 平均の fps（どちらの区間とも違う）
    return path, info


def test_variable_frame_rate_videos_line_up_by_time(tmp_path):
    vfr, info = _variable_rate(tmp_path)
    ref = _clip(tmp_path / "ref.mp4", 60, 30, (32, 24), 200, step=4)        # 2 秒・30 fps
    result = sheet.side_by_side([ref, vfr], tmp_path / "side.mp4", audio=1)
    assert result["frames"] == 60
    decoded = list(video.frames(tmp_path / "side.mp4", None, video.describe(tmp_path / "side.mp4")))
    for i, shown in ((15, 5), (45, 25)):                                    # 0.5 秒はコマ 5（10 fps の区間）、1.5 秒はコマ 25（30 fps の区間）
        left, right = decoded[i][1][12, 16].astype(int), decoded[i][1][12, 32 + 16].astype(int)
        assert abs(left[1] - 4 * i) < 4 and abs(right[1] - 6 * shown) < 4, (i, left, right)
    record = json.loads((tmp_path / "side.json").read_text(encoding="utf-8"))
    assert [p["read_frames"] for p in record["panels"]] == [60, 60] and record["panels"][1]["frames"] == 40
    sheet.build_rows([ref, vfr], tmp_path / "rows.png", at=[0.5, 1.5], cell_width=32)
    record = json.loads((tmp_path / "rows.json").read_text(encoding="utf-8"))
    raw = video.grab(vfr, [5, 25], info, total=40)                         # 復号した順のコマ 5・25（その時刻に映っているコマ）
    cells = [c for c in record["cells"] if c["row"] == 1]
    assert [c["sha256"] for c in cells] == [hashlib.sha256(np.ascontiguousarray(raw[k]).tobytes()).hexdigest() for k in (5, 25)]
    assert record["rows"][1]["read"]["frames"] >= 37 and record["rows"][0]["read"] == {"rate": "30", "frames": 60}


# ---- 段で並べたシートの切り出し（--with と --crop） ------------------------------------------------

def _plane(size, i, tag):
    """画素 (x, y) の値が (x, y, tag + 16·i) のコマ。場所もコマ番号も、どの段かも画素値で読める（幅・高さは 256 未満）。"""
    width, height = size
    y, x = np.mgrid[0:height, 0:width]
    return np.stack([x, y, np.full_like(x, tag + 16 * i)], axis=2).astype(np.uint8)


def _planes(folder, size, tag, frames=4):
    """_plane の不透明な連番（PNG。符号化で画素が変わらない）。"""
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(frames):
        Image.fromarray(_plane(size, i, tag), "RGB").save(folder / f"f_{i:04d}.png")
    return folder


def _row_pictures(path, record, sizes):
    """段で並べたシートの各セルの絵（字の帯の下）を、cells の順に返す。sizes は段ごとの絵の (幅, 高さ)。
    セルは左上に寄せて置かれ、字の帯の高さは絵の大きさで変わるので、帯の高さはセルの中から絵の高さを引いて求めずに探す。"""
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"))
    rows, columns = len(record["rows"]), record["columns"]
    cell_h, cell_w = pixels.shape[0] // rows, pixels.shape[1] // columns
    column = {t: k for k, t in enumerate(record["times"])}
    found = []
    for item in record["cells"]:
        width, height = sizes[item["row"]]
        top, left = item["row"] * cell_h, column[item["t"]] * cell_w
        found.append((pixels[top:top + cell_h, left:left + width], height))
    return found


def _band_of(cell, height, expected):
    """セルの上から、絵が 1 画素も違わずに始まる行（= 字の帯の高さ）。見つからなければ None。"""
    for band in range(1, cell.shape[0] - height + 1):
        if np.array_equal(cell[band:band + height], expected):
            return band
    return None


def test_rows_crop_keeps_every_pixel_of_the_region(tmp_path):
    a = _planes(tmp_path / "a", (64, 48), 0)
    b = _planes(tmp_path / "b", (64, 48), 100)
    box = [16, 12, 48, 36]
    result = sheet.build_rows([a, b], tmp_path / "rows.png", at=[0.25, 0.5], fps=4, labels=["a", "b"], crop=(0.25, 0.25, 0.75, 0.75))
    record = json.loads((tmp_path / "rows.json").read_text(encoding="utf-8"))
    assert result["rows"] == 2 and result["columns"] == 2 and result["missing"] == 0 and result["size"][0] == 2 * 32     # 縮めない（絵の幅 32）
    assert record["crop"] == {"units": "norm", "box": [0.25, 0.25, 0.75, 0.75], "pixels": [box, box], "native": True}
    assert [(c["row"], c["frame"], c["crop"]) for c in record["cells"]] == [(0, 1, box), (0, 2, box), (1, 1, box), (1, 2, box)]
    bands = set()
    for (cell, height), item in zip(_row_pictures(tmp_path / "rows.png", record, [(32, 24), (32, 24)]), record["cells"]):
        expected = _plane((64, 48), item["frame"], 100 * item["row"])[12:36, 16:48]
        band = _band_of(cell, height, expected)
        assert band is not None, item                                   # 上の段も下の段も、元のコマの同じ範囲と 1 画素も違わない（字が掛からない）
        assert band + height == cell.shape[0]                           # 絵はセルの下の端まで（帯の下がそのまま絵）
        bands.add(band)
    assert len(bands) == 1
    # コマの sha256 は切り出す前のコマ全体（連番はファイル）。crop を使わない呼び出しは、今までどおり crop の項目を足さない
    files = {(row, i): hashlib.sha256((folder / f"f_{i:04d}.png").read_bytes()).hexdigest() for row, folder in enumerate((a, b)) for i in (1, 2)}
    assert [c["sha256"] for c in record["cells"]] == [files[c["row"], c["frame"]] for c in record["cells"]]
    sheet.build_rows([a, b], tmp_path / "plain.png", at=[0.25, 0.5], fps=4, labels=["a", "b"], cell_width=64)
    plain = json.loads((tmp_path / "plain.json").read_text(encoding="utf-8"))
    assert "crop" not in plain and all("crop" not in c for c in plain["cells"]) and "crop" not in plain["note"]
    assert [c["sha256"] for c in plain["cells"]] == [c["sha256"] for c in record["cells"]]


def test_rows_crop_compares_sources_of_different_sizes(tmp_path):
    small = _planes(tmp_path / "small", (64, 48), 0)
    large = _planes(tmp_path / "large", (96, 72), 100)
    result = sheet.build_rows([small, large], tmp_path / "rows.png", at=[0.5], fps=4, crop=(0.25, 0.25, 0.75, 0.75), units="norm")
    record = json.loads((tmp_path / "rows.json").read_text(encoding="utf-8"))
    boxes = [[16, 12, 48, 36], [24, 18, 72, 54]]                        # 同じ割合の範囲を、段ごとの大きさで画素にする
    assert record["crop"]["pixels"] == boxes and record["crop"]["native"] is True and [c["crop"] for c in record["cells"]] == boxes
    assert result["size"][0] == 48                                      # 幅は広い方の段（狭い段は左に寄せ、右は黒）
    pictures = _row_pictures(tmp_path / "rows.png", record, [(32, 24), (48, 36)])
    for (cell, height), item, size, box in zip(pictures, record["cells"], ((64, 48), (96, 72)), boxes):
        expected = _plane(size, 2, 100 * item["row"])[box[1]:box[3], box[0]:box[2]]
        assert _band_of(cell, height, expected) is not None, item       # 大きさの違う段も、それぞれ原寸で 1 画素も違わない
    with Image.open(tmp_path / "rows.png") as image:
        pixels = np.asarray(image.convert("RGB"))
    assert not pixels[:pixels.shape[0] // 2, 32:].any()                  # 狭い段の右の余白は黒
    # 画素で指定して、小さい方の外に出る範囲は、何も書く前に止める
    before = sorted(p.name for p in tmp_path.iterdir())
    with pytest.raises(PipelineError, match="--crop"):
        sheet.build_rows([small, large], tmp_path / "bad.png", at=[0.5], fps=4, crop=(0, 0, 80, 40), units="px")
    with pytest.raises(PipelineError, match="--crop"):
        sheet.build_rows([large, small], tmp_path / "bad.png", at=[0.5], fps=4, crop=(0, 0, 80, 40), units="px")     # 2 段目だけ外でも止める
    with pytest.raises(PipelineError, match="--units"):
        sheet.build_rows([small, large], tmp_path / "bad.png", at=[0.5], fps=4, crop=(0, 0, 1, 1), units="percent")
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    sheet.build_rows([small, large], tmp_path / "px.png", at=[0.5], fps=4, crop=(0, 0, 64, 40), units="px")          # どちらにも入る画素の範囲は通る
    assert json.loads((tmp_path / "px.json").read_text(encoding="utf-8"))["crop"]["pixels"] == [[0, 0, 64, 40]] * 2


def test_cli_rows_take_the_crop_but_not_the_events(tmp_path):
    a = _planes(tmp_path / "a", (64, 48), 0)
    b = _planes(tmp_path / "b", (64, 48), 100)
    code, result, err = run_cli("sheet", a, "--with", b, "--out", tmp_path / "rows.png", "--at", "0.25", "--fps", "4", "--labels", "a,b",
                                "--crop", "16", "12", "48", "36", "--units", "px", "--cell-width", "64")
    assert code == 0, err
    record = json.loads((tmp_path / "rows.json").read_text(encoding="utf-8"))
    assert result["rows"] == 2 and result["size"][0] == 64
    assert record["crop"] == {"units": "px", "box": [16.0, 12.0, 48.0, 36.0], "pixels": [[16, 12, 48, 36]] * 2, "native": False}
    for (cell, height), item in zip(_row_pictures(tmp_path / "rows.png", record, [(64, 48), (64, 48)]), record["cells"]):
        expected = np.repeat(np.repeat(_plane((64, 48), 1, 100 * item["row"])[12:36, 16:48], 2, axis=0), 2, axis=1)
        assert _band_of(cell, height, expected) is not None, item       # --cell-width で 2 倍に広げた同じ範囲（字は掛からない）
    events = tmp_path / "timeline.json"
    events.write_text(json.dumps({"fps": 4, "lyrics": [{"start": 0.25, "text": "a"}]}), encoding="utf-8")
    code, _, err = run_cli("sheet", a, "--with", b, "--out", tmp_path / "events.png", "--events", events, "--fps", "4")
    assert code == 1 and "--events" in err and "--crop" not in err and not (tmp_path / "events.png").exists()
    code, _, err = run_cli("sheet", a, "--with", b, "--out", tmp_path / "side.mp4", "--crop", "0", "0", "1", "1", "--fps", "4")
    assert code == 1 and "--crop" in err and not (tmp_path / "side.mp4").exists()                    # 並べた動画では今までどおり使えない
