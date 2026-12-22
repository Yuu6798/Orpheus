"""完成動画から明滅を測る（`mv gate flashes`。計数の検証範囲は docs/gate.md）。timeline は要らず、完成した動画 1 本だけに掛けられる。

    mv gate flashes VIDEO [--out DIR] [--delta 0.10] [--max-per-s 3] [--area] [--dark-below 0.80] [--read native] [--matrix tag]

hooks で足した光は timeline に載らないので、描き終えた動画そのものから数える。機械で測れる数字だけを出し、
**規格への適合を判定するものではない**（既定値は広く使われている目安に合わせた仮の値。docs/gate.md）。

測り方:
  1. コマを小さく読む（幅 READ_WIDTH 画素までの面積平均。色の行列はタグによらず BT.709 として読む。読み手は inspection.video）。
     コマの間隔が一定でない動画（可変フレームレート。ffmpeg の情報の平均 fps と基準 tbr が違うもの）は、ffmpeg の fps フィルタで
     基準のフレームレートに揃えた一定の間隔のコマにしてから測る（1 秒の窓 = fps コマ、にするため。コマ番号は揃えた後のもの）。
     平均のフレームレートに揃えると、コマの詰まった区間の光が落ちるので使わない。基準が読めない・MAX_RATE を超えるときは、測らずに止まる。
  2. コマごとの明るさ = 線形の相対輝度。表示の値を sRGB の伝達特性で線形に戻し（fx.color.to_linear。fx・dance の合成と同じ式）、
     0.2126 R + 0.7152 G + 0.0722 B を画面全体で平均する（0〜1）。delta はこの値に対するしきい値。
  3. 変化 = 明るさが、直前の極値（山か谷）から delta 以上離れること（しきい値つきのジグザグ）。離れたコマで 1 つの変化とし、
     向きを反転して次の極値を追う。変化の時刻はしきい値を越えたコマ。上がりと下がりは必ず交互になる。
     数コマかけた上がりも、ゆっくり消える光の戻りも、合計が delta に達したコマで 1 つの変化になる。delta 未満の揺れは変化にしない。
  4. 明滅 = 隣り合う 2 つの変化（暗 → 明 → 暗、または明 → 暗 → 明）で、コマの差が 1 秒未満の組。前から順に、重ならないように
     組にする。片方向だけの変化（場面の切り替え・単調なフェード）や、1 秒以上離れた 2 つの変化は明滅にしない。
  5. 1 秒の窓の回数 = その 1 秒の明るさだけに 3 を掛け直し、隣り合う 2 つの変化を前から組にした数。窓の前の明るさは使わない。
     窓の前にある変化（場面の切り替えなど）が、窓の中の上がりを吸収したり、組を 1 つずつずらしたりして、回数を減らさないため
     （動画全体で取った変化・明滅の一覧と、数や区切りが違うことがある）。窓は 1 コマずつずらして全部見る。
     どの窓でも最大の回数が max_per_s を超えたら status は fail（終了コード 1）。

出力（既定は動画の隣の `<動画の名前>_flash_report/`）は flash_report.json: 動画の sha256・fps・コマ数、測り方、しきい値、変化の一覧、
明滅の一覧、どの 1 秒の窓でも最大何回か、最も多い窓。同じ動画と同じしきい値なら同じ報告になる（時刻や絶対パスは書かない）。

既定で測らないもの: 画面の一部だけの明滅（全体の平均に薄まる）、色（赤）の明滅、暗い側の明るさの条件（目安にある「暗い方が
一定より暗いときだけ数える」）。--area を付けると、これらを追加で測る（gate/flash_area.py）。cv2 は使わない（numpy・Pillow・ffmpeg）。

読み方の選択（既定は今までどおり。報告の read に残る）:
  - read native: 縮めずに原寸で読み、画素ごとに線形へ戻してから平均する。既定は表示の値のまま幅 READ_WIDTH へ縮めてから戻すので、細かい
    明暗のある絵で少し暗く出る（原寸では時刻が数コマずれることがある）。1080p で数倍の時間がかかる。
  - matrix tag: 動画の色の行列のタグに従う（タグが無ければ BT.709）。既定はタグによらず BT.709。
"""
import math
import re
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np

from ..fx.color import to_linear
from ..inspection import video
from ..io import PipelineError, atomic_json, run_captured, sha256
from ..media import ffmpeg

SCHEMA = "gate-flash-report/0.1"
REPORT_NAME = "flash_report.json"
DEFAULTS = {"delta": 0.10, "max_per_s": 3}   # 仮の値（1 秒間に 3 回を超えない・変化は最大の明るさの 10%）。規格の判定ではない
WINDOW_S = 1.0
READ_WIDTH = 320                             # 読む幅（画素。元より大きくしない）。画面全体の平均だけを使うので小さく読む
READ_MATRIX = "bt709"
TRANSFER = "srgb"                            # 表示の値を線形に戻す式（fx.color.to_linear）
LUMA = (0.2126, 0.7152, 0.0722)              # BT.709 / sRGB の原色の相対輝度の係数（線形の値に掛ける）
MAX_RATE = 240.0                             # 可変フレームレートの動画を揃える先の上限（fps）。これを超える基準は測らずに止める
EPS = 1e-9
_VIDEO_LINE = re.compile(r"Stream #\d+:\d+[^\n]*?: Video: [^\n]*")
_BASE_RATE = re.compile(r"(\d+(?:\.\d+)?)(k?) tbr")
NOTE = "機械で測った回数の報告です。規格への適合を判定するものではありません（画面の一部・色の明滅と、暗い側の明るさの条件は見ていません）。"
AREA_NOTE = "機械で測った回数の報告です。規格への適合を判定するものではありません（画面の一部・赤・暗い側の条件は area の欄。仮定は area.note）。"
READS, MATRICES = ("shrunk", "native"), ("bt709", "tag")
EXTRAS = {"area": False, "dark_below": 0.80, "read": "shrunk", "matrix": "bt709"}      # 書いたときだけ settings に現れる


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise PipelineError(f"{name} は数値にしてください: {value!r}")
    return value


def settings(value=None, where="flash"):
    """{"delta", "max_per_s"}。無い欄は DEFAULTS。知らない欄・範囲の外はエラー（打ち間違いを既定値で通さない）。"""
    value = {} if value is None else value
    if not isinstance(value, dict):
        raise PipelineError(f'{where} は {{"delta": 0.10, "max_per_s": 3}} の形にしてください（既定値で測るなら {{}}）: {value!r}')
    unknown = sorted(set(value) - set(DEFAULTS) - set(EXTRAS))
    if unknown:
        raise PipelineError(f"{where} に知らない欄があります: {', '.join(unknown)}（使えるのは {'・'.join([*DEFAULTS, *EXTRAS])}）")
    delta = float(_number(value.get("delta", DEFAULTS["delta"]), f"{where} の delta"))
    limit = _number(value.get("max_per_s", DEFAULTS["max_per_s"]), f"{where} の max_per_s")
    if not 0 < delta <= 1:
        raise PipelineError(f"{where} の delta は 0 より大きく 1 以下にしてください（明るさは 0〜1）: {delta:g}")
    if limit < 0:
        raise PipelineError(f"{where} の max_per_s は 0 以上にしてください: {limit:g}")
    extras = {key: value[key] for key in EXTRAS if key in value and value[key] != EXTRAS[key]}
    if not isinstance(extras.get("area", False), bool):
        raise PipelineError(f"{where} の area は true か false にしてください: {value['area']!r}")
    if not 0 < _number(extras.get("dark_below", 1), f"{where} の dark_below") <= 1:
        raise PipelineError(f"{where} の dark_below は 0 より大きく 1 以下にしてください: {value['dark_below']!r}")
    for key, allowed in (("read", READS), ("matrix", MATRICES)):
        if key in value and value[key] not in allowed:
            raise PipelineError(f"{where} の {key} は {' か '.join(allowed)} にしてください: {value[key]!r}")
    if "dark_below" in extras and not extras.get("area"):
        raise PipelineError(f"{where} の dark_below は area と一緒に使ってください（全画面の回数には効きません）")
    return {"delta": delta, "max_per_s": int(limit) if float(limit).is_integer() else float(limit), **extras}


def base_rate(path):
    """基準のフレームレート（ffmpeg の情報の出力の、最初の映像の行の tbr）。全部のコマの時刻を表せるいちばん低いフレームレートの見積もりで、
    コマの間隔が一定の動画では平均（fps）と同じになる。読めなければ None。"""
    run = run_captured([ffmpeg(), "-hide_banner", "-nostdin", "-i", str(path)], default_timeout=120)
    line = _VIDEO_LINE.search(run.stderr)
    found = _BASE_RATE.search(line[0]) if line else None
    return float(found[1]) * (1000.0 if found[2] else 1.0) if found else None


def exact_rate(rate):
    """ffmpeg の表示（小数 2 桁）のフレームレート → fps フィルタに渡す式と、その値。29.97 は 30000/1001、23.98 は 24000/1001 に戻す
    （表示の値のまま揃えると、数分に 1 コマずれる）。整数はそのまま。ほかは表示の値のまま。"""
    whole = round(rate)
    if abs(rate - whole) < 0.005:
        return str(whole), float(whole)
    ntsc = round(rate * 1.001)
    if abs(ntsc * 1000 / 1001 - rate) <= 0.006:
        return f"{ntsc * 1000}/1001", ntsc * 1000 / 1001
    return f"{rate:g}", float(rate)


def even_rate(path, info):
    """(fps フィルタに渡す式, 読むコマのフレームレート, 基準)。コマの間隔が一定の動画は (None, 平均の fps, 基準) で、復号したコマをそのまま読む。
    一定でない動画は、コマの番号を時刻に直せるように基準のフレームレートに揃えて読む（揃えられないときは PipelineError）。"""
    base = base_rate(path)
    if base is None or abs(base - info["fps"]) < 0.005:
        return None, float(info["fps"]), base
    if max(base, info["fps"]) > MAX_RATE:
        raise PipelineError(f"コマの間隔が一定でない動画（平均 {info['fps']:g} fps・基準 {base:g} fps）で、基準が {MAX_RATE:g} fps を超えるので、"
                            f"一定の間隔のコマに揃えて測れません。一定のフレームレートに変換してから測ってください: {Path(path).name}")
    return *exact_rate(max(base, info["fps"])), base


def read_levels(path, native=False, matrix=READ_MATRIX, cells=None):
    """(コマごとの明るさ = 線形の相対輝度 0〜1 の list, 動画の情報, 読んだ大きさ)。

    情報は inspection.video.describe の形に、base_fps（基準のフレームレート）・read_fps（測ったコマのフレームレート）・resampled
    （一定の間隔のコマに揃えたか）を足したもの。コマの間隔が一定の動画（平均と基準が同じ）は、復号したコマをそのまま測る。
    違う動画は、基準のフレームレートに揃えてから測る（揃えられないときは PipelineError）。
    縮めたコマの画素ごとに線形へ戻してから平均する（平均してから戻すと、明暗のある絵で暗く出る）。native なら縮めずに読む。
    matrix は色の行列（"tag" なら動画のタグ。無ければ BT.709）。cells（flash_area.Cells）を渡すと、同じコマのます目の平均もためる。"""
    path = Path(path)
    if video.is_image(path):
        raise PipelineError(f"動画を指定してください（画像は測れません）: {path.name}")
    info = video.describe(path)
    step, rate, base = even_rate(path, info)
    size = video.even_size(info["width"], info["height"], READ_WIDTH)
    if native:
        size = info["width"], info["height"]
    if matrix == "tag":
        matrix = info["matrix"] or READ_MATRIX
    weights = np.array(LUMA)
    levels = []
    for _, frame in video.frames(path, None if native else size, {**info, "matrix": matrix}, fps=step):
        linear = to_linear(frame)
        levels.append(float(linear.reshape(-1, 3).mean(axis=0, dtype=np.float64) @ weights))
        if cells is not None:
            cells.add(linear)
    if not levels:
        raise PipelineError(f"動画のコマを 1 つも読めません: {path.name}")
    return levels, {**info, "base_fps": base, "read_fps": rate, "resampled": step is not None}, size


_Change = TypedDict("_Change", {
    "frame": int, "direction": str, "from": float, "from_frame": int,
    "to": NotRequired[float], "to_frame": NotRequired[int], "amount": NotRequired[float],
})


def find_changes(levels, delta):
    """変化の一覧 [{"frame", "direction", "from", "from_frame", "to", "to_frame", "amount"}]。上がりと下がりが必ず交互に並ぶ。

    直前の極値（山か谷）から delta 以上離れたコマで 1 つの変化とし、向きを反転して次の極値を追う（しきい値つきのジグザグ）。
    最初の変化までは、それまでの最小と最大の両方を極値として見る。
      frame       しきい値を越えたコマ（変化の時刻）
      from, from_frame   離れる前の極値と、そのコマ（同じ値が続くときは最後のコマ）
      to, to_frame       変化の後に着いた極値と、そのコマ（次の変化の from。最後の変化は動画の終わりまでの極値）
      amount      from と to の差（山から谷まで。delta 以上）"""
    changes: list[_Change] = []
    low = high = extreme = 0       # 最初の変化まで: これまでの最小・最大のコマ。その後: 追っている極値のコマ
    direction = None
    for index in range(1, len(levels)):
        level = levels[index]
        if direction is None:
            low = index if level <= levels[low] else low
            high = index if level >= levels[high] else high
            if level - levels[low] >= delta - EPS:
                start, direction = low, "up"
            elif levels[high] - level >= delta - EPS:
                start, direction = high, "down"
            else:
                continue
        elif direction == "up":
            if level >= levels[extreme]:
                extreme = index
                continue
            if levels[extreme] - level < delta - EPS:
                continue
            start, direction = extreme, "down"
        else:
            if level <= levels[extreme]:
                extreme = index
                continue
            if level - levels[extreme] < delta - EPS:
                continue
            start, direction = extreme, "up"
        changes.append({"frame": index, "direction": direction, "from": levels[start], "from_frame": start})
        extreme = index
    # 着いた極値は、次の変化が離れた極値。最後の変化は、動画の終わりまで追った極値
    ends = [(c["from"], c["from_frame"]) for c in changes[1:]] + ([(levels[extreme], extreme)] if changes else [])
    for change, (level, frame) in zip(changes, ends):
        change["to"], change["to_frame"], change["amount"] = level, frame, abs(level - change["from"])
    return changes


def pair(changes, span):
    """明滅の組 [(i, j)]（changes の添字）。隣り合う 2 つが反対向きで、コマの差が span 未満なら 1 組。

    前から順に、重ならないように取る（隣どうしの組を最も多く取る取り方になる）。find_changes の変化は向きが交互なので、
    向きの条件で外れるのは手で作った一覧だけ。"""
    pairs, index = [], 0
    while index + 1 < len(changes):
        first, second = changes[index], changes[index + 1]
        if first["direction"] != second["direction"] and second["frame"] - first["frame"] < span - EPS:
            pairs.append((index, index + 1))
            index += 2
        else:
            index += 1
    return pairs


def _window_change_frames(levels, lo, hi, delta):
    """levels[lo:hi] の中の変化フレーム（絶対番号）だけを辞書生成なしで返す。"""
    thresh = delta - EPS
    n = hi - lo
    if n < 2:
        return []
    first_val = levels[lo]
    low_val = high_val = first_val
    direction = 0          # 0: None, 1: up, -1: down
    ext_val = first_val
    out = []
    for idx in range(lo + 1, hi):
        level = levels[idx]
        if direction == 0:
            if level <= low_val:
                low_val = level
            if level >= high_val:
                high_val = level
            if level - low_val >= thresh:
                direction = 1
                ext_val = level
                out.append(idx)
            elif high_val - level >= thresh:
                direction = -1
                ext_val = level
                out.append(idx)
        elif direction == 1:
            if level >= ext_val:
                ext_val = level
            elif ext_val - level >= thresh:
                direction = -1
                ext_val = level
                out.append(idx)
        else:
            if level <= ext_val:
                ext_val = level
            elif level - ext_val >= thresh:
                direction = 1
                ext_val = level
                out.append(idx)
    return out


def busiest(levels, delta, span):
    """(最大の回数, その窓の最初のコマ | None, その窓で数えた組 [(コマ, コマ)], その窓の変化の数)。

    1 秒の窓は、コマ s への変わり目から span コマ未満の変わり目まで（明るさはコマ s - 1 から読む）。窓ごとに、その中の
    明るさだけに find_changes を掛け直して、変化を前から 2 つずつ組にする（窓の中の変化は交互で、どの 2 つも 1 秒未満）。
    動画全体の変化の一覧から数えると、窓の前の上がり（明るい場面への切り替え）に窓の中の光の上がりが吸収されたり、組が
    1 つずつずれたりして、回数が減る。窓は 1 コマずつずらして全部見る。同じ回数なら早い窓で、その最初の変化を保ったまま
    いちばん遅く始まる窓（最初の変化に寄せた窓）を返す。"""
    reach = max(1, math.ceil(span - EPS))          # 1 つの窓に入る変わり目の数
    n = len(levels)
    best, running = (0, None, [], 0), False
    thresh = delta - EPS
    for start in range(1, n):
        hi = start + reach if start + reach < n else n
        win = levels[start - 1:hi]
        if max(win) - min(win) < thresh:
            running = False
            continue
        frames = _window_change_frames(levels, start - 1, hi, delta)
        count = len(frames) // 2
        if count > best[0] or (running and count == best[0] and frames[0] == best[2][0][0]):
            best, running = (count, start, [(frames[i], frames[i + 1]) for i in range(0, 2 * count, 2)], len(frames)), True
        else:
            running = False
    return best


def _seconds(frame, fps):
    return round(frame / fps, 4)


def measure(path, delta=DEFAULTS["delta"], max_per_s=DEFAULTS["max_per_s"], **extras):
    """動画 1 本を測って報告（flash_report.json の中身）を返す。ファイルは書かない。extras は EXTRAS の欄。"""
    path = Path(path)
    limits = settings({"delta": delta, "max_per_s": max_per_s, **extras}, "明滅のしきい値")
    chosen = {**EXTRAS, **{key: limits.pop(key) for key in EXTRAS if key in limits}}
    native, cells = chosen["read"] == "native", None
    if chosen["area"]:
        from . import flash_area
        cells = flash_area.Cells()
    levels, info, size = read_levels(path, native, chosen["matrix"], cells)
    fps = info["read_fps"]         # 測ったコマのフレームレート（揃えたときは揃えた先）。コマ番号・秒・1 秒の窓はこれで数える
    span = fps * WINDOW_S
    changes = find_changes(levels, limits["delta"])
    pairs = pair(changes, span)
    top, start, window_pairs, window_changes = busiest(levels, limits["delta"], span)
    rows = [{"frame": c["frame"], "t": _seconds(c["frame"], fps), "direction": c["direction"], "amount": round(c["amount"], 4),
             "from": round(c["from"], 4), "from_frame": c["from_frame"], "to": round(c["to"], 4), "to_frame": c["to_frame"]} for c in changes]
    flashes = [{"frame": changes[a]["frame"], "t": _seconds(changes[a]["frame"], fps),
                "return_frame": changes[b]["frame"], "return_t": _seconds(changes[b]["frame"], fps),
                "order": f"{changes[a]['direction']}_{changes[b]['direction']}",
                "amount": round(min(changes[a]["amount"], changes[b]["amount"]), 4)} for a, b in pairs]
    window = None
    if start is not None:
        window = {"start_frame": start, "start_t": _seconds(start, fps), "end_t": round(_seconds(start, fps) + WINDOW_S, 4),
                  "flashes": top, "changes": window_changes, "pairs": [list(item) for item in window_pairs]}
    ups = sum(1 for c in changes if c["direction"] == "up")
    area = None if cells is None else flash_area.measure(cells, fps, limits["delta"], chosen["dark_below"], limits["max_per_s"])
    matrix = READ_MATRIX if chosen["matrix"] != "tag" else info["matrix"] or READ_MATRIX
    failed = top > limits["max_per_s"] or (area is not None and area["status"] == "fail")
    return {
        "schema_version": SCHEMA,
        "video": {"name": path.name, "sha256": sha256(path), "fps": float(info["fps"]), "base_fps": info["base_fps"], "frames": len(levels),
                  "size": [info["width"], info["height"]], "matrix_tag": info["matrix"]},
        # fps は測ったコマのフレームレート。resampled が true なら、コマの間隔が一定でない動画を fps フィルタでこの fps に揃えて測った
        # （video.frames・コマ番号・秒は揃えた後のもの）
        "read": {"size": list(size), "fps": round(fps, 6), "resampled": info["resampled"],
                 "matrix": matrix, "transfer": TRANSFER, "weights": list(LUMA),
                 "brightness": "relative_luminance",    # 表示の値を線形に戻した 0.2126 R + 0.7152 G + 0.0722 B の画面平均（0〜1）
                 "change": "delta_from_last_extremum",  # 直前の極値（山か谷）から delta 以上離れたコマで 1 つの変化
                 "window": "recounted_from_its_own_frames"},   # 1 秒の窓の回数は、その窓の明るさだけで変化を取り直して数える
        "thresholds": {**limits, "window_s": WINDOW_S},
        "counts": {"changes": len(changes), "up": ups, "down": len(changes) - ups, "flashes": len(flashes),
                   "unpaired_changes": len(changes) - 2 * len(flashes)},
        "changes": rows,
        "flashes": flashes,
        "max_per_window": top,
        "busiest_window": window,
        **({} if area is None else {"area": area}),
        "status": "fail" if failed else "pass",
        "note": NOTE if area is None else AREA_NOTE,
    }


def write(report, out):
    """報告を out/flash_report.json に書いて、そのパスを返す。"""
    target = Path(out) / REPORT_NAME
    atomic_json(target, report)
    return target


def run(path, out=None, delta=DEFAULTS["delta"], max_per_s=DEFAULTS["max_per_s"], **extras):
    """`mv gate flashes`: 測って flash_report.json を書く。(報告, 出力フォルダ)。"""
    path = Path(path).resolve()
    report = measure(path, delta, max_per_s, **extras)
    out = Path(out) if out else path.with_name(f"{path.stem}_flash_report")
    write(report, out)
    return report, out


def _area_text(report):
    if "area" not in report:
        return ""
    return f"。画面の一部 {report['area']['brightness']['max_per_window']} 回・赤 {report['area']['red']['max_per_window']} 回"


def brief(report, out):
    """stdout に出す 1 行の要約（--brief）。"""
    return (f"flashes {report['status']}: {report['counts']['flashes']} 回（1 秒に最大 {report['max_per_window']} 回。"
            f"上限 {report['thresholds']['max_per_s']:g}{_area_text(report)}）report: {Path(out) / REPORT_NAME}")


def summary(report, out):
    """stdout に出す短い要約。"""
    return {"status": report["status"], "out": str(out), "report": str(Path(out) / REPORT_NAME),
            "frames": report["video"]["frames"], "fps": report["read"]["fps"], "resampled": report["read"]["resampled"], **report["thresholds"],
            **report["counts"], "max_per_window": report["max_per_window"], "busiest_window": report["busiest_window"],
            **({key: report[key] for key in ("area",) if key in report}),
            "note": report["note"]}
