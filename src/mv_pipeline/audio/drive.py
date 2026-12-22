"""どの設定にも使える、音で動かす値の並び（`mv audio drive`。実験的）。

    mv audio drive RECORD --track bass|mid|high|rms|onset|flux|vad|beat_pulse [--base 0] [--gain 1] …     features の記録から
    mv audio drive RECORD --track strong|onsets|beats|downbeats [--attack 0.03] [--decay 0.25] …          hits・grid・beats の記録から
        [--start 秒 --end 秒] [--threshold 0] [--power 1] [--limit LOW HIGH] [--tolerance 0.01] [--into SPEC.json --at lights.0.intensity]

`mv audio keys` は fx-shot の光 1 つの強さだけを作る。ここでは、値の並びを `[{"t": 秒, "v": 値}]` で出すだけにして、fx・dance・model3d や自前の
スクリプトのどの欄にも使えるようにする。

- 値 = base + gain × x^power。x は記録の値（threshold 以下は 0）。時刻は --start を 0 秒とする。
- 打点・拍は、attack 秒で 1（--by-strength なら強さ）まで上がり、decay 秒で 0 に戻る三角の山にする。重なる所は大きい方。
- 上の式で曲がる所には点を足す: 強さの違う山が重なって大きい方が入れ替わる所、limit の上下に届く所、power が 1 でない山の坂の途中。
- tolerance: 直線でつないだときのずれがこの値以下になる点だけを残す（0 なら間引かない）。
- --into と --at: 指定した JSON の写しの、その場所の値を、この並びで置き換えて --out に書く。場所は . 区切り（配列は番号）で、元からある欄だけ。
  その欄が並びを受け取れるかは、使う側の検査（mv fx validate など）で確かめる。元の JSON は変えない。
"""
import copy
import math
from pathlib import Path

import numpy as np

from ..io import PipelineError, read_json, same_file, sha256
from . import files

SCHEMA = "audio-drive/0.1"
FRAME_TRACKS = ("bass", "mid", "high", "rms", "onset", "flux", "vad", "beat_pulse")
EVENT_TRACKS = ("strong", "onsets", "beats", "downbeats")
BEND = 32


def _number(value, name, low=-math.inf, high=math.inf):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise PipelineError(f"{name} の値が使えません: {value!r}")
    return float(value)


def _series(record, track):
    """features の 1 本を (時刻, 値) にする。コマ i の値は、そのコマの真ん中の時刻で測ったもの。"""
    data = record.get("features") or {}
    values, fps = data.get(track), data.get("fps")
    if not isinstance(values, list) or not values or not fps:
        raise PipelineError(f"記録に {track} がありません（flux・vad は mv audio features --extra、beat_pulse は --grid が要ります）")
    shift = 0.0 if track == "beat_pulse" else 0.5           # beat_pulse はコマの頭の時刻の値
    return (np.arange(len(values)) + shift) / float(fps), np.asarray(values, float)


def _events(record, track):
    if track in ("beats", "downbeats"):
        times = record.get("beats_s" if track == "beats" else "downbeats")
        rows = [(t, 1.0) for t in times] if isinstance(times, list) else None
    else:
        hits = record.get(track)
        rows = [(hit["t"], hit["strength"]) for hit in hits] if isinstance(hits, list) else None
    if not rows:
        raise PipelineError(f"記録に {track} がありません（strong・onsets は mv audio hits、beats・downbeats は mv audio grid・beats の記録）")
    return rows


def pulses(rows, attack, decay, by_strength):
    """三角の山の並び（重なる所は大きい方）を、折れ線の点 (時刻, 値) にする。"""
    tents = [(t - attack, t, t + decay, strength if by_strength else 1.0) for t, strength in rows]
    times = {edge for a, b, c, _ in tents for edge in (a, b, c)}
    for i, (a0, b0, c0, h0) in enumerate(tents):
        for a1, b1, c1, h1 in tents[i + 1:]:
            if a1 >= c0:
                break
            down, up = h0 / (c0 - b0), h1 / (b1 - a1)                   # 前の山の下りと次の山の上りが交わる所
            cross = (h0 + b0 * down + a1 * up) / (up + down) if up + down > 0 else b1
            if max(b0, a1) < cross < min(c0, b1):
                times.add(cross)
            if h0 != h1:                                                # 強さが違えば、上りどうし・下りどうしも交わる
                rise = (h0 * a0 - h1 * a1) / (h0 - h1)
                fall = (h0 * c0 - h1 * c1) / (h0 - h1)
                times.update([rise] if a1 < rise < min(b0, b1) else [])
                times.update([fall] if max(b0, b1) < fall < c0 else [])
    at = np.array(sorted(times))
    values = np.zeros(len(at))
    for a, b, c, top in tents:
        first, last = np.searchsorted(at, a), np.searchsorted(at, c, side="right")
        values[first:last] = np.maximum(values[first:last], np.interp(at[first:last], [a, b, c], [0.0, top, 0.0]))
    return at, values


def bend(times, x, power):
    """x が直線で変わる区間に点を足し、x^power を直線でつないだときのずれを小さくする（1 区間の値の幅の約 1/100 まで）。"""
    steps = np.linspace(0, 1, BEND + 1)
    marks = np.unique(np.concatenate([steps, steps ** (1 / power)])) * max(float(np.max(x)), 1e-12)
    at, out = [times[:1]], [x[:1]]
    for t0, t1, x0, x1 in zip(times[:-1], times[1:], x[:-1], x[1:], strict=True):
        inner = marks[(marks > min(x0, x1)) & (marks < max(x0, x1))][::1 if x1 > x0 else -1]
        at += [t0 + (inner - x0) * (t1 - t0) / (x1 - x0) if len(inner) else inner, [t1]]
        out += [inner, [x1]]
    return np.concatenate(at), np.concatenate(out)


def clip(times, values, low, high):
    """上下で切る。直線が境目をまたぐ所に点を足してから切る（端の点の値だけを切ると、坂の傾きが変わる）。"""
    for edge in (low, high):
        off = values - edge
        k = np.nonzero(off[:-1] * off[1:] < 0)[0]
        times, values = (np.insert(times, k + 1, times[k] - off[k] * (times[k + 1] - times[k]) / (off[k + 1] - off[k])),
                         np.insert(values, k + 1, edge))
    return times, np.clip(values, low, high)


def thin(times, values, tolerance):
    """直線でつないだときのずれが tolerance 以下になる点だけを残す（Ramer–Douglas–Peucker。ずれは値の方向）。"""
    if tolerance <= 0 or len(times) < 3:
        return times, values
    keep, stack = {0, len(times) - 1}, [(0, len(times) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        line = values[a] + (values[b] - values[a]) * (times[a + 1:b] - times[a]) / (times[b] - times[a])
        off = np.abs(values[a + 1:b] - line)
        k = int(np.argmax(off))
        if off[k] > tolerance:
            keep.add(a + 1 + k)
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    index = sorted(keep)
    return times[index], values[index]


def place(spec, where, keys):
    """spec の写しの、where（lights.0.intensity の形）を keys に置き換える。"""
    result = copy.deepcopy(spec)
    parts, node = where.split("."), result
    for i, part in enumerate(parts):
        if isinstance(node, list) and part.isdigit() and int(part) < len(node):
            index = int(part)
        elif isinstance(node, dict) and part in node:
            index = part
        else:
            raise PipelineError(f"--at の {where} がありません（{'.'.join(parts[:i + 1])} が見つかりません）")
        if i == len(parts) - 1:
            node[index] = keys
        else:
            node = node[index]
    return result


def curve(record, track, base=0.0, gain=1.0, power=1.0, threshold=0.0, limit=None, attack=0.03, decay=0.25, by_strength=False,
          start=0.0, end=None, tolerance=0.01):
    """[{t, v}]。"""
    base, gain, start = _number(base, "--base"), _number(gain, "--gain"), _number(start, "--start", 0)
    power, threshold = _number(power, "--power", 1e-3, 100), _number(threshold, "--threshold", 0)
    attack, decay = _number(attack, "--attack", 0.001, 60), _number(decay, "--decay", 0.001, 60)
    tolerance = _number(tolerance, "--tolerance", 0)
    if track in FRAME_TRACKS:
        times, x = _series(record, track)
        x = np.where(x > threshold, x, 0.0)
    else:
        rows = [row for row in _events(record, track) if row[1] > threshold]
        times, x = pulses(rows, attack, decay, by_strength) if rows else (np.array([0.0, start + 1.0]), np.zeros(2))
    stop = float(times[-1]) if end is None else _number(end, "--end")
    if not start < stop:
        raise PipelineError(f"--start は --end（既定は記録の最後）より前にしてください（{start}, {stop}）")
    inside = (times > start) & (times < stop)
    values = np.concatenate([[np.interp(start, times, x)], x[inside], [np.interp(stop, times, x)]])
    times = np.concatenate([[start], times[inside], [stop]]) - start
    if track in EVENT_TRACKS and power != 1:
        times, values = bend(times, values, power)
    values = base + gain * values ** power
    if limit is not None:
        low, high = _number(limit[0], "--limit"), _number(limit[1], "--limit")
        if not low < high:
            raise PipelineError(f"--limit は 小さい値 大きい値 の順にしてください: {[low, high]}")
        times, values = clip(times, values, low, high)
    times, values = thin(times, values, tolerance)
    out = []
    for t, v in zip(np.round(times, 4).tolist(), np.round(values, 5).tolist()):
        if out and t <= out[-1]["t"]:                        # 丸めて同じ時刻になった点は、大きい方を残す
            out[-1]["v"] = max(out[-1]["v"], v)
        else:
            out.append({"t": t, "v": v})
    return out


def run(record_path, track, out=None, into=None, at=None, force=False, **settings):
    """`mv audio drive`。"""
    record_path = Path(record_path)
    if track not in (*FRAME_TRACKS, *EVENT_TRACKS):
        raise PipelineError(f"--track は {'・'.join((*FRAME_TRACKS, *EVENT_TRACKS))} から選んでください: {track!r}")
    if (into is None) != (at is None):
        raise PipelineError("--into と --at は一緒に使ってください")
    if not record_path.is_file():
        raise PipelineError(f"記録が見つかりません: {record_path}")
    record = read_json(record_path)
    if not isinstance(record, dict):
        raise PipelineError(f"mv audio の記録を渡してください: {record_path}")
    keys = curve(record, track, **settings)
    inputs = {same_file(record_path): "記録"}
    if into is None:
        out = Path(out) if out else record_path.with_name(f"{record_path.stem}.{track}.drive.json")
        source = record.get("audio") or record.get("source") or {}
        data = {"schema_version": SCHEMA, "record": {"path": record_path.name, "sha256": sha256(record_path), "audio_sha256": source.get("sha256")},
                "track": track, "settings": settings, "keys": keys}
    else:
        into = Path(into)
        if not into.is_file():
            raise PipelineError(f"--into の JSON が見つかりません: {into}")
        inputs[same_file(into)] = "--into の JSON"
        out = Path(out) if out else into.with_name(f"{into.stem}_drive.json")
        if out.resolve().parent != into.resolve().parent:
            raise PipelineError("--out は --into と同じフォルダにしてください（中の相対パスがずれるため）")
        data = place(read_json(into), at, keys)
    files.refuse_inputs(out, inputs)
    state = files.write_json(out, data, force)
    values = [key["v"] for key in keys]
    return {"out": str(out), "state": state, "track": track, "keys": len(keys), "duration_s": keys[-1]["t"], "min": min(values), "max": max(values),
            **({"at": at} if at else {})}
