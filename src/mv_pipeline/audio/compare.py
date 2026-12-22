"""記録の時刻を、人が付けた正解の時刻と比べる（`mv audio compare`。実験的）。合否は決めない（一致した数とずれの数だけを出す）。

    mv audio compare RECORD LABELS --track beats|downbeats|strong|onsets|sections|lines [--window-ms 70] [--range 開始 終わり] [--out FILE]

grid・beats・hits・structure の推定、`mv gate lines` の lines_measured.json の歌い出しが、その曲でどのくらい当たるかを確かめる。
LABELS は、秒の並び（`[1.0, 1.5]` か `{"times": [...]}`）か、Audacity のラベルの書き出し（1 行に 開始・終わり・名前 をタブ区切り。開始を使う）。
近い順に 1 対 1 で組にし、window-ms 以内のものを一致とする。ずれ = 記録 − 正解（正なら記録が遅い）。正解を付けた範囲だけを比べるときは --range。
"""
import json
import math
from pathlib import Path

import numpy as np

from ..io import PipelineError, sha256
from . import files

SCHEMA = "audio-compare/0.1"
TRACKS = ("beats", "downbeats", "strong", "onsets", "sections", "lines")


def _times(values, where):
    if not isinstance(values, list) or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in values):
        raise PipelineError(f"{where}の時刻は 0 以上の有限の数の並びにしてください")
    return sorted(float(v) for v in values)


def _json(path, what):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except OSError as error:
        raise PipelineError(f"{what}を読めません: {path}（{error}）") from error
    except ValueError as error:
        raise PipelineError(f"{what}が JSON ではありません: {path}") from error


def labels(path):
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = _json(path, "正解")
        return _times(data.get("times") if isinstance(data, dict) else data, "正解")
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as error:
        raise PipelineError(f"正解を読めません: {path}（{error}）") from error
    out = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("\\"):        # \ で始まる行は、Audacity の周波数の範囲
            continue
        try:
            out.append(float(line.split("\t")[0]))
        except ValueError as error:
            raise PipelineError(f"正解の {number} 行目に開始の秒がありません: {line[:40]!r}") from error
    return _times(out, "正解")


def found(record, track):
    try:
        if track == "lines":
            values = [row["start"] for row in record]
        elif track in ("beats", "downbeats"):
            values = record["beats_s" if track == "beats" else "downbeats"]
        elif track == "sections":
            values = [row["start_s"] for row in record["sections"][1:]]      # 曲の頭は変わり目ではない
        else:
            values = [row["t"] for row in record[track]]
    except (KeyError, TypeError) as error:
        raise PipelineError(f"記録に {track} の時刻がありません") from error
    return _times(list(values), "記録")


def match(times, truth, window):
    """近い順の 1 対 1 の組 [(記録の番号, 正解の番号)]。"""
    pairs = sorted((abs(t - u), i, j) for i, t in enumerate(times) for j, u in enumerate(truth) if abs(t - u) <= window + 1e-9)
    left, right, out = set(), set(), []
    for _, i, j in pairs:
        if i not in left and j not in right:
            left.add(i)
            right.add(j)
            out.append((i, j))
    return sorted(out, key=lambda pair: pair[1])


def compare(times, truth, window_ms=70.0, span=None):
    if isinstance(window_ms, bool) or not isinstance(window_ms, (int, float)) or not 0 < window_ms <= 10000:
        raise PipelineError(f"--window-ms は 0 より大きく 10000 以下の数にしてください: {window_ms!r}")
    if span is not None:
        if not span[0] < span[1]:
            raise PipelineError(f"--range は 開始 < 終わり にしてください: {list(span)}")
        times, truth = ([t for t in rows if span[0] <= t < span[1]] for rows in (times, truth))
    if not truth:
        raise PipelineError("正解の時刻が 1 つもありません")
    pairs = match(times, truth, window_ms / 1000)
    off = np.array([(times[i] - truth[j]) * 1000 for i, j in pairs])
    hit, used = {j for _, j in pairs}, {i for i, _ in pairs}
    precision, recall = len(pairs) / len(times) if times else 0.0, len(pairs) / len(truth)
    return {"window_ms": float(window_ms), "found": len(times), "truth": len(truth), "matched": len(pairs),
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f": round(2 * precision * recall / (precision + recall), 4) if pairs else 0.0,
            "offset_ms": {"median": round(float(np.median(off)), 2), "median_abs": round(float(np.median(np.abs(off))), 2),
                          "max_abs": round(float(np.abs(off).max()), 2)} if pairs else None,
            "missed_s": [round(t, 4) for j, t in enumerate(truth) if j not in hit],
            "extra_s": [round(t, 4) for i, t in enumerate(times) if i not in used]}


def run(record_path, labels_path, track, window_ms=70.0, span=None, out=None, force=False):
    """`mv audio compare`。"""
    if track not in TRACKS:
        raise PipelineError(f"--track は {'・'.join(TRACKS)} から選んでください: {track!r}")
    result = compare(found(_json(record_path, "記録"), track), labels(labels_path), window_ms, span)
    summary = {**result, "missed_s": result["missed_s"][:8], "extra_s": result["extra_s"][:8]}
    if out is None:
        return {"track": track, **summary}
    files.refuse_inputs(out, {files.same_file(record_path): "記録", files.same_file(labels_path): "正解"})
    data = {"schema_version": SCHEMA, "track": track, "range": None if span is None else list(span),
            "record": {"path": Path(record_path).name, "sha256": sha256(record_path)},
            "labels": {"path": Path(labels_path).name, "sha256": sha256(labels_path)}, **result}
    return {"out": str(out), "state": files.write_json(out, data, force), "track": track, **summary}
