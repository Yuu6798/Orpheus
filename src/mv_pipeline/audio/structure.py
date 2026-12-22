"""調・和音・区間の推定（`mv audio structure`。実験的・推定）。

    mv audio structure AUDIO|PROJECT [--grid GRID.json] [--out FILE] [--force]

`mv story analyze` の構造解析（story/structure.py。0.25 秒ごとの音名の強さ・和音・区間の変わり目・似た区間）を、音源 1 本から直接使えるように
して、調の推定を足す。区間は音の変わり目で切っただけで、「サビ」「A メロ」のような名前は付けない（repeat_of は似た前の区間の番号）。

- 和音: 長・短三和音の 24 種と N（決められない）。0.25 秒ごとの結果の、同じものが続く所をまとめる。7th・分数和音などは三和音に寄る。
- 調: 0.25 秒ごとの音名の強さの平均と、Krumhansl と Kessler の長調・短調の音の合い方の表（1982）の相関がいちばん高い調。曲全体と区間ごと。
  margin は 2 番目との差で、確率ではない。平行調（C と Am）や 5 度上下の調とは取り違えやすいので、2 番目の候補も書く。
- --grid（同じ音源の mv audio grid・beats の記録）を渡すと、区間の変わり目を、近い小節の頭（前後半小節まで）に寄せた時刻も書く。
"""
from pathlib import Path

import numpy as np

from ..io import PipelineError, read_json, sha256
from . import clock, files
from .end import RATE, decode
from .grid import SCHEMA as GRID_SCHEMA

SCHEMA = "audio-structure/0.1"
FPS = 100
NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)
SILENT_DB, NOISY = -65, 0.18
MIN_SECONDS = 4.0


def key(chroma):
    """音名の強さ (12) の調（{key, mode, score, margin, second}）。音程のある音が無ければ None。"""
    chroma = np.asarray(chroma, float)
    if chroma.sum() <= 1e-6 or chroma.std() < 1e-6:
        return None
    found = sorted(((float(np.corrcoef(np.roll(profile, root), chroma)[0, 1]), NOTES[root], mode)
                    for mode, profile in (("major", MAJOR), ("minor", MINOR)) for root in range(12)), reverse=True)
    (score, name, mode), second = found[0], found[1]
    return {"key": name, "mode": mode, "score": round(score, 4), "margin": round(score - second[0], 4),
            "second": {"key": second[1], "mode": second[2], "score": round(second[0], 4)}}


def _mean_chroma(rows):
    clear = [row["chroma"] for row in rows if row["level_db"] >= SILENT_DB and row["flatness"] <= NOISY]
    return np.mean(clear, axis=0) if clear else np.zeros(12)


def chords(bins, seconds):
    """続く同じ和音をまとめる。"""
    out = []
    for i, row in enumerate(bins):
        start, end = row["frame"] / FPS, bins[i + 1]["frame"] / FPS if i + 1 < len(bins) else seconds
        if out and out[-1]["chord"] == row["chord"]:
            out[-1]["end_s"] = round(end, 6)
        else:
            out.append({"start_s": round(start, 6), "end_s": round(end, 6), "chord": row["chord"]})
    return out


def _downbeats(path, digest):
    record = read_json(Path(path)) if Path(path).is_file() else None
    if not isinstance(record, dict) or record.get("schema_version") != GRID_SCHEMA or not clock.usable(record) or not record.get("downbeats"):
        raise PipelineError(f"--grid には、小節の頭のある mv audio grid・beats の記録を渡してください: {path}")
    if (record.get("audio") or {}).get("sha256") != digest:
        raise PipelineError(f"--grid の記録は別の音源のものです（sha256 が違います）: {path}")
    return [float(t) for t in record["downbeats"]]


def measure(samples, rate=RATE, downbeats=None):
    from ..story import structure
    seconds = len(samples) / rate
    if seconds < MIN_SECONDS:
        raise PipelineError(f"音源が短すぎます（{seconds:.3f} 秒。{MIN_SECONDS:g} 秒以上のこと）")
    frames = max(1, round(seconds * FPS))
    found = structure.measure(np.asarray(samples, np.float64), rate, FPS, frames)
    bins, sections = found["bins"], []
    bar = float(np.median(np.diff(downbeats))) if downbeats is not None and len(downbeats) > 1 else 0.0
    for i, part in enumerate(found["sections"]):
        rows = [row for row in bins if part["start"] <= row["frame"] < part["end"]]
        start = part["start"] / FPS
        item = {"index": i, "start_s": round(start, 6), "end_s": round(min(part["end"] / FPS, seconds), 6), "strength": part["strength"],
                "repeat_of": part["repeat_of"], "similarity": part["similarity"], "key": key(_mean_chroma(rows)),
                "level_db": round(float(np.median([row["level_db"] for row in rows])), 2) if rows else None}
        if downbeats is not None:
            near = min(downbeats, key=lambda t: abs(t - start))
            item["bar_start_s"] = round(near, 6) if i and abs(near - start) <= bar / 2 else None
        sections.append(item)
    return {"seconds": round(seconds, 6), "key": key(_mean_chroma(bins)), "sections": sections, "chords": chords(bins, seconds),
            "changes": [{"t": round(row["frame"] / FPS, 6), "strength": row["strength"]} for row in found["transitions"]]}


def run(source, grid=None, out=None, force=False):
    """`mv audio structure`。記録を書き、要約を返す。"""
    path, label, default_out, inputs = files.source(source, ".structure.json")
    out = Path(out) if out else default_out
    if grid is not None:
        inputs[files.same_file(grid)] = "--grid の記録"
    files.refuse_inputs(out, inputs)
    digest = sha256(path)
    downbeats = None if grid is None else _downbeats(grid, digest)
    data = measure(decode(path), RATE, downbeats)
    record = {"schema_version": SCHEMA, "estimated": True, "source": {"path": label, "sha256": digest},
              "method": {"rate": RATE, "step_s": 0.25, "key": "krumhansl-kessler 1982 profile correlation", "chords": "24 triads or N"},
              "grid": None if grid is None else {"path": Path(grid).name, "sha256": sha256(grid)}, **data}
    state = files.write_json(out, record, force)
    return {"out": str(out), "state": state, "estimated": True, "seconds": data["seconds"], "key": data["key"],
            "sections": [{k: s[k] for k in ("start_s", "end_s", "repeat_of")} for s in data["sections"]],
            "chords": len(data["chords"]), "changes": len(data["changes"])}
