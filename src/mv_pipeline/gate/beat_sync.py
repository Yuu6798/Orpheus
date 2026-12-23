"""歌詞の出だしと、完成動画で測った明滅が、拍からどれだけずれているか（`mv gate check` の「歌詞・明滅と拍」）。

gate.json に `"beat_sync": {}` を書いたときだけ、検査の行を足す。「拍」の検査は timeline に書いてあるフラッシュと切れ目だけを見るので、
hooks で足した光（timeline に載らない）と、歌詞の出だしは見ない。ここでは、その 2 つと拍の距離を数にする。

- lyrics（既定 true）: `lyric_layers` の歌う行の `start` と、いちばん近い拍との差。描いた区間より前に始まっていた行は数えない。
- flashes（既定 true）: 動画から測った明るさの上がり（gate/flashes.py の変化のうち up）のコマと、いちばん近い拍との差。同じ gate.json に
  `flash` があればその測定を使い、無ければ `delta`（既定 0.10）で測る。場面の切り替えの上がりも入る。
- frames: 近いとみなすコマの数（既定 1）。

歌は拍の頭から始まるとは限らず、光も拍に合わせないことがあるので、離れていても要確認まで（不合格にしない）。
動画を読めず明滅を測れないときだけ、不合格の行にする（歌詞の分とほかの検査の結果は残す）。
"""
import statistics

from ..io import PipelineError, RecoveryError

NAME = "歌詞・明滅と拍"
DEFAULTS = {"lyrics": True, "flashes": True, "frames": 1.0, "delta": 0.10}


def settings(value, where):
    if not isinstance(value, dict):
        raise PipelineError(f"{where} は辞書にしてください（既定で見るなら {{}}）: {value!r}")
    unknown = sorted(set(value) - set(DEFAULTS))
    if unknown:
        raise PipelineError(f"{where} に知らない鍵があります: {', '.join(unknown)}（使えるのは {'・'.join(DEFAULTS)}）")
    out = {**DEFAULTS, **value}
    for key in ("lyrics", "flashes"):
        if not isinstance(out[key], bool):
            raise PipelineError(f"{where} の {key} は true か false にしてください: {out[key]!r}")
    for key, high in (("frames", 1000), ("delta", 1)):
        if isinstance(out[key], bool) or not isinstance(out[key], (int, float)) or not 0 < out[key] <= high:
            raise PipelineError(f"{where} の {key} は 0 より大きく {high} 以下の数にしてください: {out[key]!r}")
    if not out["lyrics"] and not out["flashes"]:
        raise PipelineError(f"{where} は lyrics か flashes の少なくとも一方を true にしてください")
    return out


def check(timeline, analysis, flash_report, video, opts, layers):
    """検査の行。拍が無ければ未実施。片方の材料だけが無いときは、見た方だけを書いて要確認にする。"""
    from .checks import EPS, _grids, _nearest, _window, result, skip
    analysis = analysis if analysis is not None else timeline.get("beats")
    beats = _grids(analysis)["beat"][0] if analysis is not None else []
    if not beats:
        return skip(NAME, "beats")
    first, last = _window(timeline)
    layers = [layers] if isinstance(layers, str) else layers
    events, unseen, broken = [], [], None
    if opts["lyrics"]:
        found = [("歌詞", ln["start"], ln["text"]) for ln in timeline["lyrics"]
                 if ln["layer"] in layers and ln.get("sung", True) and not ln.get("cut_head") and first <= ln["start"] < last]
        events += found
        if not found:
            unseen.append("歌う行")
    if opts["flashes"]:
        if flash_report is None and video is not None:
            from . import flashes
            try:
                flash_report = flashes.measure(video, opts["delta"])
            except RecoveryError:
                raise
            except PipelineError as error:
                broken = str(error)[:400]
        if flash_report is None and broken is None:
            unseen.append("動画の明滅")
        elif flash_report is not None:
            events += [("明滅", first + c["frame"] / flash_report["read"]["fps"], "") for c in flash_report["changes"] if c["direction"] == "up"]
    limit = opts["frames"] / timeline["fps"]
    problems, parts = [], []
    for kind in ("歌詞", "明滅"):
        offs = [(_nearest(beats, t), t, text) for name, t, text in events if name == kind]
        if not offs:
            continue
        far = [row for row in offs if row[0] > limit + EPS]
        parts.append(f"{kind} {len(offs)} 件（拍から {opts['frames']:g} コマ以内 {len(offs) - len(far)}、差の中央値 {statistics.median(o for o, _, _ in offs):.3f} 秒）")
        problems += [{"t": t, "text": text or kind, "detail": f"いちばん近い拍から {off:.3f} 秒離れています"} for off, t, text in far]
    if not events and unseen and broken is None:
        return skip(NAME, "・".join(unseen))
    summary = "、".join(parts) or "対象の出来事 0 件"
    if unseen:
        summary += f"（見ていないもの: {'・'.join(unseen)}）"
    problems.sort(key=lambda p: p["t"])
    if broken is not None:
        return result(NAME, "fail", f"{summary}。明滅を測れません", [*problems, {"t": None, "text": "", "detail": broken}])
    return result(NAME, "warn" if problems or unseen else "pass", summary, problems)
