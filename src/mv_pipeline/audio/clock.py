"""拍の記録（audio-grid/0.1）の時刻から、拍の番号・小節の位置を出す（一定のテンポでない記録と、小節の拍数が変わる記録も）。

一定のテンポの記録では、使う側（hits・features・lows）が今までどおり period_s・phase_s の式を使う（値を変えないため）。beats_s が
その式から EVEN_S 秒より大きく外れるか、小節の頭が同じ拍数おきでない記録だけ、ここの補間を使う。
"""
import math
from bisect import bisect_right

EVEN_S = 0.001


def _numbers(values):
    return (isinstance(values, list) and all(not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) for v in values)
            and all(a < b for a, b in zip(values, values[1:])))


def usable(record):
    """拍が 2 つ以上、昇順の有限の数で、小節の頭もそうか。"""
    beats, downbeats = record.get("beats_s"), record.get("downbeats", [])
    return _numbers(beats) and len(beats) >= 2 and _numbers(downbeats)


def varies(record):
    """period_s・phase_s・beats_per_bar の式では表せない記録か。"""
    beats, period = record["beats_s"], record["period_s"]
    if any(abs(t - (beats[0] + k * period)) > EVEN_S for k, t in enumerate(beats)):
        return True
    heads = [position(beats, t) for t in record.get("downbeats") or []]
    size = record.get("beats_per_bar")
    return any(abs(b - a - size) > 0.01 for a, b in zip(heads, heads[1:])) if size else False


def position(beats, t):
    """時刻 t の拍の番号（小数。拍と拍の間は直線で補い、両端の外は端の間隔で延ばす）。"""
    k = min(max(bisect_right(beats, t) - 1, 0), len(beats) - 2)
    return k + (t - beats[k]) / (beats[k + 1] - beats[k])


def bar_beat(beats, downbeats, size, t):
    """(小節の番号, 小節の中の拍)。最初の小節の頭からが 1 小節目、小節の頭が 1.0 拍目。最初の頭より前と最後の頭より後は、1 小節を
    size 拍（ふつうの拍数）として数える（一定のテンポの記録の式と同じ決め方）。"""
    number = max(bisect_right(downbeats, t + 1e-9), 1)
    past = position(beats, t) - position(beats, downbeats[number - 1])
    if past < 0 or number == len(downbeats):
        extra = math.floor(past / size)
        return number + extra, past - extra * size + 1
    return number, past + 1
