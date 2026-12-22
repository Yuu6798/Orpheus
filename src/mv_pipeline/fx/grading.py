"""色の仕上げの部品（look.color）: .cube の LUT・Lift/Gamma/Gain・ASC CDL・トーンカーブ。look の grade の前に、書いた順に掛ける。

    "look": {"color": [{"op": "cdl", "slope": [1.05, 1, 0.95], "power": [1, 1, 1], "sat": 1.1},
                       {"op": "lgg", "lift": [0.02, 0, 0], "gamma": [1, 1, 1], "gain": [1, 1, 0.98]},
                       {"op": "curve", "rgb": [[0, 0], [0.25, 0.2], [1, 1]]},
                       {"op": "lut", "path": "film.cube", "amount": 0.8}]}

値は表示の値（sRGB で符号化した 0..1）。space: "linear" なら線形へ戻してから掛け、符号化し直す（LUT は、その LUT が前提にする入力に合わせる。
カメラの log を前提にした LUT は、この入力とは合わない）。どの段の後も 0..1 に切る。amount は元の値との混ぜ（0..1）。

    cdl     (x·slope + offset) を 0..1 に切って power 乗し、BT.709 の輝度を軸に sat 倍（ASC CDL の順）
    lgg     (gain·(x + lift·(1 − x))) を 0..1 に切って 1/gamma 乗
    curve   点を通る単調な 3 次曲線（行き過ぎない）。rgb は 3 色に、r・g・b はその色に、rgb の後で掛ける
    lut     .cube（1D・3D、DOMAIN_MIN/MAX つき）。3D は 8 点の線形補間
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..io import PipelineError, sha256

BT709 = (0.2126, 0.7152, 0.0722)
_CURVE_STEPS = 4096
_MAX_LUT = 129


def normalize(items):
    out = []
    for item in items:
        op = item["op"]
        entry = {"op": op, "amount": float(item.get("amount", 1.0)), "space": item.get("space", "display")}
        if op == "cdl":
            entry.update(slope=_three(item, "slope", 1.0), offset=_three(item, "offset", 0.0), power=_three(item, "power", 1.0),
                         sat=float(item.get("sat", 1.0)))
        elif op == "lgg":
            entry.update(lift=_three(item, "lift", 0.0), gamma=_three(item, "gamma", 1.0), gain=_three(item, "gain", 1.0))
        elif op == "curve":
            for name in ("rgb", "r", "g", "b"):
                if name in item:
                    points = [[float(x), float(y)] for x, y in item[name]]
                    if any(b[0] <= a[0] for a, b in zip(points, points[1:])):
                        raise PipelineError(f"look.color の curve.{name} の点は、入力（1 つ目の数）を厳密な昇順にしてください: {points}")
                    entry[name] = points
        else:
            entry["path"] = item["path"]
        out.append(entry)
    return out


def _three(item, name, default):
    value = item.get(name, default)
    return [float(v) for v in value] if isinstance(value, list) else [float(value)] * 3


def refs(look):
    """{役割: 相対パス}（look.color が読む .cube。素材の sha256 の記録と key に入れる）。"""
    items = (look or {}).get("color") or []
    return {f"lut:{index}": item["path"] for index, item in enumerate(items) if item["op"] == "lut"}


def pin(look, resolve):
    """LUT の sha256 を正規化済みの look に書き足す（設定の一部になるので、fx・timeline・dance のどのキャッシュの key も LUT の中身で変わる）。"""
    for item in (look or {}).get("color") or []:
        if item["op"] == "lut":
            path = resolve(item["path"])
            if not path.is_file():
                raise PipelineError(f"look.color の LUT が見つかりません: {item['path']}")
            item["sha256"] = sha256(path)


@dataclass(frozen=True)
class Lut:
    table: np.ndarray        # float32。1D は (N, 3)、3D は (B, G, R, 3)
    low: np.ndarray
    high: np.ndarray

    def __call__(self, x):
        u = (x - self.low) / (self.high - self.low)
        if self.table.ndim == 2:
            grid = np.linspace(0, 1, len(self.table), dtype=np.float32)
            return np.stack([np.interp(u[..., c], grid, self.table[:, c]) for c in range(3)], axis=-1).astype(np.float32)
        n = self.table.shape[0]
        position = np.clip(u, 0, 1) * np.float32(n - 1)
        base = np.minimum(position.astype(np.int32), n - 2)
        frac = position - base
        flat, out = self.table.reshape(-1, 3), np.zeros(x.shape, np.float32)
        start = (base[..., 2] * n + base[..., 1]) * n + base[..., 0]
        for corner in range(8):
            r, g, b = corner & 1, corner >> 1 & 1, corner >> 2
            weight = np.ones(x.shape[:-1], np.float32)
            for channel, on in enumerate((r, g, b)):
                weight *= frac[..., channel] if on else 1 - frac[..., channel]
            out += flat[start + (b * n + g) * n + r] * weight[..., None]
        return out


def load_cube(path):
    path = Path(path)
    if not path.is_file():
        raise PipelineError(f"look.color の LUT が見つかりません: {path.name}")
    return _load_cube(path, sha256(path))


@lru_cache(maxsize=16)
def _load_cube(path, digest):
    sizes, domain, rows = {}, {"DOMAIN_MIN": [0.0] * 3, "DOMAIN_MAX": [1.0] * 3}, []
    try:
        for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            words = line.split("#")[0].split()
            if not words or words[0] == "TITLE":
                continue
            if words[0] in ("LUT_1D_SIZE", "LUT_3D_SIZE"):
                sizes[words[0]] = int(words[1])
            elif words[0] in domain:
                domain[words[0]] = [float(v) for v in words[1:4]]
            elif words[0] in ("LUT_1D_INPUT_RANGE", "LUT_3D_INPUT_RANGE"):
                domain["DOMAIN_MIN"], domain["DOMAIN_MAX"] = [float(words[1])] * 3, [float(words[2])] * 3
            else:
                rows.append([float(v) for v in words[:3]])
        if len(sizes) != 1:
            raise ValueError("LUT_1D_SIZE か LUT_3D_SIZE が 1 つ必要です")
        (kind, n), table = next(iter(sizes.items())), np.array(rows, np.float32)
        if n < 2 or (kind == "LUT_3D_SIZE" and n > _MAX_LUT) or table.shape != ((n ** 3 if kind == "LUT_3D_SIZE" else n), 3):
            raise ValueError(f"{kind} {n} と値の行の数 {len(rows)} が合いません")
        low, high = np.array(domain["DOMAIN_MIN"], np.float32), np.array(domain["DOMAIN_MAX"], np.float32)
        if not np.isfinite(table).all() or low.shape != (3,) or high.shape != (3,) or not (high > low).all():
            raise ValueError("値か DOMAIN が正しくありません")
    except (ValueError, IndexError) as error:
        raise PipelineError(f"look.color の LUT を .cube として読めません（{path.name}）: {error}") from error
    return Lut(table.reshape(n, n, n, 3) if kind == "LUT_3D_SIZE" else table, low, high)


def curve_table(points):
    """点を通る単調な 3 次曲線（Fritsch–Carlson）を 0..1 で引いた表。端の外は端の値。"""
    x, y = np.array([p[0] for p in points]), np.array([p[1] for p in points])
    at = np.linspace(0, 1, _CURVE_STEPS)
    if len(points) == 1:
        return np.full(_CURVE_STEPS, y[0], np.float32)
    h, slope = np.diff(x), np.diff(y) / np.diff(x)
    m = np.concatenate([[slope[0]], (slope[:-1] + slope[1:]) / 2, [slope[-1]]])
    for i, s in enumerate(slope):
        if s == 0:
            m[i] = m[i + 1] = 0
        else:
            a, b = m[i] / s, m[i + 1] / s
            if a < 0 or b < 0:
                m[i], m[i + 1] = max(a, 0) * s, max(b, 0) * s
                a, b = m[i] / s, m[i + 1] / s
            length = np.hypot(a, b)
            if length > 3:
                m[i], m[i + 1] = 3 / length * a * s, 3 / length * b * s
    k = np.clip(np.searchsorted(x, at, side="right") - 1, 0, len(h) - 1)
    u = np.clip((at - x[k]) / h[k], 0, 1)
    value = ((1 + 2 * u) * (1 - u) ** 2 * y[k] + u * (1 - u) ** 2 * h[k] * m[k] + u * u * (3 - 2 * u) * y[k + 1] + u * u * (u - 1) * h[k] * m[k + 1])
    return np.clip(value, 0, 1).astype(np.float32)


def _vector(values):
    return np.array(values, np.float32)


def _cdl(item):
    slope, offset, power, sat = _vector(item["slope"]), _vector(item["offset"]), _vector(item["power"]), np.float32(item["sat"])
    weights = _vector(BT709)

    def run(x):
        out = np.power(np.clip(x * slope + offset, 0, 1), power)
        luma = (out @ weights)[..., None]
        return luma + (out - luma) * sat
    return run


def _lgg(item):
    lift, inverse, gain = _vector(item["lift"]), 1 / _vector(item["gamma"]), _vector(item["gain"])
    return lambda x: np.power(np.clip(gain * (x + lift * (1 - x)), 0, 1), inverse)


def _curve(item):
    common = curve_table(item["rgb"]) if "rgb" in item else None
    each = [curve_table(item[name]) if name in item else None for name in "rgb"]

    def look_up(table, values):
        return np.interp(values * (_CURVE_STEPS - 1), np.arange(_CURVE_STEPS), table).astype(np.float32)

    def run(x):
        out = x if common is None else look_up(common, x)
        return np.stack([out[..., c] if each[c] is None else look_up(each[c], out[..., c]) for c in range(3)], axis=-1)
    return run


def prepare(items, resolve):
    """正規化済みの look.color → 掛ける関数の列。resolve は相対パス → 絶対パス（LUT があるときだけ要る）。"""
    stages = []
    for item in items:
        if item["op"] == "lut":
            if resolve is None:
                raise PipelineError("look.color の lut は、素材のフォルダーが決まる設定ファイルから使ってください")
            run = load_cube(resolve(item["path"]))
        else:
            run = {"cdl": _cdl, "lgg": _lgg, "curve": _curve}[item["op"]](item)
        stages.append((run, item["space"] == "linear", np.float32(item["amount"])))
    return stages


def apply(stages, x):
    """表示の値 x（float32 (…, 3)、0..1）に順に掛けた新しい配列。x は変えない。"""
    from .color import from_srgb_float, to_srgb_float
    for run, linear, amount in stages:
        out = run(from_srgb_float(x)) if linear else run(np.clip(x, 0, 1))
        out = np.clip(out, 0, 1).astype(np.float32)
        out = to_srgb_float(out) if linear else out
        x = out if amount == 1 else x + (out - x) * amount
    return x
