"""放出する粒（fx-shot/0.7 の layers.effects の type: emitter と、fx-timeline/0.3 の effects）: 雨・雪・火の粉・火花・煙・塵・光の粒。

    {"id": "rain", "type": "emitter", "preset": "rain", "rate": 600}

k 番目の粒は、時刻 k/rate（の揺らぎ）に area の中で生まれ、lifetime_s の後に消える。位置は生まれてからの秒 a だけで決まる:
    p(a) = p0 + v·a + g·a²/2 + 風の揺れ（turbulence）
値はすべて seed・id・k から決まるので、どの時刻から描いても同じ絵になる（前のコマを覚えない）。座標は画面の正規化座標、速さは 1 秒に
進む画面の割合。prewarm（既定）なら、start_s の時点で既に降っている。drive は出る量（rate）か濃さ（opacity）に掛ける 0..1 の値で、
keys の折れ線か、timeline の features の音（bass・mid・high・rms・onset）から作る: clip(base + gain·音, 0, 1)。
"""
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..io import PipelineError
from . import timeline
from .color import color_to_linear

BLOCK = 256
MAX_ALIVE = 20000
BASE = {"rate": 40.0, "lifetime_s": [1.0, 2.0], "area": [0.0, 0.0, 1.0, 1.0], "velocity": [0.0, 0.0], "spread": [0.0, 0.0],
        "gravity": [0.0, 0.0], "turbulence": 0.0, "size_px": [2.0, 4.0], "grow": 1.0, "streak_s": 0.0, "color": [255.0, 255.0, 255.0],
        "color_end": None, "opacity": 0.8, "fade": [0.1, 0.3], "flicker": 0.0, "shape": "soft", "blend": "add"}
PRESETS = {
    "rain": {"rate": 700.0, "lifetime_s": [0.45, 0.7], "area": [-0.1, -0.25, 1.1, -0.02], "velocity": [-0.12, 2.1], "spread": [0.02, 0.3],
             "size_px": [1.2, 2.2], "streak_s": 0.03, "color": [200.0, 215.0, 235.0], "opacity": 0.35, "fade": [0.0, 0.0], "shape": "streak",
             "blend": "over"},
    "snow": {"rate": 60.0, "lifetime_s": [7.0, 11.0], "area": [-0.1, -0.1, 1.1, -0.02], "velocity": [0.01, 0.12], "spread": [0.02, 0.03],
             "turbulence": 0.02, "size_px": [3.0, 8.0], "color": [240.0, 245.0, 255.0], "opacity": 0.8, "fade": [0.0, 0.05], "blend": "over"},
    "embers": {"rate": 45.0, "lifetime_s": [1.6, 3.6], "area": [0.0, 0.85, 1.0, 1.05], "velocity": [0.02, -0.28], "spread": [0.05, 0.1],
               "gravity": [0.0, 0.03], "turbulence": 0.02, "size_px": [2.0, 5.0], "grow": 0.4, "color": [255.0, 190.0, 90.0],
               "color_end": [255.0, 60.0, 15.0], "opacity": 1.0, "flicker": 0.4},
    "sparks": {"rate": 180.0, "lifetime_s": [0.3, 0.8], "area": [0.48, 0.58, 0.52, 0.6], "velocity": [0.0, -0.5], "spread": [0.45, 0.35],
               "gravity": [0.0, 1.6], "size_px": [1.5, 3.0], "streak_s": 0.03, "color": [255.0, 230.0, 170.0], "color_end": [255.0, 120.0, 30.0],
               "opacity": 1.0, "fade": [0.0, 0.5], "shape": "streak"},
    "smoke": {"rate": 9.0, "lifetime_s": [3.0, 5.0], "area": [0.4, 0.9, 0.6, 1.0], "velocity": [0.01, -0.14], "spread": [0.03, 0.04],
              "turbulence": 0.02, "size_px": [120.0, 220.0], "grow": 2.6, "color": [120.0, 122.0, 130.0], "opacity": 0.16, "fade": [0.3, 0.6],
              "shape": "puff", "blend": "over"},
    "dust": {"rate": 14.0, "lifetime_s": [4.0, 8.0], "velocity": [0.01, -0.01], "spread": [0.01, 0.01], "turbulence": 0.015,
             "size_px": [2.0, 5.0], "color": [255.0, 240.0, 215.0], "opacity": 0.35, "fade": [0.35, 0.35], "flicker": 0.3},
    "glow": {"rate": 6.0, "lifetime_s": [2.0, 4.0], "velocity": [0.0, -0.03], "spread": [0.02, 0.02], "size_px": [30.0, 90.0],
             "color": [255.0, 220.0, 170.0], "opacity": 0.25, "fade": [0.4, 0.4]},
}


def normalize(raw):
    """1 つの emitter を、preset の値を埋めた正規形にする（z・parallax は fx-shot の layers だけが使う）。"""
    preset = raw.get("preset")
    merged = {**BASE, **PRESETS.get(preset, {}), **{k: v for k, v in raw.items() if k in BASE}}
    out: dict = {"id": raw["id"], "type": "emitter", "preset": preset, "z": float(raw.get("z", 0)), "parallax": float(raw.get("parallax", 1.0)),
           "start_s": float(raw.get("start_s", 0.0)), "end_s": None if raw.get("end_s") is None else float(raw["end_s"]),
           "prewarm": bool(raw.get("prewarm", True)), "drive": None}
    for name, value in merged.items():
        out[name] = [float(v) for v in value] if isinstance(value, list) else float(value) if isinstance(value, (int, float)) else value
    if raw.get("drive") is not None:
        drive = raw["drive"]
        out["drive"] = {"target": drive.get("target", "rate"), "audio": drive.get("audio"), "base": float(drive.get("base", 0.0)),
                        "gain": float(drive.get("gain", 1.0)),
                        "keys": [{"t": float(k["t"]), "v": float(k["v"]), "ease": k.get("ease", "linear")} for k in drive.get("keys", [])]}
        times = [k["t"] for k in out["drive"]["keys"]]
        if any(b <= a for a, b in zip(times, times[1:])):
            raise PipelineError(f"emitter {raw['id']!r} の drive.keys の t は厳密な昇順にしてください: {times}")
    lo, hi = out["lifetime_s"]
    if lo > hi or out["size_px"][0] > out["size_px"][1]:
        raise PipelineError(f"emitter {raw['id']!r} の lifetime_s と size_px は [最小, 最大] にしてください")
    if out["rate"] * hi > MAX_ALIVE:
        raise PipelineError(f"emitter {raw['id']!r} は同時に {out['rate'] * hi:.0f} 粒になります（上限 {MAX_ALIVE}）。rate か lifetime_s を減らしてください")
    if out["end_s"] is not None and out["end_s"] <= out["start_s"]:
        raise PipelineError(f"emitter {raw['id']!r} の end_s は start_s より後にしてください")
    return out


@dataclass(frozen=True)
class Emitter:
    spec: dict
    seed: int
    size: tuple

    @property
    def z(self):
        return self.spec["z"]

    @property
    def id(self):
        return self.spec["id"]


@lru_cache(maxsize=512)
def _block(seed, name, number):
    """粒 BLOCK 個ぶんの乱数（粒 × 10 個の 0..1）。"""
    table = timeline.seeded_rng(seed, f"emitter:{name}:{number}").random((BLOCK, 10))
    table.setflags(write=False)
    return table


def _drive(drive, t, signals):
    """時刻 t（配列でもよい）の drive の値 0..1。"""
    times = np.atleast_1d(np.asarray(t, float))
    if drive["audio"] is not None:
        values = np.array([1.0 if signals is None else drive["base"] + drive["gain"] * signals(float(v))[drive["audio"]] for v in times])
    elif drive["keys"]:
        values = np.array([timeline.interp_scalar(drive["keys"], float(v)) for v in times])
    else:
        values = np.full(times.shape, drive["base"])
    return np.clip(values, 0, 1)


def state(emitter, t, signals=None, shift=(0.0, 0.0), angle=0.0):
    """時刻 t に見えている粒の辞書（x・y は出力画素、vx・vy は画素/秒、radius・alpha・color）。無ければ None。
    shift はカメラによる平行移動（画面の割合）、angle は画面の中心まわりの回転（度）。"""
    spec, (width, height) = emitter.spec, emitter.size
    longest, rate = spec["lifetime_s"][1], spec["rate"]
    first_birth = spec["start_s"] - (longest if spec["prewarm"] else 0.0)
    last_birth = t if spec["end_s"] is None else min(t, spec["end_s"])
    if t < spec["start_s"] or rate <= 0:
        return None
    low = math.floor((max(t - longest, first_birth) - first_birth) * rate) - 1
    high = math.ceil((last_birth - first_birth) * rate) + 1
    k = np.arange(max(0, low), max(0, high) + 1)
    if not len(k):
        return None
    numbers = k // BLOCK
    u = np.concatenate([_block(emitter.seed, spec["id"], int(n))[k[numbers == n] % BLOCK] for n in np.unique(numbers)])
    birth = first_birth + (k + u[:, 0]) / rate
    life = spec["lifetime_s"][0] + (longest - spec["lifetime_s"][0]) * u[:, 1]
    age = t - birth
    alive = (age >= 0) & (age < life) & (birth <= last_birth)
    drive = spec["drive"]
    level = 1.0
    if drive is not None and drive["target"] == "rate":
        at = np.maximum(birth, spec["start_s"] if drive["audio"] is None else 0.0)
        alive[alive] = u[alive, 2] < _drive(drive, at[alive], signals)
    elif drive is not None:
        level = float(_drive(drive, t, signals)[0])
    if not alive.any() or level <= 0:
        return None
    u, age, life = u[alive], age[alive], life[alive]
    along = age / life
    x0, y0, x1, y1 = spec["area"]
    velocity = np.stack([spec["velocity"][0] + spec["spread"][0] * (2 * u[:, 5] - 1), spec["velocity"][1] + spec["spread"][1] * (2 * u[:, 6] - 1)])
    gravity = np.array(spec["gravity"])[:, None]
    speed = velocity + gravity * age
    x = x0 + (x1 - x0) * u[:, 3] + velocity[0] * age + gravity[0] * age ** 2 / 2 + shift[0]
    y = y0 + (y1 - y0) * u[:, 4] + velocity[1] * age + gravity[1] * age ** 2 / 2 + shift[1]
    if spec["turbulence"]:
        phase, hz = 2 * math.pi * u[:, 7], 0.25 + 0.5 * u[:, 8]
        x = x + spec["turbulence"] * (np.sin(2 * math.pi * hz * age + phase) - np.sin(phase))
        y = y + spec["turbulence"] * 0.5 * (np.sin(2 * math.pi * hz * 0.7 * age + 2 * phase) - np.sin(2 * phase))
    size = spec["size_px"][0] + (spec["size_px"][1] - spec["size_px"][0]) * u[:, 9]
    radius = size * (1 + (spec["grow"] - 1) * along) * width / 1920.0 / 2
    fade_in, fade_out = spec["fade"]
    alpha = np.full(along.shape, spec["opacity"] * level)
    if fade_in > 0:
        alpha *= np.minimum(1.0, along / fade_in)
    if fade_out > 0:
        alpha *= np.minimum(1.0, (1 - along) / fade_out)
    if spec["flicker"]:
        alpha = alpha * (1 - spec["flicker"] * (0.5 + 0.5 * np.sin(2 * math.pi * ((2 + 5 * u[:, 8]) * age + u[:, 7]))))
    start = color_to_linear(spec["color"])
    end = start if spec["color_end"] is None else color_to_linear(spec["color_end"])
    color = start + (end - start) * along[:, None]
    px, py, vx, vy = x * width - 0.5, y * height - 0.5, speed[0] * width, speed[1] * height
    if angle:
        cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        dx, dy = px - (width - 1) / 2, py - (height - 1) / 2
        px, py = cos * dx - sin * dy + (width - 1) / 2, sin * dx + cos * dy + (height - 1) / 2
        vx, vy = cos * vx - sin * vy, sin * vx + cos * vy
    return {"x": px, "y": py, "vx": vx, "vy": vy, "radius": radius, "alpha": alpha,
            "color": color.astype(np.float32), "phase": u[:, 7]}


def _patch(shape, cx, cy, radius, vx, vy, streak, size, phase):
    """1 粒の濃さの小さな画と、その左上。画面の外なら None。"""
    width, height = size
    sigma = max(radius, 0.35) / 1.2
    half_x = half_y = 3 * sigma
    if shape == "streak":
        half_x, half_y = half_x + abs(vx) * streak / 2, half_y + abs(vy) * streak / 2
    x0, x1 = max(0, math.floor(cx - half_x)), min(width, math.ceil(cx + half_x) + 1)
    y0, y1 = max(0, math.floor(cy - half_y)), min(height, math.ceil(cy + half_y) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    dx, dy = np.arange(x0, x1, dtype=np.float32) - np.float32(cx), (np.arange(y0, y1, dtype=np.float32) - np.float32(cy))[:, None]
    if shape == "streak":
        length = math.hypot(vx, vy)
        if length * streak > 1e-3:
            ux, uy = vx / length, vy / length
            along = np.clip(dx * ux + dy * uy, -length * streak / 2, length * streak / 2)
            dx, dy = dx - along * ux, dy - along * uy
    distance = (dx * dx + dy * dy) / np.float32(2 * sigma * sigma)
    value = np.exp(-distance)
    if shape == "puff":                    # 縁をゆるく波打たせた煙のかたまり
        angle = np.arctan2(dy, dx)
        wave = 1 + 0.25 * np.sin(3 * angle + 6.28 * phase) + 0.15 * np.sin(5 * angle + 12.5 * phase)
        value = np.exp(-distance * wave)
    return y0, y1, x0, x1, value.astype(np.float32)


def draw(out, emitter, t, signals=None, shift=(0.0, 0.0), angle=0.0):
    """粒を out（線形 float32 (H, W, 3)）に重ねた新しい配列を返す。見える粒が無ければ out をそのまま返す。"""
    found = state(emitter, t, signals, shift, angle)
    if found is None:
        return out
    spec, out = emitter.spec, out.copy()
    add = spec["blend"] == "add"
    for i in range(len(found["x"])):
        patch = _patch(spec["shape"], float(found["x"][i]), float(found["y"][i]), float(found["radius"][i]), float(found["vx"][i]),
                       float(found["vy"][i]), spec["streak_s"], emitter.size, float(found["phase"][i]))
        if patch is None:
            continue
        y0, y1, x0, x1, value = patch
        value = (value * np.float32(found["alpha"][i]))[..., None]
        if add:
            out[y0:y1, x0:x1] += value * found["color"][i]
        else:
            region = out[y0:y1, x0:x1]
            region += (found["color"][i] - region) * value
    return out
