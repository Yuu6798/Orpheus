"""Single-table event cue engine (`cues/0.1`) driving lightning, waves, particles, wind, camera shake, and sound.

Every visual bolt, surface reflection, air scattering glow, water ripple/crown, particle burst, cloth gust,
camera kick, and speed-of-sound-delayed thunder wave derives from a single validated table.
Supports relative timing (`after` + `dt_s`), optional musical beat snapping (`beats_s` + `snap_beat`),
storm audio thinning (`heard_s`), per-cue angular/positional camera shake (`shake_deg`, `shake`, `shake_s`),
strict key/anchor validation, and canonical SHA-256 provenance (`cues_sha256`).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "cues/0.1"
DEFAULT_VIOLET: tuple[float, float, float] = (0.60, 0.47, 1.0)
LINED_KINDS = ("bolt", "crawl", "ring", "web")
ALL_KINDS = frozenset(
    {
        "bolt",
        "crawl",
        "ring",
        "web",
        "fan",
        "storm",
        "burst",
        "column",
        "landing",
        "step",
        "rise",
        "turn",
        "gather",
        "calm",
        "fall",
        "leaves",
        "float",
        "motes",
        "ambience",
    }
)
COMMON_KEYS = frozenset(
    {
        "id",
        "kind",
        "time_s",
        "after",
        "dt_s",
        "snap_beat",
        "life_s",
        "strength",
        "seed",
        "colour",
        "hz",
        "hold",
        "steady",
        "rel",
        "note",
        "shake",
        "shake_deg",
        "shake_s",
    }
)
KIND_KEYS: dict[str, frozenset[str]] = {
    "bolt": frozenset(
        {
            "from_m",
            "to_m",
            "dir",
            "reach_m",
            "width_m",
            "branches",
            "rough",
            "spread",
            "leader_s",
            "detail",
            "wave_m",
            "splash",
            "splash_r",
            "white",
            "area_m",
            "height_m",
            "gap_s",
            "clear_m",
            "aside_m",
            "grow",
            "ground_m",
            "origin_m",
            "count",
            "dirs",
            "glow_m",
            "voice",
            "rumble",
            "cracks",
            "voice_at",
            "heard_s",
        }
    ),
    "crawl": frozenset(
        {"via_m", "width_m", "twigs", "up", "grow_s", "origin_m", "r_m", "count", "inward", "step_s", "turn"}
    ),
    "ring": frozenset({"origin_m", "radius_m", "width_m", "wobble", "wave"}),
    "web": frozenset({"origin_m", "radius_m", "spokes", "width_m"}),
    "fan": frozenset({"origin_m", "r_m", "count", "inward", "step_s", "width_m", "twigs", "up", "turn", "grow_s"}),
    "storm": frozenset(
        {
            "area_m",
            "height_m",
            "gap_s",
            "clear_m",
            "aside_m",
            "grow",
            "ground_m",
            "width_m",
            "branches",
            "spread",
            "detail",
            "rough",
            "heard_s",
            "rumble",
            "voice",
            "cracks",
        }
    ),
    "burst": frozenset(
        {"origin_m", "count", "dirs", "reach_m", "width_m", "branches", "spread", "rough", "detail", "glow_m"}
    ),
    "column": frozenset({"origin_m", "height_m", "radius_m"}),
    "landing": frozenset({"origin_m", "radius_m", "splash", "body", "wave_m"}),
    "step": frozenset({"origin_m", "radius_m", "wave_m"}),
    "rise": frozenset({"origin_m", "radius_m", "count", "up"}),
    "turn": frozenset({"origin_m"}),
    "gather": frozenset({"origin_m", "radius_m"}),
    "calm": frozenset({"origin_m"}),
    "fall": frozenset({"origin_m", "speed_mps"}),
    "leaves": frozenset({"area_m", "height_m", "count", "wind_m"}),
    "float": frozenset({"origin_m", "radius_m", "inner_m", "count"}),
    "motes": frozenset({"origin_m", "radius_m", "count", "up"}),
    "ambience": frozenset({"origin_m"}),
}
REQUIRED_KEYS: dict[str, tuple[str, ...]] = {
    "crawl": ("via_m",),
    "ring": ("origin_m", "radius_m"),
    "web": ("origin_m", "radius_m"),
    "fan": ("r_m", "count"),
    "storm": ("area_m", "gap_s"),
    "burst": ("origin_m",),
    "column": ("origin_m", "radius_m"),
    "leaves": ("area_m",),
    "float": ("radius_m",),
}


@dataclass
class Line:
    """3D glowing polyline segment bundle emitted by a cue at an instant."""

    P: np.ndarray
    w: float
    a: float
    c: tuple[float, float, float]
    level: int
    id: str
    taper: tuple[float, float] = (0.0, 0.25)


def crooked(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    rng: np.random.Generator,
    rough: float = 0.16,
    n: int = 6,
    flat: float = 1.0,
    fine: np.random.Generator | None = None,
    keep: int = 3,
) -> np.ndarray:
    """Midpoint-displacement tortuous lightning path from `a` to `b`."""
    pts = np.array([a, b], dtype=float)
    for step_idx in range(n):
        gen = rng if fine is None or step_idx < keep else fine
        diff = pts[1:] - pts[:-1]
        lengths = np.linalg.norm(diff, axis=1, keepdims=True)
        jitter = gen.normal(size=diff.shape)
        jitter -= (jitter * diff).sum(axis=1, keepdims=True) / np.maximum(lengths * lengths, 1e-9) * diff
        jitter[:, 2] *= flat
        mid = (pts[1:] + pts[:-1]) * 0.5 + jitter * lengths * rough
        nxt = np.empty((len(pts) + len(mid), 3), dtype=float)
        nxt[0::2] = pts
        nxt[1::2] = mid
        pts = nxt
    return pts


def tree(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    seed: int,
    w: float = 0.05,
    branches: int = 7,
    rough: float = 0.095,
    spread: float = 0.42,
    n: int = 7,
    flat: float = 1.0,
    floor: float | None = None,
    down: float = -0.25,
    wob: int = 0,
) -> list[tuple[np.ndarray, float, int, float]]:
    """Generate main trunk (level 0), primary branches (level 1), and twigs (level 2)."""
    rng = np.random.default_rng(int(seed))
    fine = np.random.default_rng(int(seed) * 7919 + int(wob))
    pa = np.asarray(a, dtype=float)
    pb = np.asarray(b, dtype=float)
    main = crooked(pa, pb, rng, rough, n, flat, fine)
    span = float(np.linalg.norm(pb - pa))
    axis = (pb - pa) / max(span, 1e-9)
    out: list[tuple[np.ndarray, float, int, float]] = [(main, w, 0, 0.0)]
    for _ in range(branches):
        frac = float(rng.uniform(0.06, 0.82))
        idx = int(frac * (len(main) - 1))
        vec = axis + rng.normal(size=3) * spread * np.array([1.6, 1.6, 0.9 * flat])
        vec[2] += down * abs(axis[2])
        vec /= max(float(np.linalg.norm(vec)), 1e-9)
        br_len = span * float(rng.uniform(0.10, 0.40)) * (1.0 - 0.5 * idx / len(main))
        end = main[idx] + vec * br_len
        if floor is not None:
            end[2] = max(end[2], floor)
        br = crooked(main[idx], end, rng, rough * 1.25, max(3, n - 1), flat, fine, 2)
        wide = w * float(rng.uniform(0.24, 0.50))
        show = bool(fine.random() > 0.22)
        if show:
            out.append((br, wide, 1, frac))
        for _ in range(int(rng.integers(0, 4))):
            mid_idx = int(rng.uniform(0.2, 0.8) * (len(br) - 1))
            vec2 = vec + rng.normal(size=3) * 0.6 * np.array([1.0, 1.0, flat])
            vec2 /= max(float(np.linalg.norm(vec2)), 1e-9)
            end2 = br[mid_idx] + vec2 * br_len * float(rng.uniform(0.25, 0.5))
            if floor is not None:
                end2[2] = max(end2[2], floor)
            tw = crooked(br[mid_idx], end2, rng, rough * 1.3, 4, flat, fine, 2)
            if show:
                out.append((tw, w * 0.17, 2, frac))
    return out


def strokes(
    seed: int,
    life: float,
    gap: tuple[float, float] = (0.034, 0.085),
    least: float = 0.35,
) -> list[tuple[float, float]]:
    """Return stroke sequence `[(offset_s, relative_amp), ...]` along one ionized channel."""
    rng = np.random.default_rng(int(seed) * 131 + 7)
    out: list[tuple[float, float]] = [(0.0, 1.0)]
    t = float(rng.uniform(*gap))
    while t < life * 0.8:
        out.append((t, float(rng.uniform(least, 0.95)) * (1.0 - 0.55 * t / max(life, 1e-6))))
        t += float(rng.uniform(*gap))
    return out


def amp_of(
    stroke_list: Sequence[tuple[float, float]],
    u: float,
    life: float,
    tau: float = 0.040,
    glow: float = 0.14,
    hold: float = 0.0,
) -> float:
    """Instantaneous normalized brightness at `u` seconds after cue onset."""
    if u < 0.0 or u >= life:
        return 0.0
    val = glow * (1.0 - u / life) + sum(amp * math.exp(-(u - s_t) / tau) for s_t, amp in stroke_list if u >= s_t)
    if hold > 0.0:
        x = u / life
        return (
            (hold * (1.0 - x**3) + (1.0 - hold) * min(val, 1.25))
            * min(1.0, u / 0.05 + 0.3)
            * min(1.0, (life - u) / 0.12)
        )
    return min(val, 1.25) * min(1.0, (life - u) / 0.03)


def snap_to_nearest_beat(time_s: float, beats_s: Sequence[float], max_window_s: float = 0.35) -> float:
    """Snap `time_s` to the closest beat in `beats_s` if within `max_window_s`."""
    if not beats_s:
        return time_s
    nearest = min((float(b) for b in beats_s), key=lambda b: abs(b - time_s))
    return nearest if abs(nearest - time_s) <= max_window_s else time_s


def _validate_point_spec(
    pt: Any,
    cue_id: str,
    field_name: str,
    anchors: Mapping[str, Any] | None,
    strict_anchors: bool,
) -> None:
    if isinstance(pt, str):
        raise ValueError(
            f"行 '{cue_id}' の '{field_name}' に文字列 '{pt}' は直接指定できません。"
            f'{{"anchor": "{pt}", "at_m": [0, 0, 1]}} の形式で書いてください'
        )
    if isinstance(pt, Mapping):
        if "anchor" not in pt:
            raise ValueError(f"行 '{cue_id}' の '{field_name}' 辞書には 'anchor' 鍵が必要です")
        anchor_name = str(pt["anchor"])
        if strict_anchors and anchors is not None and anchor_name not in anchors and "at_m" not in pt:
            raise ValueError(f"行 '{cue_id}' のアンカー '{anchor_name}' が未登録で、控えの 'at_m' もありません")
        return
    if isinstance(pt, (list, tuple)) and len(pt) == 3 and all(isinstance(v, (int, float)) for v in pt):
        return
    raise ValueError(f"行 '{cue_id}' の '{field_name}' は [x, y, z] または anchor 辞書で指定してください")


def _validate_cue_entry(
    entry: Mapping[str, Any],
    idx: int,
    seen_ids: set[str],
    *,
    anchors: Mapping[str, Any] | None,
    strict: bool,
    strict_anchors: bool,
) -> tuple[str, dict[str, Any]]:
    if "id" not in entry or not str(entry["id"]).strip():
        raise ValueError(f"cues[{idx}] に id がありません")
    cid = str(entry["id"])
    if cid in seen_ids:
        raise ValueError(f"id が重なっています: {cid}")
    kind = str(entry.get("kind", ""))
    if kind not in ALL_KINDS:
        raise ValueError(f"行 '{cid}' の kind '{kind}' は未定義です（有効: {sorted(ALL_KINDS)}）")
    has_time, has_after = "time_s" in entry, "after" in entry
    if has_time == has_after:
        raise ValueError(f"行 '{cid}' には 'time_s' または相対指定 'after' のどちらか一方が必要です")
    if strict:
        unknown = sorted(set(entry.keys()) - (COMMON_KEYS | KIND_KEYS[kind]))
        if unknown:
            raise ValueError(f"行 '{cid}' ({kind}) に未知の鍵があります: {unknown}")
        for req in REQUIRED_KEYS.get(kind, ()):
            if req not in entry:
                raise ValueError(f"行 '{cid}' ({kind}) に必須の鍵 '{req}' がありません")
        if kind == "bolt" and ("from_m" not in entry or ("to_m" not in entry and "dir" not in entry)):
            raise ValueError(f"行 '{cid}' (bolt) には 'from_m' と ('to_m' または 'dir') が必要です")
    for pt_field in ("from_m", "to_m", "origin_m"):
        if pt_field in entry:
            _validate_point_spec(entry[pt_field], cid, pt_field, anchors, strict_anchors)
    if "via_m" in entry:
        via = entry["via_m"]
        if not isinstance(via, (list, tuple)) or len(via) < 2:
            raise ValueError(f"行 '{cid}' の 'via_m' は 2 点以上の配列が必要です")
        for p_item in via:
            _validate_point_spec(p_item, cid, "via_m", anchors, strict_anchors)
    return cid, dict(entry)


def resolve_and_validate_cues(
    data: Mapping[str, Any],
    *,
    anchors: Mapping[str, Callable[[float], Any]] | None = None,
    strict: bool = True,
    strict_anchors: bool = False,
) -> list[dict[str, Any]]:
    """Validate `cues/0.1` entries and resolve relative `after` / `dt_s` and optional `beats_s` snapping."""
    if data.get("schema") != SCHEMA:
        raise ValueError(f"表の版が違います: {data.get('schema')}（{SCHEMA} を読みます）")
    if "duration_s" not in data or float(data["duration_s"]) <= 0.0:
        raise ValueError("duration_s は正の秒数が必要です")
    raw_cues = data.get("cues")
    if not isinstance(raw_cues, list):
        raise ValueError("cues は行の配列である必要があります")
    beats = [float(b) for b in data.get("beats_s", ())]

    by_id: dict[str, dict[str, Any]] = {}
    seen_ids: set[str] = set()
    for idx, entry in enumerate(raw_cues):
        if not isinstance(entry, Mapping):
            raise ValueError(f"cues[{idx}] が辞書ではありません")
        cid, clean = _validate_cue_entry(
            entry, idx, seen_ids, anchors=anchors, strict=strict, strict_anchors=strict_anchors
        )
        seen_ids.add(cid)
        by_id[cid] = clean

    resolved_times: dict[str, float] = {}
    visiting: set[str] = set()

    def _resolve_time(cid: str) -> float:
        if cid in resolved_times:
            return resolved_times[cid]
        if cid in visiting:
            raise ValueError(f"after の参照が循環しています: {cid}")
        visiting.add(cid)
        q = by_id[cid]
        if "after" in q:
            parent = str(q["after"])
            if parent not in by_id:
                raise ValueError(f"行 '{cid}' の after 参照先 '{parent}' が表にありません")
            t_val = _resolve_time(parent) + float(q.get("dt_s", 0.0))
        else:
            t_val = float(q["time_s"])
        if q.get("snap_beat") and beats:
            win = 0.35 if q["snap_beat"] is True else float(q["snap_beat"])
            t_val = snap_to_nearest_beat(t_val, beats, win)
        visiting.remove(cid)
        resolved_times[cid] = round(t_val, 6)
        return resolved_times[cid]

    out: list[dict[str, Any]] = []
    for cid, q in by_id.items():
        item = dict(q)
        item["time_s"] = _resolve_time(cid)
        out.append(item)
    return out


def cues_sha256(src: str | Path | Mapping[str, Any] | CueTable) -> str:
    """Compute canonical SHA-256 fingerprint of a `cues/0.1` table for artifact provenance."""
    if isinstance(src, CueTable):
        raw = src.raw
    elif isinstance(src, (str, Path)):
        raw = json.loads(Path(src).read_text(encoding="utf-8"))
    else:
        raw = dict(src)
    resolved = resolve_and_validate_cues(raw, strict=False)
    canonical_payload = {
        "schema": raw.get("schema", SCHEMA),
        "fps": raw.get("fps", 60),
        "duration_s": float(raw["duration_s"]),
        "cues": sorted(resolved, key=lambda q: (float(q["time_s"]), str(q["id"]))),
    }
    blob = json.dumps(canonical_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _expand_storm(q: dict[str, Any], rng: np.random.Generator, floor: float) -> list[dict[str, Any]]:
    t = float(q["time_s"])
    end = t + float(q["life_s"])
    x0, x1, y0, y1 = (float(v) for v in q["area_m"])
    height = float(q.get("height_m", 12.0))
    g0, g1 = float(q["gap_s"][0]), float(q["gap_s"][1])
    out: list[dict[str, Any]] = []
    idx, side = 0, 1
    while t < end:
        frac = (t - float(q["time_s"])) / max(float(q["life_s"]), 1e-6)
        grow = 1.0 + (float(q.get("grow", 1.0)) - 1.0) * frac
        x, y = 0.0, 0.0
        for _ in range(40):
            raw_x = float(rng.uniform(x0, x1))
            x = side * abs(raw_x) if x0 < 0.0 < x1 else raw_x
            x = min(max(x, x0), x1)
            y = float(rng.uniform(y0, y1))
            if math.hypot(x, y) >= float(q.get("clear_m", 0.0)) and abs(x) >= float(q.get("aside_m", 0.0)):
                break
        lean_val = float(rng.uniform(-2.0, 2.0))
        lean_x = math.copysign(lean_val, x) if q.get("aside_m") else lean_val
        out.append(
            {
                **q,
                "kind": "bolt",
                "id": f"{q['id']}.{idx}",
                "time_s": round(t, 4),
                "life_s": float(rng.uniform(0.30, 0.55)),
                "from_m": [x + lean_x, y + float(rng.uniform(-0.5, 1.8)), height],
                "to_m": [x, y, float(q.get("ground_m", floor))],
                "seed": int(q["seed"]) * 101 + idx,
                "strength": float(q["strength"]) * grow * float(rng.uniform(0.75, 1.1)),
                "width_m": float(q.get("width_m", 0.04)) * float(rng.uniform(0.75, 1.15)) * (grow**0.5),
                "branches": int(q.get("branches", 9)),
            }
        )
        t += float(rng.uniform(g0, g1)) / max(grow, 1e-3)
        idx += 1
        if rng.random() < 0.8:
            side = -side
    if "heard_s" in q and out:
        for item in out:
            item.update(voice=0.0, rumble=float(q.get("rumble", 0.0)))
        for t_hear, vol in q["heard_s"]:
            picked = min(out, key=lambda item, th=float(t_hear): abs(float(item["time_s"]) - th + 0.03))
            picked.update(voice=float(vol), rumble=float(vol), voice_at=float(t_hear))
    return out


class CueTable:
    """Single-table event cue evaluator (`cues/0.1`)."""

    def __init__(
        self,
        src: str | Path | Mapping[str, Any],
        anchors: Mapping[str, Callable[[float], Any]] | None = None,
        floor: float = 0.0,
        *,
        strict: bool = True,
    ) -> None:
        data = json.loads(Path(src).read_text(encoding="utf-8")) if isinstance(src, (str, Path)) else dict(src)
        resolved = resolve_and_validate_cues(data, anchors=anchors, strict=strict)
        self.raw: dict[str, Any] = data
        self.fps: float = float(data.get("fps", 60))
        self.duration: float = float(data["duration_s"])
        self.anchors: dict[str, Callable[[float], Any]] = dict(anchors or {})
        self.floor: float = float(floor)
        self.sha256: str = cues_sha256(data)
        self.cues: list[dict[str, Any]] = []
        for q in resolved:
            defaults: dict[str, Any] = {"strength": 1.0, "seed": 1, "colour": DEFAULT_VIOLET, "life_s": 0.4}
            defaults.update(q)
            self.cues.extend(self._expand(defaults))
        self.cues.sort(key=lambda item: float(item["time_s"]))
        self._tree: dict[tuple[str, int], list[tuple[np.ndarray, float, int, float]]] = {}
        self._st: dict[str, list[tuple[float, float]]] = {}

    def _expand(self, q: dict[str, Any]) -> list[dict[str, Any]]:
        kind = q["kind"]
        rng = np.random.default_rng(int(q["seed"]) * 977 + 5)
        if kind == "fan":
            origin = np.array(q.get("origin_m", (0.0, 0.0, 0.0)), dtype=float)
            count = int(q["count"])
            r0, r1 = float(q["r_m"][0]), float(q["r_m"][1])
            out = []
            for idx in range(count):
                ang = 2.0 * math.pi * (idx + 0.35 * float(rng.random())) / count + float(q.get("turn", 0.0))
                mid_ang = ang + float(rng.uniform(-0.28, 0.28))
                rad = r1 * float(rng.uniform(0.72, 1.1))
                z = float(origin[2])
                via = [
                    [float(origin[0] + r0 * math.cos(ang)), float(origin[1] + r0 * math.sin(ang)), z],
                    [
                        float(origin[0] + (r0 + rad) * 0.5 * math.cos(mid_ang)),
                        float(origin[1] + (r0 + rad) * 0.5 * math.sin(mid_ang)),
                        z,
                    ],
                    [float(origin[0] + rad * math.cos(ang)), float(origin[1] + rad * math.sin(ang)), z],
                ]
                if q.get("inward"):
                    via = via[::-1]
                step_s = float(q.get("step_s", 0.0))
                out.append(
                    {
                        **q,
                        "kind": "crawl",
                        "id": f"{q['id']}.{idx}",
                        "via_m": via,
                        "time_s": float(q["time_s"]) + idx * step_s,
                        "seed": int(q["seed"]) * 31 + idx,
                        "life_s": max(0.02, float(q["life_s"]) - idx * step_s),
                    }
                )
            return out
        if kind == "storm":
            return _expand_storm(q, rng, self.floor)
        if kind == "burst":
            dirs = q.get("dirs")
            count = int(q.get("count", len(dirs or ())))
            out = []
            for idx in range(count):
                vec = np.array(dirs[idx], dtype=float) if dirs else rng.normal(size=3)
                vec /= max(float(np.linalg.norm(vec)), 1e-9)
                out.append(
                    {
                        **q,
                        "kind": "bolt",
                        "id": f"{q['id']}.{idx}",
                        "from_m": q["origin_m"],
                        "dir": vec.tolist(),
                        "seed": int(q["seed"]) * 57 + idx,
                        "width_m": float(q.get("width_m", 0.035)) * float(rng.uniform(0.7, 1.2)),
                        "leader_s": 0.0,
                        "steady": True,
                    }
                )
            return out
        return [q]

    def point(self, spec: Any, t: float) -> np.ndarray:
        if isinstance(spec, Mapping):
            fn = self.anchors.get(str(spec["anchor"]))
            offset = np.array(spec.get("offset", (0.0, 0.0, 0.0)), dtype=float)
            base = (
                np.asarray(fn(t), dtype=float)
                if fn is not None
                else np.array(spec.get("at_m", (0.0, 0.0, 1.0)), dtype=float)
            )
            return base + offset
        return np.asarray(spec, dtype=float)

    def strokes(self, q: Mapping[str, Any]) -> list[tuple[float, float]]:
        cid = str(q["id"])
        if cid not in self._st:
            self._st[cid] = strokes(int(q["seed"]), float(q["life_s"]))
        return self._st[cid]

    def amp(self, q: Mapping[str, Any], t: float) -> float:
        u = t - float(q["time_s"])
        life = float(q["life_s"])
        if q["kind"] == "bolt" and not q.get("steady"):
            return amp_of(self.strokes(q), u, life, hold=float(q.get("hold", 0.0)))
        if u < 0.0 or u >= life:
            return 0.0
        hz = float(q.get("hz", 15.0))
        idx = int(u * hz)
        flick = float(np.random.default_rng(int(q["seed"]) * 7 + idx).uniform(0.55, 1.0))
        return flick * min(1.0, u / 0.03) * min(1.0, (life - u) / 0.10)

    def flash(self, t: float) -> float:
        return float(
            sum(
                float(q["strength"]) * self.amp(q, t)
                for q in self.cues
                if q["kind"] == "bolt" and float(q["time_s"]) <= t < float(q["time_s"]) + float(q["life_s"])
            )
        )

    def near(self, t: float, at: Sequence[float] | np.ndarray, reach: float = 7.0) -> float:
        total = 0.0
        at_xy = np.asarray(at, dtype=float)[:2]
        for q in self.cues:
            if q["kind"] != "bolt" or not (float(q["time_s"]) <= t < float(q["time_s"]) + float(q["life_s"])):
                continue
            amp_val = self.amp(q, t) * float(q["strength"])
            if amp_val > 1e-3:
                dist = float(np.hypot(*(self.main(q)[-1][:2] - at_xy)))
                total += amp_val / (1.0 + (dist / reach) ** 2)
        return total

    def main(self, q: Mapping[str, Any], t: float | None = None) -> np.ndarray:
        eval_t = float(q["time_s"]) if t is None else t
        return self._shape(q, eval_t, 0)[0][0]

    def _ends(self, q: Mapping[str, Any], t: float) -> tuple[np.ndarray, np.ndarray]:
        pa = self.point(q["from_m"], t)
        if "dir" in q:
            pb = pa + np.array(q["dir"], dtype=float) * float(q.get("reach_m", 7.0))
        else:
            pb = self.point(q["to_m"], t)
        return pa, pb

    def _shape(self, q: Mapping[str, Any], t: float, wob: int) -> list[tuple[np.ndarray, float, int, float]]:
        kind = q["kind"]
        moving = isinstance(q.get("from_m"), Mapping)
        key = (str(q["id"]), int(wob))
        if kind == "bolt":
            if moving:
                pa, pb = self._ends(q, t)
                cached = self._tree.get(key)
                if cached is None:
                    cached = tree(
                        (0.0, 0.0, 0.0),
                        pb - pa,
                        int(q["seed"]),
                        float(q.get("width_m", 0.05)),
                        int(q.get("branches", 7)),
                        float(q.get("rough", 0.095)),
                        float(q.get("spread", 0.42)),
                        int(q.get("detail", 7)),
                        wob=wob,
                        down=0.0,
                    )
                    self._tree[key] = cached
                return [(pts + pa, width, lev, frac) for pts, width, lev, frac in cached]
            cached = self._tree.get(key)
            if cached is None:
                pa, pb = self._ends(q, t)
                cached = tree(
                    pa,
                    pb,
                    int(q["seed"]),
                    float(q.get("width_m", 0.05)),
                    int(q.get("branches", 7)),
                    float(q.get("rough", 0.095)),
                    float(q.get("spread", 0.42)),
                    int(q.get("detail", 7)),
                    floor=self.floor + 0.01,
                    wob=wob,
                )
                self._tree[key] = cached
            return cached
        cached = self._tree.get(key)
        if cached is not None:
            return cached
        built = self._build_surface_discharge(q, t, wob)
        self._tree[key] = built
        return built

    def _build_surface_discharge(
        self, q: Mapping[str, Any], t: float, wob: int
    ) -> list[tuple[np.ndarray, float, int, float]]:
        kind = q["kind"]
        rng = np.random.default_rng(int(q["seed"]) * 131 + int(wob))
        width = float(q.get("width_m", 0.02))
        built: list[tuple[np.ndarray, float, int, float]] = []
        if kind == "crawl":
            via = [self.point(p, t) for p in q["via_m"]]
            min_z = min(float(p[2]) for p in via)
            segs = [
                crooked(via[j], via[j + 1], rng, float(q.get("rough", 0.17)), 5, 0.10)[(j > 0) :]
                for j in range(len(via) - 1)
            ]
            pts = np.concatenate(segs)
            pts[:, 2] = np.maximum(pts[:, 2], min_z)
            built.append((pts, width, 0, 0.0))
            up_scale = float(q.get("up", 0.4))
            for _ in range(int(q.get("twigs", 5))):
                frac = float(rng.uniform(0.1, 1.0))
                pa = pts[int(frac * (len(pts) - 1))]
                end = (
                    pa
                    + rng.normal(size=3) * np.array([0.55, 0.55, 0.0]) * up_scale
                    + np.array([0.0, 0.0, abs(float(rng.normal())) * 0.55 * up_scale])
                )
                built.append((crooked(pa, end, rng, 0.2, 4), width * 0.45, 1, frac))
        elif kind == "ring":
            origin = self.point(q["origin_m"], t)
            r0, r1 = float(q["radius_m"][0]), float(q["radius_m"][1])
            u_norm = min(1.0, max(0.0, (wob / float(q.get("hz", 15.0))) / max(float(q["life_s"]), 1e-6)))
            rad = r0 + (r1 - r0) * (u_norm**0.7)
            m_pts = 15
            ang = np.arange(m_pts + 1) * 2.0 * math.pi / m_pts + float(rng.uniform(0.0, 0.4))
            rr = rad * (1.0 + float(q.get("wobble", 0.03)) * rng.normal(size=m_pts + 1))
            rr[-1] = rr[0]
            ring_q = np.stack(
                [origin[0] + np.cos(ang) * rr, origin[1] + np.sin(ang) * rr, np.full(m_pts + 1, origin[2])],
                axis=1,
            )
            pts = np.concatenate(
                [crooked(ring_q[j], ring_q[j + 1], rng, 0.12, 4, 0.06)[(j > 0) :] for j in range(m_pts)]
            )
            pts[-1] = pts[0]
            built.append((pts, width, 0, 0.0))
        elif kind == "web":
            origin = self.point(q["origin_m"], t)
            rad = float(q["radius_m"])
            spokes = int(q.get("spokes", 9))
            gen = np.random.default_rng(int(q["seed"]))
            th = np.sort(gen.uniform(0.0, 2.0 * math.pi, spokes))
            ra = rad * gen.uniform(0.72, 1.0, spokes)
            hub = gen.normal(size=(3, 2)) * rad * 0.22

            def _at_xy(xy: Sequence[float] | np.ndarray) -> np.ndarray:
                return origin + np.array([float(xy[0]), float(xy[1]), 0.0])

            for j in range(spokes):
                outer = _at_xy((math.cos(float(th[j])) * float(ra[j]), math.sin(float(th[j])) * float(ra[j])))
                built.append(
                    (
                        crooked(outer, _at_xy(hub[j % 3]), rng, 0.17, 5, 0.06),
                        width * (1.0 if j % 3 else 1.5),
                        0 if j < 3 else 1,
                        0.0,
                    )
                )
            built.append((crooked(_at_xy(hub[0]), _at_xy(hub[1]), rng, 0.17, 5, 0.06), width, 1, 0.0))
            built.append((crooked(_at_xy(hub[1]), _at_xy(hub[2]), rng, 0.17, 5, 0.06), width, 1, 0.0))
        return built

    def lines(self, t: float, least: float = 0.004) -> list[Line]:
        out: list[Line] = []
        if len(self._tree) > 4000:
            self._tree.clear()
        for q in self.cues:
            kind = q["kind"]
            if kind not in LINED_KINDS:
                continue
            u = t - float(q["time_s"])
            life = float(q["life_s"])
            lead = float(q.get("leader_s", 0.055)) if kind == "bolt" else 0.0
            if u < -lead:
                break
            if u >= life:
                continue
            col_raw = q["colour"]
            col = (float(col_raw[0]), float(col_raw[1]), float(col_raw[2]))
            strength = float(q["strength"])
            if u < 0.0:
                frac = (u + lead) / max(lead, 1e-6)
                cut = 0.15 + 0.85 * frac
                for pts, width, lev, r_pos in self._shape(q, t, 0):
                    if lev == 0:
                        pts_cut = pts[: max(2, int(len(pts) * cut))]
                    elif r_pos > cut:
                        continue
                    else:
                        pts_cut = pts
                    out.append(
                        Line(
                            pts_cut,
                            width * 0.30,
                            strength * 0.10 * (1.0 if lev == 0 else 0.7),
                            col,
                            lev,
                            str(q["id"]),
                            (0.0, 0.5),
                        )
                    )
                continue
            amp_val = strength * self.amp(q, t)
            if amp_val < least:
                continue
            if kind == "bolt":
                wob = int(u * float(q.get("hz", 18.0)))
                for pts, width, lev, _ in self._shape(q, t, wob):
                    w_eff = width * (0.5 + 0.5 * min(1.0, amp_val / max(strength, 1e-6)))
                    a_eff = amp_val * (1.0, 0.55, 0.32)[lev]
                    out.append(Line(pts, w_eff, a_eff, col, lev, str(q["id"]), (0.0, 0.10 if lev == 0 else 0.9)))
            else:
                wob = int(u * float(q.get("hz", 15.0)))
                grow_frac = (
                    min(1.0, (u + 0.02) / max(1e-6, float(q.get("grow_s", 0.5 * life)))) if kind == "crawl" else 1.0
                )
                for pts, width, lev, r_pos in self._shape(q, t, wob):
                    pts_use = pts
                    if kind == "crawl":
                        if lev == 0:
                            pts_use = pts[: max(3, int(len(pts) * grow_frac))]
                        elif r_pos > grow_frac:
                            continue
                    taper = (0.02, 0.2) if kind == "crawl" else (0.0, 0.0)
                    out.append(Line(pts_use, width, amp_val * (0.85, 0.5, 0.3)[lev], col, lev, str(q["id"]), taper))
        return out

    def of(self, *kinds: str) -> list[dict[str, Any]]:
        wanted = set(kinds)
        return [q for q in self.cues if q["kind"] in wanted]


Table = CueTable


def shifted(table: CueTable, ident: str, dt: float = 0.0, **change: Any) -> CueTable:
    """Return a cloned `CueTable` with cue `ident` shifted by `dt` seconds (propagating to `after` dependents)."""
    resolved_by_id = {str(q["id"]): float(q["time_s"]) for q in resolve_and_validate_cues(table.raw, strict=False)}
    cloned = json.loads(json.dumps(table.raw))
    hit = 0
    for q in cloned["cues"]:
        if q["id"] == ident:
            if "after" in q:
                q["dt_s"] = float(q.get("dt_s", 0.0)) + dt
            else:
                q["time_s"] = resolved_by_id[str(ident)] + dt
            if "snap_beat" not in change:
                q.pop("snap_beat", None)
            if "voice_at" in q:
                q["voice_at"] = float(q["voice_at"]) + dt
            q.update(change)
            hit += 1
    if not hit:
        raise KeyError(ident)
    return CueTable(cloned, table.anchors, table.floor, strict=False)
