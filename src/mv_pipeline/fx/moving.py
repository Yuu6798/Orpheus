"""時刻で変わる素材を持つショット（fx-shot/0.7）: 動画の下地（assets.video）・動くマスク・動く深度。

render.prepare が、動く素材のある spec のときだけ Moving を作る。moment(ctx, t) は、その時刻の素材に差し替えた Context（下地・穴埋めした背景・
層・光の形を作り直したもの）を返し、描き方（カメラ・合成・look）は静止画のショットと同じ関数がそのまま使う。同じ素材の組なら作り直さない。
"""
import math
from collections import OrderedDict
from dataclasses import replace

import numpy as np

from ..io import PipelineError
from . import mattes, retime, spec_extras
from .assets import _check_aspect, _crop_resize
from .color import to_linear

KEEP = 2                # 直前の素材の組を何組残すか（残像・ぶれは近い時刻を行き来する）


class BaseVideo:
    """下地の動画。at(t) は元の大きさの uint8 RGB。"""

    def __init__(self, item, path):
        from .clipread import VideoFrames
        self.item, self.reader = item, VideoFrames(path, keep=6)
        self.fps = item["fps"] or self.reader.fps
        self.size = (self.reader.width, self.reader.height)

    def position(self, t):
        pos = (self.item["offset_s"] + t * self.item["speed"]) * self.fps
        count = self.reader.count
        if self.item["loop"]:
            return pos % count
        # 秒 × fps の丸めで整数のコマからわずかにずれた位置は、そのコマにする（隣のコマを微量に混ぜない）
        near = math.floor(pos + 0.5)
        return min(max(near if abs(pos - near) < 1e-6 * max(1.0, pos) else pos, 0.0), count - 1.0)

    def notes(self, duration):
        """時刻のずれと、素材の足りない所の注意。"""
        out, last = [], self.reader.count - 1
        if (self.item["offset_s"] + duration * self.item["speed"]) * self.fps > self.reader.count + 1e-6 and not self.item["loop"]:
            held = (last / self.fps - self.item["offset_s"]) / self.item["speed"]
            out.append(f"assets.video の最後のコマ {last} を越えて描くため、ショットの {max(held, 0.0):.2f} 秒から後は最後のコマのままです")
        return out + _unsteady("assets.video", self.reader)

    def at(self, t):
        pos, mode = self.position(t), self.item["interpolate"]
        if self.item["loop"] and pos > self.reader.count - 1:          # 最後のコマと最初のコマの間
            weight = pos - (self.reader.count - 1)
            ends = [self.reader.get(self.reader.count - 1), self.reader.get(0)]
            return retime.pick(2, weight, ends.__getitem__, mode) if mode != "blend" else _mix(*ends, weight)
        if mode != "blend":
            return retime.pick(self.reader.count, pos, self.reader.get, mode)
        first = int(pos)
        weight = pos - first
        return self.reader.get(first) if weight < 1e-3 else _mix(self.reader.get(first), self.reader.get(first + 1), weight)


def _unsteady(name, reader):
    return [] if reader.steady() else [f"{name} のコマの間隔が一定でない（可変フレームレート）ため、コマの番号 ÷ fps で引くと時刻がずれます"
                                       "（mv fx clips の normalize_bt709 で一定の fps に揃えてください）"]


def _mix(a, b, weight):
    import cv2
    return cv2.addWeighted(a, 1 - weight, b, weight, 0)


class Moving:
    def __init__(self, spec, size, base):
        assets = spec.data["assets"]
        fps = spec.data["output"]["fps"]
        self.base = base
        self.masks = {name: item for name, item in assets["masks"].items() if spec_extras.is_moving(item)}
        self.depth = assets["depth"] if spec_extras.is_moving(assets["depth"]) else None
        self.sources = {name: None if "shape" in item else mattes.open_source(item, spec.resolve, fps, f"mask:{name}")
                        for name, item in self.masks.items()}
        self.depth_source = None if self.depth is None else mattes.open_source(self.depth, spec.resolve, fps, "depth")
        self.kpx = size[0] / 1920.0
        self.made = OrderedDict()

    def check(self, base_size):
        for name, source in [*self.sources.items(), ("depth", self.depth_source)]:
            if source is not None:
                _check_aspect(f"mask:{name}" if name != "depth" else name, _Sized(source.size), base_size)

    def notes(self, duration):
        videos = [*((f"mask {name!r}", source) for name, source in self.sources.items()), ("depth", self.depth_source)]
        return ([] if self.base is None else self.base.notes(duration)) + [
            note for name, source in videos if isinstance(source, mattes.Video) for note in _unsteady(name, source.reader)]

    def key(self, t):
        """その時刻の素材の組（同じなら同じ絵の素材）。"""
        parts = [None if self.base is None else round(self.base.position(t), 6)]
        parts += [t if source is None else source.index(t) for source in self.sources.values()]
        parts.append(None if self.depth_source is None else self.depth_source.index(t))
        return tuple(parts)

    def close(self):
        self.made.clear()
        for source in [*self.sources.values(), self.depth_source, None if self.base is None else self.base.reader]:
            if source is not None:
                source.close()


class _Sized:
    def __init__(self, size):
        self.size = size


def assets_at(moving, assets, t):
    """時刻 t の Assets。動かない素材はそのまま共有する。"""
    target = assets.plate_size or assets.size
    kpx = moving.kpx
    if assets.plate_size is not None:            # camera.frame: source。出力幅 1920 換算の px → 板の画素
        kpx = kpx / max(assets.size[0] / target[0], assets.size[1] / target[1])
    changed = {}
    if moving.base is not None:
        plate_u8 = _crop_resize(moving.base.at(t), assets.box, target)
        changed.update(plate_u8=plate_u8, plate=to_linear(plate_u8))
    if moving.masks:
        changed["masks"] = {**assets.masks, **{name: mattes.at(item, moving.sources[name], t, assets.box, target, kpx)
                                               for name, item in moving.masks.items()}}
    if moving.depth_source is not None:
        values = np.clip(_crop_resize(mattes.channel_of(moving.depth_source.image(t), "auto"), assets.box, target), 0, 1)
        changed["depth"] = np.ascontiguousarray(1 - values if moving.depth["near"] == "black" else values, dtype=np.float32)
    return replace(assets, **changed)


def moment(ctx, t):
    """時刻 t の素材に差し替えた Context。動く素材が無ければ ctx のまま。"""
    if ctx.moving is None:
        return ctx
    from . import render
    key = ctx.moving.key(t)
    made = ctx.moving.made
    if key not in made:
        assets = assets_at(ctx.moving, ctx.assets, t)
        made[key] = (assets, *render.build_stage(ctx.spec.data, assets, ctx.size, ctx.effects, [], bool(ctx.moving.masks) or ctx.moving.depth is not None,
                                                 ctx.lights))
        while len(made) > KEEP:
            made.popitem(last=False)
    made.move_to_end(key)
    assets, background, planes, stack, lights, hole = made[key]
    return replace(ctx, assets=assets, background=background, planes=planes, stack=stack, lights=lights, hole=hole)


def open_base(spec):
    item = spec.data["assets"].get("video")
    if item is None:
        return None
    path = spec.resolve(item["path"])
    if not path.is_file():
        raise PipelineError(f"下地の動画が見つかりません: {item['path']}")
    return BaseVideo(item, path)
