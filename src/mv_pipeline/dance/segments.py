"""dance render を区間で描くときの描き手と key（fx/segments.py が使う）。

key は、コマごとに「どの素材のどのコマを、どの行列で置き、どの字とフラッシュを重ねるか」まで決めた値と、正規化した spec の残り全部から作る。
clip・歌詞・カメラ・フラッシュの一部を変えたとき、置き方の変わらない区間は描き直さない。残りから除くのは、コマごとの値に入っているものと
音声だけで（COVERED）、知らない項目は key に入る。hooks つきの run は spec 全体が key に入る。
"""
from ..fx import timeline
from ..fx.segments import key_of, split
from ..io import PipelineError


class Source:
    def __init__(self, path, digest, scale, out, hooks, start):
        from . import compose
        from . import spec as dancespec
        from .hooks import Hooks
        sp = dancespec.load_spec(path)
        if sp.sha256 != digest:
            raise PipelineError("描画の途中で spec が書き換えられました。もう一度実行してください")
        self._frame, self.start = compose.frame, start
        self.ctx = compose.prepare(sp, scale, out, None if hooks is None else Hooks(hooks))

    def notes(self, first, last):
        return []               # 注意は、呼ぶ側の prepare が全部集めている

    def frame(self, i):
        return self._frame(self.ctx, timeline.frame_time(i, self.ctx.fps, self.start))

    def extra(self, i):
        return None

    def close(self):
        self.ctx.close()


def open_source(**options):
    return Source(**options)


# 絵への効き方が、コマごとの値（_frame_state と、映る行）に入っているもの。ui_regions は注意だけ、rows・fit は置き方と注意だけに使う
COVERED = {"spec": ("audio", "duration_s", "beats", "cues", "camera", "flashes", "performer", "lyrics", "output"),
           "performer": ("clips", "placement", "fit", "rows", "frame_rounding", "replace_frames"),
           "lyrics": ("lines", "layers", "ui_regions"), "output": ("crf",)}


def _rest(data, part):
    return {k: v for k, v in data.items() if k not in COVERED[part]}


def _frame_state(ctx, digests, t):
    """時刻 t の絵を決める値（素材のコマ・行列・フラッシュ）。"""
    from . import compose
    state, camera = ctx.camera.state(t), ctx.camera
    samples = camera.blur_states(t)
    parallax = ctx.spec.data["stage"]["parallax"]
    shown = []
    for index, number, weight in ctx.clips.mapping(t):
        clip, place = ctx.clips.clips[index], ctx.place[index]
        still = ctx.clips.image_for(clip, number)
        shown.append([digests[f"clip:{clip['path']}"], None if still is None else digests[f"replace:{still.path}"], number, weight, clip["kind"],
                      place["size"], place["flip"], place["scale"], compose._origin(place, number),
                      None if (shift := compose.shift_matrix(ctx, index, number, t)) is None else shift.tolist()])
    flashes = [[strength, [float(v) for v in color], mode] for strength, color, mode in compose._active_flashes(ctx, t)]
    return [t, ctx.stage.frame_number(t), [camera.matrix(item).tolist() for item in (samples or [state])],
            [camera.matrix(item, parallax).tolist() for item in (samples or [state])], shown, flashes]


def _digests(ctx):
    from ..io import sha256
    spec = ctx.spec
    found = {f"clip:{clip['path']}": sha256(spec.resolve(clip["path"])) for clip in ctx.clips.clips}
    return {**found, **{f"replace:{image.path}": sha256(image.path) for image in ctx.clips.replacements.images.values()}}


def plan(ctx, assets, start, n_frames, common):
    """(区間, key) の並び。区切りは人物の切れ目。"""
    data, fps = ctx.spec.data, ctx.fps
    times = [timeline.frame_time(i, fps, start) for i in range(n_frames)]
    chunks = split(n_frames, [next((i for i, t in enumerate(times) if t >= seam), n_frames) for seam in ctx.clips.seams()])
    if common.get("hooks") is not None:
        shared = {"kind": "dance", "spec": data, "assets": {k: v["sha256"] for k, v in assets.items()}, "start": start, **common}
        return chunks, [key_of({**shared, "frames": list(chunk)}) for chunk in chunks]
    digests = _digests(ctx)
    lyrics = data["lyrics"]
    files = {name: item["sha256"] for name, item in assets.items() if name == "stage" or name.startswith("font")}
    shared = {"kind": "dance", "spec": _rest(data, "spec"), "performer": _rest(data["performer"], "performer"), "lyrics": _rest(lyrics, "lyrics"),
              "output": _rest(data["output"], "output"), "files": files, **common}
    layers = {layer["name"]: (order, layer) for order, layer in enumerate(lyrics["layers"])}
    keys = []
    for first, last in chunks:
        rows = []
        for item, line in zip(lyrics["lines"], ctx.lines, strict=True):
            if any(line.start <= t < line.end for t in times[first:last]):
                rows.append([item, line.start, line.end, line.box_px, line.pixel, list(line.center), layers[line.layer]])
        keys.append(key_of({**shared, "lines": rows, "states": [_frame_state(ctx, digests, t) for t in times[first:last]], "count": last - first}))
    return chunks, keys
