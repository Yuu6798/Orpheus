"""fx render を区間で描くときの描き手と key（segments.py が使う）。1 つの spec は全部の区間に関わるので、使い回せるのは
音声・crf・書き出しの形式・描く版だけを変えたときと、途中で止まったときの続き。主な目的は --jobs の並列。"""
from ..encode_colors import to16
from ..io import PipelineError
from . import timeline
from .segments import key_of, split


class Source:
    def __init__(self, path, digest, scale, variant, start, no_look, no_overlays, deep):
        from . import render, runs, spec
        sp = spec.load_spec(path)
        if sp.sha256 != digest:
            raise PipelineError("描画の途中で spec が書き換えられました。もう一度実行してください")
        sp, _ = runs.resolve_look(sp, no_look)
        sp, _, _ = runs.resolve_overlays(sp, no_overlays)
        self._frame, self.variant, self.start, self.deep = render.frame, variant, start, deep
        self.ctx = render.prepare(sp, scale)

    def notes(self, first, last):
        return []               # 注意は、呼ぶ側の prepare が全部集めている

    def frame(self, i):
        image = self._frame(self.ctx, timeline.frame_time(i, self.ctx.fps, self.start), self.variant, deep=self.deep)
        return to16(image) if self.deep else image

    def extra(self, i):
        return None

    def close(self):
        pass


def open_source(**options):
    return Source(**options)


def plan(sp, assets, overlays, variant, start, n_frames, common):
    view = {k: v for k, v in sp.data.items() if k not in ("audio", "faces")}
    view["output"] = {k: v for k, v in sp.data["output"].items() if k != "crf"}
    chunks = split(n_frames)
    shared = {"kind": "render", "view": view, "assets": {k: v["sha256"] for k, v in assets.items() if k != "audio"}, "overlays": overlays,
              "variant": variant, "start": start, **common}
    return chunks, [key_of({**shared, "frames": [first, last]}) for first, last in chunks]
