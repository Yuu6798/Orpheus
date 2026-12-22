"""mv overlay を区間で描くときの描き手と key（segments.py が使う）。連番のレイヤーは、その区間で使うコマの sha256 だけが key に入るので、
差し替えたコマを含む区間だけを描き直す。動画のレイヤーと土台の動画は全体の sha256 が入る。"""
from typing import ClassVar

from . import overlay
from .segments import key_of, split


class Source:
    warnings: ClassVar[list] = []

    def __init__(self, base, layers, n_frames):
        self.base, self.layers, self.total = base, layers, n_frames
        self.stream, self.next = None, None

    def frame(self, i):
        if self.stream is None or i != self.next:      # 区間の頭。そこから先を順に読む
            self.close()
            self.stream = overlay.frames(self.base, self.layers, self.total, first=i)
        self.next = i + 1
        return next(self.stream)

    def extra(self, i):
        return None

    def close(self):
        if self.stream is not None:
            self.stream.close()
        self.stream = None


def open_source(**options):
    return Source(**options)


def plan(base, layers, n_frames, common):
    chunks = split(n_frames)
    simple = all(overlay.plain(layer) for layer in layers)       # 重ねる式は、全部のレイヤーを見て決まる
    keys = []
    for first, last in chunks:
        view = []
        for layer in layers:
            options = layer["options"]
            item = {"kind": layer["kind"], "size": layer["size"], "options": options}
            if layer["kind"] == "image":
                if all(overlay.opacity_at(layer, i, base["fps"]) <= 0 for i in range(first, last)):
                    continue
                item["sha256"] = layer["sha256"]
            elif layer["kind"] == "video":
                item["sha256"] = layer["sha256"]
            else:
                start = options["first_frame"]
                numbered = {f["number"]: f["sha256"] for f in layer["files"]} if start is not None else None
                item["files"] = [layer["files"][i]["sha256"] if numbered is None else numbered.get(start + i) for i in range(first, last)]
                item["options"] = {k: v for k, v in options.items() if k != "first_frame"}
            view.append(item)
        keys.append(key_of({"kind": "overlay", "base": {k: v for k, v in base.items() if k != "path"}, "layers": view, "simple": simple,
                            "frames": [first, last], **common}))
    return chunks, keys
