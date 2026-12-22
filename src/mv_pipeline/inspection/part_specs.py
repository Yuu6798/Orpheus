"""部位の箱の設定（extras "parts"）の読み込み。cv2 を使わない（設定を読むだけのコマンドからも呼ぶ）。"""
from pathlib import Path

from ..io import PipelineError, read_json, sha256

TRACK_SCHEMA = "inspect-part-track/0.1"


def load_specs(raw, base):
    """設定の parts → [{"name", "box"|"track", "space"}]。省略なら None（人物の切り抜きから 3 つ）。"""
    if raw is None:
        return None
    out = []
    for item in raw:
        spec = {k: v for k, v in item.items() if not k.startswith("x_")}
        if spec["name"] in {s["name"] for s in out}:
            raise PipelineError(f"parts の name が重なっています: {spec['name']}")
        if "track" in spec:
            path = (Path(base) / spec["track"]).resolve()
            if not path.is_file():
                raise PipelineError(f"parts の track が見つかりません: {spec['track']}")
            data = read_json(path)
            frames = data.get("frames") if isinstance(data, dict) and data.get("schema_version") == TRACK_SCHEMA else None
            if not isinstance(frames, dict) or not frames:
                raise PipelineError(f"parts の track は {TRACK_SCHEMA} の frames（コマ番号 → [x0, y0, x1, y1]）にしてください: {spec['track']}")
            boxes = {}
            for key, box in frames.items():
                if not str(key).isdigit() or not _box_ok(box):
                    raise PipelineError(f"parts の track のコマ {key} の箱は、画面の割合の [x0, y0, x1, y1] にしてください: {box!r}")
                boxes[int(key)] = [float(v) for v in box]
            spec.update(boxes=boxes, sha256=sha256(path))
        elif not _box_ok(spec["box"]):
            raise PipelineError(f"parts の box は x0 < x1・y0 < y1 にしてください: {spec['box']}")
        out.append(spec)
    return out


def _box_ok(box):
    return (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1 for v in box)
            and box[0] < box[2] and box[1] < box[3])
