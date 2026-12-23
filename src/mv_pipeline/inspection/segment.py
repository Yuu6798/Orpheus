"""人物の切り抜きの外部プログラム（--segmenter）への依頼と、クリップの前景の用意。

依頼の束: request.json（inspect-mask-request/0.1）と frames/NNNNNN.jpg（コマ番号の名前）。
返答: {output} のフォルダーに、同じ番号の NNNNNN.png を 1 コマに 1 枚（人物が白、または透明の外が人物）。1 枚でも足りなければ止める。
"""
import hashlib
from pathlib import Path

from PIL import Image

from ..io import PipelineError, atomic_json
from . import external, masks, video

REQUEST_SCHEMA = "inspect-mask-request/0.1"
LABEL = "切り抜き"
WHERE = "docs/inspect.md の「緑背景でない動画」"
MAX_SIDE = 1024
BASIS = {"masks": "given", "program": "external_program", "estimate": "estimated"}
BASIS_TEXT = {"masks": "渡されたマスク", "program": "外部プログラムの切り抜き", "estimate": "依存なしの推定の切り抜き"}


def load(path):
    return external.load(path, LABEL, WHERE, timeout_s=3600)


def check_config(cfg, adapter, allow_send):
    """重い処理の前に、前景の書き方と --segmenter の組み合わせを確かめる。"""
    kinds = [c["foreground"] or cfg.foreground for c in cfg.clips] or [cfg.foreground]
    wanted = any(k and k["kind"] == "program" for k in kinds)
    if wanted and adapter is None:
        raise PipelineError(f'foreground "program" には --segmenter で切り抜きの外部プログラムの設定が要ります（{WHERE}）')
    if adapter is not None and not wanted:
        raise PipelineError('--segmenter は foreground に "program" と書いたクリップにだけ使います')
    if adapter is not None:
        external.require_send(adapter, allow_send, LABEL, "動画のコマ")


def digest(path):
    """マスク列の sha256（名前と中身。動画なら中身だけ）。"""
    path = Path(path)
    found = hashlib.sha256()
    for file in video.sequence(path, "マスク", None) if path.is_dir() else [path]:
        found.update(file.name.encode("utf-8") + b"\0" if path.is_dir() else b"")
        with file.open("rb") as stream:
            while chunk := stream.read(1 << 20):
                found.update(chunk)
    return found.hexdigest()


def _call(clip, spec, start, end, out, adapter):
    """外部プログラムにコマを渡し、コマごとのマスクを out/masks/<クリップ>/ に受け取る。"""
    packet, answer = Path(out) / "segment_request" / clip["id"], Path(out) / "masks" / clip["id"]
    (packet / "frames").mkdir(parents=True)
    answer.mkdir(parents=True)
    info, limit = clip["info"], spec.get("max_side", MAX_SIDE)
    size = video.even_size(info["width"], info["height"], int(info["width"] * min(1.0, limit / max(info["width"], info["height"]))))
    rows = []
    for index, rgb in video.frames(clip["path"], size, info, start, end):
        name = f"{index:06d}"
        Image.fromarray(rgb).save(packet / "frames" / f"{name}.jpg", quality=95)
        rows.append({"frame": index, "file": f"frames/{name}.jpg", "mask": f"{name}.png"})
    atomic_json(packet / "request.json", {"schema_version": REQUEST_SCHEMA, "clip": clip["id"], "size": list(size), "frames": rows,
                                          "output": "{output} のフォルダーに、mask の名前で人物が白（または透明の外が人物）の PNG を 1 コマに 1 枚"})
    external.run(adapter, {"request": packet / "request.json", "output": answer, "packet": packet}, answer, answer / "adapter.log", LABEL)
    missing = [row["frame"] for row in rows if not (answer / row["mask"]).is_file()]
    if missing:
        raise PipelineError(f"{LABEL} のプログラムのマスクが {len(missing)} コマ分ありません（最初はコマ {missing[0]}。{clip['id']}）")
    extra = [p.name for p in sorted(answer.iterdir()) if video.is_image(p) and p.name not in {row["mask"] for row in rows}]
    if extra:
        raise PipelineError(f"{LABEL} のプログラムが、依頼に無い画像を書きました: {extra[:3]}")
    return answer


def provider(clip, cfg, size, start, end, out, adapter):
    """クリップの前景 → コマごとのマスクを返す口（masks.Checked）。key・box・none なら None。clip["mask"] に素性を書く。"""
    spec = clip["foreground"] or {"kind": "none"}
    kind = spec["kind"]
    if kind not in BASIS:
        return None
    if video.is_image(clip["path"]):
        raise PipelineError(f"{clip['id']}: 静止画の前景には key か box を使ってください")
    record = {"kind": kind, "basis": BASIS[kind]}
    if kind == "masks":
        path = cfg.resolve(spec["path"])
        source = masks.given(spec, path, size, start, end)
        record.update(path=spec["path"], sha256=digest(path))
    elif kind == "program":
        folder = _call(clip, spec, start, end, out, adapter)
        source = masks.Files(folder, size, start, end, first=start)
        record.update(external.record(adapter), masks=f"masks/{clip['id']}")
    else:
        source = masks.Estimated(clip["path"], clip["info"], size, start, end, spec)
        record["method"] = spec["method"]
        clip.setdefault("notes", []).extend(source.notes)
    clip["mask"] = record
    return masks.Checked(source, start, end)


def finish(clip, checked, out):
    """面積の要約と確かめ用の画を残す。→ 使えない切り抜きなら理由。"""
    record = clip["mask"]
    record.update(checked.summary(), preview=f"masks/{clip['id']}.jpg")
    checked.save(Path(out) / record["preview"])
    problem = checked.problem()
    record["used"] = problem is None
    if problem is None:
        clip.setdefault("notes", []).append(f"人物の切り抜きは{BASIS_TEXT[record['kind']]}です。形状・衣装・位置の信号には切り抜きの誤りも混ざります。"
                                            f"`{record['preview']}` で縁を確かめてください")
    return problem
