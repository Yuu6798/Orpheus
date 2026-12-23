"""動画の口の位置を、手で付けた印から追う。"""
import math
from contextlib import closing
from pathlib import Path

from ..io import atomic_json, read_json
from ..validate import require


def _mouth_track_parser(commands):
    parser = commands.add_parser("mouth-track", help="手で付けた口の印を動画の動きで追い、lipsync の位置の JSON を作る",
                                 description="カットごとに 1 つ以上の印（口角の中点・口幅・角度）を付けると、次の印かカットまで顔の動きを追う。"
                                             "顔や口は自動で探さない。追った位置は推定で、見失った区間には口を描かない。")
    parser.add_argument("video", type=Path, help="口を重ねる固定 fps の動画")
    parser.add_argument("--key", nargs=5, type=float, action="append", default=[], metavar=("FRAME", "X", "Y", "WIDTH", "ANGLE"),
                        help="印。コマ番号（0 始まり）、口角の中点、口幅（画素）、反時計回りの角度。複数可")
    parser.add_argument("--keys", type=Path, help="印の JSON（[[コマ, x, y, 幅, 角度], …] か、既にある track。この道具の track は人の印 marked_frames のコマだけを使う）")
    parser.add_argument("--cut", type=int, action="append", default=[], metavar="FRAME", help="カットの最初のコマ（明るさの近いカットは自動では切れない）")
    parser.add_argument("--out", type=Path, required=True, help="書き出す track の JSON（新しいファイル）")


def mouth_track_command(args):
    try:
        from ..fx import overlay
        from ..mouth_follow import follow
    except ImportError as exc:
        raise ValueError(f"mouth-track には fx extra が必要です（{exc}）") from exc
    require(not args.out.exists(), f"出力先が既にあります: {args.out}")
    rows = list(args.key)
    if args.keys:
        data = read_json(args.keys)
        found = data.get("keys", []) if isinstance(data, dict) else data
        require(isinstance(found, list), "印の JSON は [[コマ, x, y, 幅, 角度], …] か、既にある track です")
        if isinstance(data, dict) and isinstance(data.get("marked_frames"), list):
            # この道具が追って推した位置を、人の印として使い直さない
            found = [row for row in found if isinstance(row, list) and row and row[0] in data["marked_frames"]]
        rows += found
    keys = {}
    for row in rows:
        require(isinstance(row, list) and len(row) == 5 and all(type(v) in (int, float) and math.isfinite(v) for v in row) and row[0] == int(row[0]),
                "印は [コマ番号, x, y, 幅, 角度] で指定してください（顔の向き yaw・pitch は追えないので、track に後から足します）")
        require(int(row[0]) not in keys, f"印のコマが重なっています: {int(row[0])}")
        keys[int(row[0])] = tuple(row[1:5])
    require(keys, "--key か --keys で口の印を 1 つ以上付けてください")
    base = overlay.describe_base(args.video)
    require(base["kind"] == "video", "動画を指定してください")
    width, height = base["size"]
    for frame, (x, y, span, _) in keys.items():
        require(0 <= x < width and 0 <= y < height and 4 <= span <= max(width, height), f"コマ {frame}: 印を画面の内側、幅を 4 画素以上にしてください")
    with closing(overlay._base_frames(base, base["frames"])) as frames:
        track, record = follow(frames, keys, size=(width, height), fps=base["fps"], count=base["frames"], cuts=set(args.cut))
    atomic_json(args.out, {**track, "video_sha256": base["sha256"]})
    return {"track": str(args.out), "frames": base["frames"], "fps": base["fps"], "estimated": True, **record}
