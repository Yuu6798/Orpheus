"""何枚かの視点の絵 → 初期モデル。利用者が用意した Hunyuan3D-2mv（別の仮想環境・手元の重み）を呼ぶ口。

    python hunyuan3d_mv_initial_model.py VIEWS.json OUT_DIR --weights 重みのフォルダー --weights-sha256 重みのファイルの sha256
           --license-accepted [--subfolder hunyuan3d-dit-v2-mv] [--weights-file model.fp16.safetensors] [--variant fp16]
           [--steps 30] [--resolution 256] [--seed 20261103] [--device cuda]

**本物では確かめていない**。引数の確かめ・重みの照合・視点の渡し方・終了コードだけを、偽の hy3dgen で試験した。
- コードも重みも同梱せず、取得もしない（HF_HUB_OFFLINE=1 で動かす）。重みは Tencent Hunyuan 3D 2.0 Community License で、
  使える地域・用途・規模の条件がある。利用者が条件を読んで同意したときだけ --license-accepted を付ける。付けなければ、
  何も読み込まずに終了コード 2。
- 重みのファイルの sha256 が渡した値と違えば、読み込まずに終了コード 2。空か非有限のメッシュは 3。
- 渡せる視点は front・left・back・right（正面から 90 度ごと）だけ。座標は 上 +Y・正面 +Z とみなすので、設定に
  "axes": {"up": "+Y", "forward": "+Z"} を書く。左右の約束が違うときは、generate.initial_model_views の輪郭の照合で
  「左右を裏返すと合う」と出る。
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

NAMES = {0: "front", 90: "left", 180: "back", 270: "right"}


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def checked(args):
    """重い依存を読み込む前の確かめ。視点の {名前: 絵のパス} と、重みの sha256 を返す。"""
    if not args.license_accepted:
        raise ValueError("重みの利用条件（Tencent Hunyuan 3D 2.0 Community License）を読み、同意できるときだけ --license-accepted を付けてください")
    views = {}
    for row in json.loads(args.views.read_text(encoding="utf-8"))["views"]:
        name = NAMES.get(row["azimuth"])
        if name is None:
            raise ValueError(f"渡せる視点は 0・90・180・270 度だけです: {row['name']}（{row['azimuth']} 度）")
        views[name] = row["path"]
    if "front" not in views:
        raise ValueError("正面の視点が要ります")
    sha = digest(args.weights / args.subfolder / args.weights_file)
    if sha != args.weights_sha256.lower():
        raise ValueError(f"重みの sha256 が渡した値と違います: {sha}")
    return views, sha


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("views", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--weights-sha256", required=True)
    parser.add_argument("--license-accepted", action="store_true")
    parser.add_argument("--subfolder", default="hunyuan3d-dit-v2-mv")
    parser.add_argument("--weights-file", default="model.fp16.safetensors")
    parser.add_argument("--variant", default="fp16")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261103)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    try:
        views, sha = checked(args)
    except (OSError, ValueError, KeyError) as error:
        print(f"backend input verification failed: {error}", file=sys.stderr)
        return 2
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import numpy as np
    import torch
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    from PIL import Image
    began = time.monotonic()
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(str(args.weights), subfolder=args.subfolder, variant=args.variant, device=args.device)
    images = {name: Image.open(path).convert("RGBA") for name, path in views.items()}
    mesh = pipeline(image=images, num_inference_steps=args.steps, octree_resolution=args.resolution, num_chunks=20000,
                    generator=torch.manual_seed(args.seed), output_type="trimesh")[0]
    vertices, faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, int)
    if not len(vertices) or not len(faces) or not np.isfinite(vertices).all():
        print("生成したメッシュが空か、非有限の値を含みます", file=sys.stderr)
        return 3
    args.out_dir.mkdir(parents=True, exist_ok=True)
    obj = args.out_dir / "initial_model.obj"
    lines = ["# initial model from several views"]
    lines.extend(f"v {x!r} {y!r} {z!r}" for x, y, z in vertices.tolist())
    lines.extend(f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces.tolist())
    obj.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = {"backend": "Hunyuan3D-2mv", "single_view_only": False, "views": sorted(views), "weights_sha256": sha, "steps": args.steps,
              "resolution": args.resolution, "seed": args.seed, "device": args.device, "torch": str(torch.__version__),
              "vertices": len(vertices), "triangles": len(faces), "seconds": round(time.monotonic() - began, 2), "obj_sha256": digest(obj)}
    (args.out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"obj": str(obj), "vertices": len(vertices), "triangles": len(faces)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
