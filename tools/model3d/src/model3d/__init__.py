"""model3d — 自作の 3D モデリングツール（Orpheus の外部ツール）。

設定画または既存モデルから、部位・骨の対応（SemanticMap）、加工レシピ（RecipeGraph）の実行、形状と動作の検査、
書き出しまでを**レシピと記録**で進める共通処理。Blender・生成器・リギングは別プロセスに置き、入力ファイル・設定・
結果ファイルで受け渡す。Orpheus（mv_pipeline）とは**出力ファイルと制作記録（RunRecord）**だけで接続し、
このパッケージは mv_pipeline を import しない（逆も同じ）。

- 決定論: 同じ入力・設定・コード版なら同じ出力（LLM もネットワークも使わない）。
- 採点しない: 検査は構造と数値の検査（`pass`）で、見た目の採否は人の判定（RunRecord の `adopted`）。
- 固有の値を持たない: 部品番号・特定サービスの骨名・絶対パスは preset と recipe に置き、共通処理は役割名を参照する。
"""
import hashlib
import os
from pathlib import Path

VERSION = "0.1.0"
PACKAGE_DIR = Path(__file__).resolve().parent
_FINGERPRINT_CACHE = (None, None)

SCHEMAS = {
    "mesh": "model3d-mesh/0.1",
    "asset-manifest": "model3d-asset-manifest/0.1",
    "semantic-map": "model3d-semantic-map/0.1",
    "correspondence": "model3d-correspondence/0.1",
    "recipe": "model3d-recipe/0.1",
    "observation": "rea-3d-observation/0.1",
    "run": "model3d-run/0.1",
    "rig": "model3d-rig/0.1",
    "preset": "model3d-preset/0.1",
    "handoff": "model3d-handoff/0.1",
    "initial-model": "model3d-initial-model/0.1",
    "stage-track": "model3d-stage-track/0.1",
    "frames": "model3d-frames/0.1",
    "stage-plan": "model3d-stage-plan/0.1",
    "light-keys": "model3d-light-keys/0.1",
    "bone-path": "model3d-bone-path/0.1",
    "passes": "model3d-passes/0.1",
    "cameras": "model3d-cameras/0.1",
    "orbit-plan": "model3d-orbit-plan/0.1",
    "shot-plan": "model3d-shot-plan/0.1",
    "light-plan": "model3d-light-plan/0.1",
    "light-track": "model3d-light-track/0.1",
}


def fingerprint():
    """パッケージのコード（.py と .schema.json）の sha256。キャッシュ key に入れ、コードが変わったら再実行させる。"""
    global _FINGERPRINT_CACHE
    entries = []
    root = str(PACKAGE_DIR)
    stack = [(root, "")]
    while stack:
        dirpath, prefix = stack.pop()
        with os.scandir(dirpath) as it:
            for entry in it:
                name = entry.name
                if entry.is_dir(follow_symlinks=False):
                    if name != "__pycache__":
                        stack.append((entry.path, f"{prefix}{name}/"))
                elif name.endswith((".py", ".json")):
                    st = entry.stat(follow_symlinks=False)
                    entries.append((f"{prefix}{name}", entry.path, st.st_mtime_ns, st.st_size))
    entries.sort(key=lambda e: e[0])
    sig = tuple((rel, mtime, size) for rel, _, mtime, size in entries)
    if _FINGERPRINT_CACHE[0] == sig:
        return _FINGERPRINT_CACHE[1]
    digest = hashlib.sha256()
    for rel, full, _, _ in entries:
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        with open(full, "rb") as fh:
            digest.update(fh.read())
        digest.update(b"\0")
    value = digest.hexdigest()
    _FINGERPRINT_CACHE = (sig, value)
    return value
