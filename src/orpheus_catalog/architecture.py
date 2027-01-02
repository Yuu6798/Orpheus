"""オルフェウスエコシステムのパッケージ責務境界レジストリと疎結合 import 検査。

5 つの専門エンジン（model3d / terpsichore / daedalus / aether / athena）と本体（mv_pipeline / orpheus_catalog）の
単一責務およびファイル契約による疎結合（エンジン間の直接 Python import 禁止、カタログから実行層への逆依存禁止）を定義・検査する。
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PackageRole:
    package: str
    root: str
    responsibility: str
    canonical_for: tuple[str, ...]
    allowed_ecosystem_imports: frozenset[str]


ECOSYSTEM_ROLES: tuple[PackageRole, ...] = (
    PackageRole(
        package="orpheus_catalog",
        root="src/orpheus_catalog",
        responsibility="中立カタログ・評価/成熟度/形式台帳・共通極小基盤（foundation）",
        canonical_for=("catalog", "evaluations", "maturity", "formats", "foundation"),
        allowed_ecosystem_imports=frozenset({"orpheus_catalog"}),
    ),
    PackageRole(
        package="mv_pipeline",
        root="src/mv_pipeline",
        responsibility="MV 制作オーケストレーション・FX/字幕/音声/検品/ゲート・引き渡し",
        canonical_for=("orchestration", "fx", "lyrics", "gate", "inspection", "handoff", "archive", "song", "workflow"),
        allowed_ecosystem_imports=frozenset({"mv_pipeline", "orpheus_catalog"}),
    ),
    PackageRole(
        package="model3d",
        root="tools/model3d/src/model3d",
        responsibility="レシピ駆動 3D 造形・Blender アダプタ・構造検査",
        canonical_for=("blender_modeling", "vrm_export", "recipe_checks"),
        allowed_ecosystem_imports=frozenset({"model3d"}),
    ),
    PackageRole(
        package="terpsichore",
        root="tools/terpsichore/src/terpsichore",
        responsibility="音楽拍からの振付生成・身体軌道リターゲット・接地 IK",
        canonical_for=("choreography", "body_retarget", "foot_grounding"),
        allowed_ecosystem_imports=frozenset({"terpsichore"}),
    ),
    PackageRole(
        package="daedalus",
        root="tools/daedalus/src/daedalus",
        responsibility="設定画からの決定論的キャラ構築・揺れ物理・距離場接触・描画前静的検査・原画時刻計画",
        canonical_for=("sheet_craft", "secondary_physics", "surface_contact", "preflight_gate", "keyframe_planning"),
        allowed_ecosystem_imports=frozenset({"daedalus"}),
    ),
    PackageRole(
        package="aether",
        root="tools/aether/src/aether",
        responsibility="決定論的 3D 描画・Laplace 照明予測描写・表面投影/中割り補間エンジン",
        canonical_for=("gaussian_rendering", "laplace_prediction", "surface_keyflow_interpolation"),
        allowed_ecosystem_imports=frozenset({"aether"}),
    ),
    PackageRole(
        package="athena",
        root="tools/athena/src/athena",
        responsibility="譜面からの決定論的アクション動作生成（疾走・着地・刀・槍・被弾の因果）と、出来た動きの機械検査",
        canonical_for=("action_choreography", "weapon_kinematics", "causal_hits"),
        allowed_ecosystem_imports=frozenset({"athena"}),
    ),
)

ALL_ECOSYSTEM_PACKAGES = frozenset(role.package for role in ECOSYSTEM_ROLES)


def _top_level_ecosystem_imports(tree: ast.AST) -> set[str]:
    """モジュールトップレベルで直接 import しているエコシステム内パッケージ名を返す。"""
    found: set[str] = set()
    body = getattr(tree, "body", ())
    for node in body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                head = alias.name.partition(".")[0]
                if head in ALL_ECOSYSTEM_PACKAGES:
                    found.add(head)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            head = node.module.partition(".")[0]
            if head in ALL_ECOSYSTEM_PACKAGES:
                found.add(head)
    return found


def check_package_boundaries(repo_root: Path) -> list[str]:
    """エコシステム内のトップレベル直接 import が疎結合境界に違反していないか AST で検査する。"""
    violations: list[str] = []
    for role in ECOSYSTEM_ROLES:
        pkg_dir = repo_root / role.root
        if not pkg_dir.is_dir():
            continue
        for py_file in sorted(pkg_dir.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            tree = ast.parse(py_file.read_bytes(), filename=str(py_file))
            imported = _top_level_ecosystem_imports(tree)
            forbidden = sorted(imported - role.allowed_ecosystem_imports)
            if forbidden:
                rel = py_file.relative_to(repo_root).as_posix()
                violations.append(f"{rel}: top-level import of {forbidden} violates {role.package} boundary")
    return violations
