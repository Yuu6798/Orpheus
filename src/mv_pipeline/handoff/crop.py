"""マスク編集で送れる元絵の寸法と、大きい絵の切り出し枠の決め方（`mv handoff`）。画像は読み書きしない。"""
from __future__ import annotations

from ..io import PipelineError

ASPECT_RATIOS = (
    "1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4",
    "9:16", "16:9", "21:9", "1:4", "4:1", "1:8", "8:1",
)
_ASPECT_PAIRS = tuple(tuple(int(x) for x in r.split(":")) for r in ASPECT_RATIOS)

MASK_EDIT_MIN_SIDE = 512
MASK_EDIT_MAX_SIDE = 2048            # 自動の切り出し枠の 1 辺の上限
# 送れる元絵の上限は、公式文書では「2K のパッチの枠」。数値は書かれていないので、2K の出力寸法の表（2048×2048・2720×1530・
# 1024×4096 など）がどれも収まる 32 px 角 4,096 枚とした（`scripts/gemini_common.py` と同じ値）。
MASK_EDIT_PATCH = 32
MASK_EDIT_MAX_PATCHES = 4096
MASK_EDIT_MAX_ASPECT = 8.0
DEFAULT_CROP_MARGIN = 128


def fits_edit_budget(width: int, height: int) -> bool:
    return -(-width // MASK_EDIT_PATCH) * -(-height // MASK_EDIT_PATCH) <= MASK_EDIT_MAX_PATCHES


def validate_edit_dimensions(width: int, height: int) -> None:
    """公式マスク編集の寸法条件（512×512 以上、2K の枠以下、縦横比 8:1 以下）を検証する。"""
    if width < MASK_EDIT_MIN_SIDE or height < MASK_EDIT_MIN_SIDE:
        raise PipelineError(f"マスク編集の元絵は幅・高さとも {MASK_EDIT_MIN_SIDE} px 以上必要です（現在 {width}×{height}）")
    if not fits_edit_budget(width, height):
        raise PipelineError(f"マスク編集の元絵は 2K の枠（{MASK_EDIT_PATCH} px 角 {MASK_EDIT_MAX_PATCHES:,} 枚。2048×2048・2720×1530 相当）"
                            f"までです（現在 {width}×{height}）。regions で範囲を指定すると、まわりだけを切り出して送れます")
    if max(width / height, height / width) > MASK_EDIT_MAX_ASPECT:
        raise PipelineError(f"マスク編集の元絵の縦横比は {MASK_EDIT_MAX_ASPECT:g}:1 以下にしてください（現在 {width}×{height}）")


def _choose_crop_size(width: int, height: int, need_w: int, need_h: int, max_side: int) -> tuple[int, int]:
    """切り出し枠 (crop_w, crop_h) を決める。

    1. 1024² または max_side² の正方形が元絵に収まり need_w/need_h を包含できればそれを採用（1:1）。
    2. 細長い元絵（例: 4096×1024）で正方形を取れない場合は、API の 14 種縦横比（ASPECT_RATIOS）に合う
       切り出しサイズから need_w/need_h を包含し元絵と 512..max_side に収まる最小面積のものを選ぶ。
    """
    if width < MASK_EDIT_MIN_SIDE or height < MASK_EDIT_MIN_SIDE:
        raise PipelineError(
            f"元絵の短辺がマスク編集の最小サイズ {MASK_EDIT_MIN_SIDE} px 未満です（{width}×{height}）"
        )
    # まず 1:1 の 1024² / max_side² を優先
    for side in (1024, max_side):
        if side <= max_side and side <= width and side <= height and need_w <= side and need_h <= side:
            return side, side

    # 細長い元絵: 短辺（または 1024 / max_side）を基準に 14 種の公式縦横比の候補を探索
    candidates = []
    anchors_h = sorted({h for h in (height, min(height, 1024), min(height, max_side)) if MASK_EDIT_MIN_SIDE <= h <= max_side})
    anchors_w = sorted({w for w in (width, min(width, 1024), min(width, max_side)) if MASK_EDIT_MIN_SIDE <= w <= max_side})
    for rw, rh in _ASPECT_PAIRS:
        for ch in anchors_h:
            cw = int(round(ch * rw / rh))
            if MASK_EDIT_MIN_SIDE <= cw <= min(width, max_side) and cw >= need_w and ch >= need_h:
                candidates.append((cw * ch, cw, ch))
        for cw in anchors_w:
            ch = int(round(cw * rh / rw))
            if MASK_EDIT_MIN_SIDE <= ch <= min(height, max_side) and cw >= need_w and ch >= need_h:
                candidates.append((cw * ch, cw, ch))
    if candidates:
        candidates.sort()
        _, cw, ch = candidates[0]
        return cw, ch

    raise PipelineError(
        f"変更範囲と余白（{need_w}×{need_h}）を、元絵（{width}×{height}）の内側で "
        f"512〜{max_side} px・公式縦横比の切り出し枠に収められません。範囲を分割するか crop_margin を小さくしてください"
    )


def plan_edit_crop(width, height, regions, scale=1.0, margin=DEFAULT_CROP_MARGIN, max_side=MASK_EDIT_MAX_SIDE):
    """大きい絵（幅か高さが max_side を超える）のマスク編集用に、範囲を囲む切り出し箱 [x0, y0, x1, y1] を決める。

    - 元絵が max_side 以下なら None（切り出し不要）。
    - 切り出し箱は整数座標で元絵の内側にクランプするため、拡縮なしでそのまま貼り戻せる。
    """
    if max(width, height) <= max_side:
        return None
    if not regions:
        raise PipelineError(f"元絵が {max_side} px を超える（{width}×{height}）ため、切り出しに regions が必要です")
    xs0 = [int(round(r[0] * scale)) for r in regions]
    ys0 = [int(round(r[1] * scale)) for r in regions]
    xs1 = [int(round(r[2] * scale)) for r in regions]
    ys1 = [int(round(r[3] * scale)) for r in regions]
    rx0, ry0, rx1, ry1 = max(0, min(xs0)), max(0, min(ys0)), min(width, max(xs1)), min(height, max(ys1))
    # 端の近くでは画像の外へはみ出す余白を切り詰めて必要幅・高さを求める
    eff_x0, eff_x1 = max(0, rx0 - margin), min(width, rx1 + margin)
    eff_y0, eff_y1 = max(0, ry0 - margin), min(height, ry1 + margin)
    need_w = eff_x1 - eff_x0
    need_h = eff_y1 - eff_y0
    crop_w, crop_h = _choose_crop_size(width, height, need_w, need_h, max_side)
    cx = (eff_x0 + eff_x1) / 2.0
    cy = (eff_y0 + eff_y1) / 2.0
    x0 = int(round(cx - crop_w / 2.0))
    y0 = int(round(cy - crop_h / 2.0))
    x0 = max(0, min(x0, width - crop_w))
    y0 = max(0, min(y0, height - crop_h))
    return [x0, y0, x0 + crop_w, y0 + crop_h]
