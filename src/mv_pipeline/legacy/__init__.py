"""保守凍結された旧 Remotion 本制作経路（`workflow.lyric_mv`）の境界パッケージ。

新規の歌詞付き MV 制作では `mv_pipeline.fx` / `mv_pipeline.song`（`workflow.lyric_mv_fx`）を使用する。
このパッケージは `contracts/` の安定契約を維持する旧描画経路（`pipeline`・`remotion_props`・`render_code`・`render_journal`）を
現役の `fx` / `dance` 経路と明確に区別するための窓口を提供する。
"""
from .. import pipeline, remotion_props, render_code, render_journal

FROZEN_WORKFLOW_ID = "workflow.lyric_mv"
RECOMMENDED_WORKFLOW_ID = "workflow.lyric_mv_fx"

__all__ = [
    "FROZEN_WORKFLOW_ID",
    "RECOMMENDED_WORKFLOW_ID",
    "pipeline",
    "remotion_props",
    "render_code",
    "render_journal",
]
