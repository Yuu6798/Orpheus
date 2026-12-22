"""mv の命令のまとまりごとの、組み立て（_X_parser）と処理（X_command）。入口は mv_pipeline.cli（parser・main。古い名前も
そこから読める）。どの処理も「引数 → 結果（dict / list / str / Path / None）」の関数で、重い import（cv2 を読むものなど）は関数の
中で遅らせる（mv の CLI は fx extra なしでも起動する）。"""
import os
import sys

from ..io import PipelineError as PipelineError
from ..io import RecoveryError


def _caption_placement_args(cmd):
    cmd.add_argument("--auto-place", action="store_true",
                     help="保護枠・前景アルファと背景のコントラストから未指定行の字幕位置を下書きする")
    cmd.add_argument("--caption-rescue", choices=("fit", "panel", "fit-panel"),
                     help="--auto-place で残った行に四隅と、画面に応じた字組み（fit）・背景帯（panel）または両方を試す")
    cmd.add_argument("--min-contrast", type=float, help="--auto-place の最小コントラスト比（既定 4.5）")
    panels = cmd.add_mutually_exclusive_group()
    panels.add_argument("--panel-section", action="store_true",
                        help="panel / fit-panel で同じ section 名が続く自動配置行の暗帯を揃える")
    panels.add_argument("--panel-gap-s", type=float, metavar="SECONDS",
                        help="panel / fit-panel で空きが指定秒以内の連続行に暗帯を揃える。楽節名の違いはまたがない")


def _progress(message):
    print(message, file=sys.stderr, flush=True)


def _render_options(cmd):
    """区間の並列・使い回しと、書き出しの形式（fx render・fx timeline render・dance render・overlay で共通）。"""
    from .. import encode_formats
    cmd.add_argument("--jobs", type=_jobs, default=1,
                     help="draw this many segments at once in separate processes (a number or auto; default 1). The frames are the same")
    cmd.add_argument("--reuse-shots", action="store_true",
                     help="keep lossless segments in <out>/segments and redraw only the segments whose inputs changed (needs disk space)")
    encode_formats.add_arguments(cmd)


def _jobs(value):
    return "auto" if value == "auto" else int(value)


def _encoding(args):
    """引数で書いた書き出しの形式だけの辞書（何も書かなければ空）。"""
    return {name: value for name in ("format", "encoder", "color") if (value := getattr(args, name)) is not None}


def _require_fx():
    try:
        import cv2  # noqa: F401
    except ModuleNotFoundError as error:
        if error.name != "cv2":
            raise
        import shutil
        from pathlib import Path

        from ..io import REPO
        from ..recovery import absolute, action, requirement
        uv = shutil.which("uv")
        same_environment = (Path(sys.prefix).resolve() == (REPO / ".venv").resolve()
                            and "UV_PROJECT_ENVIRONMENT" not in os.environ)
        argv = [uv, "sync", "--project", str(REPO), "--locked", "--extra", "fx", "--inexact"] if uv and same_environment else None
        message = ("fx には opencv-python-headless が必要です。`uv sync --locked --extra fx` を実行してください"
                   if same_environment else
                   f"fx には opencv-python-headless が必要です。現在の Python 環境へ導入してください: {absolute(sys.executable)}")
        raise RecoveryError(message,
            code="DEPENDENCY_ERROR", inputs=[requirement("fx_extra", "dependency", "missing",
                "The fx extra requires opencv-python-headless.", evidence={"module": "cv2", "extra": "fx",
                "interpreter": absolute(sys.executable), "environment": absolute(sys.prefix),
                "project_environment": str(REPO / ".venv"),
                **({"uv_project_environment": os.environ["UV_PROJECT_ENVIRONMENT"]}
                   if "UV_PROJECT_ENVIRONMENT" in os.environ else {})})],
            actions=[action("install_fx", "install_dependency", "Install the locked fx extra in this checkout."
                            if same_environment else "Install the fx dependencies in the recorded running Python environment.",
                            argv=argv, cwd=REPO)]) from error
