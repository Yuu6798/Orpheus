"""mv の命令のまとまりごとの、組み立て（_X_parser）と処理（X_command）。入口は mv_pipeline.cli（parser・main。古い名前も
そこから読める）。どの処理も「引数 → 結果（dict / list / str / Path / None）」の関数で、重い import（cv2 を読むものなど）は関数の
中で遅らせる（mv の CLI は fx extra なしでも起動する）。"""
import os
import sys

from ..io import PipelineError as PipelineError
from ..io import RecoveryError


def _progress(message):
    print(message, file=sys.stderr, flush=True)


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
