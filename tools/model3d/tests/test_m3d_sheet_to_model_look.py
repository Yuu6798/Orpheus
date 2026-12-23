"""設定画から書き下ろす見本を、本物の Blender で最後の絵まで通す（docs/recipes/sheet-to-model.md）。"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")
BLENDER = os.getenv("MODEL3D_BLENDER", "")
DEMO = Path(__file__).resolve().parents[3] / "examples/sheet_to_model/demo.py"


@pytest.mark.blender
@pytest.mark.skipif(not BLENDER, reason="MODEL3D_BLENDER が無い")
def test_the_example_reaches_the_lined_and_shaded_picture(tmp_path):
    out = tmp_path / "doll"
    done = subprocess.run([sys.executable, str(DEMO), str(out), "--cycles", "1", "--blender", BLENDER], capture_output=True, encoding="utf-8", errors="replace")
    assert done.returncode == 0, done.stderr[-2000:]
    look = np.asarray(Image.open(out / "look.png").convert("RGB")).astype(int)
    assert min(look.shape[:2]) > 200
    assert (look.max(-1) < 90).mean() > 0.002          # 輪郭の線と髪の暗い所がある
    assert len(np.unique(look.reshape(-1, 3) // 16, axis=0)) > 30          # 塗りの色が乗っている
