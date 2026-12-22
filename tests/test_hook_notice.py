"""--hooks の実行前の知らせ。中身を実行せずに、ファイル・sha256・呼ぶ関数を stderr に出す。"""
import hashlib

import pytest

from mv_pipeline import cli, hook_notice
from mv_pipeline.dance import hooks as dance_hooks
from mv_pipeline.fx import hooks as fx_hooks


def test_the_notice_reads_without_running(tmp_path):
    marker = tmp_path / "ran"
    path = tmp_path / "effects.py"
    path.write_text(f"open({str(marker)!r}, 'w').close()\ndef final(img, t, ctx):\n    return img\nshot = final\ndef helper():\n    pass\n",
                    encoding="utf-8")
    text = hook_notice.describe(path, fx_hooks.NAMES)
    assert not marker.exists() and str(path.resolve()) in text and "shot・final" in text and "helper" not in text
    assert hashlib.sha256(path.read_bytes()).hexdigest()[:12] in text
    path.write_text("def final(:\n", encoding="utf-8")
    assert hook_notice.describe(path, fx_hooks.NAMES) is None and hook_notice.describe(tmp_path / "no.py", dance_hooks.NAMES) is None


@pytest.mark.parametrize("quiet", [False, True])
def test_the_timeline_command_announces_before_the_file_runs(tmp_path, capsys, quiet):
    pytest.importorskip("cv2")
    path = tmp_path / "effects.py"
    path.write_text("raise RuntimeError('started')\nfinal = None\n", encoding="utf-8")
    assert cli.main(["fx", "timeline", "demo", str(tmp_path / "demo"), "--width", "160", "--height", "90", "--duration", "3"]) == 0
    capsys.readouterr()
    argv = ["fx", "timeline", "render", str(tmp_path / "demo/timeline.json"), "--hooks", str(path), "--out", str(tmp_path / "runs")]
    assert cli.main(argv + ["--quiet"] * quiet) == 1
    err = capsys.readouterr().err
    assert "started" in err and ("実行します" in err) is not quiet
    assert quiet or err.index("実行します") < err.index("started")
