import json
import os
import subprocess
import sys


def test_redirected_operations_are_utf8_even_on_a_legacy_locale():
    result = subprocess.run([sys.executable, "-m", "model3d.cli", "ops"],
                            env={**os.environ, "PYTHONUTF8": "0", "PYTHONIOENCODING": "cp1252"},
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    assert result.returncode == 0, result.stderr
    rows = json.loads(result.stdout.decode("utf-8"))
    assert any(row["operation"] == "mesh.weld" and "頂点" in row["summary"] for row in rows)


def test_closed_operations_pipe_is_an_output_failure_without_a_traceback():
    reader, writer = os.pipe()
    os.close(reader)
    try:
        result = subprocess.run([sys.executable, "-m", "model3d.cli", "ops"],
                                stdout=writer, stderr=subprocess.PIPE, timeout=60)
    finally:
        os.close(writer)
    assert result.returncode == 1
    assert not result.stderr
