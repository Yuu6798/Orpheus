"""Image handoff and visual inspection must bound the entire local adapter tree."""
import json
import sys
import time

import pytest

from mv_pipeline import adapter_process, handoff_job, handoff_packet
from mv_pipeline.inspection import vlm
from mv_pipeline.io import PipelineError, RecoveryError, atomic_json


def _config(tmp_path):
    return {"tool": "local", "version": "0.1", "sends_data": False,
            "argv": [sys.executable, "-c", "pass", str(tmp_path)]}


@pytest.mark.parametrize("module,default", [(vlm, 900), (handoff_packet, 660)])
def test_adapters_reject_unbounded_timeouts(tmp_path, module, default):
    path = tmp_path / "adapter.json"
    config = _config(tmp_path)
    atomic_json(path, config)
    assert module.load_adapter(path)["timeout_s"] == default
    for value in ("1e999", "9" * 410, "true", "null", "-1", "0", '"30"'):
        path.write_text(json.dumps({**config, "timeout_s": 1.25}).replace("1.25", value), encoding="utf-8")
        with pytest.raises(PipelineError, match="timeout_s"):
            module.load_adapter(path)


@pytest.mark.parametrize("mode", ["inspect", "handoff"])
def test_local_adapter_timeout_stops_children_and_keeps_diagnostics(tmp_path, mode):
    job = tmp_path / "job.json"
    atomic_json(job, {"schema_version": "image-job/0.1", "kind": "generate", "inputs": [],
                      "prompt": "local test", "settings": {}})
    packet = tmp_path / "packet"
    packet.mkdir()
    log = packet / "adapter.log"
    path = tmp_path / "adapter.json"
    child = """
import pathlib, sys, time
folder = pathlib.Path(sys.argv[1])
print('child started', flush=True)
for _ in range(160):
    if (folder / 'release').exists():
        (folder / 'survived').touch()
        break
    time.sleep(0.05)
"""
    parent = """
import subprocess, sys
print('before timeout', file=sys.stderr, flush=True)
subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]]).wait()
"""
    atomic_json(path, {**_config(tmp_path), "timeout_s": 2,
                       "argv": [sys.executable, "-c", parent, child, str(tmp_path)]})
    with pytest.raises(RecoveryError, match="終わりませんでした") as exc:
        if mode == "inspect":
            vlm.run_adapter(vlm.load_adapter(path), job, packet / "out.json", log, False)
        else:
            handoff_job.run_job(job, path, out=packet)
    (tmp_path / "release").touch()
    time.sleep(0.25)
    assert not (tmp_path / "survived").exists()
    assert exc.value.recovery_code == "PROCESS_TIMEOUT" and not exc.value.allow_resume
    assert exc.value.recovery_details["log"] == str(log.resolve())
    assert exc.value.recovery_details["timeout_s"] == 2
    contents = log.read_text(encoding="utf-8")
    assert contents.startswith("timeout after 2") and "child started" in contents and "before timeout" in contents


def test_unwritable_log_retains_the_timeout_cause(tmp_path):
    with pytest.raises(RecoveryError) as exc:
        adapter_process.run([sys.executable, "-c", "import time; time.sleep(5)"], 0.15, tmp_path, "アダプタ")
    assert exc.value.recovery_code == "PROCESS_TIMEOUT"
    assert "ログに書き込めません" in str(exc.value) and "log" not in exc.value.recovery_details
