import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from terpsichore.jobs import Job
from terpsichore.pipeline import run

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "retarget_delta.py"


def test_retarget_delta_separates_projected_drift_from_error_against_markers(fitted, tmp_path):
    take = tmp_path / "take"
    run(Job(fitted), take)
    output = tmp_path / "delta.json"
    args = [sys.executable, "-I", str(EXAMPLE), str(take), str(output)]
    subprocess.run(args, check=True)
    result = json.loads(output.read_text("utf8"))
    assert result["summary"]["wrist"]["samples"] == 3
    assert "ankle" not in result["summary"]
    for row in result["measurements"]:
        assert sum(row["along_shift_px"]) == pytest.approx(row["between_px"])
        assert row["actor_px"] < 0.1
        assert row["target_px"] > 1
        assert row["between_mm"] > 1
        assert np.allclose(row["original_length_mm"], [265, 235])
    assert subprocess.run(args, capture_output=True).returncode != 0
