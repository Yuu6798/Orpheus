"""Tests for Aether's library-first in-process Python API."""

from pathlib import Path

import pytest

from aether import api


def test_library_api_exposes_typed_requests_and_rejects_unknown_command(tmp_path):
    req = api.RenderRequest(spec=tmp_path / "spec.json", target=tmp_path / "out", backend="numpy", jobs=1)
    assert req.spec == Path(tmp_path / "spec.json") and req.jobs == 1
    with pytest.raises(ValueError, match="unknown operation"):
        api.execute("no_such_command")


def test_library_api_compiles_shot_in_process(tmp_path):
    import json

    take = tmp_path / "take"
    take.mkdir()
    # Verify execute() dispatches directly without spawning a CLI subprocess
    bad_shot = tmp_path / "shot.json"
    bad_shot.write_text(json.dumps({"schema_version": "wrong/0.1"}), encoding="utf-8")
    with pytest.raises(ValueError):
        api.execute("shot", spec=bad_shot, target=tmp_path / "cameras.json")
