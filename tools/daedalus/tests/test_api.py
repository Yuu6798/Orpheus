"""Tests for Daedalus's library-first in-process Python API."""

from pathlib import Path

from daedalus import api


def test_library_api_exposes_typed_requests_and_home_mapping(tmp_path):
    c_req = api.ContactRequest(take=tmp_path / "take", plan=tmp_path / "contact.json", target=tmp_path / "sim")
    p_req = api.PreflightRequest(take=tmp_path / "take", out=tmp_path / "check")
    assert c_req.jobs == 1 and p_req.max_deg_s == 2160.0
    assert api.HOME["contact"] == "physics.contact"
    assert Path(c_req.take) == tmp_path / "take"


def test_library_api_runs_demo_and_verify_in_process(tmp_path):
    demo_dir = tmp_path / "demo_out"
    res = api.execute("demo", target=demo_dir, detailed=False)
    assert res["accepted"] is False
    verified = api.execute("verify", take=demo_dir / "take", spec=None)
    assert verified["accepted"] is False
