"""エコシステム共通基盤（orpheus_catalog.foundation / mv_pipeline.foundation）と独立パッケージ間の同期検査。"""
import importlib.util
import sys
from pathlib import Path

import pytest

from mv_pipeline import foundation as mv_foundation
from mv_pipeline import io as mv_io
from orpheus_catalog import foundation

ROOT = Path(__file__).resolve().parents[1]
SYNCED_PAIRS = (
    ("tools/terpsichore/src/terpsichore/_staging.py", "tools/aether/src/aether/_staging.py"),
    ("tools/terpsichore/src/terpsichore/_staging.py", "tools/daedalus/src/daedalus/_staging.py"),
    ("tools/terpsichore/src/terpsichore/_staging.py", "tools/athena/src/athena/_staging.py"),
    ("src/orpheus_catalog/waiting.py", "tools/terpsichore/src/terpsichore/waiting.py"),
    ("src/orpheus_catalog/waiting.py", "tools/daedalus/src/daedalus/waiting.py"),
    ("src/orpheus_catalog/waiting.py", "tools/athena/src/athena/waiting.py"),
    ("src/orpheus_catalog/_file_ops.py", "tools/aether/src/aether/_file_ops.py"),
    ("src/orpheus_catalog/_file_ops.py", "tools/athena/src/athena/_file_ops.py"),
    ("src/orpheus_catalog/_file_ops.py", "tools/terpsichore/src/terpsichore/_file_ops.py"),
    ("src/orpheus_catalog/_file_ops.py", "tools/daedalus/src/daedalus/_file_ops.py"),
    ("src/orpheus_catalog/_process_tree.py", "tools/model3d/src/model3d/_process_tree.py"),
    ("src/orpheus_catalog/_process_tree.py", "tools/terpsichore/src/terpsichore/_process_tree.py"),
    ("src/orpheus_catalog/_process_tree.py", "tools/daedalus/src/daedalus/_process_tree.py"),
    ("src/orpheus_catalog/_windows_job.py", "tools/model3d/src/model3d/_windows_job.py"),
    ("src/orpheus_catalog/_windows_job.py", "tools/terpsichore/src/terpsichore/_windows_job.py"),
    ("src/orpheus_catalog/_windows_job.py", "tools/daedalus/src/daedalus/_windows_job.py"),
    ("src/orpheus_catalog/_storage.py", "tools/aether/src/aether/_storage.py"),
    ("tools/aether/src/aether/workers.py", "tools/daedalus/src/daedalus/workers.py"),
    ("tools/model3d/src/model3d/ffmpeg_tool.py", "tools/terpsichore/src/terpsichore/ffmpeg_tool.py"),
    ("tools/terpsichore/src/terpsichore/contract.py", "src/mv_pipeline/story/terpsichore_contract.py"),
)


def _load_module(rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(path.stem + "_copy", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mv_pipeline_reexports_foundation_and_io_delegates(tmp_path):
    assert mv_foundation.sha256_digest is foundation.sha256_digest
    target = tmp_path / "sub" / "record.json"
    mv_io.atomic_json(target, {"b": 2, "a": [1, "あ"]})
    assert target.is_file()
    assert mv_io.sha256(target) == foundation.sha256_digest(target)
    parsed = foundation.parse_strict_json(target.read_text(encoding="utf-8"), source_name="record.json")
    assert parsed == {"a": [1, "あ"], "b": 2}


def test_strict_json_and_canonical_reject_duplicates_and_nonfinite():
    with pytest.raises(ValueError, match="duplicate JSON key"):
        foundation.parse_strict_json('{"a": 1, "a": 2}', source_name="dup.json")
    with pytest.raises(ValueError, match="non-finite"):
        foundation.parse_strict_json('{"a": NaN}', source_name="nan.json")
    with pytest.raises(ValueError):
        foundation.canonical_json({"a": float("inf")})
    assert foundation.canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'


def test_safe_relative_path_and_tree_hashes(tmp_path):
    for bad in ("", "../x", "a/../b", "/abs", "C:file", "a\\b", "CON", "dir/trail.", "dir/trail ",
                "a\x00b", "bad\nname", "a/b?.json", "file*", "a<>", 'a"b', "a|b"):
        with pytest.raises(ValueError, match="unsafe relative path"):
            foundation.safe_relative_path(bad)
    assert foundation.safe_relative_path("a/b/c.json") == Path("a/b/c.json")

    (tmp_path / "sub").mkdir()
    (tmp_path / "a.txt").write_bytes(b"hello")
    (tmp_path / "sub" / "b.txt").write_bytes(b"world")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "ignored.pyc").write_bytes(b"0")
    hashes = foundation.tree_hashes(tmp_path, ignore_dirs=frozenset({"__pycache__"}))
    assert set(hashes) == {"a.txt", "sub/b.txt"}
    assert hashes["a.txt"] == foundation.sha256_digest(tmp_path / "a.txt")


def test_tree_hashes_refuses_linked_directories_including_the_root(tmp_path):
    tree = tmp_path / "tree"
    outside = tmp_path / "outside"
    tree.mkdir()
    outside.mkdir()
    (outside / "marker.txt").write_text("external", encoding="utf-8")
    alias = tree / "alias"
    if sys.platform == "win32":
        import _winapi
        _winapi.CreateJunction(str(outside), str(alias))
    else:
        alias.symlink_to(outside, target_is_directory=True)
    for root in (tree, alias):
        with pytest.raises(ValueError, match="links not allowed"):
            foundation.tree_hashes(root)


def test_atomic_replace_retries_transient_permission_error(tmp_path, monkeypatch):
    src = tmp_path / "src.tmp"
    dst = tmp_path / "dst.txt"
    src.write_bytes(b"fresh")
    calls = []
    real_replace = foundation.os.replace

    def flaky_replace(a, b):
        calls.append((a, b))
        if len(calls) < 3:
            raise PermissionError("transient lock")
        return real_replace(a, b)

    monkeypatch.setattr(foundation.os, "replace", flaky_replace)
    foundation.atomic_replace(src, dst, attempts=5, step_s=0.001)
    assert len(calls) == 3 and dst.read_bytes() == b"fresh"


def test_safe_worker_count_matches_engine_workers(monkeypatch):
    aether_workers = _load_module("tools/aether/src/aether/workers.py")
    for free_gb in (None, 1, 4, 16, 64):
        free_bytes = None if free_gb is None else free_gb * (1024**3)
        monkeypatch.setattr(aether_workers, "available_memory", lambda fb=free_bytes: fb)
        for jobs, tasks, per_worker in ((1, 10, 512 * 1024**2), (2, 8, 1024**3), (4, 3, 512 * 1024**2), (8, 16, 2 * 1024**3)):
            assert foundation.safe_worker_count(jobs, tasks, per_worker, free_bytes=free_bytes) == (
                aether_workers.worker_count(jobs, tasks, per_worker)
            )
    with pytest.raises(ValueError):
        foundation.safe_worker_count(0, 4, 1024)


@pytest.mark.parametrize(("left", "right"), SYNCED_PAIRS)
def test_cross_package_shared_modules_stay_byte_identical(left, right):
    assert (ROOT / left).read_bytes() == (ROOT / right).read_bytes()
