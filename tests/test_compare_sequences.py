"""Check measurement boundaries without requiring Git history or a particular CPU speed."""

import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def benchmark():
    path = Path(__file__).resolve().parents[1] / "tools/compare_sequences.py"
    spec = importlib.util.spec_from_file_location("orpheus_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fixed_fixtures_and_no_extra_files(benchmark, tmp_path):
    assert benchmark.REVISIONS["before"].startswith("7043880ed")
    assert benchmark.REVISIONS["after"].startswith("9f9413ee7")
    for i in range(126):
        (tmp_path / f"{i:06d}.png").write_bytes(str(i).encode())
    reference = benchmark._fingerprints(tmp_path, "letters")
    (tmp_path / "000000.png").write_bytes(b"changed")
    assert benchmark._fingerprints(tmp_path, "letters") != reference
    (tmp_path / "extra.txt").write_bytes(b"extra")
    with pytest.raises(ValueError):
        benchmark._fingerprints(tmp_path, "letters")


def test_run_order_excludes_warmups_and_compares_output(benchmark, tmp_path, monkeypatch):
    from contextlib import nullcontext

    jobs = []
    font = tmp_path / "font"
    font.write_bytes(b"fixture")
    monkeypatch.setattr(benchmark, "_prepare", lambda root: None)

    class Fake:
        def __init__(self, folder, font):
            self.version = folder.name
            self.stdin = self
            self.job = None

        def write(self, text):
            self.job, self.index = text.split()
            jobs.append((self.job, self.index, self.version))

        def flush(self):
            pass

    mismatch = False

    def read(worker):
        if worker.job is None:
            return {"pillow": "same"}
        seconds = 999 if worker.index == "0" else int(worker.index) * (1 if worker.version == "after" else 2)
        return {"seconds": seconds, "files": {"frame": worker.version if mismatch else "same"}}

    monkeypatch.setattr(benchmark, "_running", lambda *a: nullcontext(Fake(*a)))
    monkeypatch.setattr(benchmark, "_read", read)
    record = benchmark.compare(2, font)
    assert len(jobs) == 12
    for key in benchmark.FRAMES:
        table = record["tests"][key]
        assert table["median_seconds"] == {"before": 3, "after": 1.5}
        assert table["reduction_percent"] == 50
        assert list(table["runs"][0]) == list(reversed(table["runs"][1]))
    mismatch = True
    with pytest.raises(ValueError, match="出力"):
        benchmark.compare(1, font)
