"""件数を増やさない検査の比べ方。実際の計測は CI が行う（数秒かかり、ty と Ruff の版に依る）。"""
import json
import runpy
from pathlib import Path

import pytest

MODULE = runpy.run_path(str(Path(__file__).resolve().parents[1] / ".github/check-quality-limits.py"))


@pytest.fixture
def check(monkeypatch, tmp_path):
    path = tmp_path / "limits.json"
    path.write_text(json.dumps({"ty": {"tests": 5}, "B905": {"src": 2}, "complexity": {"a.py::main": 60}}), encoding="utf-8")
    main = MODULE["main"]
    monkeypatch.setitem(main.__globals__, "LIMITS", path)
    monkeypatch.setitem(main.__globals__, "ROOT", tmp_path)

    def run(found, *argv):
        monkeypatch.setitem(main.__globals__, "measure", lambda: found)
        return main(list(argv)), json.loads(path.read_text(encoding="utf-8"))
    return run


SAME = {"ty": {"tests": 5}, "B905": {"src": 2}, "complexity": {"a.py::main": 60}}


@pytest.mark.parametrize("change", [
    {"ty": {"tests": 6}}, {"ty": {"tests": 5, "new": 1}}, {"B905": {"src": 1, "scripts": 1}}, {"complexity": {"a.py::main": 61}},
    {"complexity": {"a.py::main": 60, "b.py::new": 46}}])
def test_any_increase_fails_and_the_limits_stay_until_it_is_accepted(check, change, capsys):
    code, kept = check({**SAME, **change}, "--update")
    assert code == 1 and kept == SAME and "増えました" in capsys.readouterr().out
    code, kept = check({**SAME, **change}, "--update", "--allow-increase")
    assert code == 0 and kept == {**SAME, **change}


def test_a_decrease_passes_and_lowers_the_limit_only_on_update(check, capsys):
    better = {"ty": {}, "B905": {"src": 1}, "complexity": {}}
    assert check(better) == (0, SAME) and "::notice::" in capsys.readouterr().out
    assert check(better, "--update") == (0, better)
    assert check(better) == (0, better)


def test_the_tracked_limits_name_existing_files():
    limits = json.loads(MODULE["LIMITS"].read_text(encoding="utf-8"))
    root = MODULE["ROOT"]
    assert set(limits) == {"ty", "B023", "B905", "complexity"} and set(limits["ty"]) == set(MODULE["TYPED"])
    assert all((root / key.split("::")[0]).exists() for kind in limits.values() for key in kind)
