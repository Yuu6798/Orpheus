"""scripts/external_api.py（予算・台帳・再試行・控え）の単体テスト。通信しない。"""
import datetime as dt
import email.utils
import importlib.util
import json
import socket
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "external_api.py"
spec = importlib.util.spec_from_file_location("external_api", SCRIPT)
ext = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ext)

PRICES = {"currency": "XTS", "models": {"m": {"per_call": 1, "per_million_input_tokens": 2, "per_million_output_tokens": 10,
                                               "per_output_second": 0.5}}}


def _send(budget, usage=None, state="done", **kwargs):
    ticket = budget.reserve(tool="t", model=kwargs.pop("model", "m"), **kwargs)
    budget.settle(ticket, state, usage)


def test_calls_limit_counts_unknown_but_not_refused(tmp_path):
    budget = ext.Budget(tmp_path / "ledger.sqlite", max_calls=2)
    _send(budget, state="refused")
    _send(budget, state="unknown")
    _send(budget)
    with pytest.raises(ext.BudgetExceeded, match="max-calls"):
        budget.reserve(tool="t", model="m")
    # 断った予約は残らず、別の名前の予算と、別の実行からも同じ累計が見える
    assert budget.totals()["calls"] == 2
    assert ext.Budget(tmp_path / "ledger.sqlite", name="other").totals()["calls"] == 0
    with pytest.raises(ext.BudgetExceeded):
        ext.Budget(tmp_path / "ledger.sqlite", max_calls=2).reserve(tool="t", model="m")


def test_cost_uses_only_the_given_prices_and_the_largest_past_use(tmp_path):
    budget = ext.Budget(tmp_path / "ledger.sqlite", max_cost=10, prices=PRICES)
    _send(budget, {"total_input_tokens": 100_000, "total_output_tokens": 200_000, "total_thought_tokens": 100_000}, seconds=4)
    totals = budget.totals()
    assert totals["cost"] == pytest.approx(1 + 0.2 + 3 + 2) and totals["currency"] == "XTS" and totals["tokens"] == 400_000
    # 次の 1 回は、使用量が分かるまで過去の最大で見積もる
    with pytest.raises(ext.BudgetExceeded, match="max-cost"):
        budget.reserve(tool="t", model="m")
    with pytest.raises(ValueError, match="単価表に other"):
        ext.Budget(max_cost=1, prices=PRICES).reserve(tool="t", model="other")
    with pytest.raises(ValueError, match="--prices"):
        ext.Budget(max_cost=1)


def test_token_limit_and_unmeasured_calls():
    budget = ext.Budget(max_tokens=100)
    _send(budget, {"total_tokens": 60})
    with pytest.raises(ext.BudgetExceeded, match="max-tokens"):
        budget.reserve(tool="t", model="m")
    budget = ext.Budget()
    _send(budget, {"total_tokens": 60})
    _send(budget)
    assert budget.totals()["tokens"] == 120 and budget.totals()["unmeasured_calls"] == 1


def test_parallel_processes_never_pass_the_limit(tmp_path):
    ledger = tmp_path / "ledger.sqlite"
    code = (f"import sys; sys.path.insert(0, {str(SCRIPT.parent)!r})\nimport external_api as e\n"
            "b = e.Budget(sys.argv[1], max_calls=10); n = 0\n"
            "for _ in range(8):\n"
            "    try: b.settle(b.reserve(tool='t', model='m'), 'done'); n += 1\n"
            "    except e.BudgetExceeded: pass\n"
            "print(n)")
    workers = [subprocess.Popen([sys.executable, "-c", code, str(ledger)], stdout=subprocess.PIPE, text=True) for _ in range(4)]
    assert sum(int(w.communicate(timeout=60)[0]) for w in workers) == 10
    assert all(w.returncode == 0 for w in workers)
    assert ext.Budget(ledger).totals()["calls"] == 10


def test_ledger_stays_out_of_the_repository():
    with pytest.raises(ValueError, match="projects/"):
        ext.Budget(REPO / "docs" / "ledger.sqlite")


@pytest.mark.parametrize("table", [{}, {"models": {}}, {"models": {"m": {"price": 1}}}, {"models": {"m": {"per_call": -1}}},
                                   {"models": {"m": {"per_call": True}}}])
def test_bad_price_tables(tmp_path, table):
    path = tmp_path / "prices.json"
    path.write_text(json.dumps(table), encoding="utf-8")
    with pytest.raises(ValueError, match="単価表"):
        ext.load_prices(path)


def test_backoff_grows_and_respects_the_server():
    def wait(attempt, **kwargs):
        return ext.retry_delay(attempt, rand=lambda: 0, **kwargs)

    assert [wait(n) for n in (1, 2, 3, 9)] == [2, 4, 8, 60]
    assert ext.retry_delay(1, rand=lambda: 1) == 2.5
    assert wait(1, headers={"retry-after": "17"}) == 17
    assert wait(3, headers={"retry-after": "1"}) == 8
    assert wait(1, body=b'{"error":{"details":[{"retryDelay":"41.5s"}]}}') == 41.5
    later = email.utils.format_datetime(dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=90))
    assert 85 < wait(1, headers={"retry-after": later}) <= 90
    assert wait(1, headers={"retry-after": "3600"}) is None


def test_only_refusals_are_resent_for_paid_requests():
    codes = (400, 402, 403, 404, 408, 429, 500, 502, 503, 504)
    assert [c for c in codes if ext.may_resend(c, paid=True)] == [429, 503]
    assert [c for c in codes if ext.may_resend(c, paid=False)] == [408, 429, 500, 502, 503, 504]
    assert ext.never_sent(urllib.error.URLError(ConnectionRefusedError())) and ext.never_sent(socket.gaierror())
    assert not ext.never_sent(TimeoutError()) and not ext.never_sent(ConnectionResetError())


def test_note_is_exclusive_and_checked(tmp_path):
    note = ext.JobNote(tmp_path / "job.json")
    assert note.load() is None
    note.begin("a" * 64, model="m")
    with pytest.raises(FileExistsError):
        note.begin("b" * 64)
    note.accepted(interaction_id="x")
    assert note.load()["state"] == "accepted" and note.load()["request_sha256"] == "a" * 64 and note.load()["model"] == "m"
    note.clear()
    note.path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="控え"):
        note.load()


def test_ledger_summary_command(tmp_path, capsys):
    ledger = tmp_path / "ledger.sqlite"
    _send(ext.Budget(ledger, name="film"), {"total_tokens": 7})
    assert ext.main(["--ledger", str(ledger), "--budget", "film"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["tokens"] == 7 and shown["cost"] is None
