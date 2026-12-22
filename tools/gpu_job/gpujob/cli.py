"""実際の GPU ジョブ（gpu-job/0.1）を、上限・再開・停止の確認つきで動かす。

終了コード: 0 成功 / 1 ジョブが成功しなかった / 2 始める前に断った / 3 止まったことを確かめられないか、台帳に残せなかった
"""

import argparse
import json
import signal
import sys
from pathlib import Path

from . import colab, contract
from .agent import JobError, encode, require
from .bundle import Bundle, pack
from .common import StopUnconfirmed, document, moment, now_ms, say, stamp
from .driver import Driver, recover
from .guard import Guard
from .ledger import OPEN, Ledger, LedgerError, cost_of
from .relay import load_relay
from .stopping import close_by_hand, reconcile, stop


def settings(word):
    """--provider の値。local か、設定の JSON。鍵を書いてしまった設定は断る。"""
    if word is None:
        return None
    if word == "local":
        return {"provider": "local"}
    return clean(document(Path(word)), "提供元の設定")


def clean(doc, name):
    guard = Guard()
    guard.block(name, 0, encode(doc))
    require(not guard.problems(), "秘密の値は設定に書かず、環境変数で渡してください。" + " / ".join(guard.problems()))
    return doc


def relay_of(path):
    relay = load_relay(path)
    if relay:
        clean(relay.doc, "物置きの設定")
    return relay


def listed(row):
    return {"tag": row["tag"], "provider": row["provider"], "state": row["state"], "outcome": row["outcome"],
            "instance": row["instance"], "job": row["job_dir"], "created_at": stamp(row["created_ms"]),
            "hard_stop_at": stamp(row["hard_stop_ms"]), "past_hard_stop": now_ms() > row["hard_stop_ms"],
            "out": row["out"], "checked_by": {"stopped": "道具", "never_created": "道具", "closed_by_hand": "人"}.get(row["state"]),
            "per_hour": row["per_hour"], "cost_estimate": format(cost_of(row), ".4f")}


def build_parser():
    parser = argparse.ArgumentParser(prog="job.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ledger", type=Path, help="起動の台帳（既定は環境変数 GPU_JOB_LEDGER か ~/.orpheus/gpu_jobs.sqlite3）")
    sub = parser.add_subparsers(dest="command", required=True)

    one = sub.add_parser("check", help="契約の形を確かめる")
    one.add_argument("contract", type=Path)
    one = sub.add_parser("pack", help="契約に書いた入力だけを複製して束を作る（送信なし）")
    one.add_argument("contract", type=Path)
    one.add_argument("job", type=Path)
    one.add_argument("--handoff", type=Path, action="append", default=[], help="model3d handoff の控え。中身が一致するか調べる")
    one.add_argument("--allow-suspect", action="append", default=[], metavar="PATH", help="鍵に似た形があっても渡すと確かめた、束の中の名前")
    one.add_argument("--part-mib", type=int, default=64, help="断片の大きさ。やり直しはこの単位（既定 64）")
    one = sub.add_parser("verify", help="束の形・署名・中身を照合する")
    one.add_argument("job", type=Path)

    def common(one):
        one.add_argument("--provider", required=True, metavar="FILE", help="提供元の設定の JSON。手元で試すなら local")
        one.add_argument("--per-hour", help="1 時間の単価。指定しなければ提供元の応答を使う")
        one.add_argument("--relay", type=Path, help="S3 互換などの物置きを経由するときの設定")

    one = sub.add_parser("plan", help="単価と最悪の費用を出す（作らない・送らない）")
    one.add_argument("job", type=Path)
    common(one)
    one.add_argument("--mbps", type=float, help="転送時間の見積もりに使う速さ")
    one = sub.add_parser("run", help="計画どおりに動かし、受け取り、止めて確かめる")
    one.add_argument("job", type=Path)
    common(one)
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--confirm", metavar="DIGEST", help="plan が出した digest（local 以外で必須）")
    one.add_argument("--allow-spend", action="store_true", help="課金を承知して始める")
    one = sub.add_parser("recover", help="手元が落ちた起動の続きをする")
    one.add_argument("job", type=Path)
    one.add_argument("tag")
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--relay", type=Path)
    one.add_argument("--takeover", action="store_true", help="見ていた道具が落ちたと確かめたとき、90 秒待たずに引き取る")
    for name in ("run", "recover"):
        one = sub.choices[name]
        one.add_argument("--poll-seconds", type=float, default=5.0)
        one.add_argument("--accept-unsigned", action="store_true")
    one = sub.add_parser("list", help="台帳の起動を並べる")
    one.add_argument("--open", action="store_true", help="止めたと確かめていないものだけ")
    one = sub.add_parser("stop", help="1 つの起動を止めて確かめる")
    one.add_argument("tag")
    one = sub.add_parser("close-by-hand", help="stop で確かめられなかった起動を、人が提供元の画面で確かめて閉じる（道具は確かめない）")
    one.add_argument("tag")
    one.add_argument("--confirm", metavar="DIGEST", help="付けなければ、画面で探すものと digest を出すだけ")
    one.add_argument("--stopped-at", metavar="TIME", help="画面で読めた停止の時刻（UTC、2026-12-23T10:00:00Z の形）。無ければ今まで動いたとして費用を数える")
    one = sub.add_parser("reconcile", help="台帳と提供元の一覧を突き合わせる。--stop を付けるまで何も止めない")
    one.add_argument("--provider", metavar="FILE", help="台帳に無い提供元も調べるとき")
    one.add_argument("--stop", action="store_true")
    one.add_argument("--confirm", metavar="DIGEST")
    one.add_argument("--include-active", action="store_true", help="ほかの道具が見ている最中のものも対象にする")
    one = sub.add_parser("colab-export", help="Colab で開くノートブックと束を書き出す")
    one.add_argument("job", type=Path)
    one.add_argument("out", type=Path)
    one = sub.add_parser("colab-import", help="Colab から持ち帰った結果を照合して受け取る")
    one.add_argument("job", type=Path)
    one.add_argument("result", type=Path)
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--accept-unsigned", action="store_true")
    return parser


def dispatch(ns):
    if ns.command == "check":
        return contract.check(document(ns.contract)), 0
    if ns.command == "pack":
        require(1 <= ns.part_mib <= 4096, "--part-mib は 1〜4096 です")
        bundle = pack(ns.contract, ns.job, ns.handoff, ns.allow_suspect, ns.part_mib * 1024 * 1024)
        return described(bundle), 0
    if ns.command == "verify":
        bundle = Bundle(ns.job)
        bundle.check_payload()
        return described(bundle), 0
    if ns.command == "colab-export":
        return colab.export(Bundle(ns.job), ns.out), 0
    if ns.command == "colab-import":
        return colab.bring_back(Bundle(ns.job), ns.result, ns.out, ns.accept_unsigned), 0
    ledger = Ledger(ns.ledger)
    if ns.command == "plan":
        return Driver(Bundle(ns.job), settings(ns.provider), ledger, ns.per_hour, relay_of(ns.relay)).plan(ns.mbps), 0
    if ns.command == "run":
        driver = Driver(Bundle(ns.job), settings(ns.provider), ledger, ns.per_hour, relay_of(ns.relay), ns.poll_seconds,
                        ns.accept_unsigned)
        return finished(driver.run(ns.out, ns.confirm, ns.allow_spend))
    if ns.command == "recover":
        return finished(recover(Bundle(ns.job), ledger, ns.tag, ns.out, ns.takeover, relay=relay_of(ns.relay),
                                poll_seconds=ns.poll_seconds, accept_unsigned=ns.accept_unsigned))
    if ns.command == "list":
        rows = [listed(r) for r in ledger.rows()]
        return {"ledger": ledger.id, "launches": [r for r in rows if not ns.open or r["state"] in OPEN]}, 0
    if ns.command == "stop":
        return stop(ledger, ns.tag), 0
    if ns.command == "close-by-hand":
        return close_by_hand(ledger, ns.tag, ns.confirm, ns.stopped_at and moment(ns.stopped_at)), 0
    report = reconcile(ledger, settings(ns.provider), ns.stop, ns.confirm, ns.include_active)
    return report, 3 if report["unconfirmed"] else 1 if report["unreadable"] else 0


def described(bundle):
    return {"job": str(bundle.folder), "job_id": bundle.id, "digest": bundle.digest, "signed": bundle.signed,
            "bytes": bundle.doc["bytes"], "parts": len(bundle.doc["parts"]), "files": len(bundle.doc["files"]),
            "accepted_suspects": bundle.doc["accepted_suspects"], "handoff": bundle.doc["handoff"]}


def finished(summary):
    return summary, 3 if not (summary["stopped"] and summary["ledger_written"]) else 0 if summary["state"] == "completed" else 1


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        change = getattr(stream, "reconfigure", None)
        if change:
            change(errors="backslashreplace")
    ns = build_parser().parse_args(argv)
    for name in ("SIGTERM", "SIGBREAK", "SIGHUP"):  # 端末を閉じられたときも、中断と同じく止めてから終わる
        if hasattr(signal, name):
            try:
                signal.signal(getattr(signal, name), signal.default_int_handler)
            except ValueError:  # 主スレッドでない（テスト）
                pass
    halting = ns.command == "stop" or getattr(ns, "stop", False)
    try:
        result, code = dispatch(ns)
    except (Exception, KeyboardInterrupt) as error:
        # 止める道具の故障は「止められていない」。run と recover は、始めたあとの失敗を自分で StopUnconfirmed にして出す
        unsure = isinstance(error, StopUnconfirmed) or (halting and (type(error) is LedgerError or not isinstance(error, JobError)))
        if not unsure and not isinstance(error, (JobError, OSError, KeyboardInterrupt)):
            raise
        reason = str(error) or "中断しました"
        say(f"job.py: {reason}")
        if not unsure:
            return 2
        result, code = {"stopped": False, "reason": reason}, 3
    try:
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    except OSError:  # 受け手が閉じていても、終了コードは変えない
        pass
    return code
