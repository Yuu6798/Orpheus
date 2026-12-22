"""止めることと、止まったことの確認。孤立したものの照合。

「止めた」と書くのは、提供元の状態を読み直して確かめたときだけ。
"""

import time

from .agent import JobError, digest_of, encode, require
from .common import StopUnconfirmed, now_ms, say
from .ledger import OPEN, driver_alive
from .providers import build

SETTLE = 3  # 名前で探して「無い」と言うまでに、続けて読む回数


def find(provider, ledger, tag):
    """作成の返事を失ったとき、自分の札の名前で探す。"""
    if not provider.can_list:
        return tag if provider.state(tag) != "gone" else None
    label = ledger.label(tag)
    return next((p["id"] for p in provider.listing() if p["name"] == label), None)


def shut_down(provider, ledger, tag, outcome, verify_seconds, poll=5.0):
    """止める → 読み直す、を確かめられるまで繰り返す。確かめられなければ StopUnconfirmed。"""
    say("[停止] 止めて、状態を読み直します")
    limit = time.monotonic() + verify_seconds
    ledger.update(tag, state="stop_unconfirmed", outcome=outcome)
    ident, absent, reason, interrupts = ledger.get(tag)["instance"], 0, "", 0
    while interrupts < 2:
        try:
            if ident is None:
                ident = find(provider, ledger, tag)
                if ident:
                    ledger.update(tag, instance=ident)
                    continue
                absent += 1
                if absent >= SETTLE:
                    ledger.update(tag, state="never_created", driver=None)
                    say("[停止] この札のものは提供元にありません")
                    return
                reason = "作られたかどうかを確認中"
            else:
                provider.stop(ident)
                state = provider.state(ident)
                if state in provider.stopped:
                    ledger.update(tag, state="stopped", stopped_ms=now_ms(), driver=None)
                    say(f"[停止] 確認しました（{state}）")
                    return
                reason = f"状態は {state} のまま"
            if time.monotonic() >= limit:
                break
            time.sleep(min(poll, 5.0))
        except KeyboardInterrupt:
            interrupts += 1
            if interrupts == 1:
                say("[停止] 止まったことを確かめています。もう一度中断すると、確かめずに終わります")
        except (JobError, OSError) as exc:
            reason = str(exc)
            if time.monotonic() >= limit:
                break
            time.sleep(min(poll, 5.0))
    ledger.update(tag, driver=None)
    raise StopUnconfirmed(f"止まったことを確かめられません（{reason}）。動き続けている（課金のある所なら課金が続いている）おそれがあります。"
                          f"reconcile で確かめるか、提供元の画面で {ident or ledger.label(tag)} を止めてください")


def stop(ledger, tag, poll=5.0):
    """別の端末から止める。動いている道具には、台帳を通して知らせる。"""
    row = ledger.get(tag)
    if row["state"] not in OPEN:
        return {"tag": tag, "state": row["state"], "stopped": True}
    provider = build(row["config"])
    provider.known_key = row["key_id"]
    ledger.update(tag, stop_requested=1)
    shut_down(provider, ledger, tag, row["outcome"] or "stopped", 300, poll)
    return {"tag": tag, "state": ledger.get(tag)["state"], "stopped": True}


def reconcile(ledger, config=None, apply=False, confirm=None, include_active=False, poll=5.0):
    """台帳と提供元の一覧を突き合わせる。まず一覧と digest を出し、同じ digest を渡されたときだけ止める。

    対象は、この台帳の札が付いたものだけ。別の台帳の札や、札の無いものは数を知らせるだけで触らない。
    """
    rows = {r["tag"]: r for r in ledger.rows()}
    seen, targets, busy, others, unknown = set(), [], [], [], []
    configs = {digest_of(encode(r["config"])): r["config"] for r in rows.values()
               if r["provider"] == "runpod" or r["state"] in OPEN}
    if config is not None:
        configs[digest_of(encode(config))] = config
    built, asked, unlabelled = {}, set(), 0
    for name, value in configs.items():
        try:
            built[name] = provider = build(value)
        except JobError as exc:
            unknown.append({"provider": value.get("provider"), "reason": str(exc)})
            continue
        account = provider.can_list and (value.get("api"), provider.key_id)
        if not account or account in asked:
            continue
        asked.add(account)
        try:
            listed = provider.listing()
        except JobError as exc:
            unknown.append({"provider": provider.name, "reason": str(exc)})
            continue
        for pod in listed:
            tag = ledger.tag_of(pod["name"])
            if not tag:
                others.append(pod["name"]) if tag == "" else None
                unlabelled += tag is None
                continue
            row = rows.get(tag)
            seen.add(tag)
            item = {"provider": provider.name, "tag": tag, "id": pod["id"], "status": pod["status"], "created_at": pod["created_at"],
                    "per_hour": pod["per_hour"], "ledger": row["state"] if row else "記録なし", "config": name}
            (busy if row and driver_alive(row) and not include_active else targets).append(item)
    for tag, row in rows.items():
        if row["state"] not in OPEN or tag in seen:
            continue
        name = digest_of(encode(row["config"]))
        provider = built.get(name)
        if provider is None:
            continue
        provider.known_key = row["key_id"]
        item = {"provider": row["provider"], "tag": tag, "id": row["instance"], "status": None, "created_at": None,
                "per_hour": row["per_hour"], "ledger": row["state"], "config": name}
        if driver_alive(row) and not include_active:
            busy.append(item)
            continue
        try:
            item["status"] = provider.state(row["instance"] or tag) if row["instance"] or not provider.can_list else "一覧に無い"
        except JobError as exc:
            item["status"] = f"読めません: {exc}"
        targets.append(item)
    targets.sort(key=lambda r: r["tag"])
    view = [{k: v for k, v in item.items() if k != "config"} for item in targets]
    digest = digest_of(encode([[r["provider"], r["tag"], r["id"]] for r in targets]))
    report = {"ledger": ledger.id, "targets": view, "being_driven": [r["tag"] for r in busy], "other_ledgers": others,
              "unlabelled": unlabelled, "unreadable": unknown, "digest": digest, "stopped": [], "unconfirmed": []}
    if not apply:
        return report
    require(confirm == digest, "--confirm が今の一覧の digest と違います。もう一度一覧を確かめてください")
    for item in targets:
        tag = item["tag"]
        if tag not in rows:  # 台帳の記録だけが失われた、自分の札のもの
            ledger.begin(tag=tag, job_id="", job_dir="", provider=item["provider"], config=configs[item["config"]],
                         key_id=built[item["config"]].key_id, hard_stop_ms=now_ms(), instance=item["id"], state="active")
        elif item["id"] and not rows[tag]["instance"]:
            ledger.update(tag, instance=item["id"])
        provider = built[item["config"]]
        provider.known_key = ledger.get(tag)["key_id"]
        try:
            shut_down(provider, ledger, tag, ledger.get(tag)["outcome"] or "lost", 300, poll)
            report["stopped"].append(tag)
        except StopUnconfirmed as exc:
            report["unconfirmed"].append({"tag": tag, "reason": str(exc)})
    return report
