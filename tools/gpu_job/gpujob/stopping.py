"""止めることと、止まったことの確認。孤立したものの照合。

「止めた」と言うのは、提供元の状態を読み直して確かめたときだけ。先に止めて、台帳の記入はあと（台帳が壊れていても止める）。
"""

import time

from .agent import JobError, digest_of, encode, require
from .common import StopUnconfirmed, now_ms, say, stamp
from .ledger import OPEN, LedgerError
from .providers import build

BY_HAND = "画面で無いことを自分で確かめたら、close-by-hand で札を名指しして閉じられます"
VERIFY = 300  # stop と reconcile が確かめ続ける秒数（契約の verify_seconds の既定と同じ）


def named(provider, label, done=()):
    return next((p["id"] for p in provider.listing() if p["name"] == label and p["id"] not in done), None)


def find(provider, label, tag):
    """作成の返事を失ったとき、自分の札の名前で探す。作った時と違う鍵の一覧に無くても、無いとは言わない。"""
    if not provider.can_list:
        return tag if provider.state(tag) != "gone" else None
    ident = named(provider, label)
    if ident is None and provider.known_key != provider.key_id:
        raise StopUnconfirmed(f"作ったときと鍵が違うので、無いとは言えません。作ったときの鍵で確かめるか、提供元の画面で {label} を探してください。"
                              + BY_HAND)
    return ident


def confirm(provider, label, row, verify_seconds, poll, stopping, known):
    """止める → 読み直す、を確かめられるまで繰り返す。("stopped" か "never_created", 番号) を返す。

    「作られていない」は、要求を 1 つも送っていないか、最後の要求から provider.settle 秒たったあとも、verify_seconds の間ずっと
    一覧に無いときだけ。返事を待たずに切れた要求は、しばらく後に通ることがある。
    """
    limit = time.monotonic() + verify_seconds
    ident, reason, interrupts, first = row["instance"], "", 0, True
    done = set()  # 止まったと確かめた番号
    if ident is None and row["posted_ms"] is None:
        return "never_created", None
    while interrupts < 2:
        try:
            if not first:
                left = limit - time.monotonic()
                if left <= 0:
                    break
                time.sleep(min(poll, 5.0, left))
            first = False
            ident = ident or known() or find(provider, label, row["tag"])
            if ident is None:
                since = (now_ms() - row["posted_ms"]) / 1000
                last = since >= verify_seconds or limit - time.monotonic() <= 0.05
                if since >= provider.settle and (last or not provider.settle):
                    say("[停止] この札のものは提供元にありません")
                    return "never_created", None
                reason = "作成の要求から間がなく、遅れて作られるかもしれません"
                continue
            trouble = ""
            try:
                provider.stop(ident)
            except (JobError, OSError) as exc:  # もう止まっているものを止めると失敗する相手もある。状態は必ず読む
                trouble = f"。停止の要求は失敗しました: {exc}"
            stopping(ident)
            state = provider.state(ident)
            if state in provider.stopped:
                done.add(ident)
                # 要求の送り直しが重なると、同じ札のものが 2 つできるかもしれない
                more = named(provider, label, done) if provider.can_list and provider.known_key == provider.key_id else None
                if more is None:
                    say(f"[停止] 確認しました（{state}）")
                    return "stopped", ident
                ident, state = more, "同じ札のものがもう 1 つある"
            reason = f"状態は {state} のまま{trouble}"
        except KeyboardInterrupt:
            interrupts += 1
            if interrupts == 1:
                say("[停止] 止まったことを確かめています。もう一度中断すると、確かめずに終わります")
        except StopUnconfirmed:
            raise
        except (JobError, OSError) as exc:
            reason = str(exc)
    raise StopUnconfirmed(f"止まったことを確かめられません（{reason}）。動き続けている（課金のある所なら課金が続いている）おそれがあります。"
                          f"reconcile で確かめるか、提供元の画面で {ident or label} を止めてください。{BY_HAND}")


def shut_down(provider, ledger, tag, outcome, verify_seconds, poll=5.0, row=None):
    """1 つの起動を止めて確かめ、台帳に書く。台帳が壊れていても止め終え、書けなかったことを faults で返す。

    row は、呼ぶ側が覚えている起動。台帳を読めないときや、台帳に番号を書けなかったときはこちらを使う。
    """
    say("[停止] 止めて、状態を読み直します")
    faults, begun = [], []

    def note(step, *args):
        try:
            return step(*args)
        except LedgerError as exc:
            if str(exc) not in faults:
                faults.append(str(exc))

    def stopping(ident=None):
        if ident not in begun:  # 止める要求を出したあとに 1 回だけ書く
            begun.append(ident)
            note(ledger.stopping, tag, outcome, ident)

    def known():
        now = note(ledger.get, tag)
        return now and now["instance"]

    written = note(ledger.get, tag)
    if written is None and row is None:
        raise LedgerError(faults[0])
    row = {**(written or {}), **(row or {})}
    row["instance"] = row["instance"] or (written and written["instance"])
    if row["instance"] is None and row["posted_ms"] is not None:
        stopping()  # 番号が分かるまでは要求を出せない。確かめている途中だと、先に残す
    try:
        state, ident = confirm(provider, ledger.label(tag), row, verify_seconds, poll, stopping, known)
    except StopUnconfirmed:
        stopping(row["instance"])
        written = note(ledger.get, tag)
        if not written or written["state"] != "stopped":  # ほかの端末が確かめ終えていれば、それでよい
            raise
        state, ident = "stopped", written["instance"]
    left = note(ledger.settle, tag, state, outcome, ident)
    if left not in (None, state, "stopped"):
        raise StopUnconfirmed("確かめている間に、この札のものが作られました。reconcile を実行してください")
    return {"state": left or state, "instance": ident, "faults": faults}


def stop_run(ledger, run, provider_of, poll, rows=()):
    """run に停止の指示を残し、開いている起動を全部止める。指示のあとは、再試行も空き待ちも新しく作れない。"""
    faults, found, done = [], {r["tag"]: r for r in rows}, []
    if run is not None:
        try:
            ledger.request_stop(run)
        except LedgerError as exc:
            faults.append(f"動いている道具へ停止を知らせられないので、作り直すおそれがあります（{exc}）")
        try:
            found = {**{r["tag"]: r for r in ledger.rows(run=run, states=OPEN)}, **found}
        except LedgerError as exc:
            faults.append(str(exc))
    for row in found.values():
        try:
            if faults:  # 知らせられないので待たない。作っている途中の道具も、台帳に書けなければ自分で止める
                row = {**ledger.get(row["tag"]), **{k: row[k] for k in ("instance", "state") if row[k]}}
            else:
                row = wait_for_driver(ledger, row, poll)
        except JobError as exc:
            if isinstance(exc, StopUnconfirmed):
                raise
            faults.append(str(exc))
        if row["state"] in OPEN:
            try:
                ended = shut_down(provider_of(row), ledger, row["tag"], row["outcome"] or "stopped", VERIFY, poll, row)
            except StopUnconfirmed:
                raise
            except (JobError, OSError) as exc:  # 鍵が無いなど。止める要求も出せていない
                raise StopUnconfirmed(f"{ledger.label(row['tag'])} を止められません（{exc}）") from None
            faults += [f for f in ended["faults"] if f not in faults]
            row = {**row, "state": ended["state"]}
        done.append({"tag": row["tag"], "state": row["state"]})
    if faults:
        raise StopUnconfirmed("止める作業は終えましたが、台帳に残せませんでした。" + " / ".join(faults) + "。直してから reconcile を実行してください")
    return done


def wait_for_driver(ledger, row, poll):
    """作成の要求が飛んでいるかもしれない間は、送った道具に任せる。返事を知っているのはその道具だけなので。"""
    limit, told = time.monotonic() + VERIFY, False
    while row["state"] == "creating" and row["instance"] is None and row["run"] in ledger.live_runs():
        if not told:
            say("[停止] 作っている途中の道具に知らせました。片付けを待っています")
            told = True
        if time.monotonic() >= limit:
            raise StopUnconfirmed(f"作っている途中の道具が片付けを終えません。{ledger.label(row['tag'])} を提供元の画面で確かめてください")
        time.sleep(min(poll, 1.0))
        row = ledger.get(row["tag"])
    return row


def provider_for(row):
    provider = build(row["config"])
    provider.known_key = row["key_id"]
    return provider


def stop(ledger, tag, poll=5.0):
    """別の端末から止める。その起動が終わっていても、同じ run が再試行を待っていれば、それも止める。"""
    row = ledger.get(tag)
    if row["state"] == "closed_by_hand":
        return {"tag": tag, "state": row["state"], "stopped": False, "checked_by": "人", "launches": []}
    if row["state"] in OPEN or row["run"] in ledger.open_runs():
        launches = stop_run(ledger, row["run"], provider_for, poll, [row] if row["state"] in OPEN else [])
    else:
        launches = []
    state = next((r["state"] for r in launches if r["tag"] == tag), row["state"])
    return {"tag": tag, "state": state, "stopped": True, "launches": launches}


def close_by_hand(ledger, tag, confirm=None, stopped_ms=None):
    """道具では確かめられないもの（鍵を失った、機械が返ってこない）を、人が確かめたこととして閉じる。

    confirm が無ければ、画面で探すものと digest を出すだけ。記録は「人が確認」で、道具が止めた・確かめたとは書かない。
    """
    row = ledger.get(tag)
    require(row["state"] == "stop_unconfirmed", f"stop で確かめられなかった起動だけを閉じられます（今の状態は {row['state']}）。先に stop を実行してください")
    now = now_ms()
    require(stopped_ms is None or row["created_ms"] <= stopped_ms <= now, "--stopped-at は、作った時刻から今までの間で指定してください")
    look, digest = {"name": ledger.label(tag), "instance": row["instance"]}, digest_of(encode([tag, row["instance"], row["run"]]))
    report = {"tag": tag, "look_for": look, "provider": row["provider"], "created_at": stamp(row["created_ms"]),
              "hard_stop_at": stamp(row["hard_stop_ms"]), "digest": digest, "closed": False}
    if confirm is None:
        return {**report, "next": "作ったアカウントの画面で、この名前と番号のものが動いておらず、残ってもいないことを確かめてから --confirm を付けてください"}
    require(confirm == digest, "--confirm が今の digest と違います。もう一度確かめてください")
    ledger.close_by_hand(tag, now if stopped_ms is None else stopped_ms)
    return {**report, "closed": True, "state": "closed_by_hand", "checked_by": "人"}


def _collect_listed_targets(ledger, rows, configs, sort):
    built, asked, seen, others, unknown, unlabelled = {}, set(), set(), [], [], 0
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
                if tag == "":
                    others.append(pod["name"])
                unlabelled += tag is None
                continue
            row = rows.get(tag)
            seen.add(tag)
            sort({"provider": provider.name, "tag": tag, "id": pod["id"], "status": pod["status"], "created_at": pod["created_at"],
                  "per_hour": pod["per_hour"], "ledger": row["state"] if row else "記録なし", "config": name}, row)
    return built, seen, others, unknown, unlabelled


def _collect_open_targets(rows, built, seen, sort):
    for tag, row in rows.items():
        name = digest_of(encode(row["config"]))
        provider = built.get(name)
        if row["state"] not in OPEN or tag in seen or provider is None:
            continue
        provider.known_key = row["key_id"]
        item = {"provider": row["provider"], "tag": tag, "id": row["instance"], "status": None, "created_at": None,
                "per_hour": row["per_hour"], "ledger": row["state"], "config": name}
        try:
            if row["instance"] or not provider.can_list:
                item["status"] = provider.state(row["instance"] or tag)
            else:
                item["status"] = "一覧に無い" if provider.known_key == provider.key_id else "読めません: 作ったときと鍵が違います"
        except JobError as exc:
            item["status"] = f"読めません: {exc}"
        sort(item, row)


def _apply_reconcile(ledger, rows, configs, built, seen, chosen, targets, poll, report):
    def finish(item):
        tag, provider, faults = item["tag"], built[item["config"]], []
        row = rows.get(tag) or {"tag": tag, "run": None, "state": "stop_unconfirmed", "outcome": None, "instance": item["id"],
                                "posted_ms": now_ms(), "key_id": provider.key_id}
        try:  # 書けなくても止める
            if tag not in rows:  # 台帳の記録だけが失われた、自分の札のもの
                ledger.begin(tag, job_id="", job_dir="", provider=item["provider"], config=configs[item["config"]],
                             key_id=provider.key_id, hard_stop_ms=now_ms(), instance=item["id"], state="stop_unconfirmed")
            elif tag in seen and (row["state"] not in OPEN or not row["instance"]):  # 終わったと書いてあっても、一覧に居るなら終わっていない
                row = {**row, "instance": item["id"], "state": "stop_unconfirmed"}
                ledger.update(tag, instance=item["id"], state="stop_unconfirmed", stopped_ms=None)
        except LedgerError as exc:
            faults.append(str(exc))
        provider.known_key = row["key_id"]
        stop_run(ledger, row["run"], lambda r: provider if r["tag"] == tag else provider_for(r), poll, [row])
        if faults:
            raise StopUnconfirmed("止めましたが、台帳に残せませんでした。" + faults[0])

    for run in chosen:
        try:
            ledger.request_stop(run)
        except LedgerError as exc:
            report["unconfirmed"].append({"tag": None, "reason": f"再試行を待つ道具へ停止を知らせられません（{exc}）"})
    for item in targets:
        try:
            finish(item)
            report["stopped"].append(item["tag"])
        except (JobError, OSError) as exc:
            report["unconfirmed"].append({"tag": item["tag"], "reason": str(exc)})


def reconcile(ledger, config=None, apply=False, confirm=None, include_active=False, poll=5.0):
    """台帳と提供元の一覧を突き合わせる。まず一覧と digest を出し、同じ digest を渡されたときだけ止める。

    対象は、この台帳の札が付いたものだけ。別の台帳の札や、札の無いものは数を知らせるだけで触らない。
    """
    rows = {r["tag"]: r for r in ledger.rows()}
    live = ledger.live_runs()
    targets, busy = [], []
    configs = {digest_of(encode(r["config"])): r["config"] for r in rows.values()
               if r["provider"] == "runpod" or r["state"] in OPEN}
    if config is not None:
        configs[digest_of(encode(config))] = config

    def sort(item, row):
        """ほかの道具が見ている最中のものは、頼まれない限り外す。終わったはずなのに残っているものは、必ず対象にする。"""
        watched = row is not None and row["state"] in OPEN and row["run"] in live
        (busy if watched and not include_active else targets).append(item)

    built, seen, others, unknown, unlabelled = _collect_listed_targets(ledger, rows, configs, sort)
    _collect_open_targets(rows, built, seen, sort)
    # 再試行を待っている run は、止める相手がまだ無くても、放っておけば次を作る
    waiting = sorted(ledger.open_runs() - {r["run"] for r in rows.values() if r["state"] in OPEN})
    targets.sort(key=lambda r: r["tag"])
    chosen = waiting if include_active else []
    digest = digest_of(encode([[[r["provider"], r["tag"], r["id"]] for r in targets], chosen]))
    report = {"ledger": ledger.id, "targets": [{k: v for k, v in item.items() if k != "config"} for item in targets],
              "being_driven": [r["tag"] for r in busy], "waiting_runs": len(waiting), "other_ledgers": others,
              "unlabelled": unlabelled, "unreadable": unknown, "digest": digest, "stopped": [], "unconfirmed": []}
    if not apply:
        return report
    require(confirm == digest, "--confirm が今の一覧の digest と違います。もう一度一覧を確かめてください")
    _apply_reconcile(ledger, rows, configs, built, seen, chosen, targets, poll, report)
    return report
