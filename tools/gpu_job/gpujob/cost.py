"""見積もりと上限。単価は利用者の指定か、提供元の応答だけを使う（この道具は料金表を持たない）。"""

from decimal import Decimal

from .agent import require

# 期限で止める仕組みは少し遅れて効く。見積もりにはその分も入れる。
STOP_MARGIN = 120
HOUR = Decimal(3600)


def paid_seconds(contract):
    limits = contract["limits"]
    return limits["setup_seconds"] + limits["run_seconds"] + limits["collect_seconds"] + STOP_MARGIN


def show(amount):
    return None if amount is None else format(amount.quantize(Decimal("0.0001")), "f")


def transfer_seconds(size, mbps):
    return None if not mbps else round(size * 8 / (mbps * 1_000_000), 1)


def estimate(bundle, quote, spent, boot=None, mbps=None):
    """最悪の場合の費用と、分かっている範囲の時間。分からないものは null にして理由を書く。"""
    limits = bundle.contract["limits"]
    rate = quote["per_hour"]
    seconds = paid_seconds(bundle.contract)
    worst = None if rate is None else rate * seconds / HOUR
    cap = None if limits["max_cost"] is None else Decimal(limits["max_cost"])
    up, down = transfer_seconds(bundle.doc["bytes"], mbps), transfer_seconds(limits["max_output_bytes"], mbps)
    notes = list(quote["notes"])
    if boot is None:
        notes.append("起動待ちの時間は、この台帳に実績がないので見積もれません")
    if mbps is None:
        notes.append("転送の時間は --mbps を指定すると計算します")
    elif up > limits["setup_seconds"]:
        notes.append("入力の転送だけで setup_seconds を超える計算です")
    elif down > limits["collect_seconds"]:
        notes.append("出力が上限まで大きいと、collect_seconds を超える計算です")
    if spent:
        notes.append("max_cost からは、同じ束で既に使った分（推定）を引きます")
    return {"currency": bundle.contract["currency"], "per_hour": show(rate), "rate_source": quote["source"],
            "max_paid_seconds": seconds, "worst_cost_per_attempt": show(worst), "max_attempts": bundle.contract["retry"]["max_attempts"],
            "max_cost": show(cap), "spent_estimate": show(spent), "queue_seconds_limit": limits["queue_seconds"],
            "boot_seconds_measured": boot, "input_bytes": bundle.doc["bytes"], "output_bytes_limit": limits["max_output_bytes"],
            "upload_seconds": up, "download_seconds_limit": down, "notes": notes}


def check_budget(contract, rate, spent):
    """1 回分の最悪の費用が、残りの上限に収まるときだけ始める。"""
    cap = contract["limits"]["max_cost"]
    require(rate is not None, "単価が分からないので始めません（--per-hour で指定できます）")
    require(cap is not None, "課金のある実行には、契約の limits.max_cost が要ります")
    worst, left = rate * paid_seconds(contract) / HOUR, Decimal(cap) - spent
    require(worst <= left, f"最悪の場合の費用 {show(worst)} が、残りの上限 {show(left)} {contract['currency']} を超えます")
    return left


def cost_of_rate(per_hour, milliseconds):
    return Decimal(per_hour or 0) * max(0, milliseconds) / 3_600_000
