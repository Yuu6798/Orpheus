"""動きの検品（check.animation）の、付けたときだけ効く指定: 床の高さ・手どうしの重なり・意図した接触やすべりの宣言。

- floor_z_m: 床の高さ（世界の z。m）。付けなければ 0。
- arm_arm_hands: 左右の腕の重なりを、手首とこぶしまで見る。付けなければ見ない（道具を両手で持つと隣り合うため）。
- intended: 意図した接触・すべりの宣言の並び [{"name", "signals", "part"（任意）, "frames"（任意）, "max_value"（任意）}, …]。
  当てはまる候補は出来事に挙げず、宣言ごとに「何コマ・いちばん大きい値」を報告の intended に出す。max_value（出来事と同じ単位。
  cm・度・回）を超えた候補は、宣言していない物として出来事に残す。消すのではなく、宣言した側が確かめられる形で分ける。
"""
import math

from .animation_report import LABEL, SettingsError

KEYS = ("floor_z_m", "arm_arm_hands", "intended")


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def read(parameters):
    """パラメーターから、付けた指定だけを確かめて取り出す（1 つも無ければ空の表）。"""
    out = {}
    if "floor_z_m" in parameters:
        if not _finite(parameters["floor_z_m"]):
            raise SettingsError(f"floor_z_m は床の高さ（m）の数にしてください: {parameters['floor_z_m']!r}")
        out["floor_z_m"] = float(parameters["floor_z_m"])
    if "arm_arm_hands" in parameters:
        if not isinstance(parameters["arm_arm_hands"], bool):
            raise SettingsError(f"arm_arm_hands は true か false にしてください: {parameters['arm_arm_hands']!r}")
        out["arm_arm_hands"] = parameters["arm_arm_hands"]
    if "intended" in parameters:
        rules = parameters["intended"]
        if not isinstance(rules, list) or not rules:
            raise SettingsError(f"intended は意図した接触の宣言の並びにしてください: {rules!r}")
        for k, rule in enumerate(rules):
            _rule(rule, f"intended[{k}]")
        if len({rule["name"] for rule in rules}) != len(rules):
            raise SettingsError("intended の name が重なっています")
        out["intended"] = [dict(rule) for rule in rules]
    return out


def _rule(rule, where):
    if not isinstance(rule, dict) or set(rule) - {"name", "signals", "part", "frames", "max_value"}:
        raise SettingsError(f"{where} は name・signals・part・frames・max_value の表にしてください: {rule!r}")
    if not isinstance(rule.get("name"), str) or not rule["name"]:
        raise SettingsError(f"{where} の name（何の接触か）が要ります")
    signals = rule.get("signals")
    if not isinstance(signals, list) or not signals or not all(s in LABEL for s in signals):
        raise SettingsError(f"{where} の signals は信号の名前の並びにしてください（{sorted(LABEL)}）: {signals!r}")
    part = rule.get("part", [])
    if not isinstance(part, list) or not all(isinstance(p, str) and p for p in part):
        raise SettingsError(f"{where} の part は場所の言葉の並びにしてください: {part!r}")
    frames = rule.get("frames")
    if frames is not None and (not isinstance(frames, list) or len(frames) != 2 or frames[0] > frames[1]
                               or not all(isinstance(v, int) and not isinstance(v, bool) for v in frames)):
        raise SettingsError(f"{where} の frames は [最初のコマ, 最後のコマ]（整数、最初 ≤ 最後）にしてください: {frames!r}")
    if "max_value" in rule and (not _finite(rule["max_value"]) or rule["max_value"] <= 0):
        raise SettingsError(f"{where} の max_value は 0 より大きい数（出来事と同じ単位）にしてください: {rule['max_value']!r}")


def split_intended(hits, rules):
    """候補 hits（コマ, 信号, 場所, 値, …）を (出来事にする物, 宣言ごとのまとめ) に分ける。先に書いた宣言が優先。"""
    kept, used = [], [[] for _ in rules]
    for hit in hits:
        value = hit[3] * 100 if LABEL[hit[1]][2] == "cm" else hit[3]
        for rule, rows in zip(rules, used, strict=True):
            span = rule.get("frames")
            if (hit[1] in rule["signals"] and (span is None or span[0] <= hit[0] <= span[1])
                    and (not rule.get("part") or any(word in hit[2] for word in rule["part"])) and value <= rule.get("max_value", math.inf)):
                rows.append((hit[0], hit[1], hit[2], value))
                break
        else:
            kept.append(hit)
    out = []
    for rule, rows in zip(rules, used, strict=True):
        frames = sorted({row[0] for row in rows})
        out.append({**rule, "matched_frames": len(frames), "first_last": [frames[0], frames[-1]] if frames else None,
                    "peak_value": round(max(row[3] for row in rows), 1) if rows else None,
                    "found": sorted({f"{row[1]} {row[2]}" for row in rows})})
    return kept, out
