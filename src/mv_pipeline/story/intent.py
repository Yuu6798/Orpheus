"""Recognize a small, auditable set of Japanese directions, not unrestricted prose."""

import math
import re
from fractions import Fraction

from ..validate import require
from . import lyric_evidence as lyrics
from .common import fields, ident, indexed, strings, text

_NEGATIVE = re.compile(
    r"ない|なく|なかった|ません|禁止|避け|やめ|せず|めず|ずに|以外|ではなく|じゃなく|かも|なら|たいが|[?？]"
)
_HOLD = re.compile(r"(?:静止|止める|止まる|固定|動かさない)")
_IN = re.compile(r"寄る|寄り|ズームイン|アップに")
_OUT = re.compile(r"引く|引きに|ズームアウト|遠景へ")
_PAIR = re.compile(r"(?:二人|ふたり|2人|２人|両者).{0,12}(?:同じ画|同一画|同じフレーム|一緒に|並べ|並ぶ|映す|見せ)")
_REVEAL = re.compile(r"見せ|映す|現れ|出す|生え|初めて|姿を見せ")
_OPEN = re.compile(r"(?:前奏|イントロ|冒頭|開幕|最初のカット)(?:で|は|に|から|を)")
_END = re.compile(
    r"(?:最後の音|最後のカット|終幕|ラスト|アウトロ|画面の終わり|曲の終わり|最後)(?:で|は|に|まで|が|を)"
)
_FIELDS = {
    "角": ("角", "horns", "horn"),
    "翼": ("翼", "wings"),
    "羽": ("羽", "wings"),
    "仮面": ("仮面", "mask"),
    "帽子": ("帽子", "hat"),
    "眼鏡": ("眼鏡", "glasses"),
}


def evidence(data, music, hints):
    fields(hints, "labels links", "hints")
    labels = hints.get("labels", {})
    require(isinstance(labels, dict), "hints.labels は画像 ID ごとの語句です")
    candidates = {k for p in data["panels"] for k in p.get("assets", [])}
    for key, values in labels.items():
        require(key in candidates and strings(values, key), f"候補とラベルを確認してください: {key}")
    links = hints.get("links", [])
    require(isinstance(links, list), "hints.links は配列です")
    lines = indexed(data.get("lyrics", []), "lyrics")
    fps, frames = music["fps"], music["frames"]
    rows = lyrics.collect({**data, "link_lyrics": True, "lyrics": list(lines.values())}, fps, frames)
    for items in rows.values():
        for item in items:
            if item.get("via") == "ordered":
                item.update(status="ambiguous", line_ids=item["alternatives"])
    by_key = {(data["panels"][i]["id"], r["quote"]): r for i, items in rows.items() for r in items}
    for link in links:
        fields(link, "panel quote line", "links")
        cue = (ident(link.get("panel")), text(link.get("quote"), "引用"))
        key = ident(link.get("line"))
        item = by_key.get(cue)
        require(
            item is not None and item["status"] == "ambiguous" and key in item["line_ids"],
            f"曖昧な引用と歌詞行の候補を確認してください: {cue} / {key}",
        )
        assert item is not None
        line = lines[key]
        item.update(
            status="candidate",
            line_ids=[key],
            start=math.ceil(Fraction(str(line["start_s"])) * fps),
            end=lyrics.end_frame(line, fps, frames),
            hint=True,
        )
    for items in rows.values():
        for item in items:
            if item["status"] == "candidate":
                full = lyrics.normalize(lines[item["line_ids"][0]]["text"])
                fragment = lyrics.normalize(item["quote"])
                item["head"] = full.startswith(fragment)
                item["tail"] = full.endswith(fragment)
    return rows


def fixed_camera(script):
    return bool(
        re.search(
            r"(?:カメラ|画面|絵|構図|全編|場面|全体)(?:は|を|のまま|では|で)?(?:ずっと|完全に|最後まで)?(?:固定|静止|動かさない|止める)",
            script,
        )
    )


def _camera(clause):
    moves = [
        move for regex, move in ((_HOLD, "hold"), (_IN, "push_in"), (_OUT, "pull_out")) if regex.search(clause)
    ]
    return moves[0] if len(moves) == 1 else None


def _subject(clause, cast, labels, eligible):
    """Return one supported asset, or an adjacent before→after pair for a reveal."""
    matches = {k for k in eligible if any(word in clause for word in labels.get(k, []))}
    if matches:
        return ("画像ラベル", [next(iter(matches))]) if len(matches) == 1 else ("複数の画像ラベルに一致", [])
    actors = {a["id"] for a in cast if a["kind"] == "character"}
    named = {a["id"] for a in cast if a["name"] in clause}
    if _PAIR.search(clause):
        if len(actors) != 2:
            return "二人の特定が必要", []
        named.update(actors)
    if _REVEAL.search(clause):
        keys = [
            syn
            for word, syn in _FIELDS.items()
            if re.search(r"(?<![一-龯ァ-ヶ])" + re.escape(word) + r"(?:を|が|の|は)", clause)
        ]
        if len(keys) == 1:
            states = []
            for key, image in eligible.items():
                if not named <= set(image["subjects"]):
                    continue
                for who, facts in image.get("features", {}).items():
                    for prop in keys[0]:
                        if who in image["subjects"] and type(facts.get(prop)) is bool:
                            states.append((key, who, prop, facts[prop]))
            if len({(who, prop) for _, who, prop, _ in states}) == 1:
                flags = [x[-1] for x in states]
                if True in flags and flags == sorted(flags):
                    i = flags.index(True)
                    if i:
                        return "属性が現れる直前と直後", [states[i - 1][0], states[i][0]]
                    if len(states) == 1:
                        return "確認済みの属性", [states[0][0]]
            return "属性の変化を特定できない", []
    if named and (_PAIR.search(clause) or _REVEAL.search(clause) or _camera(clause)):
        options = [k for k, a in eligible.items() if set(a["subjects"]) == named]
        if len(options) == 1:
            return "登場者の一致", options
        return "被写体だけでは絵が一意にならない", []
    return "", []


def requests(panel, span, entities, labels, eligible, links, frames):
    """Each result describes a proposal or a reason for not making one."""
    script = panel["intent"]
    cast = [entities[k] for k in panel["subjects"]]
    order = panel.get("assets", [])
    masked = lyrics.QUOTED.sub(" ", script)
    for edge, pattern, position, caption in ((0, _OPEN, 0, "冒頭"), (frames, _END, -1, "終幕")):
        if (span["start"] if edge == 0 else span["end"]) != edge:
            continue
        matches = [
            part for part in re.split(r"[。！!\n]", masked) if pattern.search(part) and not _NEGATIVE.search(part)
        ]
        if not matches:
            continue
        clause = matches[-1]
        row = {"source": clause, "reason": f"{caption}の指示と候補順", "frame": 0 if edge == 0 else frames - 1}
        if not order or order[position] not in eligible:
            yield {**row, "defer": "端の候補が未確認"}
            continue
        key = order[position]
        named = {a["id"] for a in cast if a["name"] in clause}
        if not named <= set(eligible[key]["subjects"]):
            yield {**row, "defer": "端の候補と被写体が異なる"}
            continue
        yield {**row, "assets": [key], "move": _camera(clause)}

    checked = {r["quote"]: r for r in lyrics.verdict(links, span)}
    for match in lyrics.QUOTED.finditer(script):
        quote = match[0][1:-1]
        link = checked[quote]
        clause = re.split(r'[。！!\n「『“"]', script[match.end() :], maxsplit=1)[0].strip()
        row = {"source": match[0] + clause, "quote": quote, "lines": link["line_ids"]}
        if link["status"] != "covered":
            why = {"ambiguous": "歌詞の候補が複数", "outside": "場面の外", "too_short": "引用が短い"}
            yield {**row, "defer": why.get(link["status"], "歌詞に一致しない引用（台詞など）")}
            continue
        end = bool(re.match(r"^(?:の)?(?:語尾|末尾|最後|終わり|歌い終わり)", clause))
        if not link["tail" if end else "head"]:
            yield {**row, "defer": "引用が行の途中。語の時刻が必要"}
            continue
        frame = link["end"] - 1 if end else link["start"]
        row.update(frame=frame, at="tail" if end else "head", hint=bool(link.get("hint")))
        if not end and not re.match(r"^(?:で|に合わせ|の頭|の歌い出し|の冒頭|の開始|と同時)", clause):
            yield {**row, "defer": "歌詞のどの瞬間か指定が必要"}
            continue
        if (
            _NEGATIVE.search(clause)
            or re.search(r"前に|あとに|後に|直後|直前|秒後|秒前|たり|もしくは|または", clause)
            or ("手を止める" in clause or "足を止める" in clause)
            or re.search(r"(?:時間|音楽|歌|曲|音|息|指先|腕|歩み|足|手)(?:が|を)(?:止める|止まる)", clause)
        ):
            yield {**row, "defer": "否定・条件・相対時刻を要確認"}
            continue
        reason, assets = _subject(clause, cast, labels, eligible)
        move = _camera(clause)
        if (reason and not assets) or (not assets and not move):
            yield {**row, "defer": reason or "動きや絵の根拠が不足"}
        elif not assets and move != "hold" and re.search(r"[をに]寄|へ寄|を映", clause):
            yield {**row, "defer": "寄り先の画像ラベルが必要"}
        else:
            yield {**row, "reason": reason or "歌詞とカメラの指示", "assets": assets, "move": move}
