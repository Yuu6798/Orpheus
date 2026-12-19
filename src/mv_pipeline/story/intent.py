"""Recognize a small, auditable set of Japanese directions, not unrestricted prose."""

import math
import re
from fractions import Fraction

from ..validate import require
from . import lyric_evidence as lyrics
from .common import fields, ident, indexed, strings, text

_NEGATIVE = re.compile(
    r"ない|なく|なかった|ません|禁止|避け|やめ|せず|めず|ずに|以外|ではなく|じゃなく|かも|なら|たいが|[?？]"
    r"|(?:る|す|く|せ)な(?:よ|ね|[、,。！!\s]|$)|(?:る|す|く)か|としたら|場合|迷う|未定|検討|候補"
    r"|前に|あとに|(?<!最)後に|直後|直前|秒後|秒前|たり|もしくは|または|あるいは"
)
_SEPARATE = re.compile(
    r"別々|別の(?:絵|画|カット|ショット)|交互|順番に|一人(?:ずつ|づつ)|ひとりずつ|[1１]人ずつ|片方ずつ|個別"
)
_ACTOR = re.compile(
    r"立ち止ま|寄り(?:道|添|集)|最寄り|(?:立ち|駆け|近|歩み|すり|擦り|忍び)寄|寄ってから|たぐり寄"
    r"|(?:時間|音楽|歌|曲|音|息|指先|腕|歩み|足|手)(?:が|を)(?:止める|止まる)"
    r"|(?<!カメラ)を(?:ゆっくり|少し)?引く|(?:人物|人|彼|彼女|足|手|顔)(?:を|が)(?:寄せ|寄る|引く)"
)
_KEEP = re.compile(r"(?:カメラ|画面|構図)(?:は|を)?動かさない(?=[、,。！!\s]|$)")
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


def _unquoted(script):
    # The beginning or end of a lyric is not the first or last frame of a song.
    masked = lyrics.QUOTED.sub("\0", script)
    return [part for part in re.split(r"[。！!\n]", masked) if "\0" not in part]


def fixed_camera(script):
    return bool(
        re.search(
            r"(?:カメラ|画面|絵|構図|全編|場面|全体)(?:は|を|のまま|では|で)?(?:ずっと|完全に|最後まで)?(?:固定|静止|動かさない|止める)",
            "\n".join(_unquoted(script)),
        )
    )


def _camera(clause):
    moves = [
        move for regex, move in ((_HOLD, "hold"), (_IN, "push_in"), (_OUT, "pull_out")) if regex.search(clause)
    ]
    return moves[0] if len(moves) == 1 else None


def _caution(clause, cast):
    # A direct camera freeze is the one negated form with clear positive semantics.
    if _NEGATIVE.search(_KEEP.sub("固定", clause)) or _SEPARATE.search(clause):
        return "否定・条件・別々の描写・相対時刻を要確認"
    if _ACTOR.search(clause) or any(
        re.search(re.escape(a["name"]) + r"(?:が|は)[^、,]{0,10}(?:寄る|引く|止まる)", clause)
        for a in cast
        if a["kind"] == "character"
    ):
        return "人物や物の動きとカメラの指示を区別できない"
    if sum(bool(p.search(clause)) for p in (_HOLD, _IN, _OUT)) > 1:
        return "複数のカメラ操作は個別に指定"
    return None


def _subject(clause, cast, labels, eligible, *, edge=None):
    """A label restricts an otherwise valid request. It cannot override the cast or state."""
    matches = {k for k, terms in labels.items() if any(word in clause for word in terms)}
    if len(matches) > 1:
        return "複数の画像ラベルに一致", []
    tag = next(iter(matches), None)
    if tag and tag not in eligible:
        return "画像ラベルの候補が未確認または条件外", []
    if edge and tag and edge != tag:
        return "端の候補と画像ラベルが異なる", []
    target = tag or edge
    actors = {a["id"] for a in cast if a["kind"] == "character"}
    named = {a["id"] for a in cast if a["name"] in clause}
    if _PAIR.search(clause):
        if len(actors) != 2:
            return "二人の特定が必要", []
        named.update(actors)
    if target and not named <= set(eligible[target]["subjects"]):
        return "指定した画像と被写体が異なる", []
    if _REVEAL.search(clause):
        keys = [
            syn
            for word, syn in _FIELDS.items()
            if re.search(r"(?<![一-龯ァ-ヶ])" + re.escape(word) + r"(?:を|が|の|は|と|や)", clause)
        ]
        if len(keys) > 1:
            return "複数の属性を個別に確認", []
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
                    if target and target != states[i][0]:
                        return "指定した画像と属性の変化が異なる", []
                    if i:
                        return "属性が現れる直前と直後", [states[i - 1][0], states[i][0]]
                    if len(states) == 1:
                        return "確認済みの属性", [states[0][0]]
            return "属性の変化を特定できない", []
    if target:
        return "画像ラベル" if tag else "端の候補", [target]
    if named and (_PAIR.search(clause) or _REVEAL.search(clause) or _camera(clause)):
        options = [k for k, a in eligible.items() if set(a["subjects"]) == named]
        if len(options) == 1:
            return "登場者の一致", options
        return "被写体だけでは絵が一意にならない", []
    return "", []


def _edge_clause(parts, cast, labels):
    """Prefer an explicit direction to prose about events. Never resolve conflicts by order."""
    warnings = {p: _caution(p, cast) for p in parts}
    clear = [p for p in warnings if not warnings[p]]
    directions = [
        p
        for p in clear
        if _camera(p)
        or _REVEAL.search(p)
        or _PAIR.search(p)
        or any(word in p for words in labels.values() for word in words)
    ]
    choices = directions or clear
    if not choices:
        return parts[-1], warnings[parts[-1]]
    if len(choices) > 1:
        return parts[-1], "複数の指示があるため時刻を要確認"
    clause = choices[0]
    # Also check the inflected negative forms that the action matchers do not recognize.
    stems = {
        "push_in": r"寄[るらり]|ズームイン",
        "pull_out": r"引[くかき]|ズームアウト",
        "hold": r"止[めま]|固定|静止",
    }
    move = _camera(clause)
    for part, warning in warnings.items():
        if not warning:
            continue
        if (move and re.search(stems[move], part)) or re.search(r"映[さす]|見せ|同じ画|並べ", part):
            return clause, "同じ時刻に条件や否定のある指示を要確認"
    return clause, None


def requests(panel, span, entities, labels, eligible, links, frames):
    """Each result describes a proposal or a reason for not making one."""
    script = panel["intent"]
    cast = [entities[k] for k in panel["subjects"]]
    order = panel.get("assets", [])
    labels = {key: labels[key] for key in order if key in labels}
    unquoted = _unquoted(script)
    for edge, pattern, position, caption in ((0, _OPEN, 0, "冒頭"), (frames, _END, -1, "終幕")):
        if (span["start"] if edge == 0 else span["end"]) != edge:
            continue
        matches = [part for part in unquoted if pattern.search(part)]
        if not matches:
            continue
        clause, warning = _edge_clause(matches, cast, labels)
        row = {"source": clause, "reason": f"{caption}の指示と候補順", "frame": 0 if edge == 0 else frames - 1}
        if warning:
            yield {**row, "defer": warning}
            continue
        if not order or order[position] not in eligible:
            yield {**row, "defer": "端の候補が未確認"}
            continue
        key = order[position]
        reason, selected = _subject(clause, cast, labels, eligible, edge=key)
        if selected != [key]:
            yield {**row, "defer": "前後の属性を指定する時刻が必要" if selected else reason}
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
        warning = _caution(clause, cast)
        if warning:
            yield {**row, "defer": warning}
            continue
        reason, assets = _subject(clause, cast, labels, eligible)
        move = _camera(clause)
        if (reason and not assets) or (not assets and not move):
            yield {**row, "defer": reason or "動きや絵の根拠が不足"}
        elif not assets and move != "hold" and re.search(r"[をに]寄|へ寄|を映", clause):
            yield {**row, "defer": "寄り先の画像ラベルが必要"}
        else:
            yield {**row, "reason": reason or "歌詞とカメラの指示", "assets": assets, "move": move}
