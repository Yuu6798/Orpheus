"""Local spelling suggestions. An occurrence is never a decision to replace it."""

import re
from collections import defaultdict

from ..validate import require
from .common import fields, strings, text

# Small, transparent defaults. Artists can override the spellings or protect a name.
_WORDS = """
あい 愛 藍
あお 青 蒼 碧
あおい 青い 蒼い 碧い
あかい 赤い 紅い
あつまる 集まる
あかり 明かり 灯り
あさ 朝
あした 明日
あす 明日
あめ 雨 飴
いま 今
いのち 命
いかずち 雷
いろ 色
うた 歌 唄 詩
うみ 海
うしろ 後ろ
えがお 笑顔
おもい 思い 想い
おもいで 思い出 想い出
おと 音
かぜ 風 風邪
かたち 形
かみ 紙 髪 神
かげ 影 陰
かわ 川 河
きおく 記憶
きもち 気持ち
かんじ 漢字 感じ
こうえん 公園 講演 公演
こうかい 後悔 公開 航海
こい 恋 鯉
こいのぼり 鯉のぼり
ことし 今年
きせき 奇跡 軌跡
きみ 君
きょう 今日
こえ 声
こころ 心
こども 子供 子ども
ことば 言葉
さくら 桜
しあわせ 幸せ
しずく 雫 滴
じかん 時間
せかい 世界
そで 袖
そでぐち 袖口
そら 空
たいよう 太陽
ちから 力
つき 月
つの 角
つばさ 翼
てがみ 手紙
とけい 時計
ときどき 時々
とき 時 刻
なつ 夏
なつかしい 懐かしい
なまえ 名前
なみだ 涙
にじ 虹
ぬくもり 温もり
ねがい 願い
はがね 鋼
はし 橋 箸 端
はな 花 鼻
はる 春
はり 針 張り
ひ 火 日 陽
ひかり 光
ひと 人
ひとこま 一コマ
ひとつ 一つ
ひとすじ 一筋
ひとり 一人 独り
ひとりごと 独り言
ふたり 二人
ふく 吹く 服 拭く
ぶん 分 文
ふたつ 二つ
ふゆ 冬
ふね 船 舟
ほし 星
ほしぞら 星空
まえ 前
まち 街 町
まちがい 間違い
まもる 守る
まっしろ 真っ白
まど 窓
みず 水
みち 道 路
みらい 未来
むね 胸
やくそく 約束
ゆき 雪
ゆめ 夢
よる 夜
わたし 私
わたしたち 私たち
わたくし 私
ぼく 僕
ぼくら 僕ら
ぼくたち 僕たち
おれ 俺
おれたち 俺たち
かのじょ 彼女
すこし 少し
とおく 遠く
すべて 全て
いちど 一度
なんど 何度
いっしょ 一緒
ほんとう 本当
あう 会う 合う 遭う
あいたい 会いたい 逢いたい 合いたい
あって 会って 合って 遭って
うたう 歌う 唄う
えがく 描く
かえる 帰る 変える 返る 換える
かく 書く 描く
かいた 書いた 描いた
かいて 書いて 描いて
なく 泣く 鳴く
はなす 話す 離す 放す
ひらく 開く 拓く
ひらいた 開いた 拓いた
みる 見る 観る 診る
"""
DEFAULTS = {r[0]: r[1:] for r in (line.split() for line in _WORDS.splitlines() if line)}

# Use only local evidence. Two different matching senses must remain a choice.
_CONTEXT = {
    "はし": {
        "橋": r"渡|わた[るりっ]|架[かけ]|川の",
        "箸": r"食べ|ご飯|ごはん|つまむ|茶碗",
        "端": r"(紙|机|布|道|ページ|画面|本|部屋|テーブル)の",
    },
    "かみ": {
        "髪": r"梳|とかす|ほど[いく]|結ぶ|なび|黒い|束ね",
        "紙": r"破|折[りるっ]|書[いく]|印刷|一枚",
        "神": r"祈|祭|神社",
    },
    "ひ": {
        "火": r"絶や|燃え|消[させす]|灯す|薪",
        "日": r"あの|この|同じ.{1,2}に|過ぎ|暮れ",
        "陽": r"昇|差し込|浴び",
    },
    "あめ": {"雨": r"降|ふ[るりっ]|濡れ|傘", "飴": r"舐め|なめ|甘い|食べ"},
    "かぜ": {"風": r"吹|なび|そよ|運ぶ", "風邪": r"ひい|引い|治[する]|発熱"},
    "はな": {"花": r"咲|さく|摘[みむ]|散[るりっ]|花瓶", "鼻": r"かむ|つま[むん]|くしゃみ"},
    "はり": {"針": r"時計|とけい|糸|縫|刺す", "張り": r"声に|肌の|弦の"},
    "こうかい": {"後悔": r"悔|涙|二度と", "公開": r"映画|動画|発表", "航海": r"船|海|波"},
    "こうえん": {"公園": r"遊|散歩|ベンチ", "講演": r"講師|登壇|聴講", "公演": r"舞台|劇場|演奏"},
    "こい": {"恋": r"落ち|愛|胸", "鯉": r"池|泳|滝"},
    "ふく": {"吹く": r"風|笛|息を", "服": r"着[るて]|脱[ぐい]|洗濯", "拭く": r"雑巾|汗を|タオル"},
    "ぶん": {"分": r"だけ|ずつ|ごと|ぶんの|多い|すこし", "文": r"読[むみ]|書[くき]|文章|原稿"},
    "きせき": {"軌跡": r"描[いく]|たど|辿|飛行", "奇跡": r"起こ|信じ|願う"},
    "かえる": {"帰る": r"(家|故郷|ふるさと|里|うち)に|家へ", "変える": r"(世界|未来|明日|自分|生き方)を"},
    "かく": {"書く": r"手紙|文字|文章|日記", "描く": r"風景|絵を|肖像|似顔"},
    "なく": {"鳴く": r"猫|犬|鳥|虫|蝉", "泣く": r"涙|悲し|赤ちゃん"},
    "はなす": {"離す": r"手を|目を|距離を", "話す": r"言葉|声で|事情|日本語"},
    "ひらく": {"開く": r"手|紙|扉|ドア|心|窓|瞳|目を|本を", "拓く": r"未来|道を|時代"},
    "みる": {"診る": r"患者|診察", "観る": r"映画|芝居|舞台"},
}
for _suffix in ("いた", "いて"):
    _CONTEXT["か" + _suffix] = {word[0] + _suffix: pat for word, pat in _CONTEXT["かく"].items()}
_CONTEXT["ひらいた"] = {"開いた": _CONTEXT["ひらく"]["開く"], "拓いた": _CONTEXT["ひらく"]["拓く"]}
for _ending in ("う", "いたい", "って"):
    _CONTEXT["あ" + _ending] = {
        "会" + _ending: r"(君|あなた|彼女|友達|友人|人|きみ|父|母)に|再び|もう一度",
        "合" + _ending: r"目が|息が|似|色が|気が|答えが|ぴったり",
    }

KANA = re.compile("[ぁ-ゖ]+")
KANJI = re.compile("[一-龯々]")
_STOP = re.compile(
    r"しない|しません|いない|ではない|はず|でしょ|かけの|のよう|まだ|あなた|ここに|ところ|ために|ままで|そうだ|それでも"
)
_PREFIX = re.compile(
    r"[がのをにへでとやはも]|から|まで|同じ|こんな|そんな|あんな|より|この|あの|その|どの|もう|まだ|一緒に|いつか|また|ずっと|いま|きっと|そっと|[あ青赤白黒高広寒暑暗遠近長深強眩]い|あおい|あかい|しろい|ひろい|くろい"
)
_POST = re.compile(
    r"(?:まで|まま|から|でも|だけ|だけど|より|ごと|ずつ|です|だよ|でした|じゃ|なら|のに|こそ|だっ|かな|かも|[かさな](?![ぁ-ゖ])|[がのをにはとへでやもねよだ])"
)


def boundary(line, lo, hi):
    """Avoid matches inside longer kana words and negated predicates."""
    if line[lo:hi] == "いま" and line[hi:].startswith(("さら", "まで", "すぐ", "すこし")):
        return False
    if line[lo:hi] == "おれ" and line[hi:].startswith(("た", "て", "る", "ろ", "な", "ま", "ば")):
        return False
    if line[lo:hi] == "ひ" and line[hi:].startswith("と"):
        return False
    if line[lo:hi] == "ひと" and re.match(
        r"(?:休|打|息|音|目|言|晩|夜|人|口|粒|筋|皿|段|組|仕事|つ|り|こま|すじ|たび|とき)", line[hi:]
    ):
        return False
    if line[lo:hi] in ("ぶん", "ふく", "はり") and _nearby(line, lo, hi, line[lo:hi]):
        return True
    if lo and KANA.fullmatch(line[lo - 1]) and not re.search(f"(?:{_PREFIX.pattern})$", line[:lo]):
        return False
    if hi < len(line) and KANA.fullmatch(line[hi]) and not _POST.match(line[hi:]):
        return False
    return not (
        line[lo:hi] == "はし"
        and line[hi:].startswith(("な", "ま", "た", "て", "よ", "ろ", "れ"))
        and not line[hi:].startswith("まで")
    )


def ranges(line, words):
    for word in words:
        for m in re.finditer(re.escape(word), line):
            yield m.span()


def overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def glossary(data):
    fields(data, "entries preferred protect", "dictionary")
    entries = data.get("entries", {})
    preferred = data.get("preferred", {})
    require(
        isinstance(entries, dict) and isinstance(preferred, dict),
        "entries と preferred は読みをキーにしたオブジェクトです",
    )
    for key, values in entries.items():
        require(KANA.fullmatch(key) and strings(values, key), f"{key}: ひらがなの読みと候補が必要です")
        require(
            all(KANJI.search(s) and not re.search(r"[\s\x00-\x1f]", s) for s in values),
            f"{key}: 空白を除いた漢字表記を指定してください",
        )
    table = {**DEFAULTS, **entries}
    for key, choice in preferred.items():
        require(key in table and text(choice, key) in table[key], f"{key}: preferred は候補から選んでください")
    return table, entries, preferred, strings(data.get("protect", []), "protect")


def item(lo, source, yomi, choices, reason, kind, *, basis="word", priority=1):
    return {
        "start": lo,
        "end": lo + len(source),
        "source": source,
        "reading": yomi,
        "options": list(dict.fromkeys(w for w in choices if w != source))[:5],
        "reason": reason,
        "kind": kind,
        "basis": basis,
        "priority": priority,
    }


def _nearby(line, lo, hi, reading):
    left = re.split(r"[。！？!?、,\n]", line[max(0, lo - 7) : lo])[-1]
    right = re.split(r"[。！？!?、,\n]", line[hi : hi + 8])[0]
    nearby = left + "　" + right
    matches = [w for w, r in _CONTEXT.get(reading, {}).items() if re.search(r, nearby)]
    return matches[0] if len(matches) == 1 else None


def _known(lines, table):
    used = defaultdict(set)
    for line in lines:
        for reading, forms in table.items():
            used[reading].update(w for w in forms if w in line["text"])
    return used


# Only forms with an unambiguous reading. Unfamiliar names belong in the user's glossary.
_MIXED = {
    "気もち": ("きもち", "気持ち"),
    "き持ち": ("きもち", "気持ち"),
    "思いで": ("おもいで", "思い出"),
    "おもい出": ("おもいで", "思い出"),
    "出あう": ("であう", "出会う"),
    "出あい": ("であい", "出会い"),
    "手がみ": ("てがみ", "手紙"),
    "言ば": ("ことば", "言葉"),
    "話しあう": ("はなしあう", "話し合う"),
    "待ちあわせ": ("まちあわせ", "待ち合わせ"),
}


def _simple(line, vocab, used, listed=None):
    table, entries, preferred, _ = vocab
    for alias, (reading, form) in _MIXED.items():
        for lo, hi in ranges(line, [alias]):
            if boundary(line, lo, hi) and (alias != "思いで" or line[hi:].startswith(("を", "の", "が", "に"))):
                yield item(
                    lo,
                    alias,
                    reading,
                    [preferred.get(reading, form)],
                    "ひらがなが混ざる表記の候補",
                    "variant",
                    basis="mixed",
                    priority=5,
                )
    for reading, forms in table.items():
        for source in [reading, *forms]:
            for lo, hi in ranges(line, [source]):
                kana = source == reading
                lead = _nearby(line, lo, hi, reading)
                if lead not in forms:
                    lead = None
                if not kana:
                    if not (lead or reading in preferred or len(used[reading]) > 1):
                        continue
                    if (lo and KANJI.match(line[lo - 1])) or (hi < len(line) and KANJI.match(line[hi])):
                        continue
                elif reading not in entries and (not boundary(line, lo, hi) or len(reading) < 2 and not lead):
                    continue
                style = preferred.get(reading)
                if style or lead:
                    head = style or lead
                    if source != head:
                        why = "作品辞書で優先する表記" if style else "前後の語に合う同音候補"
                        yield item(
                            lo,
                            source,
                            reading,
                            [head, *forms] if kana else [head],
                            why,
                            "kana" if kana else "homophone",
                            basis="preferred" if style else "context",
                            priority=8 if style else 6,
                        )
                    continue
                if kana:
                    existing = [w for w in forms if w in used[reading]]
                    reason = (
                        "作品辞書の読み"
                        if reading in entries
                        else "同じ原稿に漢字表記あり"
                        if existing
                        else "利用者の辞書の表記"
                        if listed and reading in listed
                        else "同じ読みの表記例"
                    )
                    yield item(
                        lo,
                        source,
                        reading,
                        [*existing, *forms],
                        reason,
                        "kana",
                        basis="glossary" if reading in entries else "variant" if existing else "word",
                        priority=7 if reading in entries else 4 if existing else 3,
                    )
                elif reading not in _CONTEXT:
                    yield item(
                        lo,
                        source,
                        reading,
                        sorted(used[reading]),
                        "同じ原稿に別の表記。使い分けも可能",
                        "variant",
                        basis="variant",
                        priority=4,
                    )


def _listed(table, entries, words, lines):
    """利用者の辞書の表記を足す。候補は 5 件までなので、作品辞書の後、既定の例の前に置く。"""
    listed = words.table([x["text"] for x in lines])
    merged = {k: [*table[k], *v] if k in entries else [*v, *table.get(k, [])] for k, v in listed.items()}
    return {**table, **{k: list(dict.fromkeys(v)) for k, v in merged.items()}}, listed


def suggest(lines, dictionary, *, reference=None, extended=False, words=None, limit=12):
    vocab = glossary(dictionary)
    table, entries, _, protect = vocab
    listed = None
    if words is not None:
        table, listed = _listed(table, entries, words, lines)
        vocab = (table, *vocab[1:])
    used = _known(lines, table)
    extra = {}
    if extended or reference:
        from . import readings

        extra = readings.analyze(lines, table, reference, extended, words=words, limit=limit)
    result = []
    for line in lines:
        body = line["text"]
        if re.fullmatch(r"\s*(?:\[.*\]|【.*】)\s*", body):
            continue
        blocked = list(ranges(body, protect))
        options = [*_simple(body, vocab, used, listed), *extra.get(line["id"], ())]
        # Prefer a longer inflected reading over a short prefix that looks like a noun.
        spans = [(p["start"], p["end"]) for p in options if p["basis"] == "extended"]
        options = [
            p
            for p in options
            if p["basis"] not in ("word", "variant")
            or p["kind"] != "kana"
            or not any(a <= p["start"] and b >= p["end"] and b - a > len(p["source"]) for a, b in spans)
        ]
        alternatives = {(p["start"], p["end"]): p for p in options if p["basis"] == "extended"}
        for p in options:
            if p["basis"] != "word":
                continue
            other = alternatives.get((p["start"], p["end"]))
            if other and other["options"] != p["options"]:
                p["options"] = list(dict.fromkeys([*p["options"], *other["options"]]))[:5]
        options.sort(key=lambda r: (-r["priority"], r["start"] - r["end"], r["start"]))
        accepted = []
        for row in options:
            pos = (row["start"], row["end"])
            if not row["options"] or any(overlap(pos, b) for b in blocked):
                continue
            blocked.append(pos)
            del row["priority"]
            accepted.append(row)
        for row in sorted(accepted, key=lambda x: x["start"]):
            result.append({"id": f"c{len(result) + 1:04d}", "line": line["id"], **row})
    return result
