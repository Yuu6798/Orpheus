"""かな → モーラの表と、読みの推定（漢字は Janome、ハングルは字の分解、英語はつづり）。推定は必ず印を付けて返す。"""
import re
import unicodedata

from .io import PipelineError

_KANA = dict(zip(
    "あいうえおかきくけこがぎぐげごさしすせそざじずぜぞたちつてとだぢづでど"
    "なにぬねのはひふへほばびぶべぼぱぴぷぺぽまみむめもやゆよらりるれろわをんっゔ",
    """a i u e o ka ki ku ke ko ga gi gu ge go sa shi su se so za ji zu ze zo
       ta chi tsu te to da ji zu de do na ni nu ne no ha hi fu he ho ba bi bu be bo
       pa pi pu pe po ma mi mu me mo ya yu yo ra ri ru re ro wa wo n Q vu""".split(),
    strict=True))
# 単独の小書き母音は前の音を伸ばす書き方（ねぇ・かぁ）や叫びの 1 音。ゐ・ゑは今の発音で読む。
_KANA.update(zip("ぁぃぅぇぉゎゐゑ", "a i u e o wa i e".split(), strict=True))
_PAIRS = {base + small: prefix + vowel
          for base, prefix in zip("きぎしじちぢにひびぴみり", "ky gy sh j ch j ny hy by py my ry".split(), strict=True)
          for small, vowel in zip("ゃゅょぇ", "auoe", strict=True)}
_PAIRS.update({base + small: prefix + vowel
               for base, prefix in {"ふ": "f", "ゔ": "v", "つ": "ts", "く": "kw", "ぐ": "gw"}.items()
               for small, vowel in zip("ぁぃぇぉ", "aieo", strict=True)})
_PAIRS.update({"てぃ": "ti", "でぃ": "di", "とぅ": "tu", "どぅ": "du", "てゅ": "tyu", "でゅ": "dyu", "ふゅ": "fyu", "ゔゅ": "vyu",
               "すぃ": "si", "ずぃ": "zi", "いぇ": "ye", "うぁ": "wa", "うぃ": "wi", "うぇ": "we", "うぉ": "wo",
               "くゎ": "kwa", "ぐゎ": "gwa"})
_KANJI = re.compile(r"[々〆\u3400-\u9fff\uf900-\ufaff]+")
_LATIN = re.compile(r"[A-Za-z']+")
# 母音の字母（21 個）の口の形。半母音で始まるものは y・w。広い母音のㅓ・ㅡは近い形の O・U にする。
_MEDIAL = "a e ya ye o e yo ye o wa we we yo u wo we wi yu u wi i".split()
_INITIAL = "k k n t t r m p p s s  ch ch ch k t p h".split(" ")


def hiragana(text):
    text = unicodedata.normalize("NFKC", text)
    return "".join(chr(ord(c) - 96) if "ァ" <= c <= "ヶ" else c
                   for c in text if not c.isspace() and not unicodedata.category(c).startswith("P"))


def kana_sounds(text):
    """かなの読みを音の列にする。かな以外や決められない並びがあれば None。"""
    kana, sounds, i = hiragana(text), [], 0
    while i < len(kana):
        if pair := _PAIRS.get(kana[i:i + 2]):
            sounds.append(pair)
            i += 2
            continue
        if kana[i] == "ー" and sounds and sounds[-1] != "Q":
            sounds.append(sounds[-1][-1])
        elif kana[i] in _KANA:
            sounds.append(_KANA[kana[i]])
        else:
            return None
        i += 1
    return sounds


def hangul_sounds(text):
    """ハングル 1 字を 1 音の近い口の形にする。唇を閉じる終声（ㅁ・ㅂ・ㅍ）だけ閉口 M を足す。"""
    from .lipsync import _SYLLABLES

    sounds = []
    for char in unicodedata.normalize("NFC", hiragana(text)):
        code = ord(char) - 0xAC00
        if not 0 <= code < 11172:
            return None
        initial, medial, final = _INITIAL[code // 588], _MEDIAL[code % 588 // 28], code % 28
        whole, plain = initial + medial, initial + medial[-1]
        sounds.append(whole if whole in _SYLLABLES else plain if plain in _SYLLABLES else medial)
        if final in (16, 17, 18, 26):
            sounds.append("M")
    return sounds or None


def spelled_sounds(text):
    """英語のつづりの母音の並びを 1 音ずつ数え、近い口の形にする。発音辞書は使わないので外れることがある。"""
    if re.search(r"\d", text):
        return None     # 数字の読みは決められない。綴りの所だけの短い読みにしない
    sounds = []
    for word in _LATIN.findall(text.lower()):
        word = word.replace("'", "")
        if len(word) > 2 and re.search(r"[^aeiouy]e$", word) and re.search(r"[aeiouy]", word[:-1]):
            word = word[:-1]
        for match in re.finditer(r"([^aeiouy]*)(y(?=[aeiou])|)([aeiouy]+)", word):
            before, _, vowels = match.groups()
            shape = ("u" if vowels in ("oo", "ou", "ue", "eau", "u") else "i" if vowels in ("ee", "ea", "ie", "y", "ey", "i") else
                     vowels[0])
            sounds.append((before[-1] if before[-1:] in ("m", "b", "p") else "") + shape)
        if word[-1:] in ("m", "b", "p") and sounds:
            sounds.append("M")
    return sounds or None


def _tokenizer():
    from .typesetting import _tokenizer as shared

    found = shared()
    if found is None:
        raise PipelineError("漢字の読みの推定には Janome が要ります。--extra japanese で同期するか、reading を手で入れてください")
    return found


def _split(surface, reading):
    """語の表記の字の位置 → 読みの位置。送りがななど、かなで決まる所だけ。漢字の続きの中は決めない。"""
    parts = [(m.group(), bool(_KANJI.fullmatch(m.group()))) for m in re.finditer(r"[々〆\u3400-\u9fff\uf900-\ufaff]+|[^々〆\u3400-\u9fff\uf900-\ufaff]+", surface)]
    match = re.fullmatch("".join("(.+?)" if kanji else f"({re.escape(hiragana(part))})" for part, kanji in parts), reading)
    places = {0: 0, len(surface): len(reading)}
    if match:
        at = 0
        for n, (part, kanji) in enumerate(parts, 1):
            for k in range(1 if kanji else 0, 1 if kanji else len(part) + 1):
                places[at + k] = match.start(n) + (0 if kanji else len(hiragana(part[:k])))      # 空白・約物・半角の濁点は読みに数えない
            places[at], places[at + len(part)] = match.start(n), match.end(n)
            at += len(part)
        places = {k: v for k, v in places.items() if k in (0, len(surface)) or not _inside_kanji(surface, k)}
    return places


def _inside_kanji(surface, at):
    return bool(_KANJI.fullmatch(surface[at - 1:at + 1]))


def _japanese(texts):
    """行の全体を品詞に分け、語ごとの（読み, 助詞の は・へ か）を返す。語の境が漢字の中なら None。"""
    line = "".join(texts)
    readings, places, at = "", {0: 0}, 0
    broken, particles = [], set()
    for token in _tokenizer().tokenize(line):
        surface, spoken = token.surface, token.phonetic
        size = len(surface)
        # Janome は行の頭と終わりの空白を落とす。位置を数えるだけだと、読みが隣の語へずれる
        found_at = line.index(surface, at)
        for k in range(at, found_at + 1):
            places[k] = len(readings)
        at = found_at
        if spoken == "*":
            plain = hiragana(surface)
            spoken = plain if kana_sounds(surface) is not None else ""
            if plain and not spoken:
                broken.append((at, at + size))
        spoken = hiragana(spoken)
        if surface in ("は", "へ") and token.part_of_speech.startswith("助詞"):
            particles.add(at)
        for k, v in _split(surface, spoken).items():
            places[at + k] = len(readings) + v
        readings, at = readings + spoken, at + size
        places[at] = len(readings)
    for k in range(at, len(line) + 1):
        places[k] = len(readings)
    found, at = [], 0
    for text in texts:
        end = at + len(text)
        lost = any(a < end and at < b for a, b in broken)
        reading = readings[places[at]:places[end]] if at in places and end in places and not lost else None
        head = at + len(text) - len(text.lstrip())
        found.append((reading, len(text.strip()) == 1 and head in particles))
        at = end
    return found


def estimate(lines):
    """読みの無い語へ推定の読みを入れた行の写しと、入れた数を返す。手で書いた読みと mora の行には触らない。"""
    out, count = [], {}
    for row in lines:
        words = row.get("words") if isinstance(row, dict) else None
        if not isinstance(words, list) or "mora" in row or not all(isinstance(w, dict) and isinstance(w.get("text"), str) for w in words):
            out.append(row)
            continue
        words = [dict(w) for w in words]
        texts = [w["text"] for w in words]
        japanese = None
        for i, word in enumerate(words):
            if word.get("reading") is not None:
                continue
            text, sounds, method = word["text"], None, None
            known = kana_sounds(text)
            if _KANJI.search(text) or (known is not None and hiragana(text) in ("は", "へ")):
                japanese = japanese or _japanese(texts)
                reading, particle = japanese[i]
                if reading and (known is None or particle):
                    sounds, method = kana_sounds(reading), "janome"
            elif known is None:
                sounds, method = hangul_sounds(text), "hangul"
                if sounds is None and unicodedata.normalize("NFKC", text).isascii():
                    sounds, method = spelled_sounds(unicodedata.normalize("NFKC", text)), "spelling"
            if sounds:
                word["reading"], word["reading_source"] = sounds, f"estimated:{method}"
                count[method] = count.get(method, 0) + 1
        out.append({**row, "words": words})
    return out, count
