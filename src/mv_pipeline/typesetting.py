"""歌詞の組み方の部品。描画はしない（寸法は measure で受け取る）。

- 字のまとまり（結合文字・絵文字の ZWJ 連結・国旗・字形選択子を 1 つに数える）
- 行頭・行末・分離の禁則（JIS X 4051 の文字クラスのうち、行の分割に効くもの）と、文節寄りの改行
- ルビの記法（｜親文字《ルビ》）
- 縦書きの向き（立てる・回す・縦中横・横倒し）
- 描けない文字体系を、崩れた字を出す前に断る

文節の区切りは Janome（任意の japanese extra）があればその品詞から、無ければ字種の変わり目から推す。どちらも推定。
"""
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from .io import PipelineError

# 行の頭に置かない: 終わり括弧・行頭禁則和字・ハイフン・区切り約物・中点・句読点・後置省略記号
NO_START = frozenset(
    "’”）〕］｝〉》」』】｠〙〗»〟)]}"
    "ゝゞヽヾ々〻ーぁぃぅぇぉっゃゅょゎゕゖァィゥェォッャュョヮヵヶㇰㇱㇲㇳㇴㇵㇶㇷㇸㇹㇺㇻㇼㇽㇾㇿ"
    "‐゠–〜～-？！‼⁇⁈⁉?!・：；:;。．.、，,｡､"
)
# 行の終わりに置かない: 始め括弧
NO_END = frozenset("‘“（〔［｛〈《「『【｟〘〖«〝([{")
_INSEPARABLE = ("—―─", "…‥", "〳〴〵")      # 同じ組の字が続くときは間で分けない
_PREFIX = frozenset("￥¥$＄£€#＃№")           # 数字の前に付く記号
_SUFFIX = frozenset("°′″℃￠¢%％‰")           # 数字の後に付く記号

_ZWJ = "\u200d"
_COMPLEX = (  # 1 字ずつ並べても、組版エンジンなしの描画でも形にならない文字体系
    (0x0900, 0x0DFF, "インド系文字"), (0x0E00, 0x0EFF, "タイ文字・ラオ文字"), (0x0F00, 0x0FFF, "チベット文字"),
    (0x1000, 0x109F, "ビルマ文字"), (0x1780, 0x17FF, "クメール文字"), (0x1800, 0x18AF, "モンゴル文字"),
)


def graphemes(text):
    """見た目の 1 字ごとに分ける。ASCII と普通の日本語では 1 字 = 1 コードポイントで、list(text) と同じ。"""
    out = []
    for char in text:
        code = ord(char)
        joined = bool(out) and (
            unicodedata.category(char) in ("Mn", "Me", "Mc") or char == _ZWJ or out[-1].endswith(_ZWJ)
            or 0x1F3FB <= code <= 0x1F3FF or char in "ﾞﾟ" or 0xE0020 <= code <= 0xE007F
            or (0x1F1E6 <= code <= 0x1F1FF and len(out[-1]) == 1 and 0x1F1E6 <= ord(out[-1]) <= 0x1F1FF)
            or (0x1160 <= code <= 0x11FF and 0x1100 <= ord(out[-1][-1]) <= 0x11FF)
        )
        if joined and not out[-1].isspace():
            out[-1] += char
        else:
            out.append(char)
    return out


def script_problem(text):
    """組版エンジン（raqm）が要る文字体系の名前。無ければ None。"""
    for char in text:
        if unicodedata.bidirectional(char) in ("R", "AL", "RLE", "RLO", "RLI"):
            return "右から左に書く文字（アラビア文字・ヘブライ文字など）"
        code = ord(char)
        for low, high, name in _COMPLEX:
            if low <= code <= high:
                return name
        if char == _ZWJ:
            return "ZWJ でつないだ絵文字"
    return None


@lru_cache(maxsize=1)
def has_shaping():
    from PIL import features
    return bool(features.check("raqm"))


def require_script(text, where, *, whole_line=False):
    """崩れた字を黙って描かない。行を 1 回で描く道具（whole_line）は、Pillow に raqm があれば描ける。"""
    problem = script_problem(text)
    if problem and not (whole_line and has_shaping()):
        how = "この環境の Pillow には組版エンジン（raqm）がなく、" if whole_line else "字を 1 つずつ置く描き方なので、"
        raise PipelineError(f"{where}: {problem}は描けません。{how}字の並びとつながりが崩れます。"
                            "外部で描いた透過 PNG を mv overlay で重ねてください")


# ---- 改行 -----------------------------------------------------------------------------------

def _word(char):
    return char.isalnum() and (char.isascii() or "LATIN" in unicodedata.name(char, "") or "CYRILLIC" in unicodedata.name(char, "")
                               or "GREEK" in unicodedata.name(char, ""))


def may_break(left, right):
    """字のまとまり left と right の間で行を分けてよいか（禁則）。空白の前後は分けてよい。"""
    a, b = left[-1], right[0]
    if a.isspace() or b.isspace():
        return True
    if b in NO_START or a in NO_END:
        return False
    if any(a in group and b in group for group in _INSEPARABLE):
        return False
    if (a in _PREFIX and b.isdigit()) or (a.isdigit() and b in _SUFFIX):
        return False
    if (_word(a) or a in "'’") and (_word(b) or b in "'’"):
        return False
    return not (a == "." and b.isdigit())


def _kind(char):
    if "\u3040" <= char <= "\u309f":
        return "hiragana"
    if "\u30a0" <= char <= "\u30ff":
        return "katakana"
    return "han" if unicodedata.name(char, "").startswith("CJK") or char in "々〆" else "other"


@lru_cache(maxsize=1)
def _tokenizer():
    try:
        from janome.tokenizer import Tokenizer
    except ImportError:
        return None
    return Tokenizer()


def phrases(text):
    """(文節の並び, 推した方法)。つなぐと text に戻る。方法は janome（品詞）か script（字種の変わり目）。"""
    tokenizer = _tokenizer()
    out = []
    if tokenizer is None:
        for index, char in enumerate(text):
            before = text[index - 1] if index else ""
            fresh = not before or (before.isspace() and not char.isspace()) or (
                may_break(before, char) and _kind(before) != _kind(char) and _kind(before) in ("hiragana", "other")
                and _kind(char) != "hiragana")
            if fresh:
                out.append(char)
            else:
                out[-1] += char
        return out, "script"
    joins, position = True, 0
    for token in tokenizer.tokenize(text):
        start = text.index(token.surface, position)  # Janome は空白を落とすことがある
        gap, position = text[position:start], start + len(token.surface)
        if gap:
            out = [*out[:-1], out[-1] + gap] if out else [gap]
            joins = False
        kind = token.part_of_speech.split(",")
        opening = kind[0] == "記号" and token.surface[0] in NO_END
        attached = (kind[0] in ("助詞", "助動詞") or (kind[0] == "記号" and not opening)
                    or (kind[0] in ("名詞", "動詞", "形容詞") and kind[1] in ("接尾", "非自立"))
                    or (kind[0] == "動詞" and token.base_form in ("する", "できる") and joins == "verbal"))
        if out and joins and (attached or joins == "always"):
            out[-1] += token.surface
        elif out and out[-1].isspace():
            out[-1] += token.surface
        else:
            out.append(token.surface)
        # 接頭詞と始め括弧は次の語に付ける。サ変名詞は「する」だけを引き受ける。
        joins = ("always" if kind[0] == "接頭詞" or opening else "verbal" if kind[1] == "サ変接続" else True)
        if token.surface.isspace():
            joins = False
    if position < len(text):
        out = [*out[:-1], out[-1] + text[position:]] if out else [text]
    return out, "janome"


def break_lines(text, measure, width, *, max_lines=None, prefer="phrase", keep=(), strict=False):
    """禁則を守って width に収まる行に分ける。幅を縮めたり字を捨てたりしない。収まらなければ PipelineError。

    prefer: phrase は文節の途中をなるべく避け（1 行増えてもよい）、char は行の長さだけを揃える。
    strict は文節の途中で分けない（収まらなければ止める）。
    keep は分けてはいけない範囲 [(先頭, 終わり)]（ルビの親文字など。text の位置）。
    """
    if prefer not in ("phrase", "char"):
        raise PipelineError("改行の方法は phrase か char を指定してください")
    lead, text = len(text) - len(text.lstrip()), text.strip()
    keep = [(a - lead, b - lead) for a, b in keep]
    if not text or measure(text) <= width:
        return [text] if text else []
    units = graphemes(text)
    at = [0]
    for unit in units:
        at.append(at[-1] + len(unit))
    seams = set()
    if prefer == "phrase":
        position = 0
        for phrase in phrases(text)[0]:
            position += len(phrase)
            seams.add(position)
    count = len(units)
    allowed = {0, count} | {i for i in range(1, count) if may_break(units[i - 1], units[i])
                            and not any(a < at[i] < b for a, b in keep)
                            and (not strict or at[i] in seams or units[i].isspace() or units[i - 1].isspace())}
    # (位置, 行数) → (費用, 前の行数, 前の位置)。上限があるときだけ行数を分け、安い途中経路が行数を使い切らないようにする
    best = {(0, 0): (0.0, 0, 0)}
    at_line = {0: [0]}
    order = sorted(allowed)
    for index, end in enumerate(order[1:], 1):
        options = {}
        for start in reversed(order[:index]):
            line = text[at[start]:at[end]].strip()
            if not line:
                continue
            size = measure(line)
            if size > width:
                break
            slack = 1 - size / width
            penalty = 1.0 + slack * slack
            if end != count and at[end] not in seams and not units[end - 1].isspace() and not units[end].isspace():
                penalty += 1.5 if prefer == "phrase" else 0
            for used in at_line.get(start, ()):
                lines = used + 1
                if max_lines is None or lines <= max_lines:
                    options.setdefault(lines, []).append((best[start, used][0] + penalty, used, start))
        found = {lines: min(ways) for lines, ways in options.items()}
        if max_lines is None and found:
            lines = min(found, key=lambda n: (found[n][0], n))
            found = {lines: found[lines]}
        at_line[end] = list(found)
        best.update({(end, lines): way for lines, way in found.items()})
    if not at_line.get(count):
        limit = f"{max_lines} 行以内で" if max_lines is not None else ""
        raise PipelineError(f"「{text}」を禁則を守って{limit}画面の幅に分けられません。改行を入れるか、字を小さくしてください")
    out, end = [], count
    lines = min(at_line[count], key=lambda n: (best[count, n][0], n))
    while end:
        _, before, start = best[end, lines]
        out.append(text[at[start]:at[end]].strip())
        end, lines = start, before
    return out[::-1]


# ---- ルビ -----------------------------------------------------------------------------------

_RUBY = re.compile(r"[｜|]([^｜|《》\n]+)《([^《》\n]+)》|([一-鿿㐀-䶿々〆ヶ]+)《([^《》\n]+)》")


def parse_ruby(text):
    """青空文庫と同じ記法を外し、(本文, ((先頭, 終わり, ルビ), …)) を返す。｜ の無い《》は直前の漢字の並びに付ける。"""
    out, marks, position, length = [], [], 0, 0
    for found in _RUBY.finditer(text):
        plain = text[position:found.start()]
        base, reading = (found[1], found[2]) if found[1] else (found[3], found[4])
        out += [plain, base]
        length += len(plain)
        marks.append((length, length + len(base), reading))
        length += len(base)
        position = found.end()
    result = "".join(out) + text[position:]
    if "《" in result or "》" in result:
        raise PipelineError(f"ルビの記法を確認してください（｜親文字《ルビ》）: {text}")
    return result, tuple(marks)


def find_ruby(text, pairs):
    """[["親文字", "ルビ"], …] を、本文に前から順に当てる。"""
    marks, position = [], 0
    for pair in pairs:
        if not (isinstance(pair, (list, tuple)) and len(pair) == 2 and all(isinstance(v, str) and v for v in pair)):
            raise PipelineError('ルビは [["親文字", "ルビ"], …] の形にしてください')
        start = text.find(pair[0], position)
        if start < 0:
            raise PipelineError(f"ルビの親文字「{pair[0]}」が本文の順に見つかりません: {text}")
        position = start + len(pair[0])
        marks.append((start, position, pair[1]))
    return tuple(marks)


def slice_ruby(marks, start, end):
    """本文の一部 [start, end) に掛かるルビを、その一部の位置に直す。"""
    return tuple((a - start, b - start, reading) for a, b, reading in marks if start <= a and b <= end)


# ---- 縦書き ----------------------------------------------------------------------------------

_TURN = frozenset("ー―—–‐-…‥〜～「」『』（）()【】［］[]｛｝{}〈〉《》〔〕〖〗〘〙｟｠«»“”‘’〝〟：；:;＝=｜|→←↑↓＜＞<>−")
_CORNER = frozenset("、。，．,.｡､")
_SMALL = frozenset("ぁぃぅぇぉっゃゅょゎゕゖァィゥェォッャュョヮヵヶ")


@dataclass(frozen=True, slots=True)
class VerticalUnit:
    """縦書きの 1 単位。kind は upright・turn（90 度回す約物）・corner（右上へ寄せる句読点）・small・combine（縦中横）・side（横倒し）・space。"""

    text: str
    kind: str
    start: int


def vertical_units(text, *, combine=2):
    """本文を縦書きの単位に分ける。combine は縦中横にまとめる半角の数字・！？の最大の字数（1 なら使わない）。"""
    units, index = [], 0
    while index < len(text):
        found = re.compile(r"[0-9]+|[!?！？]{2,3}|[A-Za-zÀ-ɏ0-9][A-Za-zÀ-ɏ0-9'’.&+-]*").match(text, index)
        if found and len(found[0]) > 1:
            run = found[0]
            number = run.isdigit() or not any(c.isalnum() for c in run)
            if len(run) <= combine and number:
                units.append(VerticalUnit(run, "combine", index))
                index += len(run)
                continue
            if run.isascii() and any(c.isalnum() for c in run) or any("À" <= c for c in run if c.isalpha()):
                units.append(VerticalUnit(run, "side", index))
                index += len(run)
                continue
        unit = graphemes(text[index:index + 16])[0]
        char = unit[0]
        kind = ("space" if char.isspace() else "corner" if char in _CORNER else "small" if char in _SMALL
                else "turn" if char in _TURN else "upright")
        units.append(VerticalUnit(unit, kind, index))
        index += len(unit)
    return units


def vertical_letters(text, *, combine=2):
    """vertical_units と同じ。ただし横倒しの語も 1 字ずつに分ける（1 字ごとに動かす描き方のため）。"""
    out = []
    for unit in vertical_units(text, combine=combine):
        if unit.kind != "side":
            out.append(unit)
            continue
        start = unit.start
        for letter in graphemes(unit.text):
            out.append(VerticalUnit(letter, "side", start))
            start += len(letter)
    return out
