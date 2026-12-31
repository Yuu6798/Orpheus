"""mv song の、選んだときだけ使う字組み（折り返し・縦書き・ルビ）と、語の時刻から決める字ごとの歌い始め。"""

from dataclasses import dataclass

from ..io import PipelineError, read_json
from ..typesetting import break_lines, graphemes, slice_ruby, vertical_letters
from ..validate import require

EM = 192
TRACKING = .055           # 字の間（字の大きさ比）
RUBY = .5
RUBY_LEAD = .62           # ルビの行に取る高さ（字の大きさ比）
LINE = 1.35
SHRINK = .74              # 字の大きさは基準のここまで縮める
BASELINE = .38            # 和文の仮想ボディーの中心から基線まで（字の大きさ比）


@dataclass(frozen=True, slots=True)
class Placed:
    """1 つの字。index は動きと色を合わせる本文の字の番号（ルビは親文字の先頭）。"""

    char: str
    x: float
    y: float
    angle: float = 0
    scale: float = 1
    index: int = 0


def wanted(options):
    return any(options.get(key) for key in ("wrap", "vertical", "ruby"))


def ruby_rules(path):
    """[["親文字", "ルビ"], ["親文字", "ルビ", 行番号], …]。行番号（1 始まり）の無いものは、出てくるすべての行に付ける。"""
    rules = read_json(path)
    require(isinstance(rules, list) and all(
        isinstance(r, list) and len(r) in (2, 3) and all(isinstance(v, str) and v.strip() for v in r[:2])
        and (len(r) == 2 or type(r[2]) is int and r[2] > 0) for r in rules),
        '--ruby の JSON は [["永遠", "とわ"], ["空", "くう", 3], …] の形にしてください（3 番目は行の番号）')
    return rules


def ruby_marks(text, rules, number):
    """長い親文字を先に当て、重なる所には付けない。行番号のある指定を優先する。"""
    marks, seams = [], {0}
    for letter in graphemes(text):
        seams.add(max(seams) + len(letter))
    mine = [rule for rule in rules if len(rule) == 2 or rule[2] == number]
    for base, reading, *_ in sorted(mine, key=lambda rule: (len(rule) == 2, -len(rule[0]))):
        position = 0
        while (at := text.find(base, position)) >= 0:
            position = at + len(base)
            if {at, position} <= seams and all(position <= a or b <= at for a, b, _ in marks):      # 濁点だけを切り離さない
                marks.append((at, position, reading))
    return tuple(sorted(marks))


def unused_rules(texts, rules):
    """どの行にも親文字が無い指定。"""
    return [rule for rule in rules if not any(
        rule[0] in text for number, text in enumerate(texts, 1) if len(rule) == 2 or rule[2] == number)]


def units(text, options):
    """空白を除いた字の並び。LyricMotion の units と同じ分け方。"""
    parts = [u.text for u in vertical_letters(text)] if options.get("vertical") else graphemes(text)
    return [part for part in parts if not part.isspace()]


class _Metrics:
    def __init__(self, font):
        self.font, self.cache, self.ink = font, {}, {}

    def __call__(self, char):
        if char not in self.cache:
            # getbbox の幅は字の送りまで含むので、描いた字のインクで測る（読点や括弧は送りの片側に寄っている）
            mask, (dx, dy) = self.font.getmask2(char, "L", anchor="ls")
            left, top, right, bottom = mask.getbbox() or (0, 0, 0, 0)
            self.cache[char] = self.font.getlength(char) / EM, (dx + (left + right) / 2) / EM, (dy + (top + bottom) / 2) / EM
            self.ink[char] = (right - left) / EM, (bottom - top) / EM
        return self.cache[char]

    def width(self, text):
        return sum(self(c)[0] + TRACKING for c in graphemes(text)) - TRACKING


def _sizes(preferred):
    return [preferred * (1 - (1 - SHRINK) * k / 13) for k in range(14)]


def arrange(line, font, size, anchor, options):
    """(字の大きさ, 置いた字)。収まらなければ PipelineError。"""
    metrics = _Metrics(font)
    width, height = size
    short = min(size)
    preferred = short * (.095 if height > width else .079) * options.get("scale", 1)
    text = line["display"]
    require(len(text) <= 180, f"{line['id']} が長すぎます。歌詞を複数の行に分けてください")
    marks = line.get("ruby", ())
    pitch = LINE + (RUBY_LEAD if marks else 0)
    vertical = options.get("vertical")
    limit = (3 if width >= height else 5) if not vertical else 4
    prefer = options.get("wrap") or "phrase"
    if vertical:
        def measure(part):
            found = vertical_letters(part)
            return sum(_advance(u, metrics) for u in found) - TRACKING
        room, across = height * .76, width * .88
        keep = _runs(text)
    else:
        measure, room, across, keep = metrics.width, width * .84, height * .5, []
    # 文節を保てる大きさがあれば、少し小さくしてもそれを選ぶ
    for strict, pixels in [(strict, p) for strict in ((True, False) if prefer == "phrase" else (False,)) for p in _sizes(preferred)]:
        try:
            rows = break_lines(text, measure, room / pixels, max_lines=limit, prefer=prefer, strict=strict,
                               keep=[(a, b) for a, b, _ in marks] + keep)
        except PipelineError:
            continue
        if len(rows) * pitch * pixels <= across:
            break
    else:
        raise PipelineError(f"{line['id']} が画面に収まりません。歌詞を短い行に分けてください")
    placed, position, index = [], 0, 0
    for number, row in enumerate(rows):
        start = text.index(row, position)
        position = start + len(row)
        own = slice_ruby(marks, start, position)
        put = _column if vertical else _row
        middle = (len(rows) - 1) / 2 - number if vertical else number - (len(rows) - 1) / 2
        made = put(row, own, metrics, pixels, middle * pitch, size, vertical or anchor, len(rows) * pitch, index)
        placed += made
        index = max((p.index for p in made), default=index - 1) + 1
    return pixels, placed


def _runs(text):
    """縦書きの途中で分けない範囲（横倒しの語と縦中横）。"""
    spans = []
    for unit in vertical_letters(text):
        if unit.kind == "side" and spans and spans[-1][1] == unit.start and text[unit.start - 1].isascii() and not text[unit.start - 1].isspace():
            spans[-1] = spans[-1][0], unit.start + len(unit.text)
        elif unit.kind in ("side", "combine"):
            spans.append((unit.start, unit.start + len(unit.text)))
    return spans


def _row(row, marks, metrics, pixels, offset, size, anchor, total, index):
    width, height = size
    half = total * pixels / 2
    middle = min(max(height * {"lower": .79, "center": .5, "upper": .21}[anchor], height * .06 + half), height * .94 - half)
    middle += .31 * pixels if marks else 0
    x = left = (width - metrics.width(row) * pixels) / 2
    y = middle + (offset + .34) * pixels
    out, edges, at = [], {}, 0
    for char in graphemes(row):
        advance, cx, cy = metrics(char)
        edges[at] = x, index
        if not char.isspace():
            out.append(Placed(char, x + cx * pixels, y + cy * pixels, index=index))
            index += 1
        x += (advance + TRACKING) * pixels
        at += len(char)
    edges[at] = x, index
    previous = left - pixels
    for a, b, reading in marks:
        begin, owner = edges[a]
        end = edges[b][0] - TRACKING * pixels
        scale = min(RUBY, (end - begin + .5 * pixels) / pixels / metrics.width(reading))
        require(scale >= RUBY * .55, f"ルビ「{reading}」が親文字「{row[a:b]}」に対して長すぎます。親文字の範囲を広げてください")
        x = (begin + end - metrics.width(reading) * scale * pixels) / 2
        require(x >= previous - .05 * pixels, f"ルビ「{reading}」が隣のルビと重なります。親文字の範囲を分け直してください")
        for char in graphemes(reading):
            advance, cx, cy = metrics(char)
            if not char.isspace():
                out.append(Placed(char, x + cx * scale * pixels, y + (cy * scale - .92) * pixels, scale=scale, index=owner))
            x += (advance + TRACKING) * scale * pixels
        previous = x
    return out


def _advance(unit, metrics):
    if unit.kind == "side":
        return metrics(unit.text)[0] + TRACKING
    return (.5 if unit.kind == "space" and unit.text != "\u3000" else 1) + TRACKING


def _upright(unit, metrics, pixels, x, top, scale=1):
    """縦書きの 1 字。約物は仮想ボディーの中心で回し、句読点は右上へ、欧文は基線をそろえて横に倒す。"""
    advance, cx, cy = metrics(unit.text)
    if unit.kind == "side":
        return x - (cy + BASELINE - .05) * scale * pixels, top + cx * scale * pixels, -90, scale
    fit = min(1, 1 / advance) if unit.kind == "combine" else 1
    dx, dy = (cx - advance / 2) * fit, (cy + BASELINE) * fit
    angle = 0
    if unit.kind == "turn":
        dx, dy, angle = -dy, dx, -90
    elif unit.kind == "corner":
        ink = metrics.ink[unit.text]
        dx, dy = .46 - ink[0] / 2, ink[1] / 2 - .46
    elif unit.kind == "small":
        dx, dy = dx + .1, dy - .1
    return x + dx * scale * pixels, top + (.5 + dy) * scale * pixels, angle, scale * fit


def _column(row, marks, metrics, pixels, offset, size, side, total, index):
    width, height = size
    block = total * pixels
    center = min(max(width * {"right": .8, "center": .5, "left": .2}[side], width * .06 + block / 2), width * .94 - block / 2)
    x = center + offset * pixels - (.31 * pixels if marks else 0)
    letters = vertical_letters(row)
    top = height * .12
    out, spans = [], {}
    for unit in letters:
        step = _advance(unit, metrics) * pixels
        for k in range(len(unit.text)):
            spans[unit.start + k] = top, top + step - TRACKING * pixels, index
        if unit.kind != "space":
            px, py, angle, scale = _upright(unit, metrics, pixels, x, top)
            out.append(Placed(unit.text, px, py, angle, scale, index))
            index += 1
        top += step
    for a, b, reading in marks:
        begin, end, owner = spans[a][0], spans[b - 1][1], spans[a][2]
        small = vertical_letters(reading)
        length = sum(_advance(u, metrics) for u in small) - TRACKING
        scale = min(RUBY, (end - begin + .5 * pixels) / pixels / length)
        require(scale >= RUBY * .55, f"ルビ「{reading}」が親文字「{row[a:b]}」に対して長すぎます。親文字の範囲を広げてください")
        y = (begin + end - length * scale * pixels) / 2
        for unit in small:
            if unit.kind != "space":
                px, py, angle, fit = _upright(unit, metrics, pixels, x + .8 * pixels, y, scale)
                out.append(Placed(unit.text, px, py, angle, fit, owner))
            y += _advance(unit, metrics) * scale * pixels
    return out


def letter_spans(text, words, start, end, options):
    """字ごとの (歌い始め, 歌い終わり)。語の区間は測った値、語の中は字数の等分（推定）。"""
    letters = units(text, options)
    require("".join("".join(w["text"].split()) for w in words) == "".join(text.split()), f"語をつなげた文字列が歌詞と違います: {text}")
    bounds, count = [], 0
    for number, word in enumerate(words):
        size = len("".join(word["text"].split()))
        begin = word["start_s"] if word.get("start_s") is not None else (bounds[-1][3] if bounds else start)
        later = next((w["start_s"] for w in words[number + 1:] if w.get("start_s") is not None), end)
        stop = word["end_s"] if word.get("end_s") is not None else later
        if size:
            bounds.append((count, count + size, begin, max(begin, stop)))
        count += size
    out, position = [], 0
    for letter in letters:
        first, last = position, position + len(letter)
        position = last
        a = next(b for b in bounds if first < b[1])
        z = next(b for b in bounds if last <= b[1])
        out.append((a[2] + (a[3] - a[2]) * (first - a[0]) / (a[1] - a[0]), z[2] + (z[3] - z[2]) * (last - z[0]) / (z[1] - z[0])))
    return out
