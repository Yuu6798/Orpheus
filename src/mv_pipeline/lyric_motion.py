"""文字の歌い出しから、指定した秒での描画順と変形を求める。

文字の中心は右と下が正、角度は反時計回りの度数。座標・大きさ・移動量は
共通の作画座標で扱い、解像度に合わせた拡縮や着色は描画する側に任せる。
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .dance.cues import smoothstep
from .typesetting import graphemes, vertical_letters

UNITS = ("char", "grapheme", "vertical")
SIDE_ADVANCE = .62      # 横倒しの欧文 1 字の送り（字の大きさ比）
MODES = ("float", "rain", "surge", "breath", "impact", "spark", "split", "tune", "echo")

# 縦書きの (右, 下, 回す角度)。字の大きさ比。句読点は 1 マスの右上に置く
_VERTICAL = {"turn": (0, 0, -90), "side": (0, 0, -90), "corner": (.32, -.32, 0), "small": (.08, -.08, 0)}


@dataclass(frozen=True, slots=True)
class Glyph:
    """1 回分の描画。index は空白を除いた文字列での位置（0 始まり）。"""

    index: int
    char: str
    x: float
    y: float
    size: float
    angle: float
    opacity: float
    trail: bool = False


def _number(name, value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError(f"{name} は有限の数値で指定してください")


def _series(name, values, count):
    if not isinstance(values, (list, tuple)) or len(values) != count:
        raise ValueError(f"{name} は空白を除く文字数（{count}）と同じ長さの配列にしてください")
    return tuple(_number(f"{name}[{i}]", v) for i, v in enumerate(values))


class LyricMotion:
    """一つのフレーズの位置と振り付け。

    text の空白を除いた各文字（Unicode コードポイント）に、歌う時刻 glyphs と
    文字の大きさ size を割り当てる。size は共通の数値も指定できる。
    x, y は行の中心。vertical は上から下、angle は横組みの基線と各文字の傾き。
    arc は行の中央から端へ向かう二次曲線の下がり幅。lead は出を早める秒数。
    stop は描画の最終時刻。impact と echo は beat_origin を起点に拍で弾む。
    units は字の分け方。char（既定）は 1 コードポイント、grapheme は結合文字・絵文字のつながりを 1 字に数える。
    vertical は grapheme に加えて 2 桁の数字と !? を 1 字（縦中横）に数え、vertical=True のとき括弧や長音を回し、
    句読点を右上へ寄せ、欧文の語を横に倒す。glyphs・size の数もこの分け方に合わせる。
    """

    def __init__(
        self, text: str, glyphs: Sequence[float], stop: float, x: float, y: float,
        size: float | Sequence[float], *, mode: str = "float", angle: float = 0,
        vertical: bool = False, spacing: float = 1, arc: float = 0, lead: float = 0,
        bpm: float = 120, beat_origin: float = 0, trail: bool = True, units: str = "char",
    ):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text には空白以外の文字が必要です")
        if units not in UNITS:
            raise ValueError(f"units は {', '.join(UNITS)} のいずれかを指定してください")
        letters = vertical_letters(text) if units == "vertical" else []
        self._kinds = tuple(u.kind for u in letters if u.kind != "space")
        self.text: str | tuple[str, ...] = (
            "".join(text.split()) if units == "char" else tuple(u.text for u in letters if u.kind != "space") if units == "vertical"
            else tuple(g for g in graphemes(text) if not g.isspace()))
        n = len(self.text)
        self.glyphs = _series("glyphs", glyphs, n)
        self.stop = _number("stop", stop)
        if self.glyphs[0] < 0 or any(a > b for a, b in zip(self.glyphs, self.glyphs[1:])):
            raise ValueError("glyphs は 0 秒以降の時刻を昇順で指定してください（同時可）")
        if self.stop <= 0 or self.stop < self.glyphs[-1]:
            raise ValueError("stop は正で、最後の歌い出し以降にしてください")
        if mode not in MODES:
            raise ValueError(f"mode は {', '.join(MODES)} のいずれかを指定してください")
        if not isinstance(vertical, bool) or not isinstance(trail, bool):
            raise ValueError("vertical と trail は真偽値で指定してください")
        self.mode, self.vertical, self.trail = mode, vertical, trail
        self.x, self.y = _number("x", x), _number("y", y)
        self.angle, self.arc = _number("angle", angle), _number("arc", arc)
        self.lead = _number("lead", lead)
        if self.lead < 0:
            raise ValueError("lead は 0 以上にしてください")
        self.beat_origin = _number("beat_origin", beat_origin)
        bpm = _number("bpm", bpm)
        if bpm <= 0 or not math.isfinite(60 / bpm):
            raise ValueError("bpm は正のテンポを指定してください")
        self._period = 60 / bpm

        sizes = size if isinstance(size, (list, tuple)) else [size] * n
        self.sizes = _series("size", sizes, n)
        spacing = _number("spacing", spacing)
        if spacing <= 0 or min(self.sizes) <= 0:
            raise ValueError("size と spacing は正の値を指定してください")
        widths = self.sizes
        if vertical and self._kinds:
            widths = tuple(s * (SIDE_ADVANCE if kind == "side" else 1) for s, kind in zip(self.sizes, self._kinds, strict=True))
        self._half = sum(widths) * spacing / 2
        if not math.isfinite(self._half) or self._half == 0:
            raise ValueError("size と spacing による行幅が範囲外です")
        offsets = []
        advance = 0.0
        for width in widths:
            offsets.append((advance + width / 2) * spacing - self._half)
            advance += width
        self._offsets = tuple(offsets)

    def _apply_mode(self, i, x, y, angle, scale, width, offset, age, amount, leave, decay, wave, pulse):
        mode = self.mode
        if mode == "float":
            return x, y + width * .48 * amount + 7 * wave - width * .24 * leave, angle + amount * 7, scale
        if mode == "rain":
            return x, y + width * (-.76 * amount + .28 * leave) + age * 8, angle, scale
        if mode == "surge":
            return (x - width * .98 * amount, y + width * .37 * amount + 10 * wave - leave * width * .27,
                    angle - 17 * amount + 2 * wave, scale + .08 * decay - .05 * leave)
        if mode == "breath":
            return x + amount * width * .1, y - age * 6, angle, 1 - .36 * amount + .03 * math.sin(age * 3)
        if mode == "impact":
            return (x, y + amount * width * .35 - leave * width * .23, angle + amount * 11,
                    1 + .4 * amount + .14 * decay + .012 * pulse)
        if mode == "spark":
            return (x + math.sin(age * 5) * width * .075, y - age * 19, angle + amount * 19,
                    1 - .81 * amount + .05 * math.sin(age * 5))
        if mode == "split":
            return (x + amount * width * (-.68 if i % 2 else .68),
                    y + amount * width * (-.21 if i % 2 else .24) + wave * 5, angle, scale)
        if mode == "tune":
            return (x + .24 * width * amount, y + width * .44 * amount + .0004 * offset ** 2,
                    -offset * .042 + angle + amount * 17, scale)
        if mode == "echo":
            return x, y, angle, 1 + .25 * decay + .04 * pulse - amount * .36
        return x, y, angle, scale

    def sample(self, t: float) -> tuple[Glyph, ...]:
        """秒 t に描く文字。残像があれば該当する本文の直前に入る。"""
        t = _number("t", t)
        if t > self.stop:
            return ()
        theta = math.radians(self.angle)
        beats = (t - self.beat_origin) / self._period
        if not math.isfinite(beats):
            raise ValueError("拍数が範囲外です")
        # 例: 144 BPM の第 7 拍が 6.999999999999999 になるコマを拍頭として扱う。
        phase = 0 if abs(beats - round(beats)) < 1e-12 else beats % 1
        pulse = math.exp(-7 * phase)
        out = []
        for i, char in enumerate(self.text):
            age = t - self.glyphs[i] + self.lead
            enter = smoothstep((age + .145) / .215)
            if enter == 0:  # 以降の文字はまだ出ていない
                break
            remaining = len(self.text) - 1 - i
            # 同時に歌い出す長い行でも、退場の時間差で先頭を消さない。
            stagger = min(.02 * remaining, max(0.0, self.stop - self.glyphs[i] - .136))
            leave = smoothstep((t - self.stop + .136 + stagger) / .17)
            if leave > .998:
                continue
            amount = 1 - enter
            decay = math.exp(-max(0, age) * 7)
            scale = 1 + .106 * decay - amount * .15
            width = self.sizes[i]
            offset = self._offsets[i]
            wave = math.sin(t * 3 + offset * .007)
            x, y, angle = self.x, self.y, self.angle
            if self.vertical:
                x += wave * 5
                y += offset
            else:
                x += offset * math.cos(theta)
                y -= offset * math.sin(theta)
            if self.arc:
                y += self.arc * (offset / self._half) ** 2
            x, y, angle, scale = self._apply_mode(i, x, y, angle, scale, width, offset, age, amount, leave, decay, wave, pulse)
            if self.vertical and self._kinds:
                dx, dy, turn = _VERTICAL.get(self._kinds[i], (0, 0, 0))
                x, y, angle = x + dx * width, y + dy * width, angle + turn
            opacity = smoothstep((age + .135) / .13) * (1 - leave)
            size = width * scale
            if self.trail and self.mode in ("surge", "impact", "echo") and decay > .06:
                out.append(Glyph(i, char, x - 36 * decay, y + 22 * decay,
                                 size * (1.08 + decay * .18), angle, opacity * .5 * decay, True))
            out.append(Glyph(i, char, x, y, size, angle, opacity))
        return tuple(out)
