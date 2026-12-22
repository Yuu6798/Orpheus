"""歌唱のモーラ時刻から、五母音と閉口の重みを任意の秒で引く。時刻は音声から推定せず、台本から受け取る。"""
import math
from bisect import bisect_left

from .dance.cues import smoothstep

# 1 モーラを小文字で書く。撥音は n、促音は Q。長音には伸ばす母音を使う。大文字 A I U E O M は、日本語以外の音のための口の形そのもの。
_SYLLABLES = frozenset("""
    a i u e o   ka ki ku ke ko   ga gi gu ge go   sa shi si su se so   za ji zi zu ze zo
    ta chi ti tsu tu te to   da di du de do   na ni nu ne no   ha hi fu hu he ho
    ba bi bu be bo   pa pi pu pe po   ma mi mu me mo   ya yu ye yo   ra ri ru re ro
    wa wi we wo   n Q
    kya kyu kye kyo   gya gyu gye gyo   sha shu she sho   sya syu sye syo
    ja ju je jo   jya jyu jye jyo   zya zyu zye zyo   cha chu che cho   tya tyu tye tyo
    dya dyu dye dyo   nya nyu nye nyo   hya hyu hye hyo   bya byu bye byo   pya pyu pye pyo
    mya myu mye myo   rya ryu rye ryo   fa fi fe fo fyu   va vi vu ve vo vyu
    tsa tsi tse tso   kwa kwi kwe kwo   gwa gwi gwe gwo
    A I U E O M
""".split())


def _number(value, name):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            value = float(value)
        except OverflowError as exc:
            raise ValueError(f"{name} が大きすぎます") from exc
        if math.isfinite(value) and value >= 0:
            if not math.isfinite(value * 29):
                raise ValueError(f"{name} が大きすぎます")
            return value
    raise ValueError(f"{name} には 0 以上の有限な数値を指定してください")


class LipSync:
    """mora は [ローマ字, 開始秒, 終了秒] の時刻順の配列。行をまたぐ音は一続きで渡す。"""

    def __init__(self, mora):
        if not isinstance(mora, (list, tuple)):
            raise ValueError("mora は [ローマ字, 開始秒, 終了秒] の配列です")
        self._notes = []
        self._ends = []
        for i, row in enumerate(mora):
            if not isinstance(row, (list, tuple)) or len(row) != 3:
                raise ValueError(f"mora[{i}] は [ローマ字, 開始秒, 終了秒] です")
            syllable, start, end = row
            if not isinstance(syllable, str) or syllable not in _SYLLABLES:
                raise ValueError(f"mora[{i}] の音に対応していません: {syllable!r}")
            start = _number(start, f"mora[{i}] の開始秒")
            end = _number(end, f"mora[{i}] の終了秒")
            if start >= end:
                raise ValueError(f"mora[{i}] の終了秒は開始秒より後にしてください")
            if i and start < self._ends[-1]:
                raise ValueError(f"mora[{i}] の開始秒が前の音の終了秒より早くなっています")
            self._notes.append((syllable, start, end))
            self._ends.append(end)

    def weights(self, t, *, strength=1.0) -> dict[str, float]:
        """映像の t 秒での A/I/U/E/O/M の重み。無音では全て 0。合計が 1 を超えたら描画側で正規化する。

        strength は 0〜1。弱唱でも m/b/p の直前に唇を閉じる動作は保つ。
        """
        t = _number(t, "t")
        strength = _number(strength, "strength")
        if strength > 1:
            raise ValueError("strength は 0〜1 で指定してください")
        weights = dict.fromkeys("AIUEOM", 0.0)
        # 口を音声より 30 ms 先行させる。前後 130 ms 以内の発音だけが寄与する。
        x = t + 0.030
        for i in range(bisect_left(self._ends, t - 0.130), len(self._notes)):
            syllable, start, end = self._notes[i]
            if start > t + 0.130:
                break
            gap = math.inf
            before_closure = False
            if i + 1 < len(self._notes):
                following, onset, _ = self._notes[i + 1]
                gap = onset - end
                before_closure = gap < 0.050 and following[0] in "mbpM"

            # 次の両唇音の前で母音を早く切り、息継ぎに入るときは緩やかに戻す。
            elapsed = x - start
            attack = smoothstep((elapsed + 0.047) / 0.092)
            if before_closure:
                release = 1 - smoothstep((x - end + 0.110) / 0.083)
            else:
                release = 1 - smoothstep((x - end + 0.041) / (0.136 if gap > 0.080 else 0.094))
            if syllable[0] in "mbp":
                opening = smoothstep((elapsed - 0.009) / 0.073)
                weights["M"] += smoothstep((elapsed + 0.074) / 0.060) * (1 - opening)
                attack *= opening
            elif len(syllable) > 1 and elapsed < 1.0:
                # 1 秒後には丸めで 0 になる。極端な長音で指数の計算をあふれさせない。
                dip = 0.38 if syllable[0] in "kstch" else 0.19
                attack *= 1 - dip * math.exp(-((elapsed - 0.002) / 0.032) ** 2)

            duration = end - start
            progress = min(1.0, max(0.0, elapsed / duration))
            energy = (0.9 + 0.1 * math.sin(math.pi * progress)) * (0.976 + 0.024 * math.sin(t * 29))
            if duration > 0.55:
                energy *= 0.85 + 0.15 * math.sin((progress ** 0.67) * math.pi)
            energy *= strength
            shape = "M" if syllable in ("n", "Q") else syllable[-1].upper()
            weights[shape] += attack * release * energy
        return weights
