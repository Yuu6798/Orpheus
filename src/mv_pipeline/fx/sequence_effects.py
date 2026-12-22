"""つないだ後の画の全体に掛ける効果（fx-timeline/0.3 の effects）: 残像（echo）→ 放出する粒（emitters）→ 光彩（bloom）。cues・hooks・look の前。

画は表示の値（float32 の 0..255）で受け、線形に戻して掛け、表示の値で返す。どれも timeline の時刻だけで決まるので、どの区間から描いても同じ。
"""
import numpy as np

from . import sequence_audio
from .color import from_srgb_float, to_srgb_float


def prepare(data, size, features):
    """描く前に 1 回だけ作るもの（粒と、drive.audio が引く音）。effects が無ければ None。"""
    settings = data.get("effects")
    if not settings:
        return None
    from . import emitters  # cv2 の要るものは描くときだけ読む（mv fx timeline plan は fx extra なしで動く）
    items = [emitters.Emitter(item, 0, size) for item in settings.get("emitters", [])]
    return {"settings": settings, "emitters": items, "signals": sequence_audio.signals(features)}


def echo_times(data, t):
    """時刻 t の画に、残像として要る前の時刻（区間の key が映るショットを数えるのに使う）。"""
    echo = (data.get("effects") or {}).get("echo")
    return [] if echo is None else [t - n * echo["step_s"] for n in range(1, echo["count"] + 1) if t - n * echo["step_s"] >= 0]


def apply(prepared, joined, image, t, width):
    """image は時刻 t のつないだ画。joined(t) は別の時刻のつないだ画（残像に使う。効果を掛ける前）。"""
    from . import emitters, optics

    def linear(picture):
        return from_srgb_float(picture.astype(np.float32) / np.float32(255))

    settings, out = prepared["settings"], linear(image)
    if "echo" in settings:
        out = optics.echo(lambda before: linear(joined(before)), out, settings["echo"], t)
    for item in prepared["emitters"]:
        out = emitters.draw(out, item, t, prepared["signals"])
    if "bloom" in settings:
        out = optics.bloom(out, settings["bloom"], width)
    return to_srgb_float(out) * np.float32(255)
