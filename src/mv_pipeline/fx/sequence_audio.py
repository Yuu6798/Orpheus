"""タイムラインの時刻から mv audio features を引く。入力とダイジェストは同じバイト列から作る。"""
import hashlib
import json
import math
import re
from dataclasses import dataclass

from ..audio.features import CLIP_MAX, SCHEMA
from ..io import PipelineError, safe_path, sha256

CHANNELS = ("bass", "mid", "high", "rms", "onset")


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class AudioFeatures:
    record: dict
    channels: tuple

    def at(self, t):
        """全体の秒で線形補間する。部分描画の開始秒を再度足さない。"""
        if not _number(t) or t < 0 or t + self.record["offset_s"] > self.record["seconds"] + 1e-6:
            raise PipelineError(f"ctx.audio_at の秒が特徴量の範囲外です: {t!r}")
        # i / fps を秒で往復した位置では、隣のコマを微量に混ぜず配列値そのものを返す。
        f = min((t + self.record["offset_s"]) * self.record["fps"], self.record["frames"] - 1)
        index = round(f)
        if abs(f - index) <= 2 * math.ulp(f):
            return {name: values[index] for name, values in zip(CHANNELS, self.channels)}
        a = int(f)
        return {name: values[a] + (values[a + 1] - values[a]) * (f - a)
                for name, values in zip(CHANNELS, self.channels)}


def audio_at(features, t):
    """Context と View が共通で使う。t はショット内の秒ではなくタイムラインの秒。"""
    if features is None:
        raise PipelineError("ctx.audio_at には timeline の features.path が必要です")
    return features.at(t)


def signals(features, start=0.0):
    """emitter の drive.audio が引く関数（ショットの中の秒 → 音の値の辞書）。start はショットの 0 秒の timeline の秒。範囲の外は端の値。"""
    if features is None:
        return None
    last = features.record["seconds"] - features.record["offset_s"]
    return lambda t: features.at(min(max(start + t, 0.0), last))


def listens(data):
    """ショットの設定 data（fx の Spec の data）の絵が、音の特徴で変わりうるか（emitter があるか）。描き手と、区間の key が共通で使う。"""
    return any(effect["type"] == "emitter" for effect in (data["layers"] or {}).get("effects", []))


def load(binding, base, audio, duration):
    path = safe_path(base, binding["path"])
    try:
        payload = path.read_bytes()
        raw = json.loads(payload)
    except (OSError, ValueError, RecursionError) as error:
        raise PipelineError(f"fx timeline: features を読めません（{path.name}）: {error}") from error
    if (not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA or not isinstance(raw.get("features"), dict)
            or not isinstance(raw.get("source"), dict)):
        raise PipelineError(f"fx timeline: features に mv audio features の {SCHEMA} を指定してください")
    source = raw["source"].get("sha256")
    if not isinstance(source, str) or not re.fullmatch("[0-9a-f]{64}", source):
        raise PipelineError("fx timeline: features の source.sha256 が不正です")
    offset = binding.get("offset_s", audio["offset_s"] if audio else 0.0)
    if not _number(offset) or offset < 0:
        raise PipelineError("fx timeline: features の offset_s は 0 以上の有限の秒です")
    if audio:
        original = safe_path(base, audio["path"])
        if not original.is_file() or sha256(original) != source:
            raise PipelineError("fx timeline: features の元音源の SHA-256 と audio が一致しません")
        if offset != audio["offset_s"]:
            raise PipelineError("fx timeline: features.offset_s と audio.offset_s を揃えてください")
    data = raw["features"]
    fps, n, seconds = data.get("fps"), data.get("frames"), data.get("seconds")
    if (not _number(fps) or fps <= 0 or not _number(seconds) or seconds <= 0
            or type(n) is not int or n < 1 or not isinstance(data.get("bass"), list) or len(data["bass"]) != n):
        raise PipelineError("fx timeline: features の fps・frames・seconds・bass の長さを確認してください")
    # mv audio features は最低 1 コマで、seconds を小数第 6 位まで残す。
    expected = max(1.0, float(seconds) * fps)
    if abs(expected - n) > 0.5 + fps * 1e-6:
        raise PipelineError("fx timeline: features の fps・frames・seconds が合いません")
    if not math.isfinite(duration) or offset + duration > seconds + 1e-6:
        raise PipelineError(f"fx timeline: features の長さ {seconds:g} 秒が必要な {offset + duration:g} 秒に足りません")
    channels = []
    for name in CHANNELS:
        values = data.get(name)
        limit = 1.0 if name == "onset" else CLIP_MAX
        if (not isinstance(values, list) or len(values) != n
                or any(not _number(v) or not 0 <= v <= limit for v in values)):
            raise PipelineError(f"fx timeline: features.{name} は 0〜{limit:g} の数値 {n} 個にしてください")
        channels.append(tuple(map(float, values)))
    record = {"path": binding["path"], "sha256": hashlib.sha256(payload).hexdigest(), "source_sha256": source,
              "fps": fps, "frames": n, "seconds": seconds, "offset_s": offset}
    return AudioFeatures(record, tuple(channels))
