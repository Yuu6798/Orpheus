"""複数の音声を 1 本に混ぜる（`mv fx mix` と fx-timeline/0.3 の mix。実験的）。

    report = render(normalize(raw), resolve, "mix.wav", duration)

順番: トラックごとに 切り出し → 48 kHz → eq → compressor（ここまで ffmpeg）→ reverb → gain_db + keys・pan・fade → duck → 足し算 →
master（eq → compressor → gain_db）→ lufs へ合わせる → 24 bit の WAV か FLAC。音量の折れ線とダッキングは 10 ms ごとの値の間を直線で
つなぐ。同じ入力なら同じ標本になる。モノラルは左右に同じ大きさで置く（ffmpeg の既定の −3 dB はしない）。

lufs は ffmpeg の loudnorm の測定値（EBU R128）で、全体へ同じ倍率を掛けて合わせる（曲の強弱は変えない）。真のピークが上限を超えるときだけ、
4 倍の標本化のリミッターを掛けて測り直す。測った値は report に残す。音の良し悪しは判定しない。
"""
import json
import math
import re
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import media
from ..io import (
    PipelineError,
    atomic_json,
    read_json_file,
    run_captured,
    safe_path,
    sha256,
    spec_error,
    spec_version,
)
from . import timeline

SCHEMA_VERSION = "fx-mix/0.1"
RATE = 48000
HOP = 480                       # 10 ms
BLOCK = HOP * 200               # 2 秒ずつ混ぜる
SILENT_DB = -120.0
REVERB = {"wet": 0.2, "decay_s": 1.4, "predelay_ms": 15.0, "damp_hz": 6000.0, "seed": 0}
DUCK = {"db": -9.0, "threshold_db": -40.0, "attack_s": 0.08, "hold_s": 0.25, "release_s": 0.5}
COMPRESSOR = {"threshold_db": -18.0, "ratio": 3.0, "attack_ms": 10.0, "release_ms": 120.0, "makeup_db": 0.0}
SUFFIXES = {".wav": "pcm_s24le", ".flac": "flac"}


def schema():
    return json.loads(Path(__file__).with_name("fx_mix.schema.json").read_text(encoding="utf-8"))


def _fill(raw, defaults):
    return None if raw is None else {**raw, **{k: type(v)(raw.get(k, v)) for k, v in defaults.items()}}


def _eq(raw):
    return [{"type": e["type"], "hz": float(e["hz"]), "db": float(e.get("db", 0)), "q": float(e.get("q", 0.707))} for e in raw or []]


def normalize(raw):
    """{"tracks": […], "master": {…}} を既定値で埋める（shot のトラックは fx-timeline が path へ直してから渡す）。"""
    tracks: list[dict] = []
    for item in raw["tracks"]:
        keys = [{"t": float(k["t"]), "v": float(k["db"]), "ease": k.get("ease", "linear")} for k in item.get("keys", [])]
        if any(b["t"] <= a["t"] for a, b in zip(keys, keys[1:])):
            raise PipelineError(f"mix: トラック {item['id']!r} の keys の t は厳密な昇順にしてください")
        tracks.append({"id": item["id"], "path": item["path"], "start_s": float(item.get("start_s", 0)), "offset_s": float(item.get("offset_s", 0)),
                       "duration_s": None if item.get("duration_s") is None else float(item["duration_s"]), "loop": bool(item.get("loop", False)),
                       "gain_db": float(item.get("gain_db", 0)), "pan": float(item.get("pan", 0)), "keys": keys,
                       "fade_in_s": float(item.get("fade_in_s", 0)), "fade_out_s": float(item.get("fade_out_s", 0)), "eq": _eq(item.get("eq")),
                       "compressor": _fill(item.get("compressor"), COMPRESSOR), "reverb": _fill(item.get("reverb"), REVERB),
                       "duck": _fill(item.get("duck"), DUCK)})
    names = [t["id"] for t in tracks]
    if len({name.casefold() for name in names}) != len(names):
        raise PipelineError(f"mix: tracks の id が重複しています（大文字と小文字は区別しません）: {sorted(names)}")
    for track in tracks:
        by = track["duck"]["by"] if track["duck"] else []
        if set(by) - set(names) or track["id"] in by:
            raise PipelineError(f"mix: トラック {track['id']!r} の duck.by {by} は、ほかのトラックの id にしてください")
    master = raw.get("master") or {}
    return {"tracks": tracks, "master": {"gain_db": float(master.get("gain_db", 0)), "eq": _eq(master.get("eq")),
                                         "compressor": _fill(master.get("compressor"), COMPRESSOR),
                                         "lufs": None if master.get("lufs") is None else float(master["lufs"]),
                                         "true_peak_db": float(master.get("true_peak_db", -1))}}


def _ffmpeg(args, what):
    result = run_captured([media.ffmpeg(), "-hide_banner", "-nostdin", "-y", *args])
    if result.returncode:
        raise PipelineError(f"mix: {what} に失敗しました: {result.stderr.strip()[-400:]}")
    return result.stderr


def _filters(eq, compressor):
    out = []
    for e in eq:
        width = f"t=q:w={e['q']:.6g}"
        out.append({"highpass": f"highpass=f={e['hz']:.6g}:{width}", "lowpass": f"lowpass=f={e['hz']:.6g}:{width}",
                    "peak": f"equalizer=f={e['hz']:.6g}:{width}:g={e['db']:.6g}",
                    "lowshelf": f"lowshelf=f={e['hz']:.6g}:{width}:g={e['db']:.6g}",
                    "highshelf": f"highshelf=f={e['hz']:.6g}:{width}:g={e['db']:.6g}"}[e["type"]])
    if compressor is not None:
        c = compressor
        out.append(f"acompressor=threshold={10 ** (c['threshold_db'] / 20):.8g}:ratio={c['ratio']:.6g}:attack={c['attack_ms']:.6g}"
                   f":release={c['release_ms']:.6g}:makeup={10 ** (c['makeup_db'] / 20):.8g}:detection=rms")
    return out


def read_wav(path):
    """32 bit float の WAV（この処理の途中のファイル）を (標本数, チャネル) の memmap で開く。"""
    with open(path, "rb") as file:
        file.seek(12)
        channels = 0
        while head := file.read(8):
            name, size = head[:4], struct.unpack("<I", head[4:])[0]
            if name == b"fmt ":
                channels = struct.unpack("<HH", file.read(size)[:4])[1]
            elif name == b"data":
                count = (Path(path).stat().st_size - file.tell()) // (4 * channels)
                if count == 0:
                    return np.zeros((0, channels), np.float32)
                return np.memmap(path, np.float32, "r", file.tell(), (count, channels))
            else:
                file.seek(size + size % 2, 1)
    raise PipelineError(f"mix: 途中の音声を読めません: {Path(path).name}")


@dataclass
class Track:
    spec: dict
    samples: np.ndarray                 # (標本数, 1 か 2)
    begin: int
    stop: int                           # 書き出す範囲での終わり（響きの余りが全体より後ろへ延びたら、全体の終わり）
    level: np.ndarray                   # 10 ms ごとの実効値（下げる前。全体の長さ）
    drop: np.ndarray | None = None      # ダッキングの dB（10 ms ごと）

    @property
    def end(self):
        return self.begin + len(self.samples)


def _decode(track, source, target, total):
    room = total / RATE - track["start_s"] if total is not None else None
    length = min((x for x in (track["duration_s"], room) if x is not None), default=None)
    trim = f"atrim=start={track['offset_s']:.9g}" + (f":duration={length:.9g}" if length is not None else "")
    chain = [trim, "asetpts=PTS-STARTPTS", "aformat=sample_fmts=fltp:channel_layouts=mono|stereo", f"aresample={RATE}",
             *_filters(track["eq"], track["compressor"])]
    _ffmpeg([*(["-stream_loop", "-1"] if track["loop"] else []), "-i", str(source), "-map", "0:a:0", "-af", ",".join(chain),
             "-c:a", "pcm_f32le", "-fflags", "+bitexact", str(target)], f"トラック {track['id']} の読み込み")
    samples = read_wav(target)
    if not len(samples):
        raise PipelineError(f"mix: トラック {track['id']!r} の offset_s が素材の終わりより後です")
    return samples


def impulse(settings):
    """響きの元の応答（標本数, 2）: 指数で減る雑音に低域通過を掛け、左右それぞれのエネルギーを 1 にそろえたもの。"""
    rng = np.random.default_rng(settings["seed"])
    count = max(1, int(settings["decay_s"] * RATE))
    noise = rng.standard_normal((count, 2)) * 10 ** (-3 * np.arange(count) / count)[:, None]
    spectrum = np.fft.rfft(noise, axis=0)
    spectrum /= np.sqrt(1 + (np.fft.rfftfreq(count, 1 / RATE)[:, None] / settings["damp_hz"]) ** 4)
    noise = np.fft.irfft(spectrum, count, axis=0)
    noise /= np.sqrt((noise ** 2).sum(0))
    return np.concatenate([np.zeros((int(settings["predelay_ms"] * RATE / 1000), 2)), noise]).astype(np.float32)


def convolve(samples, response, target):
    """samples（(N, 1 か 2)）と response（(M, 2)）の畳み込みを、区切って計算して target（memmap）へ書く。"""
    size = 1 << max(16, (2 * len(response) - 1).bit_length())
    step, kernel = size - len(response) + 1, np.fft.rfft(response, size, axis=0)
    out = np.lib.format.open_memmap(target, "w+", np.float32, (len(samples) + len(response) - 1, 2))
    for start in range(0, len(samples), step):
        part = samples[start:start + step]
        part = np.broadcast_to(part, (len(part), 2))
        wet = np.fft.irfft(np.fft.rfft(part, size, axis=0) * kernel, size, axis=0)[:len(part) + len(response) - 1]
        out[start:start + len(wet)] += wet.astype(np.float32)
    return out


def _gain(track, first, last):
    """全体の標本 first..last の、左右の倍率 (n, 2)（gain_db・keys・pan・fade。ダッキングは含まない）。"""
    spec, t = track.spec, np.arange(first, last) / RATE
    if spec["keys"]:
        marks = np.arange(first // HOP, last // HOP + 2) * HOP / RATE          # 10 ms ごとに求め、間は直線
        db = np.interp(t, marks, [timeline.interp_scalar(spec["keys"], float(m)) for m in marks]) + spec["gain_db"]
    else:
        db = np.full(len(t), spec["gain_db"])
    gain = np.where(db <= SILENT_DB, 0.0, 10 ** (db / 20))
    if spec["fade_in_s"]:
        gain = gain * np.clip((t - track.begin / RATE) / spec["fade_in_s"], 0, 1)
    if spec["fade_out_s"]:
        gain = gain * np.clip((track.stop / RATE - t) / spec["fade_out_s"], 0, 1)
    return gain[:, None] * np.array([min(1.0, 1 - spec["pan"]), min(1.0, 1 + spec["pan"])])


def _block(track, first, last):
    """全体の標本 first..last の、倍率を掛けた音 (n, 2) か None（鳴っていない）。"""
    a, b = max(first, track.begin), min(last, track.end)
    if a >= b:
        return None
    out = np.zeros((last - first, 2))
    out[a - first:b - first] = track.samples[a - track.begin:b - track.begin] * _gain(track, a, b)
    return out


def _levels(track, total):
    level = np.zeros(-(-total // HOP))
    for first in range(0, total, BLOCK):
        block = _block(track, first, min(first + BLOCK, total))
        if block is not None:
            power = np.add.reduceat((block ** 2).mean(1), np.arange(0, len(block), HOP))
            level[first // HOP:first // HOP + len(power)] = np.sqrt(power / HOP)
    return level


def duck_curve(level, settings):
    """きっかけの大きさ（10 ms ごと）→ 下げる dB（10 ms ごと、0 以下）。threshold を超えた時から attack_s で下がり、
    下回ってから hold_s 待って release_s で戻る（どちらも直線）。"""
    on = level > 10 ** (settings["threshold_db"] / 20)
    hold = int(round(settings["hold_s"] * RATE / HOP))
    down, up = (HOP / RATE / settings[k] for k in ("attack_s", "release_s"))
    out, amount, wait = np.zeros(len(level)), 0.0, 0
    for i, loud in enumerate(on):
        wait = hold if loud else wait - 1
        amount = min(1.0, amount + down) if wait >= 0 and (loud or amount > 0) else max(0.0, amount - up)
        out[i] = amount * settings["db"]
    return out


def measure(path):
    """(integrated LUFS, true peak dBTP, LRA)。無音なら LUFS は -inf。"""
    text = _ffmpeg(["-i", str(path), "-af", "loudnorm=print_format=json", "-f", "null", "-"], "音の大きさの測定")
    found = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", text)
    if found is None:
        raise PipelineError("mix: 音の大きさの測定値を読めません")
    row = json.loads(found[0])
    return tuple(float(row[k]) for k in ("input_i", "input_tp", "input_lra"))


def _write_wav(path, blocks, total):
    """(n, 2) の列を 32 bit float の WAV に書く。"""
    size = total * 8
    with open(path, "wb") as file:
        file.write(b"RIFF" + struct.pack("<I", min(36 + size, 0xFFFFFFFF)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 3, 2, RATE, RATE * 8, 8, 32)
                   + b"data" + struct.pack("<I", min(size, 0xFFFFFFFF)))
        for block in blocks:
            file.write(block.astype("<f4").tobytes())


def _load(tracks, sources, folder, total):
    """トラックを読み（長さを決めるものが先）、(Track の列, 全体の標本数) を返す。"""
    def endless(track):
        return track["loop"] and track["duration_s"] is None
    loaded = []
    for number, track in enumerate(sorted(tracks, key=endless)):       # 途中のファイルの名前は番号（id は Windows の予約名でもよい）
        if total is None and endless(track):
            total = max(t.end for t in loaded)
        begin = int(round(track["start_s"] * RATE))
        if total is not None and begin >= total:
            raise PipelineError(f"mix: トラック {track['id']!r} の start_s {track['start_s']:g} 秒が全体の終わりより後です")
        samples = _decode(track, sources[track["id"]], folder / f"{number}.wav", total)
        if track["reverb"]:
            samples = _wet(samples, track["reverb"], folder / f"{number}_wet.npy")        # 響きの余りの分だけ長くなる
        loaded.append(Track(track, samples, begin, 0, np.zeros(0)))
    total = max(t.end for t in loaded) if total is None else total
    for item in loaded:
        item.stop = min(item.end, total)
    return loaded, total


def _wet(samples, settings, target):
    """元の音 + wet × 響き。"""
    out = convolve(samples, impulse(settings), target)
    for start in range(0, len(out), BLOCK):
        dry = samples[start:start + BLOCK]
        out[start:start + BLOCK] *= np.float32(settings["wet"])
        out[start:start + len(dry)] += dry
    return out


def _duck(loaded, total):
    """ダッキングの曲線を作る。"""
    keys = {name for t in loaded if t.spec["duck"] for name in t.spec["duck"]["by"]}
    for track in loaded:
        if track.spec["id"] in keys:
            track.level = _levels(track, total)
    for track in loaded:
        if track.spec["duck"]:
            power = np.sum([t.level ** 2 for t in loaded if t.spec["id"] in track.spec["duck"]["by"]], axis=0)
            track.drop = duck_curve(np.sqrt(power), track.spec["duck"])


def _bus(loaded, total):
    for first in range(0, total, BLOCK):
        last = min(first + BLOCK, total)
        bus = np.zeros((last - first, 2))
        for track in loaded:
            block = _block(track, first, last)
            if block is None:
                continue
            if track.drop is not None:
                db = np.interp(np.arange(first, last), np.arange(len(track.drop)) * HOP, track.drop)
                block *= 10 ** (db / 20)[:, None]
            bus += block
        yield bus


def digests(mix, resolve):
    """{トラックの id: 素材の sha256}（キャッシュの key 用）。"""
    out = {}
    for track in mix["tracks"]:
        path = resolve(track["path"])
        if not path.is_file():
            raise PipelineError(f"mix: トラック {track['id']!r} の音声が見つかりません: {track['path']}")
        out[track["id"]] = sha256(path)
    return out


def render(mix, resolve, out, duration=None):
    """正規化した mix を out（.wav か .flac）に書き、測った値の記録を返す。"""
    out = Path(out)
    if out.suffix.lower() not in SUFFIXES:
        raise PipelineError("mix の出力は .wav か .flac にしてください")
    tracks = mix["tracks"]
    if duration is None and all(t["loop"] and t["duration_s"] is None for t in tracks):
        raise PipelineError("mix: 全部のトラックが loop のときは duration_s が必要です")
    sources = {t["id"]: resolve(t["path"]) for t in tracks}
    for track in tracks:
        if not sources[track["id"]].is_file():
            raise PipelineError(f"mix: トラック {track['id']!r} の音声が見つかりません: {track['path']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    warnings = []
    with tempfile.TemporaryDirectory(prefix="mix_", dir=out.parent, ignore_cleanup_errors=True) as temp:
        folder = Path(temp)
        loaded, total = _load(tracks, sources, folder, None if duration is None else int(round(duration * RATE)))
        _duck(loaded, total)
        _write_wav(folder / "_bus.wav", _bus(loaded, total), total)
        rows = {t.spec["id"]: {"id": t.spec["id"], "path": t.spec["path"], "sha256": sha256(sources[t.spec["id"]]), "start_s": t.begin / RATE,
                               "end_s": round(t.stop / RATE, 6),
                               **({} if t.drop is None else {"ducked_s": round(float((t.drop < 0).sum()) * HOP / RATE, 3)})} for t in loaded}
        loaded.clear()             # Windows では memmap を開いたまま消せない
        report = _master(folder / "_bus.wav", mix["master"], out, folder, warnings)
    return {"path": str(out), "sha256": sha256(out), "duration_s": total / RATE, "sample_rate": RATE, "channels": 2,
            "tracks": [rows[t["id"]] for t in tracks], **report, "warnings": warnings}


def _master(source, master, out, folder, warnings):
    chain = [*_filters(master["eq"], master["compressor"]), *([f"volume={master['gain_db']:.6g}dB"] if master["gain_db"] else [])]
    if chain:
        shaped = folder / "_shaped.wav"
        _ffmpeg(["-i", str(source), "-af", ",".join(chain), "-c:a", "pcm_f32le", str(shaped)], "マスターの処理")
        source = shaped
    before, target, ceiling, gain = measure(source), master["lufs"], master["true_peak_db"], 0.0
    if target is not None:
        if not math.isfinite(before[0]):
            raise PipelineError("mix: 全体がほぼ無音のため、lufs へ合わせられません")
        gain = target - before[0]
    limited = target is not None and before[1] + gain > ceiling
    suffix = out.suffix.lower()
    codec = ["-c:a", SUFFIXES[suffix], *(["-sample_fmt", "s32", "-bits_per_raw_sample", "24"] if suffix == ".flac" else []),
             "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact"]
    final, after = folder / f"_final{suffix}", before
    for _ in range(4 if limited else 1):
        steps = [f"volume={gain:.6g}dB"] if gain else []
        if limited:            # 4 倍の標本化で掛けて、標本と標本の間の山も止める（0.3 dB は戻すときの行き過ぎの分）
            steps += [f"aresample={RATE * 4}", f"alimiter=limit={10 ** ((ceiling - 0.3) / 20):.8g}:attack=5:release=80:level=false:latency=true",
                      f"aresample={RATE}"]
        _ffmpeg(["-i", str(source), *(["-af", ",".join(steps)] if steps else []), *codec, str(final)], "書き出し")
        after = measure(final)
        if not limited or abs(after[0] - target) <= 0.2:
            break
        gain += target - after[0]
    if target is not None and abs(after[0] - target) > 0.5:
        warnings.append(f"真のピークの上限 {ceiling:g} dBTP のため、{target:g} LUFS に届かず {after[0]:.1f} LUFS です")
    if after[1] > ceiling + 0.05:
        warnings.append(f"真のピークが {after[1]:.2f} dBTP で、true_peak_db {ceiling:g} を超えています"
                        + ("（lufs を書いたときだけ、超えた分を抑えます）" if target is None else ""))
    final.replace(out)

    def clean(row):
        return {k: (round(v, 2) if math.isfinite(v) else None) for k, v in zip(("lufs", "true_peak_db", "lra"), row)}
    return {"gain_db": round(gain, 3), "limited": limited, "before": clean(before), "measured": clean(after)}


def run(path, out, report=None):
    """`mv fx mix`: 設定ファイルを読み、out と記録（既定は out と同じ名前の .json）を書く。"""
    import jsonschema
    path, out = Path(path), Path(out)
    raw = read_json_file(path, f"mix の設定ファイルが見つかりません（{path}）。", f"mix の設定を JSON として読み込めません（{path.name}）")
    spec_version(raw, (SCHEMA_VERSION,), "音のミックス", path=path)
    errors = sorted(jsonschema.Draft202012Validator(schema()).iter_errors(raw), key=lambda e: [str(p) for p in e.absolute_path])
    if errors:
        raise spec_error("音のミックス", "fx mix", errors, path=path)
    if any("shot" in t for t in raw["tracks"]):
        raise PipelineError("mix の tracks の shot は fx-timeline の mix の中だけで使えます。path を指定してください")
    target = Path(report) if report else out.with_suffix(".json")
    if target.resolve() in (path.resolve(), out.resolve()):
        raise PipelineError("記録が設定ファイルか出力と同じ場所になります。--report で別の場所を指定してください")
    mix, base = normalize(raw), path.resolve().parent
    if out.resolve() in {safe_path(base, t["path"]).resolve() for t in mix["tracks"]}:
        raise PipelineError("出力が素材と同じファイルになります。別の名前にしてください")
    result = render(mix, lambda rel: safe_path(base, rel), out, raw.get("duration_s"))
    atomic_json(target, {"schema_version": "fx-mix-record/0.1", "spec": {"file": path.name, "sha256": sha256(path)}, "mix": mix, "file": out.name,
                         **{k: v for k, v in result.items() if k != "path"}})
    return {**result, "report": str(target)}
