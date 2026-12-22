"""Thin wrapper around an already-installed Demucs CLI; no model reimplementation.

既定は以前と同じく 2 ステムのボーカルだけを --output に書く。--stems-dir で伴奏や 4・6 ステムも残し、--report で
元の音源に対する遅れ（相互相関による計測）を記録する。遅れだけを測るなら --measure-only 分離後.wav。
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

STEMS = {2: ("vocals", "no_vocals"), 4: ("vocals", "drums", "bass", "other"),
         6: ("vocals", "drums", "bass", "other", "guitar", "piano")}
MODELS = {2: "htdemucs", 4: "htdemucs", 6: "htdemucs_6s"}
WINDOW_S = 20.0     # 1 か所で比べる長さ
MAX_LAG_S = 2.0


def _mono(path, start_s, seconds):
    import numpy as np

    with wave.open(str(path), "rb") as src:
        rate, channels, width = src.getframerate(), src.getnchannels(), src.getsampwidth()
        if width not in (2, 3, 4):
            raise ValueError(f"{Path(path).name}: 16・24・32 bit の整数 PCM WAV だけを測れます")
        first = min(src.getnframes(), max(0, round(start_s * rate)))
        src.setpos(first)
        raw = src.readframes(round(seconds * rate))
    if width == 3:
        octets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        data = (octets[:, 0] | octets[:, 1] << 8 | (octets[:, 2] ^ 0x80) - 0x80 << 16).astype(float)
    else:
        data = np.frombuffer(raw, dtype=f"<i{width}").astype(float)
    return data.reshape(-1, channels).mean(axis=1) / (1 << (8 * width - 1)), rate


def _lag(reference, other, rate, limit_s):
    """other が reference より何サンプル遅いか（小数）と、正規化した相関。"""
    import numpy as np

    count = min(len(reference), len(other))
    a, b = reference[:count] - reference[:count].mean(), other[:count] - other[:count].mean()
    power = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    limit = min(count - 1, round(limit_s * rate))
    if count < rate or power < 1e-6 or limit < 1:
        return None
    size = 1 << (2 * count - 1).bit_length()
    cross = np.fft.irfft(np.conj(np.fft.rfft(a, size)) * np.fft.rfft(b, size), size)
    window = np.concatenate([cross[-limit:], cross[:limit + 1]])
    peak = int(np.argmax(window))
    shift = 0.0
    if 0 < peak < len(window) - 1:
        left, middle, right = window[peak - 1:peak + 2]
        bend = left - 2 * middle + right
        shift = 0.0 if bend == 0 else float(0.5 * (left - right) / bend)
    return peak - limit + shift, float(window[peak] / power)


def measure_offset(reference, other, *, max_lag_s=MAX_LAG_S, windows=5):
    """分離後の音が元の音源より遅れている秒を、曲の数か所で測る。

    offset_s は run-adapter の設定にそのまま書ける値（音源の秒 = 分離後の秒 + offset_s。遅れの符号を反対にしたもの）。
    ボーカルが鳴らない場所は相関が低いので重みが小さい。場所ごとの値が 2 ms より散らばるか、相関が 0.2 未満なら
    reliable を false にする（速さのずれ・別の音源の可能性）。
    """
    with wave.open(str(reference), "rb") as src:
        duration = src.getnframes() / src.getframerate()
    with wave.open(str(other), "rb") as src:
        other_s = src.getnframes() / src.getframerate()
    span = min(WINDOW_S, duration, other_s)
    room = max(0.0, min(duration, other_s) - span)
    starts = sorted({round(room * k / max(1, windows - 1), 6) for k in range(windows)})
    found = []
    for start in starts:
        a, rate = _mono(reference, start, span)
        b, other_rate = _mono(other, start, span)
        if rate != other_rate:
            raise ValueError(f"サンプルレートが違います（{rate} / {other_rate}）。そろえてから測ってください")
        result = _lag(a, b, rate, max_lag_s)
        if result:
            found.append({"at_s": start, "delay_s": round(result[0] / rate, 7), "correlation": round(result[1], 4)})
    record = {"method": "normalized cross-correlation", "windows": found, "reference_s": duration, "stem_s": other_s,
              "max_lag_s": max_lag_s}
    if not found:
        return {**record, "offset_s": None, "reliable": False}
    good = [w for w in found if w["correlation"] >= 0.2]
    best = max(good or found, key=lambda w: w["correlation"])
    spread = max(abs(w["delay_s"] - best["delay_s"]) for w in good) if good else None
    return {**record, "offset_s": round(-best["delay_s"], 7) + 0.0, "spread_s": spread,
            "reliable": spread is not None and spread <= 0.002}


def _demucs(args, folder):
    argv = [sys.executable, '-m', 'demucs']
    if args.stems == 2:
        argv.append('--two-stems=vocals')
    argv += ['-n', args.model, '-d', args.device, '-o', folder, args.audio]
    subprocess.run(argv, check=True, shell=False)
    made = Path(folder) / args.model / Path(args.audio).stem
    missing = [name for name in STEMS[args.stems] if not (made / f"{name}.wav").is_file()]
    if missing:
        raise SystemExit(f"demucs_separate: モデル {args.model} の出力に {', '.join(missing)} がありません（--stems と --model の組を確認）")
    return made


def _measured(reference, other):
    try:
        return measure_offset(reference, other)
    except (wave.Error, ValueError, EOFError) as error:
        return {"offset_s": None, "reliable": False, "reason": f"測れません（PCM WAV どうしで測ります）: {error}"}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--audio', required=True)
    p.add_argument('--output', help="ボーカルの WAV")
    p.add_argument('--model', help="既定は htdemucs（6 ステムでは htdemucs_6s）")
    p.add_argument('--device', default='cpu')
    p.add_argument('--stems', type=int, choices=sorted(STEMS), default=2, help="分ける数（既定 2 = ボーカルと伴奏）")
    p.add_argument('--stems-dir', type=Path, help="すべてのステムを <名前>.wav で残す新しいフォルダー（2 ステムの no_vocals が伴奏）")
    p.add_argument('--report', type=Path, help="ステムの一覧と、元の音源に対する遅れの計測を JSON で書く")
    p.add_argument('--measure-only', type=Path, metavar="STEM_WAV", help="分離せず、この WAV の --audio に対する遅れだけを測って表示")
    args = p.parse_args(argv)
    if args.measure_only:
        print(json.dumps(_measured(args.audio, args.measure_only), ensure_ascii=False, indent=2))
        return
    if not args.output:
        p.error('--output が必要です（遅れだけを測るなら --measure-only）')
    if args.stems_dir and args.stems_dir.exists() and any(args.stems_dir.iterdir()):
        p.error('--stems-dir は新しいか空のフォルダーにしてください')
    if args.stems != 2 and not args.stems_dir:
        p.error('--stems 4 / 6 では --stems-dir も指定してください')
    args.model = args.model or MODELS[args.stems]
    with tempfile.TemporaryDirectory() as folder:
        made = _demucs(args, folder)
        shutil.copyfile(made / 'vocals.wav', args.output)
        if args.stems_dir:
            args.stems_dir.mkdir(parents=True, exist_ok=True)
            for name in STEMS[args.stems]:
                shutil.copyfile(made / f"{name}.wav", args.stems_dir / f"{name}.wav")
        if args.report:
            record = {"model": args.model, "stems": list(STEMS[args.stems]),
                      "stems_dir": None if args.stems_dir is None else args.stems_dir.name,
                      "offset": _measured(args.audio, made / 'vocals.wav')}
            args.report.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == '__main__':
    main()
