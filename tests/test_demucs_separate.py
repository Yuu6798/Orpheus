"""scripts/demucs_separate.py。本物の Demucs は使わず、同じ名前の代役のモジュールで受け渡しを通す。"""
import importlib.util
import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/demucs_separate.py"
spec = importlib.util.spec_from_file_location("demucs_adapter", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

RATE = 8000
# 本物と同じ引数を読み、出力フォルダーの形（<model>/<曲名>/<stem>.wav）に書く。ボーカルは 5 ms 遅らせる。
STANDIN = '''
import sys, wave
from pathlib import Path
import numpy as np
a = sys.argv[1:]
two = "--two-stems=vocals" in a
model, out, audio = a[a.index("-n") + 1], a[a.index("-o") + 1], Path(a[-1])
names = ["vocals", "no_vocals"] if two else ["vocals", "drums", "bass", "other"] + (["guitar", "piano"] if model.endswith("6s") else [])
folder = Path(out) / model / audio.stem
folder.mkdir(parents=True)
with wave.open(str(audio)) as src:
    params, data = src.getparams(), np.frombuffer(src.readframes(src.getnframes()), dtype="<i2")
for k, name in enumerate(names):
    with wave.open(str(folder / f"{name}.wav"), "wb") as dst:
        dst.setparams(params)
        dst.writeframes((np.concatenate([np.zeros(40, "<i2"), data[:-40]]) if k == 0 else data // (k + 1)).astype("<i2").tobytes())
'''


def write(path, data):
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", ""))
        out.writeframes((np.clip(data, -1, 1) * 32767).astype("<i2").tobytes())
    return path


@pytest.fixture
def song(tmp_path):
    (tmp_path / "fake/demucs").mkdir(parents=True)
    (tmp_path / "fake/demucs/__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "fake/demucs/__main__.py").write_text(STANDIN, encoding="utf-8")
    return write(tmp_path / "曲.wav", np.random.default_rng(3).normal(0, .1, RATE * 6))


def run(tmp_path, *args):
    env = {**os.environ, "PYTHONPATH": str(tmp_path / "fake"), "PYTHONUTF8": "1"}
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], env=env, capture_output=True, text=True, encoding="utf-8")


def test_default_still_writes_only_the_vocals(song, tmp_path):
    out = tmp_path / "vocals.wav"
    done = run(tmp_path, "--audio", song, "--output", out)
    assert done.returncode == 0, done.stderr
    assert out.is_file() and sorted(p.name for p in tmp_path.iterdir()) == ["fake", "vocals.wav", "曲.wav"]


@pytest.mark.parametrize("stems", [2, 4, 6])
def test_every_stem_is_kept_and_the_delay_is_measured(song, tmp_path, stems):
    done = run(tmp_path, "--audio", song, "--output", tmp_path / "v.wav", "--stems", stems, "--stems-dir", tmp_path / "stems",
               "--report", tmp_path / "report.json")
    assert done.returncode == 0, done.stderr
    assert {p.stem for p in (tmp_path / "stems").iterdir()} == set(module.STEMS[stems])
    record = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert record["offset"]["reliable"] and record["offset"]["offset_s"] == pytest.approx(-0.005, abs=1e-5)


def test_wrong_model_for_the_stems_is_an_error(song, tmp_path):
    done = run(tmp_path, "--audio", song, "--output", tmp_path / "v.wav", "--stems", 6, "--model", "htdemucs",
               "--stems-dir", tmp_path / "stems")
    assert done.returncode and "guitar" in done.stderr and not (tmp_path / "v.wav").exists()


@pytest.mark.parametrize("delay", [-37, 0, 121])
def test_offset_brings_the_stem_back_to_the_song_clock(tmp_path, delay):
    source = np.random.default_rng(5).normal(0, .1, RATE * 30)
    voice = np.roll(source, delay) * .5 + np.random.default_rng(6).normal(0, .05, len(source))
    got = module.measure_offset(write(tmp_path / "a.wav", source), write(tmp_path / "b.wav", voice))
    assert got["reliable"] and got["offset_s"] * RATE == pytest.approx(-delay, abs=.1)


def test_unrelated_sound_is_not_called_reliable(tmp_path):
    noise = [np.random.default_rng(k).normal(0, .1, RATE * 10) for k in (1, 2)]
    got = module.measure_offset(write(tmp_path / "a.wav", noise[0]), write(tmp_path / "b.wav", noise[1]))
    assert not got["reliable"]
    silent = module.measure_offset(write(tmp_path / "a.wav", noise[0]), write(tmp_path / "c.wav", noise[0] * 0))
    assert silent["offset_s"] is None and not silent["reliable"]


def test_24_bit_samples_are_read_with_their_sign(tmp_path):
    path = tmp_path / "24.wav"
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 3, RATE, 0, "NONE", ""))
        out.writeframes(b"".join(v.to_bytes(3, "little", signed=True) for v in (-(1 << 23), -1, 0, (1 << 23) - 1)))
    data, _ = module._mono(path, 0, 1)
    assert data.tolist() == pytest.approx([-1, 0, 0, 1], abs=1e-6)
