"""The browser-only ZIP is a fixed inventory of regenerated examples."""

import json
from pathlib import Path
import wave
from zipfile import ZipFile

import pytest

from mv_pipeline.io import PipelineError


@pytest.fixture()
def kit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from tools.preview import archive, browser, samples
    return archive, browser, samples


def test_archive_round_trip_is_exact_and_repeatable(tmp_path, kit):
    archive, browser, _ = kit
    assert len(browser.ALLOWED) == 13
    assert {Path(f).suffix for f in browser.ALLOWED} == {".html", ".txt", ".jpg", ".png", ".wav", ".mp4"}
    files = {name: name.encode() for name in browser.ALLOWED}
    a, b = tmp_path / "a.zip", tmp_path / "b.zip"
    report = archive.publish(a, files, browser.ALLOWED)
    assert report["files"] == 14 and archive.verify(a, browser.ALLOWED)["sha256"] == report["sha256"]
    assert archive.publish(b, dict(reversed(list(files.items()))), browser.ALLOWED)["sha256"] == report["sha256"]
    with ZipFile(a) as z:
        assert set(z.namelist()) == {"Orpheus/" + name for name in [*files, "SHA256SUMS.txt"]}
        assert all(z.read("Orpheus/" + name) == data for name, data in files.items())
    with pytest.raises(PipelineError):
        archive.publish(a, files, browser.ALLOWED)
    assert a.read_bytes() == b.read_bytes()


@pytest.mark.parametrize("change", ["unexpected", "missing", "replaced"])
def test_a_private_file_or_changed_archive_is_rejected(kit, tmp_path, change):
    archive, browser, _ = kit
    files = {name: b"safe" for name in browser.ALLOWED}
    out = tmp_path / "trial.zip"
    if change == "replaced":
        indexed = archive.members(files, browser.ALLOWED)
        indexed["sample/motion/editor/edit.html"] = b"changed"
        with ZipFile(out, "x") as z:
            for name, data in indexed.items():
                z.writestr("Orpheus/" + name, data)
        with pytest.raises(PipelineError):
            archive.verify(out, browser.ALLOWED)
    else:
        if change == "unexpected":
            files["projects/private.txt"] = b"do not pack"
        else:
            files.pop("sample/song/master.mp4")
        with pytest.raises(PipelineError):
            archive.publish(out, files, browser.ALLOWED)
        assert not out.exists()


@pytest.mark.parametrize("name", ["../outside", "/server", r"a\b", "file:bad", "a/./x", "a\nb"])
def test_no_nonportable_zip_entries(kit, name):
    archive, _, _ = kit
    with pytest.raises(PipelineError):
        archive.members({name: b""}, {name})


@pytest.mark.parametrize("url", ["https://example.invalid/", "//example.invalid/x", "../outside.mp4",
                                  "projects/still.png", "file:///local", "%2fsecret.png"])
def test_offline_trial_cannot_link_to_missing_or_external_files(kit, url):
    _, browser, _ = kit
    parser = browser.Links("はじめに.html", browser.ALLOWED)
    parser.feed('<video src="sample/song/master.mp4"></video><a href="#help">help</a>')
    with pytest.raises(PipelineError):
        parser.feed(f'<img src="{url}">')


def test_public_timing_and_synthesized_inputs(tmp_path, kit):
    _, _, samples = kit
    raw, voice, letters = samples.variants(samples.example())
    assert raw[1]["mora"] != voice[1]["mora"] == letters[1]["mora"]
    assert raw[1]["glyphs"] == voice[1]["glyphs"] != letters[1]["glyphs"]
    assert voice[1]["mora"][1][1] - raw[1]["mora"][1][1] == pytest.approx(1 / 24)
    assert letters[1]["glyphs"][0] - raw[1]["glyphs"][0] == pytest.approx(1 / 24)
    assert samples.portrait.render().size == (640, 360)
    samples.sound.synthesize(raw, tmp_path / "phrase.wav")
    with wave.open(str(tmp_path / "phrase.wav"), "rb") as track:
        assert track.getnframes() == 120000 and track.getframerate() == 48000 and track.getnchannels() == 2
    user = tmp_path / "timing.json"
    user.write_text(json.dumps(letters), encoding="utf-8")
    with pytest.raises(PipelineError):
        samples.example(user)
