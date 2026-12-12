"""The review artifact travels with the MP4. User words stay literal text."""

import json
import re
import wave

import pytest

from mv_pipeline import song_review
from mv_pipeline.io import atomic_json


def test_review_needs_only_relative_video_and_serializes_lyrics(tmp_path):
    audio = tmp_path / "lyrics/work/audio/clip.wav"
    audio.parent.mkdir(parents=True)
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((2, 2, 48000, 0, "NONE", ""))
        wav.writeframes(bytes(96000) + b"\xff\x7f\xff\x7f" * 24000)
    text = "山 & 海 </script> 【朝】 __ORPHEUS_DATA__ /* ORPHEUS_SCRIPT */"
    timings = {"audio_sha256": "a" * 64, "lyrics": [{"id": "lyric-001", "text": text, "start_s": .18, "end_s": .8}]}
    atomic_json(tmp_path / "timings.json", timings)
    result = {"fps": 24, "timing": {"audio_seconds": 1.0}, "review": "unreviewed", "video": str(tmp_path / "preview.mp4")}
    path = tmp_path / "review.html"
    assert song_review.write(tmp_path, result) == str(path)
    html = path.read_text(encoding="utf-8")
    assert html.count("</script>") == 2 and str(tmp_path) not in html
    data = json.loads(re.search(r'<script type="application/json" id="project">(.*?)</script>', html, re.S)[1])
    assert data["video"] == "preview.mp4" and data["lyrics"] == timings["lyrics"]
    assert data["audio_sha256"] == timings["audio_sha256"]
    assert len(data["wave"]) == 156 and min(data["wave"]) == 1 and max(data["wave"]) == 22
    assert not re.search(r"(?:href|src)\s*=\s*['\"]https?:", html)
    assert "timings.edited.json" in html and "innerHTML" not in html
    with pytest.raises(FileExistsError):
        song_review.write(tmp_path, result)
