"""Shared draft file names and transactional replacement, without the image stack."""
import os
import shutil

CUT_SHEET = "draft.cuts.jpg"
LYRIC_SHEET = "draft.lyrics.jpg"
VIDEO = "draft.mp4"
REPORT = "report.json"
EVIDENCE = "draft.evidence.json"
SHEET = "draft.jpg"
PREVIEW = "layout.jpg"
OUTPUTS = (VIDEO, SHEET, REPORT, EVIDENCE)


def _publish(staged, out, names=OUTPUTS):
    backup = staged / "previous"
    backup.mkdir()
    for name in names:
        if (out / name).exists():
            shutil.copy2(out / name, backup / name)
    published = []
    try:
        for name in names:
            os.replace(staged / name, out / name)
            published.append(name)
    except OSError:
        for name in reversed(published):
            if (backup / name).exists():
                os.replace(backup / name, out / name)
            else:
                (out / name).unlink()
        raise
