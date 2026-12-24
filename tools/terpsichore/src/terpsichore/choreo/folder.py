"""Folders of the ``dance`` command: a job laid out from a sheet, and a draft of it to look at.

A dance is made in rounds: write the sheet, look at a draft, change the sheet. A draft takes a tenth of the time of the
finished take. It has all steps, poses and timing, but no balance: whether the dance is possible only the take tells.
"""

import shutil

from ..jobs import JOB, Job, new_output, read, write
from ..pipeline import rehearsal
from ..retarget import retarget
from ..review import review
from . import listing

FILES = {"dance": "dance.json", "bind": "bind.npz", "profile": "profile.json", "character": "character.json"}


def lay_out(directory, sheet, fps, files=None, mass_kg=60):
    """A folder that holds the sheet, what is known of the character, and the job. Nothing in it points outside.

    ``sheet``: the content, or the path of a JSON file; ``files``: paths of bind, profile and character.
    """
    directory = new_output(directory)
    sources = {k: v for k, v in (files or {}).items() if v is not None}
    if unknown := set(sources) - set(FILES) | ({"dance"} & set(sources)):
        raise ValueError(f"unknown files of a character: {sorted(unknown)}")
    content = sheet if isinstance(sheet, dict) else read(sheet)
    directory.mkdir(parents=True, exist_ok=True)
    write(directory / FILES["dance"], content)
    for key, path in sources.items():
        shutil.copyfile(path, directory / FILES[key])
    path = directory / "job.json"
    write(path, {
        "schema_version": JOB,
        "mode": "choreograph",
        "fps": [fps.numerator, fps.denominator],
        "inputs": {k: FILES[k] for k in ("dance", *sources)},
        "mass_kg": mass_kg,
    })  # fmt: skip
    return Job(path)


def draft(job, directory):
    """The declared table and a page to look at. It is not a take: there is no run.json, and nothing is claimed."""
    if job.mode != "choreograph":
        raise ValueError("only a choreograph job has a draft")
    directory = new_output(directory)
    dance, sheet = rehearsal(job), read(job.files["dance"])
    motion = dance.who.fitted(dance.planned().motion)
    target = retarget(motion, dance.who.bind, dance.who.profile)[0] if "bind" in job.files else None
    directory.mkdir(parents=True, exist_ok=True)
    page, declared = directory / "review.html", directory / "declared.md"
    review(page, motion, target, None, "draft", clock=(dance.score["bpm"], dance.score["origin"]))
    declared.write_text(listing.table(sheet, dance.score, job.fps), encoding="utf8", newline="\n")
    height = motion.points[:, 0, 2]
    return {
        "scope": "draft_without_balance",
        "accepted": False,
        "review": str(page),
        "declared": str(declared),
        "frames": motion.count,
        "fps": [job.fps.numerator, job.fps.denominator],
        "seconds": float(motion.count / job.fps),
        "pelvis_height_m": [round(float(v), 3) for v in (height.min(), height.max())],
        "stops_s": [[round(float(dance.seconds(b)), 3) for b in stop] for stop in dance.score["stops"]],
    }
