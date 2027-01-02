"""Files of a take: how they are written, what they are made from, and how a folder gets its name."""

import hashlib
import json
import platform
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

from . import __version__
from ._file_ops import write_parts
from ._staging import output_folder

RUN = "athena-run/0.2"
REPORT = "athena-report/0.2"
CUES = "athena-cues/0.2"
CONTACTS = "athena-contacts/0.2"
BIND = "athena-bind/0.2"
FREEZE = "athena-freeze/0.2"
ENGINE = Path(__file__).resolve().parent
PROJECT_ROOT = ENGINE / "distribution" if (ENGINE / "distribution/uv.lock").is_file() else ENGINE.parents[1]
PROJECT = ("pyproject.toml", "uv.lock", "LICENSE", "README.md")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def plain(value):
    """Numbers of NumPy as those of Python. Everything that goes into a file of ours passes here."""
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    return value.item() if isinstance(value, np.generic) else value


def write(path, data):
    write_parts(Path(path), ((canonical(plain(data)) + "\n").encode("utf-8"),))


def read(path):
    def obj(items):
        if len(items) != len(dict(items)):
            raise ValueError(f"duplicate JSON key in {Path(path).name}")
        return dict(items)

    result = json.loads(Path(path).read_text("utf-8-sig"), object_pairs_hook=obj)
    canonical(result)  # reject NaN and Infinity, including overflows
    return result


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def hashes(folder, *, installed=False):
    def fail(error):
        raise error

    out = {}
    for root, dirs, files in Path(folder).walk(on_error=fail):
        if installed:
            if root == folder and ".venv" in dirs:
                dirs.remove(".venv")
            if root.is_relative_to(folder / "src") and "__pycache__" in dirs:
                dirs.remove("__pycache__")
        for name in dirs + files:
            path = root / name
            if path.is_symlink() or path.is_junction():
                raise ValueError(f"links not allowed in a take: {name}")
        for name in files:
            path = root / name
            out[path.relative_to(folder).as_posix()] = digest(path)
    return out


def engine():
    """Hashes of exactly the files that are in the wheel, including the viewer."""
    config = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text("utf-8"))
    files = {}
    for entry in config["tool"]["hatch"]["build"]["only-include"]:
        name = Path(entry).relative_to("src/athena")
        path = ENGINE / name
        if not path.resolve(strict=True).is_relative_to(ENGINE):
            raise ValueError(f"engine path outside package: {name}")
        files[name.as_posix()] = digest(path)
    return files


def environment():
    import PIL

    return dict(
        athena=__version__,
        python=platform.python_version(),
        os=sys.platform,
        machine=platform.machine(),
        numpy=np.__version__,
        pillow=PIL.__version__,
    )


def publish(work, target, patience=10.0, step=0.25):
    """Give a finished folder its name. Windows refuses that while a virus scanner still reads a new file in it."""
    until = time.monotonic() + patience
    while True:
        try:
            return work.rename(target)
        except PermissionError:
            if time.monotonic() > until:
                raise
            time.sleep(step)


def destination(target):
    """Publish a complete take only after everything in it has been calculated."""
    return output_folder(Path(target), ".athena-", publish)
