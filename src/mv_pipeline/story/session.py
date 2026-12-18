"""Optional single-editor reuse of local plans. Never reuse a pending provider quote."""

from pathlib import Path

from ..io import sha256
from ..validate import require
from . import boards
from .common import digest, load
from .world import Ledger, blob_path


def fingerprint(pin, data, analysis, profile=None, advice=None, keep=None):
    """Complete identity: include the actual bytes represented by each live input."""
    return digest(
        [
            "story-session/1",
            pin,
            data,
            analysis,
            profile,
            [advice.gain, advice.recording] if advice is not None else None,
            boards.read_board(keep) if keep else None,
        ]
    )


class Session:
    """Call plan() for a new version. lookup() returns only a pointer to an existing version."""

    def __init__(self, root):
        self.root = Path(root)
        self.thumbnails = {}
        self.saved = {}

    def plan(self, data, analysis, out, revision=None, keep=None, *, profile=None, advice=None):
        ledger = Ledger(self.root)
        pin = ledger.pin(revision)
        key = fingerprint(pin, data, analysis, profile, advice, keep)
        result = boards.plan(
            ledger, data, analysis, out, revision, keep, profile=profile, advice=advice, thumbnails=self.thumbnails
        )
        if not result["errors"]:
            path = Path(out).absolute()
            self.saved[key] = (path, result["board"], sha256(path / "index.html"))
        return result

    def lookup(self, data, analysis, revision=None, keep=None, *, profile=None, advice=None):
        ledger = Ledger(self.root)
        pin = ledger.pin(revision)
        key = fingerprint(pin, data, analysis, profile, advice, keep)
        if key not in self.saved:
            return None
        path, expected, index = self.saved[key]
        bd = boards.read_board(path)
        require(bd.get("digest") == expected and bd.get("world") == pin, "保存版が入れ替わっています")
        report = boards.check(ledger, bd)
        require(
            not report["errors"] and report == load(path / "check.json") and index == sha256(path / "index.html"),
            "保存済みの絵コンテ・検査または表示内容が一致しません",
        )
        used = {k for refs in report["dependencies"].values() for k in refs}
        extra = {k for p in data["panels"] for k in p.get("assets", [])} - used
        for asset in ledger.snapshot(pin)["assets"]:
            if asset["id"] in extra:
                blob_path(ledger.root, asset)
        return {**boards.summary(report), "directory": str(path), "reference_only": True}
