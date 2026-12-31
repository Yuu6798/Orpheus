"""Dependency ledger for one-second motion and garment windows.

All frame numbers are zero-based. A cache contains ordinary output arrays,
never serialized Python objects. Hits and wall time are not part of a take.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import contract
from .lookahead import chunks


def fingerprint(*parts):
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, np.ndarray):
            h.update(b"A")
            h.update(contract.canonical([part.dtype.str, part.shape]).encode())
            h.update(np.ascontiguousarray(part))
        else:
            data = contract.canonical(part).encode()
            h.update(b"J")
            h.update(len(data).to_bytes(8, "little"))
            h.update(data)
    return h.hexdigest()


@dataclass(frozen=True)
class Window:
    warm: int
    first: int
    stop: int
    end: int

    def record(self, group, sha):
        return dict(group=group, warm=self.warm, first=self.first, stop=self.stop, end=self.end, input_sha256=sha)


def windows(n, fps, *, dynamic):
    # Output [s,s+1) reads [s-3,s+2). An edit at t therefore affects starts
    # t-2 < s <= t+3. Use [t-2,t+4] for a conservative frame-level envelope.
    # Do not subtract one second from t: that shortcut assumes integer chunks.
    for warm, first, stop in chunks(n, fps, 3 if dynamic else 0):
        if dynamic:
            stamp = first * fps[1] // fps[0] + 2
            end = min(n, -(-stamp * fps[0] // fps[1]))
        else:
            end = stop
            warm = first
        yield Window(warm, first, stop, end)


def identities(matrices, drivers, clock, common, dynamic):
    # Hash resolved transforms, including inherited parent and helper motion.
    # Contiguous copies make producer strides irrelevant.
    selected = np.ascontiguousarray(matrices[:, drivers])
    frame_hashes = [fingerprint(m) for m in selected]
    for span in windows(len(matrices), clock, dynamic=dynamic):
        key = fingerprint(common, drivers, list(clock), vars(span), frame_hashes[span.warm : span.end])
        yield span, key


class Ledger:
    """Only use a previous numerical run after authenticating its entire payload."""

    def __init__(self, previous, output, inputs, *, backend=None):
        self.cloth = self.poses = self.dynamic = None
        self.entries = {}
        self.hits = 0
        self.work = 0
        self.common = fingerprint(
            contract.engine(),
            contract.environment(),
            {k: inputs.records[k] for k in ("model", "rig", "skeleton") if k in inputs.records},
        )
        if backend is not None:
            self.common = fingerprint(self.common, backend)
        if previous is None:
            return
        folder = Path(previous).resolve(strict=True)
        if Path(output).resolve().is_relative_to(folder):
            raise ValueError("reuse output must be outside the previous run")
        manifest = contract.read(folder / "manifest.json")
        files = contract.hashes(folder)
        del files["manifest.json"]
        if manifest.get("accepted") is not False or manifest.get("files") != files:
            raise ValueError("contact reuse hash mismatch")
        audit = contract.read(folder / "contact.json")
        if audit.get("accepted") is not False or audit.get("schema_version") != "daedalus-contact-report/0.1":
            raise ValueError("expected a contact report without acceptance")
        ledger = audit.get("relay")
        if ledger is None or ledger.get("common_sha256") != self.common:
            return
        for kind in ("motion", "contact"):
            for row in ledger[kind]:
                entry = (kind, row["group"], row["input_sha256"])
                if entry in self.entries:
                    raise ValueError("duplicate relay entry")
                self.entries[entry] = row
        self.groups = audit["groups"]
        with np.load(folder / "poses.npz", allow_pickle=False) as z:
            self.poses = z["matrices"]
        with np.load(folder / "cloth.npz", allow_pickle=False) as z:
            self.ids = z["ids"]
            self.cloth = z["offsets"]
        if ledger["motion"]:
            with np.load(folder / "integration.npz", allow_pickle=False) as z:
                self.dynamic = z["matrices"]

    def lookup(self, kind, record):
        hit = self.entries.get((kind, record["group"], record["input_sha256"]))
        if hit is None or any(hit[k] != v for k, v in record.items()):
            self.work += 1
            return None
        self.hits += 1
        return hit

    def report(self, dynamic, static, hashes):
        return dict(common_sha256=self.common, motion_frame_sha256=hashes, motion=dynamic, contact=static)
