"""File boundary for the standalone CLI. No imports from the parent MV application."""

import hashlib
import json
import platform
import re
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import scipy
from PIL import __version__ as pillow_version

from . import __version__
from ._file_ops import write_parts
from ._staging import output_folder
from .camera import Camera
from .motion import arrays, number, rate, require, sha256
from .skeleton import FITTED_ANKLE, Body
from .waiting import atomic_replace

LEGACY_JOB = "terpsichore-job/0.1"
PHRASE_JOB = "terpsichore-job/0.2"
JOB = "terpsichore-job/0.3"
RUN = "terpsichore-run/0.1"
MODES = {
    "generate": (set(), set()),
    "choreograph": ({"dance"}, {"character", "before"}),
    "capture": ({"fit", "arms", "marks"}, {"controls", "observations"}),
    "solve": ({"marks"}, {"priors", "controls", "observations"}),
    "replay": ({"actor"}, set()),
}
BASIC = {
    "motion": "motion.npz",
    "bvh": "motion.bvh",
    "joints": "joints.csv",
    "review": "review.html",
    "report": "report.json",
    "manifest": "run.json",
}
EXTRA = {
    "fit": "fit.npz",
    "arms": "arms.npz",
    "target": "target.npz",
    "audit": "markers.csv",
    "tracking": "tracking.csv",
    "balance": "dynamics.npz",
    "state": "state.npz",
    "frames": "frames.json",
}
TABLES = ("bvh", "joints", "tracking", "audit")


def digest_json(data):
    value = json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(value.encode("utf8")).hexdigest()


def check_digest(value):
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("SHA-256 must have 64 lowercase hexadecimal digits")
    return value


def read(path):
    def check_unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f"invalid JSON number: {value}")

    data = json.loads(path.read_text("utf-8-sig"), object_pairs_hook=check_unique, parse_constant=reject_constant)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return data


def write(path, data):
    # Keep the old open("x") contract, including a concurrent creator winning the race.
    payload = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    write_parts(path, (payload.encode("utf-8"),), publish=partial(atomic_replace, exclusive=True))


def new_output(out, *, direct=False, allow_empty=True, invalid="choose a new or empty output folder"):
    """Keep the reservation until every writer has finished, including workers with path-sensitive logs."""
    return output_folder(
        out.resolve(), ".terpsichore-", None if direct else atomic_replace, invalid=invalid, allow_empty=allow_empty
    )


def version():
    root = Path(__file__).parent
    files = sorted((p.relative_to(root).as_posix(), p) for p in root.rglob("*") if p.suffix in (".py", ".html"))
    digest = hashlib.sha256()
    for name, p in files:
        digest.update(name.encode() + bytes.fromhex(sha256(p)))
    return {
        "terpsichore": __version__,
        "code_sha256": digest.hexdigest(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pillow": pillow_version,
        "platform": platform.platform(),
    }


@dataclass
class Job:
    file: Path

    def _validate_score_and_quality(self):
        self.score = self.spec.get("score", {})
        fields = {"bpm", "beats", "travel_m", "reach"}
        if not self.legacy:
            fields.update(("arrangement", "accents"))
        if self.anticipate:
            fields.update(("pattern", "tempo", "beat_times", "lead_s", "hands"))
        if not isinstance(self.score, dict) or set(self.score) - fields:
            raise ValueError("invalid score fields")
        if any(value is None for value in self.score.values()):
            raise ValueError("score fields may not be null")
        if "quality_weight" in self.spec and (self.mode != "solve" or self.legacy):
            raise ValueError("quality_weight requires a solve job in version 0.2 or later")
        self.quality_weight = number(
            self.spec.get("quality_weight", 0 if self.legacy else 1), "quality_weight", 0, 1
        )
        self.quality_mode = self.spec.get("quality_mode", "flow")
        if "quality_mode" in self.spec and (
            self.mode != "solve" or self.legacy or self.quality_mode not in ("flow", "discontinuity")
        ):
            raise ValueError("quality_mode requires flow or discontinuity on a solve job in version 0.2 or later")
        self.mass = self.spec.get("mass_kg")
        if self.mass is not None:
            number(self.mass, "mass_kg", 1, 1000)
        self.loop = self.spec.get("loop", False)
        if not isinstance(self.loop, bool):
            raise ValueError("loop must be boolean")
        if self.loop and self.mode == "choreograph":
            raise ValueError("a dance from a sheet has a beginning and an end: it cannot loop")

    def _validate_versions(self, inputs):
        """``keep_state``: write down what the next version can go on from. ``before``: what the version before wrote."""
        self.keep_state = self.spec.get("keep_state", False)
        if not isinstance(self.keep_state, bool) or self.keep_state and self.mode != "choreograph":
            raise ValueError("keep_state is true or false, and belongs to a choreograph job")
        ahead = self.spec.get("lookahead", {})
        if not isinstance(ahead, dict) or set(ahead) - {"lead_s", "warmup_s"}:
            raise ValueError("lookahead expects lead_s and warmup_s")
        if "lookahead" in self.spec and "before" not in inputs:
            raise ValueError("lookahead belongs to a job with the version before: without it the whole dance is solved")
        # Seconds of the future and of the past that a frame depends on.
        self.lookahead = {k: float(number(v, k, 0.1, 10)) for k, v in ahead.items()}

    def _validate_inputs(self):
        inputs = self.spec.get("inputs", {})
        if not isinstance(inputs, dict):
            raise ValueError("inputs must be a mapping of names to files")
        needed, optional = MODES[self.mode]
        require(inputs, *needed)
        unknown = set(inputs) - needed - optional - {"audit", "bind", "profile", "contacts"}
        if unknown:
            raise ValueError(f"unknown inputs for {self.mode}: {sorted(unknown)}")
        if "contacts" in inputs and self.mass is None:
            raise ValueError("contacts require mass_kg")
        if ("strength" in self.spec or "friction" in self.spec) and "contacts" not in inputs:
            raise ValueError("strength and friction require explicit foot contacts")
        if "profile" in inputs and "bind" not in inputs:
            raise ValueError("a retarget profile requires a bind file")
        if "character" in inputs and "bind" not in inputs:
            raise ValueError("a character file requires a bind file")
        self.files = {"job": self.file}
        for key, value in inputs.items():
            if not isinstance(value, str) or not value:
                raise ValueError(f"expected a path for {key}")
            p = (self.file.parent / value).resolve(strict=True)
            if not p.is_file():
                raise ValueError(f"expected a file for {key}")
            self.files[key] = p
        return inputs

    def _validate_frozen_and_expected(self, inputs):
        self.hashes = self.inventory()
        self.frozen = self.spec.get("frozen")
        if "frozen" in self.spec:
            fields = {"reference", "inputs", "settings", "arrays", "tables"}
            if not isinstance(self.frozen, dict) or set(self.frozen) != fields:
                raise ValueError("invalid frozen job")
            check_digest(self.frozen["reference"])
            if self.frozen["inputs"] != self.data_hashes():
                raise ValueError("frozen input hashes changed")
            if self.frozen["settings"] != digest_json({k: v for k, v in self.spec.items() if k != "frozen"}):
                raise ValueError("frozen job settings changed")
        self.expected = self.spec.get("expected_states", {})
        if not isinstance(self.expected, dict) or set(self.expected) - (
            {"actor", "target"} if "bind" in inputs else {"actor"}
        ):
            raise ValueError("unexpected reference state")
        for value in [
            *self.expected.values(),
            *([self.spec["source_sha256"]] if "source_sha256" in self.spec else []),
        ]:
            check_digest(value)

    def _validate_camera_and_framing(self, inputs):
        if "camera" in self.spec or "audit" in inputs or self.mode in ("capture", "solve"):
            require(self.spec, "pixels")
        if self.mode in ("capture", "solve"):
            require(self.spec, "camera")
            number(self.body.ankle_height, "ankle_height of a fitted body", *FITTED_ANKLE)
        self.camera = Camera(*self.spec["camera"], self.spec["pixels"]) if "camera" in self.spec else None
        if "framing" in self.spec:
            if not self.anticipate or self.mode != "generate" or not self.camera or "profile" not in inputs:
                raise ValueError("framing requires a 0.3 generate job with camera and target profile")
            from .framing import validate

            validate(self.spec["framing"], self.camera)

    def __post_init__(self):
        self.file = self.file.resolve(strict=True)
        self.spec = read(self.file)
        require(self.spec, "schema_version", "mode", "fps")
        allowed = {
            "schema_version",
            "mode",
            "fps",
            "body",
            "score",
            "inputs",
            "camera",
            "pixels",
            "mass_kg",
            "source_sha256",
            "expected_states",
            "frozen",
            "loop",
            "strength",
            "friction",
            "quality_weight",
            "quality_mode",
            "framing",
            "lookahead",
            "keep_state",
        }
        if unknown := set(self.spec) - allowed:
            raise ValueError(f"unknown job fields: {sorted(unknown)}")
        if self.spec["schema_version"] not in (JOB, PHRASE_JOB, LEGACY_JOB):
            raise ValueError("unsupported job schema")
        self.legacy = self.spec["schema_version"] == LEGACY_JOB
        self.anticipate = self.spec["schema_version"] == JOB
        self.mode = self.spec["mode"]
        if not isinstance(self.mode, str) or self.mode not in MODES:
            raise ValueError("mode must be generate, choreograph, solve, capture or replay")
        if self.mode == "choreograph" and not self.anticipate:
            raise ValueError("choreograph requires a 0.3 job")
        self.fps = rate(self.spec["fps"])
        if "score" in self.spec and self.mode != "generate":
            raise ValueError("only generate accepts a score")
        if "body" in self.spec and self.mode == "replay":
            raise ValueError("replay uses the original body")
        self.body = Body(**self.spec.get("body", {}))
        self._validate_score_and_quality()
        inputs = self._validate_inputs()
        self._validate_versions(inputs)
        self._validate_frozen_and_expected(inputs)
        self._validate_camera_and_framing(inputs)

    def inventory(self):
        return {name: sha256(file) for name, file in self.files.items()}

    def data_hashes(self):
        return {k: v for k, v in self.hashes.items() if k != "job"}

    def context(self):
        return digest_json({"inputs": self.hashes, "environment": version()})

    def load(self, key):
        return arrays(self.files[key])

    def outputs(self, frames=False):
        out = BASIC.copy()
        if "bind" in self.files:
            out["target"] = EXTRA["target"]
        if "audit" in self.files:
            out["audit"] = EXTRA["audit"]
        if self.mode == "solve":
            out.update(fit=EXTRA["fit"], arms=EXTRA["arms"])
        if self.mode in ("capture", "solve"):
            out["tracking"] = EXTRA["tracking"]
        if self.mass is not None:
            out["balance"] = EXTRA["balance"]
        if self.keep_state:
            out["state"] = EXTRA["state"]
        if frames:
            out["frames"] = EXTRA["frames"]
        return out


def recipe(job: Job, path: Path, audio=None, *, published_job=None):
    """Use an existing model3d worker boundary. Never read the executable from a job."""
    inputs = {k: {"path": str(p), "sha256": job.hashes[k]} for k, p in job.files.items()}
    if published_job is not None:
        inputs["job"]["path"] = str(published_job)
    params = {
        "config": {
            "tool": "terpsichore",
            "version": __version__,
            "license": "LicenseRef-PolyForm-Strict-1.0.0",
            "environment": version(),
            "argv": [
                str(Path(sys.executable).absolute()),
                "-I",
                "-X",
                "utf8",
                "-m",
                "terpsichore",
                "run",
                "{job}",
                "{work}",
                "--frames",
                "--expected-context",
                job.context(),
            ],
        },
        "timeout": 3600,
    }
    step = {
        "id": "motion",
        "operation": "external.run",
        "inputs": {k: "$inputs." + k for k in inputs},
        "parameters": params,
        "outputs": job.outputs(True),
    }
    assembly = {
        "id": "assemble",
        "operation": "render.assemble",
        "inputs": {"frames": "$steps.motion.frames"},
        "parameters": {"preset": "veryfast"},
        "outputs": {"video": "preview.mp4", "report": "video.json"},
    }
    if audio is not None:
        inputs["audio"] = {"path": str(audio.resolve(strict=True)), "sha256": sha256(audio)}
        assembly["inputs"]["audio"] = "$inputs.audio"
    write(
        path,
        {
            "schema_version": "model3d-recipe/0.1",
            "name": "terpsichore-" + job.mode,
            "inputs": inputs,
            "steps": [step, assembly],
        },
    )
