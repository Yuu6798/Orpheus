"""Orpheus MV Pipeline パッケージ入口と、サブパッケージ移動済みモジュールの後方互換エイリアス解決。"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys
from types import CodeType, ModuleType
from typing import TYPE_CHECKING

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "archive_drive",
    "archive_paths",
    "archive_seal",
    "archive_upload",
    "handoff_assets",
    "handoff_crop",
    "handoff_depth",
    "handoff_job",
    "handoff_packet",
    "handoff_register",
    "handoff_unpack",
    "handoff_video",
    "song_clip",
    "song_demo",
    "song_frames",
    "song_history",
    "song_input",
    "song_performance",
    "song_review",
    "song_revision",
    "song_runtime",
    "song_typeset",
    "workflow_binding",
    "workflow_chain",
    "workflow_fx",
    "workflow_inspection",
    "workflow_prepare",
    "workflow_records",
]

if TYPE_CHECKING:
    from .archive import drive as archive_drive
    from .archive import paths as archive_paths
    from .archive import seal as archive_seal
    from .archive import upload as archive_upload
    from .handoff import assets as handoff_assets
    from .handoff import crop as handoff_crop
    from .handoff import depth as handoff_depth
    from .handoff import job as handoff_job
    from .handoff import packet as handoff_packet
    from .handoff import register as handoff_register
    from .handoff import unpack as handoff_unpack
    from .handoff import video as handoff_video
    from .song import clip as song_clip
    from .song import demo as song_demo
    from .song import frames as song_frames
    from .song import history as song_history
    from .song import input as song_input
    from .song import performance as song_performance
    from .song import review as song_review
    from .song import revision as song_revision
    from .song import runtime as song_runtime
    from .song import typeset as song_typeset
    from .workflow import binding as workflow_binding
    from .workflow import chain as workflow_chain
    from .workflow import fx as workflow_fx
    from .workflow import inspection as workflow_inspection
    from .workflow import prepare as workflow_prepare
    from .workflow import records as workflow_records

_SUBPACKAGE_ALIASES: dict[str, str] = {
    **{f"archive_{s}": f"mv_pipeline.archive.{s}" for s in ("drive", "paths", "seal", "upload")},
    **{f"handoff_{s}": f"mv_pipeline.handoff.{s}" for s in ("assets", "crop", "depth", "job", "packet", "register", "unpack", "video")},
    **{f"song_{s}": f"mv_pipeline.song.{s}" for s in ("clip", "demo", "frames", "history", "input", "performance", "review", "revision", "runtime", "typeset")},
    **{f"workflow_{s}": f"mv_pipeline.workflow.{s}" for s in ("binding", "chain", "fx", "inspection", "prepare", "records")},
}


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target: str) -> None:
        self._target = target
        self._orig_spec: importlib.machinery.ModuleSpec | None = None

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        mod = importlib.import_module(self._target)
        self._orig_spec = mod.__spec__
        return mod

    def exec_module(self, module: ModuleType) -> None:
        if self._orig_spec is not None:
            module.__spec__ = self._orig_spec

    def get_code(self, fullname: str) -> CodeType:
        # python -m は exec_module を使わない。移動先のパッケージを基準に相対 import できるようにする。
        return compile(
            f"import runpy\nrunpy.run_module({self._target!r}, run_name=__name__, alter_sys=True)\n",
            f"<{fullname}>", "exec",
        )


class _AliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(
        self,
        fullname: str,
        path: object = None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        prefix = "mv_pipeline."
        if fullname.startswith(prefix):
            short = fullname[len(prefix):]
            dest = _SUBPACKAGE_ALIASES.get(short)
            if dest is not None:
                return importlib.machinery.ModuleSpec(fullname, _AliasLoader(dest))
        return None


if not any(type(f).__name__ == "_AliasFinder" for f in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())


def __getattr__(name: str) -> ModuleType:
    dest = _SUBPACKAGE_ALIASES.get(name)
    if dest is not None:
        mod = importlib.import_module(dest)
        sys.modules[f"mv_pipeline.{name}"] = mod
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
