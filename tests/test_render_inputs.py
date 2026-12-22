"""Remotion の描画のキャッシュの鍵に入るコードと、run の素材の凍結（ハードリンクでの共有）。"""
import os
import shutil

import pytest

from mv_pipeline import pipeline, render_code, validate
from mv_pipeline.demo import create
from mv_pipeline.io import REPO, sha256


def names(root=REPO):
    return {path.relative_to(root.resolve()).as_posix() for path in render_code.inputs(root)[0]}


def test_the_key_covers_the_render_path_and_nothing_unrelated():
    found = names()
    assert {"src/mv_pipeline/pipeline.py", "src/mv_pipeline/validate.py", "src/mv_pipeline/media.py", "src/mv_pipeline/ffmpeg_runtime.py",
            "renderer/render.mjs", "renderer/errors.mjs", "renderer/src/MusicVideo.tsx", "renderer/presets/motion.ts",
            "contracts/storyboard.schema.json", "pnpm-lock.yaml"} <= found
    assert not any("/fx/" in name or "/dance/" in name or "/inspection/" in name or name.startswith("renderer/tests") for name in found)
    versions = render_code.inputs(REPO)[1]
    assert {"python:pillow", "python:jsonschema", "python:imageio-ffmpeg"} <= set(versions) and "missing" not in versions.values()


@pytest.fixture
def source(tmp_path):
    for name in names():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / name, tmp_path / name)
    return tmp_path


def test_only_a_reachable_change_moves_the_key(source, monkeypatch):
    monkeypatch.setattr(pipeline, "REPO", source)
    before = pipeline.renderer_fingerprint()
    (source / "src/mv_pipeline/dance").mkdir()
    (source / "src/mv_pipeline/dance/compose.py").write_text("x = 1\n", encoding="utf-8")
    (source / "renderer/src/Other.tsx").write_text("export {};\n", encoding="utf-8")
    (source / "uv.lock").write_text("other\n", encoding="utf-8")
    assert pipeline.renderer_fingerprint() == before
    for name in ("src/mv_pipeline/validate.py", "renderer/presets/motion.ts", "pnpm-lock.yaml"):
        with (source / name).open("a", encoding="utf-8") as stream:
            stream.write("\n")
        after = pipeline.renderer_fingerprint()
        assert {key for key in after if after[key] != before[key]} == {name}
        before = after


def test_new_imports_join_the_key(source):
    package = source / "src/mv_pipeline"
    (package / "extra").mkdir()
    for name in ("extra/__init__.py", "extra/deep.py", "extra/unused.py"):
        (package / name).write_text("", encoding="utf-8")
    with (package / "validate.py").open("a", encoding="utf-8") as stream:
        stream.write("\n\ndef late():\n    from .extra.deep import thing\n    return thing\n")
    with (source / "renderer/src/MusicVideo.tsx").open("a", encoding="utf-8") as stream:
        stream.write("\nimport './look.css';\nimport './gone';\n")
    (source / "renderer/src/look.css").write_text("", encoding="utf-8")
    (source / "renderer/src/beside.ts").write_text("", encoding="utf-8")
    found = names(source)
    assert {"src/mv_pipeline/extra/__init__.py", "src/mv_pipeline/extra/deep.py"} <= found
    assert "src/mv_pipeline/extra/unused.py" not in found
    # 行き先の分からない import は、隣のファイルを全部数えて安全側にする
    assert {"renderer/src/look.css", "renderer/src/beside.ts"} <= found


@pytest.fixture
def frozen(tmp_path):
    root = create(tmp_path / "song", 320, 180)
    bundle = validate.bundle(root)
    first = pipeline.snapshot(root, *bundle, "final")
    outputs = {p.relative_to(root).as_posix(): sha256(p) for p in (first / "public").iterdir()}
    return root, bundle, first, {"stages": {"render.final": {"outputs": outputs}}}


def test_a_later_run_shares_frozen_files_but_never_the_originals(frozen):
    root, bundle, first, job = frozen
    second = pipeline.snapshot(root, *bundle, "final", job=job)
    for path in (second / "public").iterdir():
        assert os.path.samefile(path, first / "public" / path.name) and path.stat().st_nlink == 2
    originals = [root / bundle[0]["audio"]["path"], *(root / a["path"] for a in bundle[2]["assets"])]
    assert all(path.stat().st_nlink == 1 for path in originals)
    # 元の素材を同じ場所で書き換えても、どの run も変わらない
    before = {path: sha256(path) for path in (second / "public").iterdir()}
    for path in originals:
        path.write_bytes(b"edited in place")
    assert {path: sha256(path) for path in before} == before
    shutil.rmtree(first)
    assert {path: sha256(path) for path in before} == before


def test_damaged_or_unlinkable_copies_are_not_shared(frozen, monkeypatch):
    root, bundle, first, job = frozen
    (first / "public/audio.wav").write_bytes(b"changed")
    second = pipeline.snapshot(root, *bundle, "final", job=job)
    assert sha256(second / "public/audio.wav") == bundle[0]["audio"]["sha256"]
    assert (second / "public/audio.wav").stat().st_nlink == 1

    def refuse(*args):
        raise OSError("unsupported file system")

    monkeypatch.setattr(pipeline.os, "link", refuse)
    third = pipeline.snapshot(root, *bundle, "final", job=job)
    assert all(path.stat().st_nlink < 3 for path in (second / "public").iterdir())
    assert {p.name: sha256(p) for p in (third / "public").iterdir()} == {p.name: sha256(p) for p in (second / "public").iterdir()}
