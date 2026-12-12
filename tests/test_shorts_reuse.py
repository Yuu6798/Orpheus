"""ShortsLyricLayer の差分描画。代役は表示中の文字・位置と拍を記録する。"""
from pathlib import Path

import pytest

from fx_synth import run_cli
from mv_pipeline import layer, shorts_reuse
from mv_pipeline.io import PipelineError, atomic_json, read_json, sha256


@pytest.fixture
def calls(monkeypatch):
    counts = []
    monkeypatch.setenv("ORPHEUS_BROWSER", "browser")

    def draw(renderer, entry, composition, source, out, public, concurrency, log_path):
        data = read_json(source)
        n = data["duration_frames"]
        counts.append(n)
        for i in range(n):
            line = next((s for s in data["lines"] if s["start_frame"] <= i < s["end_frame"]), None)
            image = (line["display"], line.get("raise_px", 0), i in data["beats"]["frames"]) if line else None
            (out / f"element-{i:03d}.png").write_bytes(str(image).encode())
        return {"frames": n, "duration_frames": n, "browser": {"path": "browser"}, "seconds": 0.1,
                "remotion_version": "test", "width": data["width"], "height": data["height"], "fps": data["fps"]}

    monkeypatch.setattr(layer, "_run_renderer", draw)
    monkeypatch.setattr(layer, "remotion_version", lambda: "test")
    monkeypatch.setattr(layer, "browser_version", lambda _: "v1")
    monkeypatch.setattr(layer, "browser_digest", lambda _: "binary-1")
    monkeypatch.setattr(shorts_reuse, "_font_inventory", lambda: "fonts")
    return counts


@pytest.fixture
def edit(tmp_path, calls):
    data = {"schema_version": "remotion-props/0.1", "duration_frames": 18, "fps": 24, "width": 720, "height": 1280,
            "beats": {"frames": [1, 3, 7, 10]}, "show_lyrics": True,
            "lines": [{"id": str(i), "start_frame": i * 6 + 1, "end_frame": i * 6 + 6, "display": s}
                      for i, s in enumerate(["一　行", "かな", "おわり"])]}
    props = tmp_path / "props.json"
    atomic_json(props, data)
    first = layer.run_render(props, composition="ShortsLyricLayer")
    data["lines"][1]["display"] = "仮名"
    data["lines"][2]["raise_px"] = 230
    atomic_json(props, data)
    return props, Path(first["run_dir"])


def test_incremental_matches_fresh_and_does_not_alias(edit, calls):
    props, prior = edit
    code, result, err = run_cli("layer", "render", "--props", props, "--composition", "ShortsLyricLayer", "--reuse-from", prior)
    assert code == 0, err
    assert not result["reused"] and result["frames"] == 18
    # 2行目は拍から始まり通常時もあり、3行目は通常時だけ。
    assert result["incremental"] == {"source_run_id": prior.name, "rendered_frames": 3, "replaced_frames": 10, "reused_frames": 8}
    assert calls == [18, 3]
    assert layer.run_render(props, composition="ShortsLyricLayer")["reused"]
    direct = layer.run_render(props, composition="ShortsLyricLayer", reuse_from=prior, force=True)
    assert calls == [18, 3, 18] and direct["frames_manifest_sha256"] == result["frames_manifest_sha256"]
    frames = Path(result["frames_dir"])
    for i in (0, 1, 7):
        assert not (prior / "frames" / f"element-{i:03d}.png").samefile(frames / f"element-{i:03d}.png")
    assert not (frames / "element-013.png").samefile(frames / "element-014.png")


def test_reject_a_changed_source_during_copy(edit, calls, monkeypatch):
    props, prior = edit
    draw = layer._run_renderer

    def concurrent_edit(*args):
        (prior / "frames/element-001.png").write_bytes(b"edited while rendering")
        return draw(*args)

    monkeypatch.setattr(layer, "_run_renderer", concurrent_edit)
    with pytest.raises(PipelineError, match="コピー中"):
        layer.run_render(props, composition="ShortsLyricLayer", reuse_from=prior)
    assert calls == [18, 3]
    assert len(read_json(prior.parent / "index.json")["runs"]) == 1


def test_stock_props_snapshot_survives_rewrite_during_render(edit, calls, monkeypatch):
    props, prior = edit
    original = props.read_bytes()
    digest = sha256(props)
    draw = layer._run_renderer

    def overwrite(renderer, entry, composition, source, *args):
        data = read_json(props)
        data["lines"][0]["display"] = "別の歌詞"
        atomic_json(props, data)
        assert source != props and source.read_bytes() == original
        return draw(renderer, entry, composition, source, *args)

    monkeypatch.setattr(layer, "_run_renderer", overwrite)
    result = layer.run_render(props, composition="ShortsLyricLayer", twice=True)
    assert result["deterministic"] and calls == [18, 18, 18]
    assert read_json(Path(result["run_dir"]) / "manifest.json")["layer"]["inputs"]["props"]["sha256"] == digest
    monkeypatch.setattr(layer, "_run_renderer", draw)
    updated = layer.run_render(props, composition="ShortsLyricLayer", reuse_from=result["run_dir"])
    assert updated["incremental"]["replaced_frames"] == 5
    direct = layer.run_render(props, composition="ShortsLyricLayer", force=True)
    assert direct["frames_manifest_sha256"] == updated["frames_manifest_sha256"]


def test_exact_hit_rechecks_browser_without_running_paths_from_manifest(edit, calls, monkeypatch):
    props, prior = edit
    first = layer.run_render(props, composition="ShortsLyricLayer", reuse_from=prior)
    assert first["incremental"]["rendered_frames"] == 3
    checked = []

    def current_version(path):
        checked.append(path)
        return "v2"

    monkeypatch.setattr(layer, "browser_version", current_version)
    fresh = layer.run_render(props, composition="ShortsLyricLayer")
    assert not fresh["reused"] and fresh["browser"]["version"] == "v2"
    file = Path(fresh["run_dir"]) / "manifest.json"
    manifest = read_json(file)
    manifest["layer"]["browser"]["path"] = "untrusted"
    atomic_json(file, manifest)
    assert not layer.run_render(props, composition="ShortsLyricLayer")["reused"]
    assert set(checked) == {"browser"} and calls == [18, 3, 18, 18]
    monkeypatch.setattr(layer, "browser_digest", lambda _: "binary-2")
    assert not layer.run_render(props, composition="ShortsLyricLayer")["reused"]
    assert layer.run_render(props, composition="ShortsLyricLayer")["reused"]


@pytest.mark.parametrize("change", ["source", "manifest", "index", "png", "traversal", "duration", "beat", "timing", "public",
                                    "size", "overlap", "entry", "renderer", "composition", "font", "browser", "twice"])
def test_incompatible_source_renders_in_full(change, edit, calls, monkeypatch, tmp_path):
    props, prior = edit
    opts = {"composition": "ShortsLyricLayer"}
    data = read_json(props)
    if change == "source":
        prior = tmp_path / "missing"
    elif change == "manifest":
        manifest = read_json(prior / "manifest.json")
        manifest["layer"]["inputs"]["shorts"]["lines"][0] = "bad"
        atomic_json(prior / "manifest.json", manifest)
    elif change == "index":
        (prior / "frames.json").write_text("{}", encoding="utf8")
    elif change == "png":
        (prior / "frames/element-001.png").write_bytes(b"broken")
    elif change == "traversal":
        # frames.json のハッシュも書き換えた偽の記録。コピー元・先どちらにも外部パスを使わない。
        manifest = read_json(prior / "manifest.json")
        frames = read_json(prior / "frames.json")
        frames["frames"][1]["name"] = "../../outside.png"
        atomic_json(prior / "frames.json", frames)
        digest = sha256(prior / "frames.json")
        manifest["layer"]["frames_manifest"]["sha256"] = manifest["variants"]["frames"]["sha256"] = digest
        atomic_json(prior / "manifest.json", manifest)
    elif change == "duration":
        data["duration_frames"] += 1
    elif change == "beat":
        data["beats"]["frames"].append(8)
    elif change in ("timing", "overlap"):
        data["lines"][1]["start_frame"] = 8 if change == "timing" else 5
    elif change == "public":
        opts["public"] = prior / "frames"
    elif change == "size":
        data["width"] += 2
    elif change in ("entry", "renderer"):
        opts[change] = Path(__file__)
    elif change == "composition":
        opts["composition"] = "LyricLayer"
    elif change == "font":
        monkeypatch.setattr(shorts_reuse, "_font_inventory", lambda: "different")
    elif change == "browser":
        monkeypatch.setattr(layer, "browser_version", lambda _: "v2")
    elif change == "twice":
        opts["twice"] = True
    atomic_json(props, data)
    result = layer.run_render(props, reuse_from=prior, **opts)
    assert "incremental" not in result and result["frames"] == calls[-1] == data["duration_frames"]
    if change == "twice":
        assert calls == [18, 18, 18] and result["deterministic"] is True
    else:
        assert any("--reuse-from" in warning for warning in result["warnings"])
