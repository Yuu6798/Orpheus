"""カタログで「通信も外部プロセスも使わない」と宣言した命令を、両方をふさいだまま動かす。"""
import platform
import shutil
import socket
import subprocess
from pathlib import Path

import pytest

from mv_pipeline import cli
from mv_pipeline.io import atomic_json, read_json
from orpheus_catalog.capability_catalog import MV_RUNTIME


@pytest.fixture(scope="module")
def material(tmp_path_factory):
    """準備は制限の外で行う（合成例の音源の正規化に FFmpeg を使うため）。"""
    from mv_pipeline.demo import create
    from mv_pipeline.gate import demo as gate_demo
    platform.uname()        # Windows の標準ライブラリーは OS の版を 1 度だけ ver で調べる。命令の動作ではないので先に済ませる
    root = tmp_path_factory.mktemp("effects")
    project = create(root / "song", 320, 180)
    gate_demo.create(root / "gate")
    raw = read_json(project / "work/analysis.raw.json")
    atomic_json(root / "alignment.json", {
        "audio_sha256": raw["audio"]["sha256"], "offset_s": 0.0, "tool": {"name": "test", "version": "1", "model": None},
        "lyrics": [{"id": "lyric-001", "text": "窓の向こうへ", "start_s": 0.8, "end_s": 3.0}]})
    shutil.copy(Path(__file__).resolve().parents[1] / "examples/lipsync/words.json", root / "words.json")
    (root / "lyrics.txt").write_text("窓の向こうへ\n声をつないで\n", encoding="utf-8")
    return root


@pytest.fixture
def isolated(monkeypatch):
    """使おうとした回を数える。CLI が例外を受け止めて続けても、記録で分かる。"""
    used = []

    def refuse(*args, **kwargs):
        used.append(args[1:2])
        raise AssertionError("宣言に無い通信か外部プロセスを使いました")

    monkeypatch.setattr(subprocess.Popen, "__init__", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "bind", refuse)
    return used


CASES = {
    ("validate",): ["validate", "song"],
    ("status",): ["status", "song"],
    ("confirm-assets",): ["confirm-assets", "song"],
    ("export-brief",): ["export-brief", "song"],
    ("import-alignment",): ["import-alignment", "song", "alignment.json"],
    ("update-lyrics",): ["update-lyrics", "song", "lyrics.txt"],
    ("workflow", "plan"): ["workflow", "plan", "song", "--purpose", "lyric-mv"],
    ("workflow", "omit"): ["workflow", "omit", "song/workflow.json", "beats", "--reason", "自由拍"],
    ("workflow", "restore"): ["workflow", "restore", "song/workflow.json", "beats"],
    ("mora-draft",): ["mora-draft", "words.json", "--audio", "gate/vocals.wav", "--out", "mora"],
    ("gate", "demo"): ["gate", "demo", "gate-again"],
    ("gate", "voice"): ["gate", "voice", "gate/vocals.wav", "--from", "0", "--to", "3"],
    ("gate", "notes"): ["gate", "notes", "gate/vocals.wav", "--from", "0", "--to", "2"],
    ("gate", "repeat"): ["gate", "repeat", "gate/vocals.wav", "--ref", "0", "1", "--search", "2", "5"],
    ("fx", "demo"): ["fx", "demo", "fxdemo", "--width", "160", "--height", "90", "--duration", "1"],
    ("fx", "guides"): ["fx", "guides", "fxdemo/base.png", "--out", "guides.jpg"],
}


def test_the_whole_isolated_route(material, isolated, monkeypatch, capsys):
    """宣言した順に、実際の CLI を 1 本ずつ通す。"""
    monkeypatch.chdir(material)
    for path, argv in CASES.items():
        runtime = MV_RUNTIME[path]
        assert runtime.get("external_process", "never") in ("never", "opt-in"), path      # opt-in は、渡した材料しだい
        assert cli.main(argv) == 0, (path, capsys.readouterr().err[-600:])
        assert not isolated, (path, isolated)


def test_the_block_would_notice_a_program(material, isolated):
    """この検査自体が効いていること: FFmpeg を使う命令は同じ条件で止まる。"""
    assert MV_RUNTIME[("audio", "features")]["external_process"] == "always"
    assert cli.main(["audio", "features", str(material / "gate/vocals.wav")]) != 0 and isolated
