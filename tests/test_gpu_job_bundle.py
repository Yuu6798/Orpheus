"""実ジョブの契約・束・秘密の検査・出力の検査。通信も起動もしない。"""

import hashlib
import json
import os
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "gpu_job"
sys.path.insert(0, str(TOOL))

from gpujob import agent, bundle, checks, contract, guard  # noqa: E402
from gpujob.agent import JobError  # noqa: E402

KEY = "k" * 40


def spec(**changes):
    doc = {"schema_version": "gpu-job/0.1", "name": "small", "command": ["{python}", "{inputs}/job.py"],
           "inputs": [{"source": "src", "path": "src"}], "outputs": [{"path": "out.bin", "type": "file", "max_bytes": 1000}],
           "limits": {"max_input_bytes": 10_000_000, "max_output_bytes": 1000, "run_seconds": 30}}
    return {**doc, **changes}


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv(bundle.KEY_ENV, raising=False)


@pytest.fixture
def make(tmp_path):
    def build(files, **changes):
        for name, data in files.items():
            path = tmp_path / "src" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        path = tmp_path / "job.json"
        path.write_text(json.dumps(spec(**changes)), encoding="utf-8")
        return path
    return build


def test_contract_fills_defaults_and_stays_stable_after_removing_sources():
    full = contract.check(spec(gpu={"types": ["A"]}, image="docker.io/x/y@sha256:" + "a" * 64))
    assert full["limits"]["setup_seconds"] == 1200 and full["retry"] == {"max_attempts": 1, "on": [], "wait_seconds": 30}
    remote = contract.for_remote(full)
    assert remote["inputs"] == ["src"] and contract.check_remote(remote) == remote


@pytest.mark.parametrize("change", [
    {"schema_version": "gpu-job/0.2"}, {"surprise": 1}, {"command": []}, {"name": "Bad Name"},
    {"image": "ubuntu:latest"}, {"image": "ubuntu"},                                    # digest で固定していない
    {"env": {"A": "x"}, "secret_env": ["A"]}, {"env": {"JOB_INPUTS": "x"}},
    {"outputs": [{"path": "../x", "type": "file", "max_bytes": 1}]},
    {"outputs": [{"path": "a", "type": "file"}]},                                       # 上限が無い
    {"outputs": [{"path": "a", "type": "file", "max_bytes": 1, "format": "psd"}]},
    {"outputs": [{"path": "a", "type": "dir", "max_bytes": 1}, {"path": "A", "type": "dir", "max_bytes": 1}]},
    {"outputs": [{"path": "a", "type": "dir", "max_bytes": 1}, {"path": "a/b", "type": "file", "max_bytes": 1}]},
    {"limits": {"max_input_bytes": 1, "max_output_bytes": 1}},
    {"limits": {"max_input_bytes": 1, "max_output_bytes": 1, "run_seconds": True}},
    {"limits": {"max_input_bytes": 1, "max_output_bytes": 1, "run_seconds": 1, "max_cost": -1}},
    {"retry": {"on": ["completed"]}}, {"retry": {"max_attempts": 6}}, {"gpu": {"types": ["A"], "count": 0}},
])
def test_contract_rejects(change):
    with pytest.raises(JobError):
        contract.check(spec(**change))


@pytest.mark.parametrize("name", ["", "/a", "a//b", "a/../b", "a\\b", "C:/a", "a.", "a ", "nul", "x/COM1.txt", "a\nb", "か\u3099", "a" * 241])
def test_unsafe_names(name):
    with pytest.raises(JobError):
        agent.safe_path(name)


def test_names_directories_and_empty_things_survive_the_round_trip(make, tmp_path):
    files = {"深い/場所/絵 1.png": b"a" * 70_000, "empty.bin": b"", "z.txt": b"end", **{f"many/{i:04d}.txt": b"%d" % i for i in range(300)}}
    path = make(files)
    (tmp_path / "src" / "空").mkdir()
    made = bundle.pack(path, tmp_path / "job", part_bytes=4096)
    assert made.doc["dirs"] == ["src/空"] and len(made.doc["files"]) == 303 and len(made.doc["parts"]) == 18
    assert str(tmp_path) not in made.raw.decode()  # 手元のパスは入らない
    made.check_payload()
    agent.unpack_blob(made.doc["files"], made.doc["parts"], made.parts, tmp_path / "back")
    assert {p.relative_to(tmp_path / "back" / "src").as_posix(): p.read_bytes()
            for p in (tmp_path / "back").rglob("*") if p.is_file()} == files


@pytest.mark.parametrize("last", [b"", b"x"])
@pytest.mark.parametrize("first", [b"", b"12345678", b"1234567"])
def test_part_boundaries(tmp_path, first, last):
    (tmp_path / "a").write_bytes(first)
    (tmp_path / "b").write_bytes(last)
    (tmp_path / "p").mkdir()
    files, parts = agent.pack_blob([("a", tmp_path / "a"), ("b", tmp_path / "b")], tmp_path / "p", 4)
    assert sum(p["bytes"] for p in parts) == len(first + last) and all(p["bytes"] for p in parts)
    assert len(list((tmp_path / "p").iterdir())) == len(parts)
    agent.unpack_blob(files, parts, tmp_path / "p", tmp_path / "out")
    assert (tmp_path / "out" / "a").read_bytes() == first and (tmp_path / "out" / "b").read_bytes() == last


def test_input_limit_and_missing_source(make, tmp_path):
    for change in ({"limits": {"max_input_bytes": 2, "max_output_bytes": 1, "run_seconds": 1}}, {"inputs": [{"source": "no", "path": "a"}]}):
        with pytest.raises(JobError):
            bundle.pack(make({"a": b"123"}, **change), tmp_path / "job")
        assert not (tmp_path / "job").exists() and not list(tmp_path.glob(".gpujob-*"))


def test_links_are_refused(make, tmp_path):
    path = make({"a": b"1"})
    try:
        (tmp_path / "src" / "link").symlink_to(tmp_path / "src" / "a")
    except OSError:
        if os.name != "nt":
            raise
        import _winapi  # 権限の要らないジャンクションで同じ検査を通す
        _winapi.CreateJunction(str(tmp_path), str(tmp_path / "src" / "link"))
    with pytest.raises(JobError, match="リンク"):
        bundle.pack(path, tmp_path / "job")


def test_tampering_is_found_with_a_signature(make, tmp_path, monkeypatch):
    monkeypatch.setenv(bundle.KEY_ENV, KEY)
    made = bundle.pack(make({"a": b"payload"}), tmp_path / "job")
    assert made.signed and bundle.Bundle(tmp_path / "job").digest == made.digest
    monkeypatch.setenv(bundle.KEY_ENV, "x" * 40)
    with pytest.raises(JobError, match="署名"):
        bundle.Bundle(tmp_path / "job")
    monkeypatch.delenv(bundle.KEY_ENV)
    with pytest.raises(JobError, match="鍵がありません"):
        bundle.Bundle(tmp_path / "job")
    monkeypatch.setenv(bundle.KEY_ENV, KEY)
    # 一覧と断片の両方を、つじつまが合うように書き換えても署名で見つかる
    doc = json.loads(made.raw)
    doc["contract"]["command"] = ["evil"]
    (tmp_path / "job" / "manifest.json").write_bytes(agent.encode(doc))
    with pytest.raises(JobError, match="署名"):
        bundle.Bundle(tmp_path / "job")
    doc["signed"] = False  # 署名を外した束に見せかけても、署名ファイルが残っていれば断る
    (tmp_path / "job" / "manifest.json").write_bytes(agent.encode(doc))
    with pytest.raises(JobError, match="署名の有無"):
        bundle.Bundle(tmp_path / "job")


def test_changed_part_is_found(make, tmp_path):
    made = bundle.pack(make({"a": b"payload"}), tmp_path / "job")
    (made.parts / "00000.part").write_bytes(b"PAYLOAD")
    with pytest.raises(JobError, match="書き換わ"):
        bundle.Bundle(tmp_path / "job").check_payload()


FAKE_TOKEN = b"hf_" + b"A1b2C3d4E5" * 3


@pytest.mark.parametrize("files", [
    {"note.txt": b" " * (agent.CHUNK - 10) + FAKE_TOKEN}, {"cert.pem": b"x"}, {"a/.env": b"x"}, {"id_rsa": b"x"},
    {"k": b"-----BEGIN OPENSSH " + b"PRIVATE KEY-----"}, {"url": b"https://x/y?a=1&X-Amz-Signature=" + b"0" * 64},
])
def test_secret_shapes_stop_the_pack(make, tmp_path, files):
    path = make(files)
    with pytest.raises(JobError, match="秘密の値らしい") as error:
        bundle.pack(path, tmp_path / "job")
    assert FAKE_TOKEN.decode() not in str(error.value) and not (tmp_path / "job").exists()
    name = "src/" + next(iter(files))
    made = bundle.pack(path, tmp_path / "job", allowed=[name])  # 人が確かめた名前だけを通し、記録に残す
    assert made.doc["accepted_suspects"] == [name]


def test_real_environment_values_are_never_allowed(make, tmp_path, monkeypatch):
    monkeypatch.setenv("MY_SERVICE_TOKEN", "plain-looking-value")
    path = make({"config.txt": b"token=plain-looking-value"})
    with pytest.raises(JobError, match="MY_SERVICE_TOKEN") as error:
        bundle.pack(path, tmp_path / "job", allowed=["src/config.txt"])
    assert "plain-looking-value" not in str(error.value)
    with pytest.raises(JobError, match="契約"):
        bundle.pack(make({"config.txt": b"ok"}, env={"X": "plain-looking-value"}), tmp_path / "job")


def test_ordinary_names_and_data_are_not_suspects():
    watch = guard.Guard()
    for name in ("a/environment.json", ".env.example", "keyframes/key_01.png", "monkey.txt"):
        watch.path(name)
    watch.block("noise", 0, hashlib.sha512(b"seed").digest() * 5000)
    assert not watch.problems()


@pytest.mark.parametrize("size", [1, 2, 3, 7, 100])
def test_redaction_across_reads(size):
    text = b"start sk-secret-value sk-secre sk-secret-valuesk-secret-value end\xff"
    hide = agent.Redactor(["sk-secret-value", "secret"])
    got = b"".join(hide.feed(text[i:i + size]) for i in range(0, len(text), size)) + hide.feed(b"", last=True)
    assert got == b"start *** sk-secre ****** end\xff"
    # 途中まで似ているだけの文字は、次が来た時点で必ず出る
    assert agent.Redactor(["abcdef"]).feed(b"xyz") == b"xyz"


def test_model3d_receipt_must_match_the_packed_input(make, tmp_path):
    pytest.importorskip("model3d")
    path = make({"mesh.bin": b"mesh"})
    file = tmp_path / "src" / "mesh.bin"
    doc = {"schema_version": "model3d-handoff/0.1", "created_at": "2026-01-01T00:00:00Z", "run_id": "example", "run_dir": str(tmp_path),
           "run_status": "succeeded", "recipe": {"name": "example", "sha256": "a" * 64}, "environment": {}, "adopted": None,
           "artifact": {"name": "mesh", "step": "make", "path": str(file.resolve()), "bytes": 4,
                        "sha256": hashlib.sha256(b"mesh").hexdigest()}}
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps(doc), encoding="utf-8")
    assert bundle.pack(path, tmp_path / "job", receipts=[receipt]).doc["handoff"] == ["src/mesh.bin"]
    file.write_bytes(b"MESH")
    with pytest.raises(JobError, match="控え"):
        bundle.pack(path, tmp_path / "job2", receipts=[receipt])


def test_output_rules(tmp_path):
    rules = contract.check(spec(outputs=[
        {"path": "a", "type": "dir", "max_bytes": 10, "min_files": 2, "max_files": 3, "suffixes": [".PNG"]},
        {"path": "b.json", "type": "file", "max_bytes": 5}, {"path": "c", "type": "file", "max_bytes": 5, "required": False}]))["outputs"]
    top = tmp_path / "o"
    (top / "a").mkdir(parents=True)

    def problems(limit=100):
        return agent.select_outputs(rules, top, limit)[2]

    assert len(problems()) == 2  # a も b も無い
    (top / "a" / "1.png").write_bytes(b"1")
    (top / "b.json").write_bytes(b"{}")
    assert problems() == ["a: 1 ファイルで、2〜3 の範囲外です"]
    (top / "a" / "2.PNG").write_bytes(b"22")
    (top / "extra.log").write_bytes(b"x")
    chosen, extra, bad = agent.select_outputs(rules, top, 100)
    assert [n for n, _ in chosen] == ["a/1.png", "a/2.PNG", "b.json"] and extra == ["extra.log"] and not bad
    assert problems(limit=4) and not problems(limit=5)
    (top / "a" / "3.txt").write_bytes(b"")
    assert len(problems()) == 2  # 空のファイルと、拡張子
    (top / "a" / "3.txt").unlink()
    (top / "b.json").write_bytes(b"123456")
    assert "上限" in problems()[0]


def test_format_checks_find_truncated_files(tmp_path):
    def box(name, data=b""):
        return struct.pack(">I", 8 + len(data)) + name + data
    glb = b"glTF" + struct.pack("<II", 2, 12)
    npz, npy = tmp_path / "x.npz", tmp_path / "x.npy"
    np.savez(npz, a=np.arange(20))
    np.save(npy, np.arange(20, dtype=np.float32).reshape(4, 5))
    good = {"mp4": box(b"ftyp", b"isom") + box(b"moov") + box(b"mdat", b"1" * 100),
            "png": b"\x89PNG\r\n\x1a\n" + b"0" * 100 + b"IEND\xaeB`\x82", "glb": glb, "json": b'{"a": 1}',
            "wav": b"RIFF" + struct.pack("<I", 40) + b"WAVE" + b"0" * 36, "jpeg": b"\xff\xd8\xff" + b"0" * 90 + b"\xff\xd9",
            "npz": npz.read_bytes(), "npy": npy.read_bytes(), "gif": b"GIF89a00;"}
    for kind, data in good.items():
        path = tmp_path / f"f.{kind}"
        path.write_bytes(data)
        checks.check_format(path, kind)
        for broken in (data[:-3], b"", b"\0" * len(data)):
            path.write_bytes(broken)
            with pytest.raises(JobError):
                checks.check_format(path, kind)


def test_an_array_must_hold_all_the_values_its_header_declares(tmp_path):
    path, packed = tmp_path / "a.npy", tmp_path / "a.npz"
    record = np.dtype([("name", "<U5"), ("at", "<f4", (3,)), ("on", "?")], align=True)
    arrays = [np.zeros((3, 4), dtype) for dtype in ("?", "u1", ">i2", "f2", "c16", "S7", "U3", "M8[ns]", "V6", record)]
    for array in [*arrays, np.array(5.0), np.zeros((0, 9)), np.asfortranarray(np.ones((5, 2)))]:
        np.save(path, array)
        checks.check_format(path, "npy")
        whole = path.read_bytes()
        for cut in (6, 9, 40, len(whole) - 1):
            path.write_bytes(whole[:cut])
            with pytest.raises(JobError):
                checks.check_format(path, "npy")
            with zipfile.ZipFile(packed, "w") as out:      # zip としては正しくても、中の配列が切れている
                out.writestr("a.npy", whole[:cut])
            with pytest.raises(JobError):
                checks.check_format(packed, "npz")
    np.save(path, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    checks.check_format(path, "npy")
    for version in ((2, 0), (3, 0)):
        with open(path, "wb") as stream:
            np.lib.format.write_array(stream, np.arange(9), version=version)
        checks.check_format(path, "npy")


def test_example_contract_is_valid():
    contract.check(json.loads((TOOL / "example_job" / "job.json").read_text(encoding="utf-8")))
