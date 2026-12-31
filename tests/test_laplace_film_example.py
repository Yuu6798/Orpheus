"""examples/laplace_film/run.py が、厳格ゲート込みで道具を正しい順に呼び、直した所から先だけを作り直すこと。"""

import hashlib
import json
import runpy
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ALL = [
    "build walk",
    "dance new",
    "run",
    "build doll",
    "contact",
    "shot",
    "preflight",
    "gate preflight",
    "laplace",
    "finish",
    "video_frames",
    "gate final",
]


def _fill(folder, names, *inputs):
    """入力が変わると中身も変わる、代わりの出力。"""
    folder.mkdir(parents=True, exist_ok=True)
    mark = hashlib.sha256(b"".join(Path(p).read_bytes() for p in inputs)).hexdigest()
    for name in names:
        (folder / name).write_text(f"{name} {mark}", encoding="utf-8")


class _Tools:
    def __init__(self):
        self.calls, self.argv, self.envs, self.fail = [], [], [], None
        self.override = {}

    def __call__(self, argv, *, cwd, env=None, **options):
        assert argv[:4] == ["uv", "run", "--no-sync", "--project"]
        tool, args = argv[5], argv[6:]
        assert Path(argv[4]) == (ROOT if tool in ("mv", "model3d") else ROOT / "tools" / tool)
        assert env is not None and env["ORPHEUS_AGENT"] == "0"
        said = {}
        if tool == "daedalus" and args[0] == "build":
            spec, out = map(Path, args[1:3])
            self.calls.append(f"build {spec.parent.name}")
            motion = json.loads(spec.read_text("utf-8")).get("files", {}).values()
            names = ["bind.npz", "model.npz", "poses.npz", "look.json", "materials.json"]
            _fill(out, names, spec, *(spec.parent / name for name in motion))
        elif tool == "daedalus" and args[0] == "contact":
            take, plan, out = map(Path, args[1:4])
            self.calls.append("contact")
            _fill(out, ["contact.json"], take / "poses.npz", plan)
            np.savez(out / "poses.npz", matrices=np.tile(np.eye(4), (546, 1, 1, 1)), fps=[60, 1], names=["bone"])
            np.savez(out / "cloth.npz", ids=[0], offsets=np.zeros((546, 1, 3)))
        elif tool == "daedalus" and args[0] == "preflight":
            take, out = map(Path, args[1:3])
            self.calls.append("preflight")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"schema_version": "daedalus-preflight/0.1", "status": "pass"}), encoding="utf-8")
        elif tool == "terpsichore" and args[:2] == ["dance", "new"]:
            self.calls.append("dance new")
            rest = [args[4]] + ([args[6]] if args[5] == "--sheet" else [])
            out = Path(args[2])
            _fill(out, ["bind.npz"], *rest)
            dance = Path(rest[1]).read_text("utf-8") if len(rest) == 2 else '{"title":"test"}'
            (out / "dance.json").write_text(dance, encoding="utf-8")
            (out / "job.json").write_text(
                json.dumps({"schema_version": "terpsichore-job/0.3", "inputs": {"dance": "dance.json", "bind": "bind.npz"}}),
                encoding="utf-8",
            )
        elif tool == "terpsichore" and args[0] == "run":
            self.calls.append("run")
            inputs = [Path(args[1]).parent / n for n in ("dance.json", "job.json")]
            prof = Path(args[1]).parent / "profile.json"
            if prof.is_file():
                inputs.append(prof)
            _fill(Path(args[2]), ["target.npz"], *inputs)
        elif tool == "aether" and args[0] == "shot":
            self.calls.append("shot")
            shot = Path(args[1]).read_text("utf-8")
            count = json.loads(shot).get("frames", 546)
            frames = [dict(T=i + 1) for i in range(count)]
            Path(args[2]).write_text(json.dumps(dict(frames=frames, shot=shot)), encoding="utf-8")
        elif tool == "aether" and args[0] == "laplace" and args[3] == "--frames":
            self.calls.append("look")
            _fill(Path(args[2]) / "frames_beauty", [f"{int(t):04d}.png" for t in args[4:]], args[1])
        elif tool == "aether" and args[0] == "laplace":
            self.calls.append("laplace")
            assert args[3] == "--proof"
            assert env is not None and "ORPHEUS_CAS_DIR" in env
            out = Path(args[2])
            out.mkdir()
            shutil.copyfile(Path(args[1]).parent / "cameras.json", out / "frames.json")
            summary = dict(summary=dict(whole=16, proof=[]))
            (Path(args[2]) / "laplace.json").write_text(json.dumps(summary), encoding="utf-8")
        elif tool == "mv" and args[:2] == ["gate", "preflight"]:
            self.calls.append("gate preflight")
            assert "--strict" in args
            said = dict(status="pass", technical_pass=True, accepted=False)
        elif tool == "mv" and args[:2] == ["dance", "finish"]:
            self.calls.append("finish")
            assert Path(cwd) == Path(args[2]).parent / "film"
            video_out = Path(args[4]) / "dance.mp4"
            video_out.parent.mkdir(parents=True, exist_ok=True)
            video_out.write_bytes(b"mp4")
            said = dict(ok=True, variants=dict(dance=dict(path=str(video_out), technical_pass=True)))
        elif tool == "model3d" and args[0] == "run":
            self.calls.append("video_frames")
            vf = Path(args[1]).parent / "video_frames.json"
            vf.write_text(json.dumps({"check": "video_frames", "pass": True}), encoding="utf-8")
            said = dict(status="succeeded", steps=dict(video_frames=dict(artifacts=dict(report=str(vf)))))
        else:
            assert tool == "mv" and args[:2] == ["gate", "final"]
            self.calls.append("gate final")
            assert "--strict" in args
            said = dict(status="pass")
        said = self.override.get(self.calls[-1], said)
        self.argv.append(args)
        self.envs.append(env)
        failed = self.calls[-1] == self.fail
        return subprocess.CompletedProcess(argv, int(failed), "こわれた" if failed else json.dumps(said), "")


@pytest.fixture
def tools():
    return _Tools()


@pytest.fixture
def film(tools, monkeypatch):
    run = runpy.run_path(str(ROOT / "examples/laplace_film/run.py"))["film"]
    # NumPy can call platform.machine() during a lazy import on Windows. Only intercept the example's commands.
    process = SimpleNamespace(run=tools, list2cmdline=subprocess.list2cmdline, PIPE=subprocess.PIPE)
    monkeypatch.setitem(run.__globals__, "subprocess", process)

    def film(*args, **options):
        tools.calls.clear()
        tools.argv.clear()
        tools.envs.clear()
        return run(*args, **options)

    return film


def test_the_tools_work_in_order_and_only_once(film, tools, tmp_path):
    out = tmp_path / "踊り"
    result = film(out)
    assert tools.calls == ALL
    assert result["light"] == dict(whole=16, proof=[]) and result["accepted"] is False
    assert result["gate"] == dict(preflight=dict(status="pass", technical_pass=True, accepted=False), final=dict(status="pass"))
    spec = json.loads((out / "doll/spec.json").read_text("utf-8"))
    assert spec["motion"] == {"file": "dance", "fps": [60, 1]} and spec["files"] == {"dance": "target.npz"}
    assert spec["rig"]["motion_limits"] is True and spec["recast"] is True
    job = json.loads((out / "dance/job.json").read_text("utf-8"))
    assert job["inputs"]["profile"] == "profile.json"
    assert json.loads((out / "dance/profile.json").read_text("utf-8")) == {"motion_limits": {}}
    assert (out / "doll/target.npz").read_bytes() == (out / "motion/target.npz").read_bytes()
    assert "files" not in json.loads((out / "walk/spec.json").read_text("utf-8"))
    film(out)
    assert tools.calls == ["finish", "video_frames", "gate final"]


@pytest.mark.parametrize("name, again", [
    ("dance/dance.json", ["run", "build doll", "contact", "shot", "preflight", "gate preflight", "laplace", "finish", "video_frames", "gate final"]),
    ("shot.json", ["shot", "preflight", "gate preflight", "laplace", "finish", "video_frames", "gate final"]),
    ("film.json", ["laplace", "finish", "video_frames", "gate final"]),
    ("finish.json", ["finish", "video_frames", "gate final"]),
])
def test_a_change_by_hand_is_kept_and_only_what_follows_is_made(film, tools, tmp_path, name, again):
    film(tmp_path)
    changed = (tmp_path / name).read_text("utf-8") + "\n"
    (tmp_path / name).write_text(changed, encoding="utf-8", newline="\n")
    film(tmp_path)
    assert tools.calls == again and (tmp_path / name).read_text("utf-8") == changed
    film(tmp_path, bpm=90, size=(1080, 1920), frames=30)
    assert (tmp_path / name).read_text("utf-8") == changed


def test_failed_preflight_gate_stops_before_laplace_painting(film, tools, tmp_path):
    tools.fail = "gate preflight"
    with pytest.raises(SystemExit, match="mv が止まりました（終了コード 1）。\nこわれた"):
        film(tmp_path)
    assert "laplace" not in tools.calls
    tools.fail = None
    film(tmp_path)
    assert tools.calls == ALL[6:]


def test_a_look_first_and_the_whole_film_after(film, tools, tmp_path, capsys):
    film(tmp_path, frames=120)
    assert json.loads((tmp_path / "shot.json").read_text("utf-8"))["frames"] == 120
    film(tmp_path)
    assert tools.calls == ["shot", "preflight", "gate preflight", "laplace", "finish", "video_frames", "gate final"]
    assert "frames" not in json.loads((tmp_path / "shot.json").read_text("utf-8"))
    assert "手で直してある" not in capsys.readouterr().err


def test_some_frames_are_looked_at_before_the_film(film, tools, tmp_path):
    seen = film(tmp_path, look=[1, 240])
    assert tools.calls == [*ALL[:6], "look"] and not (tmp_path / "video").exists()
    assert [Path(p).name for p in seen["look"]] == ["0001.png", "0240.png"] and seen["accepted"] is False
    film(tmp_path, look=[1, 240])
    assert tools.calls == []
    film(tmp_path, look=[360])
    assert tools.calls == ["look"] and not (tmp_path / "look/frames_beauty/0001.png").exists()
    film(tmp_path)
    assert tools.calls == ["preflight", "gate preflight", "laplace", "finish", "video_frames", "gate final"]


def test_another_number_of_proofs_is_measured_anew(film, tools, tmp_path):
    film(tmp_path)
    film(tmp_path, proof=24)
    assert tools.calls == ["laplace", "finish", "video_frames", "gate final"] and tools.argv[0][3:] == ["--proof", "24"]
    film(tmp_path, proof=24)
    assert tools.calls == ["finish", "video_frames", "gate final"]


def test_another_sheet_and_a_song(film, tools, tmp_path):
    out, sheet, song = tmp_path / "out", tmp_path / "sheet.json", tmp_path / "Song.WAV"
    sheet.write_text("{}", encoding="utf-8")
    song.write_bytes(b"RIFF")
    film(out, sheet=sheet, song=song, offset=12.5)
    assert tools.argv[1][5:] == ["--sheet", str(sheet)]
    assert "--no-audio" not in tools.argv[-1]
    finish = json.loads((out / "finish.json").read_text("utf-8"))
    assert finish["audio"] == {"path": "song.wav", "offset_s": 12.5}
    assert (out / "song.wav").read_bytes() == b"RIFF"
    sheet.write_text("{ }", encoding="utf-8")
    film(out, sheet=sheet, song=song)
    assert tools.calls == ALL[1:]


def test_a_song_that_is_there_already_is_used_where_it_is(film, tools, tmp_path):
    song = tmp_path / "My Song.WAV"
    song.write_bytes(b"RIFF")
    film(tmp_path, song=song)
    assert json.loads((tmp_path / "finish.json").read_text("utf-8"))["audio"]["path"] == "My Song.WAV"
    assert song.read_bytes() == b"RIFF" and not (tmp_path / "song.wav").exists()


def test_another_song_of_that_name_is_not_overwritten(film, tools, tmp_path):
    out, song = tmp_path / "out", tmp_path / "new.wav"
    song.write_bytes(b"new")
    out.mkdir()
    (out / "song.wav").write_bytes(b"mine")
    with pytest.raises(SystemExit, match="上書きしません"):
        film(out, song=song)
    assert (out / "song.wav").read_bytes() == b"mine" and "laplace" not in tools.calls


def test_what_others_made_is_left_alone(film, tools, tmp_path):
    (tmp_path / "film").mkdir()
    (tmp_path / "film/mine.png").write_bytes(b"1")
    with pytest.raises(SystemExit, match="上書きしません"):
        film(tmp_path)
    assert (tmp_path / "film/mine.png").read_bytes() == b"1"


def test_a_tool_that_fails_stops_the_film_and_is_run_again(film, tools, tmp_path):
    tools.fail = "build doll"
    with pytest.raises(SystemExit, match="daedalus が止まりました（終了コード 1）。\nこわれた"):
        film(tmp_path)
    assert tools.calls == ALL[:4]
    tools.fail = None
    assert (tmp_path / "take").is_dir()
    film(tmp_path)
    assert tools.calls == ALL[3:]


def test_strict_gates_use_the_same_window_and_the_final_receipt(film, tools, tmp_path):
    assert subprocess.run is not tools
    film(tmp_path, frames=7)
    assert tools.calls == ALL
    walk, _, _, doll, contact, _, pre, check, paint, _, vf, final = tools.argv
    for args, sub in ((walk, "walk"), (doll, "doll"), (contact, "grids")):
        assert Path(args[-1] if sub != "grids" else args[args.index("--cache") + 1]) == tmp_path / "ledger" / sub
    assert contact[-2:] == ["--max-deg-s", "2160"]
    assert tools.envs[8]["ORPHEUS_CAS_DIR"] == str(tmp_path / "cas")
    assert paint[0] == "laplace" and "--no-audio" in final
    for flag in ("--camera", "--poses", "--cloth", "--beats", "--keys", "--surface-plan"):
        assert pre[pre.index(flag) + 1] == check[check.index(flag) + 1]
    assert Path(check[check.index("--take") + 1]) == tmp_path / "take"
    folder = tmp_path / "gate_preflight"
    for name, key in (("poses", "matrices"), ("cloth", "offsets")):
        path = Path(pre[pre.index(f"--{name}") + 1])
        assert path == folder / f"{name}_window.npz"
        with np.load(path) as part, np.load(tmp_path / "contact" / f"{name}.npz") as whole:
            assert len(whole[key]) == 546 and len(part[key]) == 7
            for field in whole.files:
                np.testing.assert_array_equal(part[field], whole[field][:7] if field == key else whole[field])
    assert json.loads((folder / "keys.json").read_text("utf-8")) == {"keys": list(range(7))}
    assert json.loads((folder / "beats.json").read_text("utf-8")) == {"frames": [0], "accent_frames": [0]}
    recipe = json.loads(Path(vf[1]).read_text("utf-8"))
    assert recipe["steps"][0]["parameters"] == {"strict": True, "count": 7, "offset": 2}
    assert Path(final[final.index("--show") + 1]) == tmp_path / "film/laplace.json"
    assert Path(final[final.index("--video-frames") + 1]).name == "video_frames.json"


@pytest.mark.parametrize("stage, reply", [
    ("gate preflight", {"status": "incomplete", "technical_pass": False, "accepted": False}),
    ("gate preflight", {"status": "pass", "technical_pass": True, "accepted": True}),
    ("finish", {"variants": {}}),
    ("video_frames", {"status": "needs_review"}),
    ("gate final", {"status": "incomplete"}),
])
def test_zero_exit_alone_cannot_pass_a_gate(film, tools, tmp_path, stage, reply):
    tools.override[stage] = reply
    with pytest.raises(SystemExit):
        film(tmp_path)
    assert tools.calls == ALL[: ALL.index(stage) + 1]


@pytest.mark.parametrize("name, field", [("film.json", "poses"), ("film.json", "cameras"), ("finish.json", "frames")])
def test_strict_inputs_cannot_be_redirected_by_a_hand_edit(film, tools, tmp_path, name, field):
    film(tmp_path)
    path = tmp_path / name
    changed = dict(json.loads(path.read_text("utf-8")), **{field: "unchecked"})
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(SystemExit, match="検査対象"):
        film(tmp_path)
    assert tools.calls == [] and json.loads(path.read_text("utf-8")) == changed


def test_changed_preflight_receipt_is_not_reused(film, tools, tmp_path):
    film(tmp_path)
    (tmp_path / "gate_preflight/gate_summary.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="上書きしません"):
        film(tmp_path)
    assert not tools.calls


def test_explicit_opt_out_and_user_owned_final_folder(film, tools, tmp_path):
    mine = tmp_path / "gate_final/mine.txt"
    mine.parent.mkdir()
    mine.write_text("keep", encoding="utf-8")
    result = film(tmp_path, gate=False)
    assert tools.calls == ALL[:6] + ["laplace", "finish"] and "gate" not in result
    assert result["accepted"] is False
    with pytest.raises(SystemExit, match="上書きしません"):
        film(tmp_path)
    assert mine.read_text("utf-8") == "keep"


def test_the_window_cannot_be_longer_than_the_take(film, tools, tmp_path):
    with pytest.raises(SystemExit, match="546 コマ"):
        film(tmp_path, frames=547)
    assert tools.calls == ALL[:6]
