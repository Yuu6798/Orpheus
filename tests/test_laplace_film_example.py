"""examples/laplace_film/run.py が、道具を正しい順に呼び、直した所から先だけを作り直すこと。描画はしない。"""

import hashlib
import json
import runpy
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ALL = ["build walk", "dance new", "run", "build doll", "shot", "laplace", "finish"]


def _fill(folder, names, *inputs):
    """入力が変わると中身も変わる、代わりの出力。"""
    folder.mkdir(parents=True)
    mark = hashlib.sha256(b"".join(Path(p).read_bytes() for p in inputs)).hexdigest()
    for name in names:
        (folder / name).write_text(f"{name} {mark}", encoding="utf-8")


class _Tools:
    def __init__(self):
        self.calls, self.argv, self.fail = [], [], None

    def __call__(self, argv, *, cwd, **options):
        assert argv[:4] == ["uv", "run", "--no-sync", "--project"]
        tool, args = argv[5], argv[6:]
        assert Path(argv[4]) == (ROOT if tool == "mv" else ROOT / "tools" / tool)
        said = {}
        if args[0] == "build":
            spec, out = map(Path, args[1:3])
            self.calls.append(f"build {spec.parent.name}")
            motion = json.loads(spec.read_text("utf-8")).get("files", {}).values()
            names = ["bind.npz", "model.npz", "poses.npz", "look.json", "materials.json"]
            _fill(out, names, spec, *(spec.parent / name for name in motion))
        elif args[:2] == ["dance", "new"]:
            self.calls.append("dance new")
            rest = [args[4]] + ([args[6]] if args[5] == "--sheet" else [])
            _fill(Path(args[2]), ["dance.json", "job.json", "bind.npz"], *rest)
        elif args[0] == "run":
            self.calls.append("run")
            _fill(Path(args[2]), ["target.npz"], *(Path(args[1]).parent / n for n in ("dance.json", "job.json")))
        elif args[0] == "shot":
            self.calls.append("shot")
            Path(args[2]).write_text(Path(args[1]).read_text("utf-8"), encoding="utf-8")
        elif args[0] == "laplace" and args[3] == "--frames":
            self.calls.append("look")
            _fill(Path(args[2]) / "frames_beauty", [f"{int(t):04d}.png" for t in args[4:]], args[1])
        elif args[0] == "laplace":
            self.calls.append("laplace")
            assert args[3] == "--proof"
            _fill(Path(args[2]), ["frames.json"], args[1], Path(args[1]).parent / "cameras.json")
            summary = dict(summary=dict(whole=16, proof=[]))
            (Path(args[2]) / "laplace.json").write_text(json.dumps(summary), encoding="utf-8")
        else:
            assert args[:2] == ["dance", "finish"]
            self.calls.append("finish")
            # frames.json の directory は、いまいる場所からの相対パスとして読まれる
            assert Path(cwd) == Path(args[2]).parent / "film"
            said = dict(ok=True)
        self.argv.append(args)
        failed = self.calls[-1] == self.fail
        return subprocess.CompletedProcess(argv, int(failed), "こわれた" if failed else json.dumps(said), "")


@pytest.fixture
def tools(monkeypatch):
    fake = _Tools()
    monkeypatch.setattr(subprocess, "run", fake)
    return fake


@pytest.fixture
def film(tools):
    run = runpy.run_path(str(ROOT / "examples/laplace_film/run.py"))["film"]

    def film(*args, **options):
        tools.calls.clear()
        tools.argv.clear()
        return run(*args, **options)

    return film


def test_the_tools_work_in_order_and_only_once(film, tools, tmp_path):
    out = tmp_path / "踊り"
    result = film(out)
    assert tools.calls == ALL
    assert result == dict(film=dict(ok=True), light=dict(whole=16, proof=[]), accepted=False)
    spec = json.loads((out / "doll/spec.json").read_text("utf-8"))
    assert spec["motion"] == {"file": "dance", "fps": [60, 1]} and spec["files"] == {"dance": "target.npz"}
    assert (out / "doll/target.npz").read_bytes() == (out / "motion/target.npz").read_bytes()
    assert "files" not in json.loads((out / "walk/spec.json").read_text("utf-8"))
    film(out)
    assert tools.calls == ["finish"]


@pytest.mark.parametrize("name, again", [
    ("dance/dance.json", ["run", "build doll", "shot", "laplace", "finish"]),
    ("shot.json", ["shot", "laplace", "finish"]),
    ("film.json", ["laplace", "finish"]),
    ("finish.json", ["finish"]),
])
def test_a_change_by_hand_is_kept_and_only_what_follows_is_made(film, tools, tmp_path, name, again):
    film(tmp_path)
    changed = (tmp_path / name).read_text("utf-8") + "\n"
    (tmp_path / name).write_text(changed, encoding="utf-8", newline="\n")
    film(tmp_path)
    assert tools.calls == again and (tmp_path / name).read_text("utf-8") == changed
    film(tmp_path, bpm=90, size=(1080, 1920), frames=30)  # 手で直した物は、ほかの指定でも書き換えない
    assert (tmp_path / name).read_text("utf-8") == changed


def test_a_look_first_and_the_whole_film_after(film, tools, tmp_path, capsys):
    film(tmp_path, frames=120)
    assert json.loads((tmp_path / "shot.json").read_text("utf-8"))["frames"] == 120
    film(tmp_path)
    assert tools.calls == ["shot", "laplace", "finish"]
    assert "frames" not in json.loads((tmp_path / "shot.json").read_text("utf-8"))
    assert "手で直してある" not in capsys.readouterr().err


def test_some_frames_are_looked_at_before_the_film(film, tools, tmp_path):
    seen = film(tmp_path, look=[1, 240])
    assert tools.calls == [*ALL[:5], "look"] and not (tmp_path / "video").exists()
    assert [Path(p).name for p in seen["look"]] == ["0001.png", "0240.png"] and seen["accepted"] is False
    film(tmp_path, look=[1, 240])
    assert tools.calls == []
    film(tmp_path, look=[360])
    assert tools.calls == ["look"] and not (tmp_path / "look/frames_beauty/0001.png").exists()
    film(tmp_path)
    assert tools.calls == ["laplace", "finish"]


def test_another_number_of_proofs_is_measured_anew(film, tools, tmp_path):
    film(tmp_path)
    film(tmp_path, proof=24)
    assert tools.calls == ["laplace", "finish"] and tools.argv[0][3:] == ["--proof", "24"]
    film(tmp_path, proof=24)
    assert tools.calls == ["finish"]


def test_another_sheet_and_a_song(film, tools, tmp_path):
    out, sheet, song = tmp_path / "out", tmp_path / "sheet.json", tmp_path / "Song.WAV"
    sheet.write_text("{}", encoding="utf-8")
    song.write_bytes(b"RIFF")
    film(out, sheet=sheet, song=song, offset=12.5)
    assert tools.argv[1][5:] == ["--sheet", str(sheet)]
    finish = json.loads((out / "finish.json").read_text("utf-8"))
    assert finish["audio"] == {"path": "song.wav", "offset_s": 12.5}
    assert (out / "song.wav").read_bytes() == b"RIFF"
    sheet.write_text("{ }", encoding="utf-8")
    film(out, sheet=sheet, song=song)
    assert tools.calls == ["dance new", "run", "build doll", "shot", "laplace", "finish"]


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
    assert (out / "song.wav").read_bytes() == b"mine" and "laplace" not in tools.calls  # 描く前に分かる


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
    for left in (tmp_path / "take").iterdir():  # 本物の道具は、途中で止まると何も残さない
        left.unlink()
    (tmp_path / "take").rmdir()
    film(tmp_path)
    assert tools.calls == ALL[3:]
