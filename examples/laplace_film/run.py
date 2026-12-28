"""From a dance sheet to a finished film, all of it computed. No Blender, no image model, no motion capture.

    uv run --no-sync python examples/laplace_film/run.py projects/laplace-film

Five tools work one after the other, each in its own environment, and pass files only:

    terpsichore      the sheet, beat by beat       -> where every bone is
    daedalus         tables and formulas           -> a doll with a skeleton, and all that swings on it
    aether shot      a few words about the camera  -> the camera of every frame
    aether laplace   the doll, the camera, a place -> the frames
    mv dance finish  the frames and a song         -> the video

What has been made from the same files is not made again. Change dance/dance.json, shot.json or film.json in the
output folder and run the same line once more: only what follows from the change is computed. These three are yours:
once changed by hand they are never written again.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOLL = ROOT / "tools/daedalus/examples"
CAMERA = [  # u: from the first frame (0) to the last (1)
    dict(u=0, framing="full", yaw_deg=-24, pitch_deg=4, lens_mm=50, margin_top=0.2, margin_bottom=0.14),
    dict(u=0.35, framing="full", yaw_deg=16, pitch_deg=6, lens_mm=50, margin_top=0.18, margin_bottom=0.14),
    dict(u=0.62, framing="full", yaw_deg=-10, pitch_deg=7, lens_mm=50, margin_top=0.18, margin_bottom=0.14),
    dict(u=1, framing="knee", yaw_deg=6, pitch_deg=3, lens_mm=60, margin_top=0.16, margin_bottom=0.04),
]


def call(tool, *args, cwd=ROOT):
    """One command of a tool, in the environment of that tool."""
    project = ROOT if tool == "mv" else ROOT / "tools" / tool
    argv = ["uv", "run", "--no-sync", "--project", str(project), tool, *map(str, args)]
    print("$", subprocess.list2cmdline(argv), file=sys.stderr, flush=True)
    done = subprocess.run(argv, cwd=cwd, stdout=subprocess.PIPE, text=True, encoding="utf-8")
    if done.returncode:
        raise SystemExit(f"{tool} が止まりました（終了コード {done.returncode}）。\n{done.stdout[-2000:]}")
    return done.stdout


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def seal(*files):
    """What is in some files. A folder stands for all files in it."""
    found = [(f, p) for f in files for p in (sorted(f.rglob("*")) if f.is_dir() else [f]) if p.is_file()]
    return {p.relative_to(f.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for f, p in found}


class Steps:
    """What has been made here, and from what."""

    def __init__(self, out):
        self.out, self.note = out, out / "steps.json"
        self.made = json.loads(self.note.read_text("utf-8")) if self.note.is_file() else {}

    def _make(self, target, make, said):
        if target.exists():
            shutil.rmtree(target) if target.is_dir() else target.unlink()
        make(target)
        self.made[target.name] = said()
        write(self.note, self.made)
        return target

    def __call__(self, name, inputs, make, **words):
        """make fills the file or folder name, unless it is there already and comes from the same inputs and words."""
        target, now = self.out / name, seal(*inputs) | words
        if target.exists():
            if self.made.get(name) == now:
                return target
            if name not in self.made:
                raise SystemExit(f"この台本が作った物ではないので、上書きしません: {target}")
        return self._make(target, make, lambda: now)

    def start(self, name, asked, make):
        """Something to start from. It is written anew when other things are asked for, but only as long as nobody
        has changed it: from then on it is the user's."""
        target, before = self.out / name, self.made.get(name, {})
        if target.exists():
            if before.get("asked") == asked:
                return target
            if before.get("content") != seal(target):
                print(f"手で直してあるので、そのまま使います: {target}", file=sys.stderr, flush=True)
                return target
        return self._make(target, make, lambda: dict(asked=asked, content=seal(target)))


def doll(folder, dance=None):
    """The files of the example doll of Daedalus. dance: a target.npz of Terpsichore, instead of its own walk."""
    folder.mkdir()
    spec = json.loads((DOLL / "move_spec.json").read_text("utf-8"))
    shutil.copyfile(DOLL / spec["recipe"], folder / spec["recipe"])
    if dance:
        shutil.copyfile(dance, folder / "target.npz")
        spec["files"] = {"dance": "target.npz"}
        spec["motion"] = {"file": "dance", "fps": [60, 1]}
    write(folder / "spec.json", spec)


def film(out, bpm=120.0, sheet=None, song=None, offset=0.0, size=(540, 960), frames=None, proof=4, look=None):
    out.mkdir(parents=True, exist_ok=True)
    step = Steps(out)

    # The bones that the sheet is for. The doll walks here, nobody looks at it.
    walk = step("walk", [], doll)
    plain = step("plain", [walk], lambda to: call("daedalus", "build", walk / "spec.json", to))
    bones = plain / "bind.npz"

    words = ("--sheet", sheet) if sheet else ("--bpm", bpm)
    asked = dict(bones=seal(bones), sheet=seal(sheet) if sheet else bpm)
    dance = step.start("dance", asked, lambda to: call("terpsichore", "dance", "new", to, "--bind", bones, *words))
    job = [dance / "dance.json", dance / "job.json", dance / "bind.npz"]
    motion = step("motion", job, lambda to: call("terpsichore", "run", dance / "job.json", to))

    dancer = step("doll", [motion / "target.npz"], lambda to: doll(to, motion / "target.npz"))
    take = step("take", [dancer], lambda to: call("daedalus", "build", dancer / "spec.json", to))

    length = {"frames": frames} if frames else {"duration_s": 3600}  # as long as the dance at most
    words = dict(schema_version="aether-shot/0.1", take="take", resolution=list(size), **length,
                 ease="smootherstep", follow={"bone": "Hips", "smooth_s": 0.5}, keys=CAMERA)
    shot = step.start("shot.json", dict(size=list(size), frames=frames), lambda to: write(to, words))
    place = step.start("film.json", {}, lambda to: write(
        to, dict(schema_version="aether-laplace/0.1", take="take", cameras="cameras.json")))
    cameras = step("cameras.json", [shot, take], lambda to: call("aether", "shot", shot, to))
    scene = [place, cameras, take]
    if look:
        some = step("look", scene, lambda to: call("aether", "laplace", place, to, "--frames", *look), frames=look)
        return dict(look=[str(p) for p in sorted((some / "frames_beauty").glob("*.png"))], accepted=False)

    # All that may be refused comes before the painting, which takes long.
    sound = {}
    if song:
        name = f"song{song.suffix.lower()}"
        copy = song if song.parent == out else step(name, [song], lambda to: shutil.copyfile(song, to))
        sound = {"audio": {"path": copy.name, "offset_s": offset}}
    words = dict(schema_version="dance-finish/0.1", frames="film/frames.json", output={"crf": 16}, **sound)
    finish = step.start("finish.json", sound, lambda to: write(to, words))
    pictures = step("film", scene, lambda to: call("aether", "laplace", place, to, "--proof", proof), proof=proof)
    said = call("mv", "dance", "finish", finish, "--out", out / "video", cwd=pictures)
    summary = json.loads((pictures / "laplace.json").read_text("utf-8"))["summary"]
    return dict(film=json.loads(said), light=summary, accepted=False)


def main():
    parser = argparse.ArgumentParser(description="譜面から、計算だけで動画を 1 本描く")
    parser.add_argument("out", type=Path, help="新しいフォルダー。2 回目からは続きと直しに使う")
    parser.add_argument("--sheet", type=Path, help="自分の譜面（terpsichore-dance/0.1）。省略すると見本の 18 拍")
    parser.add_argument("--bpm", type=float, default=120.0, help="見本の譜面のテンポ")
    parser.add_argument("--song", type=Path, help="重ねる曲")
    parser.add_argument("--offset", type=float, default=0.0, help="最初のコマが、曲の何秒目か")
    parser.add_argument("--size", type=int, nargs=2, default=(540, 960), metavar=("W", "H"), help="画面の画素数")
    parser.add_argument("--frames", type=int, help="短い試し: はじめのこのコマ数だけ。カメラの道もこの長さに縮む")
    parser.add_argument("--look", type=int, nargs="+", metavar="T", help="下見: 動画にせず、全編のこのコマだけを look/ に描く")
    parser.add_argument("--proof", type=int, default=4, help="このコマ数だけ、全部を計算した絵との差を測る")
    args = parser.parse_args()
    values = vars(args)
    for name in ("sheet", "song"):
        if values[name] is not None:
            values[name] = values[name].resolve()
            if not values[name].is_file():
                parser.error(f"ファイルがありません: {values[name]}")
    print(json.dumps(film(values.pop("out").resolve(), **values), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
