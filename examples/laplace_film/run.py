"""From a dance sheet to a finished, strictly gated film, all of it computed.

    uv run --no-sync python examples/laplace_film/run.py projects/laplace-film

Tools work one after the other, each in its own environment, and pass files only:

    terpsichore       the sheet, beat by beat (motion_limits) -> where every bone is
    daedalus build    tables, sway chains and motion_limits   -> a doll with a skeleton
    daedalus contact  body distance fields and surface push   -> cleared poses and cloth
    aether shot       a few words about the camera            -> the camera of every frame
    daedalus + mv     preflight and strict SHA-256 gate       -> verified before painting
    aether laplace    the doll, the camera, a place (OCS1)    -> the frames
    mv dance finish   the frames and a song                   -> the video
    model3d + mv      decoded frame check and final gate      -> verified delivery table

What has been made from the same files is not made again. Change dance/dance.json, shot.json or film.json in the
output folder and run the same line once more: only what follows from the change is computed, while block ledgers
and the OCS1 frame store reuse unchanged parts and swept light intervals.
"""

import argparse
import hashlib
import json
import os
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
FILM_INPUTS = dict(take="take", poses="contact/poses.npz", cloth="contact/cloth.npz", cameras="cameras.json")
YARN_PARTS = [f"yarn.{i}" for i in range(9)]
SURFACE_PLAN = {
    "schema_version": "daedalus-contact/0.1",
    "motion_limits": True,
    "receivers": {"trunk": {"bone": "Chest", "parts": ["bodice"], "enclosure": "two_axes", "skin_step_mm": 3}},
    "groups": {"hair": {"parts": YARN_PARTS, "receivers": ["trunk"], "panel": True}},
}


def call(tool, *args, cwd=ROOT, env=None):
    """One command of a tool, in the environment of that tool."""
    project = ROOT if tool in ("mv", "model3d") else ROOT / "tools" / tool
    argv = ["uv", "run", "--no-sync", "--project", str(project), tool, *map(str, args)]
    print("$", subprocess.list2cmdline(argv), file=sys.stderr, flush=True)
    # Parse the native command results even when the calling shell is in agent mode.
    run_env = {**os.environ, "ORPHEUS_AGENT": "0", **(env or {})}
    done = subprocess.run(argv, cwd=cwd, env=run_env, stdout=subprocess.PIPE, text=True, encoding="utf-8")
    if done.returncode:
        raise SystemExit(f"{tool} が止まりました（終了コード {done.returncode}）。\n{done.stdout[-2000:]}")
    return done.stdout


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def seal(*files):
    """What is in some files. A folder stands for all files in it."""
    found = {}
    for root in files:
        for p in sorted(root.rglob("*")) if root.is_dir() else [root]:
            if p.is_file():
                with p.open("rb") as stream:
                    found[p.relative_to(root.parent).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return found


class Steps:
    """Generated outputs can be replaced. Editable inputs belong to the user after the first change."""

    def __init__(self, out):
        self.out, self.note = out, out / "steps.json"
        self.made = json.loads(self.note.read_text("utf-8")) if self.note.is_file() else {}

    def _make(self, target, make, record):
        if target.is_symlink() or (hasattr(target, "is_junction") and target.is_junction()):
            raise SystemExit(f"リンクを上書きしません: {target}")
        if target.exists():
            shutil.rmtree(target) if target.is_dir() else target.unlink()
        try:
            make(target)
        except BaseException:
            # A failed command can leave a partial report. A retry may replace only our own unchanged files.
            if target.exists():
                self.made[target.name] = {"incomplete": True, "content": seal(target)}
                write(self.note, self.made)
            raise
        self.made[target.name] = dict(record, content=seal(target))
        write(self.note, self.made)
        return target

    def __call__(self, name, inputs, make, *, repeat=False, **words):
        target, now = self.out / name, seal(*inputs) | words
        if target.exists():
            before = self.made.get(name, {})
            if not before or ("content" in before and before["content"] != seal(target)):
                raise SystemExit(f"未登録または変更された出力を上書きしません: {target}")
            if not repeat and before.get("inputs") == now:
                return target
        return self._make(target, make, dict(inputs=now))

    def start(self, name, asked, make):
        """Regenerate an untouched starter when the request changes."""
        target, before = self.out / name, self.made.get(name, {})
        if target.exists():
            if before.get("asked") == asked:
                return target
            if before.get("content") != seal(target):
                print(f"手で直してあるので、そのまま使います: {target}", file=sys.stderr, flush=True)
                return target
        return self._make(target, make, dict(asked=asked))


def doll(folder, dance=None):
    """The files of the example doll of Daedalus. dance: a target.npz of Terpsichore, instead of its own walk."""
    folder.mkdir()
    spec = json.loads((DOLL / "move_spec.json").read_text("utf-8"))
    shutil.copyfile(DOLL / spec["recipe"], folder / spec["recipe"])
    if dance:
        shutil.copyfile(dance, folder / "target.npz")
        spec["files"] = {"dance": "target.npz"}
        spec["motion"] = {"file": "dance", "fps": [60, 1]}
        spec["recast"] = True
        spec["rig"] = {
            **spec.get("rig", {}),
            "motion_limits": True,
            "preflight": {
                "iris": {"L": ["eye.L"], "R": ["eye.R"]},
                "blockers": ["cap", *YARN_PARTS, "bell.L", "bell.R"],
            },
        }
    write(folder / "spec.json", spec)


def _finish_sample(path):
    """Carry the last pointing gesture through the end of the bundled dance instead of holding still."""
    dance = json.loads(path.read_text("utf-8"))
    if dance.get("title") != "sample" or dance.get("stops") != [[16.6, 18]]:
        return
    dance["stops"] = []
    dance["hips"].extend([
        dict(beat=17.1, height_cm=-3, twist=5, pitch=2),
        dict(beat=18.2, height_cm=-6, twist=-4, pitch=7),
    ])
    dance["chest"].extend([
        dict(beat=17.35, yaw=12, lean=-5, open=4),
        dict(beat=18.2, yaw=-6, lean=2, open=10),
    ])
    dance["face"].append(dict(beat=18.2, yaw=8, pitch=-1, roll=-3))
    dance["arms"].extend([
        dict(beat=17.2, arm="L", pose="side", how="pass"),
        dict(beat=17.4, arm="R", pose="side_front", how="pass"),
        dict(beat=18.2, arm="RL", pose="gather_low", how="soft"),
    ])
    write(path, dance)


def _init_dance(to, bones, words):
    call("terpsichore", "dance", "new", to, "--bind", bones, *words)
    if "--sheet" not in words:
        _finish_sample(to / "dance.json")
    job_path = to / "job.json"
    job = json.loads(job_path.read_text("utf-8"))
    if not isinstance(job, dict) or not isinstance(job.setdefault("inputs", {}), dict):
        raise SystemExit(f"譜面の入力指定が不正です: {job_path}")
    write(to / "profile.json", {"motion_limits": {}})
    job["inputs"]["profile"] = "profile.json"
    write(job_path, job)


def _frame_count(path):
    data = json.loads(path.read_text("utf-8"))
    frames = data.get("frames")
    if (
        not isinstance(frames, list)
        or not frames
        or data.get("missing")
        or any(not isinstance(row, dict) or type(row.get("T")) is not int or row["T"] != t
               for t, row in enumerate(frames, 1))
    ):
        raise SystemExit(f"1 から始まる連続したコマが必要です: {path}")
    return len(frames)


def _window(path, key, count, folder):
    """Measure exactly the camera interval without modifying either sidecar."""
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        values = data[key]
        if len(values) < count:
            raise SystemExit(f"カメラ {count} コマに対して {path} が {len(values)} コマしかありません")
        if len(values) == count:
            return path
        window = folder / f"{path.stem}_window.npz"
        np.savez(window, **{k: values[:count] if k == key else data[k] for k in data.files})
        return window


def _check_inputs(place, finish):
    """The two gates must cover the same take, sidecars, camera and frames as the actual film."""
    spec = json.loads(place.read_text("utf-8"))
    for key, name in FILM_INPUTS.items():
        if spec.get(key) != name or (key in ("poses", "cloth") and (place.parent / "take" / name).is_file()):
            raise SystemExit(f"描画前の検査対象と film.json の {key} が一致しません。期待値は {name} です")
    output = json.loads(finish.read_text("utf-8"))
    if output.get("frames") != "film/frames.json":
        raise SystemExit("仕上げには検査対象の film/frames.json を指定してください")
    return "audio" in output


def _preflight_gate(folder: Path, take: Path, contact_dir: Path, surface_plan: Path, cameras: Path):
    folder.mkdir()
    count = _frame_count(cameras)
    poses = _window(contact_dir / "poses.npz", "matrices", count, folder)
    cloth = _window(contact_dir / "cloth.npz", "offsets", count, folder)
    beats, keys = folder / "beats.json", folder / "keys.json"
    write(beats, {"frames": [0], "accent_frames": [0]})
    write(keys, {"keys": list(range(count))})
    inputs = (
        "--poses", poses, "--cloth", cloth, "--surface-plan", surface_plan,
        "--camera", cameras, "--beats", beats, "--keys", keys,
    )
    report = folder / "preflight.json"
    call("daedalus", "preflight", take, report, *inputs)
    checked = json.loads(call(
        "mv", "gate", "preflight", report, "--strict", "--take", take, *inputs, "--out", folder / "checked"
    ))
    if (
        checked.get("technical_pass") is not True
        or checked.get("status") not in ("pass", "pass_with_warnings")
        or checked.get("accepted") is not False
    ):
        raise SystemExit("描画前の厳格検査に合格していません")
    write(folder / "gate_summary.json", checked)


def _final_gate(folder: Path, video_path: Path, pictures: Path, has_audio: bool):
    folder.mkdir()
    frames_json = pictures / "frames.json"
    n_frames = _frame_count(frames_json)
    recipe_path = folder / "video_frames_recipe.json"
    write(
        recipe_path,
        {
            "schema_version": "model3d-recipe/0.1",
            "name": "laplace-video-frames",
            "scope": "Check decoded MP4 frames against rendered Laplace frames.",
            "inputs": {"video": {"path": str(video_path)}, "frames": {"path": str(frames_json)}},
            "steps": [
                {
                    "id": "video_frames",
                    "operation": "check.video_frames",
                    "inputs": {"video": "$inputs.video", "frames": "$inputs.frames"},
                    "parameters": {
                        "strict": True,
                        "count": min(8, n_frames),
                        "offset": min(5, max(1, n_frames // 3)),
                    },
                    "outputs": {"report": "video_frames.json"},
                }
            ],
        },
    )
    m3d_out = json.loads(call("model3d", "run", recipe_path, "--out", folder / "runs", "--quiet"))
    vf_report = m3d_out.get("steps", {}).get("video_frames", {}).get("artifacts", {}).get("report")
    if m3d_out.get("status") != "succeeded" or not vf_report or not Path(vf_report).is_file():
        raise SystemExit("check.video_frames の照合に成功した報告がありません")
    audio_args = () if has_audio else ("--no-audio",)
    final_out = call(
        "mv",
        "gate",
        "final",
        video_path,
        "--strict",
        "--video-frames",
        vf_report,
        "--show",
        pictures / "laplace.json",
        *audio_args,
        "--out",
        folder / "report",
    )
    checked = json.loads(final_out)
    if checked.get("status") != "pass" or checked.get("accepted", False) is not False:
        raise SystemExit("書き出し後の厳格検査に合格していません")
    write(folder / "gate_summary.json", checked)


def film(
    out,
    bpm=120.0,
    sheet=None,
    song=None,
    offset=0.0,
    size=(540, 960),
    frames=None,
    proof=4,
    look=None,
    gate=True,
):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    step = Steps(out)
    ledgers = out / "ledger"
    cas_env = {"ORPHEUS_CAS_DIR": str(out / "cas")}

    # The bones that the sheet is for. The doll walks here, nobody looks at it.
    example = [DOLL / "move_spec.json", DOLL / "move_build.py"]
    walk = step("walk", example, doll)
    plain = step(
        "plain",
        [walk],
        lambda to: call("daedalus", "build", walk / "spec.json", to, "--ledger", ledgers / "walk"),
    )
    bones = plain / "bind.npz"

    words = ("--sheet", sheet) if sheet else ("--bpm", bpm)
    asked = dict(bones=seal(bones), sheet=seal(sheet) if sheet else bpm, motion_limits=True)
    dance = step.start("dance", asked, lambda to: _init_dance(to, bones, words))
    motion = step("motion", [dance], lambda to: call("terpsichore", "run", dance / "job.json", to))

    dancer = step("doll", [*example, motion / "target.npz"], lambda to: doll(to, motion / "target.npz"))
    take = step(
        "take",
        [dancer],
        lambda to: call("daedalus", "build", dancer / "spec.json", to, "--ledger", ledgers / "doll"),
    )
    surface_plan = step.start("surface_plan.json", SURFACE_PLAN, lambda to: write(to, SURFACE_PLAN))
    contact_dir = step(
        "contact",
        [take, surface_plan],
        lambda to: call(
            "daedalus",
            "contact",
            take,
            surface_plan,
            to,
            "--cache",
            ledgers / "grids",
            "--max-deg-s",
            2160,
        ),
    )

    length = {"frames": frames} if frames is not None else {"duration_s": 3600}  # as long as the dance at most
    words = dict(
        schema_version="aether-shot/0.1",
        take="take",
        resolution=list(size),
        **length,
        ease="smootherstep",
        follow={"bone": "Hips", "smooth_s": 0.5},
        keys=CAMERA,
    )
    shot = step.start("shot.json", dict(size=list(size), frames=frames), lambda to: write(to, words))
    place = step.start(
        "film.json", FILM_INPUTS, lambda to: write(to, dict(schema_version="aether-laplace/0.1", **FILM_INPUTS))
    )
    cameras = step("cameras.json", [shot, take], lambda to: call("aether", "shot", shot, to))
    scene = [place, cameras, take, contact_dir]
    if look:
        some = step(
            "look",
            scene,
            lambda to: call("aether", "laplace", place, to, "--frames", *look, env=cas_env),
            frames=look,
        )
        return dict(look=[str(p) for p in sorted((some / "frames_beauty").glob("*.png"))], accepted=False)

    # All that may be refused comes before the painting, which takes long.
    sound = {}
    if song:
        name = f"song{song.suffix.lower()}"
        copy = song if song.parent == out else step(name, [song], lambda to: shutil.copyfile(song, to))
        sound = {"audio": {"path": copy.name, "offset_s": offset}}
    words = dict(schema_version="dance-finish/0.1", frames="film/frames.json", output={"crf": 16}, **sound)
    finish = step.start("finish.json", sound, lambda to: write(to, words))

    pre_summary = None
    if gate:
        has_audio = _check_inputs(place, finish)
        gate_pre = step(
            "gate_preflight",
            [take, contact_dir, surface_plan, cameras],
            lambda to: _preflight_gate(to, take, contact_dir, surface_plan, cameras),
        )
        pre_summary = json.loads((gate_pre / "gate_summary.json").read_text("utf-8"))

    pictures = step(
        "film",
        scene,
        lambda to: call("aether", "laplace", place, to, "--proof", proof, env=cas_env),
        proof=proof,
    )
    said = call("mv", "dance", "finish", finish, "--out", out / "video", cwd=pictures)
    film_res = json.loads(said)
    summary = json.loads((pictures / "laplace.json").read_text("utf-8"))["summary"]
    if not gate:
        return dict(film=film_res, light=summary, accepted=False)

    video = film_res.get("variants", {}).get("dance", {})
    if video.get("technical_pass") is not True or not video.get("path") or not Path(video["path"]).is_file():
        raise SystemExit("仕上げで確認した動画がありません")
    final = step(
        "gate_final",
        [],
        lambda to: _final_gate(to, Path(video["path"]), pictures, has_audio),
        repeat=True,
    )
    final_summary = json.loads((final / "gate_summary.json").read_text("utf-8"))
    return dict(
        film=film_res,
        light=summary,
        gate=dict(preflight=pre_summary, final=final_summary),
        accepted=False,
    )


def main():
    parser = argparse.ArgumentParser(description="譜面から、計算だけで厳格検品付きの動画を 1 本描く")
    parser.add_argument("out", type=Path, help="新しいフォルダー。2 回目からは続きと直しに使う")
    parser.add_argument("--sheet", type=Path, help="自分の譜面（terpsichore-dance/0.1）。省略すると見本の 18 拍")
    parser.add_argument("--bpm", type=float, default=120.0, help="見本の譜面のテンポ")
    parser.add_argument("--song", type=Path, help="重ねる曲")
    parser.add_argument("--offset", type=float, default=0.0, help="最初のコマが、曲の何秒目か")
    parser.add_argument("--size", type=int, nargs=2, default=(540, 960), metavar=("W", "H"), help="画面の画素数")
    parser.add_argument("--frames", type=int, help="短い試し: はじめのこのコマ数だけ。カメラの道もこの長さに縮む")
    parser.add_argument("--look", type=int, nargs="+", metavar="T", help="下見: 動画にせず、全編のこのコマだけを look/ に描く")
    parser.add_argument("--proof", type=int, default=4, help="このコマ数だけ、全部を計算した絵との差を測る")
    parser.add_argument(
        "--gate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="描画前後の厳格ゲート検品（mv gate preflight/final --strict）を通す（既定: 有効）",
    )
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
