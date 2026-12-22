"""Repeat the fixed public layer comparison across PRs #369–402.

Only these two repository revisions and the generated public fixtures are used.
This measures CLI work in warmed processes, not editor interaction or movie exports.
"""

import argparse
import contextlib
import gc
import hashlib
import io
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
REVISIONS = {
    "before": "7043880ed84fd95e8fa2f1a82e85564a3f322222",
    "after": "9f9413ee7d694f14edbbfb667b5ae65c8a8e5910",
}
FRAMES = {"mouth": 94, "letters": 126}


def _git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=ROOT)


def _prepare(folder):
    refs = list(REVISIONS.values())
    if _git("diff", "--name-only", *refs, "--", "uv.lock", "examples/lipsync", "examples/lyric-motion"):
        raise ValueError("比較する版の依存パッケージまたは台本が異なります")
    for name, commit in REVISIONS.items():
        with ZipFile(
            io.BytesIO(_git("archive", "--format=zip", commit, "src", "contracts", "pyproject.toml"))
        ) as tree:
            tree.extractall(folder / name)
    notes = json.loads(_git("show", refs[0] + ":examples/lipsync/timing.json"))
    extra = [[v, round(a + 2.05, 3), round(b + 2.05, 3)] for row in notes for v, a, b in row["mora"]][:-1]
    notes.append({"mora": extra})
    track = {
        "size": [960, 540],
        "fps": 24,
        "keys": [
            [0, 460, 300, 124, 0],
            [10, 430, 286, 136, 7],
            [24, 438, 301, 126, 2],
            [36, 470, 299, 126, 1],
            [44, 490, 302, 132, -4],
            [57, 511, 296, 129, -7],
            [68, 502, 303, 124, -3],
            [80, 474, 310, 129, -4],
            [93, 460, 300, 124, 0],
        ],
    }
    words = json.loads(_git("show", refs[0] + ":examples/lyric-motion/timing.json"))
    phrases = []
    for offset in (0, 2.5):
        for row in words:
            phrases.append(
                {
                    **row,
                    "glyphs": [t + offset for t in row["glyphs"]],
                    "stop": row["stop"] + offset,
                    "x": 270,
                    "y": 480,
                }
            )
    for label, body in (("notes", notes), ("track", track), ("words", phrases)):
        (folder / f"{label}.json").write_text(json.dumps(body), encoding="utf-8")


def _fingerprints(directory, workload):
    files = sorted(directory.rglob("*.png"))
    if len(files) != FRAMES[workload]:
        raise ValueError(f"想定と違うファイル数です: {workload}")
    if workload == "mouth":
        files.append(directory / "weights.json")
    if {p for p in directory.rglob("*") if p.is_file()} != set(files):
        raise ValueError(f"想定外の出力があります: {workload}")
    return {path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def _worker(font):
    project = Path.cwd()
    src = project / "src"
    sys.path.insert(0, str(src))
    import PIL

    from mv_pipeline import cli

    if not Path(cli.__file__).resolve().is_relative_to(src):
        raise ValueError("比較対象と読み込んだコードが異なります")
    print(json.dumps({"pillow": PIL.__version__}), flush=True)
    workloads = {
        "mouth": ["lipsync", "../notes.json", "--mouth-track", "../track.json"],
        "letters": ["lyric-motion", "../words.json", "--size", "540", "960", "--font", font],
    }
    for line in sys.stdin:
        key, index = line.split()
        if not index.isdecimal() or key not in workloads:
            raise ValueError("invalid benchmark job")
        out = project / f"{key}-{index}"
        args = ["--response-json", *workloads[key], "--fps", "24", "--frames", str(FRAMES[key]), "--out", str(out)]
        gc.collect()
        with contextlib.redirect_stdout(io.StringIO()) as body:
            start = time.perf_counter()
            code = cli.main(args)
            elapsed = time.perf_counter() - start
        if code or not json.loads(body.getvalue())["ok"]:
            raise ValueError(f"{key} を実行できません。フォントと依存パッケージを確認してください")
        for name, mod in list(sys.modules.items()):
            if name.partition(".")[0] in {"mv_pipeline", "orpheus_catalog"} and (source := getattr(mod, "__file__", None)):
                if not Path(source).resolve().is_relative_to(src):
                    raise ValueError(f"比較対象の外からコードを読み込みました: {name}")
        print(json.dumps({"seconds": round(elapsed, 6), "files": _fingerprints(out, key)}), flush=True)


def _read(proc):
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("比較処理が途中で終了しました")
    return json.loads(line)


@contextlib.contextmanager
def _running(folder, font):
    with subprocess.Popen(
        [sys.executable, "-IBu", "-X", "utf8", str(Path(__file__).resolve()), "--worker", str(font)],
        cwd=folder,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    ) as proc:
        try:
            yield proc
        finally:
            if proc.stdin:
                proc.stdin.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def compare(pairs, font):
    if not 1 <= pairs <= 30:
        raise ValueError("1〜30 組で指定してください")
    font = font.resolve(strict=True)
    result = {
        "commits": REVISIONS,
        "python": platform.python_version(),
        "pairs": pairs,
        "font_sha256": hashlib.sha256(font.read_bytes()).hexdigest(),
        "tests": {},
    }
    with tempfile.TemporaryDirectory(prefix="orpheus-pair-") as scratch, contextlib.ExitStack() as stack:
        work = Path(scratch).resolve()
        _prepare(work)
        workers = {k: stack.enter_context(_running(work / k, font)) for k in REVISIONS}
        versions = [_read(proc)["pillow"] for proc in workers.values()]
        if len(set(versions)) != 1:
            raise ValueError("Pillow の版が一致しません")
        result["pillow"] = versions[0]
        for offset, key in enumerate(FRAMES):
            known: dict | None = None
            runs = []
            for i in range(pairs + 1):
                pair = {}
                order = list(workers)
                if (i + offset) % 2 == 0:
                    order.reverse()
                for name in order:
                    proc = workers[name]
                    proc.stdin.write(f"{key} {i}\n")
                    proc.stdin.flush()
                    sample = _read(proc)
                    if known is None:
                        known = sample["files"]
                    if known != sample["files"]:
                        raise ValueError(f"出力が一致しません: {key} {name} {i}")
                    pair[name] = sample["seconds"]
                runs.append(pair)
            warmup = runs.pop(0)
            medians = {k: statistics.median(r[k] for r in runs) for k in workers}
            result["tests"][key] = {
                "frames": FRAMES[key],
                "matching_files": len(known or ()),
                "warmup": warmup,
                "runs": runs,
                "median_seconds": medians,
                "reduction_percent": round((1 - medians["after"] / medians["before"]) * 100, 1),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description="PR #369〜402 の前後で合成例の透過連番の時間と出力を比較する")
    parser.add_argument("--font", type=Path, required=True, help="日本語を描けるローカルフォントのファイル")
    parser.add_argument("--pairs", type=int, default=6, help="各コマンドの計測回数（既定 6、別に 1 回ずつ予行）")
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        _worker(sys.argv[2])
        return
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.pairs, args.font), indent=2))
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"比較できません。2 つの版がローカルにそろっているか確認してください。{exc}\n")


if __name__ == "__main__":
    main()
