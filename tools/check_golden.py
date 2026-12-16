"""Create fixed-reference outputs on this CPU and compare the current implementation.

Run from the repo using uv run --locked --extra analysis --extra fx --extra model3d
python tools/check_golden.py. Never update the tracked comparison files.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
# Preserve the CI baseline. The pre-#378 Windows encoder lacks cpu-independent=1.
# Use the Windows baseline with that setting and the updated timeline record (#379).
CI_REFERENCE = "475899a564aa5f1c7bc8c4f5b0c0f7e7bfc88c51"
WINDOWS_REFERENCE = "abecbc02ec2b43db27c3904b5034c15b75d46d98"
REFERENCE = WINDOWS_REFERENCE if sys.platform == "win32" else CI_REFERENCE
RECORDS = ("tests/data/output_golden_mv.json", "tools/model3d/tests/data/output_golden_model3d.json")
TESTS = ("tests/test_output_golden.py", "tools/model3d/tests/test_m3d_output_golden.py")
DANCE = "tests/test_dance_compat.py"


def environment():
    return {
        k: v
        for k, v in os.environ.items()
        if k not in {"VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "PYTHONPATH", "PYTEST_ADDOPTS", "PYTEST_PLUGINS"}
        and not k.startswith("ORPHEUS_")
    }


def _run(directory, *args, **extra):
    subprocess.run(args, check=True, cwd=directory, env={**environment(), **extra})


def _python(directory, *args, **extra):
    _run(directory, "uv", "run", "--no-sync", "python", "-I", "-X", "utf8", *args, **extra)


def capture(source, output):
    # Use the historical tests as the only writers. They run in their own locked environment.
    _run(
        source,
        "uv",
        "sync",
        "--locked",
        "--python",
        sys.executable,
        "--extra",
        "analysis",
        "--extra",
        "fx",
        "--extra",
        "model3d",
    )
    _python(source, ROOT / "tools" / "measure_dance_reference.py")
    for record in RECORDS:
        (source / record).write_text("{}\n", encoding="utf-8")
    result = source.parent / "reference.xml"
    _python(
        source, "-m", "pytest", "-q", "-rs", "--tb=short", *TESTS, f"--junitxml={result}", ORPHEUS_UPDATE_GOLDEN="1"
    )
    _run(ROOT, sys.executable, "-I", ROOT / ".github" / "assert-no-pytest-skips.py", result)
    measured = {}
    for record in RECORDS:
        (entries,) = json.loads((source / record).read_text(encoding="utf-8")).values()
        if not entries:
            raise ValueError(f"比較対象がありません: {record}")
        measured[Path(record).name] = {"ci-reference": entries}
    measured["dance_01_frames.json"] = json.loads((source.parent / "dance.json").read_text(encoding="utf-8"))
    output.mkdir()
    for name, data in measured.items():
        (output / name).write_text(json.dumps(data), encoding="utf-8")


def prepare(scratch, output, fetch=False):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"比較記録は新しい場所に作ってください: {output}")
    if (
        fetch
        and subprocess.run(
            ["git", "cat-file", "-e", f"{REFERENCE}^{{commit}}"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            env=environment(),
        ).returncode
    ):
        _run(ROOT, "git", "fetch", "--no-tags", "--depth=1", "origin", REFERENCE)
    source = scratch / "source"
    package = scratch / "source.zip"
    _run(ROOT, "git", "archive", "--format=zip", "-o", package, REFERENCE)
    with ZipFile(package) as archive:
        archive.extractall(source)
    capture(source, output)


def compare(expected):
    # Require all selected tests, including anything skipped during collection.
    result = expected.parent / "comparison.xml"
    _python(
        ROOT,
        "-m",
        "pytest",
        "-q",
        "-rs",
        "--tb=short",
        *TESTS,
        DANCE,
        f"--junitxml={result}",
        ORPHEUS_GOLDEN_DIR=str(expected),
    )
    _run(ROOT, sys.executable, "-I", ROOT / ".github" / "assert-no-pytest-skips.py", result)


def main(argv=None):
    parser = argparse.ArgumentParser(description="基準版と作業中の版を同じ PC で描画し、出力と全コマを照合します。")
    parser.add_argument(
        "--fetch", action="store_true", help="浅いクローンで基準版がない場合、origin から指定のコミットを取得"
    )
    parser.add_argument("--prepare", type=Path, help="新しいフォルダーに比較記録を用意するだけで終了（CI 用）")
    options = parser.parse_args(argv)
    try:
        with TemporaryDirectory(prefix="orpheus-reference-") as temp:
            work = Path(temp)
            expected = options.prepare.absolute() if options.prepare else work / "expected"
            print(f"比較元のコミット {REFERENCE}", flush=True)
            prepare(work, expected, options.fetch)
            if not options.prepare:
                compare(expected)
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        parser.exit(1, f"比較は完了しませんでした。{error}\n")


if __name__ == "__main__":
    main()
