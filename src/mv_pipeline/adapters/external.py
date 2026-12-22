"""Connect an already-installed local separator/aligner using an argv JSON file.

The configuration is an explicit local execution request, never storyboard data.
The wrapper writes model-neutral output to {output}; the importer validates it.
"""
import os
import shutil
import sys
from pathlib import Path

from ..io import REPO, PipelineError, input_error, run


def _find(folder, name):
    """folder の中の実行ファイル。フォルダーつきで探すので、Windows でも今いるフォルダーは見ない。"""
    found = shutil.which(str(Path(folder) / name)) if folder and Path(folder).is_absolute() else None
    # .bat・.cmd は Windows が cmd.exe に渡し、引数の記号が命令として読まれ得る。名前だけの指定では選ばない
    return found if found and Path(found).suffix.lower() not in {".bat", ".cmd"} else None


def resolve_executable(name):
    """argv の先頭を実行ファイルの絶対パスにする: 絶対パス → {python} → この Python と同じ環境の実行ファイル → PATH。

    相対パスは、どこから見たものか分からないので受け付けない。
    """
    if name == "{python}":
        return Path(sys.executable)
    path = Path(name)
    if path.is_absolute():
        if path.is_file():
            return path
    elif path.name == name:
        folders = [Path(sys.executable).parent, *os.environ.get("PATH", "").split(os.pathsep)]
        found = next(filter(None, (_find(folder, name) for folder in folders)), None)
        if found:
            return Path(found)
    raise input_error(f"アダプターの実行ファイル {name} が見つかりません。argv の先頭には、存在するファイルの絶対パス、PATH か Orpheus の環境にある"
                      "コマンドの名前、またはこの Python を指す {python} を指定してください。",
                      id="adapter_executable", kind="executable", status="missing", field="/argv/0", code="DEPENDENCY_ERROR",
                      evidence={"argv0": name})


def invoke(config, *, audio, lyrics, output, log, analysis=None):
    argv = config.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
        raise PipelineError("アダプターの argv に、実行ファイルと引数を文字列の配列で指定してください。")
    executable = resolve_executable(argv[0])
    if not config.get("tool") or not config.get("version"):
        raise PipelineError("アダプターの設定に tool と version を指定してください。")
    values = {"{repo}": str(REPO), "{audio}": str(audio), "{lyrics}": str(lyrics), "{output}": str(output), "{analysis}": str(analysis)}
    args = [str(executable)]
    for part in argv[1:]:
        for key, value in values.items():
            part = part.replace(key, value)
        args.append(part)
    run(args, log=log, timeout=config.get("timeout_s"))
    if not Path(output).is_file():
        raise PipelineError("アダプターが指定先に出力を作成しませんでした。外部プログラムのログと出力先を確認してください。")
    return executable
