"""Connect an already-installed local separator/aligner using an argv JSON file.

The configuration is an explicit local execution request, never storyboard data.
The wrapper writes model-neutral output to {output}; the importer validates it.
"""
from pathlib import Path

from ..io import PipelineError, run


def invoke(config, *, audio, lyrics, output, log, analysis=None):
    argv = config.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
        raise PipelineError("アダプターの argv に、実行ファイルと引数を文字列の配列で指定してください。")
    executable = Path(argv[0])
    if not executable.is_absolute() or not executable.is_file():
        raise PipelineError("アダプターの実行ファイルは、存在するファイルの絶対パスで指定してください。")
    if not config.get("tool") or not config.get("version"):
        raise PipelineError("アダプターの設定に tool と version を指定してください。")
    values = {"{audio}": str(audio), "{lyrics}": str(lyrics), "{output}": str(output), "{analysis}": str(analysis)}
    args = []
    for part in argv:
        for key, value in values.items():
            part = part.replace(key, value)
        args.append(part)
    run(args, log=log, timeout=config.get("timeout_s"))
    if not Path(output).is_file():
        raise PipelineError("アダプターが指定先に出力を作成しませんでした。外部プログラムのログと出力先を確認してください。")
