"""検品が呼ぶ外部プログラムの設定の読み込みと実行（VLM・人物の切り抜き・補間や生成し直し）。

どれも、ユーザーが CLI で明示した JSON（tool・version・argv・sends_data。docs/adapters.md と同じ形）だけを動かす。
sends_data が true の設定は `--allow-send` が無いと動かさない。Orpheus 自身はネットワークを呼ばない。
"""
from pathlib import Path, PureWindowsPath

from .. import adapter_process
from ..io import PipelineError, read_json, sha256

SENDERS = ("vlm_claude.py", "vlm_gemini.py")          # いつも外へ送る同梱のアダプタ


def load(path, label="VLM", where="docs/inspect.md の VLM 節", timeout_s=900):
    """設定を読む。{"tool", "version", "argv", "sends_data"} は必須。argv[0] は存在する絶対パス（シェルは使わない）。"""
    path = Path(path)
    if not path.is_file():
        raise PipelineError(f"{label} の設定が見つかりません: {path}")
    config = read_json(path)
    if not isinstance(config, dict):
        raise PipelineError(f"{label} の設定は JSON のオブジェクトにしてください")
    for key in ("tool", "version"):
        if not isinstance(config.get(key), str) or not config[key]:
            raise PipelineError(f"{label} の設定に {key} がありません（{where}）")
    argv = config.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(part, str) for part in argv):
        raise PipelineError(f"{label} の設定の argv は文字列の配列にしてください")
    executable = Path(argv[0])
    if not executable.is_absolute() or not executable.is_file():
        raise PipelineError(f"{label} の設定の argv[0] は存在する実行ファイルの絶対パスにしてください: {argv[0]}")
    if not isinstance(config.get("sends_data"), bool):
        raise PipelineError(f"{label} の設定に sends_data（素材を外部へ送るなら true、手元で動くなら false）を書いてください")
    if not config["sends_data"] and any(PureWindowsPath(part).name in SENDERS or part == "--allow-remote" for part in argv):
        raise PipelineError(f"{label} の設定 {path.name} は素材を外部へ送るプログラムなのに、sends_data: false と書いてあります。true に直してください")
    return {**config, "allowed": False, "path": str(path.resolve()), "sha256": sha256(path),
            "timeout_s": adapter_process.timeout_seconds(config.get("timeout_s", timeout_s))}


def require_send(adapter, allow_send, label="VLM", material="素材（コマと設定画）", instead=""):
    if adapter["sends_data"] and not allow_send:
        raise PipelineError(f"{label} の設定 {Path(adapter['path']).name} は{material}を外部へ送ります（sends_data: true）。"
                            f"送ってよいときだけ --allow-send を付けてください{instead}")
    adapter["allowed"] = bool(allow_send)            # run が、同梱の送信プログラムへ許可を渡す


def run(adapter, values, output, log, label="VLM"):
    """argv の {名前} を values で置き換えて実行し、output（ファイルかフォルダー）ができたことを確かめる。"""
    args = []
    for part in adapter["argv"]:
        for key, value in values.items():
            part = part.replace("{" + key + "}", str(value))
        args.append(part)
    if adapter["sends_data"] and adapter.get("allowed"):
        args = adapter_process.with_consent(args)
    result = adapter_process.run(args, adapter["timeout_s"], Path(log), f"{label} のプログラム")
    if result.returncode:
        raise PipelineError(f"{label} のプログラムが終了コード {result.returncode} で失敗しました（ログ: {log}）: {result.stderr[-600:]}")
    if not Path(output).exists():
        raise PipelineError(f"{label} のプログラムが返答 {output} を書きませんでした（ログ: {log}）")


def record(adapter):
    """報告に残す素性。"""
    return {"tool": adapter["tool"], "version": adapter["version"], "sends_data": adapter["sends_data"],
            "adapter": {"path": adapter["path"], "sha256": adapter["sha256"]}}
