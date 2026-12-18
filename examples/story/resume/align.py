"""Reconstruct a verified parent in an isolated Mondo interpreter. Studio not started."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    payload = json.load(sys.stdin)
    repo = Path(sys.argv[1]).resolve()
    base = Path(__file__).resolve().parent
    sys.path.insert(0, str(base.parents[2] / "src"))
    sys.path.insert(0, str(base.parent))
    from mondo_rebind import COMMIT, Rebind

    from mv_pipeline.validate import require

    # Check the checkout again before resolving the native implementation.
    commit = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", repo, "status", "--porcelain", "--untracked-files=no"])
    require(commit == COMMIT and not status, "Mondoの版が変更されています")
    sys.path.insert(0, str(repo))
    with tempfile.TemporaryDirectory(prefix="story-reassign-") as home:
        os.environ.update(MMV_HOME=home, NO_PROXY="localhost,127.0.0.1,::1")
        parent = payload["parent"]
        h = parent["record"]["audio_sha256"]
        engine = payload["engine"]
        require(engine == parent["engine"], "照合中に実行環境が変わりました")
        carrier = Rebind(parent["request"], parent["record"], engine, h)
        require(carrier.initial == parent["ticks"], "元のプレビューを再現できません")
        packet = carrier.reassign(payload["request"], engine, h)
        require(not any((Path(home) / "runs").glob("*")), "生成の起動を検知しました")
    json.dump(packet, sys.stdout, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
