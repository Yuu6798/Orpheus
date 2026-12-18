"""An opt-in, local preview-only adapter. No global Mondo settings are changed."""

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from copy import deepcopy
from pathlib import Path

from mondo_rebind import dependencies, direction_delta, eligible

from mv_pipeline.io import PipelineError
from mv_pipeline.story import clock_repair, connector, music, world
from mv_pipeline.story.common import load
from mv_pipeline.validate import require

here = Path(__file__).resolve().parent


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def packed(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _env():
    return {
        **{
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("GEMINI_", "MMV_", "WAVESPEED_", "OPENAI_", "ANTHROPIC_", "GOOGLE_"))
        },
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def _command(interpreter, repo, wav, laya, writer):
    return [
        str(Path(interpreter).resolve()),
        str(here / "mondo_worker.py"),
        *[str(Path(f).resolve()) for f in (repo, wav, laya, writer)],
    ]


def identify(interpreter, repo, wav, laya, writer):
    """Verify inputs without starting a studio, registering audio or issuing a preview."""
    result = subprocess.run(
        [*_command(interpreter, repo, wav, laya, writer), "--identify"],
        env=_env(),
        capture_output=True,
        timeout=180,
        text=True,
        encoding="utf-8",
    )
    require(result.returncode == 0, "Mondoの版・モデルまたは接続環境を照合できません")
    obs = json.loads(result.stdout)
    require(obs["status"] == "identified" and obs["audio_sha256"] == sha(wav), "音源の照合に失敗しました")
    return obs["engine"]


class Mondo:
    def __init__(self, interpreter, repo, wav, laya, writer, logs, name, *, experimental=False):
        self.name = name
        self.experimental = experimental
        self.last = None
        self.cmd = _command(interpreter, repo, wav, laya, writer)
        env = _env()
        self.log = (logs / (name + ".log")).open("w", encoding="utf-8")
        t = time.perf_counter()
        self.proc = subprocess.Popen(
            self.cmd,
            stdout=subprocess.PIPE,
            stderr=self.log,
            stdin=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )
        try:
            self.info = self.read()
        except Exception:
            self.proc.wait(timeout=30)
            self.log.close()
            raise
        self.info.update(name=name, startup_incl_upload_s=time.perf_counter() - t)
        require(
            self.info["status"] == "ready" and self.info["audio_sha256"] == sha(wav),
            "Mondoの起動または音源の照合に失敗しました",
        )
        self.engine = {k: self.info[k] for k in ("version", "commit", "settings_sha256", "models_sha256")}
        self.calls = 0
        if experimental:
            self.engine["experimental_reassign"] = True

    def read(self):
        if self.proc.stdout is None:
            raise RuntimeError("Mondo 応答用パイプがありません")
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Mondo session ended; inspect " + self.name + ".log")
        return json.loads(line)

    def preview(self, req, expected=None, *, compact=True, repair_clock=False, beats=False):
        require(
            isinstance(req, dict)
            and isinstance(req.get("storyboard"), dict)
            and isinstance(req["storyboard"].get("panels"), list)
            and 1 <= len(req["storyboard"]["panels"]) <= 24,
            "この版のMondoは1〜24枚のパネルに対応しています",
        )
        require(
            not repair_clock or (compact and not self.experimental), "区間再照会は通常の時刻取得でのみ利用できます"
        )
        require(
            not beats or (compact and not self.experimental and not repair_clock),
            "拍の取得は単独で指定してください",
        )
        trial = self.experimental and compact
        body = {"mode": "experimental" if trial else ("timing" if compact else "full"), "request": req}
        if (
            trial
            and eligible(req)
            and eligible(self.last)
            and dependencies(req, None, None) == dependencies(self.last, None, None)
        ):
            diff = {"mode": "experimental", "patch": direction_delta(self.last, req)}
            if len(packed(diff).encode()) < len(packed(body).encode()):
                body = diff
        if repair_clock:
            body["mode"] = "repair"
        if beats:
            body["mode"] = "pulse"
        wire = packed(body)
        if self.proc.stdin is None:
            raise RuntimeError("Mondo 入力用パイプがありません")
        self.proc.stdin.write(wire + "\n")
        self.proc.stdin.flush()
        response = self.read()
        require(
            response["status"] == "quote"
            and (expected is None or response["cache_before"] == expected)
            and not response["runs"],
            "プレビュー照合に失敗しました",
        )
        self.calls += len(response.get("preview_times", [])) if response["method"] == "mcp" else 0
        response.update(sent_bytes=len(wire.encode()), request_delta="patch" in body)
        if trial:
            self.last = deepcopy(req)
        return response

    def close(self):
        try:
            if self.proc.poll() is None:
                if self.proc.stdin is not None:
                    self.proc.stdin.close()
                status = self.read()
                self.info["exit"] = status
                require(
                    status["status"] == "closed" and status["runs"] == 0 and self.proc.wait(timeout=90) == 0,
                    "Mondoの終了を確認できません",
                )
        finally:
            self.log.close()
            if self.proc.poll() is None:
                self.proc.wait(timeout=90)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        if exc_type is None:
            self.close()
        else:
            with contextlib.suppress(OSError, RuntimeError, PipelineError, subprocess.TimeoutExpired):
                self.close()


class LazyMondo:
    """Defer the studio when the content-addressed timing record is already local."""

    def __init__(self, interpreter, repo, wav, laya, writer, logs, *, experimental=False, repair_clock=False):
        self.repair_clock = repair_clock
        self.args = (interpreter, repo, wav, laya, writer)
        self.logs = logs
        self.experimental = experimental
        self.client = None
        self.identity = None
        self.stack = contextlib.ExitStack()
        self.requests = []

    def _open(self):
        if self.client is None:
            self.client = self.stack.enter_context(
                Mondo(*self.args, self.logs, "session", experimental=self.experimental)
            )
            require(
                self.identity is None or self.identity == self.client.engine,
                "起動時にMondoの実行条件が変わりました",
            )
            self.identity = dict(self.client.engine)
        return self.client

    def engine(self, cache=None):
        if self.identity is None:
            if cache is not None and next(Path(cache).glob("*/timing.json"), None):
                self.identity = identify(*self.args)
                if self.experimental:
                    self.identity["experimental_reassign"] = True
            else:
                self._open()
        if self.identity is None:
            raise RuntimeError("ローカルエンジンの識別ができません")
        return {**self.identity, **({"clock_policy": clock_repair.POLICY} if self.repair_clock else {})}

    def preview(self, request):
        obj = self._open().preview(request, repair_clock=self.repair_clock)
        self.requests.append(
            {
                k: obj[k]
                for k in ("method", "request_delta", "sent_bytes", "mcp_seconds", "preview_times")
                if k in obj
            }
        )
        return obj["quote"]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ledger", "brief", "audio", "request", "out"):
        parser.add_argument(key, type=Path)
    for key in ("mondo", "python", "laya", "writer", "cache"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--analysis", type=Path, help="解析済み JSON（省略時は並列で解析）")
    parser.add_argument("--profile", choices=("balanced", "linger", "pulse"), default="balanced")
    parser.add_argument("--refresh", action="store_true", help="同じ条件でもプレビューを再取得")
    parser.add_argument("--probe", action="store_true", help="時刻が変わり得る場合だけプレビューを要求する")
    parser.add_argument("--fallback", action="store_true", help="プレビューの失敗を明記し単体案に切り替える")
    parser.add_argument(
        "--repair-clock",
        action="store_true",
        help="1秒未満の欠落（末尾のみ連続2区間まで）を再照会し、原音と全尺を再照合",
    )
    a = parser.parse_args(argv)
    try:
        ledger = world.Ledger(a.ledger)
        data, req = load(a.brief), load(a.request)
        h = sha(a.audio)
        require(
            [p["intent"] for p in data["panels"]] == [p["direction"] for p in req["storyboard"]["panels"]],
            "原文と場面順の一致を確認してください",
        )
        a.cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=a.cache) as temp:

            def analyze():
                if a.analysis:
                    return load(a.analysis)
                dst = Path(temp) / "music.json"
                music.analyze(a.audio, dst, structure=True)
                return load(dst)

            with LazyMondo(
                a.python, a.mondo, a.audio, a.laya, a.writer, Path(temp), repair_clock=a.repair_clock
            ) as client:
                result = connector.connect(
                    ledger,
                    data,
                    analyze,
                    a.out,
                    cache=a.cache,
                    audio_sha256=h,
                    request=req,
                    engine=lambda: client.engine(a.cache),
                    preview=client.preview,
                    profile=a.profile,
                    probe=a.probe,
                    refresh=a.refresh,
                    fallback=a.fallback,
                )
                result["connection"]["studio_started"] = client.client is not None
                result["connection"]["requests"] = client.requests
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return int(bool(result["errors"]))
    except (KeyError, ValueError, OSError, RuntimeError, PipelineError, subprocess.TimeoutExpired) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
