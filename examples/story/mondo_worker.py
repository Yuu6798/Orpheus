"""Local, pinned Mondo v1.12.6 worker for mondo_live.py. No generation tools."""

import asyncio
import hashlib
import importlib.metadata
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

reply = sys.stdout
sys.stdout = sys.stderr


def tell(x):
    reply.write(json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    reply.flush()


def read(p):
    return json.loads(p.read_text("utf-8-sig"))


def sha(f):
    with f.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def check(b, msg):
    if not b:
        raise RuntimeError(msg)


def packet(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mv_pipeline.io import PipelineError  # noqa: E402
from mv_pipeline.story import clock_repair, pulse_wire, timing  # noqa: E402
from mv_pipeline.story.common import digest  # noqa: E402

repo, wav, laya, writer = map(lambda x: Path(x).resolve(), sys.argv[1:5])
check(writer.is_file(), "missing local writer identifier")
commit = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
check(commit == "936e5a0da04205f8736eb259719f8a056da212d5", "unexpected commit")
check(
    not subprocess.check_output(["git", "-C", repo, "status", "--porcelain", "--untracked-files=no"]),
    "Mondo was changed",
)
h = sha(wav)
manifest = read(repo / "mmv/engine/config/laya-download.json")
for r in manifest["models"]:
    f = laya / Path(r["destination"]).relative_to("laya")
    check(f.stat().st_size == r["size_bytes"] and sha(f) == r["sha256"], "Laya integrity")
from mondo_rebind import Rebind, apply_delta, eligible  # noqa: E402

engine = dict(
    version="1.12.6",
    commit=commit,
    models_sha256=digest([r["sha256"] for r in manifest["models"]]),
    settings_sha256=digest(
        [
            "isolated-default-settings-v2",
            "local",
            writer.stem,
            "cpu",
            commit,
            sha(Path(__file__).resolve()),
            sha(Path(__file__).with_name("mondo_rebind.py")),
            sha(Path(timing.__file__)),
            sha(Path(clock_repair.__file__)),
            sha(Path(pulse_wire.__file__)),
            sys.version,
            sys.executable,
            [
                os.environ.get(k)
                for k in (
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                    "NUMBA_NUM_THREADS",
                )
            ],
            sorted((dist.metadata["Name"], dist.version) for dist in importlib.metadata.distributions()),
        ]
    ),
)
if sys.argv[5:] == ["--identify"]:
    tell(dict(status="identified", audio_sha256=h, engine=engine))
    sys.exit(0)

sys.path.insert(0, str(repo))
os.environ.update(
    PYTHONPATH=str(repo), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", NO_PROXY="localhost,127.0.0.1,::1"
)
os.chdir(repo)
import uvicorn  # noqa: E402
from mcp import Client, StdioServerParameters  # noqa: E402
from mmv.api_profiles import save_settings  # noqa: E402
from mmv.storage import Storage  # noqa: E402
from webapp.mondo_web import Settings, create_app  # noqa: E402


async def serve(home):
    os.environ["MMV_HOME"] = str(home)
    store = Storage(home)
    for side in ("input", "output"):
        (home / "comfy" / side).mkdir(parents=True)
    prefs = store.settings()
    prefs.update(
        laya_model_dir=str(laya),
        laya_device="cpu",
        writer_mode="local",
        writer_url="http://127.0.0.1:1234/v1",
        vision_url="http://127.0.0.1:1234/v1",
        writer_model=writer.stem,
        comfy_input=str(home / "comfy/input"),
        comfy_output=str(home / "comfy/output"),
        comfy_url="http://127.0.0.1:8188",
    )
    save_settings(store, Settings(**prefs).model_dump())
    app = create_app(home)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            access_log=False,
            log_level="warning",
            timeout_graceful_shutdown=10,
        )
    )
    task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        while not server.started:
            if task.done():
                await task
                raise RuntimeError("app startup failed")
            await asyncio.sleep(0.05)
        transport = StdioServerParameters(
            command=sys.executable,
            args=["-m", "mmv.mcp_server"],
            env={
                "PYTHONPATH": str(repo),
                "MMV_HOME": str(home),
                "MMV_URL": f"http://127.0.0.1:{port}",
                "PYTHONUTF8": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            },
        )
        async with Client(transport, read_timeout_seconds=420) as client:

            async def call(tool, args):
                check(tool in ("inspect_studio", "upload_media", "preview_production"), "not a preview")
                t = time.perf_counter()
                res = await client.call_tool(tool, args, read_timeout_seconds=420)
                elapsed = time.perf_counter() - t
                check(
                    not getattr(res, "is_error", False) and res.structured_content is not None,
                    str(res.content)[:640],
                )
                return res.structured_content, elapsed

            count = len((await client.list_tools()).tools)
            version = (await call("inspect_studio", {"kind": "version"}))[0]["data"]["version"]
            check(count == 82 and version == "1.12.6", "Mondo version mismatch")
            media, secs = await call("upload_media", {"kind": "song", "path": str(wav)})
            token = media["file"]
            check(sha(home / "uploads" / token) == h, "WAV changed")
            tell(
                dict(
                    status="ready",
                    **engine,
                    tools=count,
                    verified_laya=len(manifest["models"]),
                    audio_sha256=h,
                    upload_seconds=secs,
                    utc=now(),
                )
            )
            carrier = None
            previous = None
            while True:
                line = await asyncio.to_thread(sys.stdin.readline)
                if not line or not line.strip():
                    break
                invocation = json.loads(line)
                request = (
                    apply_delta(previous, invocation["patch"]) if "patch" in invocation else invocation["request"]
                )
                check(invocation["mode"] in ("full", "timing", "experimental", "repair", "pulse"), "unknown output")
                check(
                    set(request)
                    <= {
                        "kind",
                        "render_seed",
                        "title",
                        "storyboard",
                        "backend",
                        "style_id",
                        "song",
                        "vocab_selection",
                        "seed",
                        "bars_per_phrase",
                        "aspect",
                        "analysis_driver",
                        "direction",
                        "beats_per_bar",
                        "score_edits",
                    },
                    "only the tested local preview fields are allowed",
                )
                if "score_edits" in request:
                    clock_repair.check_edits(request["score_edits"])
                board = request["storyboard"]
                check(
                    board.get("enabled")
                    and set(board) <= {"enabled", "mode", "panels"}
                    and 1 <= len(board["panels"]) <= 24
                    and all(set(p) == {"direction"} and isinstance(p["direction"], str) for p in board["panels"]),
                    "only text panels are allowed",
                )
                check(
                    request["song"] == "song.wav"
                    and request["kind"] == "video"
                    and request["backend"] == "local_h3"
                    and request["analysis_driver"] == "mix",
                    "bad request",
                )
                check(request["seed"] == request["render_seed"] == 0, "seed")
                caches = list((home / "analysis").glob("*.json"))
                experimental = invocation["mode"] == "experimental"
                if experimental and carrier is not None and carrier.can_apply(request, engine, h):
                    try:
                        start = time.perf_counter()
                        reassigned = carrier.reassign(request, engine, h)
                    except (RuntimeError, ValueError, KeyError, TypeError, ImportError, PipelineError):
                        carrier = None
                    else:
                        check(not list((home / "runs").iterdir()), "unexpected production")
                        tell(
                            dict(
                                status="quote",
                                cache_before=len(caches),
                                cache_after=len(caches),
                                mcp_seconds=0.0,
                                quote=reassigned,
                                restrict_seconds=time.perf_counter() - start,
                                method="experimental_reassign",
                                runs=0,
                            )
                        )
                        previous = request
                        continue
                trial = None
                if invocation["mode"] in ("repair", "pulse"):
                    with wave.open(str(wav), "rb") as audio:
                        trial = clock_repair.Trial(request, h, audio.getnframes(), audio.getframerate())
                elapsed = []
                started = time.perf_counter()
                while True:
                    current = trial.current if trial is not None else request
                    response, secs = await call("preview_production", {"request": dict(current, song=token)})
                    elapsed.append(secs)
                    check(
                        response.pop("id", None) and not response["paid"] and "prompts" not in response,
                        "unexpected quote",
                    )
                    check(response["seed"] == response["render_seed"] == 0, "response seed")
                    after = list((home / "analysis").glob("*.json"))
                    check(len(after) == 1 and not list((home / "runs").iterdir()), "cache/runs")
                    if trial is None:
                        payload = (
                            timing.compact(timing.source(response, h)) if invocation["mode"] != "full" else response
                        )
                        break
                    payload = trial.step(response)
                    if payload is not None:
                        if invocation["mode"] == "pulse":
                            session = {
                                "audio": h,
                                "runs": 0,
                                "ticks": digest(payload),
                                "preview": trial.attempts[0]["preview_sha256"],
                                "checked_preview": trial.attempts[-1]["preview_sha256"],
                            }
                            payload = pulse_wire.pack(response, payload, session, h, trial.length)
                        break
                if experimental:
                    previous = request
                    carrier = None
                    if eligible(request):
                        try:
                            carrier = Rebind(request, response, engine, h)
                        except (RuntimeError, ValueError, KeyError, TypeError, ImportError, PipelineError):
                            carrier = None
                restrict_seconds = time.perf_counter() - started - sum(elapsed)
                tell(
                    dict(
                        status="quote",
                        method="mcp",
                        cache_before=len(caches),
                        cache_after=len(after),
                        mcp_seconds=sum(elapsed),
                        preview_times=elapsed,
                        quote=payload,
                        restrict_seconds=restrict_seconds,
                        runs=0,
                    )
                )
            tell(dict(status="closed", runs=len(list((home / "runs").iterdir())), utc=now()))
    finally:
        server.should_exit = True
        await task
        sock.close()


with tempfile.TemporaryDirectory(prefix="orpheus-mondo-") as tmp:
    asyncio.run(serve(Path(tmp).resolve()))
