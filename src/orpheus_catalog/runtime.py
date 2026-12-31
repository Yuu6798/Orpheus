"""Local prerequisite checks. Discovery never downloads or launches a renderer.

Catalog discovery checks files, bounded FFmpeg/Node versions and a loopback socket.
``doctor`` additionally probes browsers, configured tools and imports; neither mode
calls ensureBrowser or a package manager.
Passing these checks is not evidence that a particular production will succeed.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
from collections.abc import Hashable
from pathlib import Path
from typing import Any

from .resources import ROOT

DOCTOR_SCHEMA = "orpheus-doctor/0.1"
EXTRAS = {"analysis": "librosa", "fx": "cv2", "model3d": "model3d"}
NODE_PACKAGES = ("remotion", "@remotion/renderer", "@remotion/bundler", "react", "react-dom")


def check_result(name: str, status: str, reason: str, **details: Any) -> dict[str, Any]:
    return {"id": name, "status": status, "reason": reason, **details}


def loopback_check(timeout: float) -> dict[str, Any]:
    """Exercise bind, connect and a byte exchange on IPv4 localhost, then close both ends."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.settimeout(timeout)
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
                client.settimeout(timeout)
                client.connect(listener.getsockname())
                connection, _ = listener.accept()
                with connection:
                    connection.settimeout(timeout)
                    client.sendall(b"O")
                    if connection.recv(1) != b"O":
                        raise OSError("loopback byte exchange did not match")
        return check_result("loopback", "pass", "127.0.0.1 の bind・connect・受信を確認しました")
    except (OSError, ValueError) as error:
        return check_result("loopback", "fail", f"127.0.0.1 の通信が使えません: {type(error).__name__}: {error}")


def remotion_probe_env(path: str | Path) -> dict[str, str]:
    """Use the libraries shipped next to Remotion's macOS binary for this child only."""
    if platform.system() == "Darwin":
        return {"DYLD_LIBRARY_PATH": str(Path(path).parent)}
    return {}


class RuntimeProbe:
    def __init__(self, *, active: bool = False, root: Path | None = None, timeout: float = 3.0,
                 tools: dict[str, str] | None = None):
        if not math.isfinite(timeout) or not 0 < timeout <= 30:
            raise ValueError("timeout は 0 より大きく 30 秒以下にしてください")
        self.active, self.root, self.timeout = active, Path(root or ROOT).resolve(), float(timeout)
        self.tools = dict(tools or {})
        self.cache: dict[Hashable, dict[str, Any]] = {}

    def _cached(self, key: Hashable, function):
        if key not in self.cache:
            self.cache[key] = function()
        return copy.deepcopy(self.cache[key])

    def _run(self, argv: list[str], *, extra_env=None) -> tuple[bool, str]:
        try:
            result = subprocess.run(argv, cwd=self.root, stdin=subprocess.DEVNULL,
                                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                                    timeout=self.timeout, check=False, env={**os.environ, **extra_env} if extra_env else None)
        except subprocess.TimeoutExpired:
            hint = "。初回の読み込みが遅い場合は doctor --timeout 30 で再確認してください" if self.timeout < 30 else ""
            return False, f"timeout ({self.timeout:g} 秒){hint}"
        except OSError as error:
            return False, f"{type(error).__name__}: {error}"
        output = (result.stdout or result.stderr).strip()
        if result.returncode:
            return False, f"終了コード {result.returncode}: {output[-500:]}"
        return True, output

    def _executable(self, name: str, value: str | Path | None, source: str,
                    *, version_args=('--version',), pattern: str | None = None,
                    exact_path: bool = False, absolute_required: bool = False,
                    probe: bool | None = None, relative_to: Path | None = None) -> dict[str, Any]:
        if not value:
            return check_result(name, "fail", f"{name} の実行ファイルが見つかりません", source=source)
        path = Path(value)
        if absolute_required and not path.is_absolute():
            return check_result(name, "fail", f"{name} は実行側と同じく絶対パスで指定してください", source=source)
        if not exact_path and path.name == str(value):
            found = shutil.which(str(value))
            if found is None:
                return check_result(name, "fail", f"{name} を PATH から解決できません", source=source)
            path = Path(found)
        if not path.is_absolute():
            path = (relative_to or self.root) / path
        if not path.is_file() or not os.access(path, os.X_OK):
            return check_result(name, "fail", f"{name} を実行できるファイルがありません", path=str(path), source=source)
        details = {"path": str(path.resolve()), "source": source}
        if not (self.active if probe is None else probe):
            return check_result(name, "unknown", "実行ファイルはありますが起動は未検査です。doctor で確認できます", **details)
        env = remotion_probe_env(path) if source == "remotion" else {}
        passed, output = self._run([str(path), *version_args], extra_env=env)
        if not passed:
            return check_result(name, "fail", f"{name} の起動に失敗しました: {output}", **details)
        if pattern is not None and not re.search(pattern, output, re.IGNORECASE):
            return check_result(name, "unknown", f"{name} の版を識別できません", **details)
        lines = output.splitlines()
        version = next((line for line in lines if pattern and re.search(pattern, line, re.IGNORECASE)),
                       lines[0] if lines else "")[:240]
        if name == "node":
            match = re.match(r"v(\d+)\.", output)
            if match is None or int(match.group(1)) < 22:
                return check_result(name, "fail", "Node.js 22 以上が必要です", version=version, **details)
        return check_result(name, "pass", "版の取得と起動を確認しました", version=version, **details)

    def extra(self, extra: str) -> dict[str, Any]:
        def inspect():
            name, module = f"extra:{extra}", EXTRAS.get(extra)
            if module is None:
                return check_result(name, "unknown", "extra の検査方法が未定義です")
            try:
                found = importlib.util.find_spec(module) is not None
            except (ImportError, ValueError) as error:
                return check_result(name, "fail", f"import の場所を取得できません: {error}")
            if not found:
                return check_result(name, "fail", f"optional extra {extra} ({module}) がありません")
            if not self.active:
                return check_result(name, "pass", f"{module} を発見しました（import の実行は未検査）")
            passed, output = self._run([sys.executable, "-c",
                                       "import importlib,sys; m=importlib.import_module(sys.argv[1]); "
                                       "print(getattr(m,'__version__','import succeeded'))", module])
            return check_result(name, "pass" if passed else "fail",
                                "import を確認しました" if passed else f"import に失敗しました: {output}",
                                **({"version": output[:240]} if passed else {}))
        return self._cached(f"extra:{extra}", inspect)

    def _node(self):
        return self._executable("node", os.environ.get("ORPHEUS_NODE") or shutil.which("node"),
                                "ORPHEUS_NODE" if os.environ.get("ORPHEUS_NODE") else "PATH",
                                pattern=r"^v\d+\.", probe=True)

    def _package_path(self, name: str) -> Path | None:
        path = self.root / "node_modules" / name / "package.json"
        return path.resolve() if path.is_file() else None

    def _remotion(self):
        versions = {}
        if not (self.root / "package.json").is_file():
            return check_result("remotion", "fail", "Remotion にはソース一式と pnpm install --frozen-lockfile が必要です")
        try:
            wanted = json.loads((self.root / "package.json").read_text(encoding="utf-8")).get("dependencies", {})
            for name in NODE_PACKAGES:
                path = self._package_path(name)
                if path is None:
                    return check_result("remotion", "fail", f"プロジェクト依存 {name} がありません")
                version = json.loads(path.read_text(encoding="utf-8")).get("version")
                if not version or wanted.get(name) != version:
                    return check_result("remotion", "fail", f"{name} の版が package.json と一致しません")
                versions[name] = version
        except (OSError, ValueError) as error:
            return check_result("remotion", "unknown", f"依存の情報を読めません: {error}")
        if self.active:
            node = self.tool({"name": "node"})
            if node["status"] != "pass":
                return check_result("remotion", node["status"], "Node が使えず依存の import を確かめられません")
            passed, output = self._run([node["path"], "-e",
                                       "for (const n of JSON.parse(process.argv[1])) require(n); "
                                       "console.log('imports succeeded')", json.dumps(NODE_PACKAGES)])
            if not passed:
                return check_result("remotion", "fail", f"Remotion 依存を読み込めません: {output}")
        return check_result("remotion", "pass", "プロジェクト依存の版を確認しました", versions=versions)

    def _browser(self):
        configured = os.environ.get("ORPHEUS_BROWSER")
        if configured:
            return self._executable("browser", configured, "ORPHEUS_BROWSER", pattern=r"chrom(?:e|ium)|headless", exact_path=True)
        renderer = self._package_path("@remotion/renderer")
        if renderer is None:
            return check_result("browser", "fail", "Remotion と既存の管理ブラウザーがありません（取得しません）")
        machine = platform.machine().lower()
        if sys.platform == "win32":
            name, executable = "win64", "chrome-headless-shell.exe"
        elif sys.platform == "darwin":
            name, executable = ("mac-arm64" if machine in ("arm64", "aarch64") else "mac-x64"), "chrome-headless-shell"
        elif sys.platform.startswith("linux"):
            name = "linux-arm64" if machine in ("arm64", "aarch64") else "linux64"
            executable = "headless_shell" if name == "linux-arm64" else "chrome-headless-shell"
            try:
                os_release = Path("/etc/os-release").read_text(encoding="utf-8")
                if 'Amazon Linux' in os_release and 'VERSION="2023"' in os_release:
                    executable = "headless_shell"
            except OSError:
                pass
        else:
            return check_result("browser", "unknown", "この OS の Remotion 管理ブラウザーの場所は未確認です")
        cache = self.root / "node_modules/.remotion/chrome-headless-shell"
        binary = cache / name / f"chrome-headless-shell-{name}" / executable
        if not binary.is_file():
            return check_result("browser", "fail", "既存の Chrome Headless Shell がありません（取得しません）", path=str(binary))
        try:
            # This is only a reader for the pinned renderer's cache format. A changed
            # format is unknown, never permission to run ensureBrowser/download.
            source = (renderer.parent / "dist/browser/get-chrome-download-url.js").read_text(encoding="utf-8")
            expected = re.search(r"exports\.TESTED_VERSION\s*=\s*['\"]([^'\"]+)['\"]", source)
            installed = (cache / "VERSION").read_text(encoding="utf-8").strip()
        except OSError as error:
            return check_result("browser", "unknown", f"管理ブラウザーの版を確認できません: {error}")
        if expected is None:
            return check_result("browser", "unknown", "Remotion の管理ブラウザーの版形式が未対応です")
        if installed != expected.group(1):
            return check_result("browser", "fail", "管理ブラウザーの版が Remotion と不一致です（再取得しません）",
                                version=installed, expected_version=expected.group(1))
        return self._executable("browser", binary, "remotion-cache", pattern=r"chrom(?:e|ium)|headless")

    def _ffmpeg(self, requirement):
        # 3D resolves recipe values before its default. With no recipe/tool value,
        # a discovered bundle must not be presented as the selected executable.
        if requirement.get("context_tool"):
            if not self.tools.get("ffmpeg"):
                return check_result("ffmpeg", "unknown", "3D の recipe の FFmpeg 指定が未入力です。doctor --tool ffmpeg=PATH で検査できます")
            return self._executable("ffmpeg", self.tools["ffmpeg"], "--tool ffmpeg",
                                    version_args=("-version",), pattern=r"ffmpeg version")
        from mv_pipeline.ffmpeg_runtime import resolve_ffmpeg
        # Presence alone cannot establish this selection: a bundled binary may
        # be blocked, in which case the real command selects the PATH fallback.
        selected = resolve_ffmpeg(probe=True, timeout=self.timeout)
        details = {key: selected[key] for key in ("path", "source", "version", "fallbacks")}
        if selected.get("error") or not selected.get("path"):
            return check_result("ffmpeg", "fail", selected.get("error") or "FFmpeg がありません", **details)
        if self.active and selected["source"] != "bundled":
            details.update(self._ffmpeg_bundle_comparison(selected))
        state = "pass" if selected.get("runnable") is True else "fail" if selected.get("runnable") is False else "unknown"
        return check_result("ffmpeg", state, "実行側と同じ FFmpeg の版と起動を確認しました" if state == "pass" else "FFmpeg の起動を確認できません", **details)

    def _ffmpeg_bundle_comparison(self, selected):
        """A differing installed baseline is information, not an execution failure."""
        from mv_pipeline.ffmpeg_runtime import bundled_ffmpeg
        failed = next((row for row in selected["fallbacks"] if row["source"] == "bundled"), None)
        candidate = bundled_ffmpeg()
        if failed is not None:
            bundled = check_result("ffmpeg-bundled", "fail", failed["reason"], path=failed["path"], source="bundled")
        elif candidate and Path(candidate).resolve() == Path(selected["path"]).resolve():
            bundled = check_result("ffmpeg-bundled", "pass", "選択された実体は同梱版と同じです",
                                   path=candidate, source="bundled", version=selected["version"])
        else:
            bundled = self._executable("ffmpeg-bundled", candidate, "bundled", version_args=("-version",),
                                       pattern=r"^ffmpeg version\s+\S+")
            if bundled["status"] == "pass":
                match = re.search(r"ffmpeg version\s+(\S+)", bundled["version"])
                if match is None:
                    bundled.update(status="fail", reason="同梱 FFmpeg のバージョンを読み取れません")
                else:
                    bundled["version"] = match[1]
        warnings = []
        if bundled["status"] != "pass":
            warnings.append("同梱 FFmpeg の版を比較できません。bundled の理由を確認してください")
        elif selected["version"] != bundled["version"]:
            warnings.append(f"選択版 {selected['version']} は同梱版 {bundled['version']} と異なります。版差によって描画・解析の結果が変わる可能性があります")
        return {"bundled": bundled, "warnings": warnings}

    def _renderer_ffmpeg(self):
        # renderMedia starts its own FFmpeg even with ORPHEUS_FFMPEG set. Do not
        # substitute the shared Python-side selection for this prerequisite.
        name = "remotion-ffmpeg"
        if not self.active:
            return check_result(name, "unknown", "Remotion 同梱 FFmpeg の解決と起動は doctor で確認します")
        node = self.tool({"name": "node"})
        if node["status"] != "pass":
            return check_result(name, node["status"], "Remotion 同梱 FFmpeg を解決する Node が使えません")
        script = self.root / "renderer/tool-path.mjs"
        if not script.is_file():
            return check_result(name, "fail", "Remotion の tool-path.mjs がありません")
        passed, path = self._run([node["path"], str(script), "ffmpeg"])
        if not passed or not Path(path).is_absolute():
            return check_result(name, "fail", f"Remotion 同梱 FFmpeg を解決できません: {path[:500]}")
        return self._executable(name, path, "remotion", version_args=("-version",), exact_path=True,
                                pattern=r"^ffmpeg version\s+\S+")

    def _ffprobe(self):
        # media.probe uses FFmpeg alone unless this explicit override is set.
        configured = os.environ.get("ORPHEUS_FFPROBE")
        if not configured:
            return check_result("ffprobe", "pass", "不要です。動画の検査は FFmpeg だけで行います（ORPHEUS_FFPROBE の指定もありません）",
                                source="not-required")
        # It is invoked from the caller's cwd; Node and Remotion are instead launched with cwd=REPO.
        return self._executable("ffprobe", configured, "ORPHEUS_FFPROBE", version_args=("-version",),
                                pattern=r"ffprobe version", relative_to=Path.cwd())

    def _separate_project(self, project_rel: str, entry_cli: str | None = None) -> dict[str, Any]:
        project_dir = self.root / project_rel
        if not (project_dir / "pyproject.toml").is_file():
            return check_result(
                "separate-python",
                "fail",
                f"{project_rel}/pyproject.toml がありません",
                project=project_rel,
            )
        venv_dir = project_dir / ".venv"
        if sys.platform == "win32":
            venv_python = venv_dir / "Scripts" / "python.exe"
            cli_bin = venv_dir / "Scripts" / f"{entry_cli}.exe" if entry_cli else None
        else:
            venv_python = venv_dir / "bin" / "python"
            cli_bin = venv_dir / "bin" / entry_cli if entry_cli else None
        if not venv_python.is_file():
            return check_result(
                "separate-python",
                "fail",
                f"{project_rel} の仮想環境が未作成です（uv sync --locked --project {project_rel} で準備できます）",
                project=project_rel,
            )
        if cli_bin is not None and not cli_bin.is_file():
            return check_result(
                "separate-python",
                "fail",
                f"{project_rel} のコマンド入口 {entry_cli} が見つかりません（uv sync --locked --project {project_rel}）",
                project=project_rel,
                path=str(venv_python),
            )
        details: dict[str, Any] = {"project": project_rel, "path": str(venv_python.absolute())}
        if not self.active:
            return check_result(
                "separate-python",
                "pass",
                f"{project_rel} の仮想環境と入口を確認しました（起動は doctor で確認できます）",
                **details,
            )
        target_bin = str(cli_bin if cli_bin is not None else venv_python)
        passed, output = self._run([target_bin, "--version"], extra_env={"ORPHEUS_AGENT": ""})
        if not passed:
            return check_result(
                "separate-python",
                "fail",
                f"{project_rel} の起動に失敗しました: {output}",
                **details,
            )
        version = (output.splitlines()[0] if output else "")[:240]
        return check_result(
            "separate-python",
            "pass",
            f"{project_rel} の仮想環境の起動を確認しました",
            version=version,
            **details,
        )

    def tool(self, requirement: dict[str, Any]) -> dict[str, Any]:
        name = requirement["name"]
        def inspect():
            if name == "loopback":
                return loopback_check(min(self.timeout, 1.0))
            if name == "ffmpeg":
                return self._ffmpeg(requirement)
            if name == "ffprobe":
                return self._ffprobe()
            if name == "remotion-ffmpeg":
                return self._renderer_ffmpeg()
            if name == "node":
                return self._node()
            if name == "remotion":
                return self._remotion()
            if name == "browser":
                return self._browser()
            if name == "blender":
                if not self.tools.get("blender"):
                    return check_result(name, "unknown", "recipe の Blender 指定が未入力です。doctor --tool blender=PATH で検査できます")
                return self._executable(name, self.tools["blender"], "--tool blender", pattern=r"Blender \d+\.",
                                        exact_path=True, absolute_required=True)
            if name == "separate-python" and requirement.get("project"):
                return self._separate_project(str(requirement["project"]), requirement.get("entry_cli"))
            return check_result(name, "unknown", "設定値または検査方法が未確定です")
        key = ("tool", tuple(sorted(requirement.items())))
        return self._cached(key, inspect)


def _state(checks):
    if any(item["status"] == "fail" for item in checks):
        return False
    if any(item["status"] == "unknown" for item in checks):
        return None
    return True


def _blocked(checks, capability=None):
    return [{"requirement": check["id"], "status": check["status"], "reason": check["reason"],
             **({"capability": capability} if capability else {})}
            for check in checks if check["status"] != "pass"]


def capability_checks(item, probe):
    availability, requires = item["availability"], item["requires"]
    checks = []
    if not availability["available"]:
        checks.append(check_result("component", "fail", availability.get("reason") or "コマンドまたは extra がありません"))
    if item["kind"] == "command-group":
        return [*checks, check_result("subcommand", "unknown", "実行するサブコマンドを選んでください")]
    checks.extend(probe.extra(extra) for extra in requires["extras"])
    for requirement in requires["tool_requirements"]:
        if requirement.get("required", True):
            req = requirement
            if req.get("name") == "separate-python":
                raw_argv = (item.get("entrypoint") or {}).get("argv") or []
                argv: list[str] = [str(tok) for tok in raw_argv]
                if "--project" in argv:
                    idx = argv.index("--project")
                    if idx + 1 < len(argv):
                        req = {
                            **req,
                            "project": argv[idx + 1],
                            **({"entry_cli": argv[idx + 2]} if idx + 2 < len(argv) else {}),
                        }
            check = probe.tool(req)
            if (item["id"] == "mv.song" and requirement.get("name") == "ffmpeg" and probe.active
                    and check.get("status") == "pass" and check.get("path")):
                from mv_pipeline.song.runtime import check_ffmpeg
                status, reason = check_ffmpeg(check["path"], timeout=probe.timeout)
                check = {**check, "status": status, "reason": reason}
            checks.append(check)
    if any(requires[effect]["mode"] == "unknown" for effect in ("external_process", "network")):
        checks.append(check_result("runtime-metadata", "unknown", "通信または外部プロセスの必要条件が未宣言です"))
    return checks


def apply_runtime(catalog, *, probe=None, targets=None):
    """Enrich existing availability without changing the meaning of available/reason.

    Only explicitly declared equivalent alternatives may be suggested, and only
    after their own required dependencies pass. Optional workflow steps do not block.
    """
    probe = probe or RuntimeProbe()
    by_id = {item["id"]: item for key in ("capabilities", "workflows") for item in catalog[key]}
    selected = set(by_id if targets is None else targets)
    pending = list(selected)
    while pending:
        item = by_id[pending.pop()]
        dependencies = [step["capability"] for step in item.get("steps", []) if step.get("required", True)]
        dependencies += [alternative["id"] for alternative in item.get("alternatives", [])]
        for name in dependencies:
            if name in by_id and name not in selected:
                selected.add(name)
                pending.append(name)
    reports = {}
    for item in catalog["capabilities"]:
        if item["id"] not in selected:
            continue
        checks = capability_checks(item, probe)
        reports[item["id"]] = checks
        item["availability"].update(runnable=_state(checks), blocked_by=_blocked(checks),
                                    runtime_check="probe" if probe.active else "discovery")
    for item in catalog["workflows"]:
        if item["id"] not in selected:
            continue
        blocks = []
        for step in item["steps"]:
            if not step.get("required", True):
                continue
            dependency = by_id[step["capability"]]
            blocks.extend({**block, "capability": dependency["id"]} for block in dependency["availability"]["blocked_by"])
        item["availability"].update(runnable=_state(blocks), blocked_by=blocks,
                                    runtime_check="probe" if probe.active else "discovery")
        reports[item["id"]] = [check for step in item["steps"] if step.get("required", True)
                               for check in reports.get(step["capability"], [])]
    for item in catalog["workflows"]:
        if item["id"] not in selected:
            continue
        item["availability"].pop("alternative", None)
        if item["availability"].get("runnable") is True:
            continue
        for alternative in item.get("alternatives", []):
            other = by_id.get(alternative["id"])
            if other and other["availability"].get("runnable") is True:
                item["availability"]["alternative"] = {"id": other["id"], "scope": alternative["scope"]}
                break
    return reports


def doctor(catalog, *, target=None, timeout=3.0, tools=None, root=None):
    probe = RuntimeProbe(active=True, timeout=timeout, tools=tools, root=root)
    if target is not None:
        by_id = {item["id"]: item for key in ("capabilities", "workflows") for item in catalog[key]}
        reports = apply_runtime(catalog, probe=probe, targets=[target])
        checks = reports[target]
        availability = copy.deepcopy(by_id[target]["availability"])
    else:
        from .capability_catalog import TOOL_RESOLUTION
        checks = [probe.tool({"name": name, **TOOL_RESOLUTION[name]})
                  for name in ("ffmpeg", "ffprobe", "node", "remotion", "remotion-ffmpeg", "browser", "loopback", "blender")]
        checks += [probe.extra(extra) for extra in EXTRAS]
        availability = {"runnable": _state(checks), "blocked_by": _blocked(checks), "runtime_check": "probe"}
    unique = {json.dumps(check, sort_keys=True): check for check in checks}
    return {"schema_version": DOCTOR_SCHEMA, "maturity": "experimental", "target": target,
            "scope": "実行前提の軽量検査。描画・作品の成功や採用は判定しません。取得・導入は行いません。",
            "timeout_s": timeout, "availability": availability, "checks": list(unique.values())}
