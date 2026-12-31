"""Official zero-dependency stdio MCP (Model Context Protocol) server for Orpheus (`orpheus mcp`).

Exposes in-memory catalog search, targeted documentation excerpts, dynamic file-aware
recipe templates, JSON format schemas, empirical agent evaluations, environment doctor,
and workflow plan/check tools over JSON-RPC 2.0 (supporting both newline-delimited MCP
stdio framing and Content-Length header framing).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path
from typing import Any, BinaryIO

from . import architecture, docs_reader, formats
from .agent_mode import exec_capability, resolve_capability_argv
from .capability_catalog import CatalogError, build_catalog, get_item
from .evaluations import EvaluationError, brief_evaluations, evaluation_records
from .resources import ROOT
from .runtime import RuntimeProbe, apply_runtime, doctor
from .templates import generate_template

MCP_CONFIG_SCHEMA = "orpheus-mcp-config/0.1"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = SUPPORTED_PROTOCOL_VERSIONS[0]


def _server_version() -> str:
    try:
        return metadata.version("orpheus-mv-pipeline")
    except metadata.PackageNotFoundError:
        return "0.1.0-source"


MCP_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "orpheus_search",
        "description": "自然言語の目的から Orpheus の推奨 workflow と道具（能力 ID）を逆引きします。まずこれで入口を探してください。",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        "inputSchema": {
            "type": "object",
            "required": ["query"],
            "properties": {
                "query": {
                    "type": "string",
                    "description": "やりたい目的（例: 歌詞付きMVの下書きを作る、設定画から3D人形を作る）",
                },
                "domain": {
                    "type": "string",
                    "description": "対象領域での絞り込み（例: 2d, model3d, dance, catalog）",
                },
                "kind": {"type": "string", "enum": ["command", "command-group", "operation", "workflow"]},
                "maturity": {"type": "string", "enum": ["stable", "verified", "experimental", "external"]},
                "available_only": {"type": "boolean", "default": False},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 5},
                "brief": {
                    "type": "boolean",
                    "default": True,
                    "description": "トークン節約用の要点形式（推奨 true）",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "orpheus_show",
        "description": "1つの能力または workflow の引数・前提条件・実行可能性・starter コマンドを詳しく返します。",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        "inputSchema": {
            "type": "object",
            "required": ["id"],
            "properties": {
                "id": {
                    "type": "string",
                    "description": "能力または workflow の ID（例: workflow.lyric_mv_draft, daedalus.look）",
                },
                "brief": {"type": "boolean", "default": True, "description": "評価履歴を省いてコンパクトに返す"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "orpheus_docs",
        "description": "Markdown 資料全体を開かずに、指定した能力 ID や見出しに該当する節だけを切り出して返します。",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        "inputSchema": {
            "type": "object",
            "required": ["targets"],
            "properties": {
                "targets": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "description": "能力/workflow ID の配列、または docs/... のファイルパス（1件）",
                },
                "section": {"type": "string", "description": "docs/... 指定時に取り出す見出し名"},
                "toc": {
                    "type": "boolean",
                    "default": False,
                    "description": "見出し一覧（行番号・字数つき）だけを返す",
                },
                "max_chars": {"type": "integer", "minimum": 200, "maximum": 50000, "default": 8000},
                "as_text": {"type": "boolean", "default": True, "description": "節ごとの Markdown 本文として返す"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "orpheus_template",
        "description": "能力 ID・workflow ID・JSON 形式名・model3d 操作名から最小動作レシピ JSON とコマンド雛形を生成します。for_paths に GLB/OBJ/NPZ/JSON/WAV/画像/フォルダを渡すと実在する骨名・材質名・部位名を自動抽出して埋め込みます。",
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "openWorldHint": False},
        "inputSchema": {
            "type": "object",
            "required": ["id"],
            "properties": {
                "id": {
                    "type": "string",
                    "description": "能力 ID・workflow ID・JSON 形式名（例: fx-shot, daedalus.look, semantic-map）",
                },
                "for_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "語彙（骨名・材質名・部位名・寸法）を抽出する手元のファイルやフォルダのパス",
                },
                "out_path": {
                    "type": "string",
                    "description": "指定時は生成した JSON 雛形をこのパスへアトミックに書き出す",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "orpheus_formats",
        "description": "Orpheus が読み書きする JSON データ契約・形式の一覧、または指定形式の JSON Schema と互換方針を返します。",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "形式名（例: fx-shot, model3d-recipe）。省略時は一覧"},
                "role": {"type": "string", "enum": sorted(formats.ROLES)},
                "include_schema": {
                    "type": "boolean",
                    "default": False,
                    "description": "name 指定時に JSON Schema 本体を返す",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "orpheus_evaluations",
        "description": "paired_agent_run 等の実測効果記録（トークン増減・時間・技術通過率）を検索します。",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "対象の能力または workflow ID"},
                "kind": {"type": "string", "enum": ["paired_agent_run", "static_proxy", "records_review"]},
                "eval_id": {"type": "string", "description": "1件の詳細を開く記録 ID"},
                "brief": {"type": "boolean", "default": True},
                "per_kind": {"type": "integer", "minimum": 1, "maximum": 50, "default": 5},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "orpheus_doctor",
        "description": "FFmpeg・Node・オプション extra・tools/* 別仮想環境などのローカル実行前提を軽量検査します（導入や描画はしません）。",
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "検査対象の能力または workflow ID（省略時は全体）"},
                "timeout": {"type": "number", "exclusiveMinimum": 0, "maximum": 30, "default": 3.0},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "orpheus_workflow",
        "description": "本制作の用途別工程計画（mv workflow plan）または完了・未確認検査（mv workflow check）を実行します。",
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "openWorldHint": False},
        "inputSchema": {
            "type": "object",
            "required": ["action", "target"],
            "properties": {
                "action": {"type": "string", "enum": ["plan", "check"]},
                "target": {
                    "type": "string",
                    "description": "plan 時はプロジェクト/spec パス、check 時は保存済み plan JSON パス",
                },
                "purpose": {
                    "type": "string",
                    "description": "plan 時の用途（例: lyric-mv, dance-edit, fx-timeline）",
                },
                "out": {"type": "string", "description": "出力先パス（省略可）"},
                "brief": {"type": "boolean", "default": True},
            },
            "additionalProperties": False,
        },
    },
)

MCP_RESOURCES: tuple[dict[str, Any], ...] = (
    {
        "uri": "orpheus://catalog/overview",
        "name": "Orpheus Capability Overview",
        "description": "コンポーネント状態・能力件数・主要 workflow の一覧",
        "mimeType": "application/json",
    },
    {
        "uri": "orpheus://architecture/roles",
        "name": "Orpheus Ecosystem Package Boundaries",
        "description": "6パッケージの単一責務と許可される依存境界",
        "mimeType": "application/json",
    },
    {
        "uri": "orpheus://formats/index",
        "name": "Orpheus JSON Formats Registry",
        "description": "登録済み JSON 形式と互換方針の一覧",
        "mimeType": "application/json",
    },
)


def build_client_config(*, root: Path | None = None) -> dict[str, Any]:
    """Return a ready-to-paste MCP client configuration snippet."""
    repo_root = Path(root or ROOT).resolve()
    resolved = resolve_capability_argv(["orpheus", "mcp"], root=repo_root)
    return {
        "schema_version": MCP_CONFIG_SCHEMA,
        "mcpServers": {
            "orpheus": {
                "command": resolved[0],
                "args": resolved[1:],
                "cwd": str(repo_root),
                "env": {"ORPHEUS_AGENT": "1"},
            }
        },
    }


class OrpheusMcpServer:
    """In-memory MCP request router over Orpheus's catalog and tools."""

    def __init__(self, *, root: Path | None = None) -> None:
        self.root = Path(root or ROOT).resolve()
        self._catalog_cache: dict[str, Any] | None = None

    def _catalog(self) -> dict[str, Any]:
        if self._catalog_cache is None:
            self._catalog_cache = build_catalog(runtime=False)
        return self._catalog_cache

    def handle_message(self, message: Mapping[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 request or notification; returns None for notifications."""
        if not isinstance(message, Mapping) or message.get("jsonrpc") != "2.0":
            return self._error(
                message.get("id") if isinstance(message, Mapping) else None, -32600, "Invalid JSON-RPC 2.0 request"
            )

        method = message.get("method")
        has_id = "id" in message
        req_id = message.get("id")
        if not isinstance(method, str) or (has_id and type(req_id) not in (str, int)):
            return self._error(None, -32600, "Invalid method or request id")
        params = message.get("params", {})
        if not isinstance(params, Mapping):
            return self._error(req_id, -32602, "params must be an object") if has_id else None

        if not has_id:
            # Notifications (e.g. notifications/initialized, notifications/cancelled) never emit a response
            return None

        try:
            if method == "initialize":
                requested_ver = str(params.get("protocolVersion") or DEFAULT_PROTOCOL_VERSION)
                negotiated = (
                    requested_ver if requested_ver in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
                )
                return self._result(
                    req_id,
                    {
                        "protocolVersion": negotiated,
                        "capabilities": {"tools": {"listChanged": False}, "resources": {"listChanged": False}},
                        "serverInfo": {"name": "orpheus", "version": _server_version()},
                        "instructions": (
                            "Orpheus Agent-Native MCP Server. Use orpheus_search (brief=true) first to find workflows/tools, "
                            "orpheus_docs to read targeted sections without opening full files, and orpheus_template with for_paths "
                            "to generate minimal recipes populated with actual bone/material names."
                        ),
                    },
                )
            if method == "ping":
                return self._result(req_id, {})
            if method == "tools/list":
                return self._result(req_id, {"tools": list(MCP_TOOLS)})
            if method == "tools/call":
                tool_name = params.get("name")
                if not isinstance(tool_name, str) or not any(tool["name"] == tool_name for tool in MCP_TOOLS):
                    return self._error(req_id, -32602, "Unknown or missing tool name")
                tool_args = params.get("arguments", {})
                if not isinstance(tool_args, Mapping):
                    return self._error(req_id, -32602, "tool arguments must be an object")
                return self._result(req_id, self._call_tool(tool_name, tool_args))
            if method == "resources/list":
                return self._result(req_id, {"resources": list(MCP_RESOURCES)})
            if method == "resources/read":
                uri = params.get("uri")
                if not isinstance(uri, str) or not uri:
                    return self._error(req_id, -32602, "Missing resource URI")
                return self._result(req_id, self._read_resource(uri))
            return self._error(req_id, -32601, f"Method not found: {method}")
        except CatalogError as exc:
            if method == "resources/read":
                return self._error(req_id, -32002, exc.message)
            return self._result(
                req_id,
                self._tool_payload(
                    {"ok": False, "error": {"code": exc.code, "message": exc.message, "details": exc.details}},
                    is_error=True,
                ),
            )
        except Exception as exc:
            return self._error(req_id, -32603, f"{type(exc).__name__}: {exc}")

    @staticmethod
    def _result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    @staticmethod
    def _tool_payload(data: Any, *, is_error: bool = False, text_override: str | None = None) -> dict[str, Any]:
        text = text_override if text_override is not None else json.dumps(data, ensure_ascii=False)
        out: dict[str, Any] = {
            "content": [{"type": "text", "text": text}],
            "isError": is_error,
        }
        if isinstance(data, Mapping):
            out["structuredContent"] = dict(data)
        return out

    def _tool_search(self, args: Mapping[str, Any]) -> dict[str, Any]:
        from .capabilities_cli import _search_with_runtime, brief_result

        catalog = self._catalog()
        query = str(args.get("query") or "").strip()
        req_limit = int(args.get("limit", 5))
        is_brief = bool(args.get("brief", True))
        fetch_limit = min(100, req_limit + 8) if is_brief else req_limit
        result = _search_with_runtime(
            catalog,
            query,
            domain=args.get("domain"),
            kind=args.get("kind"),
            maturity=args.get("maturity"),
            available_only=bool(args.get("available_only", False)),
            limit=fetch_limit,
        )
        return self._tool_payload(brief_result(result, limit=req_limit) if is_brief else result)

    def _tool_show(self, args: Mapping[str, Any]) -> dict[str, Any]:
        catalog = self._catalog()
        target_id = str(args.get("id") or "").strip()
        item = get_item(catalog, target_id)
        apply_runtime(catalog, targets=[target_id], probe=RuntimeProbe(root=self.root))
        payload = {k: v for k, v in item.items() if k != "evaluations"} if args.get("brief", True) else item
        return self._tool_payload(payload)

    def _tool_docs(self, args: Mapping[str, Any]) -> dict[str, Any]:
        catalog = self._catalog()
        targets = [str(t) for t in (args.get("targets") or ())]
        if not targets:
            raise CatalogError("ARGUMENT_ERROR", "targets を 1 件以上指定してください")
        max_chars = int(args.get("max_chars", 8000))
        section = args.get("section")
        toc = bool(args.get("toc", False))
        as_text = bool(args.get("as_text", True))
        if len(targets) > 1:
            doc_res = docs_reader.excerpts_for_items([get_item(catalog, t) for t in targets], max_chars=max_chars)
        elif section is not None:
            doc_res = docs_reader.section_excerpt(targets[0], str(section), max_chars=max_chars)
        elif docs_reader.looks_like_path(targets[0]):
            if not toc:
                raise CatalogError(
                    "ARGUMENT_ERROR", "ファイルパス指定時は section または toc=true を指定してください"
                )
            doc_res = docs_reader.toc_for_path(targets[0])
        else:
            item = get_item(catalog, targets[0])
            doc_res = (
                docs_reader.toc_for_item(item) if toc else docs_reader.excerpt_for_item(item, max_chars=max_chars)
            )
        text_body = docs_reader.render_text(doc_res) if (as_text and not toc) else None
        return self._tool_payload(doc_res, text_override=text_body)

    def _tool_template(self, args: Mapping[str, Any]) -> dict[str, Any]:
        target_id = str(args.get("id") or "").strip()
        for_paths = [str(p) for p in (args.get("for_paths") or ())]
        tpl = generate_template(self._catalog(), target_id, for_paths=for_paths, out_path=args.get("out_path"))
        return self._tool_payload(tpl)

    def _tool_formats(self, args: Mapping[str, Any]) -> dict[str, Any]:
        fmt_name = args.get("name")
        if fmt_name:
            res = formats.schema(str(fmt_name)) if args.get("include_schema") else formats.show(str(fmt_name))
        else:
            res = formats.listing(role=args.get("role"))
        return self._tool_payload(res)

    def _tool_evaluations(self, args: Mapping[str, Any]) -> dict[str, Any]:
        try:
            records = evaluation_records(target=args.get("target"))
        except EvaluationError as exc:
            raise CatalogError("INVALID_EVALUATIONS", str(exc), errors=exc.errors) from exc
        if args.get("kind"):
            records = [r for r in records if r["kind"] == args["kind"]]
        if args.get("eval_id"):
            records = [r for r in records if r["id"] == args["eval_id"]]
            if not records:
                raise CatalogError("NOT_FOUND", f"評価記録が見つかりません: {args['eval_id']}")
        res = (
            brief_evaluations(records, per_kind=int(args.get("per_kind", 5)))
            if args.get("brief", True) and not args.get("eval_id")
            else {"count": len(records), "evaluations": records}
        )
        return self._tool_payload(res)

    def _tool_doctor(self, args: Mapping[str, Any]) -> dict[str, Any]:
        catalog = self._catalog()
        target = args.get("target")
        if target is not None:
            get_item(catalog, str(target))
        rep = doctor(catalog, target=target, timeout=float(args.get("timeout", 3.0)), root=self.root)
        return self._tool_payload(rep)

    def _tool_workflow(self, args: Mapping[str, Any]) -> dict[str, Any]:
        action = str(args.get("action") or "")
        target = str(args.get("target") or "")
        if action not in ("plan", "check") or not target:
            raise CatalogError("ARGUMENT_ERROR", "action ('plan' | 'check') と target が必要です")
        extra_argv = [target]
        if action == "plan":
            purpose = args.get("purpose")
            if not purpose:
                raise CatalogError("ARGUMENT_ERROR", "action='plan' には purpose が必要です")
            extra_argv.extend(["--purpose", str(purpose)])
        if args.get("out"):
            extra_argv.extend(["--out", str(args["out"])])
        if args.get("brief", True):
            extra_argv.append("--brief")
        code, exec_res = exec_capability(
            self._catalog(), f"mv.workflow.{action}", extra_argv, timeout=30.0, root=self.root
        )
        # An incomplete workflow is a successful inspection with a nonzero status.
        output = exec_res["output"]
        inspected = isinstance(output, Mapping) and output.get("ok") is True
        return self._tool_payload(exec_res, is_error=bool(code and not inspected))

    def _call_tool(self, name: str, args: Mapping[str, Any]) -> dict[str, Any]:
        # Reuse the catalog's existing validator only for tool requests. The
        # JSON-RPC transport and capability negotiation use the standard library.
        from jsonschema import Draft202012Validator

        spec = next(tool for tool in MCP_TOOLS if tool["name"] == name)
        for issue in Draft202012Validator(spec["inputSchema"]).iter_errors(args):
            raise CatalogError("ARGUMENT_ERROR", f"{issue.json_path}: {issue.message}", rule=issue.validator)
        handlers = {
            "orpheus_search": self._tool_search,
            "orpheus_show": self._tool_show,
            "orpheus_docs": self._tool_docs,
            "orpheus_template": self._tool_template,
            "orpheus_formats": self._tool_formats,
            "orpheus_evaluations": self._tool_evaluations,
            "orpheus_doctor": self._tool_doctor,
            "orpheus_workflow": self._tool_workflow,
        }
        return handlers[name](args)

    def _read_resource(self, uri: str) -> dict[str, Any]:
        catalog = self._catalog()
        from .capabilities_cli import brief_item

        if uri == "orpheus://catalog/overview":
            body = {
                "schema_version": catalog["schema_version"],
                "components": catalog["components"],
                "coverage": catalog["coverage"],
                "workflows": [brief_item(w) for w in catalog["workflows"]],
            }
        elif uri == "orpheus://architecture/roles":
            body = {
                "packages": [
                    {
                        "package": role.package,
                        "root": role.root,
                        "responsibility": role.responsibility,
                        "canonical_for": list(role.canonical_for),
                        "allowed_ecosystem_imports": sorted(role.allowed_ecosystem_imports),
                    }
                    for role in architecture.ECOSYSTEM_ROLES
                ]
            }
        elif uri == "orpheus://formats/index":
            body = formats.listing()
        else:
            raise CatalogError("NOT_FOUND", f"未登録の MCP リソースです: {uri}", uri=uri)

        return {
            "contents": [
                {
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": json.dumps(body, ensure_ascii=False, indent=2),
                }
            ]
        }


def _read_message(stream: BinaryIO) -> tuple[bytes | None, str]:
    """Read one JSON-RPC message from binary stdin, auto-detecting Content-Length vs JSONL."""
    while True:
        line = stream.readline()
        if not line:
            return None, "jsonl"
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            size = stripped.split(b":", 1)[1].strip()
            # Consume remaining headers until blank line
            while True:
                hdr = stream.readline()
                if not hdr or not hdr.strip():
                    break
            if not size.isdigit():
                return b"", "header"
            length = int(size)
            payload = stream.read(length)
            return (payload if len(payload) == length else b""), "header"
        return stripped, "jsonl"


def _write_message(stream: BinaryIO, response: Mapping[str, Any], framing: str) -> None:
    encoded = json.dumps(response, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if framing == "header":
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stream.write(header)
        stream.write(encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


def serve_stdio(
    stdin: BinaryIO | None = None,
    stdout: BinaryIO | None = None,
    *,
    root: Path | None = None,
) -> int:
    """Run the synchronous MCP stdio server loop until EOF."""
    in_stream = stdin if stdin is not None else sys.stdin.buffer
    out_stream = stdout if stdout is not None else sys.stdout.buffer
    server = OrpheusMcpServer(root=root)

    while True:
        framing = "jsonl"
        try:
            payload, framing = _read_message(in_stream)
            if payload is None:
                return 0
            msg = json.loads(payload.decode("utf-8"))
        except (ValueError, OverflowError, RecursionError) as exc:
            err = OrpheusMcpServer._error(None, -32700, f"Parse error: {exc}")
            _write_message(out_stream, err, framing)
            continue
        reply = server.handle_message(msg)
        if reply is not None:
            _write_message(out_stream, reply, framing)
