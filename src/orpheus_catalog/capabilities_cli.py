"""Orpheus の能力カタログを AI と人が JSON で読むための CLI。"""
from __future__ import annotations

import argparse
import json
import sys
from importlib import metadata
from pathlib import Path
from typing import Any, Never

from .capability_catalog import CatalogError, _search_catalog, build_catalog, filter_items, get_item
from .capability_score import _normal
from .console import configure_output, write_stdout
from .evaluations import (
    EVALUATION_KINDS,
    EVALUATIONS_SCHEMA,
    EvaluationError,
    brief_evaluations,
    evaluation_records,
    is_orpheus_command,
)
from .formats import ROLES
from .promotion import CHECKS as PROMOTION_CHECKS
from .resources import SOURCE_TREE
from .schemas import load_schema
from .schemas import names as schema_names

DEFAULT_DOCS_MAX_CHARS = 8000
FORMAT_KEYS = ("schema_version", "schema", "format")


BRIEF_SCHEMA = "orpheus-capability-brief/0.2"
BRIEF_HELP = ("結果ごとに id・kind・maturity・score・summary・docs・登録状態（available）・実行前提（runnable・blocked_by）・"
              "workflow の starters のコマンドだけを、字下げなしの JSON で出す（詳しくは show ID）")
# 引数を直せばやり直せる失敗（環境や記録の破損ではない）
RETRYABLE = {
    "ARGUMENT_ERROR",
    "EMPTY_QUERY",
    "BAD_LIMIT",
    "NOT_FOUND",
    "NOT_EXECUTABLE",
    "BAD_DOCS_PATH",
    "AMBIGUOUS_SECTION",
    "BAD_MAX_CHARS",
}


class JsonArgumentParser(argparse.ArgumentParser):
    """help 以外の構文エラーを、stderr の自由文でなく構造化エラーへ渡す。"""

    def _parse_known_args(self, arg_strings: list[str], namespace: argparse.Namespace, *args: Any, **kwargs: Any):
        self._raw_argv = tuple(arg_strings)
        return super()._parse_known_args(arg_strings, namespace, *args, **kwargs)

    def error(self, message: str) -> Never:
        from .agent_mode import suggest_cli_tokens

        hints = suggest_cli_tokens(self, getattr(self, "_raw_argv", ()), message)
        raise CatalogError("ARGUMENT_ERROR", message, **hints)


def parser() -> argparse.ArgumentParser:
    p = JsonArgumentParser(
        prog="orpheus",
        description="Orpheus の道具と目的別 workflow を検索・表示し、実行前提を調べる",
    )
    try:
        version = metadata.version("orpheus-mv-pipeline")
    except metadata.PackageNotFoundError:
        version = "source"
    p.add_argument("--version", action="version", version=f"orpheus {version}")
    p.add_argument("--compact", action="store_true", help="JSON を改行なしで出す")
    commands = p.add_subparsers(dest="command", required=True)

    capabilities = commands.add_parser("capabilities", help="現在見える能力の一覧")
    _filters(capabilities, include_workflow=False)

    search = commands.add_parser("search", help="自然言語の目的から workflow と道具を逆引きする")
    search.add_argument("query", nargs="+", help="例: 目の破綻を確認して直したい")
    _filters(search)
    search.add_argument("--limit", type=int, default=10)
    search.add_argument("--brief", action="store_true", help=BRIEF_HELP)

    show = commands.add_parser("show", help="1 つの能力または workflow の詳細")
    show.add_argument("id")
    show.add_argument("--brief", action="store_true", help="評価履歴だけを省き、引数・手順・実行条件を含む詳細を1行の JSON で出す")

    workflows = commands.add_parser("workflows", help="目的別 workflow の一覧または検索")
    workflows.add_argument("--query", help="workflow だけを目的で検索する")
    workflows.add_argument("--domain")
    workflows.add_argument("--maturity", choices=["stable", "verified", "experimental", "external"])
    workflows.add_argument("--available-only", action="store_true")
    workflows.add_argument("--parameter-status", choices=["schema", "cli", "docs", "undocumented"])
    workflows.add_argument("--machine-readable-only", action="store_true",
                           help="必須工程のパラメーターがすべてschemaまたはCLIで読めるworkflowだけ")
    workflows.add_argument("--limit", type=int, default=20)
    workflows.add_argument("--brief", action="store_true", help=BRIEF_HELP)

    schema = commands.add_parser("schema", help="カタログ・検索結果・CLI応答の公開JSON Schema")
    schema.add_argument("name", choices=schema_names())

    commands.add_parser("validate", help="カタログのJSON Schemaと内部参照を検査する")

    diagnostic = commands.add_parser("doctor", help="実行前提を軽量検査する（実験的。取得・導入・描画はしない）")
    diagnostic.add_argument("target", nargs="?", metavar="ID", help="能力または workflow の ID。省略時は標準の実行環境を検査")
    diagnostic.add_argument("--timeout", type=float, default=3.0, metavar="SECONDS", help="各プロセス検査の上限（0 より大きく 30 秒以下。既定 3 秒）")
    diagnostic.add_argument("--tool", action="append", default=[], metavar="NAME=PATH",
                            help="検査する Blender または 3D FFmpeg の明示パス。実行側の設定は変更しない")

    docs = commands.add_parser("docs", help="ID の資料から、その道具に触れる節だけを出す（資料の全体は開かない）")
    docs.add_argument("target", metavar="TARGET", nargs="+",
                      help="カタログの ID（例: model3d.check.animation）。いくつも並べると 1 回でまとめて出す。"
                           "--section と --toc では 1 つだけで、docs/ の下の .md も渡せる")
    view = docs.add_mutually_exclusive_group()
    view.add_argument("--toc", action="store_true", help="資料の見出しの一覧（level・行番号・節の字数。字数は下位の節を含む）")
    view.add_argument("--section", metavar="HEADING",
                      help="TARGET に docs/ の下の .md を渡し、この見出しの節を出す（バッククォートと前後の空白を除いて完全一致。"
                           "無ければ部分一致が 1 つだけのとき）")
    docs.add_argument("--max-chars", type=int, default=DEFAULT_DOCS_MAX_CHARS,
                      help="出す本文の字数の上限（既定 8000）。収まらない節は more に回す")
    docs.add_argument("--text", action="store_true",
                      help="JSON の代わりに、節ごとに <!-- FILE:LINE 見出しの道筋 --> の 1 行と本文を出す")

    evaluations = commands.add_parser("evaluations", help="道具を使うと何が変わったかを測った記録（効果の記録）")
    evaluations.add_argument("--target", metavar="ID", help="この道具・workflow を対象にした記録だけ")
    evaluations.add_argument("--kind", choices=EVALUATION_KINDS, help="測り方で絞る。参加者を分けた比較は paired_agent_run")
    evaluations.add_argument("--id", metavar="EVAL_ID", help="記録の ID で 1 件を開く")
    evaluations.add_argument("--brief", action="store_true", help="種類別の件数と各種の新しい測定の要点を出す")
    evaluations.add_argument("--per-kind", type=int, metavar="N", help="--brief で種類ごとに出す上限（既定は 3 件）")
    evaluations.add_argument("--coverage", action="store_true", help="記録の無い操作・工程と、対象や測り方の偏りを数える")

    formats = commands.add_parser("formats", help="JSON の形式の一覧（名前・版・名乗る欄・JSON Schema・書く所と読む所・互換の扱い）")
    formats.add_argument("name", nargs="?", metavar="NAME", help="1 つの形式を開く（例 fx-shot、fx-shot/0.4）")
    formats.add_argument("--schema", action="store_true", help="NAME の JSON Schema を出す")
    formats.add_argument("--role", choices=sorted(ROLES), help="使われ方で絞る")
    formats.add_argument("--key", choices=FORMAT_KEYS, help="形式を名乗る欄で絞る")
    formats.add_argument("--without-schema", action="store_true", help="JSON Schema の無い形式だけ")
    formats.add_argument("--check", action="store_true", help="登録簿と、ソースが使う形式名を突き合わせる（ソース一式だけ。数秒かかる）")

    readiness = commands.add_parser("readiness", help="安定契約（stable）へ上げる準備の過不足を出す（上げる判断はしない）",
                                    description="実制作で確認済みの操作について、安定契約へ上げる条件の過不足を記録から調べる。成熟度は変えない。")
    readiness.add_argument("id", nargs="?", metavar="ID", help="1 つの操作か workflow を詳しく見る（省くと確認済みの全部）")
    readiness.add_argument("--check", choices=list(PROMOTION_CHECKS), help="この条件で止まっているものだけ")

    template = commands.add_parser(
        "template",
        help="能力・workflow・JSON 形式から、手元ファイルの語彙（骨・材質・部位）入り最小レシピ雛形を作る",
    )
    template.add_argument("id", help="能力 ID・workflow ID・JSON 形式名・model3d 操作名（例: fx-shot, daedalus.look）")
    template.add_argument(
        "--for",
        dest="for_paths",
        action="append",
        default=[],
        metavar="PATH",
        help="骨名・材質名・部位名・寸法を抽出する手元のファイルまたはフォルダー（複数可）",
    )
    template.add_argument("--out", type=Path, help="生成した JSON 雛形をこのパスへ保存する")

    exec_cmd = commands.add_parser(
        "exec",
        help="登録済みの能力を、tools/* の別仮想環境も含めて統一応答（ORPHEUS_AGENT=1）で実行する",
    )
    exec_cmd.add_argument("id", help="実行する能力 ID（例: terpsichore.dance.words, daedalus.look）")
    exec_cmd.add_argument("--timeout", type=float, metavar="SECONDS", help="実行時間の上限（秒）")
    exec_cmd.add_argument(
        "extra_args",
        nargs=argparse.REMAINDER,
        metavar="ARGS",
        help="能力へそのまま渡す引数（先頭の -- は除かれる）",
    )

    mcp = commands.add_parser(
        "mcp",
        help="検索・資料抜粋・レシピ雛形・環境検査・工程確認を提供するローカル MCP（stdio JSON-RPC）サーバーを起動する",
    )
    mcp.add_argument(
        "--print-config",
        action="store_true",
        help="サーバーは起動せず、MCP クライアント登録用の mcpServers JSON 設定を出して終了する",
    )
    return p


def _filters(command: argparse.ArgumentParser, *, include_workflow: bool = True) -> None:
    command.add_argument("--domain")
    kinds = (["command", "command-group", "operation", "workflow"] if include_workflow
             else ["command", "command-group", "operation"])
    command.add_argument("--kind", choices=kinds)
    command.add_argument("--maturity", choices=["stable", "verified", "experimental", "external"])
    command.add_argument("--available-only", action="store_true")
    command.add_argument("--parameter-status", choices=["schema", "cli", "docs", "undocumented"])
    command.add_argument("--machine-readable-only", action="store_true")


def _success(command: str, result: Any) -> dict[str, Any]:
    return {"ok": True, "command": command, "result": result}


def brief_item(item: dict[str, Any], score: float | None = None) -> dict[str, Any]:
    """検索・一覧の 1 件の要点（--brief）。資料は workflow なら docs、道具なら entrypoint.docs。"""
    out: dict[str, Any] = {"id": item["id"], "kind": item["kind"], "maturity": item["maturity"]}
    if score is not None:
        out["score"] = round(float(score), 1)
    out["summary"] = item["summary"]
    out["docs"] = item.get("docs") if item["kind"] == "workflow" else (item.get("entrypoint") or {}).get("docs")
    for key in ("route_status", "alternatives"):
        if key in item:
            out[key] = item[key]
    availability = item.get("availability") or {}
    out["available"] = bool(availability.get("available"))
    if not out["available"]:
        out["reason"] = availability.get("reason")
        missing = [row.get("extra") if isinstance(row, dict) else row
                   for row in availability.get("missing_extras") or availability.get("unavailable") or []]
        if missing:
            out["missing"] = [str(value) for value in missing]
    if "runnable" in availability:
        out["runnable"] = availability["runnable"]
        out["runtime_check"] = availability["runtime_check"]
        if availability.get("blocked_by"):
            out["blocked_by"] = availability["blocked_by"]
        if availability.get("alternative"):
            out["alternative"] = availability["alternative"]
    starters = [starter.get("commands", []) for starter in item.get("starters", [])]
    if starters:
        out["starters"] = starters
    return out


def _runnable_active(item: dict[str, Any]) -> bool:
    availability = item.get("availability") or {}
    return (item.get("route_status") == "active" and availability.get("available") is True
            and availability.get("runnable") is True)


def _superseded(item: dict[str, Any], active: set[str]) -> bool:
    return item.get("route_status") == "frozen" and any(
        alt.get("id") in active for alt in item.get("alternatives", ()) if isinstance(alt, dict)
    )


def _fold_non_canonical_brief_rows(rows: list[dict[str, Any]], query: str, limit: int) -> list[dict[str, Any]]:
    """明示検索を保ち、既に提示した実行可能な現行経路との重複とテスト用の代役を省く。"""
    q_low = _normal(query)
    wants_frozen = any(k in q_low for k in ("remotion", "frozen", "凍結"))
    wants_standin = any(k in q_low for k in ("standin", "stand-in", "stand in", "代役"))
    seen_active: set[str] = set()
    kept: list[dict[str, Any]] = []

    for row in rows:
        item = row["item"]
        cid = str(item["id"])
        if _normal(cid) != q_low:
            if not wants_standin and cid.startswith("script.") and cid.endswith("_standin"):
                continue
            if not wants_frozen and _superseded(item, seen_active):
                continue
        kept.append(row)
        if _runnable_active(item):
            seen_active.add(cid)
        if len(kept) >= limit:
            break
    return kept


def brief_result(result: dict[str, Any]) -> dict[str, Any]:
    """search の結果（results の score・item）か workflows の一覧（workflows）を、--brief の形にする。"""
    if "results" in result:
        out: dict[str, Any] = {"schema_version": BRIEF_SCHEMA, "query": result["query"],
                               "results": [brief_item(row["item"], row["score"]) for row in result["results"]],
                               "searched": result["searched"]}
        return out
    return {"schema_version": BRIEF_SCHEMA, "count": result["count"], "results": [brief_item(item) for item in result["workflows"]]}


def _build_static_catalog() -> dict[str, Any]:
    try:
        return build_catalog(runtime=False)
    except TypeError:
        return build_catalog()


def _docs(args: argparse.Namespace) -> dict[str, Any]:
    """資料の抜粋。資料のパスを名指すときはカタログを組まない。ID がいくつもあれば 1 回でまとめて出す。"""
    from . import docs_reader
    targets = list(args.target)
    single = args.section is not None or args.toc or any(docs_reader.looks_like_path(target) for target in targets)
    if single and len(targets) != 1:
        raise CatalogError("ARGUMENT_ERROR", "--section・--toc・資料のパスでは TARGET を 1 つだけ渡してください",
                           targets=targets)
    if len(targets) > 1:
        catalog = _build_static_catalog()
        return docs_reader.excerpts_for_items([get_item(catalog, target) for target in targets],
                                              max_chars=args.max_chars)
    args.target = targets[0]
    if args.section is not None:
        return docs_reader.section_excerpt(args.target, args.section, max_chars=args.max_chars)
    if docs_reader.looks_like_path(args.target):
        if args.toc:
            return docs_reader.toc_for_path(args.target)
        raise CatalogError("ARGUMENT_ERROR", "資料のパスには --section（節を名指す）か --toc（見出しの一覧）を付けてください",
                           target=args.target)
    item = get_item(_build_static_catalog(), args.target)
    if args.toc:
        return docs_reader.toc_for_item(item)
    return docs_reader.excerpt_for_item(item, max_chars=args.max_chars)


def _evaluations(args: argparse.Namespace) -> dict[str, Any]:
    if args.coverage:
        from .evaluation_coverage import coverage
        if args.brief or args.per_kind is not None or args.target is not None or args.kind is not None or args.id is not None:
            raise CatalogError("ARGUMENT_ERROR", "--coverage はほかの指定と一緒に使えません")
        return coverage(_build_static_catalog())
    if args.per_kind is not None:
        if not args.brief:
            raise CatalogError("ARGUMENT_ERROR", "--per-kind は --brief と一緒に指定してください")
        if args.per_kind < 1:
            raise CatalogError("BAD_LIMIT", "--per-kind は 1 以上を指定してください")
    target = args.target
    try:
        records = evaluation_records(target=target)
    except EvaluationError as error:
        raise CatalogError("INVALID_EVALUATIONS", str(error), errors=error.errors) from error
    if target is not None and not records and not is_orpheus_command(target):
        get_item(_build_static_catalog(), target)  # 知らない ID は NOT_FOUND（記録が無いだけなら count 0）
    if args.kind is not None:
        records = [record for record in records if record["kind"] == args.kind]
    if args.id is not None:
        records = [record for record in records if record["id"] == args.id]
        if not records:
            raise CatalogError("NOT_FOUND", f"指定条件に一致する効果の記録がありません: {args.id}", id=args.id)
    if args.brief:
        return brief_evaluations(records, per_kind=args.per_kind if args.per_kind is not None else 3)
    return {"schema_version": EVALUATIONS_SCHEMA, "count": len(records), "evaluations": records}


def _formats(args: argparse.Namespace) -> dict[str, Any]:
    from . import formats
    filters = args.role is not None or args.key is not None or args.without_schema
    if args.check:
        if args.name is not None or args.schema or filters:
            raise CatalogError("ARGUMENT_ERROR", "--check はほかの指定と一緒に使えません")
        errors = formats.check()
        if errors:
            raise CatalogError("INVALID_FORMATS", "形式の登録簿がソースと一致しません", errors=errors)
        return {"schema_version": formats.SCHEMA, "valid": True, "source_compared": SOURCE_TREE}
    if args.name is None:
        if args.schema:
            raise CatalogError("ARGUMENT_ERROR", "--schema には形式の NAME を渡してください")
        return formats.listing(role=args.role, key=args.key, without_schema=args.without_schema)
    if filters:
        raise CatalogError("ARGUMENT_ERROR", "NAME と絞り込みは一緒に使えません")
    return formats.schema(args.name) if args.schema else formats.show(args.name)


def _readiness(args: argparse.Namespace) -> dict[str, Any]:
    from . import promotion
    if args.id is not None and args.check is not None:
        raise CatalogError("ARGUMENT_ERROR", "ID と --check は一緒に使えません")
    catalog = _build_static_catalog()
    if args.id is not None:
        get_item(catalog, args.id)
    return promotion.report(catalog, target=args.id, check=args.check)


def _ensure_runtime(catalog: dict[str, Any], items: list[dict[str, Any]]) -> None:
    targets: list[str] = []
    seen: set[str] = set()
    for item in items:
        for candidate in [item["id"], *(alt["id"] for alt in item.get("alternatives", []) if isinstance(alt, dict) and "id" in alt)]:
            if candidate not in seen:
                seen.add(candidate)
                targets.append(candidate)
    by_id = {entry["id"]: entry for key in ("capabilities", "workflows") for entry in catalog[key]}
    pending = [target for target in targets if target in by_id and "runnable" not in (by_id[target].get("availability") or {})]
    if pending:
        from .runtime import apply_runtime
        apply_runtime(catalog, targets=pending)


def _competing_frozen(catalog: dict[str, Any], matched: list[dict[str, Any]]) -> list[dict[str, Any]]:
    matched_ids = {item["id"] for item in matched}
    competing: list[dict[str, Any]] = []
    for item in (*catalog["capabilities"], *catalog["workflows"]):
        if item.get("route_status") != "frozen":
            continue
        alt_ids = {alt["id"] for alt in item.get("alternatives", []) if isinstance(alt, dict) and "id" in alt}
        if item["id"] in matched_ids or alt_ids & matched_ids:
            competing.append(item)
    return competing


def _search_with_runtime(catalog: dict[str, Any], query: str, *, brief: bool = False, **kwargs: Any) -> dict[str, Any]:
    select = _fold_non_canonical_brief_rows if brief else None
    prelim = _search_catalog(catalog, query, select_rows=select, **kwargs)
    matched = [row["item"] for row in prelim["results"]]
    if not matched:
        return prelim
    competing = _competing_frozen(catalog, matched)
    _ensure_runtime(catalog, [*matched, *competing])
    if not competing:
        return prelim
    result = _search_catalog(catalog, query, select_rows=select, **kwargs)
    _ensure_runtime(catalog, [row["item"] for row in result["results"]])
    return result


def _doctor(args: argparse.Namespace) -> dict[str, Any]:
    from .runtime import doctor
    catalog = _build_static_catalog()
    if args.target is not None:
        get_item(catalog, args.target)
    configured: dict[str, str] = {}
    for value in args.tool:
        name, separator, path = value.partition("=")
        if not separator or name not in ("blender", "ffmpeg") or not path or name in configured:
            raise CatalogError("ARGUMENT_ERROR", "--tool は blender=PATH または ffmpeg=PATH をそれぞれ 1 回だけ渡してください")
        configured[name] = path
    try:
        return doctor(catalog, target=args.target, timeout=args.timeout, tools=configured)
    except ValueError as error:
        raise CatalogError("ARGUMENT_ERROR", str(error)) from error


def _show(args: argparse.Namespace) -> dict[str, Any]:
    catalog = _build_static_catalog()
    item = get_item(catalog, args.id)
    _ensure_runtime(catalog, [item])
    if args.brief:
        return {key: value for key, value in item.items() if key != "evaluations"}
    return item


def _capabilities(args: argparse.Namespace) -> dict[str, Any]:
    catalog = build_catalog()
    items = filter_items(
        catalog,
        domain=args.domain,
        kind=args.kind,
        maturity=args.maturity,
        available_only=args.available_only,
        parameter_status=args.parameter_status,
        machine_readable_only=args.machine_readable_only,
    )
    items = [item for item in items if item["kind"] != "workflow"]
    return {
        "schema_version": catalog["schema_version"],
        "components": catalog["components"],
        "coverage": catalog["coverage"],
        "count": len(items),
        "capabilities": items,
    }


def _search(args: argparse.Namespace) -> dict[str, Any]:
    catalog = _build_static_catalog()
    query = " ".join(args.query)
    result = _search_with_runtime(
        catalog,
        query,
        domain=args.domain,
        kind=args.kind,
        maturity=args.maturity,
        available_only=args.available_only,
        parameter_status=args.parameter_status,
        machine_readable_only=args.machine_readable_only,
        limit=args.limit,
        brief=args.brief,
    )
    return brief_result(result) if args.brief else result


def _workflows(args: argparse.Namespace) -> dict[str, Any]:
    if not 1 <= args.limit <= 100:
        raise CatalogError("BAD_LIMIT", "limit は 1〜100 にしてください", limit=args.limit)
    catalog = _build_static_catalog()
    if args.query:
        result = _search_with_runtime(
            catalog,
            args.query,
            domain=args.domain,
            kind="workflow",
            maturity=args.maturity,
            available_only=args.available_only,
            parameter_status=args.parameter_status,
            machine_readable_only=args.machine_readable_only,
            limit=args.limit,
            brief=args.brief,
        )
    else:
        workflows = filter_items(
            catalog,
            domain=args.domain,
            kind="workflow",
            maturity=args.maturity,
            available_only=args.available_only,
            parameter_status=args.parameter_status,
            machine_readable_only=args.machine_readable_only,
        )
        page = workflows[: args.limit]
        _ensure_runtime(catalog, page)
        if args.brief:
            # The unranked listing is alphabetical. Only hide a fallback if its replacement is on this page.
            active = {item["id"] for item in page if _runnable_active(item)}
            page = [item for item in workflows if not _superseded(item, active)][: args.limit]
            _ensure_runtime(catalog, page)
        workflows = page
        result = {"schema_version": catalog["schema_version"], "count": len(workflows), "workflows": workflows}
    return brief_result(result) if args.brief else result


def _validate(_args: argparse.Namespace) -> dict[str, Any]:
    from .capability_validation import validate_catalog
    result = validate_catalog(build_catalog())
    if not result["valid"]:
        raise CatalogError("INVALID_CATALOG", "能力カタログの内部検査に失敗しました", errors=result["errors"])
    return result


def _template(args: argparse.Namespace) -> dict[str, Any]:
    from .templates import generate_template

    return generate_template(
        _build_static_catalog(),
        args.id,
        for_paths=args.for_paths,
        out_path=args.out,
    )


def _exec(args: argparse.Namespace) -> dict[str, Any]:
    from .agent_mode import exec_capability

    code, result = exec_capability(
        _build_static_catalog(),
        args.id,
        args.extra_args,
        timeout=args.timeout,
    )
    args._exec_exit_code = code
    return result


def _mcp(args: argparse.Namespace) -> dict[str, Any]:
    from .mcp_server import build_client_config

    return build_client_config()


_DISPATCHERS = {
    "schema": lambda args: {"name": args.name, "schema": load_schema(args.name)},
    "docs": _docs,
    "evaluations": _evaluations,
    "formats": _formats,
    "readiness": _readiness,
    "doctor": _doctor,
    "show": _show,
    "capabilities": _capabilities,
    "search": _search,
    "workflows": _workflows,
    "validate": _validate,
    "template": _template,
    "exec": _exec,
    "mcp": _mcp,
}


def _dispatch(args: argparse.Namespace) -> dict[str, Any]:
    handler = _DISPATCHERS.get(args.command)
    if handler is None:
        raise CatalogError("UNKNOWN_COMMAND", f"知らないコマンドです: {args.command}")
    result = handler(args)
    if args.command == "exec" and not result["child_ok"]:
        output = result["output"]
        if isinstance(output, dict) and output.get("ok") is True:
            return _success(args.command, result)  # Completed check, with its own nonzero status.
        error = output.get("error") if isinstance(output, dict) else None
        error = error if isinstance(error, dict) else {}
        return {
            "ok": False,
            "error": {
                "code": error.get("code") or "PROCESS_FAILED",
                "message": error.get("message") or f"{args.id} の実行に失敗しました",
                "details": {**(error.get("details") or {}), **result},
                "retryable": bool(error.get("retryable")),
            },
        }
    return _success(args.command, result)


def _write(payload: dict[str, Any], *, compact: bool, stream: Any) -> bool:
    text = json.dumps(payload, ensure_ascii=False, indent=None if compact else 2,
                      separators=(",", ":") if compact else None)
    if stream is sys.stdout:
        return write_stdout(text)
    print(text, file=stream)
    return True


def _exec_options(raw: list[str]) -> list[str]:
    # argparse.REMAINDER starts immediately after ID. Parse the runner's own
    # timeout before ID, while keeping all child arguments after -- untouched.
    start = 1 if raw[:1] == ["--compact"] else 0
    if raw[start:start + 1] == ["exec"] and len(raw) > start + 2:
        opt = raw[start + 2]
        if opt == "--timeout" or opt.startswith("--timeout="):
            end = start + (4 if opt == "--timeout" else 3)
            return [*raw[:start + 1], *raw[start + 2:end], raw[start + 1], *raw[end:]]
    return raw


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        configure_output()
    raw = list(sys.argv[1:] if argv is None else argv)
    compact = "--compact" in raw or "--brief" in raw
    try:
        args = parser().parse_args(_exec_options(raw))
        if args.command == "mcp" and not args.print_config:
            from .mcp_server import serve_stdio

            return serve_stdio()
        payload = _dispatch(args)
    except CatalogError as error:
        _write(
            {
                "ok": False,
                "error": {
                    "code": error.code,
                    "message": error.message,
                    "details": error.details,
                    "retryable": error.code in RETRYABLE,
                },
            },
            compact=compact,
            stream=sys.stderr,
        )
        return 2
    except Exception as error:  # 予期しない失敗も、AI が読める外形を守る
        _write(
            {
                "ok": False,
                "error": {
                    "code": "INTERNAL_ERROR",
                    "message": str(error),
                    "details": {"type": type(error).__name__},
                    "retryable": False,
                },
            },
            compact=compact,
            stream=sys.stderr,
        )
        return 1
    if args.command == "docs" and args.text:            # 資料の抜粋だけは、JSON の封筒でなく本文を出せる
        from . import docs_reader
        return 0 if write_stdout(docs_reader.render_text(payload["result"]), end="") else 1
    if args.command == "mcp" and args.print_config:
        config = {"mcpServers": payload["result"]["mcpServers"]}
        return 0 if _write(config, compact=args.compact, stream=sys.stdout) else 1
    if not _write(payload, compact=args.compact or getattr(args, "brief", False),
                  stream=sys.stdout if payload["ok"] else sys.stderr):
        return 1
    if args.command == "doctor" and payload["result"]["availability"]["runnable"] is not True:
        return 1
    if args.command == "exec":
        return int(getattr(args, "_exec_exit_code", 0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
