"""効果の記録（src/orpheus_catalog/evaluations.json）: schema・`orpheus evaluations`・カタログへの要約・validate の検査・
docs/evaluations.md の表との照合。"""
import copy
import json
import re
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from orpheus_catalog import capabilities_cli, capability_catalog, evaluations
from orpheus_catalog.capability_catalog import build_catalog, get_item
from orpheus_catalog.capability_validation import validate_catalog
from orpheus_catalog.schemas import load_schema, validation_errors

ROOT = Path(__file__).resolve().parents[1]
ONE_IMAGE = "eval.one_image.with_without.2026-11-28"


def _document():
    return copy.deepcopy(evaluations.load_evaluations())


def _use(monkeypatch, document):
    monkeypatch.setattr(evaluations, "load_evaluations", lambda: copy.deepcopy(document))


def _main(capsys, *argv):
    code = capabilities_cli.main(list(argv))
    captured = capsys.readouterr()
    return code, (json.loads(captured.out) if code == 0 else json.loads(captured.err))


def test_packaged_records_follow_the_schema_and_name_catalog_ids():
    Draft202012Validator.check_schema(load_schema("evaluations"))
    document = _document()
    assert validation_errors("evaluations", document) == []
    assert evaluations.evaluation_errors(document) == []
    index = evaluations.evaluation_index(document)
    assert ONE_IMAGE in index
    for record in index.values():
        assert record["date"] <= record["recorded_on"], record["id"]
    assert evaluations.evaluation_reference_errors(build_catalog()) == []


def test_cli_lists_every_record_and_filters_by_target(capsys):
    code, envelope = _main(capsys, "evaluations")
    assert code == 0 and validation_errors("response", envelope) == []
    result = envelope["result"]
    assert validation_errors("evaluations", result) == []
    assert result["schema_version"] == "orpheus-evaluations/0.2"
    assert result["evaluations"] == _document()["evaluations"]                  # 記録の全項目をそのまま
    assert result["count"] == len(result["evaluations"]) >= 1

    code, envelope = _main(capsys, "--compact", "evaluations", "--target", "workflow.one_image")
    assert code == 0
    result = envelope["result"]
    assert result["count"] == 1 and [record["id"] for record in result["evaluations"]] == [ONE_IMAGE]
    assert result["evaluations"][0]["results"][0]["metric"] == "tokens"

    code, envelope = _main(capsys, "evaluations", "--target", "mv.render")
    expected = [r for r in _document()["evaluations"] if "mv.render" in r["targets"]]
    assert code == 0 and expected and envelope["result"]["evaluations"] == expected

    code, envelope = _main(capsys, "evaluations", "--target", "mv.fx")         # 親には子の評価を含めない
    assert code == 0 and envelope["result"]["count"] == 0 and envelope["result"]["evaluations"] == []

    code, envelope = _main(capsys, "evaluations", "--target", "mv.no-such-command")
    assert code == 2 and envelope["error"]["code"] == "NOT_FOUND" and envelope["error"]["retryable"] is True


def test_brief_counts_each_method_before_limiting_and_can_open_a_record(capsys):
    code, envelope = _main(capsys, "evaluations", "--brief")
    result = envelope["result"]
    assert code == 0 and validation_errors("response", envelope) == []
    assert validation_errors("evaluations-brief", result) == []
    schema = load_schema("evaluations")
    kinds = schema["$defs"]["evaluation"]["properties"]["kind"]["enum"]
    assert list(evaluations.EVALUATION_KINDS) == kinds == load_schema("evaluations-brief")["$defs"]["kind"]["enum"]
    all_records = _document()["evaluations"]
    assert result["total"] == len(all_records) == sum(result["by_kind"].values())
    assert result["count"] == len(result["evaluations"]) <= len(kinds) * 3
    for kind in kinds:
        records = [row for row in all_records if row["kind"] == kind]
        assert result["by_kind"][kind] == len(records)
        brief = [row for row in result["evaluations"] if row["kind"] == kind]
        assert len(brief) == min(3, len(records))
    assert len(json.dumps(result, ensure_ascii=False).encode()) < len(json.dumps(all_records, ensure_ascii=False).encode()) / 10
    row = result["evaluations"][0]
    code, detail = _main(capsys, "evaluations", "--id", row["id"])
    assert code == 0 and validation_errors("evaluations", detail["result"]) == []
    expected = next(r for r in all_records if r["id"] == row["id"])
    assert detail["result"]["evaluations"] == [expected]
    assert row == {field: expected[field] for field in ("id", "date", "kind", "headline")}


def test_evaluation_summary_sorts_measurement_then_recording_then_order(monkeypatch, capsys):
    document = _document()
    prototype = document["evaluations"][0]
    document["evaluations"] = [
        dict(prototype, id=f"eval.sample.{i}", date=f"2026-11-{day:02}", recorded_on=f"2026-11-{posted:02}")
        for i, (day, posted) in enumerate(((4, 5), (4, 6), (4, 6), (3, 9), (4, 4)))
    ]
    _use(monkeypatch, document)
    code, envelope = _main(capsys, "evaluations", "--brief", "--per-kind", "2")
    result = envelope["result"]
    assert code == 0 and result["total"] == 5 and result["count"] == result["per_kind"] == 2
    assert [row["id"] for row in result["evaluations"]] == ["eval.sample.2", "eval.sample.1"]


def test_evaluation_filters_compose_and_preserve_full_record_order(capsys):
    target = "workflow.one_image"
    expected = [r for r in _document()["evaluations"] if r["kind"] == "paired_agent_run" and target in r["targets"]]
    query = ("evaluations", "--kind", "paired_agent_run", "--target", target)
    code, full = _main(capsys, *query)
    assert code == 0 and expected and full["result"]["evaluations"] == expected
    code, brief = _main(capsys, *query, "--brief", "--per-kind", "1")
    assert code == 0 and brief["result"]["by_kind"] == {
        "paired_agent_run": len(expected), "static_proxy": 0, "records_review": 0,
    }
    code, empty = _main(capsys, "evaluations", "--target", "mv.fx", "--brief")
    assert code == 0 and empty["result"]["total"] == empty["result"]["count"] == 0
    assert validation_errors("evaluations-brief", empty["result"]) == []


@pytest.mark.parametrize(("args", "error"), [
    (["--target", "mv.unknown", "--brief"], "NOT_FOUND"),
    (["--id", "eval.not-found"], "NOT_FOUND"),
    (["--id", ONE_IMAGE, "--kind", "static_proxy"], "NOT_FOUND"),
    (["--kind", "typo"], "ARGUMENT_ERROR"),
    (["--per-kind", "2"], "ARGUMENT_ERROR"),
    (["--brief", "--per-kind", "0"], "BAD_LIMIT"),
    (["--brief", "--per-kind", "-1"], "BAD_LIMIT"),
])
def test_evaluation_filters_report_actionable_errors(capsys, args, error):
    code, envelope = _main(capsys, "evaluations", *args)
    assert code == 2 and envelope["error"]["code"] == error and envelope["error"]["retryable"]


def test_brief_validates_even_records_its_filters_would_hide(monkeypatch, capsys):
    doc = _document()
    doc["evaluations"][0]["headline"] = ""
    _use(monkeypatch, doc)
    code, envelope = _main(capsys, "evaluations", "--brief", "--kind", "static_proxy")
    assert code == 2 and envelope["error"]["code"] == "INVALID_EVALUATIONS"


@pytest.mark.parametrize("target", ["workflow.lyric_mv_draft", "mv.fx.draft", "mv.fx"])
def test_show_brief_keeps_every_field_except_evaluation_history(capsys, target):
    code, full = _main(capsys, "--compact", "show", target)
    assert code == 0
    if target != "mv.fx":
        assert full["result"]["evaluations"]
    full["result"].pop("evaluations", None)
    assert capabilities_cli.main(["show", target, "--brief"]) == 0
    captured = capsys.readouterr()
    assert not captured.err and len(captured.out.splitlines()) == 1
    assert json.loads(captured.out) == full


def test_show_brief_does_not_modify_the_shared_item_or_grow_with_history(capsys, monkeypatch):
    catalog = build_catalog()
    target = "workflow.lyric_mv_draft"
    item = get_item(catalog, target)
    monkeypatch.setattr(capabilities_cli, "_build_static_catalog", lambda: catalog)
    code, brief = _main(capsys, "show", "--brief", target)
    assert code == 0 and "evaluations" not in brief["result"]
    item["evaluations"] *= 100
    assert _main(capsys, "show", target, "--brief") == (0, brief)
    code, full = _main(capsys, "show", target)
    assert code == 0 and len(full["result"]["evaluations"]) >= 100


def test_show_brief_reports_unknown_commands_and_invalid_history(capsys, monkeypatch):
    code, envelope = _main(capsys, "show", "mv.unknown-tool", "--brief")
    assert code == 2 and envelope["error"]["code"] == "NOT_FOUND"
    doc = _document()
    doc["evaluations"][0]["headline"] = ""
    _use(monkeypatch, doc)
    code, envelope = _main(capsys, "show", "workflow.lyric_mv_draft", "--brief")
    assert code == 2 and envelope["error"]["code"] == "INVALID_EVALUATIONS"


def test_show_carries_the_summary_only_on_the_targets(capsys):
    record = evaluations.evaluation_index(_document())[ONE_IMAGE]
    summary = {key: record[key] for key in ("id", "date", "kind", "headline", "source")}
    code, envelope = _main(capsys, "show", "workflow.one_image")
    assert code == 0 and envelope["result"]["evaluations"] == [summary]
    catalog = build_catalog()
    assert validation_errors("catalog", catalog) == []
    quick = evaluations.evaluation_index(_document())["eval.fx.quick-updates.2026-12-13"]
    update = {key: quick[key] for key in summary}
    assert get_item(catalog, "mv.fx.quick")["evaluations"] == [summary, update]
    render_records = get_item(catalog, "mv.render")["evaluations"]
    assert summary not in render_records
    assert any(item["id"] == "eval.render.recovery.2026-12-13" for item in render_records)
    assert "evaluations" not in get_item(catalog, "mv.fx")                      # 親や兄弟へは広げない

    code, envelope = _main(capsys, "search", "一枚の画像から動画を作る", "--limit", "3", "--brief")
    assert code == 0 and validation_errors("brief", envelope["result"]) == []    # --brief の形は変えない
    assert all("evaluations" not in row for row in envelope["result"]["results"])


def test_schema_command_returns_the_evaluations_schema(capsys):
    code, envelope = _main(capsys, "schema", "evaluations")
    assert code == 0 and envelope["result"]["schema"]["$id"] == "orpheus-evaluations/0.2"


def test_validate_reports_targets_missing_from_the_catalog(monkeypatch, capsys):
    document = _document()
    document["evaluations"][0]["targets"].append("mv.no-such-command")
    _use(monkeypatch, document)
    report = validate_catalog(build_catalog())
    assert report["valid"] is False
    assert {"code": "UNKNOWN_EVALUATION_TARGET", "id": ONE_IMAGE, "target": "mv.no-such-command"} in report["errors"]
    code, envelope = _main(capsys, "validate")
    assert code == 2 and envelope["error"]["code"] == "INVALID_CATALOG"
    assert any(error["code"] == "UNKNOWN_EVALUATION_TARGET" for error in envelope["error"]["details"]["errors"])


def test_validate_defers_model3d_targets_while_the_component_is_missing(monkeypatch):
    document = _document()
    document["evaluations"][0]["targets"].append("model3d.only-in-optional-registry")
    _use(monkeypatch, document)
    component = {"available": False, "state": "missing", "reason": "not installed", "operations": 0}
    monkeypatch.setattr(capability_catalog, "_model3d_capabilities", lambda: (component, []))
    assert validate_catalog(build_catalog())["valid"] is True


def _broken(change):
    document = _document()
    change(document)
    return document


def _duplicate(document):
    document["evaluations"].append(copy.deepcopy(document["evaluations"][0]))


def _ratio(value):
    def change(document):
        document["evaluations"][0]["results"][0]["ratio"] = value      # 203353 / 313965 = 0.6477… → 0.65
    return change


@pytest.mark.parametrize("change,code", [
    (_duplicate, "DUPLICATE_EVALUATION_ID"),
    (lambda document: document["evaluations"][0].update(date="2026/11/28"), "BAD_EVALUATION_DATE"),
    (lambda document: document["evaluations"][0].update(recorded_on="2026-11-31"), "BAD_EVALUATION_DATE"),
    (_ratio(0.5), "EVALUATION_RATIO_MISMATCH"),
    (_ratio(0.67), "EVALUATION_RATIO_MISMATCH"),
    (lambda document: document["evaluations"][0]["results"][3].update(ratio=0.5), "EVALUATION_RATIO_MISMATCH"),  # 0 / 1
    (lambda document: document["evaluations"][0]["results"][4].update(ratio=1.0), "EVALUATION_RATIO_MISMATCH"),  # 3 / 0
    (lambda document: document["evaluations"][0].update(extra="x"), "BAD_EVALUATION"),
    (lambda document: document["evaluations"][0].update(kind="guess"), "BAD_EVALUATION"),
    (lambda document: document["evaluations"][0].update(targets=[]), "BAD_EVALUATION"),
    (lambda document: document["evaluations"][0].update(targets=[{}]), "BAD_EVALUATION"),
    (lambda document: document["evaluations"][0].update(targets=[[]]), "BAD_EVALUATION"),
    (lambda document: document["evaluations"][0].update(targets=["mv.render", "mv.render"]), "BAD_EVALUATION"),
    (lambda document: document["evaluations"][0].pop("headline"), "BAD_EVALUATION"),
    (lambda document: document["evaluations"][0].update(id="one_image"), "BAD_EVALUATION"),
    (lambda document: document["evaluations"][0]["results"][0].pop("without"), "BAD_EVALUATION"),
    (lambda document: document.update(schema_version="orpheus-evaluations/9"), "BAD_EVALUATIONS_SCHEMA"),
    (lambda document: document["evaluations"][0]["results"][0].update(value=9, n=3), "EVALUATION_VALUE_OVER_N"),
    (lambda document: document["evaluations"][0]["results"][0].update(ci95=[0.2]), "BAD_EVALUATION"),
])
def test_validate_rejects_broken_records(monkeypatch, capsys, change, code):
    catalog = build_catalog()                     # 正しい記録で組んだカタログに、壊した記録を照らす
    document = _broken(change)
    assert code in {error["code"] for error in evaluations.evaluation_errors(document)}
    _use(monkeypatch, document)
    report = validate_catalog(catalog)
    assert report["valid"] is False and code in {error["code"] for error in report["errors"]}
    exit_code, envelope = _main(capsys, "validate")                  # CLI は組む時点で止める（推測で一部だけ通さない）
    assert exit_code == 2 and envelope["error"]["code"] == "INVALID_EVALUATIONS"
    assert envelope["error"]["retryable"] is False
    assert code in {error["code"] for error in envelope["error"]["details"]["errors"]}


def test_counted_rows_need_only_a_value():
    document = _document()
    row = {"metric": "found", "label": "数えた件数", "unit": "pointers", "stat": "count", "value": 2, "n": 5,
           "ci95": [0.118, 0.769], "chance": 0.3}
    document["evaluations"][0]["results"].append(row)
    assert evaluations.evaluation_errors(document) == []
    document["evaluations"][0]["results"][-1] = {"metric": "x", "label": "x", "unit": "x", "stat": "count"}   # 値が無い
    assert [e["code"] for e in evaluations.evaluation_errors(document)] == ["BAD_EVALUATION"]


def test_ratio_within_rounding_is_accepted():
    document = _document()
    document["evaluations"][0]["results"][0]["ratio"] = 0.66            # 丸めた 0.65 と 0.01 の差は認める
    assert evaluations.evaluation_errors(document) == []


@pytest.mark.parametrize("date", ["2026-12-08", "2026-12-14"])
def test_draft_comparison_keeps_raw_pairs_and_only_confirmed_human_choices(date):
    index = evaluations.evaluation_index(_document())
    record = index[f"eval.mv_draft.with_without.{date}"]
    assert record["kind"] == "paired_agent_run"
    metrics = {row["metric"]: row for row in record["results"]}
    for name in ("elapsed_seconds", "total_tokens", "new_tokens", "tool_calls", "command_output_chars"):
        row = metrics[name]
        assert row["stat"] == "mean" and len(row["pairs"]) == 3
        for arm in ("with", "without"):
            assert row[arm] == pytest.approx(sum(pair[arm] for pair in row["pairs"]) / 3, abs=0.0001)
    assert metrics["technical_pass"]["with"] == metrics["technical_pass"]["without"] == 3
    if date == "2026-12-08":
        assert not any(name.startswith("human_") or name == "ai_agreement" for name in metrics)
        return
    preferred = metrics["human_preference"]
    tied = metrics["human_tied"]["value"]
    unusable = metrics["human_unusable"]["value"]
    assert preferred["with"] + preferred["without"] + tied + unusable == 3
    assert unusable == 1
    assert metrics["human_equal_or_better"]["value"] == preferred["with"] + tied == 2
    assert all(pair["with"] > pair["without"] for key in ("total_tokens", "elapsed_seconds")
               for pair in metrics[key]["pairs"])
    # The command benchmark runs on prepared material after the participants' revision.
    assert index["eval.mv_draft.render_paths.2026-12-14"]["kind"] == "records_review"


@pytest.fixture(scope="module")
def draft_comparisons():
    return evaluations.evaluation_index(_document())


@pytest.mark.parametrize("name", [
    "draft_489_direct",
    "line_layout_direct",
    "review_options_direct", "review_options_access",
    "placement_map_direct", "placement_map_access",
    "draft_copy_step", "draft_copy_direct", "draft_copy_access",
    "placement_pages_step", "placement_pages_direct", "placement_pages_access",
    "cue_list_step", "cue_list_direct", "cue_list_access",
    "integrated_direct_1", "integrated_access", "integrated_direct_2",
    "source_seconds_step", "motion_preview_step",
    "preview_direct_1", "preview_access", "preview_direct_2",
])
def test_draft_costs_include_cached_inputs_and_only_cohort_statistics(name, draft_comparisons):
    date = "2026-12-15" if name in {
        "draft_489_direct", "line_layout_direct", "review_options_direct",
        "review_options_access", "placement_map_direct",
    } else "2026-12-16"
    record = draft_comparisons[f"eval.mv_draft.{name}.{date}"]
    assert record["kind"] == "paired_agent_run"
    metrics = {row["metric"]: row for row in record["results"]}
    assert all("pairs" not in row for row in record["results"])
    for key in ("elapsed_seconds", "total_tokens", "new_tokens"):
        assert metrics[key]["stat"] == "3組の平均"
        assert 0 <= metrics["reduced_" + key]["value"] <= metrics["reduced_" + key]["n"] == 3
        for side in ("with", "without"):
            # The sum of three positive observations exceeds twice their median.
            assert 0 < metrics[key + "_median"][side] * 2 < metrics[key][side] * 3
    for side in ("with", "without"):
        cached = metrics["cached_input_tokens"][side]
        inputs = metrics["uncached_input_tokens"][side]
        outputs = metrics["output_tokens"][side]
        assert metrics["new_tokens"][side] == pytest.approx(inputs + outputs, abs=0.0002)
        assert metrics["total_tokens"][side] == pytest.approx(cached + inputs + outputs, abs=0.0002)
        assert metrics["technical_pass"][side] == 3

    faster = metrics["reduced_elapsed_seconds"]["value"]
    smaller = metrics["reduced_total_tokens"]["value"]
    both = metrics["wins_time_and_tokens"]["value"]
    assert max(0, faster + smaller - 3) <= both <= min(faster, smaller)
    if "本人未判定" in record["headline"]:
        assert not any(key.startswith("human_") for key in metrics)


@pytest.mark.parametrize("series", ["integrated", "preview"])
def test_integration_repeats_pool_the_six_matched_pairs_only(series, draft_comparisons):
    index = draft_comparisons
    runs = []
    for i in (1, 2):
        record = index[f"eval.mv_draft.{series}_direct_{i}.2026-12-16"]
        assert ("同版の計6組" in record["headline"]) == (i == 2)
        runs.append({m["metric"]: m for m in record["results"]})
    for key in ("elapsed_seconds", "total_tokens", "new_tokens"):
        pool = runs[1]["replications_" + key]
        for side in ("with", "without"):
            assert all(run[key]["stat"] == "3組の平均" for run in runs)
            means = [run[key][side] for run in runs]
            assert pool[side] == pytest.approx(sum(means) / 2, abs=0.00011)
    assert runs[1]["replications_both"]["value"] == sum(
        run["wins_time_and_tokens"]["value"] for run in runs
    )


def test_draft_preview_usage_distinguishes_available_options_from_observed_actions(draft_comparisons):
    index = draft_comparisons
    for name in (
        "source_seconds_step", "motion_preview_step", "preview_direct_1", "preview_direct_2", "preview_access",
    ):
        record = index[f"eval.mv_draft.{name}.2026-12-16"]
        metrics = {row["metric"]: row for row in record["results"]}
        assert 0 <= metrics["cues_and_full_focus"]["value"] <= metrics["cues_printed"]["value"] <= 3
        assert metrics["cues_and_full_focus"]["value"] <= metrics["full_focus"]["value"] <= 3
        if name in {"source_seconds_step", "motion_preview_step"}:
            for arm in ("with", "without"):
                assert metrics["short_full_both"][arm] <= metrics["short_table_both"][arm] <= 3
                assert metrics["short_full_both"][arm] <= metrics["full_keys_both"][arm] <= 3
        if name != "source_seconds_step":
            assert 0 <= metrics["motion_shown"]["value"] <= metrics["motion_requests"]["value"] <= 3
        arms = ("value",) if name.endswith("_access") else ("with", "without")
        for arm in arms:
            assert 0 <= metrics["draft_reran"][arm] <= 3
            assert metrics["draft_reran"][arm] * 2 <= metrics["draft_ok"][arm]
            assert 0 <= metrics["draft_matched"][arm] <= 3


def test_docs_table_repeats_each_id_and_headline():
    text = (ROOT / "docs" / "evaluations.md").read_text(encoding="utf-8")
    lines = text.splitlines()
    header = next(index for index, line in enumerate(lines) if line.startswith("| id |"))
    columns = [cell.strip() for cell in lines[header].strip("|").split("|")]
    rows = {}
    for line in lines[header + 2:]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        assert len(cells) == len(columns), cells[0]
        rows[cells[columns.index("id")].strip("`")] = cells
    index = evaluations.evaluation_index(_document())
    assert set(rows) == set(index)
    for identifier, record in index.items():
        assert rows[identifier][columns.index("結果の要点")] == record["headline"], identifier
        targets = re.findall(r"`([^`]+)`", rows[identifier][columns.index("対象")])
        assert sorted(targets) == sorted(record["targets"]), identifier


@pytest.mark.parametrize("tool,command", [("aether", "stage"), ("daedalus", "inbetween")])
def test_render_measurements_target_only_registered_commands(tool, command):
    document = _document()
    document["evaluations"][0]["targets"] = [f"{tool}.{command}", f"{tool}.render"]
    assert validation_errors("evaluations", document) == []
    assert evaluations.evaluation_errors(document) == []
    catalog = build_catalog()
    assert evaluations.evaluation_reference_errors(catalog, document) == []
    document["evaluations"][0]["targets"] = [f"{tool}.no-such-command"]
    assert evaluations.evaluation_reference_errors(catalog, document) == [
        {"code": "UNKNOWN_EVALUATION_TARGET", "id": ONE_IMAGE, "target": f"{tool}.no-such-command"}
    ]


def test_records_may_target_the_catalogs_own_commands(monkeypatch, capsys):
    """targets に orpheus.<サブコマンド>（例 orpheus.docs）を書ける。無いサブコマンドは UNKNOWN_EVALUATION_TARGET。"""
    assert {"docs", "evaluations", "search", "show"} <= evaluations.orpheus_commands()
    document = _document()
    document["evaluations"][0]["targets"].append("orpheus.docs")
    _use(monkeypatch, document)
    assert validation_errors("evaluations", document) == []
    assert validate_catalog(build_catalog())["valid"] is True
    code, envelope = _main(capsys, "evaluations", "--target", "orpheus.docs")
    found = envelope["result"]["evaluations"]
    assert code == 0 and ONE_IMAGE in [record["id"] for record in found]
    assert all("orpheus.docs" in record["targets"] for record in found)
    code, envelope = _main(capsys, "evaluations", "--target", "orpheus.validate")
    assert code == 0 and envelope["result"]["count"] == 0                 # 記録が無いだけ
    broken = _document()
    broken["evaluations"][0]["targets"].append("orpheus.no-such-command")
    _use(monkeypatch, broken)
    report = validate_catalog(build_catalog())
    assert {"code": "UNKNOWN_EVALUATION_TARGET", "id": ONE_IMAGE, "target": "orpheus.no-such-command"} in report["errors"]


def test_coverage_finds_unmeasured_items_and_uneven_records(capsys):
    from orpheus_catalog.evaluation_coverage import coverage
    catalog = {"workflows": [{"id": "workflow.a", "kind": "workflow", "maturity": "verified"}, {"id": "workflow.b", "kind": "workflow", "maturity": "verified"}],
               "capabilities": [{"id": "mv.x.y", "kind": "command", "maturity": "stable"}, {"id": "mv.x", "kind": "command-group", "maturity": "experimental"}]}
    document = copy.deepcopy(evaluations.load_evaluations())
    base = document["evaluations"][0]
    row = {key: value for key, value in base["results"][0].items() if key != "pairs"}
    pairs = [{"with": 1, "without": 1}] * 3
    document["evaluations"] = [
        {**base, "id": "eval.a.2026-01-01", "targets": ["workflow.a"], "results": [{**row, "pairs": pairs}]},
        {**base, "id": "eval.b.2026-01-01", "targets": ["workflow.a", "mv.x.y"], "results": [row]},
        {**base, "id": "eval.c.2026-01-01", "kind": "static_proxy", "targets": ["mv.x.y"], "results": [row]}]
    result = coverage(catalog, document)
    assert result["without_records"] == ["workflow.b"] and result["workflows"][0]["id"] == "workflow.b"
    assert result["few_pairs"] == [{"id": "eval.b.2026-01-01", "pairs": 0}]
    assert result["by_maturity"]["verified"] == {"total": 2, "without_records": 1, "without_paired_run": 1}
    assert result["groups"] == [{"group": "workflow", "records": 2}, {"group": "mv.x", "records": 2}]
    from orpheus_catalog import capabilities_cli
    assert capabilities_cli.main(["evaluations", "--coverage", "--brief"]) != 0
    capsys.readouterr()
    assert capabilities_cli.main(["--compact", "evaluations", "--coverage"]) == 0
    assert "workflow.longform_narration" in json.loads(capsys.readouterr().out)["result"]["without_records"]
