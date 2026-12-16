"""登録済みの操作を探すときの一覧、互換性、引数の公開範囲。"""

from jsonschema import Draft202012Validator
from m3d_helpers import run_cli
from model3d import ops
from model3d.ops.brief import SUMMARIES


def test_ops_exact_lookup_and_category_preserve_old_details():
    code, complete, error = run_cli("ops")
    assert not code and not error and isinstance(complete, list)
    assert complete == ops.describe()
    selected = [row for row in complete if row["operation"].startswith("render.")]
    assert len(selected) > 1 and ops.describe("render.") == selected
    assert run_cli("ops", "render")[:2] == (0, selected)
    single = [row for row in selected if row["operation"] == "render.stage"]
    assert len(single) == 1 and run_cli("ops", "render.stage")[:2] == (0, single)
    code, _, message = run_cli("ops", "rend")
    assert code == 1 and "model3d ops --brief" in message


def test_brief_lists_one_line_per_operation_without_full_schemas():
    code, brief, error = run_cli("ops", "--brief")
    assert not code and not error
    assert list(brief) == sorted(ops.load_all())
    assert brief == SUMMARIES
    assert len(set(brief.values())) == len(brief)
    assert all(0 < len(value) <= 52 and "\n" not in value and "…" not in value for value in brief.values())
    assert "連番画像" in brief["render.assemble"]
    assert "メッシュ" in brief["mesh.import"]
    code, group, _ = run_cli("ops", "render", "--brief")
    assert not code and group == {key: value for key, value in brief.items() if key.startswith("render.")}
    assert run_cli("ops", "--brief", "model.face_shapes")[1] == {"model.face_shapes": brief["model.face_shapes"]}


def test_every_bundled_operation_publishes_a_valid_parameter_schema():
    for name, op in ops.load_all().items():
        data = op.capability.get("parameters", {})
        assert data.get("status") == "schema", name
        assert isinstance(data.get("schema"), dict), name
        Draft202012Validator.check_schema(data["schema"])
