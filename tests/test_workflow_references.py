"""fx-timeline と dance-edit で、LUT・mix・features の中身まで記録と結び付ける（docs/workflow.md「LUT・mix・features を使う制作で変わる結果」）。

どちらも使わない制作の結果は、前と同じに保つ。"""
import shutil

import pytest

pytest.importorskip("cv2")

from test_fx_shot_07 import cube  # noqa: E402
from test_workflow import dance, dance_baseline, dance_check, rerender, rows  # noqa: E402, F401
from test_workflow_chain import sound  # noqa: E402
from test_workflow_fx import build  # noqa: E402

from mv_pipeline import cli, deliver, workflow  # noqa: E402
from mv_pipeline.fx import sequence_render  # noqa: E402
from mv_pipeline.io import atomic_json, read_json  # noqa: E402

LUT = {"color": [{"op": "lut", "path": "tone.cube"}]}
PLAIN_ASSETS = "現在のショットと全参照素材をrunのsha256へ照合"


@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    return build(tmp_path_factory.mktemp("references") / "work")


@pytest.fixture
def production(plain, tmp_path):
    """LUT と mix を使う timeline を描き直す関数。"""
    root = tmp_path / "work"
    shutil.copytree(plain, root)
    cube(root / "tone.cube", lambda c: c)
    sound(root / "voice.wav", seconds=2)

    def redraw(delivered=None, /, **extra):
        atomic_json(root / "timeline.json", {**read_json(root / "timeline.json"), "schema_version": "fx-timeline/0.3", **extra})
        run = sequence_render.render_run(root / "timeline.json", out=root / "runs", quiet=True)
        folder = root / "runs" / run["run_id"]
        audio = folder / "mix.wav" if delivered is None else root / delivered
        deliver.join([run["video"]], root / "master.mp4", audio=audio, force=True)
        atomic_json(root / "gate-timeline.json", read_json(run["timeline"]))
        atomic_json(root / "gate.json", {"timeline": "gate-timeline.json", "video": "master.mp4", "tail": {}})
        atomic_json(root / "fx-evidence.json", {"schema_version": "orpheus-fx-evidence/0.1", "audio": str(audio), "timeline_run": run["run_dir"],
                                                "deliver": "master.deliver.json", "gate_config": "gate.json"})
        return folder / "manifest.json"
    return root, redraw


def check(root):
    return workflow.check(root / "workflow.json")


def edit(path, change):
    data = read_json(path)
    change(data)
    atomic_json(path, data)


def test_a_production_without_a_colour_table_or_mix_reports_the_same(plain, dance):  # noqa: F811
    report = check(plain)
    assert report["overall"] == "complete" and rows(report)["assets"]["summary"] == PLAIN_ASSETS
    assert "unbound_inputs" not in rows(report)["assets"]
    assert {row["key"] for row in report["unperformed_checks"]} <= {"lyric_time", "confirmed", "faces", "ui", "jitter", "seams", "hook_overlap"}, report
    old = dance_check(dance)
    manifest = dance[2] / "manifest.json"
    edit(manifest, lambda m: m["spec"].pop("normalized_sha256"))           # 比べる欄が無くても、使っていなければ関係ない
    new = dance_check(dance)
    assert old["overall"] == new["overall"] == "complete" and rows(old)["assets"] == rows(new)["assets"]
    assert old["unperformed_checks"] == new["unperformed_checks"]


@pytest.mark.parametrize("where", ["timeline", "shot"])
def test_a_replaced_colour_table_fails_the_timeline(production, where):
    root, redraw = production
    shots = read_json(root / "timeline.json")["shots"]
    manifest = redraw("song.wav", **({"look": LUT} if where == "timeline" else {"shots": [{**shots[0], "look": LUT}, shots[1]]}))
    good = check(root)
    assert good["overall"] == "complete" and rows(good)["assets"]["summary"] == PLAIN_ASSETS, good
    cube(root / "tone.cube", lambda c: c[::-1])
    changed = check(root)
    assert changed["overall"] == "failed" and changed["failed"] == ["assets"] and "LUT" in rows(changed)["assets"]["summary"], changed
    # 道具の版が違う記録・欄の無い古い記録は、食い違いと言い切れない
    for change in (lambda m: m["engine"].update(fingerprint="0" * 64), lambda m: m["timeline"].pop("normalized_sha256")):
        edit(manifest, change)
        report = check(root)
        assert report["overall"] == "complete" and "照合していない入力" in rows(report)["assets"]["summary"], report
        assert "input:settings" in {row["key"] for row in report["unperformed_checks"]}
        assert workflow.check(root / "workflow.json", strict=True)["overall"] == "incomplete"


def test_the_delivered_sound_is_the_mix_of_the_timeline(production):
    root, redraw = production
    mix = {"tracks": [{"id": "voice", "path": "voice.wav"}]}
    manifest = redraw(mix=mix)
    good = check(root)
    assert good["overall"] == "complete" and rows(good)["assets"]["summary"] == PLAIN_ASSETS, good
    original = (root / "voice.wav").read_bytes()
    sound(root / "voice.wav", seconds=1)
    assert check(root)["failed"] == ["assets"]
    (root / "voice.wav").write_bytes(original)
    redraw("song.wav", mix=mix)
    wrong = check(root)
    assert wrong["overall"] == "failed" and wrong["failed"] == ["render"] and "mix" in rows(wrong)["render"]["summary"], wrong
    edit(manifest, lambda m: m.pop("mix"))                                 # 描いた音の記録が無い run
    old = check(root)
    assert old["overall"] == "complete" and "input:mix" in {row["key"] for row in old["unperformed_checks"]}, old


def test_replaced_audio_features_fail_the_timeline(production):
    root, redraw = production
    cli.main(["audio", "features", str(root / "song.wav"), "--out", str(root / "power.json")])
    manifest = redraw("song.wav", audio={"path": "song.wav"}, features={"path": "power.json"})
    good = check(root)
    assert good["overall"] == "complete" and rows(good)["assets"]["summary"] == PLAIN_ASSETS, good
    assert "unbound_inputs" not in rows(good)["assets"]
    edit(manifest, lambda m: m["engine"].update(fingerprint="0" * 64))     # features の指紋は、道具の版によらず比べられる
    assert check(root)["overall"] == "complete" and "unbound_inputs" not in rows(check(root))["assets"]
    edit(root / "power.json", lambda data: data["features"].update(bass=[0.0] * len(data["features"]["bass"])))
    changed = check(root)
    assert changed["overall"] == "failed" and changed["failed"] == ["assets"] and "features" in rows(changed)["assets"]["summary"], changed
    edit(manifest, lambda m: m.pop("features"))
    old = check(root)
    assert old["overall"] == "complete" and "照合していない入力" in rows(old)["assets"]["summary"], old
    assert "input:features" in {row["key"] for row in old["unperformed_checks"]}
    assert workflow.check(root / "workflow.json", strict=True)["overall"] == "incomplete"


def test_a_replaced_colour_table_fails_the_dance(dance):  # noqa: F811
    root = dance[0]
    cube(root / "tone.cube", lambda c: c)
    drawn = rerender(dance, lambda spec: spec.update(look=LUT))
    good = dance_check(drawn)
    assert good["overall"] == "complete" and "unbound_inputs" not in rows(good)["assets"], good
    cube(root / "tone.cube", lambda c: c[::-1])
    changed = dance_check(drawn)
    assert changed["overall"] == "failed" and changed["failed"] == ["render"] and "LUT" in rows(changed)["render"]["summary"], changed
    edit(drawn[2] / "manifest.json", lambda m: m["spec"].pop("normalized_sha256"))
    old = dance_check(drawn)
    assert old["overall"] == "complete" and "照合していない入力" in rows(old)["assets"]["summary"], old
