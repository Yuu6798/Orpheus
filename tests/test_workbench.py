"""手元用のワークベンチ。外からの操作と、許したフォルダーの外を断り、元のファイルを変えずに版を残す。"""

import http.client
import itertools
import json
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from mv_pipeline import cli, features, page
from mv_pipeline.io import PipelineError, RecoveryError, atomic_json, read_json, sha256
from mv_pipeline.workbench import commands
from mv_pipeline.workbench.edits import AUTOSAVES, View
from mv_pipeline.workbench.files import Folders
from mv_pipeline.workbench.jobs import Jobs
from mv_pipeline.workbench.server import ACTIONS, Bench, Server

ROWS = [{"text": "空へ", "glyphs": [.2, .5], "stop": .9, "x": 90, "y": 50, "size": 30, "mora": [["so", .2, .4], ["ra", .4, .6]]}]


def editor(folder, rows=ROWS):
    atomic_json(folder / "cues.json", rows)
    assert cli.main(["cue-editor", str(folder / "cues.json"), "--out", str(folder / "editor")]) == 0
    return folder / "editor/edit.html"


@contextmanager
def running(folder):
    server = Server(Bench([folder]))
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        server.bench.jobs.close()
        thread.join(5)


def ask(server, method, path, body=None, **headers):
    link = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    try:
        link.request(method, path, body, headers={"Host": server.address, **{k.replace("_", "-"): v for k, v in headers.items()}})
        reply = link.getresponse()
        return reply.status, dict(reply.getheaders()), reply.read()
    finally:
        link.close()


def outcome(job):
    """落ちた理由の全部。pytest の省略を避けるため、辞書でなく文にする。"""
    return json.dumps({"status": job["status"], "response": job["response"], "lines": job["lines"]}, ensure_ascii=False, indent=1)


COUNT = itertools.count(1)


def edit(server, view, state, revision=None):
    return act(server, "edit", {"view": view, "state": state, "revision": next(COUNT) if revision is None else revision})


def act(server, name, data=None, **changed):
    headers = {"Origin": f"http://{server.address}", "X_Orpheus_Key": server.key, "Content_Type": "application/json", **changed}
    status, _, body = ask(server, "POST", f"/api/{name}", json.dumps(data or {}), **{k: v for k, v in headers.items() if v is not None})
    return status, json.loads(body)


def test_only_the_launched_page_can_act(tmp_path):
    with running(tmp_path) as server:
        assert server.server_address[0] == "127.0.0.1" and server.key in server.url.partition("#")[2]
        assert act(server, "state")[0] == 200
        for changed in ({"X_Orpheus_Key": None}, {"X_Orpheus_Key": "x" * 43}, {"X_Orpheus_Key": "鍵".encode().decode("latin-1")}, {"Origin": None},
                        {"Origin": "null"}, {"Origin": "https://example.com"}, {"Origin": f"http://localhost:{server.server_address[1]}"},
                        {"Sec_Fetch_Site": "cross-site"}, {"Sec_Fetch_Site": "same-site"}):
            status, reply = act(server, "state", **changed)
            assert status == 403 and not reply["ok"], changed
        for host in ("example.com", f"example.com:{server.server_address[1]}", f"localhost:{server.server_address[1]}", ""):
            assert act(server, "state", Host=host)[0] == 421
            assert ask(server, "GET", "/", Host=host)[0] == 421
        assert act(server, "state", Content_Type="text/plain")[0] == 400
        assert ask(server, "GET", "/api/state")[0] == 404
        assert act(server, "__class__")[0] == 404 and act(server, "grant")[0] == 404
        status, headers, body = ask(server, "GET", "/")
        assert status == 200 and server.key.encode() not in body and str(tmp_path).encode() not in body
        policy = headers["Content-Security-Policy"]
        assert "default-src 'none'" in policy and "frame-ancestors 'none'" in policy and "Access-Control-Allow-Origin" not in headers
        nonce = policy.partition("'nonce-")[2].partition("'")[0]
        assert body.count(f'<script nonce="{nonce}"'.encode()) == body.count(b"<script") == 2


def test_folders_refuse_everything_outside(tmp_path):
    work, secret = tmp_path / "作業", tmp_path / "secret.wav"
    (work / "inner").mkdir(parents=True)
    secret.write_bytes(b"x")
    (work / "a.wav").write_bytes(b"y")
    folders = Folders([work])
    assert folders.find("0/a.wav") == folders.find(str(work / "a.wav")) == (work / "a.wav").resolve()
    assert folders.name(work / "inner") == "0/inner" and folders.name(work) == "0"
    for text in ("0/../secret.wav", str(secret), "../secret.wav", "0/inner/../../secret.wav", "", "\0", "0/a.wav:stream", 5, None):
        with pytest.raises(PipelineError):
            folders.find(text)
    with pytest.raises(RecoveryError, match="見つかりません"):
        folders.find("0/none.wav")
    assert folders.find("0/none.wav", missing=True).name == "none.wav"
    try:
        (work / "link").symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pass                                     # Windows では権限が要る
    else:
        with pytest.raises(RecoveryError, match="外"):
            folders.find("0/link/secret.wav")
        assert "link" not in [row["name"] for row in folders.list("0")["entries"]]
    assert {row["name"] for row in folders.list("0")["entries"]} == {"a.wav", "inner"}


def test_open_page_reads_only_its_own_folder_in_a_sandbox(tmp_path):
    path = editor(tmp_path)
    (tmp_path / "private.wav").write_bytes(b"outside")
    (path.parent / "notes.txt").write_text("x")
    (path.parent / "audio.wav").write_bytes(bytes(range(200)))
    with running(tmp_path) as server:
        opened = act(server, "open", {"path": "0/editor/edit.html"})[1]["result"]
        assert opened["kind"] == "cue-editor" and opened["versions"] == [] and opened["defaults"]["audio"] == "0/editor/audio.wav"
        status, headers, body = ask(server, "GET", opened["url"])
        assert status == 200 and headers["Content-Security-Policy"].startswith("sandbox allow-scripts")
        assert "allow-same-origin" not in headers["Content-Security-Policy"] and body == path.read_bytes()
        base = opened["url"].rpartition("/")[0]
        for rest in ("../private.wav", "%2e%2e/private.wav", "..%5cprivate.wav", "notes.txt", "missing.wav", "C:/x.wav", "%00.wav"):
            assert ask(server, "GET", f"{base}/{rest}")[0] == 404, rest
        assert ask(server, "GET", f"/view/{'a' * 24}/edit.html")[0] == 404
        sound = f"{base}/audio.wav"
        for span, status, data in (("bytes=10-19", 206, bytes(range(10, 20))), ("bytes=190-", 206, bytes(range(190, 200))),
                                   ("bytes=-5", 206, bytes(range(195, 200))), ("bytes=150-900", 206, bytes(range(150, 200))),
                                   ("bytes=200-", 416, b""), ("items=1-2", 200, bytes(range(200)))):
            reply = ask(server, "GET", sound, Range=span)
            assert (reply[0], reply[2]) == (status, data), span
        assert ask(server, "HEAD", sound)[1]["Content-Length"] == "200"


def test_other_pages_hand_their_save_to_the_workbench(tmp_path):
    (tmp_path / "board.html").write_text("<!doctype html><html><head><title>板</title></head><body></body></html>", encoding="utf-8")
    with running(tmp_path) as server:
        opened = act(server, "open", {"path": "0/board.html"})[1]["result"]
        body = ask(server, "GET", opened["url"])[2].decode()
        assert body.index("createObjectURL") < body.index("<title>") and not opened["editable"]
        reply = act(server, "save", {"view": opened["view"], "name": "edits.csv", "text": "a,b\n"})[1]["result"]
        saved = tmp_path / "orpheus-edits" / reply["folder"].rpartition("/")[2] / "edits.0001.csv"
        assert saved.read_text(encoding="utf-8") == "a,b\n"
        for name, text in (("../x.json", "{}"), ("x.exe", "x"), ("a/b.json", "{}"), ("x.json", "{"), ("x.json", "NaN"), ("x.json", None)):
            assert act(server, "save", {"view": opened["view"], "name": name, "text": text})[0] == 400, name
        assert (tmp_path / "board.html").read_text(encoding="utf-8").count("script") == 0
        (tmp_path / "bare.html").write_text("<!DOCTYPE html><title>x</title><header>y</header>", encoding="utf-8")
        opened = act(server, "open", {"path": "0/bare.html"})[1]["result"]
        assert ask(server, "GET", opened["url"])[2].startswith(b"<!DOCTYPE html><script>")


def test_a_half_done_lyric_time_is_kept_as_a_draft(tmp_path):
    """空の時刻・重なり・空の本文は途中の値。下書きに残せたので、保存の失敗にはしない。"""
    lyrics = [{"id": "a", "text": "空", "start_s": 1, "end_s": 2}, {"id": "b", "text": "海", "start_s": 3, "end_s": 4}]
    model = {"input": "f" * 64, "audio_sha256": "e" * 64, "duration": 9, "lyrics": lyrics}
    path = tmp_path / "review.html"
    path.write_text(f'<!DOCTYPE html><title>x</title><script type="application/json" id="project">{json.dumps(model)}</script>', encoding="utf-8")
    view = View(path, tmp_path / "edits", "t")
    assert view.kind == "song-review"
    for change in ({"start_s": None}, {"start_s": 1.5}, {"text": " "}):
        state = {"audio_sha256": "e" * 64, "lyrics": [lyrics[0], {**lyrics[1], **change}]}
        held = view.edit(state)
        assert held["version"] is None and "2 行目" in held["note"] and view.draft() == state
        with pytest.raises(PipelineError, match="2 行目"):
            view.current()
    assert view.edit({"audio_sha256": "e" * 64, "lyrics": lyrics})["version"]["number"] == 1


def test_versions_grow_without_touching_the_source(tmp_path):
    path = editor(tmp_path)
    before = {p: sha256(p) for p in tmp_path.rglob("*") if p.is_file()}
    view = View(path, tmp_path / "edits", "t")
    assert view.draft() is None and not (tmp_path / "edits").exists()
    moved = json.loads(json.dumps(ROWS))
    moved[0]["glyphs"][1] = .55
    first = view.edit(moved)["version"]
    assert first["file"] == "cues.edited.0001.json" and read_json(view.folder / first["file"]) == moved
    assert view.edit(moved)["version"]["number"] == 1                    # 同じ内容で版を増やさない
    broken = json.loads(json.dumps(moved))
    broken[0]["glyphs"][1] = .1
    held = view.edit(broken)
    assert held["version"] is None and held["note"] and view.draft() == broken and len(view.index["versions"]) == 1
    with pytest.raises(ValueError):
        view.save("cues.edited.json", json.dumps(broken))
    assert view.save("cues.edited.json", json.dumps(ROWS))["how"] == "manual"
    view.use(1)
    for i in range(AUTOSAVES + 5):
        moved[0]["glyphs"][1] = .501 + i / 1000
        view.edit(moved)
    rows = view.index["versions"]
    assert [row["number"] for row in rows[:3]] == [1, 2, 7]                # 使った版と保存した版は残り、古い自動保存だけ消えた
    assert {row["file"] for row in rows} | {"index.json", "draft.json"} == {p.name for p in view.folder.iterdir()}
    view.version(1).write_text("[]", encoding="utf-8")
    with pytest.raises(PipelineError, match="違います"):
        view.version(1)
    view.edit(None)
    assert view.draft() is None and {p: sha256(p) for p in before} == before
    other = View(path, tmp_path / "edits", "u")
    assert other.folder == view.folder
    path.write_text(path.read_text(encoding="utf-8").replace(view.input, "0" * 64), encoding="utf-8")
    assert View(path, tmp_path / "edits", "v").folder != view.folder      # 入力が違えば、別の控え


def test_a_second_window_takes_over_and_the_first_is_told(tmp_path):
    editor(tmp_path)
    with running(tmp_path) as server:
        first, second = (act(server, "open", {"path": "0/editor/edit.html"})[1]["result"] for _ in range(2))
        assert ask(server, "GET", first["url"])[0] == 200
        assert edit(server, first["view"], None)[0] == 200      # 枠が移るまでは、前の画面が使える
        assert ask(server, "GET", second["url"])[0] == 200
        status, reply = edit(server, first["view"], ROWS)
        assert status == 409 and "開き直" in reply["error"]["message"] and not (tmp_path / "orpheus-edits").exists()
        assert edit(server, second["view"], ROWS)[0] == 200
        again = act(server, "open", {"path": "0/editor/edit.html", "version": 1})[1]["result"]
        assert again["state"] == ROWS and again["versions"][0]["file"] == "cues.edited.0001.json"


def test_a_late_or_repeated_autosave_never_replaces_a_newer_one(tmp_path):
    editor(tmp_path)
    old, new = json.loads(json.dumps(ROWS)), json.loads(json.dumps(ROWS))
    old[0]["glyphs"][1], new[0]["glyphs"][1] = .55, .6
    with running(tmp_path) as server:
        opened = act(server, "open", {"path": "0/editor/edit.html"})[1]["result"]
        view = server.bench.views[opened["view"]]
        assert edit(server, opened["view"], new, 2)[0] == 200
        for late, revision in ((old, 1), (None, 1), (old, 2)):      # 遅れて届いた古い保存と、同じ番号の再送
            status, reply = edit(server, opened["view"], late, revision)
            assert status == 200 and [row["number"] for row in reply["result"]["versions"]] == [1]
            assert view.draft() == new and view.current()["number"] == 1
        for revision in (0, True, "3"):
            assert edit(server, opened["view"], old, revision)[0] == 400
        assert act(server, "edit", {"view": opened["view"], "state": old})[0] == 400 and view.draft() == new
        assert edit(server, opened["view"], old, 3)[0] == 200 and view.draft() == old
        # 開き直した画面は、また 1 から数える
        again = act(server, "open", {"path": "0/editor/edit.html"})[1]["result"]
        assert ask(server, "GET", again["url"])[0] == 200
        assert edit(server, again["view"], new, 1)[0] == 200 and view.draft() == new


def test_a_page_with_marks_in_its_name_opens(tmp_path):
    source = editor(tmp_path)
    folder = tmp_path / "100% #1"
    folder.mkdir()
    (folder / "50% #2 +&;あ.html").write_bytes(source.read_bytes())
    with running(tmp_path) as server:
        shown = next(row for row in act(server, "state")[1]["result"]["screens"] if "#1" in row["path"])
        opened = act(server, "open", {"path": shown["path"]})[1]["result"]
        assert "#" not in opened["url"] and "?" not in opened["url"]
        assert ask(server, "GET", opened["url"])[2] == source.read_bytes()


def test_a_request_is_read_only_up_to_the_limit(tmp_path):
    from mv_pipeline.workbench.server import LIMIT
    assert LIMIT == 32 * 1024 * 1024
    with running(tmp_path) as server:
        for length in (LIMIT + 1, 999999999, 32 * 1024 ** 3):
            began = time.monotonic()
            assert act(server, "state", Content_Length=str(length))[0] == 400 and time.monotonic() - began < 5


def test_every_offered_command_has_a_form_and_none_sends_or_runs_other_programs():
    groups = commands.catalog()
    rows = [row for group in groups for row in group["commands"]]
    names = [row["command"] for row in rows]
    assert len(names) == len(set(names)) and all(group["commands"] for group in groups)
    assert {"song", "fx draft", "fx timeline render", "dance render", "story draft", "gate check", "inspect check", "workflow check"} <= set(names)
    assert not commands.EXCLUDED & set(names)
    options = {field["option"] for row in rows for field in row["fields"]}
    assert not options & commands.HIDDEN and not any(o and ("send" in o or "adapter" in o or "hook" in o) for o in options)
    for row in rows:
        assert all(field["kind"] in {"path", "text", "number", "choice", "flag", "switch"} for field in row["fields"])


def test_recast_uses_only_the_installed_tools_from_the_workbench(tmp_path):
    folders = Folders([tmp_path])
    command = "decompile-recast"
    form = next(r for g in commands.catalog() for r in g["commands"] if r["command"] == command)
    values = dict(ledger="0/ledger", take="0/take", profile="0/profile.json", out="0/out", backend="numpy")
    assert {f["name"] for f in form["fields"]} == set(values)
    argv = commands.arguments(command, values, folders)
    assert commands.verify(argv, folders) == argv
    parser = cli.parser()
    for name in ("terpsichore", "daedalus", "aether"):
        with pytest.raises(PipelineError):
            commands.arguments(command, {**values, name: "0/tool"}, folders)
        # A saved command must pass the same check, even for an in-folder path
        # or when an explicit value happens to equal the CLI default.
        for text in (str(tmp_path / "tool"), name):
            direct = [command, "--" + name, text, *argv[1:]]
            assert getattr(parser.parse_args(direct), name) == text
            with pytest.raises(RecoveryError) as error:
                commands.verify(direct, folders)
            assert error.value.recovery_code == "PERMISSION_DENIED"


def test_form_values_become_the_arguments_of_the_cli(tmp_path):
    folders = Folders([tmp_path])
    argv = commands.arguments("fx draft", {"material": "0/素材 1", "out": "0/o", "place_lines": "top a b\nbottom c", "crf": "15", "review": True}, folders)
    args = cli.parser().parse_args(argv)
    assert args.material == tmp_path.resolve() / "素材 1" and args.place_lines == [["top", "a", "b"], ["bottom", "c"]] and args.crf == 15 and args.review
    argv = commands.arguments("song", {"project": "0/x", "image": "0/a b.png\n0/c.png", "karaoke": "off", "bpm": "-3"}, folders)
    args = cli.parser().parse_args(argv)
    joined = commands.arguments("fx draft", {"compare_layouts": 'auto a\\b.json "c d.json"'}, folders)
    assert joined[-4:] == ["--compare-layouts", "auto", "a\\b.json", "c d.json"]
    assert [p.name for p in args.image] == ["a b.png", "c.png"] and args.karaoke is False and args.bpm == -3
    for command, values in (("song", {"project": str(tmp_path.parent / "out")}), ("song", {"nothing": "1"}), ("archive send", {}),
                            ("lyrics convert", {"source": "0/a", "font": "../../x"}), ("lyrics merge", {"track": "main=../../x"}), ("workflow omit", {"plan": "0/p", "reason": "C:/x" if os.name == "nt" else "/x"}), ("fx render", {"spec": "0/s.json", "hooks": "x.py"})):
        with pytest.raises(PipelineError):
            commands.arguments(command, values, folders)


def outer(tmp_path):
    (tmp_path / "w").mkdir()
    (tmp_path / "evil.py").write_text("raise SystemExit", encoding="utf-8")
    return tmp_path / "w", (tmp_path / "evil.py").as_posix(), (tmp_path / "out").as_posix()


@pytest.mark.parametrize("command, name, start", [("dance stills", "times", "3"), ("fx stills", "times", "3"), ("fx draft", "show_lines", "P01"),
                                                  ("cue-movie", "range", "0"), ("song-clip", "range", "0"), ("sheet", "crop", "0 0 1"),
                                                  ("fx draft", "place_lines", "top"), ("story prepare", "place_lines", "top")])
def test_a_value_never_becomes_another_argument(tmp_path, command, name, start):
    work, evil, out = outer(tmp_path)
    folders = Folders([work])
    for extra in (f"--hooks={evil}", f"--out={out}", f"--hooks {evil}", f"--out {out}", "--force", "--", "-x"):
        with pytest.raises((PipelineError, ValueError)):
            commands.arguments(command, {name: f"{start} {extra}"}, folders)


def test_places_in_any_value_stay_in_the_folder(tmp_path):
    work, evil, out = outer(tmp_path)
    folders = Folders([work])
    bare = out.partition(":")[2] or out                                  # Windows の、ドライブを省いた場所
    for place in (out, bare, bare.replace("/", "\\") if os.name == "nt" else bare, "../out", "a/../../out", "//server/share/x"):
        for command, values in (("fx render", {"spec": place}), ("fx timeline new", {"specs": f"0/a.json\n{place}", "out": "0/o"}), ("lyrics merge", {"track": f"main={place}"}),
                                ("inspect init", {"reference": f"{place}@front"}), ("gate timeline", {"frames": f"{place}:lyric-001"}),
                                ("fx draft", {"compare_layouts": f"auto {place}"}), ("inspect init", {"cuts": place}), ("sheet", {"labels": f"a,{place}"})):
            with pytest.raises(PipelineError, match="外"):
                commands.arguments(command, values, folders)
    for command, values in (("fx timeline new", {"transition": "xfade:0.5", "starts": "0,1.5"}), ("fx quick", {"path": "0.1,0.2:0.3,0.4"}),
                            ("export subtitles", {"vtt_settings": "line:8% position:50%"}), ("gate timeline", {"frames": "png:lyric-001"}),
                            ("fx draft-copy", {"note": "4:3 の画面で、1/2 倍も確認"})):
        assert commands.arguments(command, values, folders)
    try:
        (work / "link").symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        return                                   # Windows では権限が要る
    for text in ("link/evil.py", "main=link/evil.py", "link:lyric-001"):
        with pytest.raises(PipelineError, match="外"):
            commands.arguments("lyrics merge", {"track": text}, folders)


def test_the_last_gate_reads_the_arguments_as_the_cli_does(tmp_path):
    work, evil, out = outer(tmp_path)
    folders = Folders([work])
    spec = str(work / "s.json")
    good = ["dance", "stills", "--times", "0.8", "1", "--", spec]
    assert commands.verify(good, folders) == good
    # 欄の変換に抜けがあっても、ここで止まる
    for argv in (["dance", "stills", spec, "--times", "0.8", f"--hooks={evil}"], ["dance", "render", spec, "--hook", evil],
                 ["dance", "stills", spec, "--times", "0.8", f"--out={out}"], ["dance", "stills", spec, "--times", "0.8", "--out", "../out"],
                 ["dance", "stills", "../s.json", "--times", "0.8"], ["fx", "timeline", "render", str(tmp_path / "t.json")],
                 ["run-adapter", spec, spec, "--kind", "alignment"], ["archive", "send", spec], ["inspect", "check", spec, "--allow-send"],
                 ["--response-json", "features"], ["dance", "nothing"], ["dance"], ["dance", "stills", "--help"], ["dance", "stills", spec, "--times", "x"]):
        with pytest.raises(PipelineError):
            commands.verify(argv, folders)


def test_nothing_starts_without_passing_the_gate(tmp_path, monkeypatch):
    editor(tmp_path)
    monkeypatch.setattr(commands, "arguments", lambda command, values, folders: ["dance", "render", "x.json", "--hooks=x.py"])
    with running(tmp_path) as server:
        view = act(server, "open", {"path": "0/editor/edit.html"})[1]["result"]["view"]
        for name, data in (("run", {"command": "dance render", "values": {}}), ("preview", {"view": view, "values": {}})):
            status, reply = act(server, name, data)
            assert status == 400 and reply["error"]["code"] == "PERMISSION_DENIED"
        assert not server.bench.jobs.all


def test_preview_seconds_are_only_numbers(tmp_path):
    editor(tmp_path)
    with running(tmp_path) as server:
        view = act(server, "open", {"path": "0/editor/edit.html"})[1]["result"]["view"]
        for changed in ({"end": "1 --mouth-track=x.json"}, {"start": "0 1", "end": "--cut-top"}, {"mouth": "1 2 --open=9"}, {"end": ""}):
            values = {"start": "0", "end": "1", "base": "0/x.png", **changed}
            assert act(server, "preview", {"view": view, "values": values})[0] == 400, changed
        assert not server.bench.jobs.all


def finished(jobs, number, limit=90):
    until = time.monotonic() + limit
    while jobs.get(number).status == "running":
        assert time.monotonic() < until
        time.sleep(.05)
    return jobs.get(number).view()


def test_a_command_reports_its_result_and_its_failure(tmp_path):
    atomic_json(tmp_path / "cues.json", ROWS)
    jobs = Jobs()
    try:
        done = finished(jobs, jobs.start(["cue-editor", str(tmp_path / "cues.json"), "--out", str(tmp_path / "new")], "x").number)
        assert done["status"] == "done" and done["response"]["result"]["mora"] == 2 and (tmp_path / "new/edit.html").is_file(), outcome(done)
        failed = finished(jobs, jobs.start(["cue-editor", str(tmp_path / "none.json"), "--out", str(tmp_path / "n2")], "y").number)
        assert failed["status"] == "failed" and failed["response"]["error"]["code"] == "FILE_NOT_FOUND", outcome(failed)
        assert failed["response"]["error"]["recovery"]["next_actions"]
    finally:
        jobs.close()


def test_a_stop_does_not_interrupt_the_clean_up(tmp_path):
    """外部プログラムが止められて失敗を受けた側は、一時ファイルの片付けを最後まで終える。"""
    (tmp_path / "part").write_text("x", encoding="utf-8")
    script = tmp_path / "child.py"
    script.write_text('''
import sys, time
from pathlib import Path
from mv_pipeline import cli, process
from mv_pipeline.workbench import child
def main(argv):
    try:
        process.capture([sys.executable, "-c", "import time; time.sleep(60)"], None, None, 60)
    finally:
        for _ in range(100):
            time.sleep(.01)
        Path(argv[1]).unlink()
def ready(argv, **options):
    started = launch(argv, **options)
    print("ready", flush=True)
    return started
launch, process._launch, cli.main = process._launch, ready, main
raise SystemExit(child.main())
''', encoding="utf-8")
    child = subprocess.Popen([sys.executable, str(script)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             env={**os.environ, "PYTHONPATH": str(Path(cli.__file__).parents[1])})
    assert child.stdin is not None and child.stdout is not None
    child.stdin.write(json.dumps([str(tmp_path / "part")]).encode() + b"\n")
    child.stdin.flush()
    assert child.stdout.readline().strip() == b"ready"
    child.communicate(b"stop\n", timeout=30)
    assert child.returncode == 130 and not (tmp_path / "part").exists()


def test_stop_ends_ffmpeg_and_leaves_no_partial_output(tmp_path):
    from PIL import Image
    atomic_json(tmp_path / "cues.json", [{"text": "A", "glyphs": [0], "stop": 600}])
    Image.new("RGB", (1280, 720)).save(tmp_path / "base.png")
    jobs = Jobs()
    try:
        job = jobs.start(["cue-movie", str(tmp_path / "cues.json"), "--base", str(tmp_path / "base.png"), "--silent", "--out", str(tmp_path / "movie")], "z")
        until = time.monotonic() + 60
        while not any("コマ" in line and "/14400" in line for line in job.view()["lines"]):
            assert job.status == "running" and time.monotonic() < until, job.view()
            time.sleep(.05)
        began = time.monotonic()
        job.stop()
        assert finished(jobs, job.number, 20)["status"] == "stopped" and time.monotonic() - began < 8
        assert {p.name for p in tmp_path.iterdir()} == {"cues.json", "base.png"}
    finally:
        jobs.close()
    with pytest.raises(RecoveryError, match="終了"):
        jobs.start(["features"], "late")


def test_stopping_another_run_of_the_same_program_leaves_the_commands_alone(tmp_path):
    import subprocess
    import sys

    from mv_pipeline import process
    stop, began, codes = threading.Event(), threading.Event(), []
    jobs = Jobs(tmp_path)

    def other_run():                               # 制作画面の制作。外部プログラムは、さらに別の作業用スレッドから起動する
        def launch():
            child, job = process._launch([sys.executable, "-c", "import time; time.sleep(60)"], stdin=subprocess.DEVNULL)
            began.set()
            codes.append(child.wait(30))
            if job:
                job.close()

        with process.cancellable(stop):
            worker = threading.Thread(target=launch)
            worker.start()
            worker.join()
            assert held.wait(60)

    held = threading.Event()
    thread = threading.Thread(target=other_run)
    try:
        thread.start()
        assert began.wait(30)
        job = jobs.start(["features"], "x")
        process.cancel(stop)
        until = time.monotonic() + 20
        while not codes:
            assert time.monotonic() < until
            time.sleep(.02)
        late = jobs.start(["features"], "y")       # 前の制作が片付いていない間も、新しく動かせる
        for one in (job, late):
            done = finished(jobs, one.number)
            assert done["status"] == "done", outcome(done)
    finally:
        held.set()
        thread.join(60)
        jobs.close()
    assert codes[0] != 0


def test_short_preview_uses_the_newest_version(tmp_path):
    from PIL import Image
    rows = [{**ROWS[0], "text": "so"}]                    # 英字なら、書体の無い環境でも描ける
    editor(tmp_path, rows)
    Image.new("RGB", (181, 101), "#304050").save(tmp_path / "face.png")
    with running(tmp_path) as server:
        opened = act(server, "open", {"path": "0/editor/edit.html"})[1]["result"]
        moved = json.loads(json.dumps(rows))
        moved[0]["glyphs"][1] = .6
        assert edit(server, opened["view"], moved)[0] == 200
        values = {"start": "0.2", "end": "0.8", "base": "0/face.png", "audio": "", "mouth": "90 80 20", "fps": "12", "font": "", "mouth_track": ""}
        status, reply = act(server, "preview", {"view": opened["view"], "values": values})
        assert status == 200, reply
        finished(server.bench.jobs, reply["result"]["id"])
        job = act(server, "job", {"id": reply["result"]["id"]})[1]["result"]
        assert job["status"] == "done", outcome(job)
        assert job["response"]["result"]["range"]["seconds"] == pytest.approx(8 / 12) and job["response"]["result"]["base_adjust"]["cropped"] == [1, 1]
        video = next(item for item in job["outputs"] if item["kind"] == "video")
        assert ask(server, "GET", video["url"], Range="bytes=4-7")[2] == b"ftyp"
        folder = tmp_path / "orpheus-edits" / job["response"]["result"]["video"].replace("\\", "/").split("/orpheus-edits/")[1].split("/")[0]
        assert read_json(next(folder.glob("previews/*/cues.json"))) == moved
        assert act(server, "open", {"path": "0/editor/edit.html"})[1]["result"]["defaults"]["mouth"] == "90 80 20"


@pytest.mark.parametrize(("lang", "words"), [("ja", "「フォント」の欄"), ("en", "in the Font field")])
def test_preview_without_a_japanese_font_says_where_to_choose_one(tmp_path, monkeypatch, lang, words):
    from PIL import Image
    work, hidden = tmp_path / "w", tmp_path / "hidden"
    work.mkdir()
    hidden.mkdir()
    (hidden / "sitecustomize.py").write_text("from mv_pipeline import sheet\nsheet.FONT_CANDIDATES = ()\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(hidden))
    monkeypatch.setenv("ORPHEUS_LANG", lang)
    editor(work)
    Image.new("RGB", (180, 100)).save(work / "face.png")
    with running(work) as server:
        view = act(server, "open", {"path": "0/editor/edit.html"})[1]["result"]["view"]
        reply = act(server, "preview", {"view": view, "values": {"start": "0.2", "end": "0.8", "base": "0/face.png", "mouth": "90 80 20"}})[1]
        finished(server.bench.jobs, reply["result"]["id"])
        job = act(server, "job", {"id": reply["result"]["id"]})[1]["result"]
    assert job["status"] == "failed" and words in job["response"]["error"]["message"], outcome(job)


def test_preview_draws_what_the_page_shows(tmp_path, monkeypatch):
    editor(tmp_path)
    with running(tmp_path) as server:
        used = []
        monkeypatch.setattr(server.bench.jobs, "start", lambda argv, title, meta: used.append(read_json(argv[-1])) or SimpleNamespace(view=lambda: meta))
        view = act(server, "open", {"path": "0/editor/edit.html"})[1]["result"]["view"]
        values = {"start": "0.2", "end": "0.8", "base": "0/face.png"}

        def show(state):
            assert edit(server, view, state)[0] == 200
            status, reply = act(server, "preview", {"view": view, "values": values})
            return reply["result"]["version"] if status == 200 else reply["error"]["message"]

        moved, broken = json.loads(json.dumps(ROWS)), json.loads(json.dumps(ROWS))
        moved[0]["glyphs"][1], broken[0]["glyphs"][1] = .6, .1
        assert show(moved) == 1 and used == [moved]
        assert show(None) == 2 and used[-1] == ROWS                      # 元へ戻した後に、前の編集を描かない
        assert show(None) == 2 and show(moved) == 3 and len(used) == 4
        assert "行目" in show(broken) and len(used) == 4                 # 描けない途中の内容の代わりに、前の版を描かない


def test_command_refuses_an_edits_folder_outside_and_quits_cleanly(tmp_path, monkeypatch, capsys):
    from mv_pipeline.workbench import server as module
    (tmp_path / "w").mkdir()
    assert cli.main(["workbench", str(tmp_path / "w"), "--edits", str(tmp_path / "e"), "--no-open"]) == 1
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)

    def soon(folders, **options):
        def ready(server):
            options["ready"](server)
            port, key = str(server.server_address[1]), server.key

            def leave():
                link = http.client.HTTPConnection("127.0.0.1", int(port), timeout=10)
                link.request("POST", "/api/quit", "{}", headers={"Origin": f"http://127.0.0.1:{port}", "X-Orpheus-Key": key, "Content-Type": "application/json"})
                assert link.getresponse().status == 200
                link.close()
            threading.Timer(.1, leave).start()
        return original(folders, **{**options, "ready": ready})

    original = module.serve
    monkeypatch.setattr(module, "serve", soon)
    capsys.readouterr()
    assert cli.main(["--response-json", "workbench", str(tmp_path / "w")]) == 0
    assert json.loads(capsys.readouterr().out)["result"]["saved"] is False and "#key=" in opened[0]


def test_features_name_what_is_missing(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(features, "REPO", tmp_path)
    monkeypatch.setattr(features.importlib.util, "find_spec", lambda name: None)
    data = features.report()
    assert data["installed_from"] == "package" and all(not row["available"] and row["needs"] for row in data["features"])
    assert {row["id"] for row in data["features"] if not row["in_wheel"]} >= {"model3d", "terpsichore", "remotion"}
    text = features.table(data)
    assert "配布物には入りません" in text and "orpheus-model3d" in text
    assert cli.main(["features", "--json"]) == 0 and "features" in json.loads(capsys.readouterr().out)


def test_page_bundle_has_no_leftover_import():
    for name in ("cue_editor", "song_review", "workbench"):
        text = page.script(name)
        assert "import {" not in text and "sourceURL" not in text and "</script" not in text
    assert ACTIONS.keys() >= {"open", "edit", "save", "preview", "run", "stop"}
