"""Colab の口。自動操作はしない。人が開くノートブックと入力の束を作り、持ち帰った結果を照合する。"""

import base64
import json
import shutil
from uuid import uuid4

from . import agent
from .agent import encode, require
from .bundle import KEY_ENV, agent_bytes, new_folder
from .common import plain, say
from .receive import deliver, read_result

INTRO = """# {name}

`job.py colab-export` が作ったノートブックです。上から順に、内容を確かめながら実行してください。

1. このファイルの入ったフォルダーを、フォルダーごと Google Drive へ置く（下の `WORK` をその場所に合わせる）。
2. 「ランタイムのタイプを変更」で GPU を選ぶ。契約の条件: `{gpu}`
3. 契約の `secret_env`（{secrets}）{key_note}は、Colab の「シークレット」に同じ名前で登録する。セルには書かない。
4. 全部のセルを実行する。結果は `WORK/result-{tag}` に入る。手元へ持ち帰って `job.py colab-import` で照合する。

契約の `image` は Colab では使えません（Colab の環境で動きます）。使える時間と GPU の種類は Colab 側の都合で変わります。
"""

SETUP = '''#@title 1. 置き場所
WORK = "/content/drive/MyDrive/{folder}"  #@param {{type:"string"}}
ROOT = "/content/gpujob-{tag}"
DISCONNECT = True  #@param {{type:"boolean"}}
TAG, EXPECT = "{tag}", "{digest}"
SECRETS, GPU, LEASE = {secrets}, {gpu}, 86400

import base64, hashlib, json, os, shutil, sys, time
from pathlib import Path
if WORK.startswith("/content/drive/"):
    from google.colab import drive
    drive.mount("/content/drive")
'''

UNPACK = '''#@title 2. 束を照合して展開
code = base64.b64decode("""{agent}""")
assert hashlib.sha256(code).hexdigest() == "{agent_sha}", "道具が書き換わっています"
root, bundle = Path(ROOT), Path(WORK) / "bundle"
(root / "incoming").mkdir(parents=True, exist_ok=True)
(root / "agent.py").write_bytes(code)
shutil.copyfile(bundle / "manifest.json", root / "manifest.json")
sys.path.insert(0, ROOT)
import agent, subprocess

def call(command, data=None, **options):
    argv = [sys.executable, str(root / "agent.py"), "--root", ROOT, *(f"--{{k}}={{v}}" for k, v in options.items())]
    argv += ["--stdin", command] if data is not None else [command]
    done = subprocess.run(argv, input=None if data is None else json.dumps(data).encode(), capture_output=True,
                          stdin=subprocess.DEVNULL if data is None else None)
    lines = [x for x in done.stdout.decode().splitlines() if x.startswith(agent.MARK)]
    if not lines:
        raise RuntimeError(done.stderr.decode()[-2000:])
    reply = json.loads(lines[-1][len(agent.MARK):])
    if not reply["ok"]:
        raise RuntimeError(reply["error"])
    return reply

call("init", tag=TAG)
for name in call("have", expect=EXPECT)["missing"]:  # つなぎ直したあとは、足りない断片だけ
    shutil.copyfile(bundle / "parts" / name, root / "incoming" / name)
left = call("have", expect=EXPECT)["missing"]
assert not left, f"断片が壊れているか、まだ Drive に届いていません: {{left[:5]}}"
call("unpack", expect=EXPECT)
print("入力の照合が終わりました")
'''

RUN = '''#@title 3. 実行（中断するとジョブも止めます）
def secret(name):
    from google.colab import userdata
    return userdata.get(name)

key = None
if {signed}:
    key = agent.run_key(secret("{key_env}").encode(), TAG).hex()
config = {{"tag": TAG, "secrets": {{name: secret(name) for name in SECRETS}}, "key": key, "check_gpu": bool(GPU)}}
call("start", config, expect=EXPECT, lease=LEASE)
del config, key
offset = 0
try:
    while True:
        got = call("poll", offset=offset, lease=LEASE)
        data = base64.b64decode(got["log"])
        offset += len(data)
        if data:
            print(data.decode("utf-8", "replace"), end="", flush=True)
        if got["state"] not in agent.LIVE and offset >= got["log_bytes"]:
            break
        time.sleep(0 if offset < got["log_bytes"] else {poll})
except KeyboardInterrupt:
    print("止めます", call("stop"))
print("状態:", got["state"], got.get("problems", []))
'''

SAVE = '''#@title 4. 結果を Drive へ写して、ランタイムを切る
source, target = root / "out", Path(WORK) / f"result-{{TAG}}"
result = json.loads((source / "result.json").read_text(encoding="utf-8"))
(target / "parts").mkdir(parents=True, exist_ok=True)
for row in result["parts"]:
    path = target / "parts" / row["name"]
    if not (path.is_file() and path.stat().st_size == row["bytes"] and agent.file_digest(path) == row["sha256"]):
        shutil.copyfile(source / "parts" / row["name"], path)
for name in ("result.sig", "result.json"):  # 一覧は最後に置く
    if (source / name).exists():
        shutil.copyfile(source / name, target / name)
if (root / "log.txt").exists():
    shutil.copyfile(root / "log.txt", target / "log.txt")
print("保存しました:", target)
if WORK.startswith("/content/drive/"):
    drive.flush_and_unmount()  # 書き込みが Drive に届くまで待つ
if DISCONNECT:
    from google.colab import runtime
    runtime.unassign()
'''


def cell(kind, source):
    body = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    return {**body, "execution_count": None, "outputs": []} if kind == "code" else body


def export(bundle, out, poll=10):
    """ノートブックと束を 1 つのフォルダーにまとめる。鍵は書かず、登録する名前だけを書く。"""
    bundle.check_payload()
    tag, spec = uuid4().hex[:16], bundle.contract
    names = spec["secret_env"]
    require(bundle.doc["parts"] or bundle.doc["files"], "束が空です")
    code = agent_bytes()
    intro = INTRO.format(name=spec["name"], gpu=json.dumps(spec["gpu"], ensure_ascii=False), secrets=", ".join(names) or "なし",
                         key_note=f"と `{KEY_ENV}`" if bundle.signed else "", tag=tag)
    notebook = {"nbformat": 4, "nbformat_minor": 0, "metadata": {
        "accelerator": "GPU" if spec["gpu"] else "None", "colab": {"provenance": []},
        "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}, "cells": [
        cell("markdown", intro),
        cell("code", SETUP.format(folder=plain(out).name, tag=tag, digest=bundle.digest, secrets=json.dumps(names),
                                  gpu=repr(bool(spec["gpu"])))),
        cell("code", UNPACK.format(agent=base64.b64encode(code).decode(), agent_sha=agent.digest_of(code))),
        cell("code", RUN.format(signed=bundle.signed, key_env=KEY_ENV, poll=poll)),
        cell("code", SAVE.format())]}
    with new_folder(out) as stage:
        (stage / "job.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        shutil.copytree(bundle.parts, stage / "bundle" / "parts")
        (stage / "bundle" / "manifest.json").write_bytes(bundle.raw)
    record = bundle.folder / "runs" / tag
    record.mkdir(parents=True)
    (record / "colab.json").write_bytes(encode({"tag": tag, "job_digest": bundle.digest}))
    return {"tag": tag, "folder": str(plain(out)), "notebook": "job.ipynb", "secrets_to_register": [
        *names, *([KEY_ENV] if bundle.signed else [])], "image_used": False}


def bring_back(bundle, folder, out, accept_unsigned=False):
    """持ち帰った result-<札> を照合して受け取る。持ち帰ったもの自体は変えない。"""
    folder = plain(folder)
    tag = agent.read_json(folder / "result.json", {}).get("tag")
    require(isinstance(tag, str) and len(tag) == 16 and tag.isalnum() and (bundle.folder / "runs" / tag / "colab.json").is_file(),
            "この束から作ったノートブックの結果ではありません")
    result, signed = read_result(bundle, folder, tag, accept_unsigned)
    for row in result["parts"]:
        path = plain(folder / "parts" / row["name"])
        require(path.is_file() and path.stat().st_size == row["bytes"] and agent.file_digest(path) == row["sha256"],
                f"断片が足りないか壊れています: {row['name']}（Drive からの取り込みをやり直してください）")
    if not signed:
        say("[受け取り] 署名のない結果です。書き換えられていないことは確かめられません")
    return deliver(bundle, result, signed, folder / "parts", out, folder / "log.txt", "colab")
