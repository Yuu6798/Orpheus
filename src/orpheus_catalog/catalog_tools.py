"""`mv` と `model3d` の外にある入口（orpheus・起動画面・scripts・tools）の登録。

1 項目 = `ITEMS` の 1 つの `_item(...)`。新しい入口は、近いものの隣へ差し込む。
引数は手で書かず、`tool_parameters.json` に実際の構文解析器から写す
（`ORPHEUS_UPDATE_GOLDEN=1` で `tests/test_catalog_tools.py` を流すと作り直す）。
カタログを読むときに scripts や tools を import しない。
"""
from __future__ import annotations

import json
from functools import lru_cache
from importlib.resources import files
from typing import Any

from . import resources
from ._capability_catalog_impl import (
    TOOL_RESOLUTION,
    _argument,
    _component_failure,
    _requirements,
    _schema,
    _walk_parser,
)

TOOL_RESOLUTION.update({
    "separate-python": {"resolution": "separate-environment", "required_on_path": None},
    "git": {"resolution": "path", "required_on_path": True},
    "uv": {"resolution": "path", "required_on_path": True},
})
_KEY_NOTE = "GEMINI_API_KEY を環境変数から読み、Google の API へ送る。"
_TERPSICHORE = ["uv", "run", "--no-sync", "--project", "tools/terpsichore", "terpsichore"]

# 入口に見えるが、単独では使わないファイル。理由を書かずに外さない
NOT_ENTRYPOINTS = {
    "scripts/vlm_common.py": "検品のアダプタ（vlm_*.py）が共有する部品",
    "tools/measure_dance_reference.py": "check_golden.py が、固定版の写しの中で呼ぶ部品",
    "tools/preview/prepare.py": "ルートと体験版の起動ファイル（Start-Orpheus.*）が呼ぶ部品",
}


def _item(id: str, argv: list[str], summary: str, docs: str, *, domain: str, aliases=(), tags=(), outputs=(),
          network="never", network_note=None, external="never", external_note=None, tools=(), extras=(),
          source: str | None = None) -> dict[str, Any]:
    return {"id": id, "argv": argv, "summary": summary, "docs": docs, "domain": domain, "aliases": list(aliases),
            "tags": list(tags), "outputs": list(outputs), "source": source,
            "requires": _requirements(extras, tools, network=network, network_note=network_note,
                                      external_process=external, external_process_note=external_note)}


def _script(name: str, summary: str, docs: str, *command: str, **options) -> dict[str, Any]:
    path = f"scripts/{name}.py"
    return _item(".".join(["script", name, *command]), ["python", path, *command], summary, docs, source=path,
                 domain="integration", **options)


def _provider(note: str, *, external: str = "recipe-defined") -> dict[str, Any]:
    """tools/gpu_job/job.py の、相手が --provider の設定で決まる命令の副作用。"""
    return {"network": "recipe-defined", "external": external, "tools": ["configured-process"],
            "network_note": f"相手は --provider と --relay の設定で決まり、local なら通信しない。{note}",
            "external_note": "手元の別プロセス、または設定した ssh・scp・物置きのプログラムを使う"}


def _terpsichore(command: str, summary: str, **options) -> dict[str, Any]:
    options.setdefault("tools", [])
    options["tools"] = ["separate-python", *options["tools"]]
    docs = "docs/terpsichore-dance.md" if command.startswith("dance ") else "docs/terpsichore.md"
    return _item(f"terpsichore.{command.replace(' ', '.')}", [*_TERPSICHORE, *command.split()], summary, docs, domain="dance",
                 source="tools/terpsichore/src/terpsichore/cli.py", **options)


def _aether(command: str, summary: str, *, tags=(), **options) -> dict[str, Any]:
    argv = ["uv", "run", "--no-sync", "--project", "tools/aether", "aether", command]
    return _item(f"aether.{command}", argv, summary, "docs/aether.md", domain="model3d",
                 source="tools/aether/src/aether/cli.py", tools=["separate-python"],
                 tags=[f"aether {command}", *tags], **options)


def _athena(command: str, summary: str, *, tags=(), **options) -> dict[str, Any]:
    argv = ["uv", "run", "--no-sync", "--project", "tools/athena", "athena", command]
    return _item(f"athena.{command}", argv, summary, "docs/athena.md", domain="dance",
                 source="tools/athena/src/athena/cli.py", tools=["separate-python"],
                 tags=[f"athena {command}", *tags], **options)


def _daedalus(command: str, summary: str, **options) -> dict[str, Any]:
    argv = ["uv", "run", "--no-sync", "--project", "tools/daedalus", "daedalus", command]
    options["tools"] = ["separate-python", *options.get("tools", [])]
    if command in {"build", "look", "replay", "freeze"}:
        options.update(network="environment-dependent", external="recipe-defined",
                       network_note="標準処理はローカル。任意の組立コードを実行するため、信頼済みの設計書に限る。",
                       external_note="組立コードに依存する。replay は --model3d を指定すると別プロセスでも照合する。")
    docs = "docs/daedalus-drawn.md" if command in {"crops", "head"} else "docs/daedalus.md"
    return _item(f"daedalus.{command}", argv, summary, docs, domain="model3d",
                 source="tools/daedalus/src/daedalus/cli.py", **options)


ITEMS: list[dict[str, Any]] = [
    _item("app.start", ["orpheus-start"], "音源・歌詞・画像を画面で選んで歌詞付き動画を作る起動画面を開きます。--check は画面を出さずに環境だけを確かめます。",
          "docs/song.md", domain="2d", aliases=["起動画面を開く"], extras=["fx"], external="always", tools=["ffmpeg"],
          external_note="動画の書き出しに FFmpeg、結果の確認に既定のブラウザーを使う。--check でも FFmpeg の対応を調べる"),

    _script("demucs_separate", "導入済みの Demucs でボーカルを取り出し、mv run-adapter の分離結果として渡します。", "docs/adapters.md",
            aliases=["Demucs でボーカル分離"], outputs=["vocals.wav"], network="environment-dependent",
            network_note="重みが手元に無いと、Demucs が取得し得る", external="always", tools=["separate-python"],
            external_note="Demucs を入れた別の Python で動かす"),
    _script("qwen_align", "手元に置いた Qwen の強制整列モデルで歌詞の時刻を推定し、共通形式へ書き出します。", "docs/adapters.md",
            aliases=["Qwen 強制整列"], outputs=["alignment JSON"], tools=["separate-python"]),
    _script("suno_align", "保存済みの Suno の歌詞アラインメントを共通形式へ直します。語を行へ一意に決められない所は unknown にします。",
            "docs/adapters.md", aliases=["Suno アラインメント変換"], outputs=["alignment JSON", "語ごとの秒"]),
    _script("external_api", "外部 API を呼んだ回数・トークン・秒の台帳を集計して表示します。送信はしません。", "docs/external-api.md",
            aliases=["外部 API の台帳", "API の予算"]),
    _script("image_gemini", "画像編集の依頼の束を Gemini の画像モデルへ送り、結果を束に保存します。mv handoff run から呼びます。",
            "docs/handoff.md", aliases=["Gemini 画像アダプタ"], outputs=["image-job-result/0.1", "PNG"], network="opt-in",
            network_note=_KEY_NOTE + "--allow-send が無ければ送らない"),
    _script("image_gemini_batch", "複数の依頼の束を Gemini の Batch API へまとめて投入します。", "docs/handoff.md", "submit",
            aliases=["画像のバッチ投入"], outputs=["image-batch-state/0.1"], network="opt-in",
            network_note=_KEY_NOTE + "--allow-send が無ければ送らない"),
    _script("image_gemini_batch", "投入した画像バッチの進み具合を調べます。", "docs/handoff.md", "status", network="always",
            network_note=_KEY_NOTE + "読み取りだけ"),
    _script("image_gemini_batch", "終わった画像バッチの結果を、それぞれの束へ書き戻します。", "docs/handoff.md", "collect",
            outputs=["image-job-result/0.1", "PNG"], network="always", network_note=_KEY_NOTE + "結果の取得だけ"),
    _script("image_gemini_batch", "動いている画像バッチを取り消します。", "docs/handoff.md", "cancel", network="opt-in",
            network_note=_KEY_NOTE + "--allow-send が無ければ送らない"),
    _script("image_standin", "画像を送らずに、依頼の束へ合成の結果を返す代役です。受け渡しの確認に使います。", "docs/handoff.md",
            aliases=["画像アダプタの代役"], outputs=["image-job-result/0.1", "PNG"]),
    _script("video_standin", "動画を生成せずに、依頼の束へ合成の MP4 を返す代役です。受け渡しの確認に使います。", "docs/handoff.md",
            aliases=["動画アダプタの代役"], outputs=["video-job-result/0.2", "MP4"], external="always", tools=["ffmpeg"],
            external_note="合成の動画を書き出す"),
    _script("video_gemini_omni", "始点画像と指示文を Gemini の動画モデルへ送り、短い動画を保存します。", "docs/video-gemini-omni.md",
            aliases=["Gemini 動画生成アダプタ"], outputs=["MP4", "video-job-result/0.2"], network="opt-in",
            network_note=_KEY_NOTE + "--allow-send が無ければ送らない"),
    _script("vlm_claude", "検品の依頼にあるコマと設定画を Claude へ送り、指摘を推定として返します。mv inspect check --vlm から呼びます。",
            "docs/inspect.md", aliases=["Claude の検品アダプタ"], outputs=["inspect-vlm-response/0.1"], tools=["separate-python"],
            network="opt-in", network_note="Anthropic の API へ画像を送る。--allow-send が無ければ送らない"),
    _script("vlm_gemini", "検品の依頼にあるコマと設定画を Gemini へ送り、指摘を推定として返します。mv inspect check --vlm から呼びます。",
            "docs/inspect.md", aliases=["Gemini の検品アダプタ"], outputs=["inspect-vlm-response/0.1"], network="opt-in",
            network_note=_KEY_NOTE + "--allow-send が無ければ送らない"),
    _script("vlm_openai_compat", "検品の依頼を、手元で動かしている OpenAI 互換のモデルのサーバーへ渡し、指摘を推定として返します。",
            "docs/inspect.md", aliases=["手元のモデルで検品"], outputs=["inspect-vlm-response/0.1"], network="opt-in",
            network_note="既定の相手はこの PC（127.0.0.1）だけ。--allow-remote と --allow-send の両方を付けたときだけ、ほかの相手へ画像を送る"),
    _script("vlm_standin", "画像を見ずに、指定した指摘だけを返す検品の代役です。受け渡しの確認に使います。", "docs/inspect.md",
            aliases=["検品アダプタの代役"], outputs=["inspect-vlm-response/0.1"]),

    _script("segment_rembg", "別に入れた rembg で、コマごとの人物の切り抜きを作ります。mv inspect check --segmenter から呼びます。",
            "docs/inspect.md", aliases=["rembg で切り抜き"], outputs=["マスクの PNG"], tools=["separate-python"],
            network="environment-dependent", network_note="モデルが手元に無いと、rembg が取得し得る。コマは送らない"),
    _script("segment_standin", "モデルを使わずに、背景の色から離れた画素だけを切り抜く代役です。受け渡しの確認に使います。", "docs/inspect.md",
            aliases=["切り抜きの代役"], outputs=["マスクの PNG"]),
    _script("repair_standin", "モデルを使わずに、前後のコマを混ぜて区間を埋める代役です。mv inspect repair の受け渡しの確認に使います。",
            "docs/inspect.md", aliases=["コマの補修の代役"], outputs=["PNG の連番"]),

    *[_item(f"tool.gpu_job.{command}", ["python", "tools/gpu_job/run.py", command], summary, "docs/recipes/gpu-rehearsal.md",
            domain="integration", source="tools/gpu_job/run.py", **options) for command, summary, options in (
        ("pack", "指定したファイルだけを、GPU へ渡す前の予行用のフォルダーに写します。", {"outputs": ["local-rehearsal/0.1"]}),
        ("simulate", "確認した指紋を渡し、GPU もネットワークも使わずに実行の流れを模します。", {}),
        ("status", "予行の状態と記録を照合して表示します。", {}),
        ("stop", "予行に停止の印を付けます。", {}),
        ("collect", "予行の結果を、照合してから新しいフォルダーへ回収します。", {"outputs": ["receipt.json"]}))],
    *[_item(f"tool.gpu_launch.{command}", ["python", "tools/gpu_job/job.py", command], summary, "docs/recipes/gpu-rehearsal.md",
            domain="integration", source="tools/gpu_job/job.py", **options) for command, summary, options in (
        ("check", "実際の GPU ジョブの契約（命令・入力・出力・上限）の形を確かめます。送信も起動もしません。", {}),
        ("pack", "契約に書いた入力だけを写し、断片ごとに照合できる束を作ります。送信も起動もしません。",
         {"aliases": ["GPU へ渡す束を作る"], "outputs": ["gpu-job-bundle/0.1"]}),
        ("verify", "束の形・署名・中身を照合します。送信も起動もしません。", {}),
        ("plan", "提供元の単価と転送の見積もりから、最悪の費用と確認の digest を出します。何も作らず、送りません。",
         {"aliases": ["GPU の費用を見積もる"], **_provider("単価と一覧を読むだけで、課金はしない")}),
        ("run", "計画どおりに GPU の実行先を用意して命令を動かし、出力を受け取り、止まったことを確かめます。",
         {"aliases": ["GPU ジョブを動かす", "RunPod で動かす"], "outputs": ["gpu-job-receipt/0.1", "log.txt"],
          **_provider("素材を送り、課金が始まる。--provider local 以外は --allow-spend と、plan が出した digest の両方が要る", external="always")}),
        ("recover", "手元の道具が落ちた起動の続きをして、受け取りと停止の確認まで進めます。",
         {"aliases": ["途中で切れた GPU ジョブの続き"], "outputs": ["gpu-job-receipt/0.1"], **_provider("動いている間は課金が続く")}),
        ("list", "手元の台帳にある起動を並べます。提供元には問い合わせません。", {}),
        ("stop", "1 つの起動を止め、止まったことを確かめます。", {"aliases": ["GPU を止める"], **_provider("提供元へ停止を頼み、課金を止める")}),
        ("close-by-hand", "道具で停止を確かめられなかった起動を、人が提供元の画面で確かめたこととして閉じます。道具は確かめません。", {}),
        ("reconcile", "台帳と提供元の一覧を突き合わせ、残っている起動を出します。--stop と digest を渡すまで何も止めません。",
         {"aliases": ["止め忘れた GPU を探す"], **_provider("一覧を読む。--stop を付けたときだけ止めて、課金を止める")}),
        ("colab-export", "Colab で開くノートブックと束を書き出します。Colab は操作しません。", {"outputs": ["ipynb"]}),
        ("colab-import", "Colab から持ち帰った結果を照合して受け取ります。", {"outputs": ["gpu-job-receipt/0.1"]}))],
    _item("tool.preview", ["python", "-m", "tools.preview"], "公開用の合成見本だけを使う体験版の ZIP を作る、または照合します。",
          "docs/capabilities.md", domain="development", source="tools/preview/__main__.py", aliases=["体験版の ZIP を作る"],
          outputs=["ZIP"], extras=["fx"], tools=["ffmpeg", "uv", "git"], network="environment-dependent",
          network_note="--windows は配布物を作り直す。組み立て用のパッケージが手元に無いと uv が取得し得る", external="opt-in",
          external_note="ZIP を作るときに使う。--verify だけなら起動しない"),
    *[_item(f"tool.blind_review.{command}", ["python", "tools/blind_review.py", command], summary, "docs/evaluations.md",
            domain="development", source="tools/blind_review.py", aliases=aliases, outputs=outputs) for command, summary, aliases, outputs in (
        ("make", "作り手を伏せて 2 つの出力を人が見比べる一式（確認ページ・記録用紙）と、別に保管する鍵を作ります。",
         ["盲検の一式を作る", "人が見比べる"], ["blind-review-key/0.1", "blind-review-answers/0.1", "review.html"]),
        ("score", "盲検の鍵と回答を照らして、問いごとに票を数えます。どちらが良いかは決めません。",
         ["盲検の集計"], ["blind-review-score/0.1"]))],
    _item("tool.check_golden", ["python", "tools/check_golden.py"], "この PC で基準の版と今の版を描き、出力と全コマを照合します。",
          "docs/setup.md", domain="development", source="tools/check_golden.py", aliases=["基準の版と描画を照合"],
          tools=["git", "uv", "ffmpeg"], external="always", external_note="基準の版を別の環境で動かす",
          network="environment-dependent", network_note="基準の版の依存が手元に無いと uv が取得し得る"),
    _item("tool.compare_sequences", ["python", "tools/compare_sequences.py"], "過去の 2 つの版で、合成例の透過連番の時間と出力を比べます。",
          "docs/evaluations.md", domain="development", source="tools/compare_sequences.py", tools=["git"], external="always",
          external_note="版ごとに別の Python を起動する"),

    _terpsichore("demo", "素材なしで振付と、試写用の model3d レシピを作ります。", outputs=["job.json", "recipe.json", "take"]),
    _terpsichore("dance demo", "18 拍の見本の譜面から、腕の重さと足の支えまで計算した踊りを作ります。素材は要りません。",
                 aliases=["譜面から踊りを作る見本"], outputs=["dance.json", "job.json", "recipe.json", "take"]),
    _terpsichore("dance new", "拍ごとの譜面（技・手の形・腰の深さ・静止）とジョブのフォルダーを作ります。計算はしません。"
                 "--after で前の版の take を渡すと、変わった所の前後だけを解き直すジョブになります。",
                 aliases=["振付の譜面を書き始める", "仕上げた踊りの一部だけを直す"], outputs=["terpsichore-dance/0.1", "job.json", "recipe.json"]),
    _terpsichore("dance draft", "譜面の下書きの確認ページと、拍ごとの申告表を作ります。重さの釣り合いは計算しません。",
                 outputs=["declared.md", "review.html"]),
    _terpsichore("dance words", "譜面で使える技・手の形・動き方と、その既定値を JSON で出します。"),
    _terpsichore("sway", "演出台帳の一つのカットから追跡点と編集点を 240 Hz の揺れの譜面用に変換します。",
                 outputs=["plan.json"]),
    _terpsichore("recast", "演出台帳のキメを新しい体格の骨長と靴底に合わせ、重さに応じた予備動作を加えます。",
              outputs=["motion.npz", "retarget.json"]),
    _terpsichore("run", "ジョブの設定から動きを計算し、BVH と確認ページを書き出します。", outputs=["motion.npz", "motion.bvh", "review.html"]),
    _terpsichore("observe", "手元の動画とモデル、または検出済みの配列から、関節の観測点をまとめます。", outputs=["observations.json"],
                 external="opt-in", tools=["ffmpeg"], external_note="動画を渡したときだけ復号に使う"),
    _terpsichore("sam3d", "SAM 3D Body で推定した関節（keypoints.npz）を、動きの復元に渡す観測点とジョブに変えます。",
                 outputs=["marks.npz", "priors.npz", "observations.json", "job.json"]),
    _terpsichore("match", "参照の区間から動きを復元し、同じ時刻の投影・関節角・動作の時刻を照合します。", outputs=["match.json"],
                 external="opt-in", tools=["ffmpeg"], external_note="動画を渡したときと --movie のときに使う"),
    _terpsichore("verify", "書き出した動きのハッシュ・関節・BVH を検査します。"),
    _terpsichore("handoff", "描画に使った両腕と衣装を全コマで調べ、交差が無ければ動画を複製します。", outputs=["MP4"], external="always",
                 tools=["ffmpeg"], external_note="渡された動画を復号して照合する"),
    _terpsichore("replay", "入力を照合して計算し直し、前の結果と比べます。"),
    _terpsichore("freeze", "照合の済んだ設定と入力を、持ち運べるフォルダーに固定します。"),
    _terpsichore("blender", "計算した骨格を Blender に焼き込み、保存後に全コマを読み戻します。", outputs=["blend"], external="always",
                 tools=["blender"], external_note="--executable で渡した Blender を裏で起動する"),
    _terpsichore("rig probe", "VRM など既存の人型の骨格から、振付の関節との対応表と、移植に使う静止姿勢を作ります。", outputs=["map.json", "bind.npz"],
                 external="always", tools=["blender"], external_note="--executable で渡した Blender を裏で起動する"),
    _terpsichore("rig apply", "移植した動きを既存の骨格の複製に書き、保存後に全コマを読み戻します。元のファイルは変えません。", outputs=["blend"],
                 external="always", tools=["blender"], external_note="--executable で渡した Blender を裏で起動する"),
    _terpsichore("rig surfaces", "書き戻した骨格から、衣装の検査に渡す腕と衣装の面を全コマで取り出します。", outputs=["terpsichore-surfaces/0.1"],
                 external="always", tools=["blender"], external_note="--executable で渡した Blender を裏で起動する"),
    _terpsichore("recipe", "model3d が別プロセスで呼ぶ工程表を作ります。", outputs=["recipe.json"]),
    _aether("demo", "合成人物と背景で、深度合成と単一空間の 4DGS 描画を試し、再生成まで照合します。",
            aliases=["Aether のデモ", "4DGS を試す"],
            outputs=["spec.json", "demo.json", "dance.json", "passes.json", "char", "char_depth", "render/aether_viewer.html"]),
    _aether("shot", "人物の高さ、画角、上下の余白から回り込み用のカメラを作ります。",
            tags=["画角", "カメラの自動配置", "aether-shot"], outputs=["cameras.json"]),
    _aether("preview", "代表コマの背景・塗膜・合成結果を並べ、差分 JSON で演出を試します。",
            tags=["3層試写", "4DGS", "主線", "モーションブラー", "--overlay"],
            outputs=["preview_sheet.png", "preview.json", "manifest.json"]),
    _aether("bake", "Daedalus の人物の形・塗膜・骨の重みを、動かせるガウシアン粒子に移します。",
            tags=["4DGS", "人物のベイク"], outputs=["splats_static.npz", "manifest.json"]),
    _aether("stage", "3DGS・4DGS の背景を描き、深度合成用の色と 16bit 遮蔽深度、照明のキーを書き出します。",
            aliases=["背景の深度オクルージョン"], tags=["16bit深度", "3DGS PLY", "動く背景", "パターン2"],
            outputs=["room", "room_depth", "stage_light.json", "stage_passes.json", "manifest.json"]),
    _aether("render", "背景・人物・効果を同じ空間で 4DGS 描画し、仕上げ用の連番と色・深度の比較画面を作ります。",
            aliases=["ガウシアンスプラッティング", "単一空間4DGS描画"], tags=["Aether 描画", "光学ボケ", "パターン3", "コマの再利用", "--reuse", "--jobs", "衣装の頂点補正"],
            outputs=["frames_beauty", "frames_depth", "frames.json", "finish.json", "render.json", "aether_viewer.html", "manifest.json"]),
    _aether("keyflow", "原画計画付きの描画設定から表面投影で試写用の色連番を作ります。保存済みの原画と深度の中割りにも対応します。",
            tags=["試写", "表面投影", "原画区間", "深度", "双方向補間", "--jobs", "--reuse"],
            outputs=["frames_beauty", "frames_depth", "frames.json", "finish.json", "keyflow.json", "manifest.json"]),
    _aether("laplace", "踊る人物と夜の水辺を、光を前後のコマから予測して検算しながら、計算だけで描きます。Blender と画像生成は使いません。",
            aliases=["ラプラス予測描写", "ラプラスの予測描画", "順逆双方向の検算で中割り", "数式だけで人物を描く"],
            tags=["順逆の検算", "光の予測", "プロシージャル描画", "水面の映り込み", "花畑", "--proof"],
            outputs=["frames_beauty", "frames.json", "finish.json", "laplace.json"]),
    _aether("storm", "1 枚のきっかけ表から 3 層ハイブリッド嵐舞台・線光源・物理効果音を描きます。GPU が無ければ決定論 CPU 試写へ切り替わります。",
            aliases=["嵐と雷の舞台を描く"],
            tags=["Stage V2", "線光源", "きっかけ表", "効果音合成", "--frames", "--backend"],
            outputs=["stage.npz", "textures_v2", "sound/mix.wav", "sound/oto.json", "sound/oto.png", "frames_beauty", "storm_report.json"]),
    _aether("verify", "出力か凍結先のファイル・実装・環境を照合します。--spec で元の設計書と入力も確かめます。"),
    _aether("replay", "別のフォルダーに粒子や描画を再生成し、元の出力と全ファイルをバイト単位で照合します。",
            outputs=["manifest.json"]),
    _aether("freeze", "再生成が一致した入力・出力・実装と依存のロックを一緒に保存します。",
            outputs=["freeze.json", "take", "src/aether", "uv.lock"]),
    _athena("demo", "踏み込み・急停止・居合・斬り・納刀の 6 秒を計算し、検査の結果と、回して見られる確認ページを作ります。",
            aliases=["Athena のデモ", "アクションの動きを試す"], outputs=["report.json", "action_viewer.html", "preview.png", "actors"]),
    _athena("build", "疾走・瞬歩・空中からの着地・居合と斬り・槍の薙ぎと投擲・鍔迫り合い・被弾を並べた譜面から、骨格と武器の動きを計算して検査します。",
            aliases=["アクションの振付を作る", "殺陣の動きを作る", "刀や槍の動きを作る", "戦う動き", "槍を投げる動き", "走って斬る動き",
                     "斬られて吹き飛ぶ動き"],
            tags=["アクション", "殺陣", "居合", "抜刀", "槍", "ヒットストップ", "剣戟", "被弾", "--bind", "--fit-weapons"],
            outputs=["motion.npz", "target.npz", "poses.npz", "motion.bvh", "props.npz", "contacts.json", "action_cues.json",
                     "report.json", "action_viewer.html", "preview.png"]),
    _athena("verify", "書き出した動きのファイルを照合し、足の滑り・関節・刃筋・鞘・当たりなどを、保存した動きから測り直します。",
            tags=["刃筋", "足の滑り", "--strict"]),
    _athena("replay", "凍結した譜面から動きをもう一度計算し、全ファイルをバイト単位で照合します。", outputs=["report.json"]),
    _athena("freeze", "再計算が一致した動きを、エンジンの実装と依存のロックごと保存します。",
            outputs=["freeze.json", "take", "src/athena", "uv.lock"]),
    _athena("preview", "計算した動きの見せ場を 1 枚に並べるか、全コマの連番を人形で描きます。", tags=["絵コンテ", "--sequence"],
            outputs=["PNG"]),
    _daedalus("demo", "合成設定画で造形・塗膜・リグ・比較と動作確認を試します。", outputs=["spec.json", "take"]),
    _daedalus("build", "断面や自作の塗膜、組立コードを読み、リグ付きキャラクターを作ります。",
              outputs=["model.glb", "bind.npz", "look.json", "viewer.html", "manifest.json"]),
    _daedalus("look", "影と輪郭線の付いた絵を姿勢ごとに描き、画素ごとの部品名と、設定画からはみ出した所・空いた所の部品名を出します。--ledger を付けると、変わった部位だけを作り直して描き直します。",
              outputs=["board.png", "look.json", "*_*.png", "*_*.parts.png"]),
    _daedalus("crops", "設定画から正面・横顔・目を切り出し、画像を作る AI に渡すレイヤー分解の依頼文を書きます。送信はしません。",
              outputs=["front.png", "left.png", "eyes.png", "image-job/0.1"]),
    _daedalus("head", "レイヤーに分けた絵から、髪の束・顔・目・角・飾りの線と色を読み、頭の設計書と確認用の絵を作ります。",
              outputs=["spec.json", "build.py", "read.json", "hair.json", "parts.json", "report.json", "check"]),
    _daedalus("inbetween", "指定した原画を関節と揺れ鎖で曲げて間を描くか、全コマの姿勢から必要な原画を選びます。陰の付いた原画は光を逆算して陰を付け直します。透視投影では撮影時刻と軌道を保存します。",
              outputs=["inbetween.json", "frames/*.png", "pins.npz", "masks/*.npy", "drawings/*.png", "keys.json", "anchors.npz"]),
    _daedalus("drawings", "顔の原画から、まぶた・髪・手・文字を分けて中割りを作ります。",
              outputs=["drawings.json", "frames/*.png", "anchors.npz"]),
    _daedalus("perform", "姿勢のキメと拍表から、正面・側面・8方向の設定画を揺れ物や天候とともに動かします。",
              outputs=["performance.json", "frames/*.png", "motion.npz"]),
    _daedalus("score", "髪や袖の揺れの観測点から編集用の譜面を推定します。2 秒区間の多重射撃法で 240 Hz の運動と指定した壁への接触を計算し、保留点で補間と外挿を検算します。",
              outputs=["score.json", "preview.npz", "report.json"]),
    _daedalus("recast", "別衣装の鎖を動かして衣装の面と人体を検査し、接写の塗膜と描画用の姿勢を出力します。",
              outputs=["poses.npz", "physical.npz", "cameras.json", "recast.json"]),
    _daedalus("contact", "動くボーンの周囲に距離場を作り、独立した揺れ鎖と衣装の貫入を部位ごとに補正します。",
              outputs=["poses.npz", "cloth.npz", "contact.json", "manifest.json", "integration.npz"]),
    _daedalus("preflight", "描画前に骨格と揺れ鎖の衝突・虹彩遮蔽・接地・中割りリスクを調べ、直接描画するコマを提案します。",
              outputs=["preflight.json"]),
    _daedalus("measure", "設定画と試写を重ねて輪郭と横顔の修正位置を記録し、指定した部品の貫通を調べます。", outputs=["notes.json"],
              external="opt-in", external_note="--model3d で紙と横顔の検査を呼ぶ。面の組を指定してあれば check.penetration も呼ぶ。"),
    _daedalus("verify", "組立コードを実行せずに入力・出力・重み・重ね着と凍結先を検査します。"),
    _daedalus("replay", "別のフォルダーに組み立て直し、全ファイルをバイト単位で照合します。"),
    _daedalus("freeze", "再生成が一致した設計書と成果物、実装と依存のロックを固定します。", outputs=["freeze.json"]),
    _daedalus("recipe", "造形を model3d の external.run で呼び出せる工程表を作ります。", outputs=["recipe.json"]),
    *[_daedalus(name, "線と影を model3d で設定し、Blender EEVEE の試写と WebGL2 を同じ枠で比較します。",
                outputs=["model.blend", "comparison.html", "blender.json"], tools=["blender"], external="always",
                external_note="指定された Blender を起動する。標準の NPR は model3d の look.toon と look.lit を使う。")
      for name in ("blender", "render")],
]

# orpheus 自身。引数と説明は構文解析器から読み、副作用だけをここで宣言する
_READS = {"external": "environment-dependent",
          "external_note": "実行前提を付けるとき、FFmpeg・Node の版と端末内の接続だけを調べる"}
ORPHEUS_RUNTIME: dict[str, dict[str, Any]] = {
    "capabilities": _READS, "search": _READS, "show": _READS, "workflows": _READS, "validate": _READS,
    "schema": {}, "docs": {}, "evaluations": {}, "formats": {}, "readiness": {}, "template": {},
    "doctor": {"external": "always", "external_note": "FFmpeg・Node・ブラウザー・指定した Blender・tools/* 仮想環境の版を調べる。取得や描画はしない"},
    "exec": {"network": "recipe-defined", "external": "always",
             "network_note": "呼び出す能力の通信条件に従う",
             "external_note": "指定した能力の入口を ORPHEUS_AGENT=1 付きの子プロセスとして起動する"},
    "mcp": {"network": "recipe-defined", "external": "opt-in",
            "network_note": "標準入出力の JSON-RPC 2.0 のみ。呼び出すツールが通信する場合のみその条件に従う",
            "external_note": "資料・雛形・形式照会は同一プロセスで処理する。実行前提の確認では版の検査、orpheus_workflow では mv を起動する"},
}


@lru_cache(maxsize=1)
def recorded_parameters() -> dict[str, list[dict[str, Any]]]:
    return json.loads(files("orpheus_catalog").joinpath("tool_parameters.json").read_text(encoding="utf-8"))


def _capability(item: dict[str, Any], arguments: list[dict[str, Any]]) -> dict[str, Any]:
    return {"id": item["id"], "kind": "command", "domain": item["domain"], "maturity": "experimental",
            "summary": item["summary"], "aliases": list(item["aliases"]), "tags": list(item["tags"]),
            "entrypoint": {"argv": list(item["argv"]), "docs": item["docs"]},
            "inputs": [a["name"] for a in arguments if a["required"]], "outputs": list(item["outputs"]),
            "parameters": {"status": "cli", "schema": _schema(arguments), "arguments": arguments},
            "requires": item["requires"], "availability": {"available": True, "reason": None}}


def _orpheus() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    component: dict[str, Any] = {"available": False, "state": "missing", "reason": None, "commands": 0}
    try:
        from .capabilities_cli import parser
        root = parser()
    except Exception as error:
        state, reason = _component_failure(error, {"orpheus_catalog"})
        component.update(state=state, reason=reason)
        return component, []
    result = []
    for path, command, help_text in _walk_parser(root):
        name = ".".join(path)
        runtime = ORPHEUS_RUNTIME.get(name, {"network": "unknown", "external": "unknown"})
        item = _item(f"orpheus.{name}", ["orpheus", *path], command.description or help_text or f"orpheus {' '.join(path)}",
                     "docs/capabilities.md", domain="catalog", tags=path, **runtime)
        arguments = [_argument(action) for action in command._actions if action.dest != "help"]
        result.append(_capability(item, arguments))
    component.update(available=True, state="available", commands=len(result))
    return component, result


def capabilities() -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """部品ごとの状態と項目。ソース一式だけにある入口は、配布版では「未導入」とする。"""
    component, result = _orpheus()
    components = {"orpheus": component}
    recorded = recorded_parameters()
    for item in ITEMS:
        name = item["id"].split(".", 1)[0]
        state = components.setdefault(name, {"available": True, "state": "available", "reason": None, "commands": 0})
        if item["source"] is not None and not resources.SOURCE_TREE:
            state.update(available=False, state="missing", reason="ソース一式だけにある入口です")
            continue
        state["commands"] += 1
        result.append(_capability(item, recorded.get(item["id"], [])))
    return components, result
