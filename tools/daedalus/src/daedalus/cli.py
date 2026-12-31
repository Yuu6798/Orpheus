"""CLI with a single machine-readable result and nonzero status on failure."""

import argparse
import difflib
import json
import os
import re
import sys
from pathlib import Path

# Kept readable without package context so orpheus_catalog can inspect cli.py standalone
HOME = dict(
    look="sheets",
    contact="physics.contact",
    crops="drawn.kit",
    head="drawn.recipe",
    drawings="drawings.direct",
    perform="performance.direct",
    score="performance.score",
    recast="recast.direct",
    recipe="exporters.model3d",
    blender="exporters.blender",
    replay="verify",
    freeze="verify",
)


def parser(parser_class=argparse.ArgumentParser):
    cli = parser_class(prog="daedalus", description="設定画の画素から決定論的にキャラクターを構築する")
    if __package__:  # The Orpheus catalog also inspects this file in isolation.
        from . import __version__

        cli.add_argument("--version", action="version", version=__version__)
    cmds = cli.add_subparsers(dest="command", required=True)

    def command(name, args, help_text, aliases=()):
        sub = cmds.add_parser(name, help=help_text, aliases=aliases)
        for arg in args.split():
            sub.add_argument(arg, type=Path, metavar="DIR" if arg == "target" else arg.upper())
        return sub

    command("demo", "target", "合成人形を作る").add_argument(
        "--detailed", action="store_true", help="高精細塗膜・顔の局所造形・自由毛束を含む実演"
    )
    b = command("build", "spec target", "信頼できる設計書から作る（指定された組立コードを実行）")
    b.add_argument("--ledger", type=Path, help="部位の台帳を置くフォルダー。変わった部位だけを作り直す")
    seen = command(
        "look", "spec target", "完成品を書き出さずに、光と影の付いた絵と部品の地図を作る（組立コードを実行）"
    )
    seen.add_argument("--ledger", type=Path, help="部位の台帳を置くフォルダー。変わった部位だけを描き直す")
    seen.add_argument("--views", nargs="+", metavar="VIEW", help="front oblique など。省略時は設計書の全部")
    seen.add_argument("--poses", nargs="+", metavar="POSE", help="rest（標準）、tour、squat など、main:40 など")
    seen.add_argument("--height", type=int, default=720, help="姿勢の絵の高さ（画素）")
    seen.add_argument(
        "--agent-sheet",
        action="store_true",
        help="VLM 向けに頭頂上面図・斜め俯瞰・身長比目盛り・XOR 差分を統合した agent_sheet.png を併せて書き出す",
    )
    contact = command("contact", "take plan target", "ボーンに追従する距離場で揺れ鎖と衣装の接触を補正する")
    contact.add_argument(
        "--backend", choices=("numpy", "numba"), default="numpy", help="面補正の計算方法（numba は fast が必要）"
    )
    contact.add_argument("--poses", type=Path, help="補正前の骨行列（既定は TAKE/poses.npz）")
    contact.add_argument("--motion", type=Path, help="姿勢の代わりに使う motion.npz または target.npz")
    contact.add_argument(
        "--motion-fps", type=int, nargs=2, metavar=("NUM", "DEN"), help="入力動作の毎秒コマ数の分子と分母"
    )
    contact.add_argument("--reuse", type=Path, metavar="PREVIOUS", help="変更のない鎖と時間窓を検証して引き継ぐ")
    contact.add_argument("--cache", type=Path, help="ボーンごとの距離場を再利用するディレクトリ")
    contact.add_argument("--jobs", type=int, default=1, help="独立した物理群を処理する並列数（既定 1）")
    contact.add_argument("--max-deg-s", type=float, help="揺れ鎖を含む局所角速度の上限（度/秒、指定時に射影）")
    contact.add_argument(
        "--max-energy", type=float, help="関節の単位質量あたり平均運動エネルギー上限（J/kg、指定時に射影）"
    )
    pre = command("preflight", "take out", "描画前に衝突・虹彩・接地・中割りのリスクを調べる")
    pre.add_argument("--drawing-poses", type=Path, help="投影原画計画で拡大に使った描画用姿勢（照合のみ）")
    pre.add_argument("--poses", type=Path, help="全コマの骨行列（NPZ または JSON。既定は TAKE/poses.npz）")
    pre.add_argument(
        "--surface-plan", type=Path, help="接触計画を指定して、バーの代わりに変形後の実表面と急な動きを検査"
    )
    pre.add_argument(
        "--surface-backend",
        choices=("numpy", "numba"),
        default="numpy",
        help="実表面の検査方法（numba は fast が必要）",
    )
    pre.add_argument("--cloth", type=Path, help="変形後の頂点補正（NPZ）")
    pre.add_argument(
        "--sample-mm", type=float, default=0, help="面の追加検査の最大辺長（既定 0 は頂点と面中心のみ）"
    )
    pre.add_argument("--max-deg-s", type=float, default=2160, help="関節の角速度上限（度/秒）")
    pre.add_argument(
        "--max-energy", type=float, default=50, help="関節の単位質量あたり平均運動エネルギー上限（J/kg）"
    )
    pre.add_argument("--camera", type=Path, help="固定カメラの JSON")
    pre.add_argument("--beats", type=Path, help="打点とキメの JSON")
    pre.add_argument("--keys", type=Path, help="直接描画する予定のコマの JSON")
    pre.add_argument("--fps", type=float, help="姿勢の fps を上書き（記録なしなら 30）")
    pre.add_argument("--bar-limit-mm", type=float, default=0.5, help="衝突の警告値（mm）")
    pre.add_argument("--bar-fail-mm", type=float, default=2.0, help="衝突の失敗値（mm）")
    pre.add_argument("--ground-limit-mm", type=float, default=4.0, help="靴底の接地許容幅（mm）")
    pre.add_argument("--scrub-limit-mm", type=float, default=100.0, help="両足の累積こすれの警告値（mm）")
    pre.add_argument("--strict-keys", action="store_true", help="予定にないリスクコマを不合格にする")
    command("crops", "kit target", "三面図から頭と目を切り出し、レイヤー分解の依頼文を書く")
    command("head", "kit target", "レイヤー分解図を読み、頭の設計書と確認用の絵を作る")
    between = command("inbetween", "take plan target", "少数の原画と関節・鎖・部品の投影から中割りを作る")
    between.add_argument("--drawings", type=Path, help="頼まれたコマの絵（000030.png など）を入れたフォルダー")
    command("drawings", "plan target", "顔の原画から、まぶた・髪・手・文字を分けて中割りを作る")
    command("perform", "plan target", "正面、側面、8方向の設定画を3D姿勢と拍表で動かす")
    score = command("score", "plan target", "揺れの観測点から編集用の譜面を推定するか、係数を再生する")
    score.add_argument("--jobs", type=int, default=1, help="1.0 の 2 秒区間を処理する並列数（1〜8）")
    command("recast", "take ledger motion profile target", "新しい衣装の動きと接写の塗膜を演出台帳に合わせる")
    m = command("measure", "take target", "設定画と重ね、直す位置を出す")
    m.add_argument("--model3d", type=Path, help="紙・色差・横顔の目印を読む model3d 実行ファイル")
    v = command("verify", "take", "設計コードを実行せずに出力または凍結先を検査")
    v.add_argument("--spec", type=Path, help="元の設計書と入力ファイルも照合")
    rep = command("replay", "spec ref target", "新しく組み立てて全ファイルを照合")
    rep.add_argument("--model3d", type=Path, help="check.rebuild で配列と画素も照合する model3d 実行ファイル")
    command("recipe", "spec out", "model3d の external.run 用の工程表を作る")
    command("freeze", "spec ref target", "再生成して一致した設計書と環境を保存")
    scene = command("blender", "take target", "GLB を Blender で開き直し、EEVEE と比較", aliases=["render"])
    scene.add_argument("--executable", "--blender", type=Path, required=True, help="Blender の実行ファイル")
    scene.add_argument("--views", default="front", help="正面に追加するカメラ。カンマ区切り、または all")
    scene.add_argument("--frame", type=int, help="動きの比較コマ（0始まり）。省略時は基本姿勢")
    scene.add_argument("--model3d", type=Path, help="look.toon と look.lit を適用する model3d 実行ファイル")
    scene.add_argument(
        "--look", choices=["npr", "gltf"], default="npr", help="標準は model3d の NPR。素の GLB 確認は gltf"
    )
    scene.add_argument("--viewer-image", type=Path, help="ビューアーで同じ姿勢の正面を保存した透過 PNG")
    return cli


class _AgentParser(argparse.ArgumentParser):
    """Subparsers inherit the class, including argument conversion and required-field errors."""

    def error(self, message):
        raise _AgentArgError(message)

    def _print_message(self, message, file=None):
        # argparse's explicit --help and --version requests bypass the command handler.
        if message:
            print(json.dumps({"ok": True, "command": self.prog, "result": {"text": message.strip()}}))


class _AgentArgError(Exception):
    pass


def _agent_arg_details(root, argv, message):
    active = root
    for token in argv:
        for action in active._actions:
            if isinstance(action, argparse._SubParsersAction) and token in action.choices:
                active = action.choices[token]
                break
    options = [opt for a in active._actions for opt in a.option_strings if opt not in ("--help", "-h")]
    bad = []
    if match := re.search(r"unrecognized arguments:\s*(.+)$", message):
        bad = [t.split("=", 1)[0] for t in match.group(1).split() if t.startswith("-")]
    candidates = list(
        dict.fromkeys(c for t in bad for c in difflib.get_close_matches(t, options, n=3, cutoff=0.45))
    )
    details: dict[str, object] = {"invalid_tokens": bad} if bad else {}
    if candidates:
        details["candidates"] = candidates
        details["fix_hint"] = f"有効な候補: {', '.join(candidates)}"
    return details


def main(argv=None):
    agent = os.environ.get("ORPHEUS_AGENT", "").strip().lower() in {"1", "true", "yes", "on"}
    raw = list(sys.argv[1:] if argv is None else argv)
    cli = parser(_AgentParser) if agent else parser()
    try:
        opts = vars(cli.parse_args(raw))
    except _AgentArgError as err:
        payload = {
            "ok": False,
            "error": {
                "code": "ARGUMENT_ERROR",
                "message": str(err),
                "details": _agent_arg_details(cli, raw, str(err)),
                "retryable": True,
            },
        }
        print(json.dumps(payload, ensure_ascii=False), file=sys.stderr)
        return 2
    return _invoke(opts, agent=agent)


def _invoke(opts, *, agent=False):
    from .api import execute
    from .contract import canonical

    command = opts.pop("command")
    try:
        result = execute(command, **opts)
        ok = result.get("technical_pass", True)
        payload = (
            dict(ok=ok, command=f"daedalus {command}", result=result)
            if agent
            else dict(ok=ok, command=command, **result)
        )
        print(canonical(payload))
        return 0 if ok else 1
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, IndexError, OverflowError) as exc:
        if agent:
            error = dict(
                code="TOOL_ERROR", message=str(exc), details={"command": f"daedalus {command}"}, retryable=False
            )
            print(canonical(dict(ok=False, error=error)), file=sys.stderr)
        else:
            print(canonical(dict(ok=False, command=command, error=str(exc), accepted=False)), file=sys.stderr)
        return 2
