"""Parser and dispatch for local story development. Keep optional libraries lazy."""

from pathlib import Path

from ..validate import require
from . import _caption_placement_args


def _story_parser(commands, *, expand=True):
    parser = commands.add_parser("story", help="世界観・制作資産と音楽に合わせた絵コンテ")
    if not expand:
        return
    actions = parser.add_subparsers(dest="story_action", required=True)

    def add(name, description, *inputs, revision=False, note=False):
        p = actions.add_parser(name, help=description, description=description)
        for key in inputs:
            p.add_argument(key, type=Path)
        if revision:
            p.add_argument("--revision", type=int, help="世界設定の採用版（省略時は最新）")
        if note:
            p.add_argument("--note", required=True, help="変更・判断の理由と出典")
        return p

    proposal = add("propose", "原典・時代・人物・制作資産の変更を台帳に提案する", "ledger", "world", note=True)
    proposal.add_argument("--measure-clips", action="store_true",
                          help="動画クリップを全編復号し、カットに使える fps・コマ数・寸法を台帳に記録する")
    proposal.add_argument("--branch", default="main", help="提案先の分岐（形式 2 の台帳。既定 main）")
    proposal.add_argument("--ledger-format", type=int, choices=(1, 2),
                          help="台帳を新しく作るときの形式（既定 1。2 は差分・控え点・分岐）")
    review = add("review", "世界設定の提案を採用または棄却する", "ledger", note=True)
    review.add_argument("proposal", type=int)
    review.add_argument("decision", choices=("accept", "reject"))
    add("migrate", "台帳を差分・控え点の形式 2 で新しいフォルダーへ書き直す（元は変えない）", "ledger", "out")
    add("verify", "台帳の履歴の鎖・世界設定の指紋・控え点・保管素材を全件確かめる", "ledger")
    branch = add("branch", "形式 2 の台帳の採用版から分岐を作る。名前を省くと一覧", "ledger")
    branch.add_argument("name", nargs="?")
    branch.add_argument("--revision", type=int, help="分岐元の採用版（省略時は main の最新）")
    branch.add_argument("--note", help="分岐の理由（作るときは必須）")
    merge = add("merge", "分岐か古い提案の変更を最新の版へ 3 方向で合わせ、新しい提案にする", "ledger", note=True)
    source = merge.add_mutually_exclusive_group(required=True)
    source.add_argument("--branch", help="取り込む分岐")
    source.add_argument("--proposal", type=int, help="採用版が進んだ後の未決の提案")
    merge.add_argument("--into", default="main", help="合わせる先の分岐（既定 main）")
    merge.add_argument("--choices", type=Path, help="衝突した欄ごとに ours / theirs / value を書いた JSON")
    merge.add_argument("--out", type=Path, help="衝突の一覧と選択欄を書く新しい JSON")
    add("history", "世界の版・提案・棄却・復元・作品での使用履歴を一覧する", "ledger")
    diff = add("diff", "世界設定と素材の変更を比較する", "ledger")
    diff.add_argument("--base", type=int, help="比較元の採用版（0 は空）")
    group = diff.add_mutually_exclusive_group(required=True)
    group.add_argument("--proposal", type=int)
    group.add_argument("--revision", type=int)
    restore = add("restore", "過去の世界設定と制作資産を新しい版として復元する", "ledger", note=True)
    restore.add_argument("revision", type=int)
    restore.add_argument("--branch", default="main", help="復元先の分岐（形式 2 の台帳。既定 main）")
    add("export", "世界設定を JSON と素材に書き出す", "ledger", "out", revision=True)
    analyze = add("analyze", "PCM WAV の拍・音量・立ち上がりを解析し再利用可能な記録を作る", "audio", "out")
    analyze.add_argument("--fps", type=int, default=30)
    analyze.add_argument("--grid", type=Path, help="同一音源の mv audio grid 記録")
    analyze.add_argument("--bpm-min", type=float, default=60)
    analyze.add_argument("--bpm-max", type=float, default=180)
    analyze.add_argument("--structure", action="store_true", help="和声・音色・楽曲の転換と反復の候補を併記する")
    analyze.add_argument("--passages", action="store_true", help="構造解析付きで16拍ごとの類似候補を要約にも出す")
    harmony = add(
        "harmony", "解析記録に 7 度・転回形・転調・区間名の候補を別ファイルで添える（推定）", "audio", "analysis", "out"
    )
    harmony.add_argument("--lyrics", type=Path, help="時刻付き歌詞 JSON。歌の有無と section の名前を使う")
    harmony.add_argument("--labels", type=Path, help="人が決めた区間名の JSON。推定と歌詞の section より優先する")
    plan = add(
        "plan",
        "楽曲解析と演出意図から絵コンテ・自動カット割り・カメラとFX候補を作る",
        "ledger",
        "brief",
        "analysis",
        "out",
        revision=True,
    )
    prepare = add(
        "prepare", "音源と台本から絵コンテ・素材・字幕配置見本をまとめて作り、要点を返す",
        "ledger", "brief", "audio", "out", revision=True,
    )
    source = prepare.add_mutually_exclusive_group()
    source.add_argument("--grid", type=Path, help="既存の mv audio grid 記録を使って解析する")
    source.add_argument("--analysis", type=Path, help="同じ WAV の story analyze 記録を再利用する")
    prepare.add_argument("--fps", type=int, help="新規解析時の fps（既定30）")
    prepare.add_argument("--place-lines", nargs="+", action="append", metavar="VALUE",
                         help="位置名 歌詞行ID…（反復可）。配置を layout.json に保存")
    modes = ("intent", "continuity", "both")
    for cmd in (plan, prepare):
        cmd.add_argument("--keep", type=Path, help="同一案件・音源・台帳版の採用ショットを保持する")
        cmd.add_argument("--refine", choices=modes, help="演出文・連続静止・両方の見直しを別版で提案")
    refine = add("refine", "絵コンテの歌詞と演出の対応、同じ絵の連続静止を見直す", "ledger", "board", "out")
    refine.add_argument("--only", choices=modes, default="both", help="演出文、連続、両方を選択")
    refine.add_argument("--start", type=int, default=0, help="変更対象の開始コマ")
    refine.add_argument("--end", type=int, help="変更対象の終了コマ（含まない）")
    for cmd in (plan, prepare, refine):
        cmd.add_argument("--hints", type=Path, help="演出提案に使う画像ラベルと引用の歌詞行の補足 JSON")
    compare = add(
        "compare",
        "同じ原音と指定で標準・余韻・律動の3案を作り、検査と比較を行う",
        "ledger",
        "brief",
        "analysis",
        "out",
        revision=True,
    )
    compare.add_argument("--keep", type=Path, help="採用ショットを3案すべてで保持する")
    replan = add(
        "replan",
        "既存の指示・採用・手動修正・範囲外のカットを保持して部分再計画する",
        "ledger",
        "board",
        "brief",
        "out",
        note=True,
    )
    replan.add_argument("--start", type=int, required=True, help="再計画の開始コマ")
    replan.add_argument("--end", type=int, required=True, help="再計画の終了コマ（含まない）")
    for action in (plan, prepare, replan):
        action.add_argument("--profile", choices=("balanced", "linger", "pulse"), help="構造解析を使う演出案")
    for action in (plan, prepare, compare, replan):
        action.add_argument("--timing", type=Path, help="保存済みの外部時刻記録。接続は行わない")
        action.add_argument("--gain", type=float, help="外部の候補に与える加点（既定 0.23、範囲 0〜0.46）")
    add(
        "revise",
        "指定ショットの素材・テイク・カメラ・採用状態を別の版に反映する",
        "ledger",
        "board",
        "edits",
        "out",
        note=True,
    )
    check = add("check", "絵コンテと演出意図、時代・人物・素材・静止・原音の整合性を検査する", "ledger", "board")
    check.add_argument("--out", type=Path, help="新規の詳細 JSON ファイル")
    check.add_argument("--strict", action="store_true", help="未確認や仮割りも終了コード1にする")
    detail = check.add_mutually_exclusive_group()
    detail.add_argument("--brief", action="store_true", help="全体を検査し、集計だけを表示する")
    detail.add_argument(
        "--window",
        type=int,
        nargs=2,
        metavar=("START", "END"),
        help="全体を検査し、指定したコマの範囲に重なるカットと問題だけを表示する",
    )
    kanji = add("kanji", "歌詞のかな・同音語・表記揺れを調べ、原文を残して漢字候補を提案する", "input", "out")
    kanji.add_argument("--dictionary", type=Path, help="作品の読みと表記、保護語の JSON")
    kanji.add_argument("--protect", action="append", default=[], help="変えない表記（反復可）")
    kanji.add_argument("--reference", type=Path, help="別原稿を行 ID またはテキストの行順で照合")
    kanji.add_argument(
        "--font", type=Path, action="append", default=[], help="元の歌詞と候補の字形を調べる書体（反復可）"
    )
    kanji.add_argument(
        "--extended", action="store_true", help="日本語辞書で活用と読みの候補を追加（japanese extra）"
    )
    kanji.add_argument(
        "--user-dictionary",
        type=Path,
        action="append",
        default=[],
        help="自分の辞書（反復可）。IPADIC 形式の 13 列 CSV、表記,品詞,よみ の CSV、よみ<TAB>表記[<TAB>品詞] の TSV",
    )
    kanji.add_argument(
        "--max-span", type=int, help="1 語として探す文字数（12〜60。省略時は 12 か、自分の辞書の最長のよみ）"
    )
    kanji.add_argument("--record-versions", action="store_true", help="使った辞書の版を記録に残す")
    apply_kanji = add(
        "apply-kanji",
        "確認した歌詞の表記だけを原本照合後に新しいファイルへ出力する",
        "input",
        "report",
        "choices",
        "out",
    )
    apply_kanji.add_argument(
        "--sync-quotes", action="store_true", help="引用元が一意な演出文も合わせて更新。競合時は保存を中止"
    )
    compile_cmd = add("compile", "検査済み絵コンテを fx timeline・歌詞下書き・振付ジョブに変換する",
                      "ledger", "board", "audio", "out")
    compile_cmd.add_argument("--font", type=Path, help="時刻付き歌詞を含めた fx draft 用素材も作る")
    compile_cmd.add_argument("--grid", type=Path, help="同じ音源の mv audio grid")
    compile_cmd.add_argument("--hits", type=Path, help="同じ音源の mv audio hits")
    compile_cmd.add_argument("--dance", action="store_true", help="Terpsichore の振付生成ジョブも作る")
    compile_cmd.add_argument("--dance-target", type=Path, help="実リグの bind・profile・校正カメラのローカル設定。--dance を兼ねる")
    compile_cmd.add_argument("--dance-tempo", choices=("constant", "measured"), default="constant",
                             help="振付の拍。constant は一定 BPM（既定。拍が半コマを超えてずれると止める）、"
                                  "measured は測った拍の秒をそのまま渡す")
    compile_cmd.add_argument("--provisional", action="store_true", help="未確認や仮割りを含む試写を明示的に許可する")
    compile_cmd.add_argument("--xfade-frames", type=int, default=0, help="固定区間を除くつなぎの重なり（既定 0）")
    compile_cmd.add_argument("--accent-pulse", type=float, help="accent の拍に加える FX の寄り（0超〜0.2。hits 指定時は強打の近傍だけ）")
    compile_cmd.add_argument("--fx-version", default="0.3", metavar="VERSION",
                             help="書き出す fx-shot の版（既定 0.3。auto はショットごとに書ける最も古い版）")
    compile_cmd.add_argument("--crf", type=int, default=18, help="timeline と各ショットの既定の crf（0〜51。既定 18）")
    compile_cmd.add_argument("--render-seed", type=int, default=0, help="描画用の基準シード。構成と配役には影響しない")
    for cmd in (prepare, compile_cmd):
        _caption_placement_args(cmd)
    draft = add(
        "draft",
        "検査済み絵コンテを mv fx draft 用の素材・カット表・歌詞表に変換する",
        "ledger",
        "board",
        "audio",
        "out",
    )
    for cmd in (draft, prepare):
        cmd.add_argument("--provisional", action="store_true", help="未確認や仮割りを含む試写を明示的に許可する")
        cmd.add_argument("--font", type=Path, required=True)
        cmd.add_argument(
            "--freeze-frame",
            action="append",
            default=[],
            metavar="STILL_ID",
            help="指定した静止範囲で字幕も固定。端の重なりは試写の表示時刻を調整（反復可）",
        )
    evidence = add(
        "evidence", "既存の映像に対して指定静止区間の画面差と時刻を測る", "ledger", "board", "video", "out"
    )
    evidence.add_argument(
        "--scope",
        choices=("reference", "render"),
        required=True,
        help="別作品・既存版の参照か、この計画から描画した動画か",
    )
    add("record", "絵コンテの採用版と素材・テイクの使用履歴を台帳に追記する", "ledger", "board", note=True)


def _story_standalone_action(action, a, load):
    if action in ("kanji", "apply-kanji"):
        from ..story import kanji
        if action == "apply-kanji":
            return kanji.apply(a.input, a.report, a.choices, a.out, sync_quotes=a.sync_quotes)
        return kanji.review(
            a.input, a.out, dictionary=a.dictionary, reference=a.reference, fonts=a.font,
            extended=a.extended, protect=a.protect, user=a.user_dictionary,
            max_span=a.max_span, record_versions=a.record_versions,
        )
    if action == "analyze":
        from ..story.music import analyze
        result = analyze(a.audio, a.out, a.fps, a.grid, a.bpm_min, a.bpm_max, structure=a.structure or a.passages)
        if a.passages:
            from ..story.structure import similar_passages
            result["passage_candidates"] = similar_passages(load(a.out))
        return result
    from ..story import harmony
    return harmony.analyze(a.audio, a.analysis, a.out, lyrics=a.lyrics, labels=a.labels)


def _story_world_action(action, a, world, root):
    if action == "review":
        return world.decide(root, a.proposal, a.decision, a.note)
    if action == "restore":
        return world.restore(root, a.revision, a.note, branch=a.branch)
    if action == "export":
        return world.export_world(root, a.revision, a.out)
    if action in ("migrate", "verify"):
        from ..story import compact
        if action == "migrate":
            return compact.migrate(root, a.out)
        result = compact.verify(root)
        a.failed = int(not result["ok"])
        return result
    if action == "branch" and a.name is not None:
        from ..runner import project_lock
        require(a.note, "分岐の理由を --note で指定してください")
        with project_lock(root):
            return world.Ledger(root).branch(a.name, a.revision, a.note)
    if action == "merge":
        from ..story.merge import merge
        result = merge(root, a.note, branch=a.branch, proposal=a.proposal, into=a.into, choices=a.choices, out=a.out)
        a.failed = int(result["event"] is None)
        return result
    ledger = world.Ledger(root)
    if action == "branch":
        return {"branches": {name: ledger.pin(rev) if rev else None for name, rev in ledger.branches.items()}}
    if action == "history":
        return {
            "head": ledger.pin() if ledger.head else None,
            "pending": list(ledger.pending),
            **({"branches": ledger.branches} if len(ledger.branches) > 1 else {}),
            "events": list(ledger.log()),
        }
    if a.proposal is not None:
        row = ledger.proposal(a.proposal)
        target, base = row["world"], row["base"]
    else:
        target, base = ledger.world(a.revision), a.revision - 1
    if a.base is not None:
        base = a.base
    return {"base": base, "changes": world.changes(ledger.world(base) if base else {}, target)}


def _story_board_action(action, a, ledger, load, write_new):
    from ..story import boards
    advice = None
    if action in ("plan", "prepare", "compare", "replan"):
        require(a.gain is None or a.timing, "--gain には --timing が必要です")
        if a.timing:
            from ..story.timing import Advice
            advice = Advice(load(a.timing), 0.23 if a.gain is None else a.gain)
    if action == "compare":
        from ..story.compare import compare
        result = compare(ledger, load(a.brief), load(a.analysis), a.out, a.revision, a.keep, advice=advice)
        a.failed = int(not result["unique_valid"])
        return result
    if action == "prepare":
        from . import _require_fx
        _require_fx()
        from ..story.prepare import prepare
        return prepare(ledger, a, advice)
    if action == "plan":
        result = boards.plan(
            ledger, load(a.brief), load(a.analysis), a.out, a.revision, a.keep,
            advice=advice, profile=a.profile, refine=a.refine, hints=load(a.hints) if a.hints else None,
        )
        a.failed = int(bool(result["errors"]))
        return result
    board = boards.read_board(a.board)
    return _story_existing_board_action(action, a, ledger, boards, board, advice, load, write_new)


def _story_existing_board_action(action, a, ledger, boards, board, advice, load, write_new):
    if action == "refine":
        from ..story.refine import refine
        return refine(ledger, board, a.out, only=a.only, start=a.start, end=a.end, hints=load(a.hints) if a.hints else None)
    if action == "replan":
        from ..story.replan import replan
        return replan(ledger, board, load(a.brief), a.out, a.start, a.end, a.note, profile=a.profile, advice=advice)
    if action == "check":
        report = boards.check(ledger, board)
        view = {}
        if a.window is not None:
            from ..story.changes import excerpt
            view = excerpt(board, report, *a.window)
        if a.out:
            write_new(a.out, report)
            view["report"] = str(a.out)
        a.failed = int(bool(report["errors"] or (a.strict and not report["ready"])))
        return {**boards.summary(report), **view} if view or a.brief else report
    if action == "revise":
        result = boards.revise(ledger, board, load(a.edits), a.out, a.note)
        a.failed = int(bool(result["errors"] or result["deferred"]))
        return result
    if action == "record":
        return boards.record(ledger, board, a.note)
    if action == "compile":
        from ..story.compiler import compile_board
        return compile_board(ledger, board, a.audio, a.out, font=a.font, provisional=a.provisional, grid_path=a.grid,
                             hits_path=a.hits, dance=a.dance, dance_target=a.dance_target, dance_tempo=a.dance_tempo, render_seed=a.render_seed,
                             xfade_frames=a.xfade_frames, fx_version=a.fx_version, crf=a.crf,
                             auto_place=a.auto_place, min_contrast=a.min_contrast, accent_pulse=a.accent_pulse,
                             caption_rescue=a.caption_rescue, panel_section=a.panel_section, panel_gap_s=a.panel_gap_s)
    if action == "draft":
        from ..story.delivery import draft
        return draft(ledger, board, a.audio, a.out, a.font, a.provisional, freeze_frame=a.freeze_frame)
    if action == "evidence":
        from ..story.evidence import measure
        return measure(ledger, board, a.video, a.out, a.scope)
    raise ValueError(action)


def story_command(a):
    from ..story import world
    from ..story.common import load, write_new

    action = a.story_action
    if action in ("kanji", "apply-kanji", "analyze", "harmony"):
        return _story_standalone_action(action, a, load)
    root = a.ledger
    if action == "propose":
        return world.propose(root, a.world, a.note, measure_clips=a.measure_clips, branch=a.branch,
                             ledger_format=a.ledger_format)
    require(world.exists(root), f"台帳がありません: {root}")
    if action in ("review", "restore", "export", "migrate", "verify", "branch", "merge", "history", "diff"):
        return _story_world_action(action, a, world, root)
    return _story_board_action(action, a, world.Ledger(root), load, write_new)
