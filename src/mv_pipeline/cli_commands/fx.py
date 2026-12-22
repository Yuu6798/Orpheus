"""mv fx（実験的な演出エンジン。docs/fx.md）の組み立てと処理。"""
import json
from pathlib import Path

from ..io import PipelineError
from . import _caption_placement_args, _encoding, _progress, _render_options, _require_fx


def _fx_parser(commands):
    """実験的な演出エンジン fx（docs/fx.md）。`project` 引数を持たない。draft は出力先をロックする。"""
    fx = commands.add_parser("fx", help="experimental effects engine: camera, layers, local light")
    sub = fx.add_subparsers(dest="fx_command", required=True)
    demo = sub.add_parser("demo", help="write synthetic demo assets and a spec")
    demo.add_argument("dir", type=Path)
    demo.add_argument("--width", type=int, default=960)
    demo.add_argument("--height", type=int, default=540)
    demo.add_argument("--duration", type=float, default=10.0)
    demo.add_argument("--fps", type=int, default=24)
    demo.add_argument("--look", action="store_true", help="add a night look (grade, vignette, grain) to the demo spec")
    draft = sub.add_parser(
        "draft",
        help="カット表と歌詞時刻から音声付きの下書きを作る",
        description=(
            "cuts.json・lyrics.json・audio.wav と静止画または動画から演出付きの試写を 1 回で書き出す。"
            "総コマ数は round(samples*fps/rate)、カット開始は round(start_s*fps)、"
            "歌詞区間は [ceil(start_s*fps), ceil(end_s*fps))、xfade は字幕合成前の背景同士を混合する。"
            "保護枠は出力画面基準の avoid と元画像基準で切り抜き・カメラ移動に追従投影する source_avoid に対応する。"
            "映像は H.264 (yuv420p/bt709/tv)、音声は 48kHz 2ch AAC（先頭 0 秒同期・フェード付加なし）。"
            "書き出し時に全コマ復号・映像/音声尺・全カット境界・全歌詞区間を自動検証して verified 要約を返す。"
        ),
    )
    draft.add_argument("material", type=Path, help="カット表、歌詞、静止画または動画と PCM WAV のあるフォルダー")
    draft.add_argument("out", type=Path, help="素材の外にある出力先")
    draft.add_argument("--font", type=Path, help="書体ファイル（省略時は素材内の fonts/ に 1 つ置く）")
    _caption_placement_args(draft)
    draft.add_argument("--layout", type=Path,
                       help="字幕位置（行別 line_placements は vertical-right/vertical-left も可）、placements、保護枠 avoid/source_avoid の JSON")
    draft.add_argument("--compare-layouts", nargs="+", metavar="LAYOUT",
                       help="--sheet-only と併用: 複数候補（auto/bottom/top/flow/slide または JSON）を全歌詞行で一括比較")
    draft.add_argument("--guides", action="store_true",
                       help="--sheet-only と併用: 全歌詞行を対象に出力画面基準の 0〜1 座標目盛りと avoid 枠を重ねる")
    draft.add_argument("--motion-sheet", action="store_true",
                       help="--sheet-only で各行の開始・中央・最終コマを圧縮前に比較。最大36行、--show-lines で指定可")
    draft.add_argument("--placement-pages", action="store_true",
                       help="--sheet-only と併用: 配置図と、上下・左右の字幕を描いた比較画像を最大6枚作る")
    draft.add_argument("--placement-map", action="store_true",
                       help="--sheet-only と併用: 文字の代わりに上下の横書きと左右の縦書きが占める範囲を重ねる")
    draft.add_argument("--lyric-motion", choices=("flow", "slide"), default="flow",
                       help="全文を表示したまま、読む順に明るくする flow（既定）または上下移動だけの slide")
    draft.add_argument("--sheet-only", action="store_true", help="全行の配置を確認し、動画を作らず layout.jpg を出す")
    draft.add_argument("--show-lines", nargs="+", metavar="ID",
                       help="--sheet-only の画像を指定した行とカットに絞る（配置の検査は全行）")
    draft.add_argument("--encode-preset", choices=("medium", "fast", "faster"), default="medium",
                       help="H.264 の圧縮速度（既定 medium）。画質・容量も変わるため試写して選ぶ")
    draft.add_argument("--crf", type=int, default=17, help="H.264 の画質（既定 17）")
    draft.add_argument("--audio-bitrate", choices=("128k", "192k", "256k", "320k"), default="192k",
                       help="AAC 音声のビットレート（既定 192k。高音質は 320k）")
    draft.add_argument("--cut-sheet", action="store_true",
                       help="--review と併用: カットの先頭・末尾とフェードの抜粋を draft.cuts.jpg に追加（最大36カット）")
    draft.add_argument("--review", action="store_true",
                       help="MP4 からカット一覧と歌詞の開始・中央・最終コマを抜粋し、原音と波形を照合する")
    draft.add_argument("--brief", action="store_true", help="配置や書き出し結果と警告を短いテキストで表示する")
    draft.add_argument("--show-cues", action="store_true",
                       help="--sheet-only の要約にカットの動き・画像名・focus・歌詞本文を表示する")
    draft.add_argument("--place-lines", nargs="+", action="append", metavar="VALUE",
                       help="位置名 歌詞行ID… の順に指定。複数回可。例: --place-lines vertical-right P01 P02")
    draft.add_argument("--force", action="store_true", help="正常に作成できたら同名の出力を置き換える")
    copy = sub.add_parser("draft-copy", help="書き出し記録と照合して、下書きと確認メモを別のフォルダーに複製する")
    copy.add_argument("work", type=Path, help="mv fx draft で作った動画と記録があるフォルダー")
    copy.add_argument("out", type=Path, help="試写用のコピー先（新規または空のフォルダー）")
    copy.add_argument("--note", action="append", default=[], help="コピー側の報告書だけに足す確認メモ。複数回可")
    copy.add_argument("--tool", action="append", default=[], help="追加で使った道具をコピーの報告書に追記。複数回可")
    copy.add_argument("--skipped", action="append", default=[], help="作業者の未実施事項をコピーの報告書に追記。複数回可")
    copy.add_argument("--receipt", action="store_true",
                      help="報告書に複製操作を追記し、コピー先の2点を再照合。パスを省きハッシュと項目数を表示")
    quick = sub.add_parser("quick", help="one image -> a ready-to-render set: shot spec, timeline, hooks and plan.md "
                                         "(close-up, move along a line, impact, pull back, fade). Experimental")
    quick.add_argument("image", type=Path)
    quick.add_argument("out", type=Path)
    quick.add_argument("--focus", help="x,y in 0..1 of the image: the close-up (face, eyes). "
                                       "Options carry over from the last call in OUT; 'none' removes a point")
    quick.add_argument("--focus-radius", type=float, help="radius around the close-up point (a face) as a share of the image's short "
                                                          "side (default 0.075); warns when it stays cut by the frame edge over 0.4 s")
    quick.add_argument("--path", help="x0,y0:x1,y1 in 0..1: a line the camera moves along (an arm, a road), or none")
    quick.add_argument("--impact", help="x,y in 0..1: the climax (flash, shake, sparks, shock ring), or none")
    quick.add_argument("--impact-at", type=float, help="seconds of the climax (default: from the layout)")
    quick.add_argument("--zoom", type=float, help="close-up zoom, 1 = full view (default 2.2; capped at 1.5 output pixels per source pixel)")
    quick.add_argument("--size", help="WxH (default: 1080x1920 for a portrait image, 1920x1080 otherwise)")
    quick.add_argument("--seconds", type=float, help="length in seconds (default 12)")
    quick.add_argument("--fps", type=int, help="frames per second (default 24)")
    quick.add_argument("--preview", action="store_true", help="also write preview.jpg: one sheet of half-size frames")
    quick.add_argument("--render", action="store_true", help="also render the video (fx timeline render with the hooks) and inspect.json")
    quick.add_argument("--force", action="store_true", help="rewrite the set even if its files were edited by hand")
    quick.add_argument("--json", action="store_true", help="print the full summary as JSON (default: a few lines; the run is also "
                                                           "added to OUT/log.md)")
    render = sub.add_parser("render", help="render variants (base, layers, light, both) and a 2x2 grid")
    render.add_argument("spec", type=Path)
    render.add_argument("--variants", help="comma-separated: base,layers,light,both (default: all)")
    render.add_argument("--start", type=float, default=0.0)
    render.add_argument("--duration", type=float)
    render.add_argument("--out", type=Path, help="default: <spec dir>/fx_runs")
    render.add_argument("--scale", type=float, default=1.0)
    render.add_argument("--no-grid", action="store_true")
    render.add_argument("--force", action="store_true", help="render again even if an identical run exists")
    render.add_argument("--no-look", action="store_true", help="ignore spec.look (render without the look stage)")
    render.add_argument("--no-overlays", action="store_true", help="ignore spec.overlays (render without lyrics and cards)")
    _render_options(render)
    sub.add_parser("encoders", help="test which output formats and hardware encoders work on this computer (real small encodes)")
    mix = sub.add_parser("mix", help="mix several audio files into one (volume keys, ducking, EQ, reverb, loudness target; fx-mix/0.1)")
    mix.add_argument("spec", type=Path)
    mix.add_argument("out", type=Path, help=".wav (24 bit) or .flac")
    mix.add_argument("--report", type=Path, help="where to write the record (default: next to the output, .json)")
    stills = sub.add_parser("stills", help="still sheet: rows = times, columns = variants")
    stills.add_argument("spec", type=Path)
    stills.add_argument("--times", type=float, nargs="+", required=True)
    stills.add_argument("--variants")
    stills.add_argument("--out", type=Path)
    stills.add_argument("--scale", type=float, default=1.0)
    stills.add_argument("--no-look", action="store_true", help="ignore spec.look (render without the look stage)")
    stills.add_argument("--no-overlays", action="store_true", help="ignore spec.overlays (render without lyrics and cards)")
    stills.add_argument("--guides", nargs="?", const="grid,lights",
                        help="draw guides on each cell: comma-separated grid,lights,masks (default when given: grid,lights)")
    stills.add_argument("--grid-step", type=float, help="grid spacing in source-normalized units (default: from the visible span)")
    stills.add_argument("--reference", type=Path, help="video whose nearest frames become the first column")
    stills.add_argument("--reference-offset", type=float, default=0.0, help="time in the reference video at shot time 0 (seconds)")
    stills.add_argument("--reference-label", default="reference", help="ASCII label of the reference column")
    guides = sub.add_parser("guides", help="draw a coordinate grid on a source image (to read positions for a spec)")
    guides.add_argument("image", type=Path)
    guides.add_argument("--out", type=Path, required=True, help="image to write; the extension picks the format (.png, or .jpg/.jpeg at quality 90)")
    guides.add_argument("--crop", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), help="region to enlarge (in --units)")
    guides.add_argument("--units", choices=["norm", "px"], default="norm", help="norm: 0..1 of the image (default), px: image pixels")
    guides.add_argument("--step", type=float, help="grid spacing in --units (default: 0.05/0.02/0.01 from the crop, or 100 px)")
    guides.add_argument("--width", type=int, default=1600, help="output width in pixels (default 1600)")
    guides.add_argument("--brief", action="store_true", help="print one line instead of the JSON summary")
    compare = sub.add_parser("compare", help="one video: a reference next to the variants of a finished render run")
    compare.add_argument("run_dir", type=Path)
    compare.add_argument("--reference", type=Path, required=True, help="reference video (same fps as the run)")
    compare.add_argument("--reference-offset", type=float, default=0.0, help="time in the reference video at shot time 0 (seconds)")
    compare.add_argument("--reference-label", default="reference", help="ASCII label of the reference tile")
    compare.add_argument("--out", type=Path, help="default: <run parent>/compare-<run_id>-<key8>.mp4")
    masks = sub.add_parser("masks", help="make masks from a plan (external alpha, polygons, GrabCut, islands, cuts)")
    masks.add_argument("plan", type=Path, help="fx-masks/0.1 plan (JSON)")
    masks.add_argument("--out", type=Path, help="output folder (default: the plan's folder)")
    masks.add_argument("--force", action="store_true", help="overwrite existing mask files whose content differs")
    points = sub.add_parser("points", help="find repeated small objects from a few seed examples (template matching; a table of positions)")
    points.add_argument("plan", type=Path, help="fx-points/0.1 plan (JSON)")
    points.add_argument("--out", type=Path, help="output folder (default: the plan's folder)")
    clips = sub.add_parser("clips", help="prepare clips (normalise to BT.709 and constant fps, stabilise, match colour to a still)")
    clips.add_argument("plan", type=Path, help="fx-clips/0.1 plan (JSON)")
    clips.add_argument("--out", type=Path, help="output folder (default: the plan's folder)")
    clips.add_argument("--only", help="comma-separated clip ids to prepare (default: all)")
    clips.add_argument("--force", action="store_true", help="overwrite existing outputs that are not in the record")
    legacy = sub.add_parser("legacy", help="run an external production renderer and record it as a run")
    legacy.add_argument("--renderer", type=Path, required=True)
    legacy.add_argument("--config", type=Path, required=True)
    legacy.add_argument("--start", type=float, help="seconds (default 0; not with --cuts)")
    legacy.add_argument("--duration", type=float, help="seconds (required unless --cuts is given)")
    legacy.add_argument("--cuts", type=int, nargs="+", metavar="FRAME",
                        help="frame numbers N0 N1 ... Nk: render [N0, N1), [N1, N2), ... as seg_<first>_<end>.mp4 in one run, "
                             "several at once (needs --units frames and --fps); the run folder can be passed to mv deliver join")
    legacy.add_argument("--jobs", type=int, help="with --cuts: how many segments run at once (default: all, up to the CPU count)")
    legacy.add_argument("--python", help="interpreter for the renderer (default: this one)")
    legacy.add_argument("--python-flags", help='arguments for the interpreter before the renderer, e.g. --python-flags="-I -X utf8"')
    legacy.add_argument("--width", type=int)
    legacy.add_argument("--height", type=int)
    legacy.add_argument("--fps", type=float)
    legacy.add_argument("--units", choices=["seconds", "frames"], default="seconds",
                        help="how seg START END is passed: seconds (default) or frame numbers with END excluded (needs --fps)")
    legacy.add_argument("--out", type=Path, help="default: <config dir>/fx_runs")
    legacy.add_argument("--timeout", type=float, help="seconds (default: max(600, 120 x duration))")
    legacy.add_argument("--cwd", type=Path, help="working directory for the renderer (default: its own directory)")
    accept = sub.add_parser("accept", help="append a human decision to acceptance.jsonl")
    accept.add_argument("run_dir", type=Path)
    accept.add_argument("--variant", required=True)
    accept.add_argument("--decision", choices=["accepted", "rejected", "hold"], required=True)
    accept.add_argument("--by", required=True)
    accept.add_argument("--note")
    timeline = sub.add_parser("timeline", help="fx-timeline: several fx shots joined by cut, xfade, black, flash and burn")
    steps = timeline.add_subparsers(dest="timeline_command", required=True)
    demo = steps.add_parser("demo", help="write three demo shot specs and an fx-timeline/0.1 timeline that uses black, xfade and flash")
    demo.add_argument("dir", type=Path)
    demo.add_argument("--width", type=int, default=320)
    demo.add_argument("--height", type=int, default=180)
    demo.add_argument("--duration", type=float, default=6.0)
    demo.add_argument("--fps", type=int, default=24)
    render = steps.add_parser("render", help="render timeline.mp4 and timeline.json (for mv gate check) as a run")
    render.add_argument("timeline", type=Path)
    render.add_argument("--start", type=float, default=0.0)
    render.add_argument("--duration", type=float)
    render.add_argument("--out", type=Path, help="default: <timeline dir>/fx_runs")
    render.add_argument("--scale", type=float, default=1.0)
    render.add_argument("--force", action="store_true", help="render again even if an identical run exists")
    render.add_argument("--quiet", action="store_true", help="do not report progress on stderr")
    render.add_argument("--hooks", type=Path, help="effects hooks (Python: prepare, shot, final). Runs only when given here")
    _render_options(render)
    render.add_argument("--brief", action="store_true", help="print compact JSON with the video, interval, status and all warnings, without progress")
    plan = steps.add_parser("plan", help="print the shots and transitions with their times and nearest beats")
    plan.add_argument("timeline", type=Path)
    camera3d = steps.add_parser("camera3d", help="export the camera of still-image cuts to model3d plan.shots")
    camera3d.add_argument("timeline", type=Path)
    camera3d.add_argument("--out", type=Path, required=True, help="new model3d-shot-plan/0.1 JSON")
    camera3d.add_argument("--focal-px", type=float, help="reference focal length in source pixels (default: longer edge)")
    camera3d.add_argument("--center-px", nargs=2, type=float, metavar=("X", "Y"), help="source vanishing point (default: centre)")
    camera3d.add_argument("--origin-px", nargs=2, type=float, metavar=("X", "Y"), help="floor origin in source pixels (default: 50%%, 90%%)")
    camera3d.add_argument("--height-m", type=float, default=1.0, help="reference camera height in metres (default: 1)")
    camera3d.add_argument("--motion-fps", type=float, help="motion rate (default: timeline fps)")
    camera3d.add_argument("--frame0", type=float, default=1.0, help="first motion frame (default: 1)")
    camera3d.add_argument("--allow", nargs="+", choices=("overlap", "images", "video", "depth"), default=[],
                          help="export what one camera cannot fully carry: xfade/burn as cuts, other stills of the same size, video shots, "
                               "depth parallax dropped (listed under reduced)")
    camera3d.add_argument("--bake-shake", action="store_true", help="write the shake cues into the camera keys")
    new = steps.add_parser("new", help="write an fx-timeline/0.3 from shot specs (for example mv fx quick's shot.json) and their "
                                       "start seconds. Does not render")
    new.add_argument("specs", type=Path, nargs="+", help="shot specs in order; they must sit inside the timeline's folder")
    new.add_argument("--starts", required=True, help="start second of each shot, comma-separated; the first is 0")
    new.add_argument("--duration", type=float, required=True, help="length of the timeline in seconds (the last shot runs to it)")
    new.add_argument("--out", type=Path, required=True, help="timeline.json to write (paths in it are relative to its folder)")
    new.add_argument("--size", help="WxH (default: the first spec's output)")
    new.add_argument("--fps", type=float, help="frames per second (default: the first spec's output)")
    new.add_argument("--crf", type=int, help="H.264 CRF of timeline.mp4 (default 18; a low value such as 10 when lyrics go on later)")
    new.add_argument("--first", help="transition into the first shot: cut (default) or black:SECONDS")
    new.add_argument("--transition", help="transition into the other shots: cut (default), xfade:SECONDS or black:SECONDS")
    new.add_argument("--audio", type=Path, help="audio inside the timeline's folder (default: none; mv deliver join adds it later)")
    new.add_argument("--audio-offset", type=float, help="second in the audio that plays at the timeline's 0 second")
    new.add_argument("--force", action="store_true", help="overwrite a timeline.json that differs (for example one edited by hand)")
    new.add_argument("--json", action="store_true", help="print the full summary as JSON (default: a few lines)")


def _brief_timeline(result):
    """動画の場所は一度だけ示す。検査結果と注意は省かない。"""
    video = Path(result["video"])
    cwd = Path.cwd()
    path = video.relative_to(cwd) if video.is_relative_to(cwd) else video
    summary = {k: result[k] for k in ("technical_pass", "reused", "interval", "size", "warnings")}
    return json.dumps({"video": str(path), **summary}, ensure_ascii=False, separators=(",", ":"))


def fx_command(args):
    """fx サブコマンドを実行して結果の辞書を返す。fx の import はここで遅延させる（既存コマンドは cv2 なしで動く）。"""
    command = args.fx_command
    if command == "accept":
        from ..fx import runs
        return runs.accept(args.run_dir, args.variant, args.decision, args.by, args.note)
    if command == "legacy":
        from ..fx import legacy
        if args.cuts is not None:
            if args.start is not None or args.duration is not None:
                raise PipelineError("--cuts は区間を区切りのフレーム番号で決めるので、--start・--duration と一緒には使えません")
            if args.units != "frames":
                raise PipelineError("--cuts はフレーム番号の区切りです。レンダラがフレーム番号で受け取る形（--units frames）にしてください")
            return legacy.run_segments(args.renderer, args.config, args.cuts, args.fps, args.python, args.width, args.height,
                                       args.out, args.timeout, args.cwd, _progress, args.python_flags, args.jobs)
        if args.jobs is not None:
            raise PipelineError("--jobs は --cuts（区間を並べて描く）のときだけ使えます")
        if args.duration is None:
            raise PipelineError("--duration が要ります（区間を並べて描くなら --cuts）")
        return legacy.run_legacy(args.renderer, args.config, 0.0 if args.start is None else args.start, args.duration,
                                 args.python, args.width, args.height, args.fps, args.out, args.timeout, args.cwd, _progress,
                                 args.units, args.python_flags)
    if command == "timeline":
        from ..fx import sequence
        if args.timeline_command == "plan":                 # 描かないので cv2 は要らない
            return sequence.plan_text(args.timeline)
        if args.timeline_command == "new":                  # timeline.json を書くだけ（cv2 は要らない）
            from ..fx import sequence_new
            summary = sequence_new.create(args.specs, args.out, args.starts, args.duration, force=args.force, size=args.size,
                                          fps=args.fps, crf=args.crf, first=args.first, transition=args.transition,
                                          audio=args.audio, audio_offset=args.audio_offset)
            return summary if args.json else sequence_new.summary_text(summary)
        _require_fx()
        if args.timeline_command == "camera3d":
            from ..fx import sequence_camera3d
            return sequence_camera3d.create(args.timeline, args.out, focal_px=args.focal_px, center_px=args.center_px,
                                             origin_px=args.origin_px, height_m=args.height_m,
                                             motion_fps=args.motion_fps, frame0=args.frame0, allow=args.allow, bake_shake=args.bake_shake)
        if args.timeline_command == "demo":
            return sequence.demo(args.dir, args.width, args.height, args.duration, args.fps)
        if args.hooks and not (args.quiet or args.brief):
            from .. import hook_notice
            from ..fx import hooks
            hook_notice.announce(args.hooks, hooks.NAMES)
        result = sequence.render_run(args.timeline, args.out, args.start, args.duration, args.scale, args.force,
                                     None if args.brief else _progress, args.quiet or args.brief, args.hooks,
                                     jobs=args.jobs, reuse_shots=args.reuse_shots, encoding=_encoding(args))
        return _brief_timeline(result) if args.brief else result
    if command == "encoders":
        from .. import encode_formats
        return encode_formats.survey()
    if command == "mix":
        from ..fx import mixdown
        return mixdown.run(args.spec, args.out, args.report)
    if command == "draft-copy":
        from ..fx.draft_copy import copy_draft
        return copy_draft(args.work, args.out, notes=args.note, tools=args.tool, skipped=args.skipped,
                          receipt=args.receipt)
    _require_fx()
    if command == "draft":
        from ..fx import draft
        result = draft.render(
            args.material, args.out, font=args.font, layout=args.layout, crf=args.crf,
            audio_bitrate=args.audio_bitrate, sheet_only=args.sheet_only, force=args.force,
            motion=args.lyric_motion, compare_layouts=args.compare_layouts, guides=args.guides, review=args.review,
            place_lines=args.place_lines, show_lines=args.show_lines, encode_preset=args.encode_preset,
            placement_map=args.placement_map, placement_pages=args.placement_pages, show_cues=args.show_cues,
            motion_sheet=args.motion_sheet, cut_sheet=args.cut_sheet,
            auto_place=args.auto_place, min_contrast=args.min_contrast, caption_rescue=args.caption_rescue,
            panel_section=args.panel_section, panel_gap_s=args.panel_gap_s,
        )
        if args.brief or args.show_cues:
            from ..fx import draft_summary
            brief = draft_summary.preview(result) if args.sheet_only else draft_summary.delivery(result)
            if args.auto_place:
                choice = result["auto_placement"]
                brief += (f"\n字幕の初期配置 {choice['selected']} 行・手動 {choice['manual']} 行・要確認 {choice['review']} 行"
                          f"（{choice['layout']} / {choice['report']}）")
                if grouping := choice.get("panel_grouping"):
                    brief += f"\n暗帯を {grouping['groups']} 区間で統一し、{grouping['added']} 行に追加"
                    if grouping["unlabelled"]:
                        brief += f"（楽節名なし {grouping['unlabelled']} 行は対象外）"
                if choice["review_ids"]:
                    brief += "\n要確認の行 " + " ".join(choice["review_ids"])
                    if choice["review"] > len(choice["review_ids"]):
                        brief += " …（続きは placement.json）"
            return brief
        if args.sheet_only:
            return result
        check = result["verification"]
        vid, aud = check["video"], check["audio"]
        avoid_overlaps = sum(
            1 for row in result["lyrics"] for loc in row["cuts"].values() if loc["overlaps_avoid"]
        )
        summary = {
            **{key: result[key] for key in (
                "video", "sheet", "report", "evidence", "frames", "fps", "size",
                "crf", "encode_preset", "audio_bitrate", "technical_pass", "human_review",
                "repositioned_lines", "warnings",
            )},
            "review_point_count": len(result["review_points"]),
            **({"auto_placement": result["auto_placement"]} if args.auto_place else {}),
            "verified": {
                "decode_ok": check["decode_ok"],
                "video": f"{vid['codec']}/{vid['pix_fmt']}/{vid['matrix']}/{vid['range']}",
                "audio": f"{aud['codec']}/{aud['sample_rate']}Hz/{aud['channels']}ch/{result['audio_bitrate']}",
                "audio_origin_s": 0.0,
                "audio_fades_added": False,
                "audio_source_s": round(result["audio_source_samples"] / result["audio_source_rate"], 6),
                "audio_decoded_s": aud["decoded_s"],
                "cuts": len(result["cuts"]),
                "cut_boundaries": max(0, len(result["cuts"]) - 1),
                "lines_drawn": len(result["lyrics"]),
                "avoid_overlaps": avoid_overlaps,
                "frame_rounding": {
                    "total_frames": "round(samples*fps/rate)",
                    "cut_start": "round(start_s*fps)",
                    "lyric_span": "[ceil(start_s*fps), ceil(end_s*fps))",
                },
            },
        }
        if args.review:
            review = result["review"]
            summary["review"] = {
                "lyrics_sheet": str(Path(result["video"]).with_name(review["lyrics_sheet"])),
                "source": review["source"], "sampled_overview_frames": len(result["sample_frames"]),
                "sampled_lyrics": len(review["lyric_samples"]), "unsampled_lines": len(review["unsampled_lines"]),
                "min_ink_height_px": review["min_ink_height_px"], "audio": review["audio"],
            }
            if args.cut_sheet:
                summary["review"].update(
                    cut_sheet=str(Path(result["video"]).with_name(review["cut_sheet"])),
                    sampled_cut_frames=len(review["cut_samples"]), unsampled_cuts=review["unsampled_cuts"],
                )
        return summary
    from ..fx import demo, runs
    if command == "demo":
        return demo.create(args.dir, args.width, args.height, args.duration, args.fps, look=args.look)
    if command == "quick":
        from ..fx import quick, quick_layout
        given = [f"--{name.replace('_', '-')} {value}" for name, value in
                 (("focus", args.focus), ("focus_radius", args.focus_radius), ("path", args.path), ("impact", args.impact),
                  ("impact_at", args.impact_at), ("zoom", args.zoom), ("size", args.size), ("seconds", args.seconds),
                  ("fps", args.fps)) if value is not None]
        given += [f"--{name}" for name in ("preview", "render", "force") if getattr(args, name)]
        summary = quick.run(args.image, args.out, quick_layout.parse_point(args.focus, "--focus"), quick_layout.parse_path(args.path),
                            quick_layout.parse_point(args.impact, "--impact"), quick_layout.parse_size(args.size), args.seconds, args.fps,
                            args.zoom, args.impact_at, args.preview, args.render, args.force, _progress,
                            image_text=str(args.image), out_text=str(args.out), focus_radius=args.focus_radius,
                            argv_text=" ".join(given))
        return summary if args.json else quick.summary_text(summary)
    if command == "render":
        return runs.render_run(args.spec, args.variants, args.start, args.duration, args.out, args.scale,
                               not args.no_grid, args.force, _progress, no_look=args.no_look, no_overlays=args.no_overlays,
                               encoding=_encoding(args), jobs=args.jobs, reuse_shots=args.reuse_shots)
    if command == "stills":
        return runs.stills(args.spec, args.times, args.variants, args.out, args.scale, no_look=args.no_look, guides=args.guides,
                           grid_step=args.grid_step, reference=args.reference, reference_offset=args.reference_offset,
                           reference_label=args.reference_label, no_overlays=args.no_overlays)
    if command == "guides":
        from ..fx import guides
        result = guides.write_image_grid(args.image, args.out, args.crop, args.units, args.step, args.width)
        if args.brief:
            return (f"{result['path']}（{result['size'][0]}x{result['size'][1]}・目盛り {result['step']:g}"
                    f"{'（元画像の正規化座標 0..1）' if result['units'] == 'norm' else ' 画素'}）")
        return result
    if command == "compare":
        return runs.compare_run(args.run_dir, args.reference, args.reference_offset, args.reference_label, args.out, _progress)
    if command == "masks":
        from ..fx import masks
        return masks.make_masks(args.plan, args.out, args.force)
    if command == "points":
        from ..fx import points
        return points.find_points(args.plan, args.out)
    if command == "clips":
        from ..fx import clipprep
        only = [value.strip() for value in args.only.split(",") if value.strip()] if args.only else None
        return clipprep.make_clips(args.plan, args.out, args.force, only, _progress)
    raise PipelineError(f"Unsupported fx command: {command}")
