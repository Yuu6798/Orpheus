"""mv inspect（生成動画の検品。docs/inspect.md）の組み立てと処理。"""
from pathlib import Path

from . import _progress, _require_fx


def _inspect_parser(commands):
    """生成動画の検品（docs/inspect.md）。`project` 引数を持たず、project_lock も通らない。合否は出さない。"""
    inspect = commands.add_parser("inspect", help="inspect generated video: locate, classify and link anomalies to fixes (no pass/fail)")
    sub = inspect.add_subparsers(dest="inspect_command", required=True)
    cuts = sub.add_parser("cuts", help="find hard cut candidates and middle frames, dimensions and color tags in a constant-rate video")
    cuts.add_argument("video", type=Path)
    cuts.add_argument("--out", type=Path, help="write JSON for sheet --cuts and inspect init --cuts (default: stdout)")
    cuts.add_argument("--method", choices=["difference", "context"], default="difference",
                      help="difference: neighbouring frames only (default). context: compare with the frames around, find crossfades and dips to "
                           "black, and skip flashes and pans (measured on synthetic clips; check the list by eye)")
    cuts.add_argument("--threshold", type=float, help="difference: mean absolute RGB change in (0,1] (default 0.16)")
    cuts.add_argument("--max-fade", type=float, help="context: longest crossfade in seconds (default 2)")
    cuts.add_argument("--variable-rate", action="store_true",
                      help="accept a video with uneven frame times and write each frame's own time (fps becomes the average)")
    cuts.add_argument("--truth", type=Path, help="known boundaries (inspect-cuts-truth/0.1): also count found, missed and extra candidates")
    cuts.add_argument("--tolerance", type=int, default=0, help="frames allowed on both sides of a known boundary (default 0)")
    cuts.add_argument("--min-frames", type=int, default=1, help="minimum frames on each side of a cut (default 1)")
    init = sub.add_parser("init", help="write inspect.json (inspect/0.1) for one video: intended cuts, design sheets and the "
                                       "cut-out. Reads the video only; run check next")
    init.add_argument("video", type=Path, help="video (or still image) to inspect")
    init.add_argument("--out", type=Path, required=True, help="folder for inspect.json (its paths are relative to this folder)")
    init.add_argument("--cuts", help="intended cuts in seconds, comma-separated (e.g. 2.5,6.1), or an inspect cuts .json")
    init.add_argument("--cut-frames", help="intended cuts as the first frame of each new shot (0-based), comma-separated")
    init.add_argument("--timeline", type=Path, help="fx run timeline.json: import cut/flash cues and explicitly declared still intervals")
    init.add_argument("--frames", help="START,END: inspect frames [START, END) only (cuts stay seconds from the head)")
    init.add_argument("--id", help="clip id (letters, digits, _ . -; default: the file name)")
    init.add_argument("--reference", action="append", default=[],
                      help="design sheet image, optionally PATH@VIEW (e.g. sheets/front.png@front); repeatable")
    init.add_argument("--key", help="green-screen cut-out: R,G,B or green / blue")
    init.add_argument("--box", help="fixed cut-out box x0,y0,x1,y1 in 0..1")
    init.add_argument("--masks", type=Path, help="person masks you already have: a folder of numbered images or a mask video (white = person)")
    init.add_argument("--estimate", choices=["motion", "grabcut"],
                      help="estimate the person without a green screen: motion (the person must move past the background) or grabcut (needs --box)")
    init.add_argument("--checks", help="comma-separated subset of continuity,motion,shape,costume (default: all)")
    init.add_argument("--force", action="store_true", help="overwrite an inspect.json that differs (for example one edited by hand)")
    init.add_argument("--brief", action="store_true", help="print a few lines instead of the JSON summary")
    check = sub.add_parser("check", help="measure every frame and write the report, stills and fix plan")
    check.add_argument("config", type=Path, help="inspect.json (inspect/0.1)")
    check.add_argument("--out", type=Path, help="default: <config dir>/inspect_report")
    check.add_argument("--previous-report", type=Path, help="compare events with an earlier inspect_report.json (same clip IDs, fps and inspected ranges)")
    check.add_argument("--vlm", type=Path, help="VLM adapter config (tool, version, argv, sends_data). Runs only when given here")
    check.add_argument("--brief", action="store_true", help="print one or two lines instead of the JSON summary")
    check.add_argument("--segmenter", type=Path, help='person cut-out adapter config for clips whose foreground is "program". Runs only when given here')
    check.add_argument("--allow-send", action="store_true",
                       help="allow a VLM or cut-out adapter with sends_data: true to send frames and sheets")
    check.add_argument("--vlm-packet", action="store_true", help="write the VLM request packet only (nothing is sent)")
    check.add_argument("--vlm-response", type=Path, help="import a VLM response written for this run's request packet")
    check.add_argument("--vlm-legacy-response", action="store_true",
                       help="accept a VLM response without request_sha256 (old format; not bound to this request). Recorded in the report")
    check.add_argument("--quiet", action="store_true", help="do not report progress on stderr")
    repair = sub.add_parser("repair", help="turn fix_plan.json into a repaired copy: shows what it would do, and writes only with --apply "
                                           "(never overwrites the source)")
    repair.add_argument("plan", type=Path, help="fix_plan.json, or the report folder that holds it")
    repair.add_argument("--out", type=Path, help="new or empty folder (default: inspect_repair beside the report folder)")
    repair.add_argument("--apply", action="store_true", help="write the repaired video or dance spec copy (without it, only the plan is shown)")
    repair.add_argument("--set", action="append", default=[], metavar="R01=METHOD",
                        help="choose the fix for a segment: hold, blend, flow, decimate, trim, program or none; repeatable")
    repair.add_argument("--with", dest="files", action="append", default=[], metavar="R01=PATH",
                        help="frames you already repaired: a folder of numbered images or a video covering the segment; repeatable")
    repair.add_argument("--only", help="comma-separated segment ids to handle (default: all)")
    repair.add_argument("--program", type=Path, help="config of an external interpolation or generation program (tool, version, argv, sends_data)")
    repair.add_argument("--allow-send", action="store_true", help="allow a program with sends_data: true to send frames and sheets")
    repair.add_argument("--render", action="store_true", help="dance: also render just the parts that show the repaired frames")
    repair.add_argument("--crf", type=int, default=14, help="x264 quality of the repaired video (default 14)")
    repair.add_argument("--brief", action="store_true", help="print a few lines instead of the JSON summary")
    demo = sub.add_parser("demo", help="write a synthetic clip with known anomalies, a design sheet and inspect.json")
    demo.add_argument("dir", type=Path)
    demo.add_argument("--cuts", action="store_true", help="write a cut-detection clip with known boundaries (cuts_truth.json) instead")
    demo.add_argument("--seed", type=int, default=0, help="with --cuts: which synthetic edit to draw (default 0)")
    demo.add_argument("--width", type=int, default=216)
    demo.add_argument("--height", type=int, default=384)
    demo.add_argument("--fps", type=int, default=24)
    demo.add_argument("--duration", type=float, default=4.0)
    recall = sub.add_parser("recall", help="count how many time-stamped flaws (inspect-pointers/0.1 or the demo's expected.json) "
                                           "the report had caught (recall). Does not change the report or judge the work")
    recall.add_argument("pointers", type=Path, nargs="+", help="inspect-pointers/0.1 files (each names its report) or expected.json")
    recall.add_argument("--report", type=Path, help="inspect_report.json or its folder (only with one pointers file)")
    recall.add_argument("--tolerance-s", type=float, default=0.5, help="widen each flaw by this many seconds on both sides (default 0.5)")
    recall.add_argument("--include-estimated", action="store_true", help="also count events backed only by a VLM (estimated)")
    recall.add_argument("--out", type=Path, help="also write the full JSON result here")
    recall.add_argument("--brief", action="store_true", help="print one line instead of the JSON result")


def _recall(args):
    """見落としを数える（cv2 は使わない）。"""
    import json

    from ..inspection import recall
    result = recall.recall(args.pointers, args.report, tolerance_s=args.tolerance_s, include_estimated=args.include_estimated)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return recall.brief(result) if args.brief else result


def _init(args):
    """検品の設定を書く（cv2 は使わない。動画の大きさ・fps・尺は ffmpeg で読む）。"""
    from ..inspection import init_config
    summary = init_config.create(args.video, args.out, force=args.force, cuts=args.cuts, cut_frames=args.cut_frames,
                                 frames=args.frames, clip_id=args.id, references=args.reference, key=args.key, box=args.box,
                                 checks=args.checks, timeline=args.timeline, masks=args.masks, estimate=args.estimate)
    return init_config.brief(summary) if args.brief else summary


def inspect_command(args):
    """inspect サブコマンド。check と demo は cv2 を使うので fx extra が要る（init と recall は要らない）。"""
    if args.inspect_command == "init":
        return _init(args)
    if args.inspect_command == "cuts":
        from ..inspection import cuts
        return cuts.run(args.video, args.out, args.truth, args.tolerance, threshold=args.threshold, min_frames=args.min_frames,
                        method=args.method, max_fade_s=args.max_fade, variable=args.variable_rate)
    if args.inspect_command == "recall":
        return _recall(args)
    _require_fx()
    if args.inspect_command == "demo":
        if args.cuts:
            from ..inspection import cut_demo
            return cut_demo.create(args.dir, args.seed)
        from ..inspection import demo
        return demo.create(args.dir, args.width, args.height, args.fps, args.duration)
    if args.inspect_command == "repair":
        from ..inspection import repair
        summary = repair.run(args.plan, args.out, sets=args.set, files=args.files, only=args.only.split(",") if args.only else None, program=args.program,
                             allow_send=args.allow_send, apply=args.apply, render=args.render, crf=args.crf, progress=_progress)
        return repair.brief(summary) if args.brief else summary
    from ..inspection import run
    result, out = run.run(args.config, args.out, args.vlm, args.allow_send, args.vlm_packet, args.vlm_response,
                          None if args.quiet else _progress, vlm_legacy=args.vlm_legacy_response, previous_report=args.previous_report,
                          segmenter_config=args.segmenter)
    return run.brief(result, out) if getattr(args, "brief", False) else run.summarize(result, out)
