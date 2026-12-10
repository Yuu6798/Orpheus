"""mv handoff（届いた絵の機械的な検査と外部画像アダプタの受け渡し。docs/handoff.md）の組み立てと処理。"""
from pathlib import Path

from ..io import PipelineError


def _handoff_parser(commands):
    """届いた絵の機械的な検査と依頼の束・外部アダプタ受け渡し（docs/handoff.md）。`project` 引数を持たず、project_lock も通らない。"""
    handoff = commands.add_parser("handoff", help="mechanical checks of work delivered by someone else (no taste judgement)")
    sub = handoff.add_subparsers(dest="handoff_command", required=True)

    check = sub.add_parser(
        "check",
        help="compare a delivered image with the base: outside the allowed regions it must not change, and the "
             "size must match; exit code 1 on fail. Optionally write the image with the outside restored",
    )
    check.add_argument("base", nargs="?", type=Path, help="the image you sent (the base); omit when using --job")
    check.add_argument("delivered", nargs="?", type=Path, help="the image you received; omit when using --job with result.json")
    check.add_argument("--job", type=Path, metavar="PACKET_OR_JOB",
                       help="read base, regions, crop box, and delivered output from a handoff packet dir, request.json, or job.json")
    check.add_argument("--result", type=Path, metavar="RESULT.json",
                       help="override result.json path when using --job")
    check.add_argument("--delivered", dest="delivered_opt", type=Path, metavar="IMG",
                       help="override delivered image path when using --job")
    check.add_argument("--region", action="append", default=[], metavar="X0,Y0,X1,Y1",
                       help="allowed region in base pixels (right and bottom excluded); repeat for more regions")
    check.add_argument("--regions-width", type=float, help="the regions are written for an image this wide (scaled to the base width)")
    check.add_argument("--tolerance", type=float, default=8.0, help="a pixel counts as changed above this difference (0-255, default 8)")
    check.add_argument("--max-changed", type=int, default=0, help="fail when more changed pixels than this lie outside (default 0)")
    check.add_argument("--allow-resize", action="store_true", help="compare after shrinking a delivered image of another size (warn)")
    check.add_argument("--restore", type=Path, metavar="OUT.png",
                       help="write the delivered image with everything outside the regions put back to the base (PNG only: lossless)")
    check.add_argument("--feather", type=float, default=12.0, help="soft edge of the restored regions in region pixels (default 12)")
    check.add_argument("--out", type=Path, help="default: <delivered stem>_handoff_report next to the delivered image")

    req = sub.add_parser(
        "request",
        help="write an image-job request packet (inputs, mask PNG, crop plan, sha256) without sending anything",
    )
    req.add_argument("job", type=Path, help="image-job/0.1 JSON file")
    req.add_argument("--out", type=Path, help="packet directory (default: <job stem>_packet next to the job file)")

    run = sub.add_parser(
        "run",
        help="write the request packet and run a configured image adapter (requires --allow-send when sends_data is true; reuses cached result unless --force)",
    )
    run.add_argument("job", type=Path, help="image-job/0.1 JSON file")
    run.add_argument("--adapter", required=True, type=Path, help="adapter config JSON (tool, version, argv, sends_data)")
    run.add_argument("--out", type=Path, help="packet directory (default: <job stem>_packet next to the job file)")
    run.add_argument("--allow-send", action="store_true", help="explicitly allow sending inputs when adapter sends_data is true")
    run.add_argument("--force", action="store_true", help="re-run the adapter even if a matching cached result.json already exists")

    take = sub.add_parser(
        "take",
        help="import externally created image(s) (e.g. from Gemini app, Flow, or another worker) into a packet as image-job-result/0.1",
    )
    take.add_argument("job", type=Path, help="image-job/0.1 JSON file")
    take.add_argument("--from", dest="from_path", required=True, type=Path, help="image file or directory of images to import")
    take.add_argument("--out", type=Path, help="packet directory (default: <job stem>_packet next to the job file)")
    take.add_argument("--tool", default="manual", help="producer tool name recorded in result.json (default: manual)")
    take.add_argument("--model", help="optional model identifier recorded in result.json")

    unpack = sub.add_parser(
        "unpack",
        help="unpack a completed layers, cutout, upscale, depth, or normal packet into fx-ready plates/masks, visual preview, and mechanical metrics (no pass/fail)",
    )
    unpack.add_argument("packet", type=Path, help="handoff packet dir, request.json, or job.json")
    unpack.add_argument("--out", type=Path, help="output directory (default: <packet>/unpacked)")
    unpack.add_argument("--result", type=Path, metavar="RESULT.json", help="override result.json path")
    unpack.add_argument("--alpha-threshold", type=int, default=16,
                        help="zero out alpha values below this threshold (0-255, default 16)")
    unpack.add_argument("--hole-margin", type=int, default=12,
                        help="foreground hole dilation in base pixels when building background_plate.png (default 12)")
    unpack.add_argument("--shift-radius", type=int, default=3,
                        help="pixel search radius for alignment shift measurement (0-8, default 3)")


def handoff_command(args):
    """handoff サブコマンドを実行して結果の辞書を返す。check の fail・run の非 ok は args.failed=1。"""
    if args.handoff_command == "check":
        from .. import handoff, handoff_job
        if args.job is not None:
            if args.base is not None or args.delivered is not None:
                raise PipelineError("--job を使うときは位置引数 BASE / DELIVERED を渡さず、必要に応じて --delivered を使ってください")
            report, out = handoff_job.check_from_job(
                args.job,
                delivered=args.delivered_opt,
                result_path=args.result,
                regions=args.region,
                regions_width=args.regions_width,
                tolerance=args.tolerance,
                max_changed=args.max_changed,
                allow_resize=args.allow_resize,
                restore=args.restore,
                feather=args.feather,
                out=args.out,
            )
            args.failed = 1 if report["status"] == "fail" else 0
            return handoff.summary(report, out)
        if args.base is None or args.delivered is None:
            raise PipelineError("BASE と DELIVERED を渡すか、--job PACKET_OR_JOB を指定してください")
        report, out = handoff.run(
            args.base, args.delivered, args.region, args.regions_width, args.tolerance,
            args.max_changed, args.allow_resize, args.restore, args.feather, args.out,
        )
        args.failed = 1 if report["status"] == "fail" else 0
        return handoff.summary(report, out)

    if args.handoff_command == "request":
        from .. import handoff_job
        req_path, req, req_sha = handoff_job.write_packet(args.job, out=args.out)
        args.failed = 0
        return handoff_job.request_summary(req_path, req, req_sha)

    if args.handoff_command == "run":
        from .. import handoff_job
        result, packet_dir, cached = handoff_job.run_job(
            args.job, args.adapter, out=args.out, allow_send=args.allow_send, force=args.force,
        )
        args.failed = 0 if result["status"] == "ok" else 1
        return handoff_job.result_summary(result, packet_dir, cached=cached)

    if args.handoff_command == "take":
        from .. import handoff_job
        result, packet_dir = handoff_job.take_result(
            args.job, args.from_path, out=args.out, tool_name=args.tool, model=args.model,
        )
        args.failed = 0
        return handoff_job.result_summary(result, packet_dir, cached=False)

    if args.handoff_command == "unpack":
        from .. import handoff_unpack
        report, out_dir = handoff_unpack.unpack_packet(
            args.packet,
            out=args.out,
            result_path=args.result,
            alpha_threshold=args.alpha_threshold,
            hole_margin_px=args.hole_margin,
            shift_radius=args.shift_radius,
        )
        args.failed = 0
        return handoff_unpack.unpack_summary(report, out_dir)

    raise PipelineError(f"知らない handoff コマンドです: {args.handoff_command}")
