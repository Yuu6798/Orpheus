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
        help="write an image-job or video-job request packet (inputs, mask PNG, crop plan, sha256) without sending anything",
    )
    req.add_argument("job", type=Path, help="image-job/0.1 or video-job/0.1 JSON file")
    req.add_argument("--out", type=Path, help="packet directory (default: <job stem>_packet next to the job file)")

    run = sub.add_parser(
        "run",
        help="write the request packet and run a configured image or video adapter (requires --allow-send when sends_data is true; reuses cached result unless --force)",
    )
    run.add_argument("job", type=Path, help="image-job/0.1 or video-job/0.1 JSON file")
    run.add_argument("--adapter", required=True, type=Path, help="adapter config JSON (tool, version, argv, sends_data)")
    run.add_argument("--out", type=Path, help="packet directory (default: <job stem>_packet next to the job file)")
    run.add_argument("--allow-send", action="store_true", help="explicitly allow sending inputs when adapter sends_data is true")
    run.add_argument("--force", action="store_true", help="re-run the adapter even if a matching cached result.json or an unfinished submission exists")

    take = sub.add_parser(
        "take",
        help="import externally created image(s) or video(s) (e.g. from Gemini app, Flow, or another worker) into a packet as a result",
    )
    take.add_argument("job", type=Path, help="image-job/0.1 or video-job/0.1 JSON file")
    take.add_argument("--from", dest="from_path", required=True, type=Path, help="image or video file, or a directory of them, to import")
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
    unpack.add_argument("--depth-colormap", choices=("turbo", "viridis", "plasma", "jet", "metric-rainbow"),
                        help="colormap of a coloured depth image (default: settings.depth_colormap of the job, or turbo)")
    unpack.add_argument("--depth-near", choices=("high", "low"), default="high",
                        help="which end of the colormap or grey scale is near (default high)")

    register = sub.add_parser(
        "register",
        help="register a completed packet's output into assets.json, a story world.json, or an fx-shot spec (nothing is sent)",
    )
    register.add_argument("packet", type=Path, help="handoff packet dir (or request.json / job.json for images)")
    target = register.add_mutually_exclusive_group(required=True)
    target.add_argument("--assets-json", type=Path, help="contracts assets.json; needs --id, --dest and --project-dir")
    target.add_argument("--world", type=Path, help="world.json for `mv story propose`; needs --id and --era")
    target.add_argument("--fx-shot", type=Path, help="fx-shot spec; fills base/background/depth/masks from the unpacked result")
    register.add_argument("--id", dest="asset_id", help="asset id")
    register.add_argument("--dest", help="destination path (fx-shot: folder) relative to the target file or --project-dir")
    register.add_argument("--project-dir", type=Path, help="project root for --assets-json (default: folder of assets.json)")
    register.add_argument("--output-index", type=int, default=0, help="which output to register (default 0)")
    register.add_argument("--ref", action="append", default=[], help="assets.json: reference asset id (repeatable)")
    register.add_argument("--era", action="append", default=[], help="world: era the asset is valid in (repeatable; * = all)")
    register.add_argument("--subject", action="append", default=[], help="world: entity id shown in the asset (repeatable)")
    register.add_argument("--depends", action="append", default=[], help="world: asset id this one was made from (repeatable)")
    register.add_argument("--kind", help="world: asset kind (default image, or clip for videos)")
    register.add_argument("--verified", action="store_true", help="world: a person has checked the asset")
    register.add_argument("--unpacked", type=Path, help="fx-shot: folder written by `mv handoff unpack` (default <packet>/unpacked)")
    register.add_argument("--mask-prefix", default="", help="fx-shot: put this before the mask ids")
    register.add_argument("--result", type=Path, metavar="RESULT.json", help="override result.json path")
    register.add_argument("--replace", action="store_true", help="replace an existing entry")


def _register(args):
    if args.assets_json is not None:
        from .. import handoff_assets
        if not args.asset_id or not args.dest:
            raise PipelineError("--assets-json には --id と --dest が必要です")
        entry, doc = handoff_assets._export_asset(
            args.packet, asset_id=args.asset_id, dest_rel=args.dest, project_dir=args.project_dir or args.assets_json.resolve().parent,
            output_index=args.output_index, reference_asset_ids=args.ref, result_path=args.result, copy_file=True,
            manifest=args.assets_json, replace=args.replace)
        return {"registered": "assets", "assets_json": str(args.assets_json.resolve()), "asset": entry, "assets_count": len(doc["assets"])}
    from .. import handoff_register
    if args.world is not None:
        if not args.asset_id or not args.era:
            raise PipelineError("--world には --id と --era が必要です")
        return handoff_register.register_world(
            args.packet, args.world, asset_id=args.asset_id, eras=args.era, subjects=args.subject, output_index=args.output_index,
            kind=args.kind, dest=args.dest, depends=args.depends, verified=args.verified, replace=args.replace, result_path=args.result)
    return handoff_register.register_fx_shot(args.packet, args.fx_shot, unpacked=args.unpacked, dest=args.dest,
                                             prefix=args.mask_prefix, replace=args.replace, result_path=args.result)


def _packet_module(job):
    """依頼の種類（画像・動画）に合うモジュール。"""
    from .. import handoff_job, handoff_video
    return handoff_video if handoff_video.is_video_job(job) else handoff_job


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
        req_path, req, req_sha = _packet_module(args.job).write_packet(args.job, out=args.out)
        args.failed = 0
        return handoff_job.request_summary(req_path, req, req_sha)

    if args.handoff_command == "run":
        module = _packet_module(args.job)
        result, packet_dir, cached = module.run_job(
            args.job, args.adapter, out=args.out, allow_send=args.allow_send, force=args.force,
        )
        args.failed = 0 if result["status"] == "ok" else 1
        return module.result_summary(result, packet_dir, cached=cached)

    if args.handoff_command == "take":
        module = _packet_module(args.job)
        result, packet_dir = module.take_result(
            args.job, args.from_path, out=args.out, tool_name=args.tool, model=args.model,
        )
        args.failed = 0
        return module.result_summary(result, packet_dir, cached=False)

    if args.handoff_command == "unpack":
        from .. import handoff_unpack
        report, out_dir = handoff_unpack.unpack_packet(
            args.packet,
            out=args.out,
            result_path=args.result,
            alpha_threshold=args.alpha_threshold,
            hole_margin_px=args.hole_margin,
            shift_radius=args.shift_radius,
            depth_colormap=args.depth_colormap,
            depth_near=args.depth_near,
        )
        args.failed = 0
        return handoff_unpack.unpack_summary(report, out_dir)

    if args.handoff_command == "register":
        args.failed = 0
        return _register(args)

    raise PipelineError(f"知らない handoff コマンドです: {args.handoff_command}")
