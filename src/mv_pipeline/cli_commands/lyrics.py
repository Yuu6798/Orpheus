"""歌詞の時刻の形式の変換と、パートのまとめ。"""
from pathlib import Path
from tempfile import TemporaryDirectory

from ..io import PipelineError, atomic_json, read_json, same_file


def _lyrics_parser(commands):
    from ..lyric_timing import READERS, WRITERS
    parser = commands.add_parser("lyrics", help="歌詞の時刻の形式を変換する",
                                 description="analysis・時刻表・語の時刻・台本・LRC・ASS などの歌詞の時刻を変換し、別のパートをまとめる。")
    sub = parser.add_subparsers(dest="lyrics_command", required=True)
    convert = sub.add_parser("convert", help="歌詞の時刻を別の形式に書き直す",
                             description="歌詞の時刻を別の形式に書き直し、読み直して失われた欄と時刻のずれを報告する。")
    convert.add_argument("source", type=Path, help="歌詞のファイル、またはプロジェクトのフォルダー（analysis.json）")
    convert.add_argument("--from", dest="kind", choices=sorted(READERS), help="入力の形式（省略時は中身から決める）")
    convert.add_argument("--to", required=True, choices=sorted(WRITERS), help="書く形式。timing は中間形式 lyric-timing/0.1")
    convert.add_argument("--out", type=Path, required=True, help="書くファイル（既にあれば止める）")
    convert.add_argument("--base", type=Path, help="歌詞だけを入れ替える元の JSON（analysis・remotion-props では必須、dance では任意。"
                         "timings・alignment では音源の sha256 を取る analysis.json）")
    convert.add_argument("--track", help="このパートの行だけを書く")
    convert.add_argument("--timing-source", choices=("model", "interpolated", "manual"),
                         help="出所の無い形式（LRC・ASS など）から読んだ時刻の扱い（既定 interpolated）")
    convert.add_argument("--estimate-glyphs", action="store_true", help="cues で、字の時刻が無い行を語の区間の等分で推す（推定）")
    convert.add_argument("--layer", choices=("back", "band"), help="dance の層（既定 band。元の行の指定が優先）")
    convert.add_argument("--karaoke", choices=("kf", "k"), help="ASS の色の変え方（既定 kf = 左から流す）")
    convert.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), help="ASS の画面の寸法（既定 1920 1080）")
    convert.add_argument("--font", help="ASS に書く書体の名前（既定 Noto Sans CJK JP）")
    joined = sub.add_parser("merge", help="主旋律とハモリなど、別のパートの歌詞を 1 つにまとめる")
    joined.add_argument("--track", action="append", required=True, metavar="NAME=FILE", help="パートの名前とファイル（2 つ以上）")
    joined.add_argument("--out", type=Path, required=True, help="書く lyric-timing/0.1 の JSON")


def _fresh(out, inputs):
    if any(same_file(out) == same_file(path) for path in inputs):
        raise PipelineError("出力先が入力と同じです")
    if out.exists():
        raise PipelineError(f"出力先が既にあります。別の名前にしてください: {out}")


def _merge(args):
    from .. import lyric_timing as timing
    files = {}
    for value in args.track:
        name, _, path = value.partition("=")
        if not path:
            raise PipelineError(f"--track は 名前=ファイル の形にしてください: {value}")
        if name in files:
            raise PipelineError(f"パートの名前が重複しています: {name}")
        files[timing.track_name(name)] = Path(path)
    if len(files) < 2:
        raise PipelineError("--track を 2 つ以上指定してください")
    _fresh(args.out, files.values())
    loaded = [(name, *timing.load(path)) for name, path in files.items()]
    doc = timing.merge([(name, part) for name, part, *_ in loaded])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out, doc)
    return {"out": str(args.out), "lines": len(doc["lines"]), "tracks": {name: len(part["lines"]) for name, part, *_ in loaded},
            "notes": [note for *_, notes in loaded for note in notes]}


def lyrics_command(args):
    from .. import lyric_timing as timing
    if args.lyrics_command == "merge":
        return _merge(args)
    _fresh(args.out, [path for path in (args.source, args.base) if path])
    doc, kind, notes = timing.load(args.source, args.kind)
    if args.track is not None:
        doc = timing.select(doc, args.track)
    base = None if args.base is None else read_json(args.base)
    options = {"base": base, "timing_source": args.timing_source, "estimate_glyphs": args.estimate_glyphs, "layer": args.layer,
               "karaoke": args.karaoke, "size": args.size, "font": args.font}
    if isinstance(base, dict):
        for holder, key in ((base.get("audio"), "sha256"), (base.get("sources"), "audio_sha256"), (base, "audio_sha256")):
            if isinstance(holder, dict) and holder.get(key):
                options["audio_sha256"] = holder[key]
                break
        if doc["audio_sha256"] and options.get("audio_sha256", doc["audio_sha256"]) != doc["audio_sha256"]:
            raise PipelineError("歌詞の時刻と --base の音源が違います")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as folder:
        text, report = timing.render(doc, args.to, options, folder)
        made = Path(folder) / "out"
        made.write_text(text, encoding="utf-8", newline="\n")
        made.replace(args.out)
    return {"out": str(args.out), "source": timing.file_record(args.source, kind), "to": args.to, "lines": len(doc["lines"]),
            "timing_sources": {name: count for name in timing.SOURCES
                               if (count := sum(line["timing_source"] == name for line in doc["lines"]))},
            **report, "notes": notes}
