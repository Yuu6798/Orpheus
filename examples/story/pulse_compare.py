"""同じ台帳・カット数で拍の候補を比較する。外部起動、採用、元ファイルの変更は行わない。"""

import argparse
import csv
import json
import sys
from html import escape
from itertools import zip_longest
from pathlib import Path

from mv_pipeline.io import PipelineError
from mv_pipeline.story import pulse_review, world
from mv_pipeline.story.common import load, new_directory, write_new

SERIES = {"beats_s": "拍", "bars_s": "小節頭", "scenes_s": "場面転換", "cuts_s": "カット境界"}
FLAGS = {"tempo": "BPMの差", "beats": "拍の位置", "metre": "拍子", "bars": "小節頭の位置"}


def _percent(pair, key):
    x = pair[key]["f1"]
    return "—" if x is None else f"{100 * x:.1f}%"


def save(folder, report, outputs):
    rows = report["candidates"]
    write_new(folder / "report.json", report)
    for label, board in outputs.items():
        write_new(folder / f"{label}.json", board, compact=True)
    with (folder / "times.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["種類", "順番", *[r["id"] for r in rows]])
        for key, label in SERIES.items():
            for i, group in enumerate(zip_longest(*(r[key] for r in rows), fillvalue="")):
                writer.writerow([label, i + 1, *group])
    html = [
        """<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>拍と切替の比較</title>
<style>
body{max-width:65rem;margin:3rem auto;padding:0 1.25rem;font:16px/1.8 system-ui;color:#192d37;background:#faf9f6}
a{color:#075e63}h1{line-height:1.3}h2{font-size:1.25rem}section{overflow-x:auto}
table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right}
td,th{padding:.55rem;border-bottom:1px solid #c1cccc}td:first-child,th:first-child{text-align:left}
strong{color:#8f4007}p{max-width:55rem}
</style><h1>拍と切替の比較</h1>"""
    ]
    html.append(f"<p>全案 {report['shots']} カット。元の拍は original、追加案は入力順です。")
    html.append("各案のリンクから絵コンテの JSON を開けます。</p><section><table>")
    html.append(
        "<tr><th>案</th><th>解析元</th><th>BPM</th><th>近い得点の別BPM</th><th>拍</th><th>小節頭</th><th>未確認</th></tr>"
    )
    for r in rows:
        alt = " / ".join(f"{p['bpm']:.2f}" for p in r["nearby_scores"]) or "—"
        html.append(
            f"""<tr><td><a href="{r["id"]}.json">{r["id"]}</a></td><td>{escape(r["source"])}</td>
            <td>{r["bpm"]:.2f}</td><td>{alt}</td><td>{len(r["beats_s"])}</td><td>{len(r["bars_s"])}</td>
            <td>{r["unknown"]}</td></tr>"""
        )
    html.append("</table></section><h2>候補同士の一致度</h2>")
    html.append(
        "<p>拍と小節頭は前後80ミリ秒、カットは前後250ミリ秒で1対1に対応させたF1です。"
        "正解との比較や採否は含みません。近い得点の別BPMは、最高得点との差が0.01以内で速さが10%を超えて違う候補です。</p>"
    )
    html.append(
        "<section><table><tr><th>組合せ</th><th>BPM比</th><th>拍</th><th>小節頭</th><th>カット</th><th>確認箇所</th></tr>"
    )
    for p in report["pairs"]:
        flags = "・".join(FLAGS[k] for k in p["check"]) or "—"
        html.append(
            f"""<tr><td>{p["left"]} → {p["right"]}</td><td>{p["bpm_ratio"]:.3f}</td>
            <td>{_percent(p, "beats")}</td><td>{_percent(p, "bars")}</td><td>{_percent(p, "cuts")}</td>
            <td><strong>{flags}</strong></td></tr>"""
        )
    html.append("""</table></section><p><a href="times.csv">全候補の秒位置</a>　<a href="report.json">判定根拠</a></p>
    <p>秒位置は種類ごとに先頭から順に並びます。先頭のカット開始と場面開始は全案共通の0秒なので省いています。</p></html>""")
    (folder / "index.html").write_text("".join(html), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ledger", "brief", "analysis", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--grid", type=Path, action="append", required=True, help="pulse_grid.py の grid.json。複数可"
    )
    parser.add_argument("--profile", choices=("balanced", "pulse", "linger"), default="balanced")
    args = parser.parse_args(argv)
    try:
        with new_directory(args.out) as tmp:
            report, boards = pulse_review.compare(
                world.Ledger(args.ledger),
                load(args.brief),
                load(args.analysis),
                [load(f) for f in args.grid],
                args.profile,
            )
            save(tmp, report, boards)
        print(
            json.dumps(
                {
                    "shots": report["shots"],
                    "digest": report["digest"],
                    "sources": [r["source"] for r in report["candidates"]],
                    "review": [[p["left"], p["right"], p["check"]] for p in report["pairs"] if p["check"]],
                }
            )
        )
        return 0
    except (PipelineError, ValueError, TypeError, KeyError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
