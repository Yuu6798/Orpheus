"""作り手を伏せて 2 つの出力を人が見比べるための一式を作り、回答を数える。標準ライブラリだけで動き、通信しない。

    python tools/blind_review.py make review.json --out 配る用 --key 鍵.json
    python tools/blind_review.py score 鍵.json 回答-1.json 回答-2.json --out score.json

- `make`: 組ごとに左右（A・B）を無作為に入れ替えて写し、ブラウザーで開く確認ページ（review.html）と記録用紙（answers.json）を作る。
  どちらがどちらかは鍵のファイルにだけ書く。鍵は、確認する人に渡さない。
- `score`: 鍵と回答を照らし、問いごとに「あり・なし・同じ・分からない」を数える。どちらが良いかの結論は出さない。

設定と読み方は docs/evaluations.md の「人が見比べる盲検」。
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import random
import secrets
import shutil
import sys
from pathlib import Path

REVIEW, KEY, ANSWERS, SCORE = "blind-review/0.1", "blind-review-key/0.1", "blind-review-answers/0.1", "blind-review-score/0.1"
CHOICES = ("A", "B", "same", "unclear")
VIDEO, IMAGE, SOUND = (".mp4", ".webm", ".mov"), (".png", ".jpg", ".jpeg", ".webp"), (".wav", ".mp3", ".flac", ".m4a")


class ReviewError(Exception):
    pass


def require(condition, message):
    if not condition:
        raise ReviewError(message)


def read(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ReviewError(f"{path} を読めません: {error}") from error
    require(isinstance(data, dict), f"{path}: JSON オブジェクトにしてください")
    return data


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _review(path):
    data, base = read(path), Path(path).resolve().parent
    require(data.get("schema_version") == REVIEW, f"{path}: schema_version は {REVIEW} にしてください")
    require(set(data) <= {"schema_version", "title", "question", "questions", "pairs"}, f"{path}: 知らない項目があります")
    require(str(data.get("question", "")).strip(), "question に、この比較で知りたいことを書いてください")
    questions, pairs = data.get("questions"), data.get("pairs")
    require(isinstance(questions, list) and questions and isinstance(pairs, list) and pairs, "questions と pairs を 1 つ以上書いてください")
    for name, rows, fields in (("questions", questions, ("id", "text")), ("pairs", pairs, ("id", "with", "without"))):
        require(all(isinstance(row, dict) and set(row) == set(fields) and all(isinstance(row[key], str) and row[key].strip() for key in fields)
                    for row in rows), f"{name} の各行には {', '.join(fields)} だけを文字で書いてください")
        require(len({row["id"] for row in rows}) == len(rows), f"{name} の id が重なっています")
    files = []
    for pair in pairs:
        chosen = {side: (base / pair[side]).resolve() for side in ("with", "without")}
        for side, file in chosen.items():
            require(file.is_file() and file.stat().st_size, f"{pair['id']} の {side} が見つからないか空です: {pair[side]}")
        suffixes = {file.suffix.lower() for file in chosen.values()}
        require(len(suffixes) == 1 and suffixes <= {*VIDEO, *IMAGE, *SOUND},
                f"{pair['id']}: 2 つは同じ種類（動画・画像・音）の同じ拡張子にしてください。違うと作り手が分かります")
        require(digest(chosen["with"]) != digest(chosen["without"]), f"{pair['id']}: 2 つの中身が同じです")
        files.append(chosen)
    return data, files


def _media(name):
    source, suffix = html.escape(name, quote=True), Path(name).suffix.lower()
    if suffix in VIDEO:
        return f'<video src="{source}" controls preload="metadata"></video>'
    return f'<img src="{source}" alt="">' if suffix in IMAGE else f'<audio src="{source}" controls></audio>'


PAGE = """<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>__TITLE__</title><style>body{font:16px/1.7 system-ui,sans-serif;max-width:1200px;margin:auto;padding:16px}
.pair{border-top:1px solid #999;padding:16px 0}.sides{display:grid;grid-template-columns:1fr 1fr;gap:12px}
video,img{width:100%;height:auto}label{margin-right:16px}textarea{width:100%}button{font:inherit;padding:8px 16px}</style>
<h1>__TITLE__</h1><p>__QUESTION__</p><p>A と B のどちらが何で作られたかは伏せてあります。迷ったら「分からない」を選んでください。
回答はこのページの中だけにあり、どこへも送りません。最後にボタンで保存したファイルを、依頼した人へ渡してください。</p>
<p><label>確認した人の呼び名（本名でなくてよい）<input id="reviewer"></label></p>__PAIRS__
<p><button id="save">回答をファイルに保存</button> <span id="left" role="status"></span></p>
<script>const base=__ANSWERS__;const boxes=()=>document.querySelectorAll("fieldset");
document.getElementById("save").onclick=()=>{const out=structuredClone(base);out.reviewer=document.getElementById("reviewer").value.trim();
let left=0;boxes().forEach(f=>{const on=f.querySelector("input:checked");if(!on)left++;
out.answers.find(a=>a.pair===f.dataset.pair&&a.question===f.dataset.question).choice=on?on.value:null});
document.querySelectorAll("textarea").forEach(t=>out.notes[t.dataset.pair]=t.value);
if(left||!out.reviewer){document.getElementById("left").textContent=left?`未回答が ${left} 件あります`:"呼び名を入れてください";return}
const link=document.createElement("a");link.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)],{type:"application/json"}));
link.download="answers.json";link.click();document.getElementById("left").textContent="保存しました"}</script></html>
"""


def _page(data, blank, shown):
    words = {"A": "A", "B": "B", "same": "同じ", "unclear": "分からない"}
    parts = []
    for number, names in shown:
        asks = "".join(
            f'<fieldset data-pair="{number}" data-question="{html.escape(row["id"], quote=True)}"><legend>{html.escape(row["text"])}</legend>'
            + "".join(f'<label><input type="radio" name="{number}/{index}" value="{value}">{label}</label>' for value, label in words.items())
            + "</fieldset>" for index, row in enumerate(data["questions"]))
        sides = "".join(f"<div><h3>{side}</h3>{_media(names[side])}</div>" for side in ("A", "B"))
        parts.append(f'<section class="pair"><h2>{number}</h2><div class="sides">{sides}</div>{asks}'
                     f'<label>気づいたこと<textarea data-pair="{number}"></textarea></label></section>')
    values = {"TITLE": html.escape(data.get("title") or "見比べ"), "QUESTION": html.escape(data["question"]), "PAIRS": "".join(parts),
              "ANSWERS": json.dumps(blank, ensure_ascii=False).replace("<", "\\u003c")}
    text = PAGE
    for name, value in values.items():
        text = text.replace(f"__{name}__", value)
    return text


def make(review, out, key, seed=None):
    data, files = _review(review)
    out, key = Path(out).resolve(), Path(key).resolve()
    require(not out.exists() or out.is_dir() and not any(out.iterdir()), f"--out は新規か空のフォルダーにしてください: {out}")
    require(not key.exists(), f"--key は新しいファイルにしてください: {key}")
    require(not key.is_relative_to(out), "--key は、配るフォルダー（--out）の外に置いてください")
    seed = secrets.randbits(64) if seed is None else seed
    chance = random.Random(seed)
    order = list(range(len(files)))
    chance.shuffle(order)
    # 左右はちょうど半分ずつ（奇数なら 1 の差）に割る。並びと、奇数のときにどちらが A に 1 つ多く来るかを無作為にする
    first = chance.randrange(2)
    flips = [(index + first) % 2 == 1 for index in range(len(files))]
    chance.shuffle(flips)
    out.mkdir(parents=True, exist_ok=True)
    pairs, shown = [], []
    for position, (index, flip) in enumerate(zip(order, flips, strict=True), start=1):
        number = f"{position:03d}"
        sides = {"A": "without" if flip else "with", "B": "with" if flip else "without"}
        names = {}
        for side, origin in sides.items():
            names[side] = f"{number}-{side}{files[index][origin].suffix.lower()}"
            shutil.copyfile(files[index][origin], out / names[side])
        pairs.append({"number": number, "id": data["pairs"][index]["id"], "sides": sides,
                      "sha256": {side: digest(out / name) for side, name in names.items()}})
        shown.append((number, names))
    secret = {"schema_version": KEY, "review_sha256": digest(review), "seed": str(seed), "questions": data["questions"], "pairs": pairs}
    key.parent.mkdir(parents=True, exist_ok=True)
    write(key, secret)
    # 配る側には鍵の指紋だけを残し、あとから鍵を取り替えられないようにする
    blank = {"schema_version": ANSWERS, "key_sha256": digest(key), "reviewer": "",
             "answers": [{"pair": number, "question": row["id"], "choice": None} for number, _ in shown for row in data["questions"]],
             "notes": {number: "" for number, _ in shown}}
    write(out / "answers.json", blank)
    (out / "review.html").write_text(_page(data, blank, shown), encoding="utf-8", newline="\n")
    return {"out": str(out), "key": str(key), "pairs": len(pairs), "questions": len(data["questions"]), "page": str(out / "review.html"),
            "check_before_sending": ["動画や画像の中の文字・透かし・埋め込み情報から作り手が分からないか",
                                     "長さ・解像度・容量の違いだけで見分けられないか"]}


def _wilson(count, total):
    """割合の 95% 区間（Wilson、連続性の補正なし）。"""
    if not total:
        return None
    z, share = 1.95996, count / total
    centre, spread = share + z * z / (2 * total), z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total))
    return [round(max(0.0, (centre - spread) / (1 + z * z / total)), 3), round(min(1.0, (centre + spread) / (1 + z * z / total)), 3)]


def score(key, answers):
    secret, fingerprint = read(key), digest(key)
    require(secret.get("schema_version") == KEY, f"{key}: 鍵のファイル（{KEY}）を渡してください")
    sides = {pair["number"]: pair["sides"] for pair in secret["pairs"]}
    names = {pair["number"]: pair["id"] for pair in secret["pairs"]}
    asked = [row["id"] for row in secret["questions"]]
    expected = {(number, question) for number in sides for question in asked}
    require(answers, "回答のファイルを 1 つ以上渡してください")
    reviewers, votes = [], []
    for path in answers:
        data = read(path)
        require(data.get("schema_version") == ANSWERS, f"{path}: 回答のファイル（{ANSWERS}）を渡してください")
        require(data.get("key_sha256") == fingerprint, f"{path}: 別の一式の回答か、鍵が作ったときのものと違います")
        name = str(data.get("reviewer", "")).strip()
        require(name and name not in reviewers, f"{path}: reviewer が空か、ほかの回答と同じです")
        rows = data.get("answers")
        require(isinstance(rows, list) and all(isinstance(row, dict) for row in rows)
                and sorted((row.get("pair"), row.get("question")) for row in rows) == sorted(expected), f"{path}: 組と問いの一覧が一式と違います")
        empty = [f"{row['pair']}/{row['question']}" for row in rows if row.get("choice") not in CHOICES]
        require(not empty, f"{path}: 未回答か、選べない値があります: {', '.join(empty[:10])}")
        reviewers.append(name)
        votes += [(name, row["pair"], row["question"], sides[row["pair"]].get(row["choice"], row["choice"])) for row in rows]
    kinds = ("with", "without", "same", "unclear")
    results = []
    for question in asked:
        counts = {kind: sum(vote[2] == question and vote[3] == kind for vote in votes) for kind in kinds}
        decided = counts["with"] + counts["without"]
        by_pair = [{"pair": names[number], **{kind: sum(vote[1:] == (number, question, kind) for vote in votes) for kind in kinds}} for number in sides]
        results.append({"question": question, **counts, "decided": decided, "with_share_ci95": _wilson(counts["with"], decided),
                        "pairs_agreed": sum(max(row[kind] for kind in kinds) == len(reviewers) for row in by_pair), "by_pair": by_pair})
    left = {side: sum(pair["sides"]["A"] == side for pair in secret["pairs"]) for side in ("with", "without")}
    chosen_left = sum(vote[3] in ("with", "without") and sides[vote[1]]["A"] == vote[3] for vote in votes)
    return {"schema_version": SCORE, "key_sha256": fingerprint, "reviewers": len(reviewers), "pairs": len(sides), "results": results,
            "placement": {"with_on_left": left["with"], "without_on_left": left["without"], "votes_for_left": chosen_left,
                          "votes_decided": sum(vote[3] in ("with", "without") for vote in votes)},
            "limits": ["同じ人・同じ組の回答は互いに独立ではない。区間は、独立とみなした目安",
                       "数えただけで、どちらが良いかは決めていない"]}


def parser():
    root = argparse.ArgumentParser(description="作り手を伏せて 2 つの出力を人が見比べる一式を作り、回答を数える")
    commands = root.add_subparsers(dest="command", required=True)
    build = commands.add_parser("make", help="左右を入れ替えた一式と、別に保管する鍵を作る")
    build.add_argument("review", type=Path, help="比べる組と問い（blind-review/0.1）")
    build.add_argument("--out", type=Path, required=True, help="確認する人へ配るフォルダー（新規か空）")
    build.add_argument("--key", type=Path, required=True, help="どちらがどちらかを書く鍵（配るフォルダーの外）")
    build.add_argument("--seed", type=int, help="並びを再現するときだけ指定する")
    count = commands.add_parser("score", help="鍵と回答を照らして数える")
    count.add_argument("key", type=Path)
    count.add_argument("answers", type=Path, nargs="+", help="確認した人ごとの回答")
    count.add_argument("--out", type=Path, help="集計を書く新しいファイル")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "make":
            result = make(args.review, args.out, args.key, args.seed)
        else:
            result = score(args.key, args.answers)
            if args.out is not None:
                require(not args.out.exists(), f"--out は新しいファイルにしてください: {args.out}")
                write(args.out, result)
    except ReviewError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
