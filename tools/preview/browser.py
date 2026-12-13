"""Build the offline trial from the synthetic fixtures."""

import json
import posixpath
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

from mv_pipeline import __version__
from mv_pipeline.validate import require

from . import archive, samples

MOTION = "sample/motion/"
SONG = "sample/song/"
VIDEOS = ("open-sky.mp4", "voice.mp4", "both.mp4")
ALLOWED = frozenset(
    {
        "LICENSE.txt",
        "はじめに.html",
        *(SONG + name for name in ("master.mp4", "poster.jpg", "sheet.jpg", "review.html")),
        *(
            MOTION + name
            for name in (*VIDEOS, "poster.png", "editor/audio.wav", "editor/edit.html", "compare.html")
        ),
    }
)
NAV_STYLE = """
.tryNav{display:flex;flex-wrap:wrap;gap:4px 16px;align-items:center;justify-content:space-between;font-size:13px;line-height:1.65;color:#b8c9d9;padding:12px 0 8px;border-bottom:1px solid #334056}
.tryNav a{color:#97eed3;text-decoration:underline;text-underline-offset:3px;padding:5px 0}
.tryNav a:focus-visible{outline:2px solid #ffc678;outline-offset:3px}
@media(max-width:560px){.tryNav{font-size:12px;row-gap:0;padding:6px 0}}
"""


class Links(HTMLParser):
    def __init__(self, name, allowed):
        super().__init__()
        self.page = name
        self.allowed = allowed

    def handle_starttag(self, tag, attrs):
        for attr, value in attrs:
            if attr not in {"href", "src", "poster"}:
                continue
            url = urlsplit(value)
            path = unquote(url.path)
            require(
                not url.scheme and not url.netloc and not path.startswith("/") and "\\" not in path,
                f"{self.page} に外部への参照があります",
            )
            if path:
                target = posixpath.normpath(posixpath.join(posixpath.dirname(self.page), path))
                require(target in self.allowed, f"{self.page} の参照先がありません: {target}")


def _replace(text, old, new):
    require(text.count(old) == 1, "試用版と元の画面の表示を照合してください: " + old[:40])
    return text.replace(old, new)


def _editor(path, *, song=False):
    text = path.read_text(encoding="utf-8")
    home, title = ("../../", "歌詞の行") if song else ("../../../", "発音と文字")
    nav = (
        f'<div class="tryNav"><a href="{home}はじめに.html">← 体験版の使い方</a>'
        f"<span>{title}　変更を残すときは先に保存してください。</span></div>\n"
    )
    text = _replace(text, "</style>", NAV_STYLE + "</style>")
    text = _replace(text, "<header>", nav + "<header>")
    if song:
        text = _replace(
            text,
            "保存した JSON を次の書き出しに使います。",
            "時刻表を保存したら、このページで開き直せます。動画は見本のままです。",
        )
        text = _replace(
            text,
            "保存先の timings.edited.json を次の --lyrics に指定してください。",
            "保存した timings.edited.json は「時刻表を開く」で読み込めます。",
        )
    else:
        text = _replace(
            text, "保存した台本は口と文字の描画に使えます。", "台本を保存すると、次回この画面で続きから試せます。"
        )
        text = _replace(
            text,
            "口は lipsync、文字は lyric-motion で保存した台本から描き直してください。"
            "画面の表示は台本上の時刻です。描画では動きを少し先取りすることがあります。",
            "使い方の「1 コマの差」から、あらかじめ書き出した 3 本の動画を比較できます。"
            "体験版で台本を動かしても見本の動画は変わりません。",
        )
    return text.encode()


def _table(take, keys):
    return [[round(row[key], 4) for key in keys] for row in take["weights"]]


def browser_files(work, *, font=None):
    takes, mouth, glyphs = samples.generate(work, font)
    start = (samples.HERE / "start.html").read_text(encoding="utf-8")
    start = _replace(start, "__SHAPES__", json.dumps(_table(takes[0], "AIUEOM"), separators=(",", ":")))
    start = _replace(start, "__BUILD__", __version__)
    pair = (samples.HERE / "compare.html").read_text(encoding="utf-8")
    weights = {"raw": _table(takes[0], "OA"), "voice": _table(takes[1], "OA")}
    pair = _replace(pair, "__WEIGHTS__", json.dumps(weights, separators=(",", ":")))
    pair = _replace(pair, "__MOUTH_DIFF__", str(mouth))
    pair = _replace(pair, "__GLYPH_DIFF__", str(glyphs))
    files = {
        "LICENSE.txt": (samples.REPO / "LICENSE").read_bytes(),
        "はじめに.html": start.encode(),
        SONG + "review.html": _editor(work / "song/review.html", song=True),
        MOTION + "compare.html": pair.encode(),
        MOTION + "editor/edit.html": _editor(work / "editor/edit.html"),
        MOTION + "editor/audio.wav": (work / "editor/audio.wav").read_bytes(),
        MOTION + "poster.png": (work / "poster.png").read_bytes(),
    }
    for name, take in zip(VIDEOS, takes, strict=True):
        files[MOTION + name] = take["video"].read_bytes()
    for name in ("master.mp4", "sheet.jpg", "poster.jpg"):
        files[SONG + name] = (work / "song" / name).read_bytes()
    for name, data in files.items():
        if name.endswith(".html"):
            check = Links(name, ALLOWED | {archive.INDEX})
            check.feed(data.decode())
            check.close()
    return files


def build(out, font=None):
    out = Path(out)
    require(
        out.suffix.lower() == ".zip" and not out.exists() and not out.is_symlink(),
        "新しい ZIP の名前を指定してください",
    )
    with TemporaryDirectory(prefix="orpheus-trial-") as work:
        files = browser_files(Path(work), font=font)
    return archive.publish(out, files, ALLOWED)
